"""OpenAI Chat Completions, Legacy Completions, Models, and Codex Responses API routes."""
from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from pathlib import Path
from typing import Any

from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse

from .chat import normalize_openai_messages, normalize_responses_input
from .engine import ContextLengthExceededError, EngineEvent, parse_context_overflow_error
from .parsers import Detokenizer, OutputParser, ParsedEvent, StopHoldback, ToolCall

_SAMPLING_FIELDS = (
    "temperature", "top_p", "top_k", "min_p", "seed",
    "repeat_penalty", "repetition_penalty", "frequency_penalty", "presence_penalty",
    "penalty_repeat", "penalty_freq", "penalty_present", "penalty_last_n",
    "repeat_last_n", "logprobs", "logit_bias",
)
_REQ_ID_DISALLOWED_RE = re.compile(r"[^A-Za-z0-9._-]")


def resolve_request_id(request: Request, prefix: str) -> str:
    """Honor sanitized X-Request-Id header (<=128 chars, [A-Za-z0-9._-]) or fall back to a generated ID."""
    raw = (request.headers.get("x-request-id") or "").strip()
    if raw:
        cleaned = _REQ_ID_DISALLOWED_RE.sub("", raw)[:128]
        if cleaned:
            return cleaned
    return f"{prefix}{uuid.uuid4().hex[:16]}"


def active_model_id(engine) -> str:
    if name := (engine.model_meta or {}).get("name"):
        return str(name)
    m = (engine.launch_config or {}).get("model")
    return Path(str(m)).stem if m else "slenderengine"


def merge_sampling(body: dict[str, Any], preset_sampling: dict[str, Any] | None = None) -> dict[str, Any]:
    """Extract sampling params; never inject preset penalties/filters when caller requests temperature<=0."""
    out: dict[str, Any] = {}
    greedy_req = body.get("temperature") is not None and float(body["temperature"]) <= 0.0
    if preset_sampling and not greedy_req:
        out.update({k: preset_sampling[k] for k in _SAMPLING_FIELDS if preset_sampling.get(k) is not None})
    out.update({k: body[k] for k in _SAMPLING_FIELDS if body.get(k) is not None})
    return out


def parse_stops(raw: Any) -> list[str]:
    if isinstance(raw, str) and raw:
        return [raw]
    return [str(s) for s in raw if isinstance(s, str) and s] if isinstance(raw, list) else []


def engine_context_reserve(engine) -> int:
    """Return engine speculative/context cell reserve (default 8 for generate.cpp & sfnx.cpp)."""
    try:
        raw = (getattr(engine, "engine_info", None) or {}).get("context_reserve", 8)
        return max(0, int(raw))
    except (TypeError, ValueError):
        return 8


def resolve_max_tokens(
    requested: Any, preset_default: Any, max_context: int, prompt_len: int, reserve: int = 8,
) -> int:
    """Resolve generation token limit: default to usable remaining context (minus reserve) when omitted/<=0; clamp to usable."""
    ctx = int(max_context or 0)
    res = max(0, int(reserve))
    usable = max(1, (ctx or 32768) - int(prompt_len) - res)
    val: int | None = None
    for cand in (requested, preset_default):
        if cand is not None and not isinstance(cand, bool):
            try:
                n = int(cand)
            except (TypeError, ValueError):
                continue
            if n > 0:
                val = n
                break
    if val is None:
        return usable
    return max(1, min(val, max(1, ctx - int(prompt_len) - res))) if ctx > 0 else max(1, val)


def map_finish(reason: str, has_tools: bool = False) -> str:
    return "tool_calls" if (has_tools and reason != "length") else ("length" if reason == "length" else "stop")


def make_timings(stats: dict[str, Any], comp: int, prompt_tokens: int | None = None) -> dict[str, Any]:
    pm, dm = float(stats.get("prompt_ms") or 0.0), float(stats.get("decode_ms") or 0.0)
    cached = int(stats.get("cached_tokens") or 0)
    pt = int(prompt_tokens) if prompt_tokens is not None else int(stats.get("prompt_tokens") or 0)
    prompt_n = max(0, pt - cached)
    return {
        "prompt_n": prompt_n,
        "prompt_ms": round(pm, 1),
        "prompt_per_second": round(1000.0 * prompt_n / pm, 2) if (pm > 0 and prompt_n > 0) else 0.0,
        "predicted_n": int(comp),
        "predicted_ms": round(dm, 1),
        "decode_ms": round(dm, 1),
        "predicted_per_second": round(1000.0 * comp / dm, 2) if (dm > 0 and comp > 0) else 0.0,
        "cached_tokens": cached,
    }


def active_preset_defaults(request: Request) -> tuple[dict[str, Any], str]:
    eng, store = request.app.state.engine, request.app.state.presets
    if eng.active_preset and store and (p := store.get(eng.active_preset)):
        return p.get("sampling") or {}, p.get("system_prompt") or ""
    return {}, ""


def inject_system_prompt(messages: list[dict[str, Any]], sys_prompt: str) -> list[dict[str, Any]]:
    return [{"role": "system", "content": sys_prompt}] + messages if (sys_prompt and not any(m.get("role") == "system" for m in messages)) else messages


def sse_bytes(payload: Any, event: str | None = None) -> bytes:
    body = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return f"{f'event: {event}' + chr(10) if event else ''}data: {body}\n\n".encode("utf-8")


def log_request_done(request: Request, **kwargs: Any) -> None:
    """Safely emit a single-line request completion summary without ever raising."""
    con = getattr(request.app.state, "console", None)
    if con is not None:
        try:
            con.print_request_done(**kwargs)
        except Exception:
            pass


def format_context_overflow_log(exc: ContextLengthExceededError, client_prompt_len: int) -> str:
    """Format a concise request-log error carrying both client_prompt_len and engine-reported prompt_n."""
    return (
        f"context_length_exceeded (client_prompt_len={client_prompt_len}, "
        f"prompt_n={exc.prompt_tokens}, max_new={exc.max_new}, max_context={exc.max_context}): {exc}"
    )


def context_overflow_response(exc: ContextLengthExceededError, *, anthropic: bool = False) -> JSONResponse:
    """Build a standard HTTP 400 JSON error response for genuine context-window overflow."""
    err_obj = {
        "type": "invalid_request_error",
        "code": "context_length_exceeded",
        "message": str(exc),
    }
    payload = {"type": "error", "error": err_obj} if anthropic else {"error": err_obj}
    return JSONResponse(payload, status_code=400)


async def open_engine_stream(
    engine,
    prompt_ids: list[int],
    *,
    max_tokens: int,
    sampling: dict[str, Any],
    media_spec: str | None = None,
    img_keys: list[str] | None = None,
    eos_ids: set[int] | None = None,
    request_id: str,
) -> tuple[Any, EngineEvent | None]:
    """Start engine.generate() and await its first event; clamp-and-retry once invisibly on clampable overflow.

    Raises ContextLengthExceededError if the prompt genuinely does not fit the context window (so HTTP routes can
    return HTTP 400 before committing StreamingResponse headers).
    """
    cur_max = max(1, int(max_tokens))
    reserve = engine_context_reserve(engine)
    for attempt in range(2):
        gen = engine.generate(
            prompt_ids,
            max_tokens=cur_max,
            sampling=sampling,
            media_spec=media_spec,
            img_keys=img_keys,
            eos_ids=eos_ids,
            request_id=request_id,
        )
        try:
            first_ev = await gen.__anext__()
            return gen, first_ev
        except StopAsyncIteration:
            await gen.aclose()
            return None, None
        except BaseException as exc:
            try:
                await gen.aclose()
            except Exception:
                pass
            if isinstance(exc, RuntimeError):
                parsed = parse_context_overflow_error(str(exc))
                if parsed is not None:
                    prompt_n, err_max_new, err_ctx = parsed
                    if attempt == 0 and err_ctx > 0 and err_max_new > 0 and prompt_n + reserve < err_ctx:
                        clamped_max = max(1, err_ctx - prompt_n - reserve)
                        if clamped_max < err_max_new:
                            con = getattr(engine, "console", None)
                            if con is not None:
                                try:
                                    con.print_engine_event(
                                        "warn",
                                        f"clamped max_tokens {err_max_new} -> {clamped_max} after engine prompt "
                                        f"expansion (client_prompt_len={len(prompt_ids)}, prompt_n={prompt_n}, ctx={err_ctx})",
                                    )
                                except Exception:
                                    pass
                            cur_max = clamped_max
                            continue
                    raise ContextLengthExceededError(
                        str(exc),
                        prompt_tokens=prompt_n,
                        max_new=err_max_new,
                        max_context=err_ctx,
                        client_prompt_len=len(prompt_ids),
                    ) from exc
            raise
    raise RuntimeError("Context overflow retry exhausted")


async def _iter_opened_events(gen: Any, first_ev: EngineEvent | None):
    if first_ev is not None:
        yield first_ev
    if gen is not None:
        async for ev in gen:
            yield ev


async def run_parsed_generation(
    engine, prompt_ids: list[int], pmeta: dict[str, Any], prepared, *,
    max_tokens: int, sampling: dict[str, Any], stops: list[str], eos_ids: set[int] | None,
    request_id: str,
) -> tuple[list[str], list[str], list[ToolCall], int, str, str | None, dict[str, Any]]:
    """Shared non-streaming parsed generation runner (used by OpenAI Chat, Codex Responses, and Anthropic)."""
    detok = Detokenizer(engine.formatter.tokenizer.token_bytes)
    hold = StopHoldback(stops)
    parser = OutputParser(think_style=pmeta["think_style"], tool_format=pmeta["tool_format"],
                          thinking=pmeta["thinking"], think_prefilled=pmeta["think_prefilled"], tools=pmeta["tools"])
    think_p, cont_p, calls, comp, finish, matched, stats = [], [], [], 0, "stop", None, {}
    gen = None
    try:
        gen, first_ev = await open_engine_stream(
            engine, prompt_ids, max_tokens=max_tokens, sampling=sampling,
            media_spec=prepared.media_spec or None, img_keys=prepared.img_keys or None,
            eos_ids=eos_ids, request_id=request_id,
        )
        stopped = False
        async for ev in _iter_opened_events(gen, first_ev):
            if ev.kind == "token" and ev.token_id is not None:
                if stopped:
                    continue
                comp += 1
                txt, mstop = hold.feed(detok.feed(ev.token_id))
                for pe in parser.feed(txt):
                    (think_p if pe.kind == "thinking" else cont_p).append(pe.text) if pe.kind != "tool_call" else (calls.append(pe.tool_call) if pe.tool_call else None)
                if mstop is not None:
                    matched, finish, stopped = mstop, "stop", True
                    await engine.cancel(request_id)
            elif ev.kind == "done":
                stats = ev.stats
                if not stopped:
                    finish = ev.finish_reason
                break
        for pe in parser.feed(hold.flush() + detok.finish()) + parser.finish():
            (think_p if pe.kind == "thinking" else cont_p).append(pe.text) if pe.kind != "tool_call" else (calls.append(pe.tool_call) if pe.tool_call else None)
    finally:
        if gen is not None:
            await gen.aclose()
        prepared.cleanup()
    return think_p, cont_p, calls, comp, finish, matched, stats


async def iter_parsed_stream(
    request: Request, engine, prompt_ids: list[int], pmeta: dict[str, Any], prepared, *,
    max_tokens: int, sampling: dict[str, Any], stops: list[str], eos_ids: set[int] | None,
    request_id: str, preopened: tuple[Any, EngineEvent | None] | None = None,
):
    """Shared async generator yielding ('event', ParsedEvent) and a final ('done', (comp, finish, matched, stats))."""
    detok = Detokenizer(engine.formatter.tokenizer.token_bytes)
    hold = StopHoldback(stops)
    parser = OutputParser(think_style=pmeta["think_style"], tool_format=pmeta["tool_format"],
                          thinking=pmeta["thinking"], think_prefilled=pmeta["think_prefilled"], tools=pmeta["tools"])
    comp, finish, matched, stats = 0, "stop", None, {}
    gen: Any = preopened[0] if preopened is not None else None
    first_ev: EngineEvent | None = preopened[1] if preopened is not None else None
    try:
        if preopened is None:
            gen, first_ev = await open_engine_stream(
                engine, prompt_ids, max_tokens=max_tokens, sampling=sampling,
                media_spec=prepared.media_spec or None, img_keys=prepared.img_keys or None,
                eos_ids=eos_ids, request_id=request_id,
            )
        stopped = False
        async for ev in _iter_opened_events(gen, first_ev):
            if not stopped and await request.is_disconnected():
                finish = "cancelled"
                await engine.cancel(request_id)
                break
            if ev.kind == "token" and ev.token_id is not None:
                if stopped:
                    continue
                comp += 1
                txt, mstop = hold.feed(detok.feed(ev.token_id))
                for pe in parser.feed(txt):
                    yield "event", pe
                if mstop is not None:
                    matched, finish, stopped = mstop, "stop", True
                    await engine.cancel(request_id)
            elif ev.kind == "done":
                stats = ev.stats
                if not stopped:
                    finish = ev.finish_reason
                break
        for pe in parser.feed(hold.flush() + detok.finish()) + parser.finish():
            yield "event", pe
        yield "done", (comp, finish, matched, stats)
    except asyncio.CancelledError:
        await engine.cancel(request_id)
        raise
    finally:
        if gen is not None:
            try:
                import anyio
                with anyio.CancelScope(shield=True):
                    await gen.aclose()
            except ImportError:
                await gen.aclose()
        prepared.cleanup()


async def list_models(request: Request) -> JSONResponse:
    eng = request.app.state.engine
    data = [{
        "id": active_model_id(eng), "object": "model", "created": int(time.time()),
        "owned_by": "slenderengine", "max_context": eng.max_context,
        "max_model_len": eng.max_context, "context_window": eng.max_context,
        "context_length": eng.max_context, "arch": eng.model_meta.get("arch", ""),
    }] if eng.loaded else []
    return JSONResponse({"object": "list", "data": data})


async def chat_completions(request: Request) -> JSONResponse | StreamingResponse:
    t0, rpath = time.monotonic(), request.url.path
    eng = request.app.state.engine
    if not eng.loaded or eng.formatter is None:
        log_request_done(request, method="POST", path=rpath, status_code=503, error="No model loaded", elapsed_s=time.monotonic() - t0)
        return JSONResponse({"error": {"message": "No model loaded"}}, status_code=503)
    try:
        body = await request.json()
        if not isinstance(body, dict):
            raise ValueError("Request body must be a JSON object")
        preset_smp, preset_sys = active_preset_defaults(request)
        messages, tools, opts = normalize_openai_messages(body)
        prompt_ids, imgs, pmeta = eng.formatter.format_prompt(inject_system_prompt(messages, preset_sys), tools=tools, **opts)
        prepared = await request.app.state.media.prepare(imgs)
    except Exception as exc:
        log_request_done(request, method="POST", path=rpath, status_code=400, error=str(exc), elapsed_s=time.monotonic() - t0)
        return JSONResponse({"error": {"message": str(exc), "type": "invalid_request_error"}}, status_code=400)

    n_imgs = len(imgs)
    sampling = merge_sampling(body, preset_smp)
    req_max = body.get("max_completion_tokens") if body.get("max_completion_tokens") is not None else body.get("max_tokens")
    max_tok = resolve_max_tokens(req_max, preset_smp.get("max_tokens"), eng.max_context, len(prompt_ids), reserve=engine_context_reserve(eng))
    stops = parse_stops(body.get("stop"))
    cid, created, mid = resolve_request_id(request, "chatcmpl-"), int(time.time()), active_model_id(eng)
    eos_ids = set(eng.formatter.eos_ids) | {int(x) for x in (body.get("stop_token_ids") or [])}

    if not body.get("stream", False):
        try:
            th, co, calls, comp, finish, _, stats = await run_parsed_generation(
                eng, prompt_ids, pmeta, prepared, max_tokens=max_tok, sampling=sampling, stops=stops, eos_ids=eos_ids, request_id=cid,
            )
        except ContextLengthExceededError as exc:
            log_request_done(
                request, method="POST", path=rpath, status_code=400, stream=False,
                prompt_tokens=len(prompt_ids), images=n_imgs, elapsed_s=time.monotonic() - t0,
                error=format_context_overflow_log(exc, len(prompt_ids)),
            )
            return context_overflow_response(exc, anthropic=False)
        except Exception as exc:
            log_request_done(
                request, method="POST", path=rpath, status_code=500, stream=False,
                prompt_tokens=len(prompt_ids), images=n_imgs, elapsed_s=time.monotonic() - t0, error=str(exc),
            )
            return JSONResponse({"error": {"message": str(exc)}}, status_code=500)
        finish_lbl = map_finish(finish, bool(calls))
        log_request_done(
            request, method="POST", path=rpath, status_code=200, stream=False,
            prompt_tokens=len(prompt_ids), cached_tokens=int(stats.get("cached_tokens") or 0),
            prompt_ms=float(stats.get("prompt_ms") or 0.0), gen_tokens=comp,
            decode_ms=float(stats.get("decode_ms") or 0.0), finish_reason=finish_lbl,
            images=n_imgs, elapsed_s=time.monotonic() - t0,
        )
        msg: dict[str, Any] = {"role": "assistant", "content": "".join(co) or None}
        if th:
            msg["reasoning_content"] = "".join(th)
        if calls:
            msg["tool_calls"] = [{"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": json.dumps(tc.arguments, ensure_ascii=False)}} for tc in calls]
        return JSONResponse({
            "id": cid, "object": "chat.completion", "created": created, "model": mid,
            "choices": [{"index": 0, "message": msg, "finish_reason": finish_lbl}],
            "usage": {"prompt_tokens": len(prompt_ids), "completion_tokens": comp, "total_tokens": len(prompt_ids) + comp,
                      "prompt_tokens_details": {"cached_tokens": int(stats.get("cached_tokens") or 0)}},
            "timings": make_timings(stats, comp, prompt_tokens=len(prompt_ids)),
        })

    try:
        preopened = await open_engine_stream(
            eng, prompt_ids, max_tokens=max_tok, sampling=sampling,
            media_spec=prepared.media_spec or None, img_keys=prepared.img_keys or None,
            eos_ids=eos_ids, request_id=cid,
        )
    except ContextLengthExceededError as exc:
        prepared.cleanup()
        log_request_done(
            request, method="POST", path=rpath, status_code=400, stream=True,
            prompt_tokens=len(prompt_ids), images=n_imgs, elapsed_s=time.monotonic() - t0,
            error=format_context_overflow_log(exc, len(prompt_ids)),
        )
        return context_overflow_response(exc, anthropic=False)
    except asyncio.CancelledError:
        prepared.cleanup()
        raise
    except Exception as exc:
        prepared.cleanup()
        log_request_done(
            request, method="POST", path=rpath, status_code=500, stream=True,
            prompt_tokens=len(prompt_ids), images=n_imgs, elapsed_s=time.monotonic() - t0, error=str(exc),
        )
        return JSONResponse({"error": {"message": str(exc), "type": "server_error"}}, status_code=500)

    async def sse():
        tool_idx = 0
        comp, finish_lbl, stats, err_str, done_seen = 0, "stop", {}, None, False
        try:
            yield sse_bytes({"id": cid, "object": "chat.completion.chunk", "created": created, "model": mid,
                             "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]})
            async for tag, item in iter_parsed_stream(request, eng, prompt_ids, pmeta, prepared,
                                                      max_tokens=max_tok, sampling=sampling, stops=stops, eos_ids=eos_ids,
                                                      request_id=cid, preopened=preopened):
                if tag == "event":
                    pe: ParsedEvent = item
                    delta: dict[str, Any] = {}
                    if pe.kind == "thinking":
                        delta["reasoning_content"] = pe.text
                    elif pe.kind == "content":
                        delta["content"] = pe.text
                    elif pe.kind == "tool_call" and pe.tool_call:
                        tc = pe.tool_call
                        delta["tool_calls"] = [{"index": tool_idx, "id": tc.id, "type": "function",
                                                "function": {"name": tc.name, "arguments": json.dumps(tc.arguments, ensure_ascii=False)}}]
                        tool_idx += 1
                    if delta:
                        yield sse_bytes({"id": cid, "object": "chat.completion.chunk", "created": created, "model": mid,
                                         "choices": [{"index": 0, "delta": delta, "finish_reason": None}]})
                else:
                    comp, finish, _, stats = item
                    done_seen = True
                    finish_lbl = "cancelled" if finish == "cancelled" else map_finish(finish, tool_idx > 0)
                    yield sse_bytes({
                        "id": cid, "object": "chat.completion.chunk", "created": created, "model": mid,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": map_finish(finish, tool_idx > 0)}],
                        "usage": {"prompt_tokens": len(prompt_ids), "completion_tokens": comp, "total_tokens": len(prompt_ids) + comp,
                                  "prompt_tokens_details": {"cached_tokens": int(stats.get("cached_tokens") or 0)}},
                        "timings": make_timings(stats, comp, prompt_tokens=len(prompt_ids)),
                    })
                    yield sse_bytes("[DONE]")
        except asyncio.CancelledError:
            finish_lbl = "cancelled"
            raise
        except Exception as exc:
            err_str = str(exc)
            finish_lbl = "error"
            yield sse_bytes({"error": {"message": err_str, "type": "server_error"}})
        finally:
            if not done_seen and err_str is None:
                finish_lbl = "cancelled"
            log_request_done(
                request, method="POST", path=rpath, status_code=500 if err_str else 200, stream=True,
                prompt_tokens=len(prompt_ids), cached_tokens=int(stats.get("cached_tokens") or 0),
                prompt_ms=float(stats.get("prompt_ms") or 0.0), gen_tokens=comp,
                decode_ms=float(stats.get("decode_ms") or 0.0), finish_reason=finish_lbl,
                images=n_imgs, elapsed_s=time.monotonic() - t0, error=err_str,
            )

    return StreamingResponse(sse(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


async def text_completions(request: Request) -> JSONResponse | StreamingResponse:
    t0, rpath = time.monotonic(), request.url.path
    eng = request.app.state.engine
    if not eng.loaded or eng.formatter is None:
        log_request_done(request, method="POST", path=rpath, status_code=503, error="No model loaded", elapsed_s=time.monotonic() - t0)
        return JSONResponse({"error": {"message": "No model loaded"}}, status_code=503)
    try:
        body = await request.json()
        prompt = body.get("prompt")
        if isinstance(prompt, str):
            prompt_ids = eng.formatter.tokenizer.encode(prompt, parse_special=True)
        elif isinstance(prompt, list) and prompt and all(isinstance(x, int) for x in prompt):
            prompt_ids = list(prompt)
        else:
            raise ValueError("prompt must be a string or list of token IDs")
    except Exception as exc:
        log_request_done(request, method="POST", path=rpath, status_code=400, error=str(exc), elapsed_s=time.monotonic() - t0)
        return JSONResponse({"error": {"message": str(exc)}}, status_code=400)

    preset_smp, _ = active_preset_defaults(request)
    sampling = merge_sampling(body, preset_smp)
    max_tok = resolve_max_tokens(body.get("max_tokens"), preset_smp.get("max_tokens"), eng.max_context, len(prompt_ids), reserve=engine_context_reserve(eng))
    hold, detok = StopHoldback(parse_stops(body.get("stop"))), Detokenizer(eng.formatter.tokenizer.token_bytes)
    cid, created, mid = resolve_request_id(request, "cmpl-"), int(time.time()), active_model_id(eng)

    if not body.get("stream", False):
        parts, comp, finish, stats, err_str, status_code = [], 0, "stop", {}, None, 200
        gen = None
        try:
            gen, first_ev = await open_engine_stream(eng, prompt_ids, max_tokens=max_tok, sampling=sampling, request_id=cid)
            stopped = False
            async for ev in _iter_opened_events(gen, first_ev):
                if ev.kind == "token" and ev.token_id is not None:
                    if stopped:
                        continue
                    comp += 1
                    txt, m = hold.feed(detok.feed(ev.token_id))
                    parts.append(txt)
                    if m is not None:
                        finish, stopped = "stop", True
                        await eng.cancel(cid)
                elif ev.kind == "done":
                    stats = ev.stats
                    if not stopped:
                        finish = ev.finish_reason
                    break
            parts.append(hold.flush() + detok.finish())
        except ContextLengthExceededError as exc:
            status_code = 400
            err_str = format_context_overflow_log(exc, len(prompt_ids))
            return context_overflow_response(exc, anthropic=False)
        except Exception as exc:
            status_code = 500
            err_str = str(exc)
            raise
        finally:
            if gen is not None:
                await gen.aclose()
            log_request_done(
                request, method="POST", path=rpath, status_code=status_code, stream=False,
                prompt_tokens=len(prompt_ids), cached_tokens=int(stats.get("cached_tokens") or 0),
                prompt_ms=float(stats.get("prompt_ms") or 0.0), gen_tokens=comp,
                decode_ms=float(stats.get("decode_ms") or 0.0), finish_reason=map_finish(finish),
                elapsed_s=time.monotonic() - t0, error=err_str,
            )
        return JSONResponse({
            "id": cid, "object": "text_completion", "created": created, "model": mid,
            "choices": [{"index": 0, "text": "".join(parts), "finish_reason": map_finish(finish)}],
            "usage": {"prompt_tokens": len(prompt_ids), "completion_tokens": comp, "total_tokens": len(prompt_ids) + comp},
            "timings": make_timings(stats, comp, prompt_tokens=len(prompt_ids)),
        })

    try:
        gen_stream, first_ev = await open_engine_stream(eng, prompt_ids, max_tokens=max_tok, sampling=sampling, request_id=cid)
    except ContextLengthExceededError as exc:
        log_request_done(
            request, method="POST", path=rpath, status_code=400, stream=True,
            prompt_tokens=len(prompt_ids), elapsed_s=time.monotonic() - t0,
            error=format_context_overflow_log(exc, len(prompt_ids)),
        )
        return context_overflow_response(exc, anthropic=False)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        log_request_done(
            request, method="POST", path=rpath, status_code=500, stream=True,
            prompt_tokens=len(prompt_ids), elapsed_s=time.monotonic() - t0, error=str(exc),
        )
        return JSONResponse({"error": {"message": str(exc), "type": "server_error"}}, status_code=500)

    async def sse():
        comp, finish, stats, err_str, done_seen = 0, "stop", {}, None, False
        try:
            stopped = False
            async for ev in _iter_opened_events(gen_stream, first_ev):
                if not stopped and await request.is_disconnected():
                    finish = "cancelled"
                    await eng.cancel(cid)
                    break
                if ev.kind == "token" and ev.token_id is not None:
                    if stopped:
                        continue
                    comp += 1
                    txt, m = hold.feed(detok.feed(ev.token_id))
                    if txt:
                        yield sse_bytes({"id": cid, "object": "text_completion", "created": created, "model": mid,
                                         "choices": [{"index": 0, "text": txt, "finish_reason": None}]})
                    if m is not None:
                        finish, stopped = "stop", True
                        await eng.cancel(cid)
                elif ev.kind == "done":
                    stats, done_seen = ev.stats, True
                    if not stopped:
                        finish = ev.finish_reason
                    break
            if rem := hold.flush() + detok.finish():
                yield sse_bytes({"id": cid, "object": "text_completion", "created": created, "model": mid,
                                 "choices": [{"index": 0, "text": rem, "finish_reason": None}]})
            yield sse_bytes({"id": cid, "object": "text_completion", "created": created, "model": mid,
                             "choices": [{"index": 0, "text": "", "finish_reason": map_finish(finish)}]})
            yield sse_bytes("[DONE]")
        except asyncio.CancelledError:
            finish = "cancelled"
            await eng.cancel(cid)
            raise
        except Exception as exc:
            err_str = str(exc)
            finish = "error"
            yield sse_bytes({"error": {"message": err_str, "type": "server_error"}})
        finally:
            if gen_stream is not None:
                try:
                    import anyio
                    with anyio.CancelScope(shield=True):
                        await gen_stream.aclose()
                except ImportError:
                    await gen_stream.aclose()
            if not done_seen and err_str is None and finish != "cancelled":
                finish = "cancelled"
            log_request_done(
                request, method="POST", path=rpath, status_code=500 if err_str else 200, stream=True,
                prompt_tokens=len(prompt_ids), cached_tokens=int(stats.get("cached_tokens") or 0),
                prompt_ms=float(stats.get("prompt_ms") or 0.0), gen_tokens=comp,
                decode_ms=float(stats.get("decode_ms") or 0.0),
                finish_reason="cancelled" if finish == "cancelled" else map_finish(finish),
                elapsed_s=time.monotonic() - t0, error=err_str,
            )

    return StreamingResponse(sse(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


async def codex_responses(request: Request) -> JSONResponse | StreamingResponse:
    """Codex / OpenAI Responses API `POST /v1/responses`."""
    t0, rpath = time.monotonic(), request.url.path
    eng = request.app.state.engine
    if not eng.loaded or eng.formatter is None:
        log_request_done(request, method="POST", path=rpath, status_code=503, error="No model loaded", elapsed_s=time.monotonic() - t0)
        return JSONResponse({"error": {"message": "No model loaded"}}, status_code=503)
    try:
        body = await request.json()
        preset_smp, preset_sys = active_preset_defaults(request)
        messages, tools, opts = normalize_responses_input(body)
        prompt_ids, imgs, pmeta = eng.formatter.format_prompt(inject_system_prompt(messages, preset_sys), tools=tools, **opts)
        prepared = await request.app.state.media.prepare(imgs)
    except Exception as exc:
        log_request_done(request, method="POST", path=rpath, status_code=400, error=str(exc), elapsed_s=time.monotonic() - t0)
        return JSONResponse({"error": {"message": str(exc)}}, status_code=400)

    n_imgs = len(imgs)
    sampling = merge_sampling(body, preset_smp)
    req_max = body.get("max_output_tokens") if body.get("max_output_tokens") is not None else body.get("max_tokens")
    max_tok = resolve_max_tokens(req_max, preset_smp.get("max_tokens"), eng.max_context, len(prompt_ids), reserve=engine_context_reserve(eng))
    rid, mid, created = resolve_request_id(request, "resp_"), active_model_id(eng), int(time.time())

    def build_output(th: str, co: str, calls: list[ToolCall]) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        if th:
            items.append({"type": "reasoning", "id": f"rs_{rid}", "summary": [{"type": "summary_text", "text": th}]})
        if co:
            items.append({"type": "message", "id": f"msg_{rid}", "role": "assistant", "status": "completed",
                          "content": [{"type": "output_text", "text": co}]})
        for tc in calls:
            items.append({"type": "function_call", "id": tc.id, "call_id": tc.id, "name": tc.name,
                          "arguments": json.dumps(tc.arguments, ensure_ascii=False), "status": "completed"})
        return items

    if not body.get("stream", False):
        try:
            th, co, calls, comp, finish, _, stats = await run_parsed_generation(
                eng, prompt_ids, pmeta, prepared, max_tokens=max_tok, sampling=sampling, stops=[], eos_ids=None, request_id=rid,
            )
        except ContextLengthExceededError as exc:
            log_request_done(
                request, method="POST", path=rpath, status_code=400, stream=False,
                prompt_tokens=len(prompt_ids), images=n_imgs, elapsed_s=time.monotonic() - t0,
                error=format_context_overflow_log(exc, len(prompt_ids)),
            )
            return context_overflow_response(exc, anthropic=False)
        except Exception as exc:
            log_request_done(
                request, method="POST", path=rpath, status_code=500, stream=False,
                prompt_tokens=len(prompt_ids), images=n_imgs, elapsed_s=time.monotonic() - t0, error=str(exc),
            )
            raise
        log_request_done(
            request, method="POST", path=rpath, status_code=200, stream=False,
            prompt_tokens=len(prompt_ids), cached_tokens=int(stats.get("cached_tokens") or 0),
            prompt_ms=float(stats.get("prompt_ms") or 0.0), gen_tokens=comp,
            decode_ms=float(stats.get("decode_ms") or 0.0), finish_reason=map_finish(finish, bool(calls)),
            images=n_imgs, elapsed_s=time.monotonic() - t0,
        )
        return JSONResponse({
            "id": rid, "object": "response", "created_at": created, "status": "completed", "model": mid,
            "output": build_output("".join(th), "".join(co), calls),
            "usage": {"input_tokens": len(prompt_ids), "output_tokens": comp, "total_tokens": len(prompt_ids) + comp,
                      "input_tokens_details": {"cached_tokens": int(stats.get("cached_tokens") or 0)}},
        })

    try:
        preopened = await open_engine_stream(
            eng, prompt_ids, max_tokens=max_tok, sampling=sampling,
            media_spec=prepared.media_spec or None, img_keys=prepared.img_keys or None,
            eos_ids=None, request_id=rid,
        )
    except ContextLengthExceededError as exc:
        prepared.cleanup()
        log_request_done(
            request, method="POST", path=rpath, status_code=400, stream=True,
            prompt_tokens=len(prompt_ids), images=n_imgs, elapsed_s=time.monotonic() - t0,
            error=format_context_overflow_log(exc, len(prompt_ids)),
        )
        return context_overflow_response(exc, anthropic=False)
    except asyncio.CancelledError:
        prepared.cleanup()
        raise
    except Exception as exc:
        prepared.cleanup()
        log_request_done(
            request, method="POST", path=rpath, status_code=500, stream=True,
            prompt_tokens=len(prompt_ids), images=n_imgs, elapsed_s=time.monotonic() - t0, error=str(exc),
        )
        return JSONResponse({"error": {"message": str(exc), "type": "server_error"}}, status_code=500)

    async def sse():
        th_p, co_p, calls = [], [], []
        comp, finish_lbl, stats, err_str, done_seen = 0, "stop", {}, None, False
        base = {"id": rid, "object": "response", "created_at": created, "model": mid, "status": "in_progress", "output": []}
        try:
            yield sse_bytes({"type": "response.created", "response": base}, event="response.created")
            yield sse_bytes({"type": "response.in_progress", "response": base}, event="response.in_progress")
            async for tag, item in iter_parsed_stream(request, eng, prompt_ids, pmeta, prepared,
                                                      max_tokens=max_tok, sampling=sampling, stops=[], eos_ids=None,
                                                      request_id=rid, preopened=preopened):
                if tag == "event":
                    pe: ParsedEvent = item
                    if pe.kind == "thinking":
                        th_p.append(pe.text)
                        yield sse_bytes({"type": "response.reasoning_summary_text.delta", "delta": pe.text}, event="response.reasoning_summary_text.delta")
                    elif pe.kind == "content":
                        co_p.append(pe.text)
                        yield sse_bytes({"type": "response.output_text.delta", "delta": pe.text}, event="response.output_text.delta")
                    elif pe.kind == "tool_call" and pe.tool_call:
                        tc = pe.tool_call
                        calls.append(tc)
                        args_s = json.dumps(tc.arguments, ensure_ascii=False)
                        it = {"type": "function_call", "id": tc.id, "call_id": tc.id, "name": tc.name, "arguments": ""}
                        yield sse_bytes({"type": "response.output_item.added", "item": it}, event="response.output_item.added")
                        yield sse_bytes({"type": "response.function_call_arguments.delta", "item_id": tc.id, "delta": args_s}, event="response.function_call_arguments.delta")
                        yield sse_bytes({"type": "response.output_item.done", "item": {**it, "arguments": args_s, "status": "completed"}}, event="response.output_item.done")
                else:
                    comp, finish, _, stats = item
                    done_seen = True
                    finish_lbl = "cancelled" if finish == "cancelled" else map_finish(finish, bool(calls))
                    final = {**base, "status": "completed", "output": build_output("".join(th_p), "".join(co_p), calls),
                             "usage": {"input_tokens": len(prompt_ids), "output_tokens": comp, "total_tokens": len(prompt_ids) + comp,
                                       "input_tokens_details": {"cached_tokens": int(stats.get("cached_tokens") or 0)}}}
                    yield sse_bytes({"type": "response.completed", "response": final}, event="response.completed")
        except asyncio.CancelledError:
            finish_lbl = "cancelled"
            raise
        except Exception as exc:
            err_str = str(exc)
            finish_lbl = "error"
            yield sse_bytes({"type": "error", "error": {"message": err_str, "type": "server_error"}}, event="error")
        finally:
            if not done_seen and err_str is None:
                finish_lbl = "cancelled"
            log_request_done(
                request, method="POST", path=rpath, status_code=500 if err_str else 200, stream=True,
                prompt_tokens=len(prompt_ids), cached_tokens=int(stats.get("cached_tokens") or 0),
                prompt_ms=float(stats.get("prompt_ms") or 0.0), gen_tokens=comp,
                decode_ms=float(stats.get("decode_ms") or 0.0), finish_reason=finish_lbl,
                images=n_imgs, elapsed_s=time.monotonic() - t0, error=err_str,
            )

    return StreamingResponse(sse(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})
