"""Anthropic Messages API (`/v1/messages` & `/v1/messages/count_tokens`) for Claude Code compatibility."""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse

from .api_openai import (
    active_model_id,
    active_preset_defaults,
    context_overflow_response,
    engine_context_reserve,
    format_context_overflow_log,
    inject_system_prompt,
    iter_parsed_stream,
    log_request_done,
    merge_sampling,
    open_engine_stream,
    parse_stops,
    resolve_max_tokens,
    resolve_request_id,
    run_parsed_generation,
    sse_bytes,
)
from .chat import normalize_anthropic_messages
from .engine import ContextLengthExceededError
from .parsers import ParsedEvent


def _stop_reason(finish: str, has_tools: bool, matched: str | None) -> str:
    if has_tools and finish != "length":
        return "tool_use"
    if matched is not None:
        return "stop_sequence"
    return "max_tokens" if finish == "length" else "end_turn"


def _err(msg: str, status: int = 400, etype: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse({"type": "error", "error": {"type": etype, "message": msg}}, status_code=status)


async def count_tokens(request: Request) -> JSONResponse:
    eng = request.app.state.engine
    if not eng.loaded or eng.formatter is None:
        return _err("No model loaded", 503, "api_error")
    try:
        body = await request.json()
        messages, tools, opts = normalize_anthropic_messages(body)
        prompt_ids, _, _ = eng.formatter.format_prompt(messages, tools=tools, store=False, **opts)
    except Exception as exc:
        return _err(str(exc))
    return JSONResponse({"input_tokens": len(prompt_ids)})


async def messages_endpoint(request: Request) -> JSONResponse | StreamingResponse:
    t0, rpath = time.monotonic(), request.url.path
    eng = request.app.state.engine
    if not eng.loaded or eng.formatter is None:
        log_request_done(request, method="POST", path=rpath, status_code=503, error="No model loaded", elapsed_s=time.monotonic() - t0)
        return _err("No model loaded", 503, "api_error")
    try:
        body = await request.json()
        if not isinstance(body, dict):
            raise ValueError("Request body must be a JSON object")
        preset_smp, preset_sys = active_preset_defaults(request)
        messages, tools, opts = normalize_anthropic_messages(body)
        prompt_ids, imgs, pmeta = eng.formatter.format_prompt(inject_system_prompt(messages, preset_sys), tools=tools, **opts)
        prepared = await request.app.state.media.prepare(imgs)
    except Exception as exc:
        log_request_done(request, method="POST", path=rpath, status_code=400, error=str(exc), elapsed_s=time.monotonic() - t0)
        return _err(str(exc))

    n_imgs = len(imgs)
    sampling = merge_sampling(body, preset_smp)
    max_tok = resolve_max_tokens(body.get("max_tokens"), preset_smp.get("max_tokens"), eng.max_context, len(prompt_ids), reserve=engine_context_reserve(eng))
    stops = parse_stops(body.get("stop_sequences"))
    mid, msg_id = active_model_id(eng), resolve_request_id(request, "msg_")

    if not body.get("stream", False):
        try:
            th, co, calls, comp, finish, matched, stats = await run_parsed_generation(
                eng, prompt_ids, pmeta, prepared, max_tokens=max_tok, sampling=sampling, stops=stops, eos_ids=None, request_id=msg_id,
            )
        except ContextLengthExceededError as exc:
            log_request_done(
                request, method="POST", path=rpath, status_code=400, stream=False,
                prompt_tokens=len(prompt_ids), images=n_imgs, elapsed_s=time.monotonic() - t0,
                error=format_context_overflow_log(exc, len(prompt_ids)),
            )
            return context_overflow_response(exc, anthropic=True)
        except Exception as exc:
            log_request_done(
                request, method="POST", path=rpath, status_code=500, stream=False,
                prompt_tokens=len(prompt_ids), images=n_imgs, elapsed_s=time.monotonic() - t0, error=str(exc),
            )
            raise
        sr = _stop_reason(finish, bool(calls), matched)
        log_request_done(
            request, method="POST", path=rpath, status_code=200, stream=False,
            prompt_tokens=len(prompt_ids), cached_tokens=int(stats.get("cached_tokens") or 0),
            prompt_ms=float(stats.get("prompt_ms") or 0.0), gen_tokens=comp,
            decode_ms=float(stats.get("decode_ms") or 0.0), finish_reason=sr,
            images=n_imgs, elapsed_s=time.monotonic() - t0,
        )
        content: list[dict[str, Any]] = []
        if th:
            content.append({"type": "thinking", "thinking": "".join(th)})
        if co:
            content.append({"type": "text", "text": "".join(co)})
        for tc in calls:
            content.append({"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.arguments})
        return JSONResponse({
            "id": msg_id, "type": "message", "role": "assistant", "model": mid, "content": content,
            "stop_reason": sr, "stop_sequence": matched,
            "usage": {"input_tokens": len(prompt_ids), "output_tokens": comp,
                      "cache_read_input_tokens": int(stats.get("cached_tokens") or 0)},
        })

    try:
        preopened = await open_engine_stream(
            eng, prompt_ids, max_tokens=max_tok, sampling=sampling,
            media_spec=prepared.media_spec or None, img_keys=prepared.img_keys or None,
            eos_ids=None, request_id=msg_id,
        )
    except ContextLengthExceededError as exc:
        prepared.cleanup()
        log_request_done(
            request, method="POST", path=rpath, status_code=400, stream=True,
            prompt_tokens=len(prompt_ids), images=n_imgs, elapsed_s=time.monotonic() - t0,
            error=format_context_overflow_log(exc, len(prompt_ids)),
        )
        return context_overflow_response(exc, anthropic=True)
    except asyncio.CancelledError:
        prepared.cleanup()
        raise
    except Exception as exc:
        prepared.cleanup()
        log_request_done(
            request, method="POST", path=rpath, status_code=500, stream=True,
            prompt_tokens=len(prompt_ids), images=n_imgs, elapsed_s=time.monotonic() - t0, error=str(exc),
        )
        return _err(str(exc), 500, "api_error")

    async def sse():
        blk_idx, blk_kind, has_tools = -1, None, False
        comp, finish_lbl, stats, err_str, done_seen = 0, "end_turn", {}, None, False

        def close_blk() -> list[bytes]:
            nonlocal blk_kind
            if blk_kind is None:
                return []
            blk_kind = None
            return [sse_bytes({"type": "content_block_stop", "index": blk_idx}, event="content_block_stop")]

        try:
            yield sse_bytes({
                "type": "message_start",
                "message": {"id": msg_id, "type": "message", "role": "assistant", "model": mid, "content": [],
                            "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": len(prompt_ids), "output_tokens": 0}},
            }, event="message_start")

            async for tag, item in iter_parsed_stream(request, eng, prompt_ids, pmeta, prepared,
                                                      max_tokens=max_tok, sampling=sampling, stops=stops, eos_ids=None,
                                                      request_id=msg_id, preopened=preopened):
                if tag == "event":
                    pe: ParsedEvent = item
                    if pe.kind in ("thinking", "content") and pe.text:
                        want = "thinking" if pe.kind == "thinking" else "text"
                        if blk_kind != want:
                            for c in close_blk():
                                yield c
                            blk_idx += 1
                            blk_kind = want
                            cb = {"type": want, want: ""}
                            yield sse_bytes({"type": "content_block_start", "index": blk_idx, "content_block": cb}, event="content_block_start")
                        dk = "thinking_delta" if want == "thinking" else "text_delta"
                        yield sse_bytes({"type": "content_block_delta", "index": blk_idx, "delta": {"type": dk, want: pe.text}}, event="content_block_delta")
                    elif pe.kind == "tool_call" and pe.tool_call:
                        has_tools = True
                        for c in close_blk():
                            yield c
                        blk_idx += 1
                        tc = pe.tool_call
                        yield sse_bytes({"type": "content_block_start", "index": blk_idx,
                                         "content_block": {"type": "tool_use", "id": tc.id, "name": tc.name, "input": {}}}, event="content_block_start")
                        yield sse_bytes({"type": "content_block_delta", "index": blk_idx,
                                         "delta": {"type": "input_json_delta", "partial_json": json.dumps(tc.arguments, ensure_ascii=False)}}, event="content_block_delta")
                        yield sse_bytes({"type": "content_block_stop", "index": blk_idx}, event="content_block_stop")
                else:
                    comp, finish, matched, stats = item
                    done_seen = True
                    sr = _stop_reason(finish, has_tools, matched)
                    finish_lbl = "cancelled" if finish == "cancelled" else sr
                    for c in close_blk():
                        yield c
                    yield sse_bytes({
                        "type": "message_delta",
                        "delta": {"stop_reason": sr, "stop_sequence": matched},
                        "usage": {"output_tokens": comp, "cache_read_input_tokens": int(stats.get("cached_tokens") or 0)},
                    }, event="message_delta")
                    yield sse_bytes({"type": "message_stop"}, event="message_stop")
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
