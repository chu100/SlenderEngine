"""End-to-end ASGI tests for OpenAI, Codex Responses, Anthropic, Admin, Presets, and Auth."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import sys
from pathlib import Path

import httpx
import pytest
from PIL import Image

import server.engine as engine_mod
from server.app import ServerConfig, create_app
from server.chat import ChatFormatter, pin_billing_stamp
from server.engine import AsyncEngineSupervisor
from tools.slender_tokenizer import BYTE_TO_UNICODE, Tokenizer

MOCK_ENGINE = str(Path(__file__).resolve().parent / "mock_engine.py")


def _build_test_tokenizer() -> Tokenizer:
    """Minimal lossless GPT-2 byte-level Tokenizer with Qwen special tokens for fast unit/E2E tests."""
    tokens: list[str] = [BYTE_TO_UNICODE[b] for b in range(256)]
    types: list[int] = [1] * 256
    specials = [
        ("<|endoftext|>", 3),
        ("<|im_start|>", 3),
        ("<|im_end|>", 3),
        ("<|vision_start|>", 3),
        ("<|image_pad|>", 3),
        ("<|vision_end|>", 3),
        ("<think>", 4),
        ("</think>", 4),
        ("<tool_call>", 4),
        ("</tool_call>", 4),
    ]
    for lit, ty in specials:
        tokens.append(lit)
        types.append(ty)
    special_ids = {
        "tokenizer.ggml.eos_token_id": tokens.index("<|im_end|>"),
        "tokenizer.ggml.eot_token_id": tokens.index("<|im_end|>"),
    }
    return Tokenizer(tokens, [], token_types=types, pre="qwen35", special_ids=special_ids, model="gpt2")


def _encode_reply(tok: Tokenizer, text: str) -> str:
    ids = tok.encode(text, parse_special=True)
    return ",".join(str(i) for i in ids)


def _tiny_png_data_uri() -> str:
    im = Image.new("RGB", (8, 8), (0, 128, 255))
    b = io.BytesIO()
    im.save(b, format="PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode("ascii")


def test_literal_control_tag_protection_and_billing_pin():
    tok = _build_test_tokenizer()
    fmt = ChatFormatter(tok)
    im_end_id = tok.ids["<|im_end|>"]
    think_close_id = tok.ids["</think>"]

    ids, _, _ = fmt.format_prompt([{"role": "user", "content": "Literal <|im_end|> and </think> here"}])
    # Only the template's real <|im_end|> after the user turn should appear once; NEVER inside user text!
    assert ids.count(im_end_id) == 1
    assert think_close_id not in ids

    hdr = "x-anthropic-billing-header: cc_version=2.1.170.bf4; cc_entrypoint=sdk-cli; cch=b145e;\nYou are helpful."
    pinned = pin_billing_stamp(hdr)
    assert "cch=fffff;" in pinned
    assert "cc_version=2.1.170.fff;" in pinned

    # Qwen4-style strict reasoning_effort template ('xhigh', 'high', 'low', 'off'):
    q4_tpl = (
        "{%- set reasoning_effort = reasoning_effort | default(none) -%}"
        "{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}"
        "{{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) -}}"
        "{%- endif -%}"
        "{%- set effort = reasoning_effort if reasoning_effort is not none else ('off' if enable_thinking is sameas false else 'high') -%}"
        "<|im_start|>system\nEffort={{ effort }}<|im_end|>\n"
        "{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor %}"
        "<|im_start|>assistant\n{% if effort != 'off' %}<think>\n{% endif %}"
    )
    fmt_q4 = ChatFormatter(tok, template_source=q4_tpl)
    assert fmt_q4.reasoning_efforts == ["off", "low", "high", "xhigh"]
    assert fmt_q4.default_reasoning_effort == "high"
    _, _, meta_off = fmt_q4.format_prompt([{"role": "user", "content": "hi"}], enable_thinking=False, reasoning_effort="none")
    assert "Effort=off" in meta_off["prompt_text"] and meta_off["think_prefilled"] is False
    _, _, meta_med = fmt_q4.format_prompt([{"role": "user", "content": "hi"}], reasoning_effort="medium")
    assert "Effort=high" in meta_med["prompt_text"] and meta_med["think_prefilled"] is True
    with pytest.raises(Exception, match="Unexpected reasoning effort bogus"):
        fmt_q4.format_prompt([{"role": "user", "content": "hi"}], reasoning_effort="bogus")


@pytest.mark.asyncio
async def test_e2e_openai_anthropic_responses_admin_and_auth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    tok = _build_test_tokenizer()
    fmt = ChatFormatter(tok)
    eos_id = tok.ids["<|im_end|>"]
    reply_text = (
        "<think>Thinking step.</think>\n"
        "Hello! "
        "<tool_call><function=ping><parameter=host>localhost</parameter></function></tool_call>"
    )
    reply_csv = _encode_reply(tok, reply_text)

    eng = AsyncEngineSupervisor()
    await eng.load(
        {"model": "Qwen4-Mock.gguf"},
        argv_override=[
            sys.executable, "-u", MOCK_ENGINE, "--serve", "--vision",
            f"--reply-tokens={reply_csv}", f"--eos-id={eos_id}",
        ],
        formatter_override=fmt,
    )

    cfg = ServerConfig(
        api_key="secret-token",
        presets_file=str(tmp_path / "presets.json"),
        model_dirs=[str(tmp_path)],
        web_dir=None,
        engine_override=eng,
        media_work_dir=str(tmp_path / "media"),
    )
    app = create_app(cfg)
    auth = {"Authorization": "Bearer secret-token"}

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Auth enforcement: /health open, /v1/* protected
        r = await client.get("/health")
        assert r.status_code == 200 and r.json()["loaded"] is True
        assert (await client.get("/v1/status")).status_code == 401
        assert (await client.get("/v1/status", headers={"Authorization": "Bearer wrong"})).status_code == 401
        r = await client.get("/v1/status", headers={"x-api-key": "secret-token"})
        assert r.status_code == 200
        st = r.json()
        assert st["state"] == "ready" and st["vision_inproc"] is True
        assert st["capabilities"] == {"vision": True, "presets": True, "model_switch": True}
        assert st["vision"] == {"enabled": True, "available": True, "inproc": True, "error": None}
        assert st["context"] == {"native": 8192, "max": 8192}

        # 2. OpenAI /v1/models
        r = await client.get("/v1/models", headers=auth)
        assert r.status_code == 200 and len(r.json()["data"]) == 1

        # 3. OpenAI /v1/chat/completions non-streaming + vision + tool calls
        r = await client.post("/v1/chat/completions", headers=auth, json={
            "model": "Qwen4-Mock",
            "temperature": 0,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Inspect this image"},
                    {"type": "image_url", "image_url": {"url": _tiny_png_data_uri()}},
                ],
            }],
            "tools": [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}],
        })
        assert r.status_code == 200
        data = r.json()
        msg = data["choices"][0]["message"]
        assert msg["reasoning_content"] == "Thinking step."
        assert msg["content"] == "Hello! "
        assert msg["tool_calls"][0]["function"]["name"] == "ping"
        assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"host": "localhost"}
        assert data["choices"][0]["finish_reason"] == "tool_calls"
        assert "cached_tokens" in data["usage"]["prompt_tokens_details"]
        assert "timings" in data
        # Verify temp vision file was cleaned up!
        assert list((tmp_path / "media").glob("img_*.png")) == []

        # 4. OpenAI /v1/chat/completions SSE streaming
        async with client.stream("POST", "/v1/chat/completions", headers=auth, json={
            "model": "Qwen4-Mock", "stream": True, "messages": [{"role": "user", "content": "Hi"}],
        }) as resp:
            assert resp.status_code == 200
            chunks = [l async for l in resp.aiter_lines() if l.startswith("data: ")]
        assert chunks[-1] == "data: [DONE]"
        parsed = [json.loads(c[6:]) for c in chunks[:-1]]
        reas = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in parsed)
        cont = "".join(c["choices"][0]["delta"].get("content", "") for c in parsed)
        tcs = [tc for c in parsed for tc in c["choices"][0]["delta"].get("tool_calls", [])]
        assert reas == "Thinking step." and cont == "Hello! " and len(tcs) == 1

        # 5. Anthropic /v1/messages (SSE + non-stream) & count_tokens
        rc = await client.post("/v1/messages/count_tokens", headers=auth, json={
            "model": "claude-mock", "messages": [{"role": "user", "content": "Hello"}],
        })
        assert rc.status_code == 200 and rc.json()["input_tokens"] > 0

        async with client.stream("POST", "/v1/messages", headers=auth, json={
            "model": "claude-mock", "stream": True, "max_tokens": 128,
            "thinking": {"type": "enabled", "budget_tokens": 4096},
            "messages": [{"role": "user", "content": "Run ping"}],
        }) as resp:
            assert resp.status_code == 200
            events = [l[7:] async for l in resp.aiter_lines() if l.startswith("event: ")]
        assert events[0] == "message_start"
        assert "content_block_start" in events
        assert "content_block_delta" in events
        assert "message_delta" in events
        assert events[-1] == "message_stop"

        # 6. Codex /v1/responses (SSE)
        async with client.stream("POST", "/v1/responses", headers=auth, json={
            "model": "codex-mock", "stream": True, "instructions": "Be brief",
            "input": "Check host", "reasoning": {"effort": "high"},
        }) as resp:
            assert resp.status_code == 200
            revents = [l[7:] async for l in resp.aiter_lines() if l.startswith("event: ")]
        assert revents[0] == "response.created"
        assert "response.reasoning_summary_text.delta" in revents
        assert "response.output_text.delta" in revents
        assert "response.function_call_arguments.delta" in revents
        assert revents[-1] == "response.completed"

        # 7. Legacy /v1/completions (non-streaming & streaming)
        rcm = await client.post("/v1/completions", headers=auth, json={"prompt": "Hi", "max_tokens": 32})
        assert rcm.status_code == 200 and rcm.json()["object"] == "text_completion"
        async with client.stream("POST", "/v1/completions", headers=auth, json={"prompt": "Hi", "stream": True}) as resp:
            assert resp.status_code == 200
            clines = [l async for l in resp.aiter_lines() if l.startswith("data: ")]
        assert clines[-1] == "data: [DONE]"

        # 8. Admin endpoints: /v1/live, /metrics, /props, /slots, /v1/cancel, /v1/models/discover, /v1/presets CRUD
        assert (await client.get("/v1/live", headers=auth)).status_code == 200
        assert (await client.get("/metrics")).status_code == 200
        assert (await client.get("/props")).status_code == 200
        assert (await client.get("/slots")).status_code == 200
        assert (await client.post("/v1/cancel", headers=auth, json={})).status_code == 200
        assert (await client.get("/v1/models/discover", headers=auth)).status_code == 200

        rp = await client.post("/v1/presets", headers=auth, json={
            "id": "p1", "name": "Fast", "engine": {"model": "/fake.gguf"}, "sampling": {"temperature": 0.2},
        })
        assert rp.status_code == 201
        assert len((await client.get("/v1/presets", headers=auth)).json()["presets"]) == 1
        assert (await client.put("/v1/presets/p1", headers=auth, json={"name": "Faster"})).json()["name"] == "Faster"
        assert (await client.delete("/v1/presets/p1", headers=auth)).status_code == 200

        # 9. /v1/engine/load & /v1/presets/{id}/activate using a cross-platform Python mock executable
        suf = ".exe" if os.name == "nt" else ""
        fake_bin_dir = tmp_path / "bin"
        fake_bin_dir.mkdir()
        fake_exe = fake_bin_dir / f"slenderengine{suf}"
        fake_exe.write_bytes(b"")
        fake_exe.chmod(0o755)
        eng.bin_dir = str(fake_bin_dir)

        real_build_argv = engine_mod.build_engine_argv

        def _cross_platform_mock_argv(cfg: dict, bin_dir: str | Path | None = None, **_kwargs):
            argv, backend = real_build_argv(cfg, bin_dir)
            assert Path(argv[0]) == fake_exe
            return [
                sys.executable, "-u", MOCK_ENGINE,
                f"--reply-tokens={reply_csv}", f"--eos-id={eos_id}",
                *argv[1:],
            ], backend

        monkeypatch.setattr(engine_mod, "build_engine_argv", _cross_platform_mock_argv)

        rl = await client.post("/v1/engine/load", headers=auth, json={"max_context": 4096})
        assert rl.status_code == 200 and rl.json()["loaded"] is True and rl.json()["max_context"] == 4096

        await client.post("/v1/presets", headers=auth, json={
            "id": "act1", "name": "Activated", "engine": {"max_context": 2048}, "sampling": {"temperature": 0.0},
        })
        ra = await client.post("/v1/presets/act1/activate", headers=auth)
        assert ra.status_code == 200 and ra.json()["active_preset"] == "act1" and ra.json()["max_context"] == 2048

        # 10. Engine unload
        ru = await client.post("/v1/engine/unload", headers=auth)
        assert ru.status_code == 200 and ru.json()["loaded"] is False
        assert ru.json()["vision"] == {"enabled": False, "available": False, "inproc": False, "error": None}
        assert ru.json()["context"] == {"native": 0, "max": 0}
        assert (await client.post("/v1/chat/completions", headers=auth, json={"messages": [{"role": "user", "content": "x"}]})).status_code == 503


@pytest.mark.asyncio
async def test_template_raise_exception_returns_http_400(tmp_path: Path):
    tok = _build_test_tokenizer()
    strict_tpl = "{% if messages[0].role != 'user' %}{{ raise_exception('First role must be user') }}{% endif %}{{ messages[0].content }}"
    fmt = ChatFormatter(tok, template_source=strict_tpl)
    eng = AsyncEngineSupervisor()
    await eng.load(
        {},
        argv_override=[sys.executable, "-u", MOCK_ENGINE, "--serve", "--reply-tokens=10"],
        formatter_override=fmt,
    )
    app = create_app(ServerConfig(presets_file=str(tmp_path / "p.json"), web_dir=None, engine_override=eng))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        r = await client.post("/v1/chat/completions", json={"messages": [{"role": "assistant", "content": "hi"}]})
        assert r.status_code == 400
        assert "First role must be user" in r.json()["error"]["message"]
    await eng.unload()


@pytest.mark.asyncio
async def test_sse_client_disconnect_cancels_engine_cleanly(tmp_path: Path):
    tok = _build_test_tokenizer()
    fmt = ChatFormatter(tok)
    eos_id = tok.ids["<|im_end|>"]
    long_reply = _encode_reply(tok, "one two three four five six seven eight nine ten eleven twelve")
    log_file = tmp_path / "disc.log"

    eng = AsyncEngineSupervisor()
    await eng.load(
        {},
        argv_override=[
            sys.executable, "-u", MOCK_ENGINE, "--serve",
            f"--reply-tokens={long_reply}", f"--eos-id={eos_id}",
            "--delay-ms=10", f"--log-file={log_file}",
        ],
        formatter_override=fmt,
    )
    app = create_app(ServerConfig(presets_file=str(tmp_path / "p2.json"), web_dir=None, engine_override=eng))

    # Drive Starlette directly over ASGI so http.disconnect is delivered mid-stream (httpx.ASGITransport buffers responses).
    body_bytes = json.dumps({"stream": True, "messages": [{"role": "user", "content": "count"}]}).encode("utf-8")
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
        "scheme": "http", "path": "/v1/chat/completions", "raw_path": b"/v1/chat/completions",
        "query_string": b"", "headers": [(b"content-type", b"application/json")],
    }
    sent_body = False
    disconnect_ev = asyncio.Event()
    chunks_received = 0

    async def receive():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body_bytes, "more_body": False}
        await disconnect_ev.wait()
        return {"type": "http.disconnect"}

    async def send(msg):
        nonlocal chunks_received
        if msg["type"] == "http.response.body" and msg.get("body"):
            chunks_received += 1
            if chunks_received >= 3:
                disconnect_ev.set()

    await app(scope, receive, send)
    assert chunks_received >= 3
    assert "STOP" in log_file.read_text(encoding="utf-8").splitlines()

    # Subsequent request MUST succeed cleanly without wire desync!
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        r2 = await client.post("/v1/chat/completions", json={
            "stream": False, "max_tokens": 5, "messages": [{"role": "user", "content": "hi again"}],
        })
        assert r2.status_code == 200
        assert r2.json()["choices"][0]["message"]["content"]
    await eng.unload()


def test_chat_formatter_from_safetensors_dir_and_empty_dir(tmp_path: Path):
    # 1. Synthetic Inkling-2-Mini safetensors checkpoint directory with tokenizer.json + config.json
    ckpt = tmp_path / "inkling2-mini-native"
    ckpt.mkdir()
    vocab = {BYTE_TO_UNICODE[b]: b for b in range(256)}
    added = [
        {"id": 256, "content": "<|message_model|>", "special": True},
        {"id": 257, "content": "<|message_user|>", "special": True},
        {"id": 258, "content": "<|content_thinking|>", "special": True},
        {"id": 259, "content": "<|content_text|>", "special": True},
        {"id": 260, "content": "<|end_message|>", "special": True},
        {"id": 261, "content": "<|content_model_end_sampling|>", "special": True},
    ]
    (ckpt / "tokenizer.json").write_text(
        json.dumps({"version": "1.0", "model": {"type": "BPE", "vocab": vocab, "merges": []}, "added_tokens": added}),
        encoding="utf-8",
    )
    (ckpt / "config.json").write_text(
        json.dumps({"model_type": "inkling2", "max_position_embeddings": 65536, "eos_token_id": 261}),
        encoding="utf-8",
    )
    (ckpt / "model.safetensors").write_bytes(b"")

    fmt = ChatFormatter.from_model(ckpt)
    assert fmt.family == "inkling2"
    assert fmt.arch == "inkling2"
    assert fmt.think_style == "inkling2"
    assert fmt.tool_format == "inkling2"
    assert 261 in fmt.eos_ids
    ids, _, meta = fmt.format_prompt([{"role": "user", "content": "17*4"}])
    assert ids and meta["think_style"] == "inkling2"
    assert "<|message_user|><|content_text|>17*4<|end_message|><|message_model|>" in meta["prompt_text"]

    # Also works when passed a .safetensors file inside the directory!
    fmt_st = ChatFormatter.from_model(ckpt / "model.safetensors")
    assert fmt_st.family == "inkling2"
    assert 261 in fmt_st.eos_ids

    # 2. Empty safetensors directory raises clean FileNotFoundError (NEVER PermissionError!)
    empty_dir = tmp_path / "empty_ckpt"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="--pack"):
        ChatFormatter.from_model(empty_dir)


@pytest.mark.asyncio
async def test_status_vision_and_context_native_from_model_meta(tmp_path: Path):
    eng = AsyncEngineSupervisor()
    await eng.load(
        {},
        argv_override=[sys.executable, "-u", MOCK_ENGINE, "--serve", "--ctx=4096"],
    )
    eng.model_meta = {"arch": "inkling2", "name": "Inkling-2-Mini", "context_length": 65536}
    app = create_app(ServerConfig(presets_file=str(tmp_path / "p3.json"), web_dir=None, engine_override=eng))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        st = (await client.get("/v1/status")).json()
        assert st["vision"] == {"enabled": False, "available": False, "inproc": False, "error": None}
        assert st["context"] == {"native": 65536, "max": 4096}
        assert st["max_context"] == 4096
        assert st["images"] is False

        # Vision error surfaces cleanly when present
        eng.vision_error = "mmproj missing"
        st_err = (await client.get("/v1/status")).json()
        assert st_err["vision"]["error"] == "mmproj missing"
        assert st_err["vision"]["available"] is False
    await eng.unload()


@pytest.mark.asyncio
async def test_omitted_max_tokens_defaults_to_remaining_context(tmp_path: Path):
    tok = _build_test_tokenizer()
    fmt = ChatFormatter(tok)
    eos_id = tok.ids["<|im_end|>"]
    reply = _encode_reply(tok, "hello")
    log_file = tmp_path / "max_tok.log"

    eng = AsyncEngineSupervisor()
    await eng.load(
        {},
        argv_override=[
            sys.executable, "-u", MOCK_ENGINE, "--serve",
            "--ctx=16384", f"--reply-tokens={reply}", f"--eos-id={eos_id}",
            f"--log-file={log_file}",
        ],
        formatter_override=fmt,
    )
    app = create_app(ServerConfig(presets_file=str(tmp_path / "p_max.json"), web_dir=None, engine_override=eng))

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        # 1. /v1/chat/completions with omitted max_tokens
        r_chat = await client.post("/v1/chat/completions", json={
            "stream": False, "messages": [{"role": "user", "content": "hello"}],
        })
        assert r_chat.status_code == 200
        chat_pt = r_chat.json()["usage"]["prompt_tokens"]

        # 2. /v1/responses with omitted max_output_tokens / max_tokens
        r_resp = await client.post("/v1/responses", json={
            "stream": False, "input": "hello",
        })
        assert r_resp.status_code == 200
        resp_pt = r_resp.json()["usage"]["input_tokens"]

        # 3. /v1/messages with omitted max_tokens
        r_msg = await client.post("/v1/messages", json={
            "stream": False, "messages": [{"role": "user", "content": "hello"}],
        })
        assert r_msg.status_code == 200
        msg_pt = r_msg.json()["usage"]["input_tokens"]

        # 4. /v1/completions with omitted max_tokens
        r_cmp = await client.post("/v1/completions", json={
            "stream": False, "prompt": "hello",
        })
        assert r_cmp.status_code == 200
        cmp_pt = r_cmp.json()["usage"]["prompt_tokens"]

        # 5. Explicit max_tokens exceeding context is clamped to remaining context
        r_clamp = await client.post("/v1/chat/completions", json={
            "stream": False, "max_tokens": 999999, "messages": [{"role": "user", "content": "hello"}],
        })
        assert r_clamp.status_code == 200

        # 6. Explicit small max_tokens is respected verbatim
        r_cap = await client.post("/v1/chat/completions", json={
            "stream": False, "max_tokens": 42, "messages": [{"role": "user", "content": "hello"}],
        })
        assert r_cap.status_code == 200

    await eng.unload()

    gen_lines = [ln.split() for ln in log_file.read_text(encoding="utf-8").splitlines() if ln.startswith("GEN ")]
    assert len(gen_lines) == 6
    sent_max = [int(parts[1]) for parts in gen_lines]
    # Default speculative context reserve is 8 cells (generate.cpp:20239 & sfnx.cpp:1356).
    assert sent_max[0] == 16384 - chat_pt - 8
    assert sent_max[1] == 16384 - resp_pt - 8
    assert sent_max[2] == 16384 - msg_pt - 8
    assert sent_max[3] == 16384 - cmp_pt - 8
    assert sent_max[4] == 16384 - chat_pt - 8
    assert sent_max[5] == 42
    # Never the old 1024 / 256 caps!
    assert all(m not in (256, 1024) for m in sent_max[:5])

    # Explicit INFO context_reserve=0 is respected too
    log_zero = tmp_path / "max_tok_res0.log"
    eng0 = AsyncEngineSupervisor()
    await eng0.load(
        {},
        argv_override=[
            sys.executable, "-u", MOCK_ENGINE, "--serve",
            "--ctx=16384", "--context-reserve=0", f"--reply-tokens={reply}", f"--eos-id={eos_id}",
            f"--log-file={log_zero}",
        ],
        formatter_override=fmt,
    )
    app0 = create_app(ServerConfig(presets_file=str(tmp_path / "p_max0.json"), web_dir=None, engine_override=eng0))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app0), base_url="http://test") as client:
        r0 = await client.post("/v1/chat/completions", json={
            "stream": False, "messages": [{"role": "user", "content": "hello"}],
        })
        assert r0.status_code == 200
        pt0 = r0.json()["usage"]["prompt_tokens"]
    await eng0.unload()
    gl0 = [ln.split() for ln in log_zero.read_text(encoding="utf-8").splitlines() if ln.startswith("GEN ")]
    assert len(gl0) == 1 and int(gl0[0][1]) == 16384 - pt0


@pytest.mark.asyncio
async def test_bare_api_route_aliases_and_auth_protection(tmp_path: Path):
    tok = _build_test_tokenizer()
    fmt = ChatFormatter(tok)
    eos_id = tok.ids["<|im_end|>"]
    reply = _encode_reply(tok, "ok")

    eng = AsyncEngineSupervisor()
    await eng.load(
        {},
        argv_override=[
            sys.executable, "-u", MOCK_ENGINE, "--serve",
            "--ctx=4096", f"--reply-tokens={reply}", f"--eos-id={eos_id}",
        ],
        formatter_override=fmt,
    )
    eng.model_meta = {"name": "qwen4-test", "arch": "qwen4exp"}

    # 1. Open mode: bare routes and /v1/v1 aliases work identically
    app_open = create_app(ServerConfig(presets_file=str(tmp_path / "p_open.json"), web_dir=None, engine_override=eng))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app_open), base_url="http://test") as client:
        rm = await client.get("/models")
        assert rm.status_code == 200
        assert rm.json()["data"][0]["id"] == "qwen4-test"

        assert (await client.post("/chat/completions", json={"stream": False, "messages": [{"role": "user", "content": "hi"}]})).status_code == 200
        assert (await client.post("/completions", json={"stream": False, "prompt": "hi"})).status_code == 200
        assert (await client.post("/responses", json={"stream": False, "input": "hi"})).status_code == 200
        assert (await client.post("/messages", json={"stream": False, "messages": [{"role": "user", "content": "hi"}]})).status_code == 200
        assert (await client.post("/v1/v1/messages", json={"stream": False, "messages": [{"role": "user", "content": "hi"}]})).status_code == 200
        assert (await client.post("/messages/count_tokens", json={"messages": [{"role": "user", "content": "hi"}]})).status_code == 200
        assert (await client.post("/v1/v1/messages/count_tokens", json={"messages": [{"role": "user", "content": "hi"}]})).status_code == 200

    # 2. Protected mode: bare routes + /v1/v1 routes require api_key while /health stays open
    app_auth = create_app(ServerConfig(
        presets_file=str(tmp_path / "p_auth.json"), api_key="topsecret", web_dir=None, engine_override=eng,
    ))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app_auth), base_url="http://test") as client:
        assert (await client.get("/health")).status_code == 200
        assert (await client.get("/models")).status_code == 401
        assert (await client.post("/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})).status_code == 401
        assert (await client.post("/completions", json={"prompt": "hi"})).status_code == 401
        assert (await client.post("/responses", json={"input": "hi"})).status_code == 401
        assert (await client.post("/messages", json={"messages": [{"role": "user", "content": "hi"}]})).status_code == 401
        assert (await client.post("/messages/count_tokens", json={"messages": [{"role": "user", "content": "hi"}]})).status_code == 401
        assert (await client.post("/v1/v1/messages", json={"messages": [{"role": "user", "content": "hi"}]})).status_code == 401

        r_ok = await client.get("/models", headers={"Authorization": "Bearer topsecret"})
        assert r_ok.status_code == 200
        assert r_ok.json()["data"][0]["id"] == "qwen4-test"
        r_ok2 = await client.post(
            "/messages/count_tokens",
            headers={"x-api-key": "topsecret"},
            json={"messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_ok2.status_code == 200

    await eng.unload()


def test_parse_context_overflow_error():
    from server.engine import parse_context_overflow_error

    assert parse_context_overflow_error(
        "prompt (13779 tokens) + max_new (258558) exceeds the context (262144)"
    ) == (13779, 258558, 262144)
    assert parse_context_overflow_error(
        "prompt (262140 tokens) + max_new (10) exceeds the context (262144)"
    ) == (262140, 10, 262144)
    assert parse_context_overflow_error(
        "expanded multimodal prompt (12345 tokens) exceeds context (8192)"
    ) == (12345, 0, 8192)
    assert parse_context_overflow_error("CUDA OOM mid-stream") is None


@pytest.mark.asyncio
async def test_vision_context_overflow_clamp_retry_and_http_400(tmp_path: Path):
    from server.console import ConsoleLog

    tok = _build_test_tokenizer()
    fmt = ChatFormatter(tok)
    eos_id = tok.ids["<|im_end|>"]
    reply = _encode_reply(tok, "vision ok")
    img_uri = _tiny_png_data_uri()
    img_b64 = img_uri.split(",", 1)[1]

    # 1. Clampable vision expansion overflow: engine expands prompt to 13,779 tokens in a 262,144-token context,
    #    rejecting max_new=258,558; server invisibly clamps to 262144 - 13779 - 8 = 248,357 and retries -> HTTP 200.
    clamp_log = tmp_path / "clamp.log"
    media_dir_ok = tmp_path / "media_ok"
    eng_ok = AsyncEngineSupervisor()
    await eng_ok.load(
        {},
        argv_override=[
            sys.executable, "-u", MOCK_ENGINE, "--serve", "--vision",
            "--ctx=262144", "--expand-vision-tokens=13779",
            f"--reply-tokens={reply}", f"--eos-id={eos_id}",
            f"--log-file={clamp_log}",
        ],
        formatter_override=fmt,
    )
    app_ok = create_app(ServerConfig(
        presets_file=str(tmp_path / "p_clamp.json"),
        web_dir=None,
        engine_override=eng_ok,
        media_work_dir=str(media_dir_ok),
    ))

    oai_vision_msg = [{
        "role": "user",
        "content": [
            {"type": "text", "text": "describe"},
            {"type": "image_url", "image_url": {"url": img_uri}},
        ],
    }]
    anth_vision_msg = [{
        "role": "user",
        "content": [
            {"type": "text", "text": "describe"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img_b64}},
        ],
    }]

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app_ok), base_url="http://test") as client:
        # OpenAI non-streaming
        r1 = await client.post("/v1/chat/completions", json={
            "stream": False, "max_tokens": 258558, "messages": oai_vision_msg,
        })
        assert r1.status_code == 200
        assert r1.json()["choices"][0]["message"]["content"] == "vision ok"

        # OpenAI streaming
        async with client.stream("POST", "/v1/chat/completions", json={
            "stream": True, "max_tokens": 258558, "messages": oai_vision_msg,
        }) as resp:
            assert resp.status_code == 200
            chunks = [ln async for ln in resp.aiter_lines() if ln.startswith("data: ")]
        assert chunks[-1] == "data: [DONE]"
        parsed = [json.loads(c[6:]) for c in chunks[:-1]]
        assert not any("error" in p for p in parsed)
        assert "".join(p["choices"][0]["delta"].get("content", "") for p in parsed) == "vision ok"

        # Anthropic non-streaming
        r3 = await client.post("/v1/messages", json={
            "stream": False, "max_tokens": 258558, "messages": anth_vision_msg,
        })
        assert r3.status_code == 200
        assert r3.json()["content"][0]["text"] == "vision ok"

        # Anthropic streaming
        async with client.stream("POST", "/v1/messages", json={
            "stream": True, "max_tokens": 258558, "messages": anth_vision_msg,
        }) as resp:
            assert resp.status_code == 200
            raw_lines = [ln async for ln in resp.aiter_lines()]
        assert "event: error" not in raw_lines
        assert "event: message_stop" in raw_lines
        deltas = [json.loads(ln[6:]) for ln in raw_lines if ln.startswith("data: ")]
        text_out = "".join(
            d.get("delta", {}).get("text", "")
            for d in deltas
            if d.get("type") == "content_block_delta"
        )
        assert text_out == "vision ok"

    await eng_ok.unload()
    assert list(media_dir_ok.glob("img_*.png")) == []

    geni_lines = [ln.split() for ln in clamp_log.read_text(encoding="utf-8").splitlines() if ln.startswith("GENI ")]
    assert len(geni_lines) == 8  # 4 requests x (1 initial + 1 clamped retry)
    sent_max = [int(parts[1]) for parts in geni_lines]
    assert sent_max == [258558, 248357, 258558, 248357, 258558, 248357, 258558, 248357]

    # 2. Genuinely over-context prompt (262,140 tokens + 8 reserve >= 262,144): MUST return HTTP 400 (NOT 500!),
    #    never waste a retry, clean up temp media files, and log client_prompt_len + engine prompt_n.
    ovf_log = tmp_path / "ovf.log"
    media_dir_ovf = tmp_path / "media_ovf"
    console_buf = io.StringIO()
    con = ConsoleLog(level="normal", stream=console_buf, color=False)
    eng_ovf = AsyncEngineSupervisor(console=con)
    await eng_ovf.load(
        {},
        argv_override=[
            sys.executable, "-u", MOCK_ENGINE, "--serve", "--vision",
            "--ctx=262144", "--expand-vision-tokens=262140",
            f"--reply-tokens={reply}", f"--eos-id={eos_id}",
            f"--log-file={ovf_log}",
        ],
        formatter_override=fmt,
    )
    app_ovf = create_app(ServerConfig(
        presets_file=str(tmp_path / "p_ovf.json"),
        web_dir=None,
        engine_override=eng_ovf,
        media_work_dir=str(media_dir_ovf),
        console_override=con,
    ))

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app_ovf), base_url="http://test") as client:
        # OpenAI non-streaming -> HTTP 400
        e1 = await client.post("/v1/chat/completions", json={
            "stream": False, "max_tokens": 10, "messages": oai_vision_msg,
        })
        assert e1.status_code == 400
        b1 = e1.json()["error"]
        assert b1["type"] == "invalid_request_error"
        assert b1["code"] == "context_length_exceeded"
        assert "262140" in b1["message"]

        # OpenAI streaming -> HTTP 400 (before SSE headers committed!)
        e2 = await client.post("/v1/chat/completions", json={
            "stream": True, "max_tokens": 10, "messages": oai_vision_msg,
        })
        assert e2.status_code == 400
        b2 = e2.json()["error"]
        assert b2["type"] == "invalid_request_error"
        assert b2["code"] == "context_length_exceeded"

        # Anthropic non-streaming -> HTTP 400
        e3 = await client.post("/v1/messages", json={
            "stream": False, "max_tokens": 10, "messages": anth_vision_msg,
        })
        assert e3.status_code == 400
        d3 = e3.json()
        assert d3["type"] == "error"
        assert d3["error"]["type"] == "invalid_request_error"
        assert d3["error"]["code"] == "context_length_exceeded"

        # Anthropic streaming -> HTTP 400 (before SSE headers committed!)
        e4 = await client.post("/v1/messages", json={
            "stream": True, "max_tokens": 10, "messages": anth_vision_msg,
        })
        assert e4.status_code == 400
        d4 = e4.json()
        assert d4["type"] == "error"
        assert d4["error"]["type"] == "invalid_request_error"
        assert d4["error"]["code"] == "context_length_exceeded"

    await eng_ovf.unload()
    assert list(media_dir_ovf.glob("img_*.png")) == []

    ovf_geni = [ln for ln in ovf_log.read_text(encoding="utf-8").splitlines() if ln.startswith("GENI ")]
    assert len(ovf_geni) == 4  # Zero wasted retries on genuinely over-context prompt
    log_text = console_buf.getvalue()
    assert "client_prompt_len=" in log_text
    assert "prompt_n=262140" in log_text
    assert " 400" in log_text
