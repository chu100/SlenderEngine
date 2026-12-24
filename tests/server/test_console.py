"""Tests for server/console.py formatting, Windows cp1252 safety, NO_COLOR/TTY, and live server integration."""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import httpx
import pytest

from server.app import ServerConfig, create_app, parse_args
from server.chat import ChatFormatter
from server.console import ConsoleLog, resolve_log_level
from server.engine import AsyncEngineSupervisor
from tools.slender_tokenizer import BYTE_TO_UNICODE, Tokenizer

MOCK_ENGINE = str(Path(__file__).resolve().parent / "mock_engine.py")


class _TtyStringIO(io.StringIO):
    def __init__(self, *, tty: bool = True, encoding: str = "utf-8"):
        super().__init__()
        self._tty = tty
        self._encoding = encoding

    @property
    def encoding(self) -> str:
        return self._encoding

    def isatty(self) -> bool:
        return self._tty


def _build_test_tokenizer() -> Tokenizer:
    tokens: list[str] = [BYTE_TO_UNICODE[b] for b in range(256)]
    types: list[int] = [1] * 256
    for lit, ty in (("<|endoftext|>", 3), ("<|im_start|>", 3), ("<|im_end|>", 3)):
        tokens.append(lit)
        types.append(ty)
    eos = tokens.index("<|im_end|>")
    return Tokenizer(
        tokens, [], token_types=types, pre="qwen35",
        special_ids={"tokenizer.ggml.eos_token_id": eos, "tokenizer.ggml.eot_token_id": eos},
        model="gpt2",
    )


def test_resolve_log_level_and_cli_flags(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("SLENDER_SERVER_LOG", raising=False)
    assert resolve_log_level(None) == "normal"

    monkeypatch.setenv("SLENDER_SERVER_LOG", "verbose")
    assert resolve_log_level(None) == "verbose"
    assert resolve_log_level("quiet") == "quiet"

    monkeypatch.setenv("SLENDER_SERVER_LOG", "invalid")
    assert resolve_log_level(None) == "normal"

    assert parse_args([]).log_level is None
    assert parse_args(["-q"]).log_level == "quiet"
    assert parse_args(["--quiet"]).log_level == "quiet"
    assert parse_args(["-v"]).log_level == "verbose"
    assert parse_args(["--verbose"]).log_level == "verbose"


def test_normal_level_forwards_startup_signal_lines():
    # Lines an operator uses to verify a tuned build (table loaded, draft
    # head) must survive the default "normal" level, not only "verbose".
    stream = _TtyStringIO(tty=False)
    c = ConsoleLog("normal", stream=stream)
    assert c.forward_engine_line(
        "prefill gemm: hipBLASLt tuning enabled (N rows, gfx11xx, version N)")
    assert c.forward_engine_line("slenderengine: draft head over N tokens")
    assert not c.forward_engine_line("some routine engine chatter")


def test_ansi_color_tty_and_no_color(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("NO_COLOR", raising=False)

    # Non-TTY never emits ANSI
    non_tty = _TtyStringIO(tty=False)
    c_plain = ConsoleLog("normal", stream=non_tty)
    c_plain.print_engine_ready({"model": "Qwen4", "max_context": 8192}, 1.5)
    assert "\x1b[" not in non_tty.getvalue()

    # TTY without NO_COLOR emits ANSI
    tty = _TtyStringIO(tty=True)
    c_color = ConsoleLog("normal", stream=tty)
    c_color.print_engine_ready({"model": "Qwen4", "max_context": 8192}, 1.5)
    assert "\x1b[" in tty.getvalue()

    # TTY with NO_COLOR=1 never emits ANSI
    monkeypatch.setenv("NO_COLOR", "1")
    tty_nc = _TtyStringIO(tty=True)
    c_nc = ConsoleLog("normal", stream=tty_nc)
    c_nc.print_engine_ready({"model": "Qwen4", "max_context": 8192}, 1.5)
    assert "\x1b[" not in tty_nc.getvalue()


def test_cp1252_and_ascii_streams_never_raise_unicode_encode_error(tmp_path: Path):
    for enc in ("cp1252", "ascii"):
        raw = io.BytesIO()
        stream = io.TextIOWrapper(raw, encoding=enc, errors="strict")
        con = ConsoleLog("verbose", stream=stream, color=False)

        cfg = ServerConfig(
            host="127.0.0.1",
            port=8080,
            model_dirs=[str(tmp_path)],
            presets_file=str(tmp_path / "presets.json"),
            web_dir=None,
        )
        con.print_startup_banner("127.0.0.1", 8080, cfg, 0, None)
        con.print_engine_launch(
            ["slenderengine.exe", "--model", "Qwen4 — 4×16GB 🚀 日本語.gguf"],
            {"model": "Qwen4 — 4×16GB 🚀 日本語.gguf", "max_context": 65536, "kv": "int8"},
            {"name": "Qwen4 — 4×16GB 🚀 日本語", "quant": "Q4_K_M", "arch": "qwen4exp"},
            preset_name="日本語-preset",
        )
        con.forward_engine_line("slenderengine: auto: VRAM 14.9/16.0 GiB — ready ✓ 🚀")
        con.print_engine_ready(
            {
                "model": "Qwen4 — 4×16GB 🚀",
                "quant": "Q4_K_M",
                "arch": "qwen4exp",
                "max_context": 262144,
                "vram": {"used_mib": 15258, "total_mib": 16384},
                "vision_inproc": True,
                "batch_slots": 4,
                "spec": "dflash2",
            },
            14.2,
        )
        con.print_engine_event("error", "failed loading 日本語モデル 🚀")
        con.print_request_done(
            "POST", "/v1/chat/completions", 400, error="bad prompt — 🚀 日本語", elapsed_s=0.05,
        )
        stream.flush()
        text = raw.getvalue().decode(enc)
        assert "SlenderEngine Server" in text
        # Non-UTF-8 uses ASCII fallback separators (no middle-dot or box-drawing rule)
        assert "\u2500" not in text
        assert "--" in text


def test_startup_banner_contents(tmp_path: Path):
    web_dir = tmp_path / "web"
    web_dir.mkdir()

    # 1. Open, no initial model
    buf = io.StringIO()
    con = ConsoleLog("normal", stream=buf, color=False)
    cfg = ServerConfig(
        host="127.0.0.1", port=8080, api_key=None,
        model_dirs=["models/"], presets_file="/tmp/presets.json", web_dir=str(web_dir),
    )
    con.print_startup_banner("127.0.0.1", 8080, cfg, 3, str(web_dir))
    out = buf.getvalue()
    assert "SlenderEngine Server" in out
    assert "http://127.0.0.1:8080" in out
    assert "http://127.0.0.1:8080/" in out
    assert "/v1/chat/completions" in out
    assert "/v1/messages" in out
    assert "/v1/responses" in out
    assert "/v1/status" in out
    assert "open" in out
    assert "models/" in out
    assert "/tmp/presets.json (3 presets)" in out
    assert "No model loaded" in out

    # 2. Protected with api_key and active preset
    buf2 = io.StringIO()
    con2 = ConsoleLog("normal", stream=buf2, color=False)
    cfg2 = ServerConfig(
        host="0.0.0.0", port=9000, api_key="secret",
        presets_file="/tmp/p.json", initial_preset="qwen4", web_dir=None,
    )
    con2.print_startup_banner("0.0.0.0", 9000, cfg2, 1, None)
    out2 = buf2.getvalue()
    assert "http://0.0.0.0:9000" in out2
    assert "Bearer / x-api-key required" in out2
    assert "(1 preset)" in out2
    assert "preset 'qwen4'" in out2
    assert "disabled" in out2


def test_engine_launch_and_verbose_argv():
    argv = ["build/slenderengine", "--serve", "--model", "models/Qwen4.gguf", "--max-context", "262144"]
    cfg = {
        "model": "models/Qwen4.gguf",
        "max_context": 262144,
        "kv": "int8",
        "gpu": "0,1",
        "tp": "auto",
        "tp_weights": "56,44",
        "draft": "pack/qwen4-dflash2-q4_0.pack",
        "mtp": "models/mtp.gguf",
        "spec": 4,
        "lora": ["adapters/code.gguf:0.8"],
        "mmproj": "models/mmproj-F16.gguf",
        "batch": 4,
        "batch_mtp": True,
        "resident_experts": True,
    }
    meta = {"name": "Qwen4-35B-A3B", "quant": "Q4_K_M", "arch": "qwen4exp"}

    # Normal mode: summary without full cmd line
    buf_n = io.StringIO()
    ConsoleLog("normal", stream=buf_n, color=False).print_engine_launch(argv, cfg, meta, preset_name="qwen4")
    out_n = buf_n.getvalue()
    assert "[engine] loading Qwen4-35B-A3B (Q4_K_M \u00b7 qwen4exp) via slenderengine" in out_n
    for tok in (
        "preset=qwen4", "ctx=262,144", "kv=int8", "gpu=0,1", "tp=auto", "tp_weights=56,44",
        "draft=qwen4-dflash2-q4_0.pack", "mtp=mtp.gguf", "spec=4", "lora=code.gguf:0.8",
        "mmproj=mmproj-F16.gguf", "batch=4+mtp", "resident_experts",
    ):
        assert tok in out_n
    assert "cmd:" not in out_n

    # Verbose mode: includes full command line
    buf_v = io.StringIO()
    ConsoleLog("verbose", stream=buf_v, color=False).print_engine_launch(argv, cfg, meta)
    out_v = buf_v.getvalue()
    assert "cmd: build/slenderengine --serve --model models/Qwen4.gguf --max-context 262144" in out_v


def test_forward_engine_line_filtering_and_levels():
    signal_lines = [
        "slenderengine: auto: kv=int8 ctx=262144",
        "loading weights 50%",
        "VRAM budget: 14.9/16.0 GiB",
        "resident experts pinned in RAM",
        "expert cache: 40x256 slots",
        "DFlash2 drafter attached",
        "MTP layer loaded",
        "LoRA adapter stacked (scale=0.8)",
        "vision inproc initialized",
        "mmproj loaded from sibling",
        "asymmetric TP split 56/44",
        "TP4 P2P enabled",
        "CUDA graphs captured (16)",
        "engine ready",
        "error: bad header",
        "failed to allocate buffer",
        "warning: low headroom",
    ]
    noise_line = "debug tick 0x1a2b3c4d internal offset 99"

    # Normal mode: keeps all signal lines, drops noise
    buf_n = io.StringIO()
    con_n = ConsoleLog("normal", stream=buf_n, color=False)
    for ln in signal_lines:
        assert con_n.forward_engine_line(ln) is True
    assert con_n.forward_engine_line(noise_line) is False
    assert con_n.forward_engine_line("   ") is False
    out_n = buf_n.getvalue()
    assert noise_line not in out_n
    assert "[engine] DFlash2 drafter attached" in out_n

    # Verbose mode: forwards everything non-empty
    buf_v = io.StringIO()
    con_v = ConsoleLog("verbose", stream=buf_v, color=False)
    assert con_v.forward_engine_line(noise_line) is True
    assert f"[engine] {noise_line}" in buf_v.getvalue()

    # Quiet mode: suppresses all forwarded stderr
    buf_q = io.StringIO()
    con_q = ConsoleLog("quiet", stream=buf_q, color=False)
    assert con_q.forward_engine_line(signal_lines[0]) is False
    assert buf_q.getvalue() == ""


def test_ready_line_and_events_and_quiet_mode():
    buf = io.StringIO()
    con = ConsoleLog("normal", stream=buf, color=False)
    con.print_engine_ready(
        {
            "model": "Qwen4-35B-A3B",
            "quant": "Q4_K_M",
            "arch": "qwen4exp",
            "max_context": 262144,
            "vram": {"used_mib": 15258, "total_mib": 16384},
            "vision_inproc": True,
            "batch_slots": 4,
            "launch_config": {"draft": "pack/qwen4-dflash2-q4_0.pack"},
        },
        14.2,
    )
    line = buf.getvalue().strip()
    assert line == (
        "[ready] Qwen4-35B-A3B (Q4_K_M \u00b7 qwen4exp) in 14.2s"
        " | ctx 262,144 | VRAM 14.9/16.0 GiB | vision=inproc (0 MiB idle) | batch=4 | spec=dflash2"
    )

    # Warming RAM complement banner: never shows "VRAM arena 0.0 GiB", shows warming state & VRAM cache
    buf_w = io.StringIO()
    con_w = ConsoleLog("normal", stream=buf_w, color=False)
    con_w.print_engine_ready(
        {
            "model": "Qwen4-35B-A3B",
            "max_context": 65536,
            "vram": {"arena_mib": 0, "expert_cache_mib": 6144, "free_mib": 1536},
            "warming": True,
        },
        5.0,
    )
    line_w = buf_w.getvalue().strip()
    assert "VRAM arena 0.0 GiB" not in line_w
    assert "VRAM cache 6.0 GiB (1.5 GiB free)" in line_w
    assert "warming RAM complement" in line_w

    # Zero arena_mib without expert_cache_mib falls back to free VRAM only (never 0.0 GiB arena)
    buf_z = io.StringIO()
    con_z = ConsoleLog("normal", stream=buf_z, color=False)
    con_z.print_engine_ready(
        {"model": "Qwen4", "max_context": 8192, "vram": {"arena_mib": 0, "free_mib": 2048}},
        2.0,
    )
    line_z = buf_z.getvalue().strip()
    assert "VRAM arena 0.0 GiB" not in line_z
    assert "VRAM 2.0 GiB free" in line_z

    # Quiet mode: suppresses normal events/banner/ready/200 requests, keeps errors and 5xx
    buf_q = io.StringIO()
    con_q = ConsoleLog("quiet", stream=buf_q, color=False)
    con_q.print_startup_banner("127.0.0.1", 8080, ServerConfig(), 0, None)
    con_q.print_engine_launch(["slenderengine"], {"model": "m.gguf"})
    con_q.print_engine_ready({"model": "m", "max_context": 4096}, 1.0)
    con_q.print_engine_event("engine", "unloading...")
    con_q.print_request_done("POST", "/v1/chat/completions", 200, gen_tokens=10, elapsed_s=0.1)
    assert buf_q.getvalue() == ""

    con_q.print_engine_event("error", "engine crashed (code=1)")
    con_q.print_request_done("POST", "/v1/chat/completions", 503, error="No model loaded")
    out_q = buf_q.getvalue()
    assert "[error] engine crashed (code=1)" in out_q
    assert "[req] POST /v1/chat/completions 503 | No model loaded" in out_q


def test_request_done_formatting_variants():
    buf = io.StringIO()
    con = ConsoleLog("normal", stream=buf, color=False)

    # Streaming with cached prompt tokens + vision
    con.print_request_done(
        "POST", "/v1/chat/completions", 200,
        stream=True, prompt_tokens=1240, cached_tokens=1180, prompt_ms=12.448,
        gen_tokens=184, decode_ms=1092.636, finish_reason="stop", images=1, elapsed_s=1.24,
    )
    # Non-streaming without cache
    con.print_request_done(
        "POST", "/v1/messages", 200,
        stream=False, prompt_tokens=500, cached_tokens=0, prompt_ms=100.0,
        gen_tokens=50, decode_ms=500.0, finish_reason="end_turn", images=0, elapsed_s=0.61,
    )
    # Cancelled stream with partial / missing timings
    con.print_request_done(
        "POST", "/v1/responses", 200,
        stream=True, prompt_tokens=80, cached_tokens=0, prompt_ms=0.0,
        gen_tokens=5, decode_ms=0.0, finish_reason="cancelled", images=0, elapsed_s=0.12,
    )
    # Client error 400
    con.print_request_done(
        "POST", "/v1/chat/completions", 400, error="invalid_request: missing messages", elapsed_s=0.002,
    )
    # Server error 503
    con.print_request_done(
        "POST", "/v1/chat/completions", 503, error="No model loaded", elapsed_s=0.0,
    )

    lines = buf.getvalue().splitlines()
    assert lines[0] == (
        "[req] POST /v1/chat/completions 200 (stream)"
        " | prompt 1,240t (1,180 cached) @ 4,820 tok/s"
        " | gen 184t @ 168.4 tok/s | +1 img | finish=stop | 1.24s"
    )
    assert lines[1] == (
        "[req] POST /v1/messages 200"
        " | prompt 500t @ 5,000 tok/s"
        " | gen 50t @ 100.0 tok/s | finish=end_turn | 0.61s"
    )
    assert lines[2] == "[req] POST /v1/responses 200 (stream) | prompt 80t | gen 5t | finish=cancelled | 0.12s"
    assert lines[3] == "[req] POST /v1/chat/completions 400 | invalid_request: missing messages"
    assert lines[4] == "[req] POST /v1/chat/completions 503 | No model loaded"


@pytest.mark.asyncio
async def test_e2e_console_output_across_lifecycle_and_routes(tmp_path: Path):
    tok = _build_test_tokenizer()
    fmt = ChatFormatter(tok)
    eos_id = tok.ids["<|im_end|>"]
    reply_toks = ",".join(str(i) for i in tok.encode("hello!", parse_special=True))
    buf = io.StringIO()
    con = ConsoleLog("normal", stream=buf, color=False)

    eng = AsyncEngineSupervisor(console=con)
    app = create_app(ServerConfig(
        host="127.0.0.1",
        port=8080,
        presets_file=str(tmp_path / "presets.json"),
        web_dir=None,
        engine_override=eng,
        console_override=con,
    ))

    async with app.router.lifespan_context(app):
        await eng.load(
            {"model": "Qwen4-35B-A3B.gguf", "max_context": 8192, "batch": 2, "kv": "int8"},
            argv_override=[
                sys.executable, "-u", MOCK_ENGINE, "--serve",
                "--mode=slenderengine", "--ctx=8192", "--batch=2", "--vision",
                f"--reply-tokens={reply_toks}", f"--eos-id={eos_id}",
            ],
            formatter_override=fmt,
        )

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            r1 = await client.post("/v1/chat/completions", json={
                "stream": False, "messages": [{"role": "user", "content": "hi"}],
            })
            assert r1.status_code == 200

            r2 = await client.post("/v1/chat/completions", json={
                "stream": True, "messages": [{"role": "user", "content": "hi"}],
            })
            assert r2.status_code == 200

            r3 = await client.post("/v1/completions", json={"stream": False, "prompt": "hi"})
            assert r3.status_code == 200

            r4 = await client.post("/v1/responses", json={"stream": False, "input": "hi"})
            assert r4.status_code == 200

            r5 = await client.post("/v1/messages", json={
                "stream": False, "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}],
            })
            assert r5.status_code == 200

            r_bad = await client.post("/v1/chat/completions", content=b"not-json")
            assert r_bad.status_code == 400

            r_cancel = await client.post("/v1/cancel", json={})
            assert r_cancel.status_code == 200

    out = buf.getvalue()
    assert "SlenderEngine Server" in out
    assert "[engine] loading Qwen4-35B-A3B.gguf" in out
    assert "[engine] mock-engine: loading weights 50%" in out
    assert "[ready] Qwen4-35B-A3B" in out
    assert "vision=inproc (0 MiB idle)" in out
    assert "batch=2" in out
    assert "[req] POST /v1/chat/completions 200 |" in out
    assert "[req] POST /v1/chat/completions 200 (stream) |" in out
    assert "[req] POST /v1/completions 200 |" in out
    assert "[req] POST /v1/responses 200 |" in out
    assert "[req] POST /v1/messages 200 |" in out
    assert "[req] POST /v1/chat/completions 400 |" in out
    assert "[cancel] cancelled 0 active request(s)" in out
    assert "[engine] unloading..." in out
    assert "[engine] unloaded (VRAM freed)" in out
