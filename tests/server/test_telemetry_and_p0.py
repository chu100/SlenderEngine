"""Tests for Server Analytics Telemetry & P0 API fixes."""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import httpx
import pytest

import server.api_admin as api_admin
import server.engine as engine_mod
from server.api_openai import make_timings, merge_sampling
from server.app import ServerConfig, create_app
from server.chat import ChatFormatter
from server.engine import AsyncEngineSupervisor, EngineEvent, _InFlight, format_sampling_kv
from tests.server.test_api_e2e import MOCK_ENGINE, _build_test_tokenizer, _encode_reply


def test_live_tok_per_s_window_idle_gap_purge_and_dflash_burst(monkeypatch):
    eng = AsyncEngineSupervisor()
    fake_now = [100.0]
    monkeypatch.setattr(engine_mod.time, "monotonic", lambda: fake_now[0])

    # 1. Empty requests -> instant 0.0 even if _tok_ts has recent samples
    eng._tok_ts.extend([(99.8, 1), (99.9, 1), (100.0, 1)])
    assert eng.live_tok_per_s == 0.0

    # Attach an active generating request
    req = _InFlight("r1", [1, 2, 3], asyncio.Queue(), started_at=99.0, first_token_at=99.8, last_token_at=100.0, produced=3)
    req._tok_ts.extend([99.8, 99.9, 100.0])
    eng._requests["r1"] = req

    # 2. Steady 10 tok/s within 1.5s window
    assert eng.live_tok_per_s == 10.0

    # 3. 1.5s window pruning: add an old sample at 98.0 (>1.5s before 100.0)
    eng._tok_ts.appendleft((98.0, 1))
    assert eng.live_tok_per_s == 10.0
    assert all(ts >= 98.5 for ts, _ in eng._tok_ts)

    # 4. >0.75s idle -> instant 0.0 (no stale linger!)
    fake_now[0] = 100.76
    assert eng.live_tok_per_s == 0.0
    assert eng.active_requests_snapshot()[0]["tok_s"] == 0.0

    # 5. Cross-turn gap purge: turn 1 samples at 100.0..100.2, 0.9s gap (>0.75s), turn 2 at 101.1..101.3
    eng._tok_ts.clear()
    eng._tok_ts.extend([(100.0, 1), (100.1, 1), (100.2, 1), (101.1, 1), (101.2, 1), (101.3, 1)])
    req._tok_ts.clear()
    req._tok_ts.extend([100.0, 100.1, 100.2, 101.1, 101.2, 101.3])
    req.first_token_at = 101.1
    req.last_token_at = 101.3
    req.produced = 3
    fake_now[0] = 101.3
    # Without gap purge, (6-1)/1.3 = 3.8; with >0.75s gap purge, (3-1)/0.2 = 10.0
    assert eng.live_tok_per_s == 10.0
    assert eng.active_requests_snapshot()[0]["tok_s"] == 10.0

    # 6. Fast DFlash2 burst within first 150ms (dt < 0.05s) uses fallback instead of 0.0
    eng._tok_ts.clear()
    req._tok_ts.clear()
    burst_ts = [200.000 + i * 0.001 for i in range(10)]
    for t in burst_ts:
        eng._tok_ts.append((t, 1))
        req._tok_ts.append(t)
    req.first_token_at = 200.000
    req.last_token_at = burst_ts[-1]
    req.produced = 10
    fake_now[0] = 200.020
    # dt = 0.020 < 0.05 -> fallback: 10 / max(0.05, 0.020) = 200.0 tok/s
    assert eng.live_tok_per_s == 200.0
    snap = eng.active_requests_snapshot()[0]
    assert snap["tok_s"] == 200.0
    assert snap["tok_s_mean"] == 200.0


@pytest.mark.asyncio
async def test_recent_requests_true_decode_speed_isolated_from_park_and_prefill(monkeypatch):
    eng = AsyncEngineSupervisor()
    await eng.load(
        {},
        argv_override=[sys.executable, "-u", MOCK_ENGINE, "--serve", "--reply-tokens=20,21,22,23,24", "--eos-id=2"],
    )

    # Inject a 250ms artificial delay into SSD parking after DONE to verify elapsed_ms & decode_tok_s are NOT polluted
    async def _slow_park(*_args, **_kwargs):
        await asyncio.sleep(0.25)

    monkeypatch.setattr(eng, "_maybe_park_after_done_locked", _slow_park)

    toks = []
    async for ev in eng.generate([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], max_tokens=16, eos_ids={2}):
        if ev.kind == "token":
            toks.append(ev.token_id)
    assert toks == [20, 21, 22, 23, 24]
    assert len(eng.recent_requests) == 1
    rec = eng.recent_requests[-1]
    # mock_engine emits prompt_ms=5.0, decode_ms=10.0, reuse=0 for 10 prompt tokens and 5 completion tokens
    assert rec["prompt_ms"] == 5.0
    assert rec["decode_ms"] == 10.0
    assert rec["cached_tokens"] == 0
    assert rec["prefill_tok_s"] == 2000.0  # 1000 * 10 / 5.0
    assert rec["decode_tok_s"] == 500.0    # 1000 * 5 / 10.0
    # elapsed_ms was captured BEFORE the 250ms _slow_park
    assert rec["elapsed_ms"] < 180.0
    # Totals accumulate prompt_ms, decode_ms, and fresh prompt_eval_tokens
    assert eng.totals["prompt_ms"] == 5.0
    assert eng.totals["decode_ms"] == 10.0
    assert eng.totals["prompt_eval_tokens"] == 10
    assert eng.totals["completion_tokens"] == 5
    # After turn ends, live_tok_per_s is immediately 0.0
    assert eng.live_tok_per_s == 0.0

    # Second turn reuses prefix [1..10] (10 cached, 2 fresh -> prompt_eval_tokens adds 2)
    async for _ in eng.generate([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], max_tokens=16, eos_ids={2}):
        pass
    rec2 = eng.recent_requests[-1]
    assert rec2["cached_tokens"] == 10
    assert rec2["prefill_tok_s"] == 400.0  # 1000 * 2 / 5.0
    assert eng.totals["prompt_eval_tokens"] == 12
    assert eng.totals["prompt_ms"] == 10.0
    assert eng.totals["decode_ms"] == 20.0

    await eng.unload()


@pytest.mark.asyncio
async def test_live_endpoint_rich_fields_load_progress_and_nonblocking_hw(tmp_path: Path, monkeypatch):
    eng = AsyncEngineSupervisor()
    await eng.load(
        {"model": "Qwen4-Live.gguf"},
        argv_override=[sys.executable, "-u", MOCK_ENGINE, "--serve", "--ctx=8192", "--reply-tokens=20,21,22", "--eos-id=2"],
    )
    app = create_app(ServerConfig(presets_file=str(tmp_path / "p.json"), web_dir=None, engine_override=eng))

    # Mock hardware probe to be intentionally slow (250ms) to prove stale-while-revalidate never blocks /v1/live
    probe_calls = 0
    probe_done = asyncio.Event()

    async def _slow_probe():
        nonlocal probe_calls
        probe_calls += 1
        await asyncio.sleep(0.25)
        res = {
            "cpu_percent": 12.5, "ram_used_gb": 8.0, "ram_total_gb": 64.0,
            "gpus": [{"index": 0, "name": "MockGPU", "vram_used_mib": 2048, "vram_total_mib": 24576, "util_percent": 55, "temp_c": 61}],
        }
        probe_done.set()
        return res

    monkeypatch.setattr(api_admin, "_probe_hardware_telemetry", _slow_probe)

    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            # 1. Cold /v1/live returns immediately (<100ms) while background probe runs
            t0 = time.monotonic()
            r1 = await client.get("/v1/live")
            dt1 = time.monotonic() - t0
            assert r1.status_code == 200
            assert dt1 < 0.15, f"/v1/live blocked on hardware probe ({dt1:.3f}s)"
            d1 = r1.json()
            assert d1["model"] == "Qwen4-Live"
            assert d1["max_context"] == 8192
            assert isinstance(d1["park"], dict)
            assert d1["live"]["state"] == "idle"
            assert d1["last"] == {}
            assert d1["load_progress"] == 1.0

            # Let background refresh task start, then fire concurrent calls: must NOT spawn duplicate probes
            await asyncio.sleep(0.01)
            r1b, r1c = await asyncio.gather(client.get("/v1/live"), client.get("/v1/live"))
            assert r1b.status_code == 200 and r1c.status_code == 200
            assert probe_calls == 1

            # Wait for background probe to complete, then verify cached GPU data is returned immediately
            await asyncio.wait_for(probe_done.wait(), timeout=2.0)
            await asyncio.sleep(0.01)
            r2 = await client.get("/v1/live")
            assert r2.status_code == 200
            assert r2.json()["hardware"]["gpus"][0]["name"] == "MockGPU"
            assert probe_calls == 1

            # Expire cache TTL: /v1/live returns stale GPU data IMMEDIATELY while triggering background refresh
            app.state.hw_cache["ts"] = time.monotonic() - 10.0
            probe_done.clear()
            t_stale = time.monotonic()
            r3 = await client.get("/v1/live")
            assert (time.monotonic() - t_stale) < 0.15
            assert r3.json()["hardware"]["gpus"][0]["name"] == "MockGPU"
            await asyncio.wait_for(probe_done.wait(), timeout=2.0)
            assert probe_calls == 2

            # 2. Run one generation and inspect active reading/generating snapshot + `last` summary
            async for _ in eng.generate([1, 2, 3, 4], max_tokens=16, eos_ids={2}):
                pass
            d_after = (await client.get("/v1/live")).json()
            last = d_after["last"]
            assert last["prompt_ms"] == 5.0
            assert last["decode_ms"] == 10.0
            assert last["prompt_per_second"] == 800.0
            assert last["predicted_per_second"] == 300.0
            assert last["prompt_tokens"] == 4
            assert last["cached_tokens"] == 0
            assert last["output_tokens"] == 3

            # Simulate active reading & generating states via _dispatch / _InFlight
            req_read = _InFlight("req-read", [1, 2, 3, 4, 5, 6], asyncio.Queue(), max_tokens=64, prompt_total=6)
            eng._requests["req-read"] = req_read
            eng._control_req = req_read
            eng._dispatch("RESUME 2")
            eng._dispatch("PP 3 4 2.0 1500.0")
            d_read = (await client.get("/v1/live")).json()
            assert d_read["live"]["state"] == "reading"
            assert d_read["live"]["reused"] == 2
            assert d_read["live"]["prompt_read"] == 3
            assert d_read["live"]["prompt_total"] == 4
            assert d_read["live"]["prefill_tok_s_mean"] == 1500.0
            assert d_read["active_requests"][0]["phase"] == "reading"
            assert d_read["active_requests"][0]["max_tokens"] == 64

            eng._dispatch("T 42")
            eng._dispatch("T 43")
            d_gen = (await client.get("/v1/live")).json()
            assert d_gen["live"]["state"] == "generating"
            assert d_gen["live"]["tok_s"] > 0.0
            assert d_gen["live"]["tok_s_mean"] > 0.0
            assert d_gen["active_requests"][0]["phase"] == "generating"
            eng._requests.pop("req-read", None)
            eng._control_req = None
            eng._tok_ts.clear()

            # 3. Rich load_progress while loading / unloading vs float when ready / unloaded
            orig_state = eng.state
            eng.state = "loading"
            eng.load_progress = 0.0
            eng._load_pct_seen = False
            eng.stderr_lines.clear()
            eng.stderr_lines.extend(["opening gguf", "mapping tensors"])
            st_load0 = (await client.get("/v1/status")).json()
            lv_load0 = (await client.get("/v1/live")).json()
            assert st_load0["load_progress"] == {"percent": None, "lines": ["opening gguf", "mapping tensors"]}
            assert lv_load0["load_progress"] == {"percent": None, "lines": ["opening gguf", "mapping tensors"]}

            eng.load_progress = 0.45
            eng._load_pct_seen = True
            st_load45 = (await client.get("/v1/status")).json()
            assert st_load45["load_progress"]["percent"] == 45.0
            assert st_load45["load_progress"]["lines"] == ["opening gguf", "mapping tensors"]

            eng.state = "unloading"
            st_unloading = (await client.get("/v1/status")).json()
            assert st_unloading["load_progress"]["percent"] is None
            assert isinstance(st_unloading["load_progress"]["lines"], list)
            eng.state = orig_state
            eng.load_progress = 1.0
    finally:
        if (bg := app.state.hw_cache.get("_task")) is not None and not bg.done():
            await bg
        await eng.unload()


def test_repeat_penalty_alias_and_make_timings():
    assert format_sampling_kv({"repeat_penalty": 1.15}, backend="slenderengine") == ["penalty_repeat=1.15"]
    assert format_sampling_kv({"repeat_penalty": 1.15}, backend="sfnx") == ["penalty_repeat=1.15"]
    merged = merge_sampling({"repeat_penalty": 1.2, "temperature": 0.7})
    assert merged["repeat_penalty"] == 1.2

    t = make_timings({"prompt_tokens": 120, "cached_tokens": 20, "prompt_ms": 50.0, "decode_ms": 200.0}, comp=40)
    assert t == {
        "prompt_n": 100,
        "prompt_ms": 50.0,
        "prompt_per_second": 2000.0,
        "predicted_n": 40,
        "predicted_ms": 200.0,
        "decode_ms": 200.0,
        "predicted_per_second": 200.0,
        "cached_tokens": 20,
    }
    # Explicit prompt_tokens override when stats lacks prompt_tokens
    t2 = make_timings({"cached_tokens": 10, "prompt_ms": 25.0, "decode_ms": 100.0}, comp=10, prompt_tokens=60)
    assert t2["prompt_n"] == 50
    assert t2["prompt_per_second"] == 2000.0


@pytest.mark.asyncio
async def test_x_request_id_cancel_repeat_penalty_and_stop_holdback_timings(tmp_path: Path):
    tok = _build_test_tokenizer()
    fmt = ChatFormatter(tok)
    eos_id = tok.ids["<|im_end|>"]
    reply_csv = _encode_reply(tok, "Alpha Beta STOP_NOW Gamma Delta Epsilon Zeta")
    log_file = tmp_path / "p0.log"

    eng = AsyncEngineSupervisor()
    await eng.load(
        {},
        argv_override=[
            sys.executable, "-u", MOCK_ENGINE, "--serve",
            f"--reply-tokens={reply_csv}", f"--eos-id={eos_id}",
            "--delay-ms=8", f"--log-file={log_file}",
        ],
        formatter_override=fmt,
    )
    app = create_app(ServerConfig(presets_file=str(tmp_path / "p0.json"), web_dir=None, engine_override=eng))

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        # 1. repeat_penalty forwarded on wire as penalty_repeat + X-Request-Id honored & sanitized
        r_chat = await client.post(
            "/v1/chat/completions",
            headers={"X-Request-Id": "  webui_req-01.test  "},
            json={"stream": False, "repeat_penalty": 1.18, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_chat.status_code == 200
        assert r_chat.json()["id"] == "webui_req-01.test"
        wire = log_file.read_text(encoding="utf-8")
        assert "penalty_repeat=1.18" in wire

        # X-Request-Id sanitization (cap <=128, strip invalid chars, fallback on all-invalid)
        r_san = await client.post(
            "/v1/completions",
            headers={"X-Request-Id": "bad/id with spaces;" + "a" * 200},
            json={"stream": False, "prompt": "hi"},
        )
        assert r_san.status_code == 200
        san_id = r_san.json()["id"]
        assert len(san_id) == 128 and san_id.startswith("badidwithspaces")

        r_fb = await client.post(
            "/v1/responses",
            headers={"X-Request-Id": "!!!///   "},
            json={"stream": False, "input": "hi"},
        )
        assert r_fb.status_code == 200
        assert r_fb.json()["id"].startswith("resp_")

        r_anth = await client.post(
            "/v1/messages",
            headers={"X-Request-Id": "claude-msg_99.v1"},
            json={"stream": False, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_anth.status_code == 200
        assert r_anth.json()["id"] == "claude-msg_99.v1"

        # 2. StopHoldback preserves decode_ms / prompt_ms / timings in BOTH non-stream and stream modes
        r_stop = await client.post(
            "/v1/chat/completions",
            json={"stream": False, "stop": ["STOP_NOW"], "messages": [{"role": "user", "content": "say stop"}]},
        )
        assert r_stop.status_code == 200
        d_stop = r_stop.json()
        assert d_stop["choices"][0]["message"]["content"] == "Alpha Beta "
        assert d_stop["choices"][0]["finish_reason"] == "stop"
        assert d_stop["timings"]["decode_ms"] == 10.0
        assert d_stop["timings"]["predicted_ms"] == 10.0
        assert d_stop["timings"]["predicted_per_second"] > 0.0
        assert d_stop["timings"]["prompt_ms"] == 5.0
        assert d_stop["timings"]["prompt_n"] >= 0

        async with client.stream(
            "POST", "/v1/chat/completions",
            json={"stream": True, "stop": ["STOP_NOW"], "messages": [{"role": "user", "content": "say stop stream"}]},
        ) as resp:
            assert resp.status_code == 200
            lines = [ln async for ln in resp.aiter_lines() if ln.startswith("data: ")]
        assert lines[-1] == "data: [DONE]"
        chunks = [json.loads(c[6:]) for c in lines[:-1]]
        text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        assert text == "Alpha Beta "
        final_chunk = chunks[-1]
        assert final_chunk["choices"][0]["finish_reason"] == "stop"
        assert final_chunk["timings"]["decode_ms"] == 10.0
        assert final_chunk["timings"]["predicted_ms"] == 10.0
        assert final_chunk["timings"]["predicted_per_second"] > 0.0

        # 3. POST /v1/cancel with X-Request-Id cancels an in-flight request deterministically
        cancel_id = "webui-cancel-target-42"
        started = asyncio.Event()
        orig_gen = eng.generate

        async def _watched_gen(*args, **kwargs):
            if kwargs.get("request_id") == cancel_id:
                started.set()
            async for ev in orig_gen(*args, **kwargs):
                yield ev

        eng.generate = _watched_gen  # type: ignore[method-assign]
        try:
            async def _run_req():
                return await client.post(
                    "/v1/chat/completions",
                    headers={"X-Request-Id": cancel_id},
                    json={"stream": False, "messages": [{"role": "user", "content": "long generation"}]},
                )

            req_task = asyncio.create_task(_run_req())
            await asyncio.wait_for(started.wait(), timeout=2.0)
            # Wait until request is registered in eng._requests
            for _ in range(50):
                if cancel_id in eng._requests:
                    break
                await asyncio.sleep(0.005)
            assert cancel_id in eng._requests

            rc = await client.post("/v1/cancel", json={"id": cancel_id})
            assert rc.status_code == 200
            assert rc.json() == {"cancelled": 1, "id": cancel_id}
            res_after = await asyncio.wait_for(req_task, timeout=3.0)
            assert res_after.status_code == 200
        finally:
            eng.generate = orig_gen  # type: ignore[method-assign]

        # Engine stays completely healthy after X-Request-Id cancel
        r_next = await client.post("/v1/chat/completions", json={"stream": False, "messages": [{"role": "user", "content": "ok"}]})
        assert r_next.status_code == 200
        assert "Alpha Beta" in r_next.json()["choices"][0]["message"]["content"]

    await eng.unload()


@pytest.mark.asyncio
async def test_mid_stream_sse_error_events_across_all_streaming_endpoints(tmp_path: Path):
    tok = _build_test_tokenizer()
    fmt = ChatFormatter(tok)
    tok_hi = tok.encode("Hi", parse_special=False)[0]

    eng = AsyncEngineSupervisor()
    await eng.load(
        {},
        argv_override=[sys.executable, "-u", MOCK_ENGINE, "--serve", "--reply-tokens=10"],
        formatter_override=fmt,
    )

    async def _failing_generate(*_args, **_kwargs):
        yield EngineEvent("token", token_id=tok_hi)
        raise RuntimeError("CUDA OOM mid-stream")

    eng.generate = _failing_generate  # type: ignore[method-assign]
    app = create_app(ServerConfig(presets_file=str(tmp_path / "p_err.json"), web_dir=None, engine_override=eng))

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        # 1. /v1/chat/completions SSE error event
        async with client.stream("POST", "/v1/chat/completions", json={"stream": True, "messages": [{"role": "user", "content": "go"}]}) as resp:
            assert resp.status_code == 200
            data_lines = [json.loads(ln[6:]) async for ln in resp.aiter_lines() if ln.startswith("data: ")]
        assert any(
            isinstance(p.get("error"), dict)
            and p["error"].get("type") == "server_error"
            and "CUDA OOM mid-stream" in p["error"].get("message", "")
            for p in data_lines
        )

        # 2. /v1/completions SSE error event
        async with client.stream("POST", "/v1/completions", json={"stream": True, "prompt": "go"}) as resp:
            assert resp.status_code == 200
            data_lines = [json.loads(ln[6:]) async for ln in resp.aiter_lines() if ln.startswith("data: ")]
        assert any(
            isinstance(p.get("error"), dict)
            and p["error"].get("type") == "server_error"
            and "CUDA OOM mid-stream" in p["error"].get("message", "")
            for p in data_lines
        )

        # 3. /v1/responses SSE error event
        async with client.stream("POST", "/v1/responses", json={"stream": True, "input": "go"}) as resp:
            assert resp.status_code == 200
            raw_lines = [ln async for ln in resp.aiter_lines()]
        assert "event: error" in raw_lines
        data_lines = [json.loads(ln[6:]) for ln in raw_lines if ln.startswith("data: ")]
        assert any(
            isinstance(p.get("error"), dict)
            and p["error"].get("type") == "server_error"
            and "CUDA OOM mid-stream" in p["error"].get("message", "")
            for p in data_lines
        )

        # 4. /v1/messages (Anthropic) SSE error event
        async with client.stream("POST", "/v1/messages", json={"stream": True, "messages": [{"role": "user", "content": "go"}]}) as resp:
            assert resp.status_code == 200
            raw_lines = [ln async for ln in resp.aiter_lines()]
        assert "event: error" in raw_lines
        data_lines = [json.loads(ln[6:]) for ln in raw_lines if ln.startswith("data: ")]
        assert any(
            isinstance(p.get("error"), dict)
            and p["error"].get("type") == "server_error"
            and "CUDA OOM mid-stream" in p["error"].get("message", "")
            for p in data_lines
        )

    await eng.unload()


@pytest.mark.asyncio
async def test_status_vram_breakdown_and_host_complement_fields():
    app = create_app(ServerConfig())
    eng = app.state.engine
    eng.state = "ready"
    eng._proc = type("_FakeProc", (), {"returncode": None})()
    eng.max_context = 262144
    eng._dispatch(
        "INFO context=262144 expert_cache_mib=6450 vram_free_mib=1180 vram_used_mib=11108 "
        "vram_total_mib=12288 vram_expert_cache_mib=6450 vram_dense_mib=2400 vram_kv_mib=1440 "
        "vram_drafter_mib=410 vram_vision_mib=3 vram_prefill_mib=0 vram_other_mib=405 "
        "host_complement_mib=12800 arena_mib=12800 resident_mib=12800 warming=0"
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/v1/status")
        assert resp.status_code == 200
        body = resp.json()
    assert body["resident_mib"] == 12800
    assert body["host_complement_mib"] == 12800
    vram = body["vram"]
    assert vram["arena_mib"] == 12800
    assert vram["resident_mib"] == 12800
    assert vram["host_complement_mib"] == 12800
    assert vram["expert_cache_mib"] == 6450
    assert vram["vram_expert_cache_mib"] == 6450
    assert vram["vram_dense_mib"] == 2400
    assert vram["vram_kv_mib"] == 1440
    assert vram["vram_drafter_mib"] == 410
    assert vram["vram_vision_mib"] == 3
    assert vram["vram_prefill_mib"] == 0
    assert vram["vram_other_mib"] == 405
    assert vram["free_mib"] == 1180
    assert vram["used_mib"] == 11108
    assert vram["total_mib"] == 12288


def test_server_cli_first_class_vram_prefill_and_resident_budget_flags():
    from server.app import parse_args
    from server.presets import build_engine_argv

    cfg = parse_args([
        "--vram-reserve-mib", "1536",
        "--prefill", "auto:8192",
        "--resident-budget-gib", "12.5",
        "--resident-experts",
    ])
    assert cfg.initial_engine["vram_reserve_mib"] == 1536
    assert cfg.initial_engine["prefill"] == "auto:8192"
    assert cfg.initial_engine["resident_budget_gib"] == 12.5
    argv, kind = build_engine_argv(cfg.initial_engine)
    assert kind == "slenderengine"
    assert "--vram-reserve-mib" in argv and argv[argv.index("--vram-reserve-mib") + 1] == "1536"
    assert "--prefill" in argv and argv[argv.index("--prefill") + 1] == "auto:8192"
    assert "--resident-budget-gib" in argv and argv[argv.index("--resident-budget-gib") + 1] == "12.5"
    assert "--resident-experts" in argv


@pytest.mark.asyncio
async def test_server_preset_merges_cli_engine_overrides(tmp_path: Path):
    from server.app import parse_args
    from server.presets import PresetStore, build_engine_argv

    presets_file = tmp_path / "presets.json"
    store = PresetStore(str(presets_file))
    store.upsert({
        "id": "qwen4-test",
        "name": "Qwen4 Test",
        "engine": {
            "model": "/fake/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
            "pack": "/fake/pack_q4",
            "vram_reserve_mib": 512,
            "prefill": "auto",
            "resident_budget_gib": 8.0,
        },
    })

    cfg = parse_args([
        "--presets-file", str(presets_file),
        "--preset", "qwen4-test",
        "--vram-reserve-mib", "1536",
        "--prefill", "8192",
        "--resident-budget-gib", "14",
    ])
    cfg.web_dir = None

    captured: dict = {}

    class _FakeEngine:
        parker = None
        console = None

        async def load(self, engine_cfg, preset_id=None):
            captured["preset_id"] = preset_id
            captured["engine_cfg"] = dict(engine_cfg)
            argv, kind = build_engine_argv(engine_cfg)
            captured["argv"] = argv
            captured["kind"] = kind

        async def shutdown(self):
            pass

    cfg.engine_override = _FakeEngine()
    app = create_app(cfg)
    async with app.router.lifespan_context(app):
        pass

    assert captured["preset_id"] == "qwen4-test"
    assert captured["engine_cfg"]["model"] == "/fake/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
    assert captured["engine_cfg"]["pack"] == "/fake/pack_q4"
    argv = captured["argv"]
    assert captured["kind"] == "slenderengine"
    assert "--vram-reserve-mib" in argv and argv[argv.index("--vram-reserve-mib") + 1] == "1536"
    assert "--prefill" in argv and argv[argv.index("--prefill") + 1] == "8192"
    assert "--resident-budget-gib" in argv and float(argv[argv.index("--resident-budget-gib") + 1]) == 14.0


@pytest.mark.asyncio
async def test_extra_args_cli_override_dedup(tmp_path: Path):
    """CLI first-class overrides strip conflicting flags from preset extra_args."""
    from server.app import parse_args
    from server.presets import PresetStore, build_engine_argv

    presets_file = tmp_path / "presets.json"
    store = PresetStore(presets_file)
    store.upsert({
        "id": "qwen4-extra",
        "name": "Qwen4 Extra",
        "engine": {
            "model": "/fake/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
            "pack": "/fake/pack_exl3",
            "extra_args": [
                "--prefill", "auto",
                "--vram-reserve-mib=512",
                "--ram-keep-gib", "2",
                "--no-graph",
            ],
        },
    })

    cfg = parse_args([
        "--presets-file", str(presets_file),
        "--preset", "qwen4-extra",
        "--prefill", "8192",
        "--vram-reserve-mib", "1536",
        "--ram-keep-gib", "4",
    ])
    cfg.web_dir = None

    captured: dict = {}

    class _FakeEngine:
        parker = None
        console = None

        async def load(self, engine_cfg, preset_id=None):
            argv, kind = build_engine_argv(engine_cfg)
            captured["argv"] = argv
            captured["kind"] = kind

        async def shutdown(self):
            pass

    cfg.engine_override = _FakeEngine()
    app = create_app(cfg)
    async with app.router.lifespan_context(app):
        pass

    argv = captured["argv"]
    assert argv.count("--prefill") == 1
    assert argv[argv.index("--prefill") + 1] == "8192"
    assert "auto" not in argv
    assert argv.count("--vram-reserve-mib") == 1
    assert argv[argv.index("--vram-reserve-mib") + 1] == "1536"
    assert not any(a.startswith("--vram-reserve-mib=") for a in argv)
    assert argv.count("--ram-keep-gib") == 1
    assert float(argv[argv.index("--ram-keep-gib") + 1]) == 4.0
    assert "--no-graph" in argv


@pytest.mark.asyncio
async def test_exl3_pack_quant_ux_console_and_status(tmp_path: Path):
    """EXL3 v8 packs report EXL3 quant in [engine] loading, [ready], and /v1/status instead of base GGUF Q4_K_M."""
    import io
    from server.console import ConsoleLog
    from server.presets import peek_pack_meta

    pack_uniform = tmp_path / "packs" / "qwen4-exl3-4bpw"
    pack_uniform.mkdir(parents=True)
    (pack_uniform / "native_experts.txt").write_text(
        "# slender native experts v8: layer gu_type d_type offset blob (n_expert 256)\n"
        "0 244 244 0 1581312\n"
        "1 244 244 404815872 1581312\n",
        encoding="utf-8",
    )
    meta_u = peek_pack_meta(pack_uniform)
    assert meta_u["is_exl3"] is True
    assert meta_u["quant"] == "EXL3 (4.0bpw)"

    pack_asym = tmp_path / "packs" / "qwen4-exl3-asym"
    pack_asym.mkdir(parents=True)
    (pack_asym / "native_experts.txt").write_text(
        "# slender native experts v8: layer gu_type d_type offset blob [tier1_gu tier1_d tier1_blob ...] (n_expert 256)\n"
        "0 244 244 0 1581312 241 241 991488 240 240 794880\n"
        "1 243,244 244 350000000 1483008 241 241 991488\n",
        encoding="utf-8",
    )
    meta_a = peek_pack_meta(pack_asym)
    assert meta_a["is_exl3"] is True
    assert meta_a["quant"] == "EXL3 (asym)"

    buf = io.StringIO()
    con = ConsoleLog("normal", stream=buf, color=False)
    eng = AsyncEngineSupervisor(console=con)
    await eng.load(
        {
            "model": "/fake/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
            "pack": str(pack_asym),
        },
        argv_override=[sys.executable, "-u", MOCK_ENGINE, "--serve", "--ctx=8192", "--reply-tokens=20", "--eos-id=2"],
    )
    app = create_app(ServerConfig(presets_file=str(tmp_path / "p.json"), web_dir=None, engine_override=eng))
    try:
        out = buf.getvalue()
        assert "packs/qwen4-exl3-asym" in out
        assert "EXL3 (asym)" in out
        assert "[base: Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf]" in out
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            st = (await client.get("/v1/status")).json()
            assert st["quant"] == "EXL3 (asym)"
    finally:
        await eng.unload()
