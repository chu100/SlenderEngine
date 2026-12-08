"""Tests for server/engine.py wire protocol, batch slot affinity, sampling, cancel, and lifecycle."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

from server.engine import AsyncEngineSupervisor, format_sampling_kv

MOCK_ENGINE = str(Path(__file__).resolve().parent / "mock_engine.py")


def _mock_argv(*extra: str) -> list[str]:
    return [sys.executable, "-u", MOCK_ENGINE, "--serve", *extra]


def test_temperature_zero_never_injects_penalties():
    kv = format_sampling_kv({"temperature": 0}, backend="slenderengine")
    assert kv == ["temperature=0"]
    kv2 = format_sampling_kv({"temperature": -0.5}, backend="sfnx")
    assert kv2 == ["temperature=0"]
    # Explicit penalties ARE respected when caller supplies them:
    kv3 = format_sampling_kv({"temperature": 0, "presence_penalty": 0.2}, backend="slenderengine")
    assert "temperature=0" in kv3 and "penalty_present=0.2" in kv3
    assert len(kv3) == 2


def test_sfnx_backend_key_filtering():
    params = {
        "temperature": 0.7,
        "top_p": 0.9,
        "logit_bias": "1:5.0",
        "logprobs": 5,
        "pen_from": 10,
        "seed": 42,
    }
    sfnx_kv = format_sampling_kv(params, backend="sfnx")
    assert "temperature=0.7" in sfnx_kv
    assert "top_p=0.9" in sfnx_kv
    assert "seed=42" in sfnx_kv
    assert not any(x.startswith(("logit_bias=", "logprobs=", "pen_from=")) for x in sfnx_kv)

    se_kv = format_sampling_kv(params, backend="slenderengine")
    assert any(x.startswith("logit_bias=") for x in se_kv)
    assert any(x.startswith("logprobs=") for x in se_kv)


@pytest.mark.asyncio
async def test_solo_gen_and_geni_and_defensive_done(tmp_path: Path):
    log_file = tmp_path / "wire.log"
    img_file = tmp_path / "pic.png"
    img_file.write_bytes(b"png")

    eng = AsyncEngineSupervisor()
    await eng.load(
        {},
        argv_override=_mock_argv("--mode=slenderengine", "--vision", "--reply-tokens=20,21,22", f"--log-file={log_file}"),
    )
    assert eng.loaded
    assert eng.vision_inproc
    assert eng.max_context == 8192

    # Solo GEN with temperature=0 (no penalties on wire)
    tokens, done_ev = [], None
    async for ev in eng.generate([1, 2, 3], max_tokens=16, sampling={"temperature": 0}, eos_ids={2}):
        if ev.kind == "token":
            tokens.append(ev.token_id)
        elif ev.kind == "done":
            done_ev = ev
    assert tokens == [20, 21, 22]
    assert done_ev is not None and done_ev.finish_reason == "stop"

    # Solo GENI with media_spec + img_keys + prefix reuse
    tokens2, done_ev2 = [], None
    async for ev in eng.generate(
        [1, 2, 3, 4],
        max_tokens=16,
        media_spec=str(img_file),
        img_keys=["deadbeef01234567"],
        eos_ids={2},
    ):
        if ev.kind == "token":
            tokens2.append(ev.token_id)
        elif ev.kind == "done":
            done_ev2 = ev
    assert tokens2 == [20, 21, 22]
    assert done_ev2 is not None and done_ev2.stats["cached_tokens"] == 3

    wire_lines = log_file.read_text(encoding="utf-8").splitlines()
    assert wire_lines[0] == "GEN 16 temperature=0 1,2,3"
    assert wire_lines[1].startswith("GENI 16 img_keys=deadbeef01234567 ")

    vram = await eng.query_vram()
    assert vram.get("used_mib") == 1024
    await eng.unload()
    assert eng.state == "unloaded"


@pytest.mark.asyncio
async def test_sfnx_mode_wire_filtering_and_8_field_done(tmp_path: Path):
    log_file = tmp_path / "sfnx.log"
    eng = AsyncEngineSupervisor()
    await eng.load(
        {},
        argv_override=_mock_argv("--mode=sfnx", "--batch=2", "--reply-tokens=30,31", f"--log-file={log_file}"),
        backend_override="sfnx",
    )
    assert eng.backend == "sfnx"
    assert eng.batch_slots == 2

    tokens = []
    done_ev = None
    async for ev in eng.generate(
        [5, 6, 7],
        max_tokens=10,
        sampling={"temperature": 0.5, "logit_bias": "1:2.0", "logprobs": 3, "pen_from": 1},
        eos_ids={2},
    ):
        if ev.kind == "token":
            tokens.append(ev.token_id)
        elif ev.kind == "done":
            done_ev = ev
    assert tokens == [30, 31]
    assert done_ev is not None and done_ev.finish_reason == "stop"

    wire = log_file.read_text(encoding="utf-8")
    assert "logit_bias" not in wire
    assert "logprobs" not in wire
    assert "pen_from" not in wire
    await eng.unload()


@pytest.mark.asyncio
async def test_batch_longest_prefix_slot_affinity(tmp_path: Path):
    log_file = tmp_path / "batch.log"
    eng = AsyncEngineSupervisor()
    await eng.load(
        {},
        argv_override=_mock_argv("--mode=serve_cpp", "--batch=2", "--reply-tokens=40,41", f"--log-file={log_file}"),
    )
    assert eng.batch_slots == 2

    # Warm slot 0 with prefix A = [100, 101, 102, 103]
    async for _ in eng.generate([100, 101, 102, 103], max_tokens=8, eos_ids={2}):
        pass
    # Warm slot 1 with prefix B = [200, 201, 202, 203] (slot 1 is empty, so preferred over occupied slot 0)
    async for _ in eng.generate([200, 201, 202, 203], max_tokens=8, eos_ids={2}):
        pass
    # Extend prefix A -> MUST pick slot 0
    async for _ in eng.generate([100, 101, 102, 103, 104], max_tokens=8, eos_ids={2}):
        pass
    # Extend prefix B -> MUST pick slot 1
    async for _ in eng.generate([200, 201, 202, 203, 204], max_tokens=8, eos_ids={2}):
        pass

    lines = [l for l in log_file.read_text(encoding="utf-8").splitlines() if l.startswith("BGEN ")]
    slots_chosen = [int(l.split()[1]) for l in lines]
    assert slots_chosen == [0, 1, 0, 1]
    await eng.unload()


@pytest.mark.asyncio
async def test_cancel_solo_and_batch_drain_without_desync(tmp_path: Path):
    log_file = tmp_path / "cancel.log"
    long_toks = ",".join(str(50 + i) for i in range(40))
    # Solo cancel test
    eng = AsyncEngineSupervisor()
    await eng.load(
        {},
        argv_override=_mock_argv("--mode=slenderengine", f"--reply-tokens={long_toks}", "--delay-ms=15", f"--log-file={log_file}"),
    )
    seen = []
    gen = eng.generate([1, 2, 3], max_tokens=40, eos_ids={2}, request_id="r-cancel-solo")
    async for ev in gen:
        if ev.kind == "token":
            seen.append(ev.token_id)
            if len(seen) == 2:
                break
    await gen.aclose()
    assert len(seen) == 2

    # Next request MUST succeed cleanly without wire desync!
    seen2 = []
    async for ev in eng.generate([7, 8], max_tokens=3, eos_ids={2}):
        if ev.kind == "token":
            seen2.append(ev.token_id)
    assert seen2 == [50, 51, 52]
    assert "STOP" in log_file.read_text(encoding="utf-8").splitlines()
    await eng.unload()

    # Batch cancel test (BSTOP <slot>)
    log_batch = tmp_path / "cancel_batch.log"
    await eng.load(
        {},
        argv_override=_mock_argv("--mode=serve_cpp", "--batch=2", f"--reply-tokens={long_toks}", "--delay-ms=15", f"--log-file={log_batch}"),
    )
    seen_b = []
    gen_b = eng.generate([10, 11], max_tokens=40, eos_ids={2}, request_id="r-cancel-batch")
    async for ev in gen_b:
        if ev.kind == "token":
            seen_b.append(ev.token_id)
            if len(seen_b) == 3:
                break
    await gen_b.aclose()
    assert len(seen_b) == 3

    seen_b2 = []
    async for ev in eng.generate([12, 13], max_tokens=3, eos_ids={2}):
        if ev.kind == "token":
            seen_b2.append(ev.token_id)
    assert seen_b2 == [50, 51, 52]
    assert any(l.startswith("BSTOP ") for l in log_batch.read_text(encoding="utf-8").splitlines())
    await eng.unload()


@pytest.mark.asyncio
async def test_gemma4_eos_106_and_qwen_248044_not_premature_stop():
    """Gemma 4 uses EOS 106 (<turn|>); Qwen token 248044 MUST NOT stop Gemma 4 generation!"""
    eng = AsyncEngineSupervisor()
    await eng.load(
        {},
        argv_override=_mock_argv("--reply-tokens=10,248044,11,106,12", "--eos-id=999999"),
    )
    tokens = []
    done_ev = None
    async for ev in eng.generate([1, 2], max_tokens=10, eos_ids={106}):
        if ev.kind == "token":
            tokens.append(ev.token_id)
        elif ev.kind == "done":
            done_ev = ev
    assert tokens == [10, 248044, 11]
    assert done_ev is not None and done_ev.finish_reason == "stop"
    await eng.unload()


@pytest.mark.asyncio
async def test_unload_and_restart_lifecycle():
    eng = AsyncEngineSupervisor()
    assert eng.state == "unloaded"
    argv = _mock_argv("--reply-tokens=7,8")
    await eng.load({}, argv_override=argv)
    pid1 = eng._proc.pid if eng._proc else None
    assert eng.state == "ready" and pid1 is not None

    await eng.unload()
    assert eng.state == "unloaded" and eng._proc is None

    await eng.load({}, argv_override=argv)
    pid2 = eng._proc.pid if eng._proc else None
    assert eng.state == "ready" and pid2 is not None and pid2 != pid1
    await eng.shutdown()
    assert eng.state == "unloaded"


@pytest.mark.asyncio
async def test_sfnx_load_sets_cuda_visible_devices_env(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    env_dump = tmp_path / "env.txt"
    probe_script = (
        "import os, sys, pathlib; "
        f"pathlib.Path({str(env_dump)!r}).write_text("
        "f\"{os.environ.get('CUDA_VISIBLE_DEVICES','')}|{os.environ.get('CUDA_DEVICE_ORDER','')}|{os.environ.get('HIP_VISIBLE_DEVICES','')}\", encoding='utf-8'); "
        "print('INFO engine=sfnx batch_slots=1', flush=True); "
        "print('READY 8192', flush=True); "
        "sys.stdin.read()"
    )
    eng = AsyncEngineSupervisor()
    await eng.load(
        {"gpu": "1, 2"},
        argv_override=[sys.executable, "-u", "-c", probe_script],
        backend_override="sfnx",
    )
    assert eng.loaded and eng.backend == "sfnx"
    assert env_dump.read_text(encoding="utf-8") == "1,2|PCI_BUS_ID|1,2"
    await eng.shutdown()

    # On ROCm (ROCM_PATH set), HIP_VISIBLE_DEVICES overrides any stale value
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("ROCM_PATH", "/opt/rocm")
    await eng.load(
        {"gpu": "2, 3"},
        argv_override=[sys.executable, "-u", "-c", probe_script],
        backend_override="sfnx",
    )
    assert env_dump.read_text(encoding="utf-8") == "2,3|PCI_BUS_ID|2,3"
    await eng.shutdown()


@pytest.mark.asyncio
async def test_terminate_proc_windows_without_sigkill(monkeypatch):
    """On Windows (os.name == 'nt'), signal.SIGKILL does not exist; _terminate_proc must not raise AttributeError."""
    import signal as _signal
    import server.engine as engine_mod

    events: list[str] = []

    class _FakeStdin:
        def __init__(self):
            self.closed = False

        def is_closing(self) -> bool:
            return self.closed

        def close(self) -> None:
            self.closed = True
            events.append("eof")

    class _FakeProc:
        pid = 42424
        returncode = None

        def __init__(self):
            self.stdin = _FakeStdin()
            self._killed = asyncio.Event()

        def terminate(self) -> None:
            events.append("terminate")

        def kill(self) -> None:
            events.append("kill")
            self.returncode = -9
            self._killed.set()

        async def wait(self) -> int:
            await self._killed.wait()
            return self.returncode or 0

    monkeypatch.setattr(engine_mod.os, "name", "nt")
    monkeypatch.delattr(_signal, "SIGKILL", raising=False)

    eng = AsyncEngineSupervisor()
    eng._TERM_STAGES = (("eof", 0.01), ("term", 0.01), ("kill", 0.05))
    eng._proc = _FakeProc()

    await eng._terminate_proc()

    assert eng._proc is None
    assert events == ["eof", "terminate", "kill"]


@pytest.mark.asyncio
async def test_load_overlaps_formatter_and_subprocess_startup(tmp_path: Path, monkeypatch):
    """Rank 6 Fast Startup: peek_model_meta + ChatFormatter.from_model run concurrently with engine startup."""
    import io
    import time
    import server.engine as engine_mod
    from server.console import ConsoleLog

    model_file = tmp_path / "fast-model.gguf"
    model_file.write_bytes(b"GGUF")

    delay = 0.20
    fmt_window: list[float] = []

    class _FakeFormatter:
        arch = "qwen4exp"
        eos_ids = {2}

    fake_fmt = _FakeFormatter()

    def _slow_peek(path):
        assert Path(path) == model_file
        return {"name": "FastModel", "quant": "Q4_K_M", "arch": ""}

    def _slow_from_model(path, *, pack_dir=None, arch=""):
        t_start = time.monotonic()
        time.sleep(delay)
        t_end = time.monotonic()
        fmt_window.extend([t_start, t_end])
        return fake_fmt

    monkeypatch.setattr(engine_mod, "peek_model_meta", _slow_peek)
    monkeypatch.setattr(engine_mod.ChatFormatter, "from_model", staticmethod(_slow_from_model))

    sub_script = (
        "import sys, time; "
        f"time.sleep({delay}); "
        "print('READY 8192', flush=True); "
        "sys.stdin.read()"
    )
    buf = io.StringIO()
    eng = AsyncEngineSupervisor(console=ConsoleLog("normal", stream=buf, color=False))

    t0 = time.monotonic()
    await eng.load(
        {"model": str(model_file)},
        argv_override=[sys.executable, "-u", "-c", sub_script],
    )
    elapsed = time.monotonic() - t0

    # Sequential would take >= 2 * delay (0.40s) + python startup; overlapped finishes well below 2 * delay.
    assert elapsed < (2 * delay - 0.04), f"expected concurrent startup < {2 * delay - 0.04:.2f}s, got {elapsed:.3f}s"
    assert len(fmt_window) == 2
    assert eng.state == "ready" and eng.loaded
    assert eng.max_context == 8192
    assert eng.formatter is fake_fmt
    assert eng.model_meta == {"name": "FastModel", "quant": "Q4_K_M", "arch": "qwen4exp"}
    ready_out = buf.getvalue()
    assert "[ready] FastModel (Q4_K_M" in ready_out
    assert "qwen4exp" in ready_out

    await eng.unload()
    assert eng.state == "unloaded"


@pytest.mark.asyncio
async def test_load_concurrent_error_cleanup_terminates_proc_with_zero_leaks(tmp_path: Path, monkeypatch):
    """Errors in either formatter loading or engine startup cleanly terminate the subprocess with zero leaked tasks."""
    import os
    import time
    import server.engine as engine_mod

    # 1. Formatter error (real empty safetensors dir -> FileNotFoundError) terminates a still-starting subprocess cleanly.
    empty_dir = tmp_path / "empty_ckpt"
    empty_dir.mkdir()
    pid_file = tmp_path / "slow_engine.pid"
    slow_sub = (
        "import os, pathlib, sys, time; "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()), encoding='utf-8'); "
        "time.sleep(5.0); "
        "print('READY 8192', flush=True); "
        "sys.stdin.read()"
    )
    orig_from_model = engine_mod.ChatFormatter.from_model

    def _delayed_real_from_model(path, *, pack_dir=None, arch=""):
        # Give subprocess a moment to spawn and write its PID before failing.
        deadline = time.monotonic() + 1.0
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        return orig_from_model(path, pack_dir=pack_dir, arch=arch)

    monkeypatch.setattr(engine_mod.ChatFormatter, "from_model", staticmethod(_delayed_real_from_model))

    eng = AsyncEngineSupervisor()
    eng._TERM_STAGES = (("eof", 0.05), ("term", 0.5), ("kill", 0.5))
    t0 = time.monotonic()
    with pytest.raises(FileNotFoundError, match="--pack"):
        await eng.load(
            {"model": str(empty_dir)},
            argv_override=[sys.executable, "-u", "-c", slow_sub],
        )
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0, f"formatter failure should abort immediately, took {elapsed:.2f}s"
    assert eng.state == "error"
    assert eng._proc is None
    assert eng._tasks == []
    assert pid_file.exists()
    spawned_pid = int(pid_file.read_text(encoding="utf-8").strip())
    if os.name != "nt":
        with pytest.raises(ProcessLookupError):
            os.kill(spawned_pid, 0)

    # 2. Engine startup failure cancels meta/formatter task cleanly without masking the engine error.
    model_file = tmp_path / "fail-engine.gguf"
    model_file.write_bytes(b"GGUF")
    bg_done = asyncio.Event()
    loop = asyncio.get_running_loop()

    def _slow_failing_from_model(path, *, pack_dir=None, arch=""):
        try:
            time.sleep(0.20)
            raise ValueError("should never mask engine error")
        finally:
            loop.call_soon_threadsafe(bg_done.set)

    monkeypatch.setattr(engine_mod, "peek_model_meta", lambda _p: {"name": "FailEng"})
    monkeypatch.setattr(engine_mod.ChatFormatter, "from_model", staticmethod(_slow_failing_from_model))

    crash_sub = "import sys; print('FATAL bad weights', flush=True); sys.exit(1)"
    eng2 = AsyncEngineSupervisor()
    before_tasks = set(asyncio.all_tasks())
    with pytest.raises(RuntimeError, match="bad weights"):
        await eng2.load(
            {"model": str(model_file)},
            argv_override=[sys.executable, "-u", "-c", crash_sub],
        )
    assert eng2.state == "error"
    assert eng2._proc is None
    assert eng2._tasks == []
    # Wait for the worker thread to finish and confirm zero dangling asyncio tasks remain.
    await asyncio.wait_for(bg_done.wait(), timeout=2.0)
    await asyncio.sleep(0)
    assert set(asyncio.all_tasks()) == before_tasks

    # 3. Formatter error AFTER subprocess already emitted READY still terminates subprocess cleanly.
    pid_file_ready = tmp_path / "ready_engine.pid"
    fast_ready_sub = (
        "import os, pathlib, sys; "
        f"pathlib.Path({str(pid_file_ready)!r}).write_text(str(os.getpid()), encoding='utf-8'); "
        "print('READY 4096', flush=True); "
        "sys.stdin.read()"
    )

    def _late_failing_from_model(path, *, pack_dir=None, arch=""):
        time.sleep(0.15)
        raise FileNotFoundError("tokenizer missing after READY")

    monkeypatch.setattr(engine_mod.ChatFormatter, "from_model", staticmethod(_late_failing_from_model))
    eng3 = AsyncEngineSupervisor()
    with pytest.raises(FileNotFoundError, match="tokenizer missing after READY"):
        await eng3.load(
            {"model": str(model_file)},
            argv_override=[sys.executable, "-u", "-c", fast_ready_sub],
        )
    assert eng3.state == "error"
    assert eng3._proc is None
    assert eng3._tasks == []
    if os.name != "nt":
        with pytest.raises(ProcessLookupError):
            os.kill(int(pid_file_ready.read_text(encoding="utf-8").strip()), 0)
    assert set(asyncio.all_tasks()) == before_tasks


@pytest.mark.asyncio
async def test_info_warming_state_and_status_endpoint(tmp_path: Path):
    import io
    import httpx
    from server.app import ServerConfig, create_app
    from server.console import ConsoleLog

    warm_sub = (
        "import sys\n"
        "print('INFO context=8192 expert_cache_mib=6144 vram_free_mib=1536 vram_used_mib=10752 vram_total_mib=12288 arena_mib=6144 resident_mib=0 warming=1', flush=True)\n"
        "print('READY 8192 stop', flush=True)\n"
        "for line in sys.stdin:\n"
        "    if line.strip() == 'QUIT':\n"
        "        break\n"
    )
    eng = AsyncEngineSupervisor()
    await eng.load({}, argv_override=[sys.executable, "-u", "-c", warm_sub])
    assert eng.warming is True
    assert eng.vram_info["used_mib"] == 10752
    assert eng.vram_info["total_mib"] == 12288
    assert eng.vram_info["free_mib"] == 1536
    assert eng.vram_info["arena_mib"] == 6144
    assert eng.vram_info["resident_mib"] == 0

    app = create_app(ServerConfig(presets_file=str(tmp_path / "p.json"), web_dir=None, engine_override=eng))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        st1 = (await client.get("/v1/status")).json()
        assert st1["warming"] is True
        assert st1["resident_mib"] == 0
        assert st1["vram"]["arena_mib"] == 6144
        assert st1["vram"]["resident_mib"] == 0
        assert st1["vram"]["used_mib"] == 10752
        assert st1["vram"]["total_mib"] == 12288

        # Still warming if an unrelated INFO arrives without warming=0
        eng._dispatch("INFO vram_free_mib=1500")
        st_mid = (await client.get("/v1/status")).json()
        assert st_mid["warming"] is True

        # Simulate background complement completion INFO update with resident_mib
        eng._dispatch("INFO warming=0 arena_mib=12800 resident_mib=12800")
        st2 = (await client.get("/v1/status")).json()
        assert st2["warming"] is False
        assert st2["resident_mib"] == 12800
        assert st2["vram"]["arena_mib"] == 12800
        assert st2["vram"]["resident_mib"] == 12800

    # Verify ConsoleLog forwards both resident complement ready and WARNING lines in normal mode
    buf = io.StringIO()
    clog = ConsoleLog("normal", stream=buf, color=False)
    assert clog.forward_engine_line("slenderengine: resident complement ready (12.50 GiB RAM copy, 12.50 GiB pinned, 128 lend slots)") is True
    assert clog.forward_engine_line("slenderengine: WARNING: background resident complement unavailable (oom); continuing with mapped file tier") is True

    await eng.unload()
    assert eng.warming is False
    assert eng.vram_info == {}
