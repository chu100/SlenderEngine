"""Tests for BCO / BCOK batched prompt coalescing in AsyncEngineSupervisor."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

from server.engine import AsyncEngineSupervisor

MOCK_ENGINE = str(Path(__file__).resolve().parent / "mock_engine.py")


def _mock_argv(*extra: str) -> list[str]:
    return [sys.executable, "-u", MOCK_ENGINE, "--serve", *extra]


@pytest.mark.asyncio
async def test_bco_coalesces_four_concurrent_prompts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("SLENDER_COALESCE_PREFILL", raising=False)
    monkeypatch.delenv("SLENDER_COALESCE_PREFILL", raising=False)
    log_file = tmp_path / "bco4.log"

    eng = AsyncEngineSupervisor()
    await eng.load(
        {"batch": 4},
        argv_override=_mock_argv(
            "--mode=slenderengine",
            "--batch=4",
            "--reply-tokens=101,102,103",
            "--delay-ms=5",
            f"--log-file={log_file}",
        ),
    )
    assert eng.batch_slots == 4
    assert eng.backend == "slenderengine"

    prompts = [
        [10, 11, 12, 13, 14],
        [20, 21, 22, 23, 24],
        [30, 31, 32, 33, 34],
        [40, 41, 42, 43, 44],
    ]

    async def run_one(idx: int):
        toks: list[int] = []
        done_ev = None
        async for ev in eng.generate(prompts[idx], max_tokens=16, eos_ids={2}, request_id=f"bco-{idx}"):
            if ev.kind == "token" and ev.token_id is not None:
                toks.append(ev.token_id)
            elif ev.kind == "done":
                done_ev = ev
        return toks, done_ev

    results = await asyncio.gather(*(run_one(i) for i in range(4)))
    for toks, done_ev in results:
        assert toks == [101, 102, 103]
        assert done_ev is not None
        assert done_ev.finish_reason == "stop"

    # Co-read slots (1, 2, 3) should hit their pre-warmed slot cache (4 of 5 tokens reused)
    cached_counts = [done_ev.stats.get("cached_tokens", 0) for _, done_ev in results]
    assert cached_counts[0] == 0
    assert cached_counts[1:] == [4, 4, 4]

    wire_lines = [l for l in log_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    # First 4 lines must be 3 BCO lines followed immediately by 1 BGEN line in one pass!
    assert len(wire_lines) >= 7
    assert [l.split()[0] for l in wire_lines[:4]] == ["BCO", "BCO", "BCO", "BGEN"]
    bco_slots = [int(l.split()[1]) for l in wire_lines[:3]]
    lead_slot = int(wire_lines[3].split()[1])
    assert len(set(bco_slots + [lead_slot])) == 4
    assert [l.split()[0] for l in wire_lines[4:7]] == ["BGEN", "BGEN", "BGEN"]

    await eng.unload()


@pytest.mark.asyncio
async def test_bco_disabled_when_env_zero_or_sfnx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SLENDER_COALESCE_PREFILL", "0")
    log_file = tmp_path / "bco_off.log"

    eng = AsyncEngineSupervisor()
    await eng.load(
        {"batch": 4},
        argv_override=_mock_argv("--mode=slenderengine", "--batch=4", "--reply-tokens=50,51", f"--log-file={log_file}"),
    )

    async def run_one(p: list[int]):
        toks = []
        async for ev in eng.generate(p, max_tokens=8, eos_ids={2}):
            if ev.kind == "token" and ev.token_id is not None:
                toks.append(ev.token_id)
        return toks

    res = await asyncio.gather(
        run_one([1, 2, 3, 4]),
        run_one([5, 6, 7, 8]),
        run_one([9, 10, 11, 12]),
    )
    assert res == [[50, 51], [50, 51], [50, 51]]
    wire_lines = log_file.read_text(encoding="utf-8").splitlines()
    assert not any(l.startswith("BCO ") for l in wire_lines)
    await eng.unload()
