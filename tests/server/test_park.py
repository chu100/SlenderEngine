"""Tests for RAM / SSD conversation parking (server/park.py, engine SAVE/RESTORE, CLI, admin API, UI parity)."""
from __future__ import annotations

import io
import json
import re
import sys
import time
from pathlib import Path

import httpx
import pytest

from server.app import ServerConfig, create_app, parse_args
from server.chat import ChatFormatter
from server.console import ConsoleLog
from server.engine import AsyncEngineSupervisor
from server.park import ConversationParker, ParkEntry, build_model_key, compute_prefix_hashes
from server.presets import ENGINE_KEYS, PresetStore, build_engine_argv
from tools.slender_tokenizer import BYTE_TO_UNICODE, Tokenizer

MOCK_ENGINE = str(Path(__file__).resolve().parent / "mock_engine.py")
REPO_ROOT = Path(__file__).resolve().parent.parent.parent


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


def test_park_modes_argv_and_cli_and_presets(tmp_path: Path):
    # All 9 parking/cache keys are in ENGINE_KEYS
    for k in (
        "park", "park_dir", "park_max_gb", "park_min_tokens", "park_save_stride",
        "conversation_cache_mib", "conversation_cache_slots", "conversation_cache_min_free_mib", "prompt_cache",
    ):
        assert k in ENGINE_KEYS

    # 1. ram (default): no forced --conversation-cache-mib 0 or --prompt-cache 0
    argv_ram, be = build_engine_argv({"model": "/m/q.gguf", "park": "ram"})
    assert be == "slenderengine"
    assert "--conversation-cache-mib" not in argv_ram
    assert "--prompt-cache" not in argv_ram

    # ram with explicit overrides forwards all four
    argv_ram_exp, _ = build_engine_argv({
        "model": "/m/q.gguf", "park": "ram",
        "conversation_cache_mib": 4096, "conversation_cache_slots": 6,
        "conversation_cache_min_free_mib": 8192, "prompt_cache": 8,
    })
    assert argv_ram_exp[argv_ram_exp.index("--conversation-cache-mib") + 1] == "4096"
    assert argv_ram_exp[argv_ram_exp.index("--conversation-cache-slots") + 1] == "6"
    assert argv_ram_exp[argv_ram_exp.index("--conversation-cache-min-free-mib") + 1] == "8192"
    assert argv_ram_exp[argv_ram_exp.index("--prompt-cache") + 1] == "8"

    # 2. ssd: passes --conversation-cache-mib 0 unless explicitly overridden; keeps --prompt-cache default (>0)
    argv_ssd, _ = build_engine_argv({"model": "/m/q.gguf", "park": "ssd"})
    assert argv_ssd[argv_ssd.index("--conversation-cache-mib") + 1] == "0"
    assert "--prompt-cache" not in argv_ssd

    argv_ssd_override, _ = build_engine_argv({"model": "/m/q.gguf", "park": "ssd", "conversation_cache_mib": 1024})
    assert argv_ssd_override[argv_ssd_override.index("--conversation-cache-mib") + 1] == "1024"

    # 3. both: leaves RAM cache auto unless explicitly set
    argv_both, _ = build_engine_argv({"model": "/m/q.gguf", "park": "both"})
    assert "--conversation-cache-mib" not in argv_both
    assert "--prompt-cache" not in argv_both

    # 4. off: passes --conversation-cache-mib 0 WITHOUT forcing --prompt-cache 0 (keeps in-session prefix checkpoints)
    argv_off, _ = build_engine_argv({"model": "/m/q.gguf", "park": "off"})
    assert argv_off[argv_off.index("--conversation-cache-mib") + 1] == "0"
    assert "--prompt-cache" not in argv_off

    # off with explicit prompt_cache: 0 still forwards --prompt-cache 0
    argv_off_pc0, _ = build_engine_argv({"model": "/m/q.gguf", "park": "off", "prompt_cache": 0})
    assert argv_off_pc0[argv_off_pc0.index("--conversation-cache-mib") + 1] == "0"
    assert argv_off_pc0[argv_off_pc0.index("--prompt-cache") + 1] == "0"

    # sfnx (split): forwards ONLY --conversation-cache-mib, never --conversation-cache-slots, --conversation-cache-min-free-mib, or --prompt-cache
    argv_split_off, be_sp = build_engine_argv({
        "model": "/m/q.gguf", "tp": 2, "park": "off",
        "conversation_cache_slots": 4, "conversation_cache_min_free_mib": 8192, "prompt_cache": 6,
    })
    assert be_sp == "sfnx"
    assert argv_split_off[argv_split_off.index("--conversation-cache-mib") + 1] == "0"
    assert "--conversation-cache-slots" not in argv_split_off
    assert "--conversation-cache-min-free-mib" not in argv_split_off
    assert "--prompt-cache" not in argv_split_off

    # CLI parse_args + PresetStore round-trip
    pdir = tmp_path / "park dir with spaces"
    cfg = parse_args([
        "-m", "/m/q.gguf",
        "--park", "both",
        "--park-dir", str(pdir),
        "--park-max-gb", "12.5",
        "--park-min-tokens", "1024",
        "--park-save-stride", "8192",
        "--conversation-cache-mib", "2048",
        "--conversation-cache-slots", "5",
        "--conversation-cache-min-free-mib", "6144",
        "--prompt-cache", "4",
    ])
    assert cfg.park == "both"
    assert cfg.park_dir == str(pdir)
    assert cfg.park_max_gb == 12.5
    assert cfg.park_min_tokens == 1024
    assert cfg.park_save_stride == 8192
    assert cfg.initial_engine["park_save_stride"] == 8192
    assert cfg.initial_engine["conversation_cache_mib"] == 2048
    assert cfg.initial_engine["conversation_cache_slots"] == 5
    assert cfg.initial_engine["conversation_cache_min_free_mib"] == 6144
    assert cfg.initial_engine["prompt_cache"] == 4

    # --park-save-stride 0 (evict + shutdown only) is preserved explicitly as 0
    cfg_zero = parse_args(["-m", "/m/q.gguf", "--park", "ssd", "--park-save-stride", "0"])
    assert cfg_zero.park_save_stride == 0
    assert cfg_zero.initial_engine["park_save_stride"] == 0

    store = PresetStore(tmp_path / "presets.json")
    saved = store.upsert({"id": "p1", "name": "SSD Park", "engine": cfg.initial_engine})
    for k in (
        "park", "park_dir", "park_max_gb", "park_min_tokens", "park_save_stride",
        "conversation_cache_mib", "conversation_cache_slots", "conversation_cache_min_free_mib", "prompt_cache",
    ):
        assert saved["engine"][k] == cfg.initial_engine[k]


def test_parker_prefix_matching_lru_and_model_key_compat(tmp_path: Path):
    pdir = tmp_path / "ssd park space"
    parker = ConversationParker(mode="ssd", park_dir=pdir, max_gb=0.0002, min_tokens=512)
    mk_a = build_model_key({"model": "/m/qwen4.gguf", "kv": "int8"}, max_context=32768)
    mk_b = build_model_key({"model": "/m/qwen4.gguf", "kv": "fp16"}, max_context=32768)
    mk_lora = build_model_key({"model": "/m/qwen4.gguf", "kv": "int8", "lora": ["a.gguf:1.0"]}, max_context=32768)
    assert mk_a != mk_b and mk_a != mk_lora

    # Create two snapshots: conv1 (1200 prompt + 50 reply) and conv2 (1200 different prompt + 50 reply)
    conv1_prompt = [100 + (i % 50) for i in range(1200)]
    conv1_full = conv1_prompt + [900 + i for i in range(50)]
    conv2_full = [200 + (i % 50) for i in range(1250)]

    eid1, path1 = parker.allocate_path("conv1")
    Path(path1).write_bytes(b"x" * 120_000)
    parker.record_saved(ParkEntry(
        id=eid1, path=path1, size_bytes=120_000, mtime=time.time() - 10, last_used=time.time() - 10,
        model_key=mk_a, n_tokens=len(conv1_full),
        prefix_hashes=compute_prefix_hashes(conv1_full, extra_points=(len(conv1_prompt),)),
    ))

    # Thinking-stripped follow-up matches exact prompt boundary (1200) even though reply tokens differ!
    followup_stripped = conv1_prompt + [777] * 40
    m = parker.find_best_match(followup_stripped, mk_a, current_live_prefix_len=0)
    assert m is not None and m.id == "conv1" and m.matched_tokens == 1200

    # Full continuation matches full 1250 tokens
    followup_full = conv1_full + [888] * 30
    m2 = parker.find_best_match(followup_full, mk_a, current_live_prefix_len=0)
    assert m2 is not None and m2.id == "conv1" and m2.matched_tokens == 1250

    # If live engine already matches 1200 tokens, gain is only 50 < 256 -> skip SSD restore!
    assert parker.find_best_match(followup_full, mk_a, current_live_prefix_len=1200) is None

    # Incompatible model_key (different kv or lora) MUST NOT match!
    assert parker.find_best_match(followup_full, mk_b, current_live_prefix_len=0) is None
    assert parker.find_best_match(followup_full, mk_lora, current_live_prefix_len=0) is None

    # Mode "ram" or "off" disables SSD matching
    parker.configure(mode="ram")
    assert parker.find_best_match(followup_full, mk_a, current_live_prefix_len=0) is None
    parker.configure(mode="ssd")

    # LRU eviction: max_gb=0.0002 (~214,748 bytes); adding a second 150,000-byte entry evicts conv1!
    eid2, path2 = parker.allocate_path("conv2")
    Path(path2).write_bytes(b"y" * 150_000)
    evicted = parker.record_saved(ParkEntry(
        id=eid2, path=path2, size_bytes=150_000, mtime=time.time(), last_used=time.time(),
        model_key=mk_a, n_tokens=len(conv2_full),
        prefix_hashes=compute_prefix_hashes(conv2_full),
    ))
    assert evicted == ["conv1"]
    assert not Path(path1).exists()
    assert Path(path2).exists()
    assert parker.stats()["count"] == 1

    # Reload from disk into a fresh ConversationParker (simulating server restart)
    parker2 = ConversationParker(mode="ssd", park_dir=pdir, max_gb=20.0, min_tokens=512)
    assert parker2.stats()["count"] == 1
    m_reloaded = parker2.find_best_match(conv2_full + [999] * 20, mk_a, current_live_prefix_len=0)
    assert m_reloaded is not None and m_reloaded.id == "conv2"


@pytest.mark.asyncio
async def test_engine_ssd_park_switch_and_restart_e2e(tmp_path: Path):
    pdir = tmp_path / "park dir live"
    log1 = tmp_path / "eng1.log"
    log2 = tmp_path / "eng2.log"
    cfg_engine = {"model": "/m/qwen4.gguf", "kv": "int8", "park": "ssd", "park_dir": str(pdir), "park_min_tokens": 512}

    conv_a = [10 + (i % 40) for i in range(1200)]
    conv_b = [60 + (i % 40) for i in range(1200)]

    async def run_gen(eng: AsyncEngineSupervisor, prompt: list[int]) -> dict:
        stats = {}
        async for ev in eng.generate(prompt, max_tokens=16, eos_ids={2}):
            if ev.kind == "done":
                stats = ev.stats
        return stats

    # --- Server instance 1 ---
    parker1 = ConversationParker(mode="ssd", park_dir=pdir, max_gb=1.0, min_tokens=512)
    eng1 = AsyncEngineSupervisor(parker=parker1)
    await eng1.load(
        cfg_engine,
        argv_override=[
            sys.executable, "-u", MOCK_ENGINE, "--serve",
            "--ctx=8192", "--reply-tokens=201,202,203", "--eos-id=2",
            f"--log-file={log1}",
        ],
    )

    # 1. Conv A cold -> 0 cached, stays hot in VRAM with 0 SSD writes (< save_stride)
    st_a1 = await run_gen(eng1, conv_a)
    assert st_a1["cached_tokens"] == 0
    assert parker1.stats()["saves"] == 0
    assert parker1.stats()["count"] == 0

    # 2. Conv B cold -> evicting Conv A saves Conv A ONCE to SSD; Conv B stays hot in VRAM
    st_b1 = await run_gen(eng1, conv_b)
    assert st_b1["cached_tokens"] == 0
    assert parker1.stats()["saves"] == 1
    assert parker1.stats()["count"] == 1

    # 3. Switch back to Conv A follow-up -> evicts/saves Conv B + RESTORE Conv A -> >=95% cache hit!
    conv_a_turn2 = conv_a + [201, 202, 203, 301, 302, 303, 304, 305]
    st_a2 = await run_gen(eng1, conv_a_turn2)
    hit_ratio_switch = st_a2["cached_tokens"] / len(conv_a_turn2)
    assert hit_ratio_switch >= 0.95, f"expected >=95% hit on switch, got {hit_ratio_switch:.3f}"
    assert parker1.stats()["saves"] == 2
    assert parker1.stats()["count"] == 2
    assert parker1.stats()["restores"] == 1
    assert parker1.stats()["hits"] == 1

    # Clean unload persists updated Conv A turn 2 ONCE to SSD (in place, count stays 2)
    await eng1.unload()
    assert parker1.stats()["saves"] == 3
    assert parker1.stats()["count"] == 2
    wire1 = log1.read_text(encoding="utf-8")
    assert "SAVE " in wire1 and "RESTORE " in wire1

    # --- Server instance 2 (full restart pointing at same park_dir!) ---
    parker2 = ConversationParker(mode="ssd", park_dir=pdir, max_gb=1.0, min_tokens=512)
    assert parker2.stats()["count"] == 2
    eng2 = AsyncEngineSupervisor(parker=parker2)
    await eng2.load(
        cfg_engine,
        argv_override=[
            sys.executable, "-u", MOCK_ENGINE, "--serve",
            "--ctx=8192", "--reply-tokens=204,205", "--eos-id=2",
            f"--log-file={log2}",
        ],
    )

    conv_a_turn3 = conv_a + [201, 202, 203, 401, 402, 403]
    st_a3 = await run_gen(eng2, conv_a_turn3)
    hit_ratio_restart = st_a3["cached_tokens"] / len(conv_a_turn3)
    assert hit_ratio_restart >= 0.95, f"expected >=95% hit across restart, got {hit_ratio_restart:.3f}"
    assert parker2.stats()["restores"] == 1

    await eng2.unload()
    wire2 = log2.read_text(encoding="utf-8")
    assert "RESTORE " in wire2


@pytest.mark.asyncio
async def test_ssd_wear_protection_zero_per_turn_writes_and_evict_and_shutdown(tmp_path: Path):
    pdir = tmp_path / "park_wear"
    log1 = tmp_path / "wear1.log"
    cfg_engine = {
        "model": "/m/qwen4.gguf", "kv": "int8", "park": "ssd",
        "park_dir": str(pdir), "park_min_tokens": 512, "park_save_stride": 16384,
    }

    async def run_gen(eng: AsyncEngineSupervisor, prompt: list[int]) -> dict:
        stats = {}
        async for ev in eng.generate(prompt, max_tokens=16, eos_ids={2}):
            if ev.kind == "done":
                stats = ev.stats
        return stats

    parker1 = ConversationParker(mode="ssd", park_dir=pdir, max_gb=1.0, min_tokens=512)
    assert parker1.stats()["save_stride"] == 16384
    eng1 = AsyncEngineSupervisor(parker=parker1)
    await eng1.load(
        cfg_engine,
        argv_override=[
            sys.executable, "-u", MOCK_ENGINE, "--serve",
            "--ctx=16384", "--reply-tokens=201,202,203", "--eos-id=2",
            f"--log-file={log1}",
        ],
    )

    # 1. Zero per-turn SSD writes during 5 consecutive turns in the same conversation (< save_stride)
    conv_a = [10 + (i % 40) for i in range(1200)]
    for turn in range(5):
        st = await run_gen(eng1, conv_a)
        if turn > 0:
            assert st["cached_tokens"] >= len(conv_a) - 100
        assert parker1.stats()["saves"] == 0, f"unexpected SSD write on hot turn {turn + 1}"
        assert parker1.stats()["count"] == 0
        conv_a = conv_a + [201, 202, 203] + [500 + turn] * 80
    assert "SAVE " not in log1.read_text(encoding="utf-8")

    # 2. Save-on-evict (chat switch): switching Conv A -> Conv B saves Conv A ONCE
    conv_b = [70 + (i % 40) for i in range(1200)]
    st_b = await run_gen(eng1, conv_b)
    assert st_b["cached_tokens"] == 0
    assert parker1.stats()["saves"] == 1
    assert parker1.stats()["count"] == 1

    # Continuing Conv B while hot in VRAM triggers zero additional writes
    conv_b_turn2 = conv_b + [201, 202, 203] + [600] * 60
    st_b2 = await run_gen(eng1, conv_b_turn2)
    assert st_b2["cached_tokens"] >= len(conv_b)
    assert parker1.stats()["saves"] == 1
    assert parker1.stats()["count"] == 1

    # Switching back to Conv A evicts/saves Conv B ONCE and restores Conv A cleanly
    st_a_back = await run_gen(eng1, conv_a)
    assert st_a_back["cached_tokens"] / len(conv_a) >= 0.90
    assert parker1.stats()["saves"] == 2
    assert parker1.stats()["count"] == 2
    assert parker1.stats()["restores"] == 1
    await eng1.unload()

    # 3. Save-on-clean-unload / shutdown persists an unsaved active conversation ONCE so a fresh instance restores it
    pdir_shut = tmp_path / "park_shutdown"
    cfg_shut = {
        "model": "/m/qwen4.gguf", "kv": "int8", "park": "ssd",
        "park_dir": str(pdir_shut), "park_min_tokens": 512, "park_save_stride": 16384,
    }
    parker_s1 = ConversationParker(mode="ssd", park_dir=pdir_shut, max_gb=1.0, min_tokens=512)
    eng_s1 = AsyncEngineSupervisor(parker=parker_s1)
    await eng_s1.load(
        cfg_shut,
        argv_override=[
            sys.executable, "-u", MOCK_ENGINE, "--serve",
            "--ctx=8192", "--reply-tokens=201,202,203", "--eos-id=2",
        ],
    )
    conv_c = [30 + (i % 40) for i in range(1200)]
    await run_gen(eng_s1, conv_c)
    conv_c_turn2 = conv_c + [201, 202, 203, 701, 702, 703]
    await run_gen(eng_s1, conv_c_turn2)
    assert parker_s1.stats()["saves"] == 0
    assert parker_s1.stats()["count"] == 0

    await eng_s1.shutdown()
    assert parker_s1.stats()["saves"] == 1
    assert parker_s1.stats()["count"] == 1

    parker_s2 = ConversationParker(mode="ssd", park_dir=pdir_shut, max_gb=1.0, min_tokens=512)
    assert parker_s2.stats()["count"] == 1
    eng_s2 = AsyncEngineSupervisor(parker=parker_s2)
    await eng_s2.load(
        cfg_shut,
        argv_override=[
            sys.executable, "-u", MOCK_ENGINE, "--serve",
            "--ctx=8192", "--reply-tokens=204,205", "--eos-id=2",
        ],
    )
    conv_c_turn3 = conv_c_turn2 + [201, 202, 203, 801, 802, 803]
    st_c3 = await run_gen(eng_s2, conv_c_turn3)
    assert st_c3["cached_tokens"] / len(conv_c_turn3) >= 0.95
    assert parker_s2.stats()["restores"] == 1
    await eng_s2.shutdown()


@pytest.mark.asyncio
async def test_ssd_periodic_safety_checkpoint_and_zero_stride(tmp_path: Path):
    async def run_gen(eng: AsyncEngineSupervisor, prompt: list[int]) -> dict:
        stats = {}
        async for ev in eng.generate(prompt, max_tokens=16, eos_ids={2}):
            if ev.kind == "done":
                stats = ev.stats
        return stats

    # A. Periodic safety checkpoint with save_stride=1000
    pdir_p = tmp_path / "park_periodic"
    parker_p = ConversationParker(mode="ssd", park_dir=pdir_p, max_gb=1.0, min_tokens=512, save_stride=1000)
    eng_p = AsyncEngineSupervisor(parker=parker_p)
    await eng_p.load(
        {
            "model": "/m/qwen4.gguf", "kv": "int8", "park": "ssd",
            "park_dir": str(pdir_p), "park_min_tokens": 512, "park_save_stride": 1000,
        },
        argv_override=[
            sys.executable, "-u", MOCK_ENGINE, "--serve",
            "--ctx=8192", "--reply-tokens=201,202,203", "--eos-id=2",
        ],
    )
    assert parker_p.stats()["save_stride"] == 1000

    # Turn 1: 700 tokens (>= min_tokens=512, < save_stride=1000) -> 0 saves
    conv = [15 + (i % 40) for i in range(700)]
    await run_gen(eng_p, conv)
    assert parker_p.stats()["saves"] == 0

    # Turn 2: reaches 1100+ tokens (>= max(512, 1000)) -> 1st safety checkpoint
    conv = conv + [201, 202, 203] + [301] * 400
    await run_gen(eng_p, conv)
    assert parker_p.stats()["saves"] == 1
    assert parker_p.stats()["count"] == 1

    # Turn 3: +400 tokens (< 1000 since last save) -> still 1 save
    conv = conv + [201, 202, 203] + [302] * 400
    await run_gen(eng_p, conv)
    assert parker_p.stats()["saves"] == 1

    # Turn 4: +700 more tokens (total delta >= 1000) -> 2nd safety checkpoint (updates in place)
    conv = conv + [201, 202, 203] + [303] * 700
    await run_gen(eng_p, conv)
    assert parker_p.stats()["saves"] == 2
    assert parker_p.stats()["count"] == 1
    await eng_p.unload()

    # B. save_stride=0 strictly never saves mid-session (only evict + shutdown)
    pdir_z = tmp_path / "park_zero_stride"
    parker_z = ConversationParker(mode="ssd", park_dir=pdir_z, max_gb=1.0, min_tokens=512, save_stride=0)
    eng_z = AsyncEngineSupervisor(parker=parker_z)
    await eng_z.load(
        {
            "model": "/m/qwen4.gguf", "kv": "int8", "park": "ssd",
            "park_dir": str(pdir_z), "park_min_tokens": 512, "park_save_stride": 0,
        },
        argv_override=[
            sys.executable, "-u", MOCK_ENGINE, "--serve",
            "--ctx=16384", "--reply-tokens=201,202,203", "--eos-id=2",
        ],
    )
    assert parker_z.stats()["save_stride"] == 0

    conv_z = [25 + (i % 40) for i in range(1200)]
    for step in range(3):
        await run_gen(eng_z, conv_z)
        assert parker_z.stats()["saves"] == 0, f"save_stride=0 must never save mid-session (step {step})"
        conv_z = conv_z + [201, 202, 203] + [400 + step] * 1500

    # Clean unload saves ONCE
    await eng_z.unload()
    assert parker_z.stats()["saves"] == 1
    assert parker_z.stats()["count"] == 1


@pytest.mark.asyncio
async def test_engine_park_skips_gracefully_on_batch_and_sfnx(tmp_path: Path):
    pdir = tmp_path / "park_skip"
    parker = ConversationParker(mode="ssd", park_dir=pdir, min_tokens=16)

    # Batch > 1 skips SAVE/RESTORE without raising
    eng_b = AsyncEngineSupervisor(parker=parker)
    await eng_b.load(
        {"model": "/m/q.gguf", "batch": 2, "park": "ssd", "park_dir": str(pdir), "park_min_tokens": 16},
        argv_override=[sys.executable, "-u", MOCK_ENGINE, "--serve", "--ctx=4096", "--batch=2", "--eos-id=2"],
    )
    res_save = await eng_b.save_session(str(pdir / "x.ses"))
    assert res_save["ok"] is False and res_save.get("skipped") is True
    await eng_b.unload()

    # sfnx skips SAVE/RESTORE without raising
    eng_s = AsyncEngineSupervisor(parker=parker)
    await eng_s.load(
        {"model": "/m/q.gguf", "tp": 2, "park": "ssd", "park_dir": str(pdir), "park_min_tokens": 16},
        argv_override=[sys.executable, "-u", MOCK_ENGINE, "--serve", "--mode=sfnx", "--ctx=4096", "--eos-id=2"],
        backend_override="sfnx",
    )
    res_rest = await eng_s.restore_session(str(pdir / "x.ses"))
    assert res_rest["ok"] is False and res_rest.get("skipped") is True
    await eng_s.unload()


@pytest.mark.asyncio
async def test_admin_park_endpoints_and_status_and_banner(tmp_path: Path):
    pdir = tmp_path / "park_api"
    tok = _build_test_tokenizer()
    fmt = ChatFormatter(tok)
    parker = ConversationParker(mode="ssd", park_dir=pdir, max_gb=5.0, min_tokens=16)
    stream = io.StringIO()
    con = ConsoleLog("normal", stream=stream, color=False)

    # Seed two entries directly
    for idx, eid in enumerate(("snap_a", "snap_b")):
        _, sp = parker.allocate_path(eid)
        Path(sp).write_bytes(b"z" * (4096 * (idx + 1)))
        parker.record_saved(ParkEntry(
            id=eid, path=sp, size_bytes=4096 * (idx + 1), mtime=time.time(), last_used=time.time() + idx,
            model_key="m|kv=int8|ikv=|ctx=4096|lora=none", n_tokens=600 + idx * 100,
            prefix_hashes=compute_prefix_hashes([1] * (600 + idx * 100)),
        ))

    eng = AsyncEngineSupervisor(console=con, parker=parker)
    await eng.load(
        {"model": "/m/q.gguf", "park": "ssd", "park_dir": str(pdir), "park_min_tokens": 16},
        argv_override=[sys.executable, "-u", MOCK_ENGINE, "--serve", "--ctx=4096", "--eos-id=2"],
        formatter_override=fmt,
    )
    cfg = ServerConfig(
        presets_file=str(tmp_path / "p.json"), web_dir=None,
        park="ssd", park_dir=str(pdir), park_max_gb=5.0, park_min_tokens=16,
        engine_override=eng, console_override=con,
    )
    con.print_startup_banner("127.0.0.1", 8080, cfg, 0, None, park_stats=parker.stats())
    banner_out = stream.getvalue()
    assert "Park" in banner_out and "ssd" in banner_out and "stride 16,384t" in banner_out

    app = create_app(cfg)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        st = (await client.get("/v1/status")).json()
        assert st["park"]["mode"] == "ssd"
        assert st["park"]["count"] == 2
        assert st["park"]["save_stride"] == 16384

        gp = (await client.get("/v1/park")).json()
        assert gp["count"] == 2
        assert len(gp["entries"]) == 2
        assert {e["id"] for e in gp["entries"]} == {"snap_a", "snap_b"}

        d1 = await client.delete("/v1/park/snap_a")
        assert d1.status_code == 200 and d1.json()["deleted"] == "snap_a" and d1.json()["count"] == 1
        d404 = await client.delete("/v1/park/nonexistent")
        assert d404.status_code == 404

        dall = await client.delete("/v1/park")
        assert dall.status_code == 200 and dall.json()["cleared"] == 1 and dall.json()["count"] == 0

    await eng.unload()


def test_webui_engine_keys_and_dom_parity():
    settings_js = (REPO_ROOT / "web" / "js" / "settings.js").read_text(encoding="utf-8")
    index_html = (REPO_ROOT / "web" / "index.html").read_text(encoding="utf-8")

    m = re.search(r"const ENGINE_KEYS\s*=\s*\[(.*?)\];", settings_js, re.S)
    assert m is not None, "ENGINE_KEYS not found in web/js/settings.js"
    js_keys = tuple(re.findall(r'"([^"]+)"', m.group(1)))
    assert js_keys == ENGINE_KEYS, f"JS/Python ENGINE_KEYS mismatch: {set(js_keys) ^ set(ENGINE_KEYS)}"

    for dom_id in (
        "e-park", "e-park-dir", "e-park-max-gb", "e-park-min-tokens", "e-park-save-stride",
        "e-conv-cache-mib", "e-conv-cache-slots", "e-conv-cache-min-free-mib", "e-prompt-cache",
    ):
        assert f'id="{dom_id}"' in index_html, f"missing DOM id {dom_id} in web/index.html"
        assert f'"{dom_id}"' in settings_js, f"missing DOM ref {dom_id} in web/js/settings.js"
