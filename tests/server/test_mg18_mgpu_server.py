"""Unit tests for MG18: multi-GPU per-card VRAM/topology telemetry, sfnx .ses SAVE/RESTORE,
EXL3 pack quant UX, and clean --tp 2 / --tp 4 / --tp auto + --pack argv forwarding."""
from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

import httpx
import pytest

from server.app import ServerConfig, create_app
from server.console import ConsoleLog
from server.engine import AsyncEngineSupervisor, parse_vram_cards
from server.park import ConversationParker
from server.presets import build_engine_argv


def test_parse_vram_cards_valid_and_edge_cases():
    cards = parse_vram_cards("10420/16303:5883,10410/16303:5893,10400/16303:5903,10390/16303:5913", "0,1,2,3")
    assert len(cards) == 4
    assert cards[0] == {"card": 0, "gpu_id": 0, "used_mib": 10420, "total_mib": 16303, "free_mib": 5883}
    assert cards[3] == {"card": 3, "gpu_id": 3, "used_mib": 10390, "total_mib": 16303, "free_mib": 5913}

    # Explicit non-contiguous GPU IDs (e.g. PCI order 2,3)
    cards2 = parse_vram_cards("8000/16384:8384,8100/16384:8284", [2, 3])
    assert [c["gpu_id"] for c in cards2] == [2, 3]

    # Missing :free falls back to total - used; empty/garbage ignored gracefully
    cards_nofree = parse_vram_cards("4096/16384")
    assert cards_nofree == [{"card": 0, "gpu_id": 0, "used_mib": 4096, "total_mib": 16384, "free_mib": 12288}]
    assert parse_vram_cards("") == []
    assert parse_vram_cards("not_a_number/bad:xyz") == []


def test_tp_argv_pack_kv_f16_and_single_gpu_flag_stripping(tmp_path: Path):
    # Create synthetic EXL3 pack and non-EXL3 GGUF pack
    exl3_dir = tmp_path / "pack_exl3_v42"
    exl3_dir.mkdir()
    (exl3_dir / "native_experts.txt").write_text(
        "# slender native experts v8: layer gu_type d_type offset blob (n_expert 256)\n"
        "0 244 244 0 1588480\n",
        encoding="utf-8",
    )

    # 1. --tp 4 defaults to lossless --kv f16 and forwards EXL3 --pack while stripping single-GPU-only flags
    argv4, be4 = build_engine_argv({
        "model": "/m/Qwen4.gguf",
        "tp": 4,
        "pack": str(exl3_dir),
        "ram_keep_gib": 6.0,
        "ple_io": "ram",
        "resident_experts": True,
        "batch_mtp": True,
        "kv_resident": 4096,
        "extra_args": "--ram-keep-gib 4 --ple-io mmap --resident-experts --kv-resident 2048 --lookup 15 --lookup 12",
    })
    assert be4 == "sfnx"
    assert argv4[argv4.index("--tp") + 1] == "4"
    assert argv4[argv4.index("--pack") + 1] == str(exl3_dir)
    assert argv4[argv4.index("--kv") + 1] == "f16"
    for banned in ("--ram-keep-gib", "--ple-io", "--resident-experts", "--batch-mtp", "--kv-resident"):
        assert banned not in argv4, f"{banned} leaked into --tp 4 argv: {argv4}"
    # Deduplicated --lookup keeps last value (12)
    assert argv4.count("--lookup") == 1
    assert argv4[argv4.index("--lookup") + 1] == "12"

    # Explicit --kv int8 on --tp 4 overrides default f16 cleanly
    argv4_q8, _ = build_engine_argv({"model": "/m/Qwen4.gguf", "tp": 4, "kv": "int8"})
    assert argv4_q8.count("--kv") == 1
    assert argv4_q8[argv4_q8.index("--kv") + 1] == "int8"

    # --tp 4 with --spec 1 MUST preserve --mtp (sfnx requires --mtp even when --spec 1)
    argv4_s1, _ = build_engine_argv({"model": "/m/Qwen4.gguf", "mtp": "/m/Qwen4.gguf", "tp": 4, "spec": 1})
    assert argv4_s1[argv4_s1.index("--spec") + 1] == "1"
    assert argv4_s1[argv4_s1.index("--mtp") + 1] == "/m/Qwen4.gguf"

    # 2. --tp 2 forwards --pack, does NOT force --kv f16, strips single-GPU flags
    argv2, be2 = build_engine_argv({
        "model": "/m/Qwen4.gguf",
        "tp": 2,
        "pack": str(exl3_dir),
        "ram_keep_gib": 4.0,
        "ple_io": "ram",
    })
    assert be2 == "sfnx"
    assert argv2[argv2.index("--tp") + 1] == "2"
    assert argv2[argv2.index("--pack") + 1] == str(exl3_dir)
    assert "--kv" not in argv2
    assert "--ram-keep-gib" not in argv2
    assert "--ple-io" not in argv2

    # 3. --tp auto forwards --tp auto, --gpu, --pack, and strips conflicting single-GPU flags
    argv_auto, be_auto = build_engine_argv({
        "model": "/m/Qwen4.gguf",
        "tp": "auto",
        "gpu": "0,1,2,3",
        "pack": str(exl3_dir),
        "ram_keep_gib": 8.0,
        "ple_io": "ram",
        "extra_args": "--ram-keep-gib 2 --ple-io mmap --tp 2 --model /override/dup.gguf",
    })
    assert be_auto == "slenderengine"
    assert argv_auto.count("--tp") == 1 and argv_auto[argv_auto.index("--tp") + 1] == "auto"
    assert argv_auto.count("--model") == 1 and argv_auto[argv_auto.index("--model") + 1] == "/m/Qwen4.gguf"
    assert argv_auto[argv_auto.index("--gpu") + 1] == "0,1,2,3"
    assert argv_auto[argv_auto.index("--pack") + 1] == str(exl3_dir)
    assert "--ram-keep-gib" not in argv_auto
    assert "--ple-io" not in argv_auto

    # 4. Sibling pack auto-detection on --tp 2: picks EXL3 sibling, ignores non-EXL3 GGUF pack
    mdir_gguf = tmp_path / "gguf_only"
    mdir_gguf.mkdir()
    m_gguf = mdir_gguf / "Qwen4.gguf"
    m_gguf.write_bytes(b"GGUF")
    p_non_exl3 = mdir_gguf / "pack_q4"
    p_non_exl3.mkdir()
    (p_non_exl3 / "native_experts.txt").write_text(
        "# slender native experts v3: Qwen4.gguf\n0 23 13 0 1835008 0 0 0\n",
        encoding="utf-8",
    )
    argv2_no_pack, _ = build_engine_argv({"model": str(m_gguf), "tp": 2})
    assert "--pack" not in argv2_no_pack

    mdir_exl3 = tmp_path / "exl3_sib"
    mdir_exl3.mkdir()
    m_exl3 = mdir_exl3 / "Qwen4.gguf"
    m_exl3.write_bytes(b"GGUF")
    p_exl3_sib = mdir_exl3 / "pack_exl3"
    p_exl3_sib.mkdir()
    (p_exl3_sib / "native_experts.txt").write_text(
        "# slender native experts v8 (n_expert 256)\n0 244 244 0 1588480\n",
        encoding="utf-8",
    )
    argv2_sib, _ = build_engine_argv({"model": str(m_exl3), "tp": 2})
    assert "--pack" in argv2_sib and argv2_sib[argv2_sib.index("--pack") + 1] == str(p_exl3_sib)


@pytest.mark.asyncio
async def test_sfnx_mgpu_telemetry_status_console_and_session_io(tmp_path: Path):
    """End-to-end mock sfnx emitting MG18 INFO/VRAM telemetry + SAVE/RESTORE."""
    script = tmp_path / "mock_mg18_sfnx.py"
    script.write_text(
        """
import json, os, sys
print(
    "INFO engine=sfnx version=0.2 spec=6 conversation_cache_mib=8192 session_io=1 "
    "vram_used_mib=41600 vram_free_mib=23612 vram_total_mib=65212 "
    "tp=4 gpu_ids=0,1,2,3 topo=2x2-PIX "
    "vram_cards=10400/16303:5903,10400/16303:5903,10400/16303:5903,10400/16303:5903 "
    "kv_tokens_all_vram=262144 kv_fmt=f16 wht_head=1 exl3_pack=1 exl3_mode=tp exl3_bpw=4.0 "
    "vram_park=1 conversation_cache_mode=auto cache_parked=0 cache_vram_parked=0 cache_ram_mib=0 cache_evictions=0",
    flush=True,
)
print("READY 262144 stop", flush=True)
live = []
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    if line == "QUIT":
        break
    if line.startswith("VRAM"):
        print(
            "VRAM used_mib=41700 free_mib=23512 total_mib=65212 tp=4 gpu_ids=0,1,2,3 topo=2x2-PIX "
            "vram_cards=10425/16303:5878,10425/16303:5878,10425/16303:5878,10425/16303:5878 "
            "kv_tokens_all_vram=262144 kv_fmt=f16 wht_head=1 exl3_pack=1 vram_park=1",
            flush=True,
        )
    elif line.startswith("SAVE "):
        path = line[5:]
        if not live:
            print("SERR invalid 0 no complete session to save", flush=True)
            continue
        print("SWAIT capture 30", flush=True)
        data = json.dumps({"tokens": live}).encode("utf-8")
        with open(path, "wb") as fh:
            fh.write(data)
        print(f"SESSION {len(data)} {len(data)}", flush=True)
        print(f"SAVED {len(live)} {len(data)} 4.2", flush=True)
    elif line.startswith("RESTORE "):
        path = line[8:]
        if not os.path.isfile(path):
            print("SERR io 0 file not found", flush=True)
            continue
        data = open(path, "rb").read()
        live = json.loads(data.decode("utf-8"))["tokens"]
        print(f"SESSION {len(data)} {len(data)}", flush=True)
        print(f"RESTORED {len(live)} {len(data)} 3.1", flush=True)
    elif line.startswith("GEN "):
        parts = line.split()
        ids = [int(x) for x in parts[-1].split(",") if x]
        reuse = 0
        while reuse < len(live) and reuse < len(ids) and live[reuse] == ids[reuse]:
            reuse += 1
        print(f"RESUME {reuse}", flush=True)
        print("T 101", flush=True)
        print("T 102", flush=True)
        print("T 2", flush=True)
        live = ids + [101, 102]
        print(f"DONE 3 {len(ids)} 2.0 5.0 stop 1 2 {reuse}", flush=True)
""",
        encoding="utf-8",
    )

    buf = io.StringIO()
    con = ConsoleLog("normal", stream=buf, color=False)
    pdir = tmp_path / "park_mgpu"
    parker = ConversationParker(mode="ssd", park_dir=pdir, min_tokens=16)
    eng = AsyncEngineSupervisor(console=con, parker=parker)
    await eng.load(
        {"model": "/fake/Qwen4-35B-A3B.gguf", "tp": 4, "kv": "f16", "park": "ssd", "park_dir": str(pdir), "park_min_tokens": 16},
        argv_override=[sys.executable, "-u", str(script)],
        backend_override="sfnx",
    )
    app = create_app(ServerConfig(presets_file=str(tmp_path / "p.json"), web_dir=None, engine_override=eng, console_override=con))
    try:
        # Console ready line displays TP4 (2x2-PIX), per-card VRAM, EXL3 quant, WHT, vram_park!
        out = buf.getvalue()
        assert "TP4 (2x2-PIX)" in out
        assert "EXL3 (4.0bpw)" in out
        assert "4x 10.2/15.9 GiB" in out
        assert "WHT" in out
        assert "vram_park" in out

        # /v1/status exposes full multi-GPU telemetry without breaking single-GPU fields
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            st = (await client.get("/v1/status")).json()
            assert st["quant"] == "EXL3 (4.0bpw)"
            assert st["vram"]["used_mib"] == 41600
            assert st["vram"]["total_mib"] == 65212
            assert len(st["vram"]["cards"]) == 4
            assert st["multi_gpu"]["tp"] == 4
            assert st["multi_gpu"]["topo"] == "2x2-PIX"
            assert st["multi_gpu"]["gpu_ids"] == [0, 1, 2, 3]
            assert st["multi_gpu"]["kv_tokens_all_vram"] == 262144
            assert st["multi_gpu"]["wht_head"] is True
            assert st["multi_gpu"]["exl3_pack"] is True
            assert st["multi_gpu"]["vram_park"] is True
            assert st["multi_gpu"]["session_io"] is True

        # Live VRAM query works on MG18 sfnx
        live_vram = await eng.query_vram()
        assert live_vram["used_mib"] == 41700
        assert len(live_vram["cards"]) == 4
        assert live_vram["cards"][0]["used_mib"] == 10425

        # Session SAVE/RESTORE is enabled transparently on MG18 sfnx (session_io=1)
        assert eng._session_supported() is True
        assert "|tp=4" in eng._model_key()
        prompt = list(range(10, 40))
        async for _ in eng.generate(prompt, max_tokens=8, eos_ids={2}):
            pass
        ses_path = str(tmp_path / "mgpu.ses")
        sv = await eng.save_session(ses_path)
        assert sv["ok"] is True and sv["tokens"] == 32
        rs = await eng.restore_session(ses_path)
        assert rs["ok"] is True and rs["tokens"] == 32
    finally:
        await eng.unload()
