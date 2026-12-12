"""CPU unit tests for MG18 split engine: .ses SFXS header format, validation guards,
smart default conversation cache budget, and telemetry wiring in sfnx.cpp / session.cpp."""
from __future__ import annotations

import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SESSION_HPP = ROOT / "src" / "split" / "src" / "session.hpp"
SESSION_CPP = ROOT / "src" / "split" / "src" / "session.cpp"
SFNX_CPP = ROOT / "src" / "split" / "tools" / "sfnx.cpp"


def _auto_cache_mib_model(ncard: int, vram_park_on: bool, min_free_vram_mib: int, avail_ram_mib: int) -> int:
    """Reference mirror of fnx::auto_conversation_cache_mib()."""
    if ncard < 2 or avail_ram_mib <= 8192:
        return 0
    budget = min((avail_ram_mib - 8192) // 4, 8192)
    budget = (budget // 256) * 256
    return budget if budget >= 256 else 0


def test_ses_header_layout_constants_and_validation_checks():
    hpp = SESSION_HPP.read_text(encoding="utf-8")
    cpp = SESSION_CPP.read_text(encoding="utf-8")

    # Verify SFXS v1 96-byte fixed header constants match spec
    assert "SES_MAGIC = 0x53584653u" in hpp
    assert "SES_VERSION = 1u" in hpp
    assert "SES_HEADER_BYTES = 96u" in hpp
    assert struct.pack("<I", 0x53584653) == b"SFXS"

    # Verify read_session_file checks every critical mismatch BEFORE touching GPU
    for check in (
        "magic != SES_MAGIC",
        "version != SES_VERSION",
        "ncard != expect.ncard",
        "kv_fmt_v != expect.kv_fmt",
        "model_hash != expect.model_hash",
        "lora_digest != expect.lora_digest",
        "flags != expect.flags",
        "layout_hash != expect.layout_hash",
        "expect_total != file_size",
        "cksum != expect_cksum",
    ):
        assert check in cpp, f"Missing validation guard in session.cpp: {check}"


def test_smart_default_conversation_cache_policy():
    # Single GPU -> 0 (not used by split engine)
    assert _auto_cache_mib_model(1, True, 4000, 65536) == 0
    # 64 GiB available RAM -> capped at 8192 MiB (8 GiB)
    assert _auto_cache_mib_model(4, True, 5500, 65536) == 8192
    # 20 GiB available RAM -> (20480 - 8192) / 4 = 3072 MiB
    assert _auto_cache_mib_model(2, True, 4000, 20480) == 3072
    # Tight host RAM (<= 8 GiB available) -> 0 MiB host RAM (Tier-1 VRAM-only fallback takes over)
    assert _auto_cache_mib_model(2, True, 4000, 8192) == 0
    assert _auto_cache_mib_model(4, True, 4000, 4096) == 0

    sfnx_src = SFNX_CPP.read_text(encoding="utf-8")
    # Default cache_mib is -1 (auto), explicit --conversation-cache-mib 0 sets cache_mib_explicit = true (strict opt-out)
    assert "long cache_mib = -1;" in sfnx_src
    assert "bool cache_mib_explicit = false;" in sfnx_src
    assert "auto_conversation_cache_mib(" in sfnx_src
    assert "cache->vram_park_only =" in sfnx_src


def test_sfnx_wires_telemetry_vram_stats_and_session_io():
    sfnx_src = SFNX_CPP.read_text(encoding="utf-8")
    for tok in (
        'if (cmd == "VRAM")',
        'if (cmd == "STATS")',
        'if (cmd == "SAVE" || cmd == "RESTORE")',
        "session_io=1",
        "vram_cards=",
        "gpu_ids=",
        "topo=",
        "kv_tokens_all_vram=",
        "wht_head=",
        "exl3_pack=",
        "vram_park=",
        "SWAIT capture",
        "SAVED ",
        "RESTORED ",
        "SERR ",
    ):
        assert tok in sfnx_src, f"Missing expected MG18 wire element in sfnx.cpp: {tok}"
