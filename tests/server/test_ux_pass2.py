"""UX Pass 2 tests: binary discovery, native model discovery, happy-path flag parity, OOM-safe defaults and batch truth."""
from __future__ import annotations

import io
import json
import struct
import sys
from pathlib import Path

import pytest

import server.presets as presets_mod
from server.app import parse_args
from server.console import ConsoleLog
from server.engine import AsyncEngineSupervisor
from server.presets import EngineBinaryNotFound, build_engine_argv, discover_models, peek_model_meta

MOCK_ENGINE = str(Path(__file__).resolve().parent / "mock_engine.py")


# ----------------------------------------------------------------------------------------------------------------
# Fixtures / helpers
# ----------------------------------------------------------------------------------------------------------------
def _write_synthetic_gguf(path: Path, *, arch: str, name: str, file_type: int = 15,
                          ctx: int = 131072, blocks: int = 48, split_count: int = 1, split_no: int = 0) -> Path:
    """Minimal valid GGUF header `peek_gguf` can read without reading tensors."""
    buf = bytearray()
    buf += struct.pack("<IIQQ", 0x46554747, 3, 2, 8)  # magic, v3, 2 tensors, 8 kv entries

    def add_str(s: str) -> None:
        b = s.encode("utf-8")
        buf.extend(struct.pack("<Q", len(b)))
        buf.extend(b)

    def kv_str(k: str, v: str) -> None:
        add_str(k)
        buf.extend(struct.pack("<I", 8))
        add_str(v)

    def kv_u32(k: str, v: int) -> None:
        add_str(k)
        buf.extend(struct.pack("<II", 4, v))

    kv_str("general.architecture", arch)
    kv_str("general.name", name)
    kv_u32("general.file_type", file_type)
    kv_u32(f"{arch}.context_length", ctx)
    kv_u32(f"{arch}.block_count", blocks)
    kv_u32("split.count", split_count)
    kv_u32("split.no", split_no)
    add_str("tokenizer.ggml.tokens")
    buf.extend(struct.pack("<IIQ", 9, 8, 8))
    for i in range(8):
        add_str(f"tok_{i}")
    buf.extend(b"\x00" * 256)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))
    return path


def _write_nemochonk_dir(d: Path, *, with_tekken: bool = True, with_mistral_fields: bool = True,
                         bank: bytes | None = None) -> Path:
    """Synthetic NemoChonk snapshot: params.json (+ tekken.json) and safetensors shards."""
    d.mkdir(parents=True, exist_ok=True)
    params: dict = {"dim": 64, "head_dim": 32, "hidden_dim": 128, "n_heads": 2, "n_kv_heads": 1,
                    "vocab_size": 64, "max_position_embeddings": 4096, "n_layers": 8,
                    "moe": {"experts_fake_quant": "mxfp4"}}
    if with_mistral_fields:
        params["hybrid_layer_pattern"] = "M-M"
        params["gdp"] = {}
    (d / "params.json").write_text(json.dumps(params), encoding="utf-8")
    if with_tekken:
        (d / "tekken.json").write_text("{}", encoding="utf-8")
    (d / "consolidated-00001-of-00002.safetensors").write_bytes(b"\x00" * 32)
    (d / "consolidated-00002-of-00002.safetensors").write_bytes(b"\x00" * 16)
    if bank is not None:
        (d / "nc_experts.bank").write_bytes(bank)
    return d


def _write_inkling_dir(d: Path, *, shard_bytes: int = 24) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(
        json.dumps({"model_type": "inkling2", "max_position_embeddings": 65536, "num_hidden_layers": 24}),
        encoding="utf-8",
    )
    (d / "model-00001-of-00001.safetensors").write_bytes(b"\x00" * shard_bytes)
    return d


def _flag(argv: list[str], flag: str) -> str:
    assert flag in argv, f"expected {flag!r} in {argv}"
    idx = argv.index(flag)
    assert idx + 1 < len(argv), f"missing value after {flag!r} in {argv}"
    return argv[idx + 1]


# ----------------------------------------------------------------------------------------------------------------
# Task 1.1: build/<preset>/ binary auto-discovery + actionable error when missing
# ----------------------------------------------------------------------------------------------------------------
@pytest.mark.real_binary_lookup
def test_build_preset_binary_auto_discovery(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(presets_mod, "_repo_root", lambda: tmp_path)
    monkeypatch.setattr(presets_mod.shutil, "which", lambda _name: None)
    suf = presets_mod._exe_suffix()
    preset_dir = tmp_path / "build" / "win-msvc-cuda-sm89"
    preset_dir.mkdir(parents=True)
    exe = preset_dir / f"slenderengine{suf}"
    exe.write_bytes(b"MZ")

    dirs = presets_mod._default_bin_dirs()
    assert preset_dir in dirs, f"build/<preset>/ not searched: {dirs}"
    assert presets_mod._find_binary(["slenderengine", "strata"], None) == str(exe)

    warns: list[str] = []
    argv, backend = build_engine_argv({"model": "/m/q.gguf"}, warn=warns.append)
    assert backend == "slenderengine"
    assert Path(argv[0]) == exe
    assert argv[1] == "--serve"
    assert warns == []


@pytest.mark.real_binary_lookup
def test_build_preset_release_subdir_auto_discovery(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(presets_mod, "_repo_root", lambda: tmp_path)
    monkeypatch.setattr(presets_mod.shutil, "which", lambda _name: None)
    suf = presets_mod._exe_suffix()
    rel_dir = tmp_path / "build" / "cuda-native" / "Release"
    rel_dir.mkdir(parents=True)
    exe = rel_dir / f"slenderengine{suf}"
    exe.write_bytes(b"MZ")

    dirs = presets_mod._default_bin_dirs()
    assert rel_dir in dirs, f"build/<preset>/Release/ not searched: {dirs}"
    argv, _ = build_engine_argv({"model": "/m/q.gguf"})
    assert Path(argv[0]) == exe


@pytest.mark.real_binary_lookup
def test_missing_binary_raises_clear_actionable_error(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(presets_mod, "_repo_root", lambda: tmp_path)
    monkeypatch.setattr(presets_mod.shutil, "which", lambda _name: None)

    with pytest.raises(EngineBinaryNotFound) as ei:
        presets_mod._find_binary(["slenderengine", "strata"], None)
    msg = str(ei.value)
    assert "SlenderEngine binary not found" in msg
    assert "slenderengine" in msg and "strata" in msg
    assert str(tmp_path / "build") in msg, "searched directories must be listed"
    assert "PATH" in msg
    assert "cmake --preset" in msg and "--bin-dir" in msg
    assert str(tmp_path / "build") in ei.value.searched

    # build_engine_argv surfaces the same actionable error and lists an explicit --bin-dir too.
    custom_bin = tmp_path / "custom-bin"
    with pytest.raises(EngineBinaryNotFound) as ei2:
        build_engine_argv({"model": "/m/q.gguf"}, bin_dir=custom_bin)
    msg2 = str(ei2.value)
    assert str(custom_bin) in msg2
    assert "--bin-dir" in msg2 and "cmake --preset" in msg2


# ----------------------------------------------------------------------------------------------------------------
# Task 1.2: discover_models() + peek_model_meta() for native params.json / config.json directories
# ----------------------------------------------------------------------------------------------------------------
def test_peek_and_discover_native_nemochonk_and_config_dirs(tmp_path: Path):
    nc = _write_nemochonk_dir(tmp_path / "snaps" / "NemoChonk-Nano-95B-A7B-Preview", bank=b"bank")
    # Recognized by Mistral NemoChonk fields even without tekken.json.
    nc_fields = _write_nemochonk_dir(tmp_path / "snaps" / "NemoChonk-FieldsOnly", with_tekken=False,
                                     with_mistral_fields=True)
    # params.json without NemoChonk fields and without tekken.json is NOT a NemoChonk snapshot.
    _write_nemochonk_dir(tmp_path / "snaps" / "NotNemoChonk", with_tekken=False, with_mistral_fields=False)
    ink = _write_inkling_dir(tmp_path / "ckpts" / "Inkling-2-Mini-NVFP4")
    q4 = _write_synthetic_gguf(tmp_path / "gguf" / "Qwen4-35B-Q4_K_M-00001-of-00002.gguf",
                               arch="qwen4exp", name="Qwen4-Test")

    nc_meta = peek_model_meta(nc)
    assert nc_meta["arch"] == "nemochonk"
    assert nc_meta["name"] == "NemoChonk-Nano-95B-A7B-Preview"
    assert nc_meta["context_length"] == 4096
    assert nc_meta["block_count"] == 8
    assert nc_meta["quant"] == "MXFP4"
    assert peek_model_meta(nc_fields)["arch"] == "nemochonk"
    assert peek_model_meta(tmp_path / "snaps" / "NotNemoChonk") == {}

    ink_meta = peek_model_meta(ink)
    assert ink_meta["arch"] == "inkling2"
    assert ink_meta["context_length"] == 65536
    assert ink_meta["block_count"] == 24
    assert ink_meta["quant"] == "NVFP4"

    found = {m["path"]: m for m in discover_models([tmp_path])}
    # Native NemoChonk snapshot directory is listed alongside GGUF files.
    assert str(nc) in found, f"native NemoChonk dir missing from {sorted(found)}"
    m = found[str(nc)]
    assert m["arch"] == "nemochonk" and m["name"] == "NemoChonk-Nano-95B-A7B-Preview"
    assert m["shard_count"] == 2 and m["size_bytes"] == 48
    assert m["bank"] == str(nc / "nc_experts.bank")
    assert m["context_length"] == 4096 and m["block_count"] == 8 and m["quant"] == "MXFP4"
    # Native config.json checkpoint directory.
    assert str(ink) in found
    mi = found[str(ink)]
    assert mi["arch"] == "inkling2" and mi["shard_count"] == 1 and mi["size_bytes"] == 24
    assert mi["context_length"] == 65536 and mi["block_count"] == 24
    # GGUF models are still listed as before.
    assert str(q4) in found and found[str(q4)]["arch"] == "qwen4exp"
    # A params.json that is not a NemoChonk snapshot is not listed as a model.
    assert str(tmp_path / "snaps" / "NotNemoChonk") not in found


# ----------------------------------------------------------------------------------------------------------------
# Task 2: per-family flag normalization + unsupported-flag warnings + --tp guard
# ----------------------------------------------------------------------------------------------------------------
def test_flag_normalization_nemochonk_forward_warn_and_drop(tmp_path: Path):
    nc = _write_nemochonk_dir(tmp_path / "NemoChonk-Nano-95B-A7B-Preview")
    bank = tmp_path / "nc_experts.bank"
    bank2 = tmp_path / "drive2" / "nc_experts.bank"
    warns: list[str] = []
    argv, backend = build_engine_argv({
        "model": str(nc),
        "max_context": 4096,
        "ssd": str(bank),
        "ssd2": str(bank2),
        "ram_cache_gib": 8,
        "host_embed": True,
        "vram_slots": 40,
        "batch": 1,
        # Everything below is unsupported for NemoChonk: warned once and dropped, not forwarded.
        "kv": "q8_0",
        "lora": ["/m/a.gguf"],
        "draft": "/m/d.pack",
        "spec": 4,
        "pack": "/m/pack",
        "tp": 1,
        "mtp": "/m/mtp.gguf",
        "mmproj": "/m/mmproj.gguf",
        "vram_budget": 9.0,
        "host_cap": 7.5,
        "reserve_mib": 1024,
        "extra_args": ["--no-graph", "--pack", "/m/extra-pack"],
    }, warn=warns.append)
    assert backend == "slenderengine"
    assert argv[1] == "--serve"
    assert _flag(argv, "--model") == str(nc)
    assert _flag(argv, "--ctx") == "4096"
    assert _flag(argv, "--ssd") == str(bank)
    assert _flag(argv, "--ssd2") == str(bank2)
    assert _flag(argv, "--ram-cache-gib") == "8"
    assert "--host-embed" in argv and "--no-host-embed" not in argv
    assert _flag(argv, "--vram-slots") == "40"
    assert "--no-graph" in argv  # extra_args pass through
    for banned in ("--kv", "--lora", "--draft", "--spec", "--pack", "--tp", "--mtp", "--mmproj",
                   "--vram-budget", "--host-cap", "--reserve-mib", "--batch"):
        assert banned not in argv, f"{banned} leaked to NemoChonk argv: {argv}"
    joined = "\n".join(warns)
    for flag in ("--kv", "--lora", "--draft", "--spec", "--pack", "--mtp", "--mmproj", "--vram-budget",
                 "--host-cap", "--reserve-mib"):
        assert f"{flag} is not supported for NemoChonk" in joined, f"missing warning for {flag}: {joined}"
    # Warn once: each flag is reported exactly once even though --pack also appears in extra_args.
    assert sum(1 for w in warns if w.startswith("--pack is not supported")) == 1

    # --no-host-embed / --ram 0 / --vram-slots are forwarded; explicit values are preserved.
    warns = []
    argv, _ = build_engine_argv({
        "model": str(nc), "host_embed": False, "ram_cache_gib": 0, "ssd2": str(bank2),
    }, warn=warns.append)
    assert "--no-host-embed" in argv and "--host-embed" not in argv
    assert _flag(argv, "--ram-cache-gib") == "0"
    assert _flag(argv, "--ssd2") == str(bank2)
    assert warns == []


def test_flag_normalization_inkling2_and_minicpm5(tmp_path: Path):
    ink = _write_inkling_dir(tmp_path / "Inkling-2-Mini-NVFP4")
    warns: list[str] = []
    argv, _ = build_engine_argv({
        "model": str(ink), "draft": "auto", "vram_budget": 9.0, "spec": 8, "kv": "q8_0",
        "max_context": 262144,
    }, warn=warns.append)
    assert warns == []
    assert _flag(argv, "--drafter") == "auto"          # --draft mapped to --drafter
    assert "--draft" not in argv
    assert _flag(argv, "--vram-budget") == "9"
    assert _flag(argv, "--spec") == "8"
    assert _flag(argv, "--kv") == "q8_0"
    assert _flag(argv, "--ctx") == "262144"

    # --kv fp16 is warned about and dropped (never crashes the Inkling backend).
    warns = []
    argv, _ = build_engine_argv({"model": str(ink), "kv": "fp16"}, warn=warns.append)
    assert "--kv" not in argv and "--inkling-kv" not in argv
    assert any("fp16" in w and "not supported for Inkling 2 Mini" in w for w in warns), warns
    # The same --kv fp16 coming through extra_args is dropped too.
    warns = []
    argv, _ = build_engine_argv({"model": str(ink), "extra_args": ["--kv", "fp16"]}, warn=warns.append)
    assert "--kv" not in argv
    assert any("fp16" in w for w in warns), warns

    # CLI round-trip: --draft, --vram-budget and --spec reach the Inkling argv as --drafter/--vram-budget/--spec.
    cfg = parse_args(["-m", str(ink), "--draft", "auto", "--vram-budget", "9.0", "--spec", "8"])
    warns = []
    argv, _ = build_engine_argv(cfg.initial_engine, warn=warns.append)
    assert warns == []
    assert _flag(argv, "--drafter") == "auto" and "--draft" not in argv
    assert _flag(argv, "--vram-budget") == "9" and _flag(argv, "--spec") == "8"

    # MiniCPM5: --draft -> --drafter, --vram-budget/'auto' forwarded; --kv is unsupported and warned about.
    mc = _write_synthetic_gguf(tmp_path / "MiniCPM5-15B-A2.5B-Q4_K_M.gguf", arch="minicpm5_moe",
                               name="MiniCPM5-15B-A2.5B")
    warns = []
    argv, _ = build_engine_argv({
        "model": str(mc), "draft": "auto", "vram_budget": "auto", "spec": 4, "kv": "q8_0",
    }, warn=warns.append)
    assert _flag(argv, "--drafter") == "auto" and "--draft" not in argv
    assert _flag(argv, "--vram-budget") == "auto"
    assert _flag(argv, "--spec") == "4"
    assert "--kv" not in argv
    assert any("--kv is not supported for MiniCPM5-15B-A2.5B" in w for w in warns), warns


def test_flag_normalization_gemma4(tmp_path: Path):
    gm = _write_synthetic_gguf(tmp_path / "gemma-4-26B-A4B-Q4_K_M.gguf", arch="gemma4", name="Gemma 4 26B-A4B")
    warns: list[str] = []
    argv, _ = build_engine_argv({
        "model": str(gm), "vram_reserve_mib": 1024, "host_cap": 7.5,
        "mmproj": "/m/mmproj.gguf", "mtp": "/m/mtp.gguf", "kv": "q8_0",
    }, warn=warns.append)
    assert warns == []
    assert _flag(argv, "--reserve-mib") == "1024"      # --vram-reserve-mib mapped to --reserve-mib
    assert "--vram-reserve-mib" not in argv
    assert _flag(argv, "--host-cap") == "7.5"
    assert _flag(argv, "--mmproj") == "/m/mmproj.gguf"
    assert _flag(argv, "--mtp") == "/m/mtp.gguf"
    assert _flag(argv, "--kv") == "q8_0"

    # Explicit --reserve-mib wins over the mapped --vram-reserve-mib (loudly).
    warns = []
    argv, _ = build_engine_argv({"model": str(gm), "reserve_mib": 512, "vram_reserve_mib": 1024}, warn=warns.append)
    assert _flag(argv, "--reserve-mib") == "512"
    assert any("--vram-reserve-mib 1024 is ignored" in w for w in warns), warns

    # Unsupported flags are warned about and dropped for Gemma 4.
    warns = []
    argv, _ = build_engine_argv({"model": str(gm), "draft": "/m/d.pack", "spec": 4, "vram_budget": 9.0},
                                warn=warns.append)
    for banned in ("--draft", "--spec", "--vram-budget"):
        assert banned not in argv, f"{banned} leaked to Gemma 4 argv: {argv}"
    joined = "\n".join(warns)
    assert "--draft is not supported for Gemma 4 26B-A4B" in joined
    assert "--spec is not supported for Gemma 4 26B-A4B" in joined
    assert "--vram-budget is not supported for Gemma 4 26B-A4B" in joined


def test_flag_normalization_qwen4exp_dual_ssd_and_unsupported_warnings(tmp_path: Path):
    q4 = _write_synthetic_gguf(tmp_path / "Qwen4-35B-Q4_K_M-00001-of-00002.gguf", arch="qwen4exp",
                               name="Qwen4-35B-A3B")
    d1 = tmp_path / "ssd1"
    d2 = tmp_path / "ssd2"
    d1.mkdir()
    d2.mkdir()

    # --ssd + --ssd2 directories map to --ssd-stripe <d1>,<d2>; existing Qwen4 flags keep working.
    warns: list[str] = []
    argv, backend = build_engine_argv({
        "model": str(q4), "ssd": str(d1), "ssd2": str(d2), "pack": "/m/pack",
        "resident_experts": True, "ram_keep_gib": 4, "kv": "int8",
    }, warn=warns.append)
    assert backend == "slenderengine"
    assert _flag(argv, "--ssd-stripe") == f"{d1},{d2}"
    assert "--ssd" not in argv and "--ssd2" not in argv
    assert _flag(argv, "--pack") == "/m/pack"
    assert "--resident-experts" in argv and _flag(argv, "--ram-keep-gib") == "4"
    assert warns == []

    # An explicit --ssd-stripe wins; --ssd/--ssd2 are ignored with a warning.
    warns = []
    argv, _ = build_engine_argv({"model": str(q4), "ssd": str(d1), "ssd2": str(d2),
                                 "ssd_stripe": f"{d1},{d2}"}, warn=warns.append)
    assert _flag(argv, "--ssd-stripe") == f"{d1},{d2}"
    assert any("--ssd/--ssd2 are ignored" in w for w in warns), warns

    # A lone --ssd has no single-drive meaning: warn and do not stripe.
    warns = []
    argv, _ = build_engine_argv({"model": str(q4), "ssd": str(d1)}, warn=warns.append)
    assert "--ssd-stripe" not in argv
    assert any("--ssd alone has no effect for Qwen4 / Flash-Next" in w for w in warns), warns

    # Non-directory --ssd/--ssd2 fails with an actionable error instead of letting the engine fall back silently.
    with pytest.raises(ValueError, match="is not a directory"):
        build_engine_argv({"model": str(q4), "ssd": str(tmp_path / "missing1"), "ssd2": str(d2)})

    # New flags that the legacy Qwen4 / Flash-Next parser does not take are warned about and dropped.
    warns = []
    argv, _ = build_engine_argv({
        "model": str(q4), "ram_cache_gib": 8, "vram_budget": 9.0, "host_cap": 7.5,
        "reserve_mib": 1024, "drafter": "auto", "host_embed": True, "vram_slots": 32,
    }, warn=warns.append)
    for banned in ("--ram-cache-gib", "--vram-budget", "--host-cap", "--reserve-mib",
                   "--drafter", "--host-embed", "--vram-slots"):
        assert banned not in argv, f"{banned} leaked to Qwen4 argv: {argv}"
    joined = "\n".join(warns)
    for flag in ("--ram-cache-gib", "--vram-budget", "--host-cap", "--reserve-mib",
                 "--drafter", "--host-embed", "--vram-slots"):
        assert f"{flag} is not supported for Qwen4 / Flash-Next" in joined, f"missing warning for {flag}: {joined}"


def test_qwen4_dflash2_selector_keeps_companion_draft_pack(tmp_path: Path):
    """`draft: dflash2` + extra `--draft-pack PATH` must both reach the engine (the setup CLI-config shape).

    A first-class `draft` that is itself a .pack path still overrides any --draft-pack / --draft-model in extra_args.
    """
    q4 = _write_synthetic_gguf(tmp_path / "Qwen4-35B-Q4_K_M-00001-of-00002.gguf", arch="qwen4exp", name="Qwen4")
    warns: list[str] = []
    argv, _ = build_engine_argv({
        "model": str(q4), "draft": "dflash2", "spec": 6,
        "extra_args": ["--draft-pack", "/m/df2.pack", "--draft-fallback", "none"],
    }, warn=warns.append)
    assert _flag(argv, "--draft") == "dflash2"
    assert _flag(argv, "--draft-pack") == "/m/df2.pack"
    assert _flag(argv, "--spec") == "6" and _flag(argv, "--draft-fallback") == "none"
    assert warns == []

    # First-class pack path wins; the extra duplicate is stripped.
    warns = []
    argv, _ = build_engine_argv({
        "model": str(q4), "draft": "/m/one.pack", "spec": 6,
        "extra_args": ["--draft-pack", "/m/two.pack"],
    }, warn=warns.append)
    assert _flag(argv, "--draft") == "/m/one.pack"
    assert "--draft-pack" not in argv and "--draft" in argv
    assert warns == []

    # spec <= 1 still suppresses draft + companion flags entirely.
    warns = []
    argv, _ = build_engine_argv({
        "model": str(q4), "draft": "dflash2", "spec": 0,
        "extra_args": ["--draft-pack", "/m/df2.pack"],
    }, warn=warns.append)
    for banned in ("--draft", "--draft-pack"):
        assert banned not in argv, f"{banned} leaked with spec=0: {argv}"
    assert _flag(argv, "--spec") == "0"  # explicit --spec 0 is still forwarded; it suppresses drafting
    assert warns == []


def test_tp_gt1_is_guarded_for_non_qwen4_families(tmp_path: Path):
    ink = _write_inkling_dir(tmp_path / "Inkling-2-Mini-NVFP4")
    nc = _write_nemochonk_dir(tmp_path / "NemoChonk-Nano-95B-A7B-Preview")
    gm = _write_synthetic_gguf(tmp_path / "gemma-4-26B-A4B-Q4_K_M.gguf", arch="gemma4", name="Gemma 4 26B-A4B")

    for model in (ink, nc, gm):
        with pytest.raises(ValueError, match="--tp 2 is only supported for Qwen4"):
            build_engine_argv({"model": str(model), "tp": 2})
        with pytest.raises(ValueError, match="--tp auto is only supported for Qwen4"):
            build_engine_argv({"model": str(model), "tp": "auto"})
        with pytest.raises(ValueError, match="only supported for Qwen4"):
            build_engine_argv({"model": str(model), "extra_args": ["--tp", "2"]})

    # Qwen4 / Flash-Next keeps the sfnx TP dispatcher.
    q4 = _write_synthetic_gguf(tmp_path / "Qwen4-35B-Q4_K_M-00001-of-00002.gguf", arch="qwen4exp", name="Qwen4")
    argv, backend = build_engine_argv({"model": str(q4), "tp": 2})
    assert backend == "sfnx"
    assert _flag(argv, "--tp") == "2"

    # --tp 1 on a registry family is a harmless no-op (nothing is forwarded, no error).
    warns: list[str] = []
    argv, _ = build_engine_argv({"model": str(ink), "tp": 1}, warn=warns.append)
    assert "--tp" not in argv and warns == []


# ----------------------------------------------------------------------------------------------------------------
# Task 2.1: happy-path CLI spellings, --ctx alias, host-embed tri-state
# ----------------------------------------------------------------------------------------------------------------
def test_happy_path_cli_spellings_and_ctx_alias(tmp_path: Path):
    nc = _write_nemochonk_dir(tmp_path / "NemoChonk-Nano-95B-A7B-Preview")
    bank = tmp_path / "nc_experts.bank"
    bank2 = tmp_path / "drive2" / "nc_experts.bank"

    cfg = parse_args([
        "-m", str(nc), "--ctx", "4096", "--ram", "8", "--ssd", str(bank), "--ssd2", str(bank2),
        "--vram-slots", "64", "--host-embed", "--port", "0",
    ])
    assert cfg.initial_engine["max_context"] == 4096
    assert cfg.initial_engine["ram_cache_gib"] == 8.0
    assert cfg.initial_engine["host_embed"] is True
    warns: list[str] = []
    argv, _ = build_engine_argv(cfg.initial_engine, warn=warns.append)
    assert warns == []  # default server park* keys never warn for a registry family
    assert _flag(argv, "--ctx") == "4096"
    assert _flag(argv, "--ram-cache-gib") == "8"
    assert _flag(argv, "--ssd") == str(bank)
    assert _flag(argv, "--ssd2") == str(bank2)
    assert _flag(argv, "--vram-slots") == "64"
    assert "--host-embed" in argv and "--no-host-embed" not in argv

    # --max-context is the same option as --ctx.
    assert parse_args(["-m", str(nc), "--max-context", "2048"]).initial_engine["max_context"] == 2048

    # Tri-state --host-embed / --no-host-embed: unset -> auto (no flag), False -> --no-host-embed.
    cfg_no = parse_args(["-m", str(nc), "--no-host-embed"])
    assert cfg_no.initial_engine["host_embed"] is False
    warns = []
    argv, _ = build_engine_argv(cfg_no.initial_engine, warn=warns.append)
    assert "--no-host-embed" in argv and "--host-embed" not in argv and warns == []

    cfg_auto = parse_args(["-m", str(nc)])
    assert "host_embed" not in cfg_auto.initial_engine
    warns = []
    argv, _ = build_engine_argv(cfg_auto.initial_engine, warn=warns.append)
    assert "--host-embed" not in argv and "--no-host-embed" not in argv and warns == []

    # --ram-cache-gib alias and --expert-vram alias round-trip through parse_args.
    cfg_alias = parse_args(["-m", str(nc), "--ram-cache-gib", "0"])
    assert cfg_alias.initial_engine["ram_cache_gib"] == 0.0
    assert parse_args(["--expert-vram", "auto"]).initial_engine["vram_budget"] == "auto"


# ----------------------------------------------------------------------------------------------------------------
# Task 2.3: OOM-safe conversation-cache default for qwen4exp only
# ----------------------------------------------------------------------------------------------------------------
def test_oom_safe_conversation_cache_default_only_for_qwen4exp(tmp_path: Path, monkeypatch):
    q4 = _write_synthetic_gguf(tmp_path / "Qwen4-35B-Q4_K_M-00001-of-00002.gguf", arch="qwen4exp",
                               name="Qwen4-35B-A3B")
    ink = _write_inkling_dir(tmp_path / "Inkling-2-Mini-NVFP4")

    def run(cfg: dict, avail, total) -> tuple[list[str], list[str]]:
        monkeypatch.setattr(presets_mod, "_available_host_ram_gib", lambda: (avail, total))
        warns: list[str] = []
        argv, _ = build_engine_argv(cfg, warn=warns.append)
        return argv, warns

    # Free RAM < 12 GiB -> 0.
    argv, warns = run({"model": str(q4)}, 11.9, 16.0)
    assert _flag(argv, "--conversation-cache-mib") == "0" and warns == []
    # 16-24 GB-class machine with >= 12 GiB available -> <= 2048 (we pass 2048).
    argv, warns = run({"model": str(q4)}, 13.0, 16.0)
    assert _flag(argv, "--conversation-cache-mib") == "2048" and warns == []
    # 32 GB+ machine -> up to 4096 (we pass 4096).
    argv, warns = run({"model": str(q4)}, 19.5, 31.8)
    assert _flag(argv, "--conversation-cache-mib") == "4096" and warns == []
    # Unknown available RAM -> safest 0.
    argv, warns = run({"model": str(q4)}, None, None)
    assert _flag(argv, "--conversation-cache-mib") == "0" and warns == []

    # Explicit override is untouched, even on a low-RAM host.
    argv, warns = run({"model": str(q4), "conversation_cache_mib": 1024}, 8.0, 16.0)
    assert _flag(argv, "--conversation-cache-mib") == "1024" and warns == []

    # Explicit park modes keep their existing behavior.
    argv, _ = run({"model": str(q4), "park": "off"}, 19.5, 31.8)
    assert _flag(argv, "--conversation-cache-mib") == "0"
    argv, _ = run({"model": str(q4), "park": "ssd"}, 19.5, 31.8)
    assert _flag(argv, "--conversation-cache-mib") == "0"

    # Non-qwen4 families never receive the Qwen4-only auto cap.
    argv, _ = run({"model": str(ink)}, 19.5, 31.8)
    assert "--conversation-cache-mib" not in argv
    # Unknown/Nonexistent models keep the legacy behavior too (no cap injected).
    argv, _ = run({"model": "/m/q.gguf"}, 19.5, 31.8)
    assert "--conversation-cache-mib" not in argv

    # Direct helper boundary check (unit-level, independent of argv).
    assert presets_mod._safe_conversation_cache_mib(None, None) == 0
    assert presets_mod._safe_conversation_cache_mib(11.99, 64.0) == 0
    assert presets_mod._safe_conversation_cache_mib(12.0, 16.0) == 2048
    assert presets_mod._safe_conversation_cache_mib(12.0, 32.0) == 4096


# ----------------------------------------------------------------------------------------------------------------
# Task 1.3: INFO batch_slots=1 overrides cfg["batch"]=4 and no BGEN is sent
# ----------------------------------------------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_info_batch_slots_one_overrides_requested_batch(tmp_path: Path):
    log_file = tmp_path / "batch_truth.log"
    stream = io.StringIO()
    con = ConsoleLog("normal", stream=stream, color=False)
    eng = AsyncEngineSupervisor(console=con)
    await eng.load(
        {"model": "/m/q.gguf", "batch": 4},
        argv_override=[
            sys.executable, "-u", MOCK_ENGINE, "--serve", "--batch=4",
            "--info-batch-slots=1", "--reply-tokens=20,21", "--eos-id=2",
            f"--log-file={log_file}",
        ],
    )
    try:
        assert eng.batch_slots == 1, "INFO batch_slots=1 must win over cfg['batch']=4"
        tokens: list[int] = []
        async for ev in eng.generate([1, 2, 3], max_tokens=8, eos_ids={2}):
            if ev.kind == "token":
                tokens.append(ev.token_id)
        assert tokens == [20, 21]
    finally:
        await eng.unload()

    wire = log_file.read_text(encoding="utf-8").splitlines()
    assert not any(line.startswith("BGEN") for line in wire), f"BGEN sent to a single-slot backend: {wire}"
    assert any(line.startswith("GEN ") for line in wire), f"expected solo GEN, got: {wire}"
    out = stream.getvalue()
    assert "batch=4 requested" in out and "clamped to 1" in out, out
    assert eng.batch_slots == 1


@pytest.mark.asyncio
async def test_info_batch_slots_gt1_still_enables_batch(tmp_path: Path):
    """Sanity check that the engine's reported slot count is what enables batching (multi-slot INFO -> BGEN)."""
    log_file = tmp_path / "batch_multi.log"
    eng = AsyncEngineSupervisor()
    await eng.load(
        {"model": "/m/q.gguf", "batch": 4},
        argv_override=[
            sys.executable, "-u", MOCK_ENGINE, "--serve", "--batch=2",
            "--info-batch-slots=2", "--reply-tokens=30,31", "--eos-id=2",
            f"--log-file={log_file}",
        ],
    )
    try:
        assert eng.batch_slots == 2, "engine INFO batch_slots=2 is authoritative (not cfg batch=4)"
        async for _ in eng.generate([5, 6, 7], max_tokens=8, eos_ids={2}):
            pass
    finally:
        await eng.unload()
    wire = log_file.read_text(encoding="utf-8").splitlines()
    assert any(line.startswith("BGEN ") for line in wire), f"expected BGEN for a 2-slot engine: {wire}"
