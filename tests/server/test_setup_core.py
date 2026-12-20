"""Tests for `tools/setup_core/`, the setup CLI flags, and the Textual wizard smoke test.

Everything is local and synthetic: no GPU, no network, no multi-GB downloads or packs.
Temporary files live under pytest's `tmp_path`; the Textual Pilot test skips cleanly when
`textual` is not installed in the current Python.
"""
from __future__ import annotations

import json
import os
import socket
import struct
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS = REPO_ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import slender_setup as setup_mod  # noqa: E402
from setup_core import (  # noqa: E402
    downloader,
    errors,
    estimator,
    launcher,
    probe,
    scanner,
    storage,
)

try:
    import slender_tui as tui_mod  # noqa: E402
except Exception:  # pragma: no cover
    tui_mod = None


# ----------------------------------------------------------------------------------------------------------------
# Synthetic GGUF helper
# ----------------------------------------------------------------------------------------------------------------

def _s(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _kv_str(key: str, value: str) -> bytes:
    return _s(key) + struct.pack("<I", 8) + _s(value)


def _kv_u32(key: str, value: int) -> bytes:
    return _s(key) + struct.pack("<II", 4, value)


def _kv_u64(key: str, value: int) -> bytes:
    return _s(key) + struct.pack("<IQ", 10, value)


def _kv_tokens(key: str, tokens: list[str]) -> bytes:
    body = _s(key) + struct.pack("<IIQ", 9, 8, len(tokens))
    return body + b"".join(_s(t) for t in tokens)


def write_gguf(
    path: Path,
    *,
    arch: str = "qwen4exp",
    name: str = "Synthetic",
    ctx: int = 131072,
    blocks: int = 40,
    split_count: int = 1,
    split_no: int = 0,
    kvs: list[bytes] | None = None,
    tensors: list[tuple[str, list[int], int]] | None = None,
    tokenizer_tokens: list[str] | None = None,
) -> Path:
    entries = list(kvs or [])
    entries += [
        _kv_str("general.architecture", arch),
        _kv_str("general.name", name),
        _kv_u32(f"{arch}.context_length", ctx),
        _kv_u32(f"{arch}.block_count", blocks),
        _kv_u32("split.count", split_count),
        _kv_u32("split.no", split_no),
    ]
    if tokenizer_tokens is not None:
        entries.append(_kv_tokens("tokenizer.ggml.tokens", tokenizer_tokens))
    tensor_list = tensors or []
    buf = bytearray()
    buf += struct.pack("<IIQQ", 0x46554747, 3, len(tensor_list), len(entries))
    buf += b"".join(entries)
    for tname, dims, ttype in tensor_list:
        buf += _s(tname) + struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", int(d))
        # offset is a placeholder; read_gguf only uses the shape/type for estimates.
        buf += struct.pack("<IQ", ttype, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))
    return path


def write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], int]] | None = None) -> Path:
    doc: dict = {}
    payload = bytearray()
    for name, (dtype, shape, elements) in (tensors or {"x": ("BF16", [1], 2)}).items():
        size = elements * (2 if dtype == "BF16" else 1)
        doc[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(payload), len(payload) + size]}
        payload += b"\x00" * size
    header = json.dumps(doc).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(header)) + header + bytes(payload))
    return path


# ----------------------------------------------------------------------------------------------------------------
# Estimator math across all five families
# ----------------------------------------------------------------------------------------------------------------

def test_estimator_kv_math_all_families():
    # Qwen4-35B-A3B (10 QSA layers): int8/q8_0 = 1,056 B/layer-token; nvfp4 = 576.
    q8 = estimator.estimate_kv("qwen4", 262144, "q8_0", geometry={"n_qsa_layers": 10, "n_kv_heads": 2, "head_dim": 256})
    assert q8["bytes"] == 10_560 * 262144
    assert q8["bytes_per_token"] == 10_560
    nv = estimator.estimate_kv("qwen4", 262144, "nvfp4", geometry={"n_qsa_layers": 10, "n_kv_heads": 2, "head_dim": 256})
    assert nv["bytes"] == 5_760 * 262144
    assert abs(nv["gib"] - 1.406) < 0.01
    # Flash-Next has 12 QSA layers.
    fn = estimator.estimate_kv("flashnext", 262144, "q8_0", geometry={"n_qsa_layers": 12, "n_kv_heads": 2, "head_dim": 256})
    assert fn["bytes"] == 12_672 * 262144

    # NemoChonk: 8 sparse blocks x 660 B = 5,280 B/token; 32K = 165 MiB exactly.
    n32 = estimator.estimate_kv("nemochonk", 32768, geometry={})
    assert n32["bytes"] == 173_015_040
    assert n32["bytes_per_token"] == 5_280
    assert n32["gib"] == round(173_015_040 / 1024**3, 3)
    assert estimator.estimate_kv("nemochonk", 131072, geometry={})["bytes"] == 4 * 173_015_040
    assert abs(estimator.estimate_kv("nemochonk", 262144, geometry={})["gib"] - 1.289) < 0.01
    assert abs(estimator.estimate_kv("nemochonk", 1_048_576, geometry={})["gib"] - 5.156) < 0.01
    assert n32["state_bytes"] > 0

    # MiniCPM5: fixed Q8_0, 28 layers x 272 B K/V rows = 15,232 B/token, 476 MiB at 32K.
    mc = estimator.estimate_kv("minicpm5", 32768)
    assert mc["bytes"] == 499_122_176
    assert mc["bytes_per_token"] == 15_232
    assert abs(mc["gib"] - 0.465) < 0.002
    assert mc["bytes"] == 15_232 * 32768

    # Gemma 4: 25 SWA rings of 1,024 cells at q8_0 = 106.25 MiB fixed past 1K; global V-only
    # layers (5 x 1,088 B) + kderived (4 KiB) = 9,536 B/token.
    gm = estimator.estimate_kv("gemma4", 262144, "q8_0")
    assert gm["swa_fixed_bytes"] == 111_411_200
    assert abs(gm["swa_fixed_bytes"] / (1024 ** 3) - 106.25 / 1024) < 1e-9
    assert abs(gm["swa_fixed_gib"] - 106.25 / 1024) < 0.001
    assert gm["kderived_bytes"] == 4096 * 262144
    assert gm["global_bytes"] == 5 * 1088 * 262144
    assert gm["total_vram_kv_bytes"] == gm["swa_fixed_bytes"] + 9_536 * 262144
    assert gm["global_bytes"] + gm["kderived_bytes"] == 9_536 * 262144

    # Inkling 2: 40 SWA rings x 1,024 x 2 x 1,088 B = 85 MiB; sparse full pool lives in pinned RAM.
    ink = estimator.estimate_kv("inkling2", 262144, "q8_0", sparse_kv=True)
    assert ink["swa_bytes"] == 89_128_960
    assert ink["host_pool_gib"] > 0
    assert ink["vram_store_gib"] > 0
    assert "pinned host RAM" in ink["notes"][0]
    with pytest.raises(ValueError):
        estimator.estimate_kv("inkling2", 32768, "fp16")
    with pytest.raises(ValueError):
        estimator.estimate_kv("nemochonk", 32768, "q8_0")
    with pytest.raises(ValueError):
        estimator.estimate_kv("minicpm5", 32768, "fp16")


def test_estimator_cards_and_full_model_fit():
    nemo = estimator.estimate_model(
        family="nemochonk", ctx=4096, vram_gib=12, free_vram_gib=9, ram_gib=32, available_ram_gib=20
    )
    assert nemo["pack_requirement"] == "required"
    assert nemo["experts"]["total_count"] == 28 * 512
    assert nemo["disk_pack_bytes"] == 47_915_728_896
    assert nemo["host_embed"] is True
    assert nemo["experts"]["ram_cache_gib"] == 8.0
    assert any("RAM KV paging is not wired yet" in note for note in nemo["notes"])
    assert any("wired yet" in line.lower() for line in nemo["card"]["planned"])
    assert "PagedSparseKV" in estimator.explainer_card("gemma4")["planned"][0]
    assert estimator.explainer_card("nemochonk")["max_context"] == 1_048_576
    assert "no pack" in estimator.explainer_card("inkling2")["pack"].lower() or \
        "No pack" in estimator.explainer_card("inkling2")["pack"]
    assert estimator.estimate_model(family="qwen4", ctx=262144, vram_gib=12, ram_gib=32)["pack_requirement"] == "opt-in"
    for fam in ("qwen4exp", "nemochonk", "inkling2", "minicpm5_moe", "gemma4"):
        est = estimator.estimate_model(family=fam, vram_gib=16, ram_gib=32)
        assert est["fit_badge"]
        assert est["kv_gib"] >= 0


def test_estimator_uses_real_gguf_tensors(tmp_path):
    model = write_gguf(
        tmp_path / "Qwen4-synthetic.gguf",
        arch="qwen4exp",
        blocks=40,
        ctx=262144,
        tensors=[
            ("blk.0.attn_q.weight", [32 * 1024 * 1024], 8),
            ("blk.0.ffn_gate_exps.weight", [32 * 1024 * 1024], 8),
            ("token_embd.weight", [32 * 1024 * 1024], 8),
            ("output.weight", [32 * 1024 * 1024], 8),
        ],
    )
    item = scanner.scan_model_path(model)
    assert item is not None and item["family"] == "qwen4exp"
    est = estimator.estimate_model(str(model), family="qwen4", ctx=8192, vram_gib=16, ram_gib=32)
    assert est["weights_source"] == "tensors"
    assert est["dense_gib"] > 0 and est["head_gib"] > 0


# ----------------------------------------------------------------------------------------------------------------
# Storage: atomic copy, verify, .part cleanup, resume, same-disk warning, O_DIRECT helper
# ----------------------------------------------------------------------------------------------------------------

def test_storage_atomic_copy_part_replace_and_failure_cleanup(tmp_path, monkeypatch):
    src = tmp_path / "src.bin"
    src.write_bytes(b"0123456789")
    dst = tmp_path / "dst.bin"
    part = dst.with_name(dst.name + ".part")
    seen: dict = {}
    real_replace = os.replace

    def spy_replace(a, b):
        seen["part_exists"] = Path(a).exists()
        seen["part_size"] = Path(a).stat().st_size
        seen["dst_existed"] = Path(b).exists()
        return real_replace(a, b)

    monkeypatch.setattr(storage.os, "replace", spy_replace)
    out = storage.atomic_copy_file(src, dst, chunk_bytes=4, free_bytes=lambda _p: 1 << 40,
                                   progress=lambda *_: None)
    assert out == dst
    assert seen == {"part_exists": True, "part_size": 10, "dst_existed": False}
    assert dst.read_bytes() == b"0123456789"
    assert not part.exists()

    # A failing replace removes the .part and leaves no destination.
    bad = tmp_path / "bad.bin"
    monkeypatch.setattr(storage.os, "replace", lambda a, b: (_ for _ in ()).throw(OSError("boom")))
    with pytest.raises(OSError):
        storage.atomic_copy_file(src, bad, chunk_bytes=4, free_bytes=lambda _p: 1 << 40)
    assert not bad.exists()
    assert not bad.with_name(bad.name + ".part").exists()


def test_storage_verify_magic_resume_and_cleanup(tmp_path):
    src = tmp_path / "model.gguf"
    src.write_bytes(b"GGUF" + b"x" * 6)
    dst = tmp_path / "copy.gguf"
    storage.atomic_copy_file(src, dst, magic=b"GGUF", free_bytes=lambda _p: 1 << 40)
    assert storage.verify_file(dst, 10, magic=b"GGUF")
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"XXXX" + b"x" * 6)
    assert not storage.verify_file(bad, 10, magic=b"GGUF")

    # Resume: a .part with the first four bytes is extended, not restarted.
    part = dst.with_name(dst.name + ".part")
    part.write_bytes(src.read_bytes()[:4])
    storage.atomic_copy_file(src, dst, resume=True, chunk_bytes=3, free_bytes=lambda _p: 1 << 40,
                             progress=lambda *_: None)
    assert dst.read_bytes() == src.read_bytes()
    assert not part.exists()

    stale = tmp_path / "stale.part"
    stale.write_bytes(b"stale")
    removed = storage.clean_part_files(tmp_path)
    assert stale in removed and not stale.exists()


def test_storage_same_disk_guard_really_warns(tmp_path, monkeypatch):
    src = tmp_path / "a.bin"
    src.write_bytes(b"abc")
    dst = tmp_path / "b.bin"
    monkeypatch.setattr(storage.probe, "same_physical_disk", lambda *a, **k: True)
    res = storage.mirror_file_with_guard(src, dst, ssd_path=tmp_path, progress=lambda *_: None,
                                         free_bytes=lambda _p: 1 << 40)
    assert res["same_disk"] is True
    assert "same physical disk" in res["warning"]
    assert dst.read_bytes() == b"abc"


def test_probe_same_physical_disk_mapping_and_odirect_helper(tmp_path, monkeypatch):
    if os.name == "nt":
        key = Path(tmp_path).drive
    else:
        key = str(tmp_path)
    mapping = {key: "nvme0"}
    assert probe.same_physical_disk(tmp_path / "a", tmp_path / "b", mapping) is True
    assert probe.disk_id_for_path(tmp_path / "a", mapping) == "nvme0"

    monkeypatch.setattr(probe, "IS_LINUX", True)
    mounts = [{"device": "none", "mount": str(tmp_path), "fstype": "9p", "odirect_ok": False,
               "reason": "WSL 9p refuses O_DIRECT"}]
    warning = probe.odirect_warning_for_path(tmp_path / "bank", mounts)
    assert warning and "O_DIRECT" in warning and "9p" in warning
    assert storage.odirect_warning_for_path(tmp_path / "bank", mounts) == warning
    clean = [{"device": "sda1", "mount": str(tmp_path), "fstype": "ext4", "odirect_ok": True, "reason": ""}]
    assert probe.odirect_warning_for_path(tmp_path / "bank", clean) is None


def test_storage_delete_requires_confirmation_and_stays_in_root(tmp_path):
    inside = tmp_path / "build" / "junk"
    inside.mkdir(parents=True)
    (inside / "x").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="confirmation"):
        storage.delete_storage_item(inside, confirm=False, allowed_root=tmp_path)
    with pytest.raises(ValueError, match="outside"):
        storage.delete_storage_item(tmp_path, confirm=True, allowed_root=tmp_path / "build")
    assert storage.delete_storage_item(inside, confirm=True, allowed_root=tmp_path) is True
    assert not inside.exists()


# ----------------------------------------------------------------------------------------------------------------
# Errors: translation and redaction
# ----------------------------------------------------------------------------------------------------------------

def test_error_translation_and_secret_redaction(tmp_path):
    cases = {
        "WinError 5: Access is denied": "Permission",
        "WinError 112: disk full": "drive",
        "fatal error C1128": "C1128",
        "vcvars64.bat not found": "MSVC",
        "EINVAL on O_DIRECT open": "O_DIRECT",
        "HTTP 403 gated repo": "Hugging Face",
        "address already in use on 8080": "port",
        "no kernel image available / compute_89": "CUDA",
        "0xC0000005 crash and Defender scan": "Defender",
        "FetchContent failed to download": "llama.cpp",
    }
    for text, needle in cases.items():
        translated = errors.translate_error(text)
        assert translated and needle.lower() in translated.lower(), (text, translated)
    assert errors.translate_error("something completely unknown") is None

    sample = (
        "Authorization: Bearer abcdef1234567890\n"
        "HF_TOKEN=hf_abcdefghijklmnopqrstuvwxyz\n"
        "api_key=sk-1234567890abcdefghijklmnop\n"
        "url https://host/path?token=supersecret\n"
        "ordinary-path D:\\models\\qwen.gguf\n"
    )
    clean = errors.redact(sample)
    for secret in ("abcdef1234567890", "hf_abcdefghijklmnopqrstuvwxyz", "sk-1234567890abcdefghijklmnop",
                   "supersecret"):
        assert secret not in clean
    assert "ordinary-path D:\\models\\qwen.gguf" in clean
    log = errors.export_diagnostics(tmp_path / "setup-diagnostics.log", probe={"path": sample},
                                    log_text=sample)
    assert log.is_file()
    assert "supersecret" not in log.read_text(encoding="utf-8")


# ----------------------------------------------------------------------------------------------------------------
# Scanner: quote stripping, shards, companions, native dirs
# ----------------------------------------------------------------------------------------------------------------

def test_scanner_quotes_shards_and_companions(tmp_path, monkeypatch):
    quoted = '  "C:\\models\\my model.gguf"  '
    assert scanner.strip_quotes(quoted) == "C:\\models\\my model.gguf"
    assert scanner.strip_quotes("'C:\\models\\x.gguf'") == "C:\\models\\x.gguf"
    folder = tmp_path / "my model dir"
    folder.mkdir()
    path = folder / "model.gguf"
    assert scanner.validate_local_path(f'"{path}"', must_exist=False)[0] == path.resolve()
    assert scanner.validate_local_path('""')[0] is None
    missing, err = scanner.validate_local_path('"does-not-exist-12345"', must_exist=True)
    assert missing is None and "does not exist" in err

    shard1 = write_gguf(tmp_path / "shard-00001-of-00002.gguf", split_count=2, split_no=0)
    item = scanner.scan_model_path(shard1)
    assert item is not None
    assert not item["complete"]
    assert any("missing shard" in p for p in item["problems"])
    write_gguf(tmp_path / "shard-00002-of-00002.gguf", split_count=2, split_no=1)
    item2 = scanner.scan_model_path(shard1)
    assert item2 is not None and item2["complete"], item2["problems"]
    (tmp_path / "shard-00002-of-00002.gguf").write_bytes(b"")
    item3 = scanner.scan_model_path(shard1)
    assert item3 is not None and any("zero-byte" in p for p in item3["problems"])

    # Companions in the model directory and parent.
    model = write_gguf(folder / "qwen.gguf", arch="qwen4exp", blocks=40)
    for name in ("mmproj-F16.gguf", "dflash2.pack", "engram.gguf", "tekken.json", "assistant-mtp.gguf"):
        (folder / name).write_bytes(b"not empty")
    item4 = scanner.scan_model_path(model)
    assert item4 is not None
    comp = item4["companions"]
    assert any("mmproj-F16.gguf" in p for p in comp["vision"])
    assert any("dflash2.pack" in p for p in comp["drafter"])
    assert any("assistant-mtp.gguf" in p for p in comp["drafter"])
    assert any("engram.gguf" in p for p in comp["engram_ple"])
    assert any("tekken.json" in p for p in comp["tokenizer"])

    # Retired qwen35moe files are ignored.
    retired = write_gguf(tmp_path / "retired.gguf", arch="qwen35moe", blocks=40)
    assert scanner.scan_model_path(retired) is None


def test_scanner_nemochonk_native_dir_and_hf_cache(tmp_path):
    snap = tmp_path / "NemoChonk-Synthetic"
    snap.mkdir()
    (snap / "params.json").write_text(
        json.dumps({"hybrid_layer_pattern": "M-M*E", "gdp": {}, "max_position_embeddings": 1_048_576,
                    "n_layers": 4, "moe": {"num_experts": 8, "experts_fake_quant": "mxfp4"}}),
        encoding="utf-8",
    )
    (snap / "tekken.json").write_text("{}", encoding="utf-8")
    write_safetensors(snap / "consolidated-00001-of-00001.safetensors")
    item = scanner.scan_model_path(snap)
    assert item is not None
    assert item["family"] == "nemochonk" and item["setup_key"] == "nemochonk"
    assert item["quant"] == "MXFP4"
    assert "tekken.json" in " ".join(item["companions"]["tokenizer"])

    # HF cache snapshot discovery via the snapshots directory.
    hub = tmp_path / "hub"
    write_gguf(hub / "models--org--name" / "snapshots" / "abc" / "model.gguf", arch="gemma4", blocks=30, ctx=262144)
    found = scanner.scan_hf_cache(hub)
    assert found and found[0]["family"] == "gemma4"
    assert found[0]["source"].startswith("hf_cache:")


# ----------------------------------------------------------------------------------------------------------------
# Launcher: safe JSON/bat/sh, port checks
# ----------------------------------------------------------------------------------------------------------------

def test_launcher_writes_safe_preset_and_launchers(tmp_path, monkeypatch):
    model = tmp_path / "models" / "my model 100%!.gguf"
    bin_dir = tmp_path / "build" / "cuda-sm89"
    bin_dir.mkdir(parents=True)
    out = launcher.write_launcher(
        "qwen4", "Qwen4-35B-A3B", "qwen4exp",
        {"native": str(model), "max-context": 131072, "kv": "nvfp4", "pack": str(tmp_path / "pack dir")},
        repo_root=tmp_path, out_dir=tmp_path, bin_dir=bin_dir, port=8123,
        extra_args=["--ssd", str(tmp_path / "drive 1")],
    )
    preset = json.loads((tmp_path / "server-qwen4.json").read_text(encoding="utf-8"))
    engine = preset["presets"][0]["engine"]
    assert engine["model"] == str(model)
    assert engine["max_context"] == 131072
    assert engine["kv"] == "nvfp4"
    assert engine["pack"] == str(tmp_path / "pack dir")
    assert "extra_args" not in engine

    bat = (tmp_path / "run-qwen4.bat").read_bytes()
    bat_text = bat.decode("utf-8")
    assert bat_text.startswith("@echo off\r\n") and "\r\n" in bat_text
    assert '--presets-file "server-qwen4.json"' in bat_text
    assert '--preset "qwen4"' in bat_text
    assert '--bin-dir "build/cuda-sm89"' in bat_text
    assert "--port 8123" in bat_text
    assert str(model) not in bat_text  # model path stays inside JSON, not cmd quoting
    assert "--ssd" in bat_text and "drive 1" in bat_text

    sh_raw = (tmp_path / "run-qwen4.sh").read_bytes()
    sh_text = sh_raw.decode("utf-8")
    assert sh_raw.startswith(b"#!/usr/bin/env sh\n")
    assert b"\r" not in sh_raw
    assert '--presets-file "server-qwen4.json"' in sh_text
    assert '--bin-dir "build/cuda-sm89"' in sh_text
    assert "--port 8123" in sh_text
    if os.name != "nt":
        assert os.access(tmp_path / "run-qwen4.sh", os.X_OK)
    assert out["files"]


def test_launcher_port_check_and_security_warning():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    port = sock.getsockname()[1]
    try:
        assert launcher.check_port_available(port, "127.0.0.1") is False
    finally:
        sock.close()
    assert launcher.suggest_free_port(port + 1, "127.0.0.1") >= port + 1
    assert launcher.bind_security_warning("127.0.0.1") == ""
    assert "without an API key" in launcher.bind_security_warning("0.0.0.0")
    with_key = launcher.bind_security_warning("0.0.0.0", api_key="secret")
    assert "without an API key" not in with_key and "with an API key" in with_key


def test_launcher_open_browser_hook_is_platform_specific():
    bat = launcher.launcher_text("x", "x", bin_dir="build/x", port=8080, windows=True, open_browser=True)
    assert "Start-Process 'http://127.0.0.1:8080'" in bat
    sh = launcher.launcher_text("x", "x", bin_dir="build/x", port=8080, windows=False, open_browser=True)
    assert "xdg-open" in sh and 'open "http://127.0.0.1:8080"' in sh
    assert "Start-Process" not in launcher.launcher_text("x", "x", bin_dir="build/x", port=8080, windows=True)


def test_downloader_commands_are_scoped_and_never_use_removed_cli(tmp_path, monkeypatch):
    cmd = downloader.hf_download_command("org/model", include=["*Q4_K_M*", "*.json"], local_dir=tmp_path, dry_run=True)
    assert cmd[:3] == ["hf", "download", "org/model"]
    assert "--include" in cmd and "*Q4_K_M*" in cmd and "--dry-run" in cmd
    assert "huggingface-cli" not in cmd
    monkeypatch.setattr(downloader, "hf_executable", lambda: None)
    res = downloader.dry_run("org/model")
    assert res["ok"] is False and "hf" in res["message"]


# ----------------------------------------------------------------------------------------------------------------
# CLI integration: --check, opt-in packing default, --plain fallback
# ----------------------------------------------------------------------------------------------------------------

def test_check_mode_prints_fit_readout(tmp_path, monkeypatch, capsys):
    fake_probe = {
        "gpus": [{"vendor": "nvidia", "name": "Synthetic GPU", "vram_gib": 12.0, "free_gib": 10.0,
                  "compute_cap": 8.9, "index": 0}],
        "ram": {"total_gib": 32.0, "available_gib": 20.0},
        "os": "Linux", "release": "test", "machine": "x86_64",
        "warnings": [], "drives": [], "cpu": {}, "physical_disks": {}, "odirect_mounts": [],
    }
    monkeypatch.setattr(setup_mod.core_probe, "collect_probe", lambda root: fake_probe)
    monkeypatch.setattr(setup_mod.core_scanner, "scan_models", lambda **kw: [])
    monkeypatch.setattr(setup_mod.core_storage, "free_space_bytes", lambda p: 10**12)
    monkeypatch.setattr(setup_mod.core_toolchain, "detect_toolchain", lambda root: {"warnings": []})
    # Keep the test independent of whatever build dirs happen to exist in this checkout.
    monkeypatch.setenv("SLENDER_BUILD_DIR", str(tmp_path / "no-build"))
    rc = setup_mod.main(["--check"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Five-family fit readout" in out
    assert "Qwen4" in out and "NemoChonk" in out and "Inkling" in out and "MiniCPM5" in out and "Gemma" in out
    assert "GPU:" in out and "RAM:" in out


def test_qwen4_direct_load_is_default_and_pack_is_opt_in(tmp_path):
    model = str(tmp_path / "models" / "qwen4-00001-of-00002.gguf")
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    # No pack flag: direct GGUF load is the plan.
    proc = subprocess.run(
        [sys.executable, str(TOOLS / "slender_setup.py"), "--model", "qwen4", "--dry-run", "--no-build",
         "--model-path", model],
        cwd=str(REPO_ROOT), stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=120, env=env,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    out = proc.stdout + proc.stderr
    assert "Direct load (no pack)" in out
    assert "Packing Qwen4 native metadata/experts (iq_pack):" not in out

    # Explicit --pack opts in and plans iq_pack (dry run: printed, not run).
    proc2 = subprocess.run(
        [sys.executable, str(TOOLS / "slender_setup.py"), "--model", "qwen4", "--dry-run", "--no-build",
         "--pack", "--no-pack", "--model-path", model, "--pack-dir", str(tmp_path / "pack")],
        cwd=str(REPO_ROOT), stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=120, env=env,
    )
    assert proc2.returncode == 0, proc2.stdout + proc2.stderr
    out2 = proc2.stdout + proc2.stderr
    assert "Direct load (no pack)" not in out2
    assert "iq_pack.py" in out2


def test_plain_and_no_install_flags_fall_back_cleanly():
    args = setup_mod.build_arg_parser().parse_args(["--tui", "--plain", "--dry-run", "--no-install"])
    assert args.plain is True and args.tui is True and args.no_install is True
    assert setup_mod.run_tui_if_requested(args) is None
    args2 = setup_mod.build_arg_parser().parse_args(["--plain"])
    assert setup_mod.run_tui_if_requested(args2) is None


# ----------------------------------------------------------------------------------------------------------------
# Textual Pilot smoke test (skips cleanly when textual is not installed)
# ----------------------------------------------------------------------------------------------------------------

@pytest.mark.skipif(tui_mod is None or not getattr(tui_mod, "TEXTUAL_AVAILABLE", False),
                    reason="textual is not installed in this Python")
def test_textual_too_small_terminal_falls_back(tmp_path, monkeypatch):
    monkeypatch.setattr(tui_mod.shutil, "get_terminal_size",
                        lambda fallback=(0, 0): os.terminal_size((79, 24)))
    assert tui_mod.run(repo_root=tmp_path) == 3


@pytest.mark.skipif(tui_mod is None or not getattr(tui_mod, "TEXTUAL_AVAILABLE", False),
                    reason="textual is not installed in this Python")
@pytest.mark.asyncio
async def test_textual_tui_pilot_smoke(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "empty-hf-home"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty-hf-cache"))
    app = tui_mod.SetupTui(repo_root=tmp_path)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        assert "LIVE RESOURCE SIDEBAR" in app._sidebar_text
        assert app.step == 1
        await pilot.press("right")
        await pilot.pause()
        assert app.step == 2
        assert (tmp_path / "slender_setup_state.json").is_file()
        await pilot.press("m")
        await pilot.pause()
        # Disk Manager is a modal screen above the wizard.
        assert len(app.screen_stack) >= 2
        await pilot.press("escape")
        await pilot.pause()
