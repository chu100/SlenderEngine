"""Tests for server/presets.py (GGUF peek, discovery, PresetStore, argv) and server/media.py."""
from __future__ import annotations

import base64
import io
import os
import struct
import time
from pathlib import Path

import pytest
from PIL import Image

from server.app import parse_args
from server.media import MediaManager, decode_image_source, normalize_image, space_free_temp_dir
from server.presets import ENGINE_KEYS, PresetStore, build_engine_argv, discover_models, peek_gguf, peek_model_meta


def _write_synthetic_gguf(path: Path, *, arch: str = "qwen35moe", name: str = "Qwen4-Test",
                          file_type: int = 15, ctx: int = 131072, blocks: int = 48,
                          split_count: int = 1, split_no: int = 0, big_vocab: int = 2000) -> None:
    buf = bytearray()
    buf += struct.pack("<IIQQ", 0x46554747, 3, 2, 8)  # magic, v3, 2 tensors, 8 kv entries

    def add_str(s: str):
        b = s.encode("utf-8")
        buf.extend(struct.pack("<Q", len(b)))
        buf.extend(b)

    def kv_str(k: str, v: str):
        add_str(k)
        buf.extend(struct.pack("<I", 8))
        add_str(v)

    def kv_u32(k: str, v: int):
        add_str(k)
        buf.extend(struct.pack("<II", 4, v))

    kv_str("general.architecture", arch)
    kv_str("general.name", name)
    kv_u32("general.file_type", file_type)
    kv_u32(f"{arch}.context_length", ctx)
    kv_u32(f"{arch}.block_count", blocks)
    kv_u32("split.count", split_count)
    kv_u32("split.no", split_no)
    # Large string array that peek_gguf must skip fast!
    add_str("tokenizer.ggml.tokens")
    buf.extend(struct.pack("<IIQ", 9, 8, big_vocab))
    for i in range(big_vocab):
        add_str(f"tok_{i}")
    # Dummy tensor table trailing data (must never be read!)
    buf.extend(b"\x00" * 4096)
    path.write_bytes(bytes(buf))


def test_fast_gguf_peek_and_discovery_and_siblings(tmp_path: Path):
    mdir = tmp_path / "qwen4"
    mdir.mkdir()
    s1 = mdir / "Qwen4-35B-Q4_K_M-00001-of-00002.gguf"
    s2 = mdir / "Qwen4-35B-Q4_K_M-00002-of-00002.gguf"
    _write_synthetic_gguf(s1, split_count=2, split_no=0)
    _write_synthetic_gguf(s2, split_count=2, split_no=1)
    (mdir / "mmproj-Qwen4-BF16.gguf").write_bytes(b"mmproj")
    (mdir / "Qwen4-dflash2-draft.gguf").write_bytes(b"draft")
    (mdir / "my-style.lora.gguf").write_bytes(b"lora")
    (mdir / "pack_qwen4").mkdir()

    t0 = time.perf_counter()
    meta = peek_gguf(s1)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert dt_ms < 50.0  # typically < 2ms
    assert meta["arch"] == "qwen35moe"
    assert meta["name"] == "Qwen4-Test"
    assert meta["quant"] == "Q4_K_M"
    assert meta["context_length"] == 131072
    assert meta["block_count"] == 48
    assert meta["split_count"] == 2

    found = discover_models([tmp_path])
    assert len(found) == 1
    m = found[0]
    assert m["path"] == str(s1)
    assert m["shard_count"] == 2
    assert m["size_bytes"] == s1.stat().st_size + s2.stat().st_size
    assert m["mmproj"].endswith("mmproj-Qwen4-BF16.gguf")
    assert m["draft"].endswith("Qwen4-dflash2-draft.gguf")
    assert m["pack"].endswith("pack_qwen4")
    assert len(m["loras"]) == 1


def test_preset_store_crud_and_argv(tmp_path: Path):
    store_path = tmp_path / "presets.json"
    store = PresetStore(store_path)
    assert store.list() == []

    p1 = store.upsert({
        "id": "qwen4",
        "name": "Qwen4 Local",
        "engine": {"model": "/m/qwen4.gguf", "lora": "/m/a.lora.gguf:0.75", "batch": 4, "batch_mtp": True},
        "sampling": {"temperature": 0.6, "top_p": 0.95},
        "system_prompt": "Be concise.",
    })
    assert p1["id"] == "qwen4"
    dup = store.duplicate("qwen4", "Qwen4 Copy")
    assert dup["id"] != "qwen4" and dup["name"] == "Qwen4 Copy"

    # Reload from disk to verify atomic persistence
    store2 = PresetStore(store_path)
    assert len(store2.list()) == 2
    assert store2.get("qwen4")["system_prompt"] == "Be concise."
    assert store2.delete(dup["id"]) is True
    assert store2.delete("missing") is False

    argv, backend = build_engine_argv(p1["engine"])
    assert backend == "slenderengine"
    assert "--serve" in argv
    assert "--lora" in argv and "/m/a.lora.gguf:0.75" in argv
    assert "--batch" in argv and "4" in argv and "--batch-mtp" in argv

    argv_tp, backend_tp = build_engine_argv({"model": "/m/q.gguf", "tp": 2, "tp_weights": "56,44", "draft_vocab": "/m/dv.bin"})
    assert backend_tp == "sfnx"
    assert "--draft-vocab" in argv_tp
    assert "--tp-weights" in argv_tp and argv_tp[argv_tp.index("--tp-weights") + 1] == "56,44"

    # tp="auto" must route to slenderengine with --tp auto (never crash int("auto")) and forward --gpu & --tp-weights
    argv_tp_auto, backend_tp_auto = build_engine_argv(
        {"model": "/m/q.gguf", "tp": "auto", "tp_weights": "auto", "gpu": "0,1"}
    )
    assert backend_tp_auto == "slenderengine"
    assert "--tp" in argv_tp_auto and argv_tp_auto[argv_tp_auto.index("--tp") + 1] == "auto"
    assert "--gpu" in argv_tp_auto and argv_tp_auto[argv_tp_auto.index("--gpu") + 1] == "0,1"
    assert "--tp-weights" in argv_tp_auto and argv_tp_auto[argv_tp_auto.index("--tp-weights") + 1] == "auto"

    # Auto-detect sibling parent pack_* with matching native_experts.txt and boolean --resident-experts
    root = tmp_path / "qwen4_layout"
    sub = root / "UD-Q4_K_M"
    sub.mkdir(parents=True)
    mfile = sub / "Qwen4-UD-Q4_K_M-00001-of-00002.gguf"
    _write_synthetic_gguf(mfile, split_count=2, split_no=0)
    pdir = root / "pack_q4"
    pdir.mkdir()
    (pdir / "native_experts.txt").write_text(
        "# slender native experts v3: absolute offsets in Qwen4-UD-Q4_K_M-00001-of-00002.gguf\n0 23 13 0 1 2 3 4\n",
        encoding="utf-8",
    )
    argv_auto, _ = build_engine_argv({"model": str(mfile), "resident_experts": True})
    assert "--pack" in argv_auto and argv_auto[argv_auto.index("--pack") + 1] == str(pdir)
    assert "--resident-experts" in argv_auto
    re_idx = argv_auto.index("--resident-experts")
    assert re_idx == len(argv_auto) - 1 or argv_auto[re_idx + 1].startswith("--")


def test_expanded_engine_flags_whitelist_and_parse_args(tmp_path: Path):
    for key in ("mtp", "ple_io", "expert_profile", "ram_keep_gib", "inkling_kv", "spec_min_p", "draft_fallback"):
        assert key in ENGINE_KEYS

    cfg = parse_args([
        "--model", "/m/model.gguf",
        "--mtp", "/m/mtp_dir",
        "--ple-io", "ram",
        "--expert-profile", "/m/profile.bin",
        "--ram-keep-gib", "4.5",
        "--inkling-kv", "q8_0",
        "--spec-min-p", "0.25",
        "--draft-fallback", "none",
        "--extra-arg=--no-graph",
        "--extra-arg=--inkling-sparse-kv",
    ])
    eng = cfg.initial_engine
    assert eng["mtp"] == "/m/mtp_dir"
    assert eng["ple_io"] == "ram"
    assert eng["expert_profile"] == "/m/profile.bin"
    assert eng["ram_keep_gib"] == 4.5
    assert eng["inkling_kv"] == "q8_0"
    assert eng["spec_min_p"] == 0.25
    assert eng["draft_fallback"] == "none"
    assert eng["extra_args"] == ["--no-graph", "--inkling-sparse-kv"]

    argv, backend = build_engine_argv(eng)
    assert backend == "slenderengine"
    for flag, val in (
        ("--mtp", "/m/mtp_dir"),
        ("--ple-io", "ram"),
        ("--expert-profile", "/m/profile.bin"),
        ("--ram-keep-gib", "4.5"),
        ("--inkling-kv", "q8_0"),
        ("--spec-min-p", "0.25"),
        ("--draft-fallback", "none"),
    ):
        assert flag in argv, f"missing {flag} in {argv}"
        assert argv[argv.index(flag) + 1] == val
    assert "--no-graph" in argv
    assert "--inkling-sparse-kv" in argv

    # PresetStore preserves all 7 expanded keys cleanly
    store = PresetStore(tmp_path / "presets_expanded.json")
    saved = store.upsert({"id": "ink", "name": "Inkling", "engine": eng})
    for key in ("mtp", "ple_io", "expert_profile", "ram_keep_gib", "inkling_kv", "spec_min_p", "draft_fallback", "extra_args"):
        assert saved["engine"][key] == eng[key]

    # Split (sfnx) forwards --mtp without forwarding non-sfnx flags
    argv_sfnx, backend_sfnx = build_engine_argv({"model": "/m/q.gguf", "tp": 2, "mtp": "/m/mtp_dir", "ple_io": "ram"})
    assert backend_sfnx == "sfnx"
    assert "--mtp" in argv_sfnx and argv_sfnx[argv_sfnx.index("--mtp") + 1] == "/m/mtp_dir"
    assert "--ple-io" not in argv_sfnx

    # peek_model_meta reads safetensors directory config.json
    st_dir = tmp_path / "Inkling-2-Mini-NVFP4"
    st_dir.mkdir()
    (st_dir / "config.json").write_text(
        '{"model_type": "inkling2", "max_position_embeddings": 65536, "num_hidden_layers": 24}',
        encoding="utf-8",
    )
    meta = peek_model_meta(st_dir)
    assert meta["arch"] == "inkling2"
    assert meta["context_length"] == 65536
    assert meta["block_count"] == 24
    assert meta["quant"] == "NVFP4"


def test_kv_resident_bool_guard_and_spec_zero_omitted():
    # Legacy bool values (False / True) and string bools MUST NEVER emit --kv-resident
    for bad in (False, True, "false", "True", ""):
        argv, _ = build_engine_argv({"model": "/m/q.gguf", "kv_resident": bad})
        assert "--kv-resident" not in argv, f"unexpected --kv-resident for {bad!r}: {argv}"

    # Integer values (including 0 = all VRAM) MUST emit --kv-resident <N>
    argv_zero, _ = build_engine_argv({"model": "/m/q.gguf", "kv_resident": 0})
    assert "--kv-resident" in argv_zero
    assert argv_zero[argv_zero.index("--kv-resident") + 1] == "0"

    argv_pos, _ = build_engine_argv({"model": "/m/q.gguf", "kv_resident": 4096})
    assert "--kv-resident" in argv_pos
    assert argv_pos[argv_pos.index("--kv-resident") + 1] == "4096"

    # None / "" / -1 / False MUST omit --spec so engine auto-spec stays enabled
    for spec_auto in (None, "", -1, False):
        argv_se, _ = build_engine_argv({"model": "/m/q.gguf", "spec": spec_auto})
        assert "--spec" not in argv_se, f"unexpected --spec for {spec_auto!r}: {argv_se}"
        argv_sp, _ = build_engine_argv({"model": "/m/q.gguf", "tp": 2, "spec": spec_auto})
        assert "--spec" not in argv_sp, f"unexpected --spec for sfnx {spec_auto!r}: {argv_sp}"

    # Explicit --spec 0 / --spec 1 MUST emit --spec and suppress preset --draft / --mtp / --batch-mtp
    for spec_zero in (0, "0", 1):
        argv_z, _ = build_engine_argv({
            "model": "/m/q.gguf",
            "draft": "/m/dflash2.pack",
            "mtp": "/m/mtp.gguf",
            "draft_fallback": "mtp",
            "batch_mtp": True,
            "spec": spec_zero,
            "extra_args": "--draft /m/extra.pack --batch-mtp",
        })
        assert "--spec" in argv_z and argv_z[argv_z.index("--spec") + 1] == str(int(spec_zero))
        for banned in ("--draft", "--mtp", "--draft-fallback", "--batch-mtp"):
            assert banned not in argv_z, f"{banned} leaked with spec={spec_zero!r}: {argv_z}"

    # Positive --spec N MUST be emitted
    argv_spec, _ = build_engine_argv({"model": "/m/q.gguf", "spec": 4})
    assert "--spec" in argv_spec and argv_spec[argv_spec.index("--spec") + 1] == "4"
    argv_spec_sp, _ = build_engine_argv({"model": "/m/q.gguf", "tp": 2, "spec": 3})
    assert "--spec" in argv_spec_sp and argv_spec_sp[argv_spec_sp.index("--spec") + 1] == "3"


def test_parse_args_tp_auto_weights_draft_vocab_batch_mtp():
    cfg_auto = parse_args([
        "--model", "/m/q.gguf",
        "--tp", "auto",
        "--tp-weights", "56,44",
        "--draft-vocab", "/m/draft_vocab.bin",
        "--batch", "4",
        "--batch-mtp",
        "--kv-resident", "0",
    ])
    eng = cfg_auto.initial_engine
    assert eng["tp"] == "auto"
    assert eng["tp_weights"] == "56,44"
    assert eng["draft_vocab"] == "/m/draft_vocab.bin"
    assert eng["batch"] == 4
    assert eng["batch_mtp"] is True
    assert eng["kv_resident"] == 0

    cfg_tp3 = parse_args(["--model", "/m/q.gguf", "--tp", "3"])
    assert cfg_tp3.initial_engine["tp"] == 3

    for bad_tp in ("bogus", "0", "-2"):
        with pytest.raises(SystemExit):
            parse_args(["--tp", bad_tp])


def test_split_tp3_and_mmproj_forwarded_to_sfnx(tmp_path: Path):
    suf = ".exe" if os.name == "nt" else ""
    # tp == 3 resolves slenderengine-split-3 first, then slenderengine-split-qwen4-3
    bin_a = tmp_path / "bin_a"
    bin_a.mkdir()
    se3 = bin_a / f"slenderengine-split-3{suf}"
    se3.write_bytes(b"")
    se3.chmod(0o755)
    (bin_a / f"slenderengine-split-qwen4-3{suf}").write_bytes(b"")

    argv3, backend3 = build_engine_argv(
        {"model": "/m/q.gguf", "tp": 3, "mmproj": "/m/mmproj.gguf"},
        bin_dir=bin_a,
    )
    assert backend3 == "sfnx"
    assert argv3[0] == str(se3)
    assert "--mmproj" in argv3 and argv3[argv3.index("--mmproj") + 1] == "/m/mmproj.gguf"

    bin_b = tmp_path / "bin_b"
    bin_b.mkdir()
    st3 = bin_b / f"slenderengine-split-qwen4-3{suf}"
    st3.write_bytes(b"")
    st3.chmod(0o755)
    argv3_st, backend3_st = build_engine_argv(
        {"model": "/m/q.gguf", "tp": 3, "no_mmproj": True, "mmproj": "/m/mmproj.gguf"},
        bin_dir=bin_b,
    )
    assert backend3_st == "sfnx"
    assert argv3_st[0] == str(st3)
    assert "--no-mmproj" in argv3_st
    assert "--mmproj" not in argv3_st

    # tp == 2 and tp == 4 also forward --mmproj / --no-mmproj
    for tp in (2, 4):
        argv_vis, b_vis = build_engine_argv({"model": "/m/q.gguf", "tp": tp, "mmproj": "/m/v.gguf"})
        assert b_vis == "sfnx"
        assert "--mmproj" in argv_vis and argv_vis[argv_vis.index("--mmproj") + 1] == "/m/v.gguf"
        argv_novis, _ = build_engine_argv({"model": "/m/q.gguf", "tp": tp, "no_mmproj": True})
        assert "--no-mmproj" in argv_novis


def test_split_windows_exe_resolution(tmp_path: Path, monkeypatch):
    import server.presets as presets_mod

    monkeypatch.setattr(presets_mod, "_exe_suffix", lambda: ".exe")
    win_bin = tmp_path / "Release"
    win_bin.mkdir()
    exe2 = win_bin / "slenderengine-split-qwen4-2.exe"
    exe4 = win_bin / "slenderengine-split-qwen4-4.exe"
    exe2.write_bytes(b"MZ")
    exe4.write_bytes(b"MZ")

    argv2, kind2 = build_engine_argv(
        {"model": r"C:\models\Qwen4.gguf", "tp": 2, "tp_weights": "auto"},
        bin_dir=win_bin,
    )
    assert kind2 == "sfnx"
    assert argv2[0] == str(exe2)
    assert argv2[argv2.index("--tp-weights") + 1] == "auto"

    argv4, kind4 = build_engine_argv(
        {"model": r"C:\models\Qwen4.gguf", "tp": 4},
        bin_dir=win_bin,
    )
    assert kind4 == "sfnx"
    assert argv4[0] == str(exe4)

    # Fallback when binary is absent still preserves .exe suffix on Windows (unified slenderengine.exe --tp 2)
    empty_bin = tmp_path / "empty"
    empty_bin.mkdir()
    monkeypatch.setattr(presets_mod.shutil, "which", lambda _: None)
    monkeypatch.setattr(presets_mod, "_default_bin_dirs", lambda: [])
    argv_fb, kind_fb = build_engine_argv({"model": r"C:\models\Qwen4.gguf", "tp": 2}, bin_dir=empty_bin)
    assert kind_fb == "sfnx"
    assert argv_fb[0].endswith("slenderengine.exe")
    assert "--tp" in argv_fb and argv_fb[argv_fb.index("--tp") + 1] == "2"

    # When unified slenderengine.exe is present alongside split binaries, prefer unified --tp 2 / --tp 4
    unified_exe = win_bin / "slenderengine.exe"
    unified_exe.write_bytes(b"MZ")
    argv_u2, kind_u2 = build_engine_argv(
        {"model": r"C:\models\Qwen4.gguf", "tp": 2, "tp_weights": "56,44", "gpu": "0,1"},
        bin_dir=win_bin,
    )
    assert kind_u2 == "sfnx"
    assert argv_u2[0] == str(unified_exe)
    assert argv_u2[argv_u2.index("--tp") + 1] == "2"
    assert argv_u2[argv_u2.index("--tp-weights") + 1] == "56,44"
    assert argv_u2[argv_u2.index("--gpu") + 1] == "0,1"

    argv_u4, kind_u4 = build_engine_argv(
        {"model": r"C:\models\Qwen4.gguf", "tp": 4},
        bin_dir=win_bin,
    )
    assert kind_u4 == "sfnx"
    assert argv_u4[0] == str(unified_exe)
    assert argv_u4[argv_u4.index("--tp") + 1] == "4"


def test_media_exif_rgb_resize_ssrf_and_cleanup(tmp_path: Path):
    # Create 40x20 RGBA image with EXIF Orientation=6 (90 deg CW -> becomes 20x40 after transpose)
    im = Image.new("RGB", (40, 20), (255, 0, 0))
    exif = im.getexif()
    exif[0x0112] = 6  # Rotate 270 CW / 90 CCW stored -> exif_transpose rotates 270 -> swaps W and H!
    buf = io.BytesIO()
    im.save(buf, format="JPEG", exif=exif)
    raw = buf.getvalue()

    norm_bytes, key1 = normalize_image(raw, max_edge=30)
    assert len(key1) == 16
    with Image.open(io.BytesIO(norm_bytes)) as out_im:
        assert out_im.mode == "RGB"
        # After transpose (20x40) and max_edge=30 resize -> (15x30)
        assert out_im.size == (15, 30)

    # Same normalized bytes produce identical 64-bit img_key
    _, key2 = normalize_image(raw, max_edge=30)
    assert key1 == key2

    # Remote images disabled by default
    with pytest.raises(ValueError, match="disabled"):
        decode_image_source("https://example.com/a.png", allow_remote_images=False)

    # SSRF protection blocks loopback & cloud metadata IPs even when remote images enabled
    for blocked in ("http://127.0.0.1/secret.png", "http://169.254.169.254/latest/meta-data/", "http://10.0.0.1/x.png"):
        with pytest.raises(ValueError, match="Blocked non-public"):
            decode_image_source(blocked, allow_remote_images=True)

    # Space-free temp dir + per-request cleanup
    spaced = tmp_path / "dir with spaces"
    spaced.mkdir()
    work = space_free_temp_dir(spaced)
    assert " " not in str(work)

    b64_uri = "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")
    mgr = MediaManager(work_dir=tmp_path / "se_clean")
    with mgr.prepare_sync([b64_uri, b64_uri]) as prep:
        assert len(prep.paths) == 2
        assert "|" in prep.media_spec
        assert all(p.is_file() for p in prep.paths)
        saved_paths = list(prep.paths)
    assert all(not p.exists() for p in saved_paths)
