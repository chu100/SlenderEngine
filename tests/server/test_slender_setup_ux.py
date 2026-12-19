"""Tests for the UX Pass 2 `tools/slender_setup.py` (build + pack + dual-SSD + launch flow).

All temporary artifacts live under pytest's `tmp_path`; nothing is written to the repo root, built, packed for real,
or copied at 45 GiB scale.  `tools/slender_setup.py --help` / `--dry-run` subprocesses run from the repo root and must
not create files there.  The end-to-end NemoChonk write test copies the script into `tmp_path/tools/` so the script's
`ROOT` is the temp dir; the real repo is never written by any test here.

Run (from the repo root):
    $env:PYTHONDONTWRITEBYTECODE='1'; python -m pytest tests/server/test_slender_setup_ux.py -q -p no:cacheprovider \
        --basetemp D:\\Projects\\FlashNextStuff\\nemochonk-work\\ux_pass2\\pytest_tmp
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS = REPO_ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import slender_setup as setup_mod  # noqa: E402  (needs TOOLS on sys.path)

IS_WIN = platform.system() == "Windows"
SETUP_REL = "tools/slender_setup.py"
# Generated files a dry run / help must never create in the repo root (either platform's names).
GENERATED_NAMES = [
    "config-nemochonk.json", "server-nemochonk.json",
    "run-nemochonk-cli.bat", "run-nemochonk-web.bat", "run-nemochonk-cli.sh", "run-nemochonk-web.sh",
    "config-inkling2.json", "server-inkling2.json",
    "run-inkling2-cli.bat", "run-inkling2-web.bat", "run-inkling2-cli.sh", "run-inkling2-web.sh",
    "config-minicpm5.json", "server-minicpm5.json",
    "config-gemma4.json", "server-gemma4.json",
    "config-qwen4.json", "server-qwen4.json",
    "config-flashnext.json", "server-flashnext.json",
]


def run_setup(script: str | Path, *args: str, cwd: Path = REPO_ROOT) -> subprocess.CompletedProcess[str]:
    """Run the setup script non-interactively (stdin is DEVNULL so a real terminal can never make it prompt)."""
    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=str(cwd),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )


def _root_snapshot(names: list[str]) -> dict[str, bool]:
    return {name: (REPO_ROOT / name).exists() for name in names}


# ----------------------------------------------------------------------------------------------------------------
# 1. CLI surface: --help, qwen36 removal, menu/choices, fast_setup_q36.py deleted
# ----------------------------------------------------------------------------------------------------------------

def test_help_lists_nemochonk_and_new_flags_without_qwen36():
    proc = run_setup(SETUP_REL, "--help")
    assert proc.returncode == 0, proc.stderr
    out = (proc.stdout + proc.stderr).lower()
    assert "nemochonk" in out
    assert "qwen36" not in out
    assert "qwen3.6" not in out
    # New UX Pass 2 surface.
    for flag in ("--ssd", "--ssd2", "--no-pack", "--dry-run", "--no-build"):
        assert flag in out, f"{flag} missing from --help"
    # The model choices are the five active families + build-only (no retired Qwen3.6).
    for choice in ("qwen4", "inkling2", "minicpm5", "gemma4", "flashnext", "nemochonk", "build-only"):
        assert choice in out
    assert setup_mod.MODEL_CHOICES == ["qwen4", "inkling2", "minicpm5", "gemma4", "flashnext", "nemochonk", "build-only"]


def test_fast_setup_q36_removed():
    assert not (TOOLS / "fast_setup_q36.py").exists()
    assert not (REPO_ROOT / "tools" / "fast_setup_q36.py").exists()


# ----------------------------------------------------------------------------------------------------------------
# 2. Pack-exists helper (qwen4 / flashnext marker: native_experts.txt + dense.bin)
# ----------------------------------------------------------------------------------------------------------------

def test_pack_exists_requires_native_experts_and_dense_bin(tmp_path: Path):
    pack = tmp_path / "pack"
    pack.mkdir()
    assert not setup_mod.pack_exists(pack)                                    # empty dir
    assert not setup_mod.pack_exists(tmp_path / "does-not-exist")             # missing dir

    (pack / "dense.bin").write_bytes(b"dense")
    assert not setup_mod.pack_exists(pack)                                    # interrupted before the completion marker

    (pack / "native_experts.txt").write_text("# slender native experts v3: ...\n", encoding="utf-8")
    assert setup_mod.pack_exists(pack)                                        # both markers present

    (pack / "dense.bin").unlink()
    assert not setup_mod.pack_exists(pack)                                    # only the marker is not enough

    # `sizes=` marker override still works for callers that only want one file.
    assert setup_mod.pack_exists(pack, marker_files=("native_experts.txt",))
    assert setup_mod.PACK_MARKER_FILES == ("native_experts.txt", "dense.bin")


# ----------------------------------------------------------------------------------------------------------------
# 3. Dual-SSD helpers (thin wrappers around tiny files; expected sizes / free space injectable)
# ----------------------------------------------------------------------------------------------------------------

def test_resolve_dual_ssd_stripe():
    assert setup_mod.resolve_dual_ssd_stripe(None, None, "pack/full") is None
    assert setup_mod.resolve_dual_ssd_stripe("D:/ssd1", None, "pack/full") is None
    # dir1 = --ssd when given, else the pack dir; dir2 = --ssd2.
    assert setup_mod.resolve_dual_ssd_stripe(None, "E:/ssd2", "pack/full") == "pack/full,E:/ssd2"
    assert setup_mod.resolve_dual_ssd_stripe("D:/ssd1", "E:/ssd2", "pack/full") == "D:/ssd1,E:/ssd2"


def test_copy_file_with_progress_copies_chunks_and_reports(tmp_path: Path):
    src = tmp_path / "src.bin"
    src.write_bytes(b"0123456789")
    dst = tmp_path / "nested" / "dst.bin"
    calls: list[tuple[int, int]] = []
    out = setup_mod.copy_file_with_progress(
        src, dst, chunk_bytes=4, progress=lambda done, total: calls.append((done, total)), free_bytes=lambda _p: 1 << 40
    )
    assert out == dst
    assert dst.read_bytes() == src.read_bytes()
    assert dst.stat().st_size == src.stat().st_size == 10
    assert calls == [(4, 10), (8, 10), (10, 10)]
    assert not dst.with_name(dst.name + ".part").exists()


def test_ensure_file_copy_skips_matching_and_replaces_wrong_size(tmp_path: Path):
    src = tmp_path / "src.bin"
    src.write_bytes(b"AAAA")
    calls: list[tuple[int, int]] = []

    # Destination already exists with the same size -> skipped untouched (no copy, no progress).
    matching = tmp_path / "matching.bin"
    matching.write_bytes(b"ZZZZ")
    out = setup_mod.ensure_file_copy(
        src, matching, progress=lambda done, total: calls.append((done, total)), free_bytes=lambda _p: 1 << 40
    )
    assert out == matching
    assert matching.read_bytes() == b"ZZZZ"
    assert calls == []

    # Missing destination -> copied.
    missing = tmp_path / "missing.bin"
    setup_mod.ensure_file_copy(src, missing, progress=lambda done, total: calls.append((done, total)), free_bytes=lambda _p: 1 << 40)
    assert missing.read_bytes() == b"AAAA"
    assert calls[-1] == (4, 4)

    # Wrong-size destination -> replaced atomically with the source bytes.
    wrong = tmp_path / "wrong.bin"
    wrong.write_bytes(b"BB")
    setup_mod.ensure_file_copy(src, wrong, progress=lambda done, total: calls.append((done, total)), free_bytes=lambda _p: 1 << 40)
    assert wrong.read_bytes() == b"AAAA"
    assert wrong.stat().st_size == 4
    assert not wrong.with_name(wrong.name + ".part").exists()


def test_copy_free_space_insufficient_raises_clear_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    src = tmp_path / "src.bin"
    src.write_bytes(b"x" * 100)
    dst = tmp_path / "dst.bin"
    consulted: list[Path] = []

    def fake_free_space(path: str | Path) -> int:
        consulted.append(Path(path))
        return 50  # fewer bytes than the 100-byte source

    monkeypatch.setattr(setup_mod, "free_space_bytes", fake_free_space)

    with pytest.raises(setup_mod.InsufficientSpaceError, match="Not enough free space") as excinfo:
        setup_mod.copy_file_with_progress(src, dst, chunk_bytes=16, progress=lambda *_: None)
    assert consulted, "the disk-usage helper must be consulted before copying"
    message = str(excinfo.value)
    assert "100 bytes" in message and "50 bytes" in message
    assert not dst.exists()
    assert not dst.with_name(dst.name + ".part").exists()

    # `ensure_file_copy` goes through the same free-space check (no destination created).
    with pytest.raises(setup_mod.InsufficientSpaceError, match="Not enough free space"):
        setup_mod.ensure_file_copy(src, dst, progress=lambda *_: None)
    assert not dst.exists()


def test_copy_uses_part_file_then_atomic_replace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    src = tmp_path / "src.bin"
    src.write_bytes(b"0123456789")
    dst = tmp_path / "dst.bin"
    part = tmp_path / "dst.bin.part"
    real_replace = os.replace
    seen: dict[str, object] = {}

    def spy_replace(src_arg, dst_arg):
        seen["src"] = str(src_arg)
        seen["dst"] = str(dst_arg)
        seen["part_exists"] = Path(src_arg).exists()
        seen["part_size"] = Path(src_arg).stat().st_size
        seen["dst_existed_before"] = Path(dst_arg).exists()
        return real_replace(src_arg, dst_arg)

    monkeypatch.setattr(setup_mod.os, "replace", spy_replace)
    setup_mod.copy_file_with_progress(src, dst, chunk_bytes=3, free_bytes=lambda _p: 1 << 40)

    assert seen["part_exists"] is True                 # the data was staged in the .part file ...
    assert seen["dst_existed_before"] is False          # ... and the real destination did not exist yet
    assert Path(str(seen["src"])).name == "dst.bin.part"
    assert seen["part_size"] == 10
    assert dst.stat().st_size == 10 and dst.read_bytes() == b"0123456789"
    assert not part.exists()


def test_copy_failure_leaves_no_partial_destination(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    src = tmp_path / "src.bin"
    src.write_bytes(b"0123456789")
    dst = tmp_path / "dst.bin"

    def failing_replace(src_arg, dst_arg):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(setup_mod.os, "replace", failing_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        setup_mod.copy_file_with_progress(src, dst, chunk_bytes=4, free_bytes=lambda _p: 1 << 40)
    assert not dst.exists()
    assert not dst.with_name(dst.name + ".part").exists()


def test_ensure_stripe_payload_copies_experts_bin_to_both_dirs(tmp_path: Path):
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "experts.bin").write_bytes(b"E" * 64)
    dir1 = tmp_path / "ssd1"
    dir2 = tmp_path / "ssd2"
    dir2.mkdir()
    (dir2 / "experts.bin").write_bytes(b"O" * 8)   # wrong-size existing copy gets replaced

    calls: list[tuple[int, int]] = []
    written = setup_mod.ensure_stripe_payload(
        pack,
        dir1,
        dir2,
        progress=lambda done, total: calls.append((done, total)),
        chunk_bytes=16,
        free_bytes=lambda _p: 1 << 40,
    )
    assert [p.name for p in written] == ["experts.bin"]
    assert (dir1 / "experts.bin").read_bytes() == b"E" * 64
    assert (dir2 / "experts.bin").read_bytes() == b"E" * 64
    # Progress reported for both copies (dir1 from the pack, dir2 from the verified dir1 copy).
    assert calls.count((64, 64)) == 2
    assert all(total == 64 for _done, total in calls)
    assert not (dir1 / "experts.bin.part").exists()
    assert not (dir2 / "experts.bin.part").exists()

    # A second pass skips both same-size copies.
    calls.clear()
    setup_mod.ensure_stripe_payload(pack, dir1, dir2, progress=lambda done, total: calls.append((done, total)), free_bytes=lambda _p: 1 << 40)
    assert calls == []


def test_stripe_payload_sources_uses_native_experts_shards_when_no_experts_bin(tmp_path: Path):
    models = tmp_path / "models"
    models.mkdir()
    shard1 = models / "m-00001-of-00002.gguf"
    shard2 = models / "m-00002-of-00002.gguf"
    shard1.write_bytes(b"1" * 100)
    shard2.write_bytes(b"2" * 100)
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "dense.bin").write_bytes(b"d")
    # v3 native_experts.txt: layer gu_type d_type offset blob_bytes gate_off up_off down_off [shard].  The first
    # layer names shard 2; the second has no shard column and therefore belongs to the model's shard 1.
    (pack / "native_experts.txt").write_text(
        "# slender native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off [shard]\n"
        "0 1 0 0 16 0 0 0 m-00002-of-00002.gguf\n"
        "1 1 0 0 16 0 0 0\n",
        encoding="utf-8",
    )
    sources = setup_mod.stripe_payload_sources(pack, str(shard1))
    assert [p.name for p in sources] == ["m-00002-of-00002.gguf", "m-00001-of-00002.gguf"]

    # Both shard files are copied into BOTH stripe directories (the engine matches them by basename).
    dir1 = tmp_path / "ssd1"
    dir2 = tmp_path / "ssd2"
    setup_mod.ensure_stripe_payload(
        pack, dir1, dir2, model_path=str(shard1), progress=lambda *_: None, chunk_bytes=32, free_bytes=lambda _p: 1 << 40
    )
    for d in (dir1, dir2):
        assert sorted(p.name for p in d.iterdir()) == ["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"]
        assert (d / "m-00002-of-00002.gguf").read_bytes() == b"2" * 100
        assert (d / "m-00001-of-00002.gguf").read_bytes() == b"1" * 100

    # A missing shard is reported by name rather than silently copying a partial payload.
    shard2.unlink()
    with pytest.raises(setup_mod.StripePayloadMissing, match="m-00002-of-00002.gguf"):
        setup_mod.stripe_payload_sources(pack, str(shard1))


def test_prepare_dual_ssd_stripe_wires_only_when_payload_exists(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "experts.bin").write_bytes(b"E" * 32)
    dir1 = tmp_path / "ssd1"
    dir2 = tmp_path / "ssd2"

    # No --ssd2 -> nothing to do, no copies, no output.
    assert setup_mod.prepare_dual_ssd_stripe(None, None, pack, free_bytes=lambda _p: 1 << 40) is None
    assert not dir1.exists() and not dir2.exists()
    assert capsys.readouterr().out == ""

    # --ssd2 -> payload copied to dir1 and dir2, returns the engine's "<dir1>,<dir2>" stripe.
    stripe = setup_mod.prepare_dual_ssd_stripe(
        None, str(dir2), pack, progress=lambda *_: None, free_bytes=lambda _p: 1 << 40
    )
    assert stripe == f"{pack},{dir2}"
    assert (pack / "experts.bin").read_bytes() == b"E" * 32
    assert (dir2 / "experts.bin").read_bytes() == b"E" * 32

    # A pack with no experts.bin and no native_experts.txt: clear message, no stripe wired (so the engine cannot
    # silently fall back to one drive), and no target directory created.
    empty_pack = tmp_path / "empty-pack"
    empty_pack.mkdir()
    other = tmp_path / "ssd-other"
    assert setup_mod.prepare_dual_ssd_stripe(None, str(other), empty_pack, free_bytes=lambda _p: 1 << 40) is None
    out = capsys.readouterr().out
    assert "Dual-SSD striping NOT enabled" in out
    assert "experts.bin" in out and "native_experts.txt" in out      # names what to copy
    assert not other.exists()


# ----------------------------------------------------------------------------------------------------------------
# 4. NemoChonk: bank check, build targets, preset + launchers, no-pack plan, end-to-end main
# ----------------------------------------------------------------------------------------------------------------

def test_bank_is_complete_checks_exact_size(tmp_path: Path):
    bank = tmp_path / "nc_experts.bank"
    assert setup_mod.NEMOCHONK_BANK_BYTES == 47_915_728_896 == 44.625 * 1024**3
    assert setup_mod.NEMOCHONK_BANK_FREE_BYTES == 45 * 1024**3
    assert not setup_mod.bank_is_complete(bank)                         # missing

    bank.write_bytes(b"x" * 10)
    assert setup_mod.bank_is_complete(bank, expected_bytes=10)          # exact size, injected expectation
    assert not setup_mod.bank_is_complete(bank, expected_bytes=9)       # too big
    assert not setup_mod.bank_is_complete(bank, expected_bytes=11)      # too small
    assert not setup_mod.bank_is_complete(bank)                         # default 47,915,728,896 bytes
    assert not setup_mod.bank_is_complete(tmp_path, expected_bytes=0)   # a directory is never a bank


def test_resolve_nemochonk_bank_path_directory_rule(tmp_path: Path):
    assert setup_mod.resolve_nemochonk_bank_path(None) == "models/nc_experts.bank"
    # An explicit .bank file path is kept as given.
    explicit = str(tmp_path / "custom.bank")
    assert setup_mod.resolve_nemochonk_bank_path(explicit) == explicit
    # An existing directory (or a path ending in a separator) gets nc_experts.bank appended.
    assert setup_mod.resolve_nemochonk_bank_path(str(tmp_path)) == str(tmp_path / "nc_experts.bank")
    assert setup_mod.resolve_nemochonk_bank_path(str(tmp_path) + os.sep) == str(tmp_path / "nc_experts.bank")


def test_nc_pack_bank_command_uses_build_preset_binary_and_force():
    cmd = setup_mod.nc_pack_bank_command("models/snap", "models/nc_experts.bank", preset="cuda-sm89")
    assert cmd[0].replace("\\", "/").endswith("nc_pack_bank.exe" if IS_WIN else "nc_pack_bank")
    assert cmd[1:] == ["models/snap", "models/nc_experts.bank"]
    forced = setup_mod.nc_pack_bank_command("snap", "bank", preset="cuda-sm89", force=True)
    assert forced[-1] == "--force"


def test_build_engine_targets_include_nc_pack_bank(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    calls: list[list[str]] = []

    class _Completed:
        returncode = 0

    def fake_run(cmd, **kwargs):
        calls.append([str(c) for c in cmd])
        return _Completed()

    monkeypatch.setattr(setup_mod.subprocess, "run", fake_run)
    monkeypatch.setattr(setup_mod.shutil, "which", lambda _name: "cmake")

    # NemoChonk / build-only pass both targets: `--target slender nc_pack_bank`.
    assert setup_mod.build_engine("cuda-sm89", False, targets=["slender", "nc_pack_bank"]) is True
    assert calls == [
        ["cmake", "--preset", "cuda-sm89"],
        ["cmake", "--build", "--preset", "cuda-sm89", "--target", "slender", "nc_pack_bank"],
    ]

    # The model families keep building only `slender`.
    calls.clear()
    assert setup_mod.build_engine("cuda-sm89", False) is True
    assert calls[-1] == ["cmake", "--build", "--preset", "cuda-sm89", "--target", "slender"]

    # A dry run prints the planned commands and runs nothing.
    calls.clear()
    assert setup_mod.build_engine("cuda-sm89", True, targets=["slender", "nc_pack_bank"]) is True
    out = capsys.readouterr().out
    assert "--target slender nc_pack_bank" in out
    assert calls == []


def test_build_only_dry_run_plans_both_binaries_without_building():
    before = _root_snapshot(GENERATED_NAMES)
    proc = run_setup(SETUP_REL, "--model", "build-only", "--dry-run")
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout + proc.stderr
    assert "--target slender nc_pack_bank" in out
    assert "cmake --preset" in out
    assert _root_snapshot(GENERATED_NAMES) == before


def test_nemochonk_preset_and_launchers_out_dir(tmp_path: Path):
    """NemoChonk preset/launcher generation via `out_dir=tmp_path`: allowlist-safe config, CLI --ssd/--ssd2 args."""
    snapshot = str(tmp_path / "snap")
    bank = str(tmp_path / "banks" / "nc_experts.bank")
    bank2 = str(tmp_path / "banks2" / "nc_experts.bank")
    cfg = {"model": snapshot, "ssd": bank, "ssd2": bank2}
    extra = ["--ssd", f'"{bank}"', "--ssd2", f'"{bank2}"']
    cli_cfg_path, srv_cfg_path, cli_launcher, web_launcher = setup_mod.write_configs_and_launchers(
        "nemochonk",
        "NemoChonk-Nano-95B-A7B-Preview",
        "nemochonk",
        "NemoChonk Nano 95B A7B",
        cfg,
        "",
        "build/win-msvc-cuda-sm89/slenderengine.exe",
        8765,
        False,
        out_dir=tmp_path,
        cli_extra_args=extra,
        web_extra_args=list(extra),
        config_drop_keys=[k for k in cfg if k not in setup_mod.NEMOCHONK_CONFIG_ALLOWED],
    )
    assert cli_cfg_path == tmp_path / "config-nemochonk.json"
    assert srv_cfg_path == tmp_path / "server-nemochonk.json"
    assert cli_launcher.name == ("run-nemochonk-cli.bat" if IS_WIN else "run-nemochonk-cli.sh")
    assert web_launcher.name == ("run-nemochonk-web.bat" if IS_WIN else "run-nemochonk-web.sh")
    for p in (cli_cfg_path, srv_cfg_path, cli_launcher, web_launcher):
        assert p.is_file(), p

    # --- config-nemochonk.json: ONLY engine `--config` allowlisted keys, no NemoChonk-only flags ---
    cli_cfg = json.loads(cli_cfg_path.read_text(encoding="utf-8"))
    assert cli_cfg == {"model": snapshot}
    assert set(cli_cfg) <= set(setup_mod.NEMOCHONK_CONFIG_ALLOWED)
    for key in ("ssd", "ssd2", "ram-cache-gib", "ram", "host-embed", "no-host-embed", "vram-slots", "bank", "bank2"):
        assert key not in cli_cfg, f"{key} must not be in config-nemochonk.json (--config refuses it)"
        assert key not in setup_mod.NEMOCHONK_CONFIG_ALLOWED
    assert setup_mod.NEMOCHONK_CONFIG_ALLOWED <= {"model", "max-context", "ctx"}

    # --- server-nemochonk.json preset: model / ssd / ssd2 as first-class engine keys ---
    srv_cfg = json.loads(srv_cfg_path.read_text(encoding="utf-8"))
    assert srv_cfg["version"] == 1
    preset = srv_cfg["presets"][0]
    assert preset["id"] == "nemochonk"
    engine = preset["engine"]
    assert engine["model"] == snapshot
    assert engine["ssd"] == bank
    assert engine["ssd2"] == bank2
    assert "ssd_stripe" not in engine and "extra_args" not in engine

    # --- CLI launcher: --config plus --ssd/--ssd2 as REAL CLI args (the config cannot carry them) ---
    cli_raw = cli_launcher.read_bytes()
    cli_text = cli_raw.decode("utf-8")
    assert '--config "config-nemochonk.json"' in cli_text
    assert f'--ssd "{bank}"' in cli_text
    assert f'--ssd2 "{bank2}"' in cli_text
    assert (" %*" if IS_WIN else ' "$@"') in cli_text       # forward the user's extra args

    # --- Web launcher: --presets-file/--preset/--bin-dir + --ssd/--ssd2 before --port, then %*/"$@" ---
    web_raw = web_launcher.read_bytes()
    web_text = web_raw.decode("utf-8")
    web_norm = web_text.replace("\\", "/")
    assert '--presets-file "server-nemochonk.json"' in web_norm
    assert '--preset "nemochonk"' in web_norm
    assert '--bin-dir "build/win-msvc-cuda-sm89"' in web_norm
    assert f'--ssd "{bank}"' in web_text
    assert f'--ssd2 "{bank2}"' in web_text
    assert "--port 8765" in web_text
    assert (" %*" if IS_WIN else ' "$@"') in web_text       # forward the user's extra args

    # --- platform line endings and executable bits ---
    if IS_WIN:
        for raw in (cli_raw, web_raw):
            assert raw.startswith(b"@echo off\r\n")
            assert b"\r\n" in raw
            assert b"\r\r\n" not in raw       # exact CRLF, no text-mode double translation
    else:
        for raw in (cli_raw, web_raw):
            assert raw.startswith(b"#!/usr/bin/env sh\n")
            assert b"\r" not in raw
        assert os.access(cli_launcher, os.X_OK)
        assert os.access(web_launcher, os.X_OK)


def test_nemochonk_main_writes_launchers_into_isolated_root(tmp_path: Path):
    """End-to-end `--model nemochonk --no-build --no-pack` through main(): copy the script into tmp_path/tools so the
    script's ROOT is tmp_path, then run it with existing bank directories (so `--ssd`/`--ssd2` get nc_experts.bank
    appended).  No build, no pack, no 45 GiB copy; only the four config/launcher files are written, in tmp_path."""
    tools_dir = tmp_path / "tools"
    tools_dir.mkdir()
    script = tools_dir / "slender_setup.py"
    shutil.copyfile(TOOLS / "slender_setup.py", script)

    snapshot = tmp_path / "models" / "NemoChonk-Nano-95B-A7B-Preview"
    snapshot.mkdir(parents=True)
    # A real snapshot has params.json; the server detects the NemoChonk family from it (hybrid_layer_pattern + gdp).
    (snapshot / "params.json").write_text(
        json.dumps({"hybrid_layer_pattern": [0, 1], "gdp": 1, "max_position_embeddings": 8192, "n_layers": 2}),
        encoding="utf-8",
    )
    bank_dir = tmp_path / "banks"
    bank_dir.mkdir()
    mirror_dir = tmp_path / "banks2"
    mirror_dir.mkdir()
    bank = str(bank_dir / "nc_experts.bank")
    mirror = str(mirror_dir / "nc_experts.bank")

    proc = run_setup(
        script,
        "--model", "nemochonk",
        "--no-build", "--no-pack",
        "--model-path", str(snapshot),
        "--ssd", str(bank_dir),
        "--ssd2", str(mirror_dir),
        "--port", "8765",
        cwd=tmp_path,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    out = proc.stdout + proc.stderr
    # --no-pack: manual nc_pack_bank command and manual mirror-copy note are printed; nothing was copied.
    assert "Packing skipped (--no-pack)" in out
    assert "nc_pack_bank" in out
    assert "Mirror bank copy skipped (--no-pack)" in out
    assert not (bank_dir / "nc_experts.bank").exists()
    assert not (mirror_dir / "nc_experts.bank").exists()

    # ROOT was tmp_path: all four files are there, none in the real repo root.
    cli_cfg_path = tmp_path / "config-nemochonk.json"
    srv_cfg_path = tmp_path / "server-nemochonk.json"
    cli_launcher = tmp_path / ("run-nemochonk-cli.bat" if IS_WIN else "run-nemochonk-cli.sh")
    web_launcher = tmp_path / ("run-nemochonk-web.bat" if IS_WIN else "run-nemochonk-web.sh")
    for p in (cli_cfg_path, srv_cfg_path, cli_launcher, web_launcher):
        assert p.is_file(), p
    assert not (REPO_ROOT / "config-nemochonk.json").exists()
    assert not (REPO_ROOT / "server-nemochonk.json").exists()

    cli_cfg = json.loads(cli_cfg_path.read_text(encoding="utf-8"))
    assert cli_cfg == {"model": str(snapshot)}
    srv_cfg = json.loads(srv_cfg_path.read_text(encoding="utf-8"))
    engine = srv_cfg["presets"][0]["engine"]
    assert engine["model"] == str(snapshot)
    assert engine["ssd"] == bank
    assert engine["ssd2"] == mirror

    cli_text = cli_launcher.read_text(encoding="utf-8")
    assert '--config "config-nemochonk.json"' in cli_text
    assert f'--ssd "{bank}"' in cli_text
    assert f'--ssd2 "{mirror}"' in cli_text
    web_text = web_launcher.read_text(encoding="utf-8")
    web_norm = web_text.replace("\\", "/")
    assert '--bin-dir "build/' in web_norm
    assert f'--ssd "{bank}"' in web_text
    assert f'--ssd2 "{mirror}"' in web_text
    assert '--preset "nemochonk"' in web_norm
    assert "--port 8765" in web_text

    # The generated preset must be accepted by the server's PresetStore / forwarded as --ssd/--ssd2 (the lead's
    # `server/presets.py` maps first-class `ssd`/`ssd2` for the nemochonk family; skip only if the module is mid-edit).
    presets_mod = pytest.importorskip("server.presets")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / ("slenderengine.exe" if IS_WIN else "slenderengine")).write_bytes(b"stub")
    argv, backend = presets_mod.build_engine_argv(engine, bin_dir)
    assert backend == "slenderengine"
    assert "--ssd" in argv and argv[argv.index("--ssd") + 1] == bank
    assert "--ssd2" in argv and argv[argv.index("--ssd2") + 1] == mirror
    assert "--model" in argv and argv[argv.index("--model") + 1] == str(snapshot)


def test_nemochonk_dry_run_plan_creates_no_repo_files(tmp_path: Path):
    """`--model nemochonk --dry-run --no-build --no-pack` (and the dry-run pack plan) emit the NemoChonk plan and
    create no files in the repo root."""
    before = _root_snapshot(GENERATED_NAMES)
    bank = str(tmp_path / "banks" / "nc_experts.bank")
    snapshot = str(tmp_path / "snap")

    # With --no-pack: the manual nc_pack_bank command is the plan.
    proc = run_setup(SETUP_REL, "--model", "nemochonk", "--dry-run", "--no-build", "--no-pack",
                     "--model-path", snapshot, "--ssd", bank)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    out = proc.stdout + proc.stderr
    assert "nemochonk" in out.lower()
    assert "[engine config]" in out and "[server config]" in out
    assert "Writing config-nemochonk.json" in out
    assert "nc_pack_bank" in out                         # manual command printed under --no-pack
    assert f"--ssd \"{bank}\"" in out                    # CLI launcher text in the plan
    assert "--bin-dir" in out                            # web launcher text in the plan
    assert _root_snapshot(GENERATED_NAMES) == before
    assert not Path(bank).exists()
    assert not Path(snapshot).exists()

    # Without --no-pack: the plan is "would pack ..." (still nothing written).
    proc2 = run_setup(SETUP_REL, "--model", "nemochonk", "--dry-run", "--no-build",
                      "--model-path", snapshot, "--ssd", bank)
    assert proc2.returncode == 0, proc2.stdout + proc2.stderr
    out2 = proc2.stdout + proc2.stderr
    assert "[dry-run] would pack the NemoChonk expert bank" in out2
    assert "nc_pack_bank" in out2
    assert _root_snapshot(GENERATED_NAMES) == before
    assert not Path(bank).exists()


# ----------------------------------------------------------------------------------------------------------------
# 5. inkling2 / minicpm5 / gemma4: no packing step, preset + launcher only; --bin-dir in the web launcher
# ----------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("choice", "label", "slug"),
    [
        ("inkling2", "Inkling-2-Mini", "inkling2"),
        ("minicpm5", "MiniCPM5-15B-A2.5B", "minicpm5"),
        ("gemma4", "Gemma 4 26B-A4B", "gemma4"),
    ],
)
def test_no_pack_families_print_no_packing_step_and_generate_only_launchers(
    tmp_path: Path, choice: str, label: str, slug: str
):
    before = _root_snapshot(GENERATED_NAMES)
    model_path = str(tmp_path / f"{choice}-model")
    proc = run_setup(SETUP_REL, "--model", choice, "--dry-run", "--no-build", "--no-pack",
                     "--model-path", model_path)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    out = proc.stdout + proc.stderr
    assert f"No packing step required for {label}" in out
    assert f"Writing config-{slug}.json, server-{slug}.json" in out
    assert "--bin-dir" in out
    assert "server-" + slug + ".json" in out
    assert "run-" + slug + "-web" in out
    assert _root_snapshot(GENERATED_NAMES) == before
    assert not (REPO_ROOT / f"config-{slug}.json").exists()


# ----------------------------------------------------------------------------------------------------------------
# 6. Qwen4 / Flash-Next: auto iq_pack + dflash2_pack plan; pack-present skip; dual-SSD stripe wiring
# ----------------------------------------------------------------------------------------------------------------

def test_qwen4_dry_run_plans_iq_pack_and_dflash2_pack(tmp_path: Path):
    before = _root_snapshot(GENERATED_NAMES)
    gguf = str(tmp_path / "models" / "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
    pack_dir = tmp_path / "pack" / "qwen4"
    draft_src = tmp_path / "draft-src"
    proc = run_setup(SETUP_REL, "--model", "qwen4", "--dry-run", "--no-build",
                     "--model-path", gguf, "--pack-dir", str(pack_dir), "--dflash2-src", str(draft_src))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    out = proc.stdout + proc.stderr
    # Pack is missing -> iq_pack is planned (dry run: printed, not run).
    assert "Packing Qwen4 native metadata/experts (iq_pack)" in out
    assert "iq_pack.py" in out and "--compat-bf16" in out
    # DFlash2 source given -> dflash2_pack is planned.
    assert "Packing DFlash2 Q4_0 drafter" in out
    assert "dflash2_pack.py" in out and "--q4_0-selector" in out
    # The DFlash2 pack target is wired: flat config keeps --draft-pack; the server preset's first-class `draft` is
    # the .pack PATH (the server emits `--draft <pack>`; a --draft-pack left in extra_args would be stripped).
    assert "dflash2-q4_0.pack" in out
    assert '"draft-pack"' in out
    assert '"draft": "' in out
    assert _root_snapshot(GENERATED_NAMES) == before
    assert not pack_dir.exists()
    assert not Path(gguf).exists()


def test_flashnext_dry_run_skips_present_pack_and_plans_dual_ssd_stripe(tmp_path: Path):
    """Flash-Next: complete pack (native_experts.txt + dense.bin) -> iq_pack skipped; `--ssd`/`--ssd2` -> stripe
    payload sources resolved from native_experts.txt and the plan's server preset carries `ssd_stripe`."""
    before = _root_snapshot(GENERATED_NAMES)
    models = tmp_path / "models"
    models.mkdir()
    shard1 = models / "Qwen3.8-Flash-Next-IQ3_S-00001-of-00002.gguf"
    shard2 = models / "Qwen3.8-Flash-Next-IQ3_S-00002-of-00002.gguf"
    shard1.write_bytes(b"1" * 64)
    shard2.write_bytes(b"2" * 64)
    pack = tmp_path / "pack" / "full"
    pack.mkdir(parents=True)
    (pack / "dense.bin").write_bytes(b"dense")
    (pack / "native_experts.txt").write_text(
        "# slender native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off [shard]\n"
        "0 1 0 0 16 0 0 0 Qwen3.8-Flash-Next-IQ3_S-00002-of-00002.gguf\n"
        "1 1 0 0 16 0 0 0\n",
        encoding="utf-8",
    )
    ssd1 = tmp_path / "ssd1"
    ssd2 = tmp_path / "ssd2"
    proc = run_setup(
        SETUP_REL, "--model", "flashnext", "--dry-run", "--no-build", "--no-pack",
        "--model-path", str(shard1), "--pack-dir", str(pack),
        "--ssd", str(ssd1), "--ssd2", str(ssd2),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    out = proc.stdout + proc.stderr
    # Pack is complete -> iq_pack is skipped; --no-pack still prints the manual refresh command.
    assert "Packing skipped (--no-pack)" in out
    assert "already complete" in out
    assert "iq_pack.py" in out
    # Dual-SSD plan: payload = the shards native_experts.txt names; would-copy lines; nothing copied in a dry run.
    assert "Dual-SSD striping NOT enabled" not in out
    assert "[dry-run] would copy" in out
    assert "Qwen3.8-Flash-Next-IQ3_S-00002-of-00002.gguf" in out
    assert "Qwen3.8-Flash-Next-IQ3_S-00001-of-00002.gguf" in out
    assert not ssd1.exists() and not ssd2.exists()
    # The server preset gets first-class `ssd_stripe` = "<dir1>,<dir2>"; flat config gets `ssd-stripe`.
    assert '"ssd_stripe":' in out
    assert '"ssd-stripe":' in out
    assert str(ssd1) in out and str(ssd2) in out
    assert "run-flashnext-cli" in out and "--bin-dir" in out  # the dry run prints the launcher text too
    assert _root_snapshot(GENERATED_NAMES) == before
    assert not (REPO_ROOT / "config-flashnext.json").exists()


def test_write_configs_and_launchers_emits_ssd_stripe_for_qwen4(tmp_path: Path):
    before = _root_snapshot(GENERATED_NAMES)
    stripe = "D:/ssd1,E:/ssd2"
    cli_cfg_path, srv_cfg_path, cli_launcher, web_launcher = setup_mod.write_configs_and_launchers(
        "qwen4",
        "Qwen4-35B-A3B",
        "qwen4exp",
        "qwen4-35b-a3b",
        {"pack": "pack/qwen4", "native": "models/qwen4.gguf", "ssd-stripe": stripe, "max-context": 131072},
        "pack/qwen4/tokenizer",
        "build/cuda-sm89/slenderengine",
        8080,
        False,
        out_dir=tmp_path,
    )
    assert {p.name for p in (cli_cfg_path, srv_cfg_path, cli_launcher, web_launcher)} == {
        "config-qwen4.json",
        "server-qwen4.json",
        "run-qwen4-cli.bat" if IS_WIN else "run-qwen4-cli.sh",
        "run-qwen4-web.bat" if IS_WIN else "run-qwen4-web.sh",
    }
    cli_cfg = json.loads(cli_cfg_path.read_text(encoding="utf-8"))
    assert cli_cfg["ssd-stripe"] == stripe                 # flat engine config: the engine's real flag name
    assert cli_cfg["native"] == "models/qwen4.gguf" and cli_cfg["pack"] == "pack/qwen4"
    srv_cfg = json.loads(srv_cfg_path.read_text(encoding="utf-8"))
    engine = srv_cfg["presets"][0]["engine"]
    assert engine["ssd_stripe"] == stripe                  # first-class server preset key
    assert "ssd-stripe" not in engine and "ssd" not in engine and "ssd2" not in engine
    assert engine["model"] == "models/qwen4.gguf" and engine["pack"] == "pack/qwen4"
    assert engine["max_context"] == 131072
    assert "extra_args" not in engine
    web_text = web_launcher.read_text(encoding="utf-8")
    assert "--bin-dir" in web_text
    assert _root_snapshot(GENERATED_NAMES) == before


def test_qwen4_main_copies_dual_ssd_payload_and_wires_stripe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    """End-to-end Qwen4 dual-SSD: a complete pack with a tiny experts.bin + --ssd/--ssd2 -> the payload is copied to
    both directories (64 MiB chunks, real copy of tiny files) and the generated config/preset carry the stripe while
    the launchers stay clean.  In-process with ROOT isolated in tmp_path; no build, no iq_pack."""
    monkeypatch.setattr(setup_mod, "ROOT", tmp_path / "root")
    gguf = tmp_path / "models" / "qwen4-00001-of-00002.gguf"
    gguf.parent.mkdir(parents=True)
    gguf.write_bytes(b"G" * 32)
    pack = tmp_path / "pack" / "qwen4"
    pack.mkdir(parents=True)
    (pack / "dense.bin").write_bytes(b"d" * 16)
    (pack / "native_experts.txt").write_text(
        "# slender native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off [shard]\n"
        "0 1 0 0 16 0 0 0\n",
        encoding="utf-8",
    )
    (pack / "experts.bin").write_bytes(b"E" * 128)
    ssd1 = tmp_path / "ssd1"
    ssd2 = tmp_path / "ssd2"

    rc = setup_mod.main([
        "--model", "qwen4", "--no-build",
        "--model-path", str(gguf), "--pack-dir", str(pack),
        "--ssd", str(ssd1), "--ssd2", str(ssd2), "--port", "8765",
    ])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "Pack already complete" in out                # iq_pack skipped
    assert "Dual-SSD striping NOT enabled" not in out
    assert "Dual-SSD stripe ready" in out
    # The pack's experts.bin (the stripe payload) is now in BOTH expert directories, byte-identical and whole.
    assert (ssd1 / "experts.bin").read_bytes() == b"E" * 128
    assert (ssd2 / "experts.bin").read_bytes() == b"E" * 128
    assert not (ssd2 / "experts.bin.part").exists()

    root = tmp_path / "root"
    stripe = f"{ssd1},{ssd2}"
    cli_cfg = json.loads((root / "config-qwen4.json").read_text(encoding="utf-8"))
    assert cli_cfg["ssd-stripe"] == stripe               # flat engine config: the engine's real flag name
    assert cli_cfg["pack"] == str(pack) and cli_cfg["native"] == str(gguf)
    srv_cfg = json.loads((root / "server-qwen4.json").read_text(encoding="utf-8"))
    engine = srv_cfg["presets"][0]["engine"]
    assert engine["ssd_stripe"] == stripe                # first-class server preset key
    assert "ssd-stripe" not in engine and "ssd" not in engine and "ssd2" not in engine
    cli_text = (root / ("run-qwen4-cli.bat" if IS_WIN else "run-qwen4-cli.sh")).read_text(encoding="utf-8")
    assert '--config "config-qwen4.json"' in cli_text
    assert "--ssd-stripe" not in cli_text                # the stripe comes from the config file, not a raw flag
    web_text = (root / ("run-qwen4-web.bat" if IS_WIN else "run-qwen4-web.sh")).read_text(encoding="utf-8")
    assert "--bin-dir" in web_text and "--preset \"qwen4\"" in web_text


def test_interactive_menu_lists_nemochonk_and_prompts_for_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    """Wizard menu (no --model, real terminal): lists NemoChonk, no Qwen3.6, and the NemoChonk flow prompts for the
    snapshot directory, the bank path and the optional second SSD. In-process with an isolated ROOT + dry run."""
    monkeypatch.setattr(setup_mod, "ROOT", tmp_path)
    monkeypatch.setattr(setup_mod, "stdin_is_interactive", lambda: True)
    prompts: list[str] = []
    snapshot = str(tmp_path / "snap")
    bank = str(tmp_path / "bank.bin")
    answers = iter(["6", snapshot, bank, ""])   # menu pick 6 = NemoChonk; then snapshot, bank, no second SSD

    def fake_ask(prompt: str = "") -> str | None:
        prompts.append(prompt)
        return next(answers, None)

    monkeypatch.setattr(setup_mod, "ask_line", fake_ask)
    rc = setup_mod.main(["--dry-run", "--no-build", "--no-pack"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "NemoChonk-Nano-95B-A7B" in out             # menu includes NemoChonk
    assert "qwen36" not in out.lower()
    assert "Qwen3.6" not in out
    assert prompts and "Enter 1-7" in prompts[0]       # the menu asked first
    assert any("snapshot" in p.lower() for p in prompts)
    assert any("expert bank path" in p.lower() for p in prompts)
    assert any("second ssd" in p.lower() for p in prompts)
    # The paths chosen at the prompts are in the plan, and the dry run wrote nothing under the isolated ROOT.
    assert snapshot in out and bank in out
    assert "Packing skipped (--no-pack)" in out
    assert not (tmp_path / "config-nemochonk.json").exists()
    assert not (tmp_path / "server-nemochonk.json").exists()
    assert not (tmp_path / "snap").exists() and not (tmp_path / "bank.bin").exists()


def test_nemochonk_interactive_mirror_copy_prompt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    """`--ssd2` mirror: interactive `Copy the bank to the second SSD now? [Y/n]` - "y" copies the bank (tiny files;
    the bank-completeness check is stubbed for the primary only) and wires --ssd2, "n" skips the copy and does not
    wire --ssd2.  No 45 GiB file is created: only the copy decision/prompt/wiring is exercised."""
    snapshot = str(tmp_path / "snap")
    primary = tmp_path / "banks" / "nc_experts.bank"
    primary.parent.mkdir()
    primary.write_bytes(b"B" * 64)                 # tiny stand-in for the bank; `bank_is_complete` is stubbed below
    mirror_dir = tmp_path / "mirror"
    mirror_dir.mkdir()
    mirror = mirror_dir / "nc_experts.bank"
    real_complete = setup_mod.bank_is_complete

    def fake_complete(path, expected_bytes=setup_mod.NEMOCHONK_BANK_BYTES):
        return Path(path) == primary or real_complete(path, expected_bytes)

    monkeypatch.setattr(setup_mod, "bank_is_complete", fake_complete)
    monkeypatch.setattr(setup_mod, "free_space_bytes", lambda _p: 1 << 40)
    monkeypatch.setattr(setup_mod, "stdin_is_interactive", lambda: True)
    prompts: list[str] = []
    answers: list[str] = []

    def fake_ask(prompt: str = "") -> str | None:
        prompts.append(prompt)
        return answers.pop(0) if answers else None

    monkeypatch.setattr(setup_mod, "ask_line", fake_ask)

    # ---- answer "y": copy + wire --ssd2 ----
    root_yes = tmp_path / "root_yes"
    monkeypatch.setattr(setup_mod, "ROOT", root_yes)
    answers[:] = [str(mirror_dir), "y"]            # optional second SSD path, then the copy confirmation
    rc = setup_mod.main(["--model", "nemochonk", "--no-build", "--model-path", snapshot,
                         "--ssd", str(primary), "--port", "8765"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert any("second ssd" in p.lower() for p in prompts)
    assert any(p.strip().startswith("Copy the bank to the second SSD now?") for p in prompts)
    assert "already complete" in out               # primary bank accepted as complete -> nc_pack_bank skipped
    assert "Copied and verified" in out
    assert mirror.is_file() and mirror.read_bytes() == primary.read_bytes()
    cli_text = (root_yes / ("run-nemochonk-cli.bat" if IS_WIN else "run-nemochonk-cli.sh")).read_text(encoding="utf-8")
    assert f'--ssd2 "{mirror}"' in cli_text
    srv = json.loads((root_yes / "server-nemochonk.json").read_text(encoding="utf-8"))
    assert srv["presets"][0]["engine"]["ssd2"] == str(mirror)
    # Still allowlist-safe: the bank paths live in the launcher/preset, never in config-nemochonk.json.
    assert json.loads((root_yes / "config-nemochonk.json").read_text(encoding="utf-8")) == {"model": snapshot}

    # ---- answer "n": skip the copy + do NOT wire --ssd2 ----
    mirror_dir_n = tmp_path / "mirror_n"
    mirror_dir_n.mkdir()
    mirror_n = mirror_dir_n / "nc_experts.bank"
    root_no = tmp_path / "root_no"
    monkeypatch.setattr(setup_mod, "ROOT", root_no)
    prompts.clear()
    answers[:] = ["n"]
    rc = setup_mod.main(["--model", "nemochonk", "--no-build", "--model-path", snapshot,
                         "--ssd", str(primary), "--ssd2", str(mirror_dir_n), "--port", "8765"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert any(p.strip().startswith("Copy the bank to the second SSD now?") for p in prompts)
    assert "Copy to the second SSD skipped" in out
    assert not mirror_n.exists()
    cli_text = (root_no / ("run-nemochonk-cli.bat" if IS_WIN else "run-nemochonk-cli.sh")).read_text(encoding="utf-8")
    assert "--ssd2" not in cli_text
    assert f'--ssd "{primary}"' in cli_text
    srv = json.loads((root_no / "server-nemochonk.json").read_text(encoding="utf-8"))
    assert "ssd2" not in srv["presets"][0]["engine"]
    assert srv["presets"][0]["engine"]["ssd"] == str(primary)


def test_engine_cfg_to_preset_maps_new_first_class_keys_and_keeps_extra_args_for_unknown():
    eng = setup_mod.engine_cfg_to_preset(
        {
            "model": "m.gguf",
            "ssd": "bank",
            "ssd2": "bank2",
            "ssd-stripe": "d1,d2",
            "ram-cache-gib": 8,
            "host-embed": True,
            "vram-slots": 8,
            "vram-budget": "auto",
            "host-cap": 7.5,
            "reserve-mib": 1024,
            "drafter": "auto",
            "mtp": "mtp.gguf",
        }
    )
    assert eng == {
        "model": "m.gguf",
        "ssd": "bank",
        "ssd2": "bank2",
        "ssd_stripe": "d1,d2",
        "ram_cache_gib": 8,
        "host_embed": True,
        "vram_slots": 8,
        "vram_budget": "auto",
        "host_cap": 7.5,
        "reserve_mib": 1024,
        "drafter": "auto",
        "mtp": "mtp.gguf",
    }
    # Aliases: `ram` -> ram_cache_gib, `expert-vram` -> vram_budget.
    assert setup_mod.engine_cfg_to_preset({"ram": 4}) == {"ram_cache_gib": 4}
    assert setup_mod.engine_cfg_to_preset({"expert-vram": 9}) == {"vram_budget": 9}
    assert setup_mod.engine_cfg_to_preset({"ram-cache-gib": 0}) == {"ram_cache_gib": 0}
    # Bool values map to engine[mapped] = True only when truthy; `no-host-embed` has no first-class mapping and goes
    # to extra_args (and a truthy one is preserved).
    assert setup_mod.engine_cfg_to_preset({"host-embed": False}) == {}
    assert setup_mod.engine_cfg_to_preset({"host-embed": True}) == {"host_embed": True}
    assert setup_mod.engine_cfg_to_preset({"no-host-embed": True}) == {"extra_args": ["--no-host-embed"]}
    assert setup_mod.engine_cfg_to_preset({"no-host-embed": False}) == {}
    # Unknown keys still fall through to extra_args so they reach the engine.
    assert setup_mod.engine_cfg_to_preset({"draft-conf": 0.5, "vision": True, "layer-split": "auto"}) == {
        "extra_args": ["--draft-conf", "0.5", "--vision", "--layer-split", "auto"]
    }
    # `mtp-draft-vocab` keeps its existing draft_vocab mapping.
    assert setup_mod.engine_cfg_to_preset({"mtp-draft-vocab": "en"}) == {"draft_vocab": "en"}

    # DFlash2: the first-class preset `draft` is the .pack PATH (server emits `--draft <path>` = engine shorthand),
    # and `--draft-pack` is not left in extra_args (the server strips it once `draft` is first-class).
    df2 = setup_mod.engine_cfg_to_preset(
        {"draft": "dflash2", "draft-pack": "pack/qwen4/dflash2-q4_0.pack", "draft-fallback": "none", "spec": 6}
    )
    assert df2["draft"] == "pack/qwen4/dflash2-q4_0.pack"
    assert df2["spec"] == 6
    assert df2["extra_args"] == ["--draft-fallback", "none"]
    assert "--draft-pack" not in df2["extra_args"]
    # Order-independent: a `draft-pack` given first still wins over the bare family name.
    assert setup_mod.engine_cfg_to_preset({"draft-pack": "p.pack", "draft": "dflash2"})["draft"] == "p.pack"
