#!/usr/bin/env python3
"""Interactive SlenderEngine setup wizard for Windows and Linux.

Detects your GPU(s) (including Volta sm_70, Turing sm_75, Ampere sm_86, Ada sm_89,
Blackwell sm_120, and AMD ROCm/HIP), checks CUDA toolkit compatibility, builds
`slenderengine` with the matching CMake preset (NemoChonk / build-only also build
`nc_pack_bank`), prepares the model's expert files, and writes BOTH:
  - `config-<model>.json` + `run-<model>-cli.sh/.bat`  (direct CLI / benchmark launcher)
  - `server-<model>.json` + `run-<model>-web.sh/.bat`  (Web UI & OpenAI/Anthropic/Codex API on http://127.0.0.1:8080)

Model families (`--model`, or pick from the interactive menu):
  - `qwen4`      Qwen4-35B-A3B: direct GGUF load by default. The full pack (`tools/iq_pack.py` /
                 `experts.bin`) is opt-in for SSD offload (`--ssd`/`--ssd2`), `--pack`/`--pack-dir`,
                 or DFlash2 (optional `tools/dflash2_pack.py`).
  - `flashnext`  Qwen3.8-Flash-Next: same opt-in pack + DFlash2 + dual-SSD flow, default pack `pack/full`.
  - `nemochonk`  NemoChonk-Nano-95B-A7B: builds `nc_pack_bank`, packs the required 44.625 GiB
                 (47,915,728,896 B) expert bank from the snapshot directory for 4K-aligned NVMe
                 streaming on 12 GB-class cards, optionally mirrors the bank to a second SSD, and
                 generates launchers that pass `--ssd` / `--ssd2`.
  - `inkling2`, `minicpm5`, `gemma4`: no packing step - they run directly from the GGUF or native
                 checkpoint, so setup only writes the preset and launchers.
  - `build-only`: build `slender` + `nc_pack_bank` and stop.

Setup UX: `--tui` opens the Textual wizard, `--plain` forces the numbered-prompt fallback,
`--check` prints hardware/build and the five-family fit readout, and `--no-install` never offers
tool installs. START.bat / start.sh create a repo-local .venv and launch this entrypoint.

Dual-SSD notes:
  - Qwen4 / Flash-Next (`--ssd <dir1> --ssd2 <dir2>`): the engine's `--ssd-stripe <dir1>,<dir2>` requires the
    same expert payload in BOTH directories - the pack's `experts.bin` when it has one, otherwise copies of the
    GGUF shard files `native_experts.txt` names (beside the `--model-path` shard).  Setup copies what is missing
    (size-verified, free-space checked, 64 MiB chunks with percent progress) before wiring `ssd-stripe`.
  - NemoChonk (`--ssd <bank> --ssd2 <bank2>`): the bank is `nc_pack_bank`'s output; `--ssd2` is a full mirror
    copy of the bank, copied the same way.
  - `--no-pack` skips packing and NemoChonk mirror copies and prints the exact manual commands.
  - `--dry-run` prints the planned commands, configs and launcher text and writes nothing.

Example:
    python tools/slender_setup.py                          # interactive menu
    python tools/slender_setup.py --model nemochonk --ssd D:/models/nc_experts.bank --ssd2 E:/models/nc_experts.bank
    python tools/slender_setup.py --model qwen4 --ssd D:/pack/qwen4 --ssd2 E:/pack/qwen4
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterable
from pathlib import Path

# New setup_core modules are shared with the Textual TUI and the tests.  This script is
# also copied alone into an isolated temp root by an existing test, so the import is
# optional there; the legacy interactive/--model flow still works without it.
try:
    from setup_core import builder as core_builder
    from setup_core import estimator as core_estimator
    from setup_core import probe as core_probe
    from setup_core import scanner as core_scanner
    from setup_core import storage as core_storage
    from setup_core import toolchain as core_toolchain
except ImportError:  # pragma: no cover - only when the script is copied without tools/setup_core
    core_builder = core_estimator = core_probe = core_scanner = core_storage = core_toolchain = None

ROOT = Path(__file__).resolve().parent.parent
IS_WIN = platform.system() == "Windows"
DEFAULT_WEB_PORT = 8080

# `--model` choices (interactive menu mapping below uses the same names).
MODEL_CHOICES = ["qwen4", "inkling2", "minicpm5", "gemma4", "flashnext", "nemochonk", "build-only"]

# NemoChonk bank contract (real 95B geometry only): exactly 47,915,728,896 bytes = 44.625 GiB.
NEMOCHONK_BANK_NAME = "nc_experts.bank"
NEMOCHONK_BANK_BYTES = 47_915_728_896
NEMOCHONK_BANK_FREE_BYTES = 45 * 1024**3   # required free space before packing/copying the bank
DEFAULT_NEMOCHONK_SNAPSHOT = "models/NemoChonk-Nano-95B-A7B-Preview"
DEFAULT_NEMOCHONK_BANK = "models/nc_experts.bank"

# Qwen4 / Flash-Next pack contract: `tools/iq_pack.py` writes `native_experts.txt` last, after `dense.bin`; both
# existing means the pack finished (an interrupted pack leaves one of them missing/partial).
PACK_MARKER_FILES = ("native_experts.txt", "dense.bin")
DEFAULT_FLASHNEXT_GGUF = "models/Qwen3.8-Flash-Next-IQ3_S-00001-of-00002.gguf"
DEFAULT_FLASHNEXT_PACK = "pack/full"

# Copies (dual-SSD payload / bank mirror) are done in 64 MiB chunks with a percent progress line.
STRIPE_CHUNK_BYTES = 64 * 1024 * 1024

# The engine's `--config` parser now accepts `ssd`, `ssd2`, `bank`, `bank2`, `ram-cache-gib`, `ram`, `host-embed`,
# `no-host-embed` and `vram-slots` too (src/runtime/cli.cpp kConfigFlags).  Setup still keeps NemoChonk's bank paths
# out of `config-nemochonk.json` and passes them as real CLI arguments on the launchers: that is the launcher contract
# this script and its tests already promise, and it keeps the generated server preset first-class as well.
NEMOCHONK_CONFIG_ALLOWED = frozenset({"model", "max-context", "ctx"})


class InsufficientSpaceError(RuntimeError):
    """The target drive does not have enough free space for a copy (message names the paths and the sizes)."""


class StripePayloadMissing(RuntimeError):
    """No dual-SSD stripe payload could be found to copy (message says exactly what is missing)."""


# ----------------------------------------------------------------------------------------------------------------
# Hardware / build detection (unchanged behaviour)
# ----------------------------------------------------------------------------------------------------------------

def detect_gpus() -> tuple[str, str, float, float, int]:
    """Return (vendor, gpu_name, vram_gib, compute_cap, count)."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        if out:
            lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
            parts = [p.strip() for p in lines[0].split(",")]
            name = parts[0]
            vram_gib = round(float(parts[1]) / 1024.0, 1) if len(parts) > 1 else 0.0
            cc = float(parts[2]) if len(parts) > 2 else 0.0
            return ("nvidia", name, vram_gib, cc, len(lines))
    except Exception:
        pass

    # Fallback: detect AMD ROCm GPU so we do not blindly attempt a CUDA build.
    for cmd in (["rocminfo"], ["rocm-smi", "--showproductname"]):
        try:
            out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=5)
            m = re.search(r"gfx\d{3,4}", out)
            if m or "Radeon" in out or "Instinct" in out:
                arch = m.group(0) if m else "rocm"
                return ("amd", f"AMD Radeon/Instinct ({arch})", 0.0, 0.0, 1)
        except Exception:
            pass

    return ("unknown", "Unknown GPU (nvidia-smi not found)", 0.0, 0.0, 0)


def detect_cuda_version() -> tuple[int, int] | None:
    """Return (major, minor) from `nvcc --version`, or None if unavailable."""
    try:
        out = subprocess.check_output(["nvcc", "--version"], text=True, stderr=subprocess.STDOUT, timeout=5)
        m = re.search(r"release\s+(\d+)\.(\d+)", out)
        if m:
            return (int(m.group(1)), int(m.group(2)))
    except Exception:
        pass
    return None


def detect_ram_gib() -> float:
    try:
        if IS_WIN:
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [
                    ("length", ctypes.c_ulong),
                    ("load", ctypes.c_ulong),
                    ("total", ctypes.c_ulonglong),
                    ("avail", ctypes.c_ulonglong),
                    ("page", ctypes.c_ulonglong),
                    ("avail_page", ctypes.c_ulonglong),
                    ("virt", ctypes.c_ulonglong),
                    ("avail_virt", ctypes.c_ulonglong),
                    ("ext", ctypes.c_ulonglong),
                ]

            s = Status()
            s.length = ctypes.sizeof(Status)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
            return round(s.total / (1024**3), 1)
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024**2), 1)
    except Exception:
        pass
    return 0.0


def pick_preset(cc: float) -> tuple[str, str, str]:
    """Return (preset_name, arch_label, binary_relpath) for this host and NVIDIA GPU."""
    exe = "slenderengine.exe" if IS_WIN else "slenderengine"
    if 6.95 <= cc < 7.45:
        preset = "cuda-sm70-volta"
        return (preset, "sm_70 (Volta / V100 — CUDA 12.8 required)", f"build/{preset}/{exe}")
    if 7.45 <= cc < 8.0:
        preset = "win-msvc-cuda-sm75" if IS_WIN else "cuda-sm75"
        return (preset, "sm_75 (RTX 20 / GTX 16xx Turing)", f"build/{preset}/{exe}")
    if 8.55 <= cc < 8.85:
        preset = "cuda-sm86"
        return (preset, "sm_86 (RTX 30 Ampere)", f"build/{preset}/{exe}")
    if 8.85 <= cc < 9.0:
        preset = "win-msvc-cuda-sm89" if IS_WIN else "cuda-sm89"
        return (preset, "sm_89 (RTX 40 Ada)", f"build/{preset}/{exe}")
    if cc >= 12.0:
        preset = "cuda-sm120"
        return (preset, "sm_120a (RTX 50 Blackwell — CUDA 13.0+)", f"build/{preset}/{exe}")
    preset = "win-msvc-cuda-native" if IS_WIN else "cuda-native"
    label = f"sm_{int(round(cc * 10))} (native)" if cc > 0 else "cuda-native"
    return (preset, label, f"build/{preset}/{exe}")


def recommended_vram_budget(model_key: str, vram_gib: float) -> str | float:
    """Choose a safe VRAM budget that never exceeds the card's actual VRAM."""
    if vram_gib <= 0:
        return "auto"
    if model_key == "inkling2":
        if vram_gib >= 15.0:
            return "auto"
        if vram_gib >= 11.0:
            return 9.0
        if vram_gib >= 9.5:
            return 7.0
        if vram_gib >= 7.0:
            return 5.0
        if vram_gib <= 4.5:
            return 2.8
        return round(max(2.0, vram_gib - 1.5), 1)
    if model_key == "minicpm5":
        if vram_gib >= 11.0:
            return "auto"
        if vram_gib <= 4.5:
            return 3.0
        return round(max(3.0, vram_gib - 1.5), 1)
    return "auto"


def check_cuda_toolkit_compat(cc: float, cuda_ver: tuple[int, int] | None) -> bool:
    """Warn clearly about Volta/CUDA 13 and Blackwell/CUDA 12 mismatches. Returns False if fatal."""
    if cuda_ver is None:
        return True
    maj, minor = cuda_ver
    if 6.95 <= cc < 7.45 and maj >= 13:
        print("\nWARNING: Tesla V100 / Volta (sm_70) detected, but nvcc is CUDA %d.%d." % (maj, minor))
        print("  CUDA 13 dropped sm_70 support! Install CUDA Toolkit 12.8 and point PATH / CUDAToolkit_ROOT at it,")
        print("  then build with:  cmake --preset cuda-sm70-volta && cmake --build --preset cuda-sm70-volta")
        print("  See docs/HARDWARE_GUIDES.md#tesla-v100-sm_70-volta for the exact CUDA 12.8 recipe.")
        return False
    if cc >= 12.0 and maj < 13:
        print("\nWARNING: RTX 50 / Blackwell (sm_120) detected, but nvcc is CUDA %d.%d." % (maj, minor))
        print("  CUDA 13.0+ is required for sm_120a (native NVFP4 Tensor Cores and stable long-context prompts).")
    return True


def build_engine(preset: str, dry_run: bool, *, targets: Iterable[str] = ("slender",)) -> bool:
    """Configure + build the CMake preset. `targets` is `slender` for the model families, and
    `slender` + `nc_pack_bank` for NemoChonk / `build-only`."""
    target_list = [str(t) for t in targets]
    cmd_cfg = ["cmake", "--preset", preset]
    cmd_bld = ["cmake", "--build", "--preset", preset, "--target", *target_list]
    print(f"\nBuilding SlenderEngine with preset '{preset}' (targets: {', '.join(target_list)}) ...")
    print("  $", format_command(cmd_cfg))
    print("  $", format_command(cmd_bld))
    if dry_run:
        return True
    if shutil.which("cmake") is None:
        print("\nError: CMake was not found on PATH.")
        if IS_WIN:
            print('Open an "x64 Native Tools Command Prompt for VS 2022" with CMake + Ninja + CUDA on PATH.')
        else:
            print("Install cmake, ninja-build, and the CUDA toolkit, then rerun setup.")
        return False
    r1 = subprocess.run(cmd_cfg, cwd=ROOT)
    if r1.returncode != 0:
        return False
    r2 = subprocess.run(cmd_bld, cwd=ROOT)
    return r2.returncode == 0


def target_binary_exists(target: str, preset: str) -> bool:
    """True when the CMake target's binary exists at `build/<preset>/<binary>[.exe]` (`slender` builds `slenderengine`)."""
    binary = "slenderengine" if target == "slender" else target
    exe = binary + (".exe" if IS_WIN else "")
    return (ROOT / "build" / preset / exe).is_file()


# ----------------------------------------------------------------------------------------------------------------
# Small text / path helpers
# ----------------------------------------------------------------------------------------------------------------

def _repo_path(path: str | Path) -> Path:
    """Resolve a user path the way the generated launchers do: relative paths are relative to the repo root."""
    p = Path(path)
    return p if p.is_absolute() else (ROOT / p)


def human_gib(num_bytes: int) -> str:
    """`1234567890` -> `'1.15 GiB'`."""
    return f"{num_bytes / (1024 ** 3):.2f} GiB"


def format_command(cmd: Iterable[str]) -> str:
    """Render an argv for printing in a copy-pasteable form for this OS."""
    tokens = [str(c) for c in cmd]
    if IS_WIN:
        return subprocess.list2cmdline(tokens)
    return shlex.join(tokens)


def _nearest_existing(path: str | Path) -> Path:
    """`path`, or its nearest existing ancestor (so disk usage works before a target directory exists)."""
    p = Path(path)
    while not p.exists() and p.parent != p:
        p = p.parent
    return p


def free_space_bytes(path: str | Path) -> int:
    """Free bytes on the drive that will hold `path` (nearest existing ancestor); 0 when it cannot be queried."""
    try:
        return int(shutil.disk_usage(_nearest_existing(path)).free)
    except OSError:
        return 0


def _progress_printer(label: str) -> Callable[[int, int], None]:
    """A default progress callback: one `\\r`-updated percent/second line per chunk, newline at the end."""

    def report(done: int, total: int) -> None:
        pct = (100.0 * done / total) if total else 100.0
        end = "\n" if done >= total else ""
        print(
            f"\r  {label}: {pct:5.1f}% ({done / (1024 ** 3):.2f} / {total / (1024 ** 3):.2f} GiB)",
            end=end,
            flush=True,
        )

    return report


# ----------------------------------------------------------------------------------------------------------------
# Pack / bank completeness checks (tiny and unit-testable; expected sizes are parameters)
# ----------------------------------------------------------------------------------------------------------------

def pack_exists(pack_dir: str | Path, marker_files: Iterable[str] = PACK_MARKER_FILES) -> bool:
    """True iff the Qwen4 / Flash-Next pack at `pack_dir` is complete.

    `tools/iq_pack.py` writes `dense.bin` first and `native_experts.txt` last (the completion marker), so both being
    regular files means the pack finished; an interrupted pack leaves at least one missing or partial.
    """
    pack = Path(pack_dir)
    return all((pack / name).is_file() for name in marker_files)


def bank_is_complete(path: str | Path, expected_bytes: int = NEMOCHONK_BANK_BYTES) -> bool:
    """True iff `path` is a regular file of exactly `expected_bytes` (the NemoChonk bank size by default)."""
    p = Path(path)
    try:
        return p.is_file() and p.stat().st_size == expected_bytes
    except OSError:
        return False


def resolve_nemochonk_bank_path(
    arg: str | None,
    *,
    default: str = DEFAULT_NEMOCHONK_BANK,
    filename: str = NEMOCHONK_BANK_NAME,
) -> str:
    """A NemoChonk bank path from `--ssd` / `--ssd2`: a directory (existing, or ending in `/` or `\\`) gets
    `nc_experts.bank` appended; anything else is used as the bank file path. An empty value returns `default`."""
    if not arg:
        return default
    p = Path(arg)
    if arg.endswith(("/", "\\")) or p.is_dir():
        return str(p / filename)
    return arg


# ----------------------------------------------------------------------------------------------------------------
# Copy helpers (dual-SSD payload + NemoChonk bank mirror) - tiny files or the real 44.625 GiB bank
# ----------------------------------------------------------------------------------------------------------------

def copy_file_with_progress(
    src: str | Path,
    dst: str | Path,
    *,
    chunk_bytes: int = STRIPE_CHUNK_BYTES,
    progress: Callable[[int, int], None] | None = None,
    check_free_space: bool = True,
    free_bytes: Callable[[Path], int] | None = None,
) -> Path:
    """Copy `src` to `dst` in `chunk_bytes` chunks, reporting `progress(done, total)` after each chunk.

    The data goes to `<dst>.part` and is renamed over `dst` with `os.replace` only after the final size equals the
    source's size, so an interrupted copy never leaves a full-size-looking partial `dst` (the engine size-checks
    stripe/mirror files).  Raises `InsufficientSpaceError` before copying when the target drive has less free space
    than the source's size.  A failure removes the `.part` file and re-raises.  Returns `dst`.
    """
    src_p, dst_p = Path(src), Path(dst)
    total = src_p.stat().st_size
    if check_free_space:
        free = (free_bytes or free_space_bytes)(_nearest_existing(dst_p.parent))
        if free < total:
            raise InsufficientSpaceError(
                f"Not enough free space to copy {src_p} -> {dst_p}: need {human_gib(total)} ({total} bytes), only "
                f"{human_gib(free)} ({free} bytes) free on the target drive. Free space on that drive or choose another path."
            )
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    part = dst_p.with_name(dst_p.name + ".part")
    done = 0
    try:
        with open(src_p, "rb") as fin, open(part, "wb") as fout:
            while True:
                chunk = fin.read(chunk_bytes)
                if not chunk:
                    break
                fout.write(chunk)
                done += len(chunk)
                if progress is not None:
                    progress(done, total)
            fout.flush()
            os.fsync(fout.fileno())
        if done != total or part.stat().st_size != total:
            raise OSError(f"copy verification failed: wrote {done} of {total} bytes to {part}")
        os.replace(part, dst_p)
    except BaseException:
        try:
            part.unlink()
        except OSError:
            pass
        raise
    return dst_p


def ensure_file_copy(
    src: str | Path,
    dst: str | Path,
    *,
    progress: Callable[[int, int], None] | None = None,
    chunk_bytes: int = STRIPE_CHUNK_BYTES,
    free_bytes: Callable[[Path], int] | None = None,
    label: str | None = None,
) -> Path:
    """Make sure `dst` is a copy of `src` with the same byte size (the engine only size-checks these files).

    A `dst` that is already a regular file of `src`'s exact size is left untouched (skipped); missing or wrong-size
    destinations are copied with `copy_file_with_progress` (free-space check, `.part` + `os.replace`, progress).
    When `progress` is None a percent progress line is printed.  Returns `dst`.
    """
    src_p, dst_p = Path(src), Path(dst)
    src_size = src_p.stat().st_size
    try:
        if dst_p.is_file() and dst_p.stat().st_size == src_size:
            return dst_p
    except OSError:
        pass
    callback = progress if progress is not None else _progress_printer(label or f"Copying {dst_p.name}")
    return copy_file_with_progress(
        src_p,
        dst_p,
        chunk_bytes=chunk_bytes,
        progress=callback,
        check_free_space=True,
        free_bytes=free_bytes,
    )


# ----------------------------------------------------------------------------------------------------------------
# Dual-SSD stripe for Qwen4 / Flash-Next (`--ssd` / `--ssd2` -> `--ssd-stripe <dir1>,<dir2>`)
# ----------------------------------------------------------------------------------------------------------------

def resolve_dual_ssd_stripe(ssd: str | None, ssd2: str | None, pack_dir: str | Path) -> str | None:
    """The engine's `--ssd-stripe` value for `--ssd` / `--ssd2`: None without `--ssd2`; else `"<dir1>,<dir2>"`
    where `<dir1>` is `--ssd` when given and the pack directory otherwise."""
    if not ssd2:
        return None
    dir1 = str(ssd) if ssd else str(pack_dir)
    dir2 = str(ssd2)
    return f"{dir1},{dir2}"


def stripe_payload_sources(pack_dir: str | Path, model_path: str | None = None) -> list[Path]:
    """The files that must exist in BOTH stripe directories for `--ssd-stripe` to actually split the layers.

    - If the pack has `experts.bin`, that one file is the payload (the engine reads `<stripe dir>/experts.bin`).
    - Otherwise the pack is native (no `experts.bin`): the engine maps the GGUF shards named by
      `native_experts.txt` from each stripe directory (basename match). Those shards live beside the model's shard 1
      (`model_path`, the `--model-path` GGUF), so this returns those shard files. A v3 line with no shard column
      means shard 1 (`model_path`); a v4 per-role column `gate,up,down` names each role's shard (empty = shard 1).

    Raises `StripePayloadMissing` with an actionable message when no payload can be located.
    """
    pack = Path(pack_dir)
    experts_bin = pack / "experts.bin"
    if experts_bin.is_file():
        return [experts_bin]

    native = pack / "native_experts.txt"
    if not native.is_file():
        raise StripePayloadMissing(
            f"no experts.bin and no native_experts.txt in the pack at {pack}: nothing to copy for the second SSD. "
            "Build the pack first (run setup without --no-pack, or `python tools/iq_pack.py --gguf <shard 1> --out "
            "<pack_dir> --compat-bf16`), then rerun with --ssd2; or drop --ssd2 to stream from the pack on one drive."
        )

    model_file = Path(model_path) if model_path else None
    base = model_file.name if model_file else ""
    model_dir = model_file.parent if model_file else None

    names: list[str] = []
    for line in native.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) >= 9:
            shard_fields = parts[8].split(",")          # v3: one shard name; v4: gate,up,down (empty = shard 1)
        elif len(parts) >= 8:
            shard_fields = [""]                          # no shard column: all in the model's shard 1
        else:
            continue
        for raw in shard_fields:
            name = raw.strip() or base
            if name and name not in names:
                names.append(name)
    if not names and base:
        names = [base]
    if not names:
        raise StripePayloadMissing(
            f"{native} does not name any GGUF shard and --model-path was not given: pass the model's shard 1 with "
            "--model-path so setup can find and copy the shard files the stripe needs."
        )
    if model_dir is None:
        raise StripePayloadMissing(
            f"the pack has no experts.bin; its experts come from the GGUF shard file(s) {', '.join(names)}, which "
            "setup cannot locate without the model path. Pass --model-path <model shard 1> (the file beside the "
            "other shards), then rerun with --ssd2; or drop --ssd2 to stream from the pack on one drive."
        )
    missing = [n for n in names if not (model_dir / n).is_file()]
    if missing:
        raise StripePayloadMissing(
            "the pack has no experts.bin and these GGUF shard(s) that native_experts.txt names are not beside the "
            f"model path: {', '.join(str(model_dir / n) for n in missing)}. Put the missing shard(s) beside "
            f"{model_file} (or pass the right --model-path / --pack-dir), then rerun with --ssd2; or drop --ssd2 to "
            "stream from the pack on one drive."
        )
    return [model_dir / n for n in names]


def ensure_stripe_payload(
    pack_dir: str | Path,
    dir1: str | Path,
    dir2: str | Path,
    *,
    model_path: str | None = None,
    progress: Callable[[int, int], None] | None = None,
    chunk_bytes: int = STRIPE_CHUNK_BYTES,
    free_bytes: Callable[[Path], int] | None = None,
) -> list[Path]:
    """Ensure `dir1` and `dir2` both hold every stripe payload file with the source's exact byte size.

    `dir1` is filled from the payload's source (the pack's `experts.bin`, or the model's GGUF shards) when it does
    not already have a same-size copy; `dir2` is filled from the verified `dir1` copy (missing or wrong-size files
    are replaced).  Copies are free-space checked, go through `.part` + `os.replace`, and report progress.
    Returns the `dir2` paths (the files the engine reads from the second stripe directory).
    """
    sources = stripe_payload_sources(pack_dir, model_path)
    d1, d2 = Path(dir1), Path(dir2)
    written: list[Path] = []
    for src in sources:
        first = ensure_file_copy(
            src,
            d1 / src.name,
            progress=progress,
            chunk_bytes=chunk_bytes,
            free_bytes=free_bytes,
            label=f"Copying {src.name} -> {dir1}",
        )
        second = ensure_file_copy(
            first,
            d2 / src.name,
            progress=progress,
            chunk_bytes=chunk_bytes,
            free_bytes=free_bytes,
            label=f"Copying {src.name} -> {dir2}",
        )
        written.append(second)
    return written


def prepare_dual_ssd_stripe(
    ssd: str | None,
    ssd2: str | None,
    pack_dir: str | Path,
    *,
    model_path: str | None = None,
    dry_run: bool = False,
    progress: Callable[[int, int], None] | None = None,
    chunk_bytes: int = STRIPE_CHUNK_BYTES,
    free_bytes: Callable[[Path], int] | None = None,
) -> str | None:
    """Copy/verify the `--ssd2` stripe payload and return the `--ssd-stripe` value (`"dir1,dir2"`), or None.

    - No `--ssd2`: returns None (single-drive runs stream from the pack; nothing to stripe).
    - No payload to copy (pack not built / shards missing): prints an actionable message naming what to copy and
      returns None, so the caller does NOT wire an `--ssd-stripe` that would silently fall back.
    - `dry_run`: prints what would be copied and returns the stripe value without copying.
    - Copy failures (`InsufficientSpaceError`, `OSError`) propagate to the caller; nothing is wired when they raise.
    Relative paths are anchored at the repo root (`ROOT`), as the generated launchers do.
    """
    stripe = resolve_dual_ssd_stripe(ssd, ssd2, pack_dir)
    if stripe is None:
        return None
    dir1, dir2 = stripe.split(",", 1)
    pack_abs = _repo_path(pack_dir)
    model_abs = str(_repo_path(model_path)) if model_path else None
    try:
        sources = stripe_payload_sources(pack_abs, model_abs)
    except StripePayloadMissing as exc:
        print(f"\nDual-SSD striping NOT enabled: {exc}")
        return None
    if dry_run:
        for src in sources:
            print(f"  [dry-run] would copy {src} -> {_repo_path(dir1) / src.name}")
            print(f"  [dry-run] would copy {src} -> {_repo_path(dir2) / src.name}")
        return stripe
    print(f"\nPreparing dual-SSD striping: {dir1} + {dir2} ({len(sources)} file(s) per drive; existing same-size files are skipped)")
    ensure_stripe_payload(
        pack_abs,
        _repo_path(dir1),
        _repo_path(dir2),
        model_path=model_abs,
        progress=progress,
        chunk_bytes=chunk_bytes,
        free_bytes=free_bytes,
    )
    print(f"Dual-SSD stripe ready: --ssd-stripe {stripe}")
    return stripe


# ----------------------------------------------------------------------------------------------------------------
# NemoChonk build / pack / copy helpers
# ----------------------------------------------------------------------------------------------------------------

def nc_pack_bank_command(
    snapshot_dir: str | Path,
    bank_path: str | Path,
    *,
    preset: str,
    force: bool = False,
) -> list[str]:
    """The `nc_pack_bank` command line: `build/<preset>/nc_pack_bank[.exe]` when built, else PATH, else that expected
    path (so the printed manual command shows where it should be)."""
    exe = "nc_pack_bank.exe" if IS_WIN else "nc_pack_bank"
    rel = Path("build") / preset / exe
    if (ROOT / rel).is_file():
        bin_path = str(rel)
    else:
        bin_path = shutil.which("nc_pack_bank") or str(rel)
    cmd = [bin_path, str(snapshot_dir), str(bank_path)]
    if force:
        cmd.append("--force")
    return cmd


# ----------------------------------------------------------------------------------------------------------------
# Engine-config -> CLI argv / server preset conversion
# ----------------------------------------------------------------------------------------------------------------

def engine_cfg_to_args(cfg: dict) -> list[str]:
    """Expand a flat engine config dict into CLI argv tokens."""
    args: list[str] = []
    for k, v in cfg.items():
        if k.startswith("//") or k.startswith("_") or v is None:
            continue
        if isinstance(v, bool):
            if v:
                args.append(f"--{k}")
        else:
            args.extend([f"--{k}", str(v)])
    return args


def engine_cfg_to_preset(cfg: dict) -> dict:
    """Convert a flat engine CLI config dict into a `server` PresetStore engine block.

    Keys with a first-class server preset key map to it (no `extra_args`); unknown keys fall back to `extra_args`
    so they still reach the engine.  Bool values map to `engine[mapped] = True` only when truthy.
    """
    key_map = {
        # --- existing mappings (kept) ---
        "model": "model",
        "native": "model",
        "pack": "pack",
        "ple-gguf": "ple",
        "mmproj": "mmproj",
        "no-mmproj": "no_mmproj",
        "draft": "draft",
        "mtp-draft-vocab": "draft_vocab",
        "spec": "spec",
        "max-context": "max_context",
        "kv": "kv",
        "kv-resident": "kv_resident",
        "batch": "batch",
        "batch-mtp": "batch_mtp",
        "resident-experts": "resident_experts",
        "expert-cache": "expert_cache",
        "gpu": "gpu",
        # --- NemoChonk / dual-SSD / new first-class server keys ---
        "ssd": "ssd",
        "ssd2": "ssd2",
        "ssd-stripe": "ssd_stripe",
        "ram-cache-gib": "ram_cache_gib",
        "ram": "ram_cache_gib",
        "host-embed": "host_embed",
        "vram-slots": "vram_slots",
        "vram-budget": "vram_budget",
        "expert-vram": "vram_budget",
        "host-cap": "host_cap",
        "reserve-mib": "reserve_mib",
        "drafter": "drafter",
        "mtp": "mtp",
        # --- DFlash2 ---
        # The server's first-class `draft` is the .pack PATH: it emits `--draft <path>`, the engine's shorthand for
        # `--draft dflash2 --draft-pack <path>` (a `--draft-pack` left in extra_args is stripped once `draft` is
        # first-class, which would drop the pack).  `draft: "dflash2"` + `draft-pack: <path>` therefore becomes
        # engine["draft"] = <path>; the post-step below keeps that order-independent.
        "draft-pack": "draft",
    }
    engine: dict = {}
    extra: list[str] = []
    for k, v in cfg.items():
        if k.startswith("//") or k.startswith("_") or v is None:
            continue
        mapped = key_map.get(k)
        if mapped:
            if isinstance(v, bool):
                if v:
                    engine[mapped] = True
            else:
                engine[mapped] = v
        elif isinstance(v, bool):
            if v:
                extra.append(f"--{k}")
        else:
            extra.extend([f"--{k}", str(v)])
    draft_pack = cfg.get("draft-pack")
    if draft_pack and not isinstance(draft_pack, bool):
        engine["draft"] = draft_pack
    if extra:
        engine["extra_args"] = extra
    return engine


def _quote_launcher_arg(token: str) -> str:
    """Quote a launcher argument for cmd/POSIX sh when it contains whitespace or shell metacharacters. Tokens that
    are already double-quoted are left exactly as given."""
    if not token:
        return '""'
    if len(token) >= 2 and token[0] == '"' and token[-1] == '"':
        return token
    if any(ch in token for ch in ' \t&|<>^()'):
        return '"' + token + '"'
    return token


def write_configs_and_launchers(
    slug: str,
    title: str,
    arch: str,
    model_name: str,
    engine_cfg: dict,
    tokenizer_dir: str,
    bin_rel: str,
    port: int,
    dry_run: bool,
    *,
    out_dir: Path | None = None,
    cli_extra_args: list[str] | None = None,
    web_extra_args: list[str] | None = None,
    config_drop_keys: Iterable[str] | None = None,
) -> tuple[Path, Path, Path, Path]:
    """Write engine CLI config/launcher AND `python -m server` preset/Web UI launcher.

    Names are unchanged: `config-<slug>.json`, `server-<slug>.json`, `run-<slug>-cli.bat|.sh`,
    `run-<slug>-web.bat|.sh`; Windows launchers are CRLF `.bat`, Linux ones LF `.sh` with chmod 755.

    - `out_dir`: where to write (default `ROOT`, the repo root; tests pass `tmp_path`).
    - `cli_extra_args` / `web_extra_args`: tokens appended verbatim to the CLI / Web launcher command line, before
      `%*` / `"$@"` - e.g. NemoChonk's `--ssd <bank> [--ssd2 <bank2>]`, which the engine's `--config` allowlist
      does not take. Tokens containing whitespace/metacharacters are quoted unless already double-quoted.
    - `config_drop_keys`: keys removed from the flat `config-<slug>.json` only (e.g. NemoChonk's `ssd`/`ssd2`/
      `ram-cache-gib`/`vram-slots`...); the server preset still receives them via `engine_cfg_to_preset`.
    - `dry_run`: print the configs and launcher text and write nothing.

    Returns `(cli_cfg_path, srv_cfg_path, cli_launcher, web_launcher)`.
    """
    out = Path(out_dir) if out_dir is not None else ROOT
    cli_cfg_path = out / f"config-{slug}.json"
    srv_cfg_path = out / f"server-{slug}.json"
    cli_launcher = out / (f"run-{slug}-cli.bat" if IS_WIN else f"run-{slug}-cli.sh")
    web_launcher = out / (f"run-{slug}-web.bat" if IS_WIN else f"run-{slug}-web.sh")

    drop = set(config_drop_keys or ())
    raw_cfg = {k: v for k, v in engine_cfg.items() if k != "serve"}
    # Engine CLI config (do not force --serve so CLI benchmarks & --tokens work directly).  Keys the engine's
    # `--config` allowlist refuses (`config_drop_keys`) are kept out; they are passed as real CLI args instead.
    cli_cfg = {k: v for k, v in raw_cfg.items() if k not in drop}

    # `python -m server` PresetStore file (spawns `slenderengine --serve` internally and serves web/ + APIs)
    srv_cfg = {
        "version": 1,
        "presets": [
            {
                "id": slug,
                "name": title,
                "description": f"{model_name} ({arch})",
                "engine": engine_cfg_to_preset(raw_cfg),
                "sampling": {},
                "system_prompt": "",
            }
        ],
    }
    bin_dir = str(Path(bin_rel).parent).replace("\\", "/")
    cli_extra = "".join(" " + _quote_launcher_arg(str(a)) for a in (cli_extra_args or []))
    web_extra = "".join(" " + _quote_launcher_arg(str(a)) for a in (web_extra_args or []))

    if IS_WIN:
        bin_win = bin_rel.replace("/", "\\")
        bin_dir_win = bin_dir.replace("/", "\\")
        cli_text = (
            "@echo off\r\n"
            f"rem Direct SlenderEngine CLI / benchmark launcher ({title})\r\n"
            "setlocal\r\n"
            f"title SlenderEngine CLI - {title}\r\n"
            'cd /d "%~dp0"\r\n'
            f'"{bin_win}" --config "{cli_cfg_path.name}"{cli_extra} %*\r\n'
            "if errorlevel 1 pause\r\n"
        )
        web_text = (
            "@echo off\r\n"
            f"rem Launch SlenderEngine Web UI & OpenAI/Anthropic/Codex API ({title}) at http://127.0.0.1:{port}\r\n"
            "setlocal\r\n"
            f"title SlenderEngine Web UI - {title}\r\n"
            'cd /d "%~dp0"\r\n'
            f"echo Starting Web UI and API server at http://127.0.0.1:{port} ...\r\n"
            f'python -m server --presets-file "{srv_cfg_path.name}" --preset "{slug}" --bin-dir "{bin_dir_win}"{web_extra} --port {port} %*\r\n'
            "if errorlevel 1 pause\r\n"
        )
    else:
        cli_text = (
            "#!/usr/bin/env sh\n"
            f"# Direct SlenderEngine CLI / benchmark launcher ({title})\n"
            'cd "$(dirname "$0")" || exit 1\n'
            f'exec "./{bin_rel}" --config "{cli_cfg_path.name}"{cli_extra} "$@"\n'
        )
        web_text = (
            "#!/usr/bin/env sh\n"
            f"# Launch SlenderEngine Web UI & OpenAI/Anthropic/Codex API ({title}) at http://127.0.0.1:{port}\n"
            'cd "$(dirname "$0")" || exit 1\n'
            f'echo "Starting Web UI and API server at http://127.0.0.1:{port} ..."\n'
            f'exec python3 -m server --presets-file "{srv_cfg_path.name}" --preset "{slug}" --bin-dir "{bin_dir}"{web_extra} --port {port} "$@"\n'
        )

    print(f"\nWriting {cli_cfg_path.name}, {srv_cfg_path.name}, {cli_launcher.name}, and {web_launcher.name} ...")
    if dry_run:
        print("  [engine config]", json.dumps(cli_cfg, indent=2))
        print("  [server config]", json.dumps(srv_cfg, indent=2))
        print(f"  [dry-run] would write {cli_cfg_path.name}, {srv_cfg_path.name}, {cli_launcher.name}, {web_launcher.name} in {out}")
        for label, text in ((cli_launcher.name, cli_text), (web_launcher.name, web_text)):
            print(f"  [{label}]")
            for line in text.replace("\r\n", "\n").rstrip("\n").split("\n"):
                print("    " + line)
        return cli_cfg_path, srv_cfg_path, cli_launcher, web_launcher

    out.mkdir(parents=True, exist_ok=True)
    cli_cfg_path.write_text(json.dumps(cli_cfg, indent=2) + "\n", encoding="utf-8")
    srv_cfg_path.write_text(json.dumps(srv_cfg, indent=2) + "\n", encoding="utf-8")
    # Launchers are written as bytes so the Windows .bat files are exactly CRLF (and Linux .sh exactly LF) on every
    # host, with no text-mode newline translation.
    cli_launcher.write_bytes(cli_text.encode("utf-8"))
    web_launcher.write_bytes(web_text.encode("utf-8"))
    if not IS_WIN:
        cli_launcher.chmod(0o755)
        web_launcher.chmod(0o755)
    return cli_cfg_path, srv_cfg_path, cli_launcher, web_launcher


# ----------------------------------------------------------------------------------------------------------------
# Packing steps (commands are separate builders so `--no-pack` prints the exact manual command)
# ----------------------------------------------------------------------------------------------------------------

def iq_pack_command(
    gguf_path: str,
    pack_dir: str,
    cold_gguf: str | None = None,
    hot_profile: str = "data/expert-profile-qwen4-40x256.bin",
    hot_frac: float = 0.40,
) -> list[str]:
    """The `tools/iq_pack.py` command for Qwen4 / Flash-Next (`--compat-bf16`; optional cold mixed-quant options)."""
    cmd = [sys.executable, str(ROOT / "tools" / "iq_pack.py"), "--gguf", gguf_path, "--out", pack_dir, "--compat-bf16"]
    if cold_gguf:
        cmd.extend(["--cold-gguf", cold_gguf, "--hot-profile", hot_profile, "--hot-frac", str(hot_frac)])
    return cmd


def dflash2_pack_command(src_path: str, out_pack: str, cfg_path: str | None = None) -> list[str]:
    """The `tools/dflash2_pack.py` command for the optional DFlash2 Q4_0 drafter."""
    cmd = [sys.executable, str(ROOT / "tools" / "dflash2_pack.py"), src_path, out_pack, "--q4_0", "--q4_0-selector"]
    if cfg_path:
        cmd.extend(["--config", cfg_path])
    return cmd


def run_pack_command(cmd: list[str], header: str, dry_run: bool) -> bool:
    """Print a pack command (and its header) and run it from the repo root. In a dry run, only prints. Returns
    True on success (or dry run)."""
    print(header)
    print("  $", format_command(cmd))
    if dry_run:
        return True
    return subprocess.run(cmd, cwd=ROOT).returncode == 0


def ensure_iq_pack(
    model_label: str,
    mpath: str,
    pack_dir: str,
    *,
    cold_gguf: str | None,
    hot_profile: str,
    hot_frac: float,
    no_pack: bool,
    dry_run: bool,
) -> int:
    """Make sure the `tools/iq_pack.py` pack at `pack_dir` exists (or print exactly how to build it).

    Returns 0 when the pack is present, when `--no-pack`/`--dry-run` handled it, or when the GGUF is not downloaded
    yet (a clear manual command is printed); returns 1 when the pack was needed and `iq_pack` failed.
    """
    cmd = iq_pack_command(mpath, pack_dir, cold_gguf, hot_profile, hot_frac)
    pack_present = pack_exists(_repo_path(pack_dir))
    if no_pack:
        state = "already complete" if pack_present else "not built yet"
        print(f"\nPacking skipped (--no-pack); the pack at {pack_dir} is {state}. To build/refresh it manually:")
        print("  $", format_command(cmd))
        return 0
    if pack_present:
        print(f"\nPack already complete: {pack_dir} (native_experts.txt + dense.bin) - skipping iq_pack.")
        return 0
    if dry_run or _repo_path(mpath).exists():
        ok = run_pack_command(cmd, f"\nPacking {model_label} native metadata/experts (iq_pack):", dry_run)
        if not ok:
            print(
                "\nError: tools/iq_pack.py failed; the pack was not built. Fix the error above and rerun setup "
                "(or pass --no-pack to generate the launchers for the planned layout)."
            )
            return 1
        if not dry_run and not pack_exists(_repo_path(pack_dir)):
            print(
                f"\nError: iq_pack.py finished but {pack_dir} has no native_experts.txt/dense.bin; the pack is incomplete. "
                "Fix the error above and rerun setup."
            )
            return 1
        return 0
    print(f"\nNote: {mpath} does not exist yet, so the pack was not built. After downloading the model, build the pack with:")
    print("  $", format_command(cmd))
    return 0


def prepare_dflash2(args: argparse.Namespace, interactive: bool, pack_dir: str) -> str | None:
    """Resolve the optional DFlash2 drafter for Qwen4 / Flash-Next and return the `.pack` path to wire, or None.

    `--dflash2-pack` (existing pack) and `--dflash2-src` (source to pack) are used when given; the interactive
    wizard asks for either when neither is passed.  A source is packed with `tools/dflash2_pack.py` to
    `<pack_dir>/dflash2-q4_0.pack`; `--no-pack` prints the exact manual command and still wires that target path;
    a failed pack warns and continues without DFlash2.
    """
    df2_pack = args.dflash2_pack
    df2_src = args.dflash2_src
    if not df2_pack and not df2_src and interactive:
        ans = prompt_optional(
            "Optional DFlash2 drafter safetensors dir/file or existing .pack (recommended for 4 GB VRAM)",
            None,
            interactive,
        )
        if ans and ans.endswith(".pack"):
            df2_pack = ans
        else:
            df2_src = ans
    if not df2_src or df2_pack:
        return df2_pack
    out_pack = str(Path(pack_dir) / "dflash2-q4_0.pack")
    cmd = dflash2_pack_command(df2_src, out_pack, args.dflash2_config)
    if args.no_pack:
        print("\nPacking the DFlash2 Q4_0 drafter skipped (--no-pack). To pack it manually, run:")
        print("  $", format_command(cmd))
        return out_pack
    if not run_pack_command(cmd, "\nPacking DFlash2 Q4_0 drafter (~380 MiB VRAM):", args.dry_run):
        print("Warning: DFlash2 packing failed; continuing without DFlash2.")
        return None
    return out_pack


def setup_dual_ssd_for_packed(
    args: argparse.Namespace,
    interactive: bool,
    pack_dir: str,
    mpath: str,
) -> tuple[str | None, bool]:
    """Prompt for/validate `--ssd` / `--ssd2` on Qwen4 / Flash-Next and prepare the stripe.

    Returns `(ssd_stripe, hard_error)`:
      - no `--ssd2` -> `(None, False)` (with a short note when `--ssd` was given alone);
      - payload missing -> `(None, False)`: `prepare_dual_ssd_stripe` prints what to copy and nothing is wired, so
        the engine cannot silently fall back to one drive;
      - copies done (or planned under `--dry-run`) -> `("dir1,dir2", False)`;
      - copy failure (free space / I/O) -> `(None, True)`.
    """
    ssd2 = args.ssd2
    if not ssd2 and interactive:
        ssd2 = prompt_optional(
            "Optional second SSD directory for dual-drive striping (the matching experts.bin / GGUF shards are copied there)",
            None,
            interactive,
        )
    if not ssd2:
        if args.ssd:
            print(
                "\nNote: --ssd without --ssd2: a single-drive Qwen4 / Flash-Next run streams experts from the pack "
                "(no stripe). Pass --ssd2 <dir2> to enable dual-drive striping (--ssd-stripe <dir1>,<dir2>)."
            )
        return None, False
    try:
        stripe = prepare_dual_ssd_stripe(args.ssd, ssd2, pack_dir, model_path=mpath, dry_run=args.dry_run)
    except (InsufficientSpaceError, OSError) as exc:
        print(f"\nERROR: dual-SSD striping NOT enabled: {exc}")
        print("  The launchers will keep the single-drive config; free space / fix the copy and rerun with --ssd2.")
        return None, True
    if stripe is None:
        return None, False
    return stripe, False


# ----------------------------------------------------------------------------------------------------------------
# Interactive prompts
# ----------------------------------------------------------------------------------------------------------------

def stdin_is_interactive() -> bool:
    """True only when stdin is a real terminal that can answer prompts.

    On Windows the NUL device (`subprocess.DEVNULL`, `> NUL`) is a character device, so `sys.stdin.isatty()` returns
    True for it even though reading raises EOF; require a console handle there as well.  (The prompt helpers below
    also treat EOF as "use the default", so no code path can hang or crash on a closed stdin.)
    """
    try:
        if not sys.stdin.isatty():
            return False
    except (AttributeError, ValueError, OSError):
        return False
    if IS_WIN:
        try:
            import ctypes
            from ctypes import wintypes

            import msvcrt

            handle = msvcrt.get_osfhandle(sys.stdin.fileno())
            mode = wintypes.DWORD()
            if not ctypes.windll.kernel32.GetConsoleMode(wintypes.HANDLE(handle), ctypes.byref(mode)):
                return False
        except Exception:
            return False
    return True


def ask_line(prompt: str) -> str | None:
    """Read one line of input; None when stdin is closed/unreadable (EOF), so callers fall back to their default."""
    try:
        return input(prompt)
    except (EOFError, OSError):
        return None


def prompt_model_path(default_path: str, label: str, provided: str | None, interactive: bool) -> str:
    if provided:
        return provided
    if not interactive:
        return default_path
    ans = ask_line(f"Path to {label} [{default_path}]: ")
    if ans is None:
        return default_path
    return ans.strip().strip('"') or default_path


def prompt_optional(label: str, provided: str | None, interactive: bool) -> str | None:
    if provided:
        return provided
    if not interactive:
        return None
    ans = ask_line(f"{label} (Enter to skip): ")
    if ans is None:
        return None
    return ans.strip().strip('"') or None


# ----------------------------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "SlenderEngine interactive setup: build, pack, optional dual-SSD setup, and launchers for Qwen4-35B-A3B, "
            "Inkling-2-Mini, MiniCPM5, Gemma 4, Qwen3.8-Flash-Next and NemoChonk-Nano-95B-A7B."
        )
    )
    ap.add_argument("--model", choices=MODEL_CHOICES, help="Model family to set up (omit for the interactive menu)")
    ap.add_argument(
        "--model-path",
        help=(
            "GGUF shard 1 (Qwen4 / Flash-Next), GGUF or native checkpoint folder (Inkling-2 / MiniCPM5 / Gemma 4), "
            "or NemoChonk snapshot directory (params.json + .safetensors shards)"
        ),
    )
    ap.add_argument("--pack-dir", help="Qwen4 / Flash-Next pack directory (built by tools/iq_pack.py; Flash-Next default: pack/full)")
    ap.add_argument(
        "--ssd",
        help=(
            "Qwen4 / Flash-Next: first expert directory for dual-SSD striping (default: the pack directory). "
            "NemoChonk: primary expert bank path (default: models/nc_experts.bank; an existing directory or a path "
            "ending in / gets nc_experts.bank appended)"
        ),
    )
    ap.add_argument(
        "--ssd2",
        help=(
            "Qwen4 / Flash-Next: second expert directory; enables dual-SSD striping (--ssd-stripe dir1,dir2) and copies "
            "the matching experts.bin / GGUF shards there. NemoChonk: optional second-SSD mirror bank path (same "
            "directory rule); a full copy of the bank is made there and --ssd2 is wired into the launchers"
        ),
    )
    ap.add_argument("--cold-gguf", help="Optional cold GGUF (e.g. GSQ-RCO IQ2_S) for Qwen4 mixed per-expert quant")
    ap.add_argument(
        "--hot-profile",
        default="data/expert-profile-qwen4-40x256.bin",
        help="STRP v1 expert profile for --cold-gguf (default: data/expert-profile-qwen4-40x256.bin)",
    )
    ap.add_argument("--hot-frac", type=float, default=0.40, help="Hot expert fraction for --cold-gguf (default: 0.40)")
    ap.add_argument("--ple-gguf", help="Optional separate Unsloth engram/PLE .gguf_file for Qwen4-35B-A3B")
    ap.add_argument("--mtp-path", help="Optional MTP drafter GGUF path (e.g. Gemma 4 Assistant Q8_0 MTP)")
    ap.add_argument("--dflash2-src", help="Optional DFlash2 drafter safetensors file/dir to pack via tools/dflash2_pack.py (Qwen4 / Flash-Next)")
    ap.add_argument("--dflash2-config", help="Optional config.json path for tools/dflash2_pack.py --config")
    ap.add_argument("--dflash2-pack", help="Existing DFlash2 .pack file to wire into the Qwen4 / Flash-Next config")
    ap.add_argument("--mmproj", help="Optional vision projector mmproj GGUF path (Qwen4 / Gemma 4)")
    ap.add_argument("--gpu", help="Comma-separated GPU IDs (e.g. '0', '0,1', '0,1,2,3')")
    ap.add_argument("--port", type=int, default=DEFAULT_WEB_PORT, help=f"Web UI / OpenAI API port (default: {DEFAULT_WEB_PORT})")
    ap.add_argument(
        "--no-build",
        action="store_true",
        help="Skip building: slenderengine (slender), and nc_pack_bank for NemoChonk / build-only",
    )
    ap.add_argument(
        "--pack",
        action="store_true",
        help=(
            "Opt in to the full Qwen4 / Flash-Next expert pack (iq_pack) for SSD streaming; implied by --ssd/--ssd2 "
            "and DFlash2.  Direct GGUF load is the default when the model fits in VRAM+RAM."
        ),
    )
    ap.add_argument(
        "--no-pack",
        action="store_true",
        help=(
            "Skip automatic packing (iq_pack / dflash2_pack for Qwen4 & Flash-Next; nc_pack_bank and the second-SSD "
            "mirror copy for NemoChonk) and print the exact manual commands instead"
        ),
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the planned commands, configs and launcher text without building, packing, copying or writing files",
    )
    ap.add_argument("--tui", action="store_true", help="Launch the full-screen Textual wizard (falls back to --plain)")
    ap.add_argument("--plain", action="store_true", help="Force the numbered-prompt fallback (no Textual TUI)")
    ap.add_argument("--check", action="store_true", help="Print GPU/VRAM/RAM/disk/build and the five-model fit readout, then exit")
    ap.add_argument("--no-install", action="store_true", help="Never offer to install missing tools (confirm-first only)")
    return ap


def run_check(args: argparse.Namespace) -> int:
    """Print hardware, build status and the five-family fit readout without writing anything."""
    if core_probe is None or core_estimator is None or core_scanner is None:
        print("setup_core is not available next to tools/slender_setup.py; cannot run --check.")
        return 1
    pr = core_probe.collect_probe(ROOT)
    gpus = pr.get("gpus") or []
    gpu = gpus[0] if gpus else None
    vram_gib = float(gpu.get("vram_gib", 0) or 0) if gpu else 0.0
    free_vram_gib = float(gpu.get("free_gib", 0) or 0) if gpu else 0.0
    ram = pr.get("ram", {})
    ram_gib = float(ram.get("total_gib", 0) or 0)
    avail_ram_gib = float(ram.get("available_gib", 0) or 0)
    print("=" * 68)
    print("  SlenderEngine check")
    print("=" * 68)
    if gpu:
        print(f"  GPU:     {gpu.get('name')}  {vram_gib:.1f} GiB VRAM ({free_vram_gib:.1f} GiB free), "
              f"sm_{int(round(float(gpu.get('compute_cap', 0)) * 10))}")
    else:
        print("  GPU:     none detected (nvidia-smi / rocm-smi did not answer)")
    print(f"  RAM:     {ram_gib:.1f} GiB total, {avail_ram_gib:.1f} GiB available")
    free_disk = core_storage.free_space_bytes(ROOT / "models") if core_storage else 0
    print(f"  Disk:    {human_gib(free_disk)} free under {ROOT / 'models'}")
    print(f"  OS:      {pr.get('os')} {pr.get('release')} ({pr.get('machine')})")
    print("")
    print("Built engine:")
    build_root = os.environ.get("SLENDER_BUILD_DIR")
    build_dirs: list[Path] = []
    if build_root:
        build_dirs = [Path(build_root)]
    else:
        if (ROOT / "build").is_dir():
            build_dirs = sorted(p for p in (ROOT / "build").iterdir() if p.is_dir())
    shown = 0
    for bdir in build_dirs:
        exe = core_builder.target_path(bdir, "slender") if core_builder else None
        info = core_builder.read_build_info(bdir) if core_builder else {}
        if exe is None and not info:
            continue
        stale = core_builder.stale_build(ROOT, bdir) if core_builder else {}
        print(f"  {bdir}: {'engine ' + exe.name if exe else 'no engine binary'}"
              f"{' | git ' + str(info.get('git_head', ''))[:12] if info else ''}"
              f"{' | STALE (repo HEAD ' + str(stale.get('repo_head', ''))[:12] + ')' if stale.get('stale') else ''}")
        shown += 1
    if not shown:
        print("  No build/<preset>/ engine found and no SLENDER_BUILD_DIR with one. The wizard will build one.")
    print("")
    print("Detected models:")
    models = core_scanner.scan_models(repo_root=ROOT)
    if models:
        for m in models:
            status = "OK" if m.get("complete", True) else "INCOMPLETE: " + "; ".join(m.get("problems") or [])
            print(f"  {m.get('name')}  [{m.get('setup_key') or m.get('family')}]  {status}  {m.get('path')}")
    else:
        print("  None in ./models or the Hugging Face cache.")
    print("")
    print("Five-family fit readout (today, at each family's default context):")
    # Prefer one detected model per family; if none is on disk use documented fallbacks.
    chosen: dict[str, dict] = {}
    for m in models:
        fam = core_estimator.FAMILY_ALIASES.get(str(m.get("family", "")).lower(), str(m.get("family", "")).lower())
        if fam in core_estimator.FAMILY_CARDS and fam not in chosen:
            chosen[fam] = m
    estimates: list[dict] = []
    for fam in ("qwen4exp", "nemochonk", "inkling2", "minicpm5_moe", "gemma4"):
        model = chosen.get(fam)
        ctx = int(core_estimator.DEFAULT_CONTEXT.get(fam, 4096))
        try:
            est = core_estimator.estimate_model(
                (model or {}).get("path"),
                family=fam,
                ctx=ctx,
                vram_gib=vram_gib,
                free_vram_gib=free_vram_gib,
                ram_gib=ram_gib,
                available_ram_gib=avail_ram_gib,
                sparse_kv=True,
            )
            estimates.append(est)
        except Exception as exc:
            print(f"  {core_estimator.FAMILY_TITLES.get(fam, fam)}: estimate unavailable ({exc})")
    for line in core_estimator.plain_fit_readout(estimates):
        print("  " + line)
    warnings = list(pr.get("warnings") or [])
    if gpu and core_toolchain is not None:
        # A cheap CUDA-vs-Blackwell check from the toolkit on PATH.
        try:
            tc = core_toolchain.detect_toolchain(ROOT)
            warnings.extend(tc.get("warnings") or [])
        except Exception:
            pass
    if warnings:
        print("")
        print("Notes:")
        for w in warnings[:8]:
            print("  - " + w)
    print("")
    print("Use START.bat (Windows) or ./start.sh (Linux/macOS), or the manual commands in README.md.")
    return 0


def run_tui_if_requested(args: argparse.Namespace) -> int | None:
    """Launch the Textual wizard.  Returns None when the caller should use --plain."""
    if args.plain or not args.tui:
        return None
    try:
        import slender_tui  # noqa: PLC0415 (optional UI dependency)
    except Exception as exc:
        print(f"\nTextual wizard unavailable ({exc}); using the numbered-prompt fallback.")
        return None
    interactive = stdin_is_interactive()
    if not interactive:
        print("\nNo interactive terminal detected; using the non-interactive --plain flow.")
        return None
    rc = slender_tui.run(repo_root=ROOT, args=args)
    if rc == 2:
        print("\nTextual is not installed (tools/requirements-setup.txt); using the numbered-prompt fallback.")
        return None
    if rc == 3:
        print("\nTerminal is smaller than 80x24 or lacks a VT100-capable console; using the numbered-prompt fallback.")
        return None
    return rc


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.check:
        return run_check(args)
    tui_rc = run_tui_if_requested(args)
    if tui_rc is not None:
        return tui_rc

    vendor, gpu_name, vram_gib, cc, gpu_count = detect_gpus()
    cuda_ver = detect_cuda_version() if vendor == "nvidia" else None
    ram_gib = detect_ram_gib()
    preset, arch_label, bin_rel = pick_preset(cc)
    low_vram = (0.0 < vram_gib <= 4.5)
    low_ram = (0.0 < ram_gib <= 20.0)
    # The wizard prompts only on a real terminal: piped/captured/NUL stdin is non-interactive and uses the defaults
    # (or the flags given), so scripts and tests never hang.
    interactive = stdin_is_interactive()

    print("=" * 68)
    print("  SlenderEngine Setup")
    print("=" * 68)
    print(f"  OS:     {platform.system()} ({platform.machine()})")
    gpu_prefix = f"{gpu_count}x " if gpu_count > 1 else ""
    gpu_suffix = f" ({vram_gib} GiB, sm_{int(round(cc * 10))})" if vram_gib else ""
    print(f"  GPU:    {gpu_prefix}{gpu_name}{gpu_suffix}")
    if cuda_ver:
        print(f"  CUDA:   {cuda_ver[0]}.{cuda_ver[1]}")
    if ram_gib:
        print(f"  RAM:    {ram_gib} GiB")
    if vendor == "amd":
        print("  Build:  AMD ROCm / HIP (see docs/AMD_HIP.md — build with -DSLENDER_ENABLE_HIP=ON)")
    else:
        print(f"  Build:  {preset} [{arch_label}]")
    if low_vram:
        print("  Tier:   4 GB Low-VRAM profile (auto low_vram_profile + lazy 262K KV enabled)")
    print("=" * 68)

    if vendor == "amd" and not args.no_build and not args.dry_run:
        print("\nAMD GPU detected. CUDA presets do not apply; build with:")
        print("  cmake -S . -B build/hip -G Ninja -DCMAKE_BUILD_TYPE=Release -DSLENDER_ENABLE_HIP=ON")
        print("  cmake --build build/hip --target slender")
        print("Re-run slender_setup.py with --no-build after building to generate configs/launchers.")
        return 0

    cuda_ok = check_cuda_toolkit_compat(cc, cuda_ver)

    choice = args.model
    if not choice:
        if not interactive:
            print(
                "\nNo --model given and stdin is not interactive. Pass --model with one of: "
                + ", ".join(MODEL_CHOICES)
            )
            return 2
        print("\nChoose what to set up:\n")
        if low_vram:
            print("  1) Qwen4-35B-A3B       (4 GB/16 GB: GSQ-RCO IQ2_S or 40/60 Mixed + DFlash2 Q4_0, lazy 262K KV)")
            print("  3) MiniCPM5-15B-A2.5B  (4 GB/16 GB: Q4_K_M / IQ4_XS + 25 GGML quants + DSpark)")
        else:
            print("  1) Qwen4-35B-A3B       (up to 1M context · in-process vision · MTP / DFlash2 · 4 GB–4× GPU)")
            print("  3) MiniCPM5-15B-A2.5B  (25 GGML quants incl. Pure Q8_0 / Q4_K_M · DSpark · 4–16 GB GPU)")
        print("  2) Inkling-2-Mini      (Native NVFP4 + 24 GGUF quants · DSpark · 262K PagedSparseKV)")
        print("  4) Gemma 4 26B-A4B     (64K–256K context · Q8_0 MTP · in-process vision · 12 GB+ GPU)")
        print("  5) Qwen3.8-Flash-Next  (SSD-streamed IQ3_S · MTP / DFlash2 · 12 GB+ GPU, 32 GB RAM)")
        print("  6) NemoChonk-Nano-95B-A7B  (95B A7B · SSD-streamed 44.6 GiB expert bank · 12 GB+ GPU, 32 GB RAM · dual-SSD)")
        print("  7) Build SlenderEngine + nc_pack_bank binaries only\n")
        pick_ans = ask_line("Enter 1-7 [1]: ")
        pick = (pick_ans or "").strip() or "1"
        mapping = {
            "1": "qwen4",
            "2": "inkling2",
            "3": "minicpm5",
            "4": "gemma4",
            "5": "flashnext",
            "6": "nemochonk",
            "7": "build-only",
        }
        choice = mapping.get(pick)
        if not choice:
            print(f"Invalid choice: {pick}")
            return 2

    # NemoChonk needs the bank packer too; build-only builds both binaries.
    build_targets = ["slender", "nc_pack_bank"] if choice in ("nemochonk", "build-only") else ["slender"]
    if choice == "build-only":
        if not cuda_ok and not args.dry_run:
            return 1
        return 0 if build_engine(preset, args.dry_run, targets=build_targets) else 1

    missing_targets = [t for t in build_targets if not target_binary_exists(t, preset)]
    if not args.no_build and missing_targets:
        if not cuda_ok and not args.dry_run:
            return 1
        if not build_engine(preset, args.dry_run, targets=missing_targets):
            return 1

    if choice in ("inkling2", "minicpm5", "gemma4") and (args.ssd or args.ssd2):
        labels = {"inkling2": "Inkling-2-Mini", "minicpm5": "MiniCPM5-15B-A2.5B", "gemma4": "Gemma 4 26B-A4B"}
        print(f"\nNote: --ssd/--ssd2 do not apply to {labels[choice]}: it runs directly from its GGUF / native checkpoint; ignored.")

    had_error = False
    tokenizer_hint = ""
    tok_dir = ""
    final_notes: list[str] = []
    cli_l: Path
    web_l: Path

    if choice == "qwen4":
        default_gguf = (
            "models/Qwen4-35B-A3B-IQ2_S-00001-of-00002.gguf"
            if low_vram
            else "models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
        )
        mpath = prompt_model_path(default_gguf, "Qwen4-35B-A3B GGUF (shard 1)", args.model_path, interactive)
        default_pack = "pack/qwen4-4gb-mixed" if args.cold_gguf else ("pack/qwen4-iq2s" if low_vram else "pack/qwen4-ud-q4km")
        # Direct GGUF load is the default.  The full disk pack is opt-in: --pack, --pack-dir,
        # --ssd/--ssd2 (SSD offload), --cold-gguf, or a DFlash2 source/pack all opt in.
        explicit_pack = bool(args.pack or args.pack_dir is not None or args.cold_gguf)
        want_pack = bool(args.ssd or args.ssd2 or args.dflash2_src or args.dflash2_pack or explicit_pack)
        if want_pack:
            pack_dir = prompt_model_path(default_pack, "Qwen4 pack output directory", args.pack_dir, interactive)
        else:
            pack_dir = args.pack_dir or default_pack
            print(
                "\nDirect load (no pack): Qwen4 runs from the GGUF. Pass --ssd / --ssd2 (SSD offload), "
                "--pack, --pack-dir, or a DFlash2 source to opt in to the full qwen4 pack."
            )
        cold_gguf = args.cold_gguf
        if want_pack and low_vram and not cold_gguf and interactive:
            cold_gguf = prompt_optional(
                "Optional cold IQ2_S GGUF for 40% Hot Q4_K_M + 60% Cold IQ2_S mixed pack",
                None,
                interactive,
            )
        ple_path = prompt_optional(
            "Separate Unsloth engram/PLE .gguf_file (sets --ple-gguf)",
            args.ple_gguf,
            interactive,
        )
        if want_pack:
            rc = ensure_iq_pack(
                "Qwen4",
                mpath,
                pack_dir,
                cold_gguf=cold_gguf,
                hot_profile=args.hot_profile,
                hot_frac=args.hot_frac,
                no_pack=args.no_pack,
                dry_run=args.dry_run,
            )
            if rc != 0:
                return rc
            df2_pack = prepare_dflash2(args, interactive, pack_dir)
            stripe, ssd_err = setup_dual_ssd_for_packed(args, interactive, pack_dir, mpath)
            had_error = had_error or ssd_err
        else:
            df2_pack = None
            stripe, ssd_err = None, False

        gpu_arg = args.gpu
        if not gpu_arg and gpu_count >= 2 and interactive:
            default_gpus = ",".join(str(i) for i in range(min(gpu_count, 4)))
            ans = ask_line(f"Detected {gpu_count} GPUs. GPU IDs to use [{default_gpus} or 0 for single GPU]: ")
            gpu_arg = (ans or "").strip() or default_gpus
        gpu_arg = gpu_arg or "0"
        multi_gpu = "," in gpu_arg

        if multi_gpu:
            ctx, kv_res = (262144 if len(gpu_arg.split(",")) >= 4 else 131072), 0
        elif low_vram:
            ctx, kv_res = 262144, 4096   # lazy 16K-chunked host KV + auto low_vram_profile
        elif vram_gib > 0 and vram_gib < 11.0:
            ctx, kv_res = 131072, 20480
        elif vram_gib >= 15.0 or vram_gib == 0:
            ctx, kv_res = 262144, 0
        else:
            ctx, kv_res = 131072, 32768

        cfg: dict = {
            "native": mpath,
            "expert-cache": "auto",
            "expert-profile": "data/expert-profile-qwen4-40x256.bin",
            "resident-experts": True,
            "ram-keep-gib": 3 if low_ram else 4,
            "ple-io": "direct",
            "max-context": ctx,
            "kv": "int8",
            "prefill": "256" if low_vram else "auto",
            "gpu": gpu_arg,
        }
        if df2_pack:
            cfg["draft"] = "dflash2"
            cfg["draft-pack"] = df2_pack
            cfg["draft-fallback"] = "none"
            cfg["spec"] = 4 if low_vram else 6
            cfg["draft-conf"] = 0.5
        elif not low_vram:
            cfg["mtp"] = mpath
            cfg["mtp-q4"] = "head"
            cfg["mtp-draft-vocab"] = "en"
            cfg["spec"] = 4
            cfg["spec-min-p"] = 0.5
        if ple_path:
            cfg["ple-gguf"] = ple_path
        if args.mmproj:
            cfg["mmproj"] = args.mmproj
        elif not low_vram:
            cfg["vision"] = True
        if multi_gpu:
            cfg["layer-split"] = "auto"
            cfg["gdn-state"] = "auto"
        if kv_res > 0:
            cfg["kv-resident"] = kv_res
        if want_pack:
            cfg["pack"] = pack_dir
        if stripe:
            cfg["ssd-stripe"] = stripe
        tok_dir = f"{pack_dir}/tokenizer" if want_pack else ""
        _, _, cli_l, web_l = write_configs_and_launchers(
            "qwen4", "Qwen4-35B-A3B", "qwen4exp", "qwen4-35b-a3b", cfg, tok_dir, bin_rel, args.port, args.dry_run
        )
        if not want_pack:
            final_notes.append("Direct GGUF load (no pack); pass --ssd/--ssd2 or --pack to opt in to SSD packing")
        if stripe:
            final_notes.append(f"Dual-SSD stripe: --ssd-stripe {stripe} (experts.bin / matching GGUF shards in both directories)")
        if multi_gpu:
            print("Tip: see examples/config.qwen4-2gpu.json and examples/config.qwen4-4gpu.json for tuned multi-GPU presets.")
        elif low_vram:
            print("Tip: see examples/config.qwen4-4gb-16gb-iq2s.json and examples/config.qwen4-4gb-16gb-mixed.json.")
    elif choice == "inkling2":
        mpath = prompt_model_path("models/inkling2-mini-native", "Inkling-2-Mini safetensors folder or GGUF", args.model_path, interactive)
        print("\nNo packing step required for Inkling-2-Mini: it runs directly from the native safetensors checkpoint directory or a GGUF; setup only writes the preset and launchers.")
        vb = recommended_vram_budget("inkling2", vram_gib)
        ctx = 8192 if low_vram else (262144 if (vram_gib >= 11.0 or vram_gib == 0) else 32768)
        cfg = {
            "model": mpath,
            "max-context": ctx,
            "kv": "q8_0",
            "sparse-kv": not low_vram,
            "sparse-topk": 16384,   # tokens (= 256 pages of 64 tokens)
            "drafter": "auto",
            "spec": 4 if low_vram else 8,
            "vram-budget": vb,
            "gpu": args.gpu or "0",
        }
        tok_dir = "pack/inkling2/tokenizer"
        src_flag = "--gguf" if str(mpath).lower().endswith(".gguf") else "--hf"  # the native safetensors folder has no GGUF
        tokenizer_hint = f"python3 tools/slender_tokenizer.py {src_flag} {mpath} --out pack/inkling2"
        _, _, cli_l, web_l = write_configs_and_launchers(
            "inkling2", "Inkling-2-Mini", "inkling2", "inkling-2-mini", cfg, tok_dir, bin_rel, args.port, args.dry_run
        )
    elif choice == "minicpm5":
        default_mcpm = (
            "models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf"
            if (0 < vram_gib <= 6.0)
            else "models/MiniCPM5-15B-A2.5B-Q8_0.gguf"
        )
        mpath = prompt_model_path(default_mcpm, "MiniCPM5-15B-A2.5B GGUF (Q4_K_M/IQ4_XS for 4-8 GB, Q8_0 for 12-16 GB)", args.model_path, interactive)
        print("\nNo packing step required for MiniCPM5-15B-A2.5B: it runs directly from the GGUF; setup only writes the preset and launchers.")
        vb = recommended_vram_budget("minicpm5", vram_gib)
        cfg = {
            "model": mpath,
            "max-context": 16384 if low_vram else 32768,
            "drafter": "auto",
            "spec": 4 if low_vram else 8,
            "vram-budget": vb,
            "gpu": args.gpu or "0",
        }
        tok_dir = "pack/minicpm5/tokenizer"
        tokenizer_hint = f"python3 tools/slender_tokenizer.py --gguf {mpath} --out pack/minicpm5"
        _, _, cli_l, web_l = write_configs_and_launchers(
            "minicpm5", "MiniCPM5-15B-A2.5B", "minicpm5_moe", "minicpm5-15b", cfg, tok_dir, bin_rel, args.port, args.dry_run
        )
    elif choice == "gemma4":
        mpath = prompt_model_path("models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf", "Gemma 4 26B-A4B GGUF", args.model_path, interactive)
        print("\nNo packing step required for Gemma 4 26B-A4B: it runs directly from the GGUF (the optional MTP drafter and mmproj are used as-is); setup only writes the preset and launchers.")
        mtp_path = prompt_optional(
            "Optional Gemma 4 Assistant Q8_0 MTP drafter GGUF (sets --mtp)",
            args.mtp_path,
            interactive,
        )
        mmproj = prompt_optional(
            "Optional Gemma 4 vision projector mmproj GGUF (sets --mmproj; 0 MiB VRAM at rest)",
            args.mmproj,
            interactive,
        )
        cfg = {
            "model": mpath,
            "max-context": 65536,
            "kv": "q8_0",
            "reserve-mib": 1024,
            "gpu": args.gpu or "0",
        }
        if 0 < ram_gib <= 36:
            cfg["host-cap"] = 7.5
        if mtp_path:
            cfg["mtp"] = mtp_path
        if mmproj:
            cfg["mmproj"] = mmproj
        tok_dir = "pack/gemma4/tokenizer"
        tokenizer_hint = f"python3 tools/slender_tokenizer.py --gguf {mpath} --out pack/gemma4"
        _, _, cli_l, web_l = write_configs_and_launchers(
            "gemma4", "Gemma 4 26B-A4B", "gemma4", "gemma-4-26b-a4b", cfg, tok_dir, bin_rel, args.port, args.dry_run
        )
    elif choice == "flashnext":
        mpath = prompt_model_path(DEFAULT_FLASHNEXT_GGUF, "Qwen3.8-Flash-Next GGUF (shard 1)", args.model_path, interactive)
        default_pack = DEFAULT_FLASHNEXT_PACK
        explicit_pack = bool(args.pack or args.pack_dir is not None or args.cold_gguf)
        want_pack = bool(args.ssd or args.ssd2 or args.dflash2_src or args.dflash2_pack or explicit_pack)
        if want_pack:
            pack_dir = prompt_model_path(default_pack, "Qwen3.8-Flash-Next pack output directory", args.pack_dir, interactive)
        else:
            pack_dir = args.pack_dir or default_pack
            print(
                "\nDirect load (no pack): Flash-Next runs directly from the GGUF. Pass --ssd / --ssd2 (SSD offload), "
                "--pack, --pack-dir, or a DFlash2 source to opt in to the full pack."
            )
        if want_pack:
            rc = ensure_iq_pack(
                "Qwen3.8-Flash-Next",
                mpath,
                pack_dir,
                cold_gguf=None,
                hot_profile=args.hot_profile,
                hot_frac=args.hot_frac,
                no_pack=args.no_pack,
                dry_run=args.dry_run,
            )
            if rc != 0:
                return rc
            df2_pack = prepare_dflash2(args, interactive, pack_dir)
            stripe, ssd_err = setup_dual_ssd_for_packed(args, interactive, pack_dir, mpath)
            had_error = had_error or ssd_err
        else:
            df2_pack = None
            stripe, ssd_err = None, False
        cfg = {
            "native": mpath,
            "max-context": 262144,
            "kv": "int8",
            "gpu": args.gpu or "0",
        }
        if want_pack:
            cfg["pack"] = pack_dir
        if df2_pack:
            cfg["draft"] = "dflash2"
            cfg["draft-pack"] = df2_pack
            cfg["draft-fallback"] = "none"
            cfg["spec"] = 6
            cfg["draft-conf"] = 0.5
        if stripe:
            cfg["ssd-stripe"] = stripe
        tok_dir = f"{pack_dir}/tokenizer" if want_pack else ""
        _, _, cli_l, web_l = write_configs_and_launchers(
            "flashnext", "Qwen3.8-Flash-Next", "qwen4exp", "qwen3.8-flash-next", cfg, tok_dir, bin_rel, args.port, args.dry_run
        )
        if not want_pack:
            final_notes.append("Direct GGUF load (no pack); pass --ssd/--ssd2 or --pack to opt in to SSD packing")
        if stripe:
            final_notes.append(f"Dual-SSD stripe: --ssd-stripe {stripe} (experts.bin / matching GGUF shards in both directories)")
    elif choice == "nemochonk":
        snapshot = prompt_model_path(
            DEFAULT_NEMOCHONK_SNAPSHOT,
            "NemoChonk snapshot directory (params.json + .safetensors shards)",
            args.model_path,
            interactive,
        )
        bank_input = prompt_model_path(
            DEFAULT_NEMOCHONK_BANK,
            "NemoChonk expert bank path (a .bank file, or an existing directory / trailing / to put nc_experts.bank in)",
            args.ssd,
            interactive,
        )
        bank_path = resolve_nemochonk_bank_path(bank_input)
        snapshot_abs = _repo_path(snapshot)
        bank_abs = _repo_path(bank_path)

        # ---- primary bank: check, free space, nc_pack_bank ----
        if bank_is_complete(bank_abs):
            print(f"\nExpert bank already complete: {bank_path} ({human_gib(NEMOCHONK_BANK_BYTES)}); skipping nc_pack_bank.")
            if args.no_pack:
                print("To rebuild it manually (e.g. with --force), run:")
                print("  $", format_command(nc_pack_bank_command(snapshot, bank_path, preset=preset)))
        else:
            cmd = nc_pack_bank_command(snapshot, bank_path, preset=preset)
            if args.no_pack:
                print("\nPacking skipped (--no-pack); the NemoChonk expert bank is not built yet. Build it manually with:")
                print("  $", format_command(cmd))
            elif args.dry_run:
                print("\n[dry-run] would pack the NemoChonk expert bank (~44.6 GiB = 47,915,728,896 bytes, 28 MoE blocks x 512 experts):")
                print("  $", format_command(cmd))
            else:
                free = free_space_bytes(bank_abs)
                if free < NEMOCHONK_BANK_FREE_BYTES:
                    print("\nError: not enough free space on the target drive for the NemoChonk expert bank.")
                    print(f"  Bank: {bank_path} (needs {human_gib(NEMOCHONK_BANK_FREE_BYTES)} free; {human_gib(free)} available)")
                    print("  Free space on that drive, or choose a bank path on another drive with --ssd <bank path>.")
                    return 1
                if not snapshot_abs.is_dir():
                    print(f"\nError: NemoChonk snapshot directory not found: {snapshot}")
                    print("  Pass --model-path <snapshot_dir> (the folder holding params.json and the .safetensors shards), then rerun.")
                    return 1
                nc_bin = cmd[0]
                if not (Path(nc_bin).is_file() or (ROOT / nc_bin).is_file() or shutil.which(nc_bin) is not None):
                    print(f"\nError: nc_pack_bank was not found (looked for {nc_bin}).")
                    print(f"  Build it with: cmake --build --preset {preset} --target nc_pack_bank   (or rerun setup without --no-build)")
                    return 1
                print("\nPacking the NemoChonk expert bank (~44.6 GiB = 47,915,728,896 bytes; ~2-3 min):")
                print("  $", format_command(cmd))
                result = subprocess.run(cmd, cwd=ROOT)
                if result.returncode != 0:
                    print(
                        f"\nError: nc_pack_bank failed (exit {result.returncode}); the expert bank was not built. "
                        "Fix the error above and rerun setup."
                    )
                    return 1
                if not bank_is_complete(bank_abs):
                    got = bank_abs.stat().st_size if bank_abs.is_file() else "no file"
                    print(f"\nError: nc_pack_bank finished but {bank_path} is not the expected {NEMOCHONK_BANK_BYTES:,} bytes (got {got}).")
                    print("  Delete the partial bank and rerun setup, or rebuild it manually with --force.")
                    return 1
                print(f"Expert bank packed and verified: {bank_path} ({human_gib(NEMOCHONK_BANK_BYTES)})")

        # ---- optional second-SSD mirror bank ----
        ssd2_raw = args.ssd2
        if not ssd2_raw and interactive:
            ssd2_raw = prompt_optional(
                "Optional second SSD for a mirror of the expert bank (a .bank file, or an existing directory / trailing / to put nc_experts.bank in)",
                None,
                interactive,
            )
        ssd2_wired: str | None = None
        if ssd2_raw:
            mirror_path = resolve_nemochonk_bank_path(ssd2_raw)
            mirror_abs = _repo_path(mirror_path)
            bank_abs = _repo_path(bank_path)
            if bank_is_complete(mirror_abs):
                print(f"\nSecond-SSD bank already complete: {mirror_path} ({human_gib(NEMOCHONK_BANK_BYTES)}); not copying.")
                ssd2_wired = mirror_path
            elif args.no_pack or args.dry_run:
                if args.no_pack:
                    print("\nMirror bank copy skipped (--no-pack). Copy the bank to the second SSD yourself before launching with --ssd2:")
                    print(f'  copy "{bank_path}" "{mirror_path}"    (Windows)   or   cp "{bank_path}" "{mirror_path}"    (Linux)')
                else:
                    print(f"\n  [dry-run] would copy the expert bank: {bank_path} -> {mirror_path} ({human_gib(NEMOCHONK_BANK_BYTES)}, 64 MiB chunks with percent progress)")
                ssd2_wired = mirror_path
            elif not bank_is_complete(bank_abs):
                print(f"\nError: cannot copy the expert bank to --ssd2 {mirror_path}: the primary bank {bank_path} is not complete yet.")
                print("  Fix the bank/pack step first, then rerun with --ssd2. --ssd2 is NOT wired into the launchers.")
                had_error = True
            else:
                free = free_space_bytes(mirror_abs)
                if free < NEMOCHONK_BANK_FREE_BYTES:
                    print("\nError: not enough free space on the second SSD for a mirror of the expert bank.")
                    print(f"  Mirror: {mirror_path} (needs {human_gib(NEMOCHONK_BANK_FREE_BYTES)} free; {human_gib(free)} available)")
                    print("  Free space on that drive, or choose another --ssd2 path. --ssd2 is NOT wired into the launchers.")
                    had_error = True
                else:
                    do_copy = True
                    if interactive:
                        ans = ask_line("Copy the bank to the second SSD now? [Y/n] ")
                        # Enter / EOF -> the documented default (yes); only an explicit "n"/"no" skips the copy.
                        do_copy = (ans or "").strip().lower() in ("", "y", "yes")
                    if do_copy:
                        print(f"\nCopying the expert bank to the second SSD: {bank_path} -> {mirror_path} ({human_gib(NEMOCHONK_BANK_BYTES)}, 64 MiB chunks)")
                        try:
                            ensure_file_copy(bank_abs, mirror_abs, label=f"Copying {Path(mirror_path).name}")
                        except (InsufficientSpaceError, OSError) as exc:
                            print(f"\nError: copying the expert bank to the second SSD failed: {exc}")
                            print("  --ssd2 is NOT wired into the launchers.")
                            had_error = True
                        else:
                            print(f"Copied and verified: {mirror_path} ({mirror_abs.stat().st_size:,} bytes)")
                            ssd2_wired = mirror_path
                    else:
                        print("\nCopy to the second SSD skipped; --ssd2 is NOT wired into the launchers.")

        # ---- preset + launchers: config holds allowlisted keys only; --ssd/--ssd2 are real CLI args ----
        cfg = {"model": snapshot, "ssd": bank_path}
        if ssd2_wired:
            cfg["ssd2"] = ssd2_wired
        extra = ["--ssd", f'"{bank_path}"']
        if ssd2_wired:
            extra += ["--ssd2", f'"{ssd2_wired}"']
        _, _, cli_l, web_l = write_configs_and_launchers(
            "nemochonk",
            "NemoChonk-Nano-95B-A7B-Preview",
            "nemochonk",
            "NemoChonk Nano 95B A7B",
            cfg,
            "",
            bin_rel,
            args.port,
            args.dry_run,
            cli_extra_args=extra,
            web_extra_args=list(extra),
            config_drop_keys=[k for k in cfg if k not in NEMOCHONK_CONFIG_ALLOWED],
        )
        final_notes.append(f"Expert bank: {bank_path}" + (f" (mirror bank: {ssd2_wired})" if ssd2_wired else ""))
    else:  # pragma: no cover - argparse choices make this unreachable
        print(f"Unknown model choice: {choice}")
        return 2

    if had_error:
        print("\nSetup finished with errors (see above). The files that could be written are in place.")
        return 1

    print("\nAll set!")
    print(f"  - Web UI & OpenAI/Anthropic/Codex API (http://127.0.0.1:{args.port}):  ./{web_l.name}")
    print(f"  - Direct CLI / benchmark (--bench-pp 512 --bench-tg 128): ./{cli_l.name} --bench-pp 512 --bench-tg 128")
    for note in final_notes:
        print(f"  - {note}")
    if tokenizer_hint and not (ROOT / tok_dir / "vocab.json").exists():
        print(f"  - Note: `python -m server` reads GGUF tokenizers directly; to export standalone tokenizer files run:\n      {tokenizer_hint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
