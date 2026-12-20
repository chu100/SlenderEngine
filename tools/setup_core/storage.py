"""Atomic packs, copies, SSD mirrors, and Disk Manager helpers.

The engine only size-checks banks/packs.  Every write here therefore goes through a
``.part`` file, is fsync'd, verified (optional magic bytes), and then atomically
renamed with ``os.replace``.  A failure removes the ``.part`` file and leaves the
previous destination untouched.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterable
from pathlib import Path

from . import probe

IS_WIN = os.name == "nt"
PART_SUFFIX = ".part"
GIB = 1024 ** 3
MIB = 1024 ** 2

NEMOCHONK_BANK_BYTES = 47_915_728_896  # exact size of the real 95B routed-expert bank
NEMOCHONK_BANK_FREE_BYTES = 45 * GIB
PACK_MARKER_FILES = ("native_experts.txt", "dense.bin")
STRIPE_CHUNK_BYTES = 64 * MIB


class InsufficientSpaceError(RuntimeError):
    """Target drive lacks room; message names the needed and available bytes."""


class VerificationError(RuntimeError):
    """The copied/packed file did not match its expected size or header."""


class StripePayloadMissing(RuntimeError):
    """No Qwen4 / Flash-Next experts payload could be found for a mirror."""


def human_bytes(num_bytes: int | float) -> str:
    n = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024.0 or unit == "TiB":
            if unit == "B":
                return f"{int(n)} B"
            return f"{n:.2f} {unit}"
        n /= 1024.0
    return f"{n:.2f} TiB"


def human_gib(num_bytes: int | float) -> str:
    return f"{float(num_bytes) / GIB:.2f} GiB"


def nearest_existing(path: str | os.PathLike[str]) -> Path:
    p = Path(path)
    while not p.exists() and p.parent != p:
        p = p.parent
    return p


def free_space_bytes(path: str | os.PathLike[str]) -> int:
    try:
        return int(shutil.disk_usage(nearest_existing(path)).free)
    except OSError:
        return 0


def _progress_printer(label: str) -> Callable[[int, int], None]:
    def report(done: int, total: int) -> None:
        pct = (100.0 * done / total) if total else 100.0
        end = "\n" if done >= total else ""
        print(
            f"\r  {label}: {pct:5.1f}% ({human_gib(done)} / {human_gib(total)})",
            end=end,
            flush=True,
        )

    return report


def _read_magic(path: Path, magic: bytes | tuple[bytes, ...]) -> bytes:
    try:
        with open(path, "rb") as fh:
            return fh.read(max(len(m) for m in (magic if isinstance(magic, tuple) else (magic,))))
    except OSError:
        return b""


def verify_file(
    path: str | os.PathLike[str],
    expected_bytes: int | None = None,
    *,
    magic: bytes | tuple[bytes, ...] | None = None,
) -> bool:
    """Check the exact size and optional leading magic bytes of a finished file."""
    p = Path(path)
    try:
        if not p.is_file():
            return False
        if expected_bytes is not None and p.stat().st_size != expected_bytes:
            return False
        if magic is not None:
            magics = magic if isinstance(magic, tuple) else (magic,)
            head = _read_magic(p, magics)
            if not any(head.startswith(m) for m in magics):
                return False
        return True
    except OSError:
        return False


def atomic_copy_file(
    src: str | os.PathLike[str],
    dst: str | os.PathLike[str],
    *,
    chunk_bytes: int = STRIPE_CHUNK_BYTES,
    progress: Callable[[int, int], None] | None = None,
    free_bytes: Callable[[Path], int] | None = None,
    check_free_space: bool = True,
    expected_bytes: int | None = None,
    magic: bytes | tuple[bytes, ...] | None = None,
    resume: bool = False,
) -> Path:
    """Copy ``src`` to ``dst`` atomically through ``<dst>.part``.

    ``resume=True`` appends to an existing same-size-or-smaller ``.part`` file; the
    caller is responsible for the source only growing at its end (the normal retry
    case).  Otherwise a stale ``.part`` is truncated and rebuilt.
    """
    src_p = Path(src)
    dst_p = Path(dst)
    total = src_p.stat().st_size
    if expected_bytes is not None and total != expected_bytes:
        raise VerificationError(
            f"source size mismatch for {src_p}: expected {expected_bytes} bytes, got {total}"
        )
    if magic is not None:
        magics = magic if isinstance(magic, tuple) else (magic,)
        if not any(_read_magic(src_p, magics).startswith(m) for m in magics):
            raise VerificationError(f"source magic mismatch for {src_p}: not {magics!r}")
    if check_free_space:
        free = (free_bytes or free_space_bytes)(nearest_existing(dst_p.parent))
        if free < total:
            raise InsufficientSpaceError(
                f"Not enough free space to copy {src_p} -> {dst_p}: need {human_gib(total)} ({total} bytes), "
                f"only {human_gib(free)} ({free} bytes) free on the target drive."
            )
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    part = dst_p.with_name(dst_p.name + PART_SUFFIX)
    offset = 0
    mode = "wb"
    if resume and part.is_file():
        try:
            current = part.stat().st_size
            if 0 <= current <= total:
                offset = current
                mode = "ab" if offset else "wb"
        except OSError:
            offset = 0
            mode = "wb"
    done = offset
    try:
        with open(src_p, "rb") as fin, open(part, mode) as fout:
            if offset:
                fin.seek(offset)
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
            raise VerificationError(f"copy verification failed: wrote {done} of {total} bytes to {part}")
        if magic is not None:
            magics = magic if isinstance(magic, tuple) else (magic,)
            if not any(_read_magic(part, magics).startswith(m) for m in magics):
                raise VerificationError(f"copy verification failed: bad magic in {part}")
        os.replace(part, dst_p)
    except BaseException:
        try:
            part.unlink()
        except OSError:
            pass
        raise
    return dst_p


# Backwards-compatible name used by the existing setup script's tests.
def copy_file_with_progress(
    src: str | os.PathLike[str],
    dst: str | os.PathLike[str],
    *,
    chunk_bytes: int = STRIPE_CHUNK_BYTES,
    progress: Callable[[int, int], None] | None = None,
    check_free_space: bool = True,
    free_bytes: Callable[[Path], int] | None = None,
    magic: bytes | tuple[bytes, ...] | None = None,
    resume: bool = False,
) -> Path:
    return atomic_copy_file(
        src,
        dst,
        chunk_bytes=chunk_bytes,
        progress=progress,
        free_bytes=free_bytes,
        check_free_space=check_free_space,
        magic=magic,
        resume=resume,
    )


def ensure_file_copy(
    src: str | os.PathLike[str],
    dst: str | os.PathLike[str],
    *,
    progress: Callable[[int, int], None] | None = None,
    chunk_bytes: int = STRIPE_CHUNK_BYTES,
    free_bytes: Callable[[Path], int] | None = None,
    label: str | None = None,
    expected_bytes: int | None = None,
    magic: bytes | tuple[bytes, ...] | None = None,
) -> Path:
    """Skip an already exact-size destination; otherwise atomic-copy from ``src``."""
    src_p = Path(src)
    dst_p = Path(dst)
    src_size = src_p.stat().st_size
    want = src_size if expected_bytes is None else expected_bytes
    if want != src_size:
        raise VerificationError(
            f"source size mismatch for {src_p}: expected {expected_bytes}, got {src_size}"
        )
    if verify_file(dst_p, want, magic=magic):
        return dst_p
    callback = progress if progress is not None else _progress_printer(label or f"Copying {dst_p.name}")
    return atomic_copy_file(
        src_p,
        dst_p,
        chunk_bytes=chunk_bytes,
        progress=callback,
        free_bytes=free_bytes,
        check_free_space=True,
        expected_bytes=expected_bytes,
        magic=magic,
    )


def atomic_write_bytes(path: str | os.PathLike[str], data: bytes) -> Path:
    """Write bytes through ``<path>.part`` and atomically replace the destination."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    part = p.with_name(p.name + PART_SUFFIX)
    try:
        with open(part, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(part, p)
    except BaseException:
        try:
            part.unlink()
        except OSError:
            pass
        raise
    return p


def atomic_write_text(path: str | os.PathLike[str], text: str, *, encoding: str = "utf-8") -> Path:
    return atomic_write_bytes(path, text.encode(encoding))


def clean_part_files(
    directory: str | os.PathLike[str], *, pattern: str = "*" + PART_SUFFIX, recursive: bool = True
) -> list[Path]:
    """Remove stale ``*.part`` staging files safely; returns the removed paths."""
    root = Path(directory)
    removed: list[Path] = []
    iterator: Iterable[Path] = root.rglob(pattern) if recursive else root.glob(pattern)
    for path in iterator:
        try:
            if path.is_file():
                path.unlink()
                removed.append(path)
        except OSError:
            pass
    return removed


# ----------------------------------------------------------------------------------------------------------------
# Pack/bank wrappers
# ----------------------------------------------------------------------------------------------------------------

def pack_exists(pack_dir: str | os.PathLike[str], marker_files: Iterable[str] = PACK_MARKER_FILES) -> bool:
    p = Path(pack_dir)
    return all((p / name).is_file() for name in marker_files)


def bank_is_complete(path: str | os.PathLike[str], expected_bytes: int = NEMOCHONK_BANK_BYTES) -> bool:
    return verify_file(path, expected_bytes)


def nc_pack_bank_command(
    snapshot_dir: str | os.PathLike[str],
    bank_path: str | os.PathLike[str],
    *,
    binary: str | os.PathLike[str] | None = None,
    force: bool = False,
) -> list[str]:
    exe = str(binary) if binary else ("nc_pack_bank.exe" if IS_WIN else "nc_pack_bank")
    cmd = [exe, str(snapshot_dir), str(bank_path)]
    if force:
        cmd.append("--force")
    return cmd


def run_nc_pack_bank(
    snapshot_dir: str | os.PathLike[str],
    bank_path: str | os.PathLike[str],
    *,
    binary: str | os.PathLike[str] | None = None,
    force: bool = False,
    dry_run: bool = False,
    free_bytes: Callable[[Path], int] | None = None,
    run: Callable[..., subprocess.CompletedProcess] | None = None,
) -> dict:
    """Pack/verify the NemoChonk bank.  Returns a result dict with ``ok``/``command``/``message``."""
    snap = Path(snapshot_dir)
    bank = Path(bank_path)
    if bank_is_complete(bank, NEMOCHONK_BANK_BYTES) and not force:
        return {"ok": True, "skipped": True, "command": [], "message": f"bank already complete: {bank}"}
    cmd = nc_pack_bank_command(snap, bank, binary=binary, force=force)
    if dry_run:
        return {"ok": True, "dry_run": True, "command": cmd, "message": "dry run: " + " ".join(cmd)}
    if not snap.is_dir():
        return {"ok": False, "command": cmd, "message": f"snapshot directory not found: {snap}"}
    free = (free_bytes or free_space_bytes)(bank)
    if free < NEMOCHONK_BANK_FREE_BYTES:
        return {
            "ok": False,
            "command": cmd,
            "message": (
                f"not enough free space for {bank}: need {human_gib(NEMOCHONK_BANK_FREE_BYTES)}, "
                f"have {human_gib(free)}"
            ),
        }
    runner = run or subprocess.run
    try:
        proc = runner(cmd)
    except OSError as exc:
        return {"ok": False, "command": cmd, "message": f"could not start nc_pack_bank: {exc}"}
    if getattr(proc, "returncode", 1) != 0:
        return {
            "ok": False,
            "command": cmd,
            "message": f"nc_pack_bank failed (exit {getattr(proc, 'returncode', '?')})",
        }
    if not bank_is_complete(bank, NEMOCHONK_BANK_BYTES):
        return {
            "ok": False,
            "command": cmd,
            "message": f"nc_pack_bank finished but {bank} is not {NEMOCHONK_BANK_BYTES} bytes",
        }
    return {"ok": True, "command": cmd, "message": f"packed and verified {bank} ({human_gib(NEMOCHONK_BANK_BYTES)})"}


def iq_pack_command(
    gguf_path: str | os.PathLike[str],
    pack_dir: str | os.PathLike[str],
    *,
    tools_dir: str | os.PathLike[str] | None = None,
    python: str | None = None,
    compat_bf16: bool = True,
) -> list[str]:
    tools = Path(tools_dir) if tools_dir else Path(__file__).resolve().parents[1]
    cmd = [python or sys.executable, str(tools / "iq_pack.py"), "--gguf", str(gguf_path), "--out", str(pack_dir)]
    if compat_bf16:
        cmd.append("--compat-bf16")
    return cmd


def dflash2_pack_command(
    src_path: str | os.PathLike[str],
    out_pack: str | os.PathLike[str],
    *,
    tools_dir: str | os.PathLike[str] | None = None,
    python: str | None = None,
    config: str | None = None,
) -> list[str]:
    tools = Path(tools_dir) if tools_dir else Path(__file__).resolve().parents[1]
    cmd = [
        python or sys.executable,
        str(tools / "dflash2_pack.py"),
        str(src_path),
        str(out_pack),
        "--q4_0",
        "--q4_0-selector",
    ]
    if config:
        cmd.extend(["--config", str(config)])
    return cmd


def run_iq_pack(
    gguf_path: str | os.PathLike[str],
    pack_dir: str | os.PathLike[str],
    *,
    tools_dir: str | os.PathLike[str] | None = None,
    python: str | None = None,
    dry_run: bool = False,
    run: Callable[..., subprocess.CompletedProcess] | None = None,
) -> dict:
    cmd = iq_pack_command(gguf_path, pack_dir, tools_dir=tools_dir, python=python)
    if dry_run:
        return {"ok": True, "dry_run": True, "command": cmd, "message": "dry run: " + " ".join(cmd)}
    if pack_exists(pack_dir):
        return {"ok": True, "skipped": True, "command": cmd, "message": f"pack already complete: {pack_dir}"}
    if not Path(gguf_path).is_file():
        return {"ok": False, "command": cmd, "message": f"model GGUF not found: {gguf_path}"}
    runner = run or subprocess.run
    try:
        proc = runner(cmd)
    except OSError as exc:
        return {"ok": False, "command": cmd, "message": f"could not start iq_pack.py: {exc}"}
    if getattr(proc, "returncode", 1) != 0:
        return {"ok": False, "command": cmd, "message": f"iq_pack.py failed (exit {getattr(proc, 'returncode', '?')})"}
    if not pack_exists(pack_dir):
        return {"ok": False, "command": cmd, "message": f"iq_pack.py finished but {pack_dir} is incomplete"}
    return {"ok": True, "command": cmd, "message": f"packed {pack_dir}"}


def run_dflash2_pack(
    src_path: str | os.PathLike[str],
    out_pack: str | os.PathLike[str],
    *,
    tools_dir: str | os.PathLike[str] | None = None,
    python: str | None = None,
    config: str | None = None,
    dry_run: bool = False,
    run: Callable[..., subprocess.CompletedProcess] | None = None,
) -> dict:
    cmd = dflash2_pack_command(src_path, out_pack, tools_dir=tools_dir, python=python, config=config)
    if dry_run:
        return {"ok": True, "dry_run": True, "command": cmd, "message": "dry run: " + " ".join(cmd)}
    runner = run or subprocess.run
    try:
        proc = runner(cmd)
    except OSError as exc:
        return {"ok": False, "command": cmd, "message": f"could not start dflash2_pack.py: {exc}"}
    if getattr(proc, "returncode", 1) != 0:
        return {"ok": False, "command": cmd, "message": f"dflash2_pack.py failed (exit {getattr(proc, 'returncode', '?')})"}
    if not Path(out_pack).is_file():
        return {"ok": False, "command": cmd, "message": f"dflash2_pack.py finished but {out_pack} is missing"}
    return {"ok": True, "command": cmd, "message": f"packed {out_pack}"}


# ----------------------------------------------------------------------------------------------------------------
# Qwen4 / Flash-Next stripe payload + optional SSD2 mirror
# ----------------------------------------------------------------------------------------------------------------

def stripe_payload_sources(pack_dir: str | os.PathLike[str], model_path: str | os.PathLike[str] | None = None) -> list[Path]:
    """Payload files a Qwen4 / Flash-Next dual-SSD stripe needs in both directories."""
    pack = Path(pack_dir)
    experts_bin = pack / "experts.bin"
    if experts_bin.is_file():
        return [experts_bin]
    native = pack / "native_experts.txt"
    if not native.is_file():
        raise StripePayloadMissing(
            f"no experts.bin and no native_experts.txt in {pack}: nothing to mirror for SSD2. "
            "Build the pack first or drop --ssd2."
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
            shard_fields = parts[8].split(",")
        elif len(parts) >= 8:
            shard_fields = [""]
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
            f"{native} names no GGUF shard and no model path was given; pass the model's shard 1."
        )
    if model_dir is None:
        raise StripePayloadMissing(
            f"the pack has no experts.bin; the stripe needs the GGUF shard(s) {', '.join(names)}. "
            "Pass the model path beside those shards."
        )
    missing = [n for n in names if not (model_dir / n).is_file()]
    if missing:
        raise StripePayloadMissing(
            "the pack has no experts.bin and these GGUF shard(s) are missing beside the model path: "
            + ", ".join(str(model_dir / n) for n in missing)
        )
    return [model_dir / n for n in names]


def mirror_file_with_guard(
    src: str | os.PathLike[str],
    dst: str | os.PathLike[str],
    *,
    ssd_path: str | os.PathLike[str] | None = None,
    progress: Callable[[int, int], None] | None = None,
    chunk_bytes: int = STRIPE_CHUNK_BYTES,
    free_bytes: Callable[[Path], int] | None = None,
    mapping: dict[str, str] | None = None,
) -> dict:
    """Copy one file to a second SSD, warning when both paths share a physical disk."""
    src_p, dst_p = Path(src), Path(dst)
    same = False
    if ssd_path is not None:
        same = probe.same_physical_disk(ssd_path, dst_p, mapping)
    else:
        same = probe.same_physical_disk(src_p, dst_p, mapping)
    warning = (
        f"WARNING: {ssd_path or src_p} and {dst_p} are on the same physical disk. "
        "SSD2 mirroring will not add read bandwidth; pick a drive on another physical NVMe."
        if same
        else ""
    )
    out = ensure_file_copy(
        src_p,
        dst_p,
        progress=progress,
        chunk_bytes=chunk_bytes,
        free_bytes=free_bytes,
        label=f"Mirroring {src_p.name}",
    )
    return {"ok": True, "path": out, "same_disk": same, "warning": warning}


def mirror_pack_to_ssd2(
    pack_dir: str | os.PathLike[str],
    dir1: str | os.PathLike[str],
    dir2: str | os.PathLike[str],
    *,
    model_path: str | os.PathLike[str] | None = None,
    progress: Callable[[int, int], None] | None = None,
    chunk_bytes: int = STRIPE_CHUNK_BYTES,
    free_bytes: Callable[[Path], int] | None = None,
    mapping: dict[str, str] | None = None,
) -> dict:
    """Ensure both stripe dirs hold the exact payload; returns paths and any same-disk warning."""
    sources = stripe_payload_sources(pack_dir, model_path)
    same = probe.same_physical_disk(dir1, dir2, mapping)
    warning = (
        f"WARNING: {dir1} and {dir2} are on the same physical disk; dual-drive striping will not help."
        if same
        else ""
    )
    copied: list[Path] = []
    for src in sources:
        first = ensure_file_copy(src, Path(dir1) / src.name, progress=progress, chunk_bytes=chunk_bytes,
                                 free_bytes=free_bytes, label=f"Copying {src.name} -> {dir1}")
        second = ensure_file_copy(first, Path(dir2) / src.name, progress=progress, chunk_bytes=chunk_bytes,
                                  free_bytes=free_bytes, label=f"Copying {src.name} -> {dir2}")
        copied.append(second)
    return {"ok": True, "paths": copied, "same_disk": same, "warning": warning}


# ----------------------------------------------------------------------------------------------------------------
# Disk Manager
# ----------------------------------------------------------------------------------------------------------------

def _dir_size(path: Path) -> int:
    total = 0
    if path.is_file():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    try:
        for root, _dirs, files in os.walk(path):
            for name in files:
                try:
                    total += (Path(root) / name).stat().st_size
                except OSError:
                    pass
    except OSError:
        pass
    return total


def hf_cache_models(hf_cache: str | os.PathLike[str] | None = None) -> list[dict]:
    """List model repositories in the Hugging Face hub cache with exact byte sizes."""
    root = Path(hf_cache) if hf_cache else Path(
        os.environ.get("HF_HUB_CACHE")
        or (Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub")
    )
    models: list[dict] = []
    if not root.is_dir():
        return models
    for repo in sorted(root.glob("models--*")):
        if not repo.is_dir():
            continue
        size = _dir_size(repo)
        snapshots = sorted((repo / "snapshots").glob("*")) if (repo / "snapshots").is_dir() else []
        models.append(
            {
                "kind": "hf_cache_model",
                "name": repo.name.removeprefix("models--").replace("--", "/"),
                "path": str(repo),
                "bytes": size,
                "snapshots": [str(s) for s in snapshots if s.is_dir()],
            }
        )
    return models


def list_storage_items(root: str | os.PathLike[str]) -> list[dict]:
    """List HF cache models, build directories, packs and banks with exact sizes.

    This is read-only: the TUI Disk Manager only calls ``delete_storage_item`` after
    a separate explicit confirmation.
    """
    root_p = Path(root)
    items: list[dict] = []
    items.extend(hf_cache_models())
    build_root = root_p / "build"
    if build_root.is_dir():
        for d in sorted(p for p in build_root.iterdir() if p.is_dir()):
            info = {}
            info_file = d / "slender_build_info.json"
            if info_file.is_file():
                try:
                    info = json.loads(info_file.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    info = {}
            items.append(
                {
                    "kind": "build_dir",
                    "name": d.name,
                    "path": str(d),
                    "bytes": _dir_size(d),
                    "git_head": info.get("git_head", ""),
                    "built_at": info.get("built_at", ""),
                }
            )
    # Packs/banks in the repo root and common locations.  Do not descend into models/
    # or build/ (already covered above) and never touch protected sibling projects.
    for rel in ("packs", "pack", "models"):
        base = root_p / rel
        if not base.is_dir():
            continue
        for p in base.rglob("*"):
            if not p.is_file():
                continue
            name = p.name.lower()
            if name == "nc_experts.bank" or name == "experts.bin" or name.endswith(".pack"):
                try:
                    size = p.stat().st_size
                except OSError:
                    continue
                items.append(
                    {
                        "kind": "bank" if name.endswith(".bank") else "pack",
                        "name": p.name,
                        "path": str(p),
                        "bytes": size,
                    }
                )
    return items


def delete_storage_item(
    path: str | os.PathLike[str],
    *,
    confirm: bool,
    allowed_root: str | os.PathLike[str] | None = None,
) -> bool:
    """Delete one explicit file/directory only when ``confirm=True`` and inside the allowed root.

    The guard is intentionally strict: the resolved path must be inside ``allowed_root``
    (default: the repo root) and must not be that root itself.
    """
    if not confirm:
        raise ValueError("delete requires explicit confirmation")
    p = Path(path)
    try:
        resolved = p.resolve()
    except OSError:
        resolved = p.absolute()
    root = Path(allowed_root).resolve() if allowed_root else Path(__file__).resolve().parents[2].resolve()
    if resolved == root or root not in resolved.parents:
        raise ValueError(f"refusing to delete outside the allowed root {root}: {resolved}")
    if not resolved.exists():
        return False
    if resolved.is_dir():
        shutil.rmtree(resolved)
    else:
        resolved.unlink()
    return True


# Re-exported so callers/tests can use the O_DIRECT mount check through storage.py too.
inspect_odirect_mounts = probe.inspect_odirect_mounts
odirect_warning_for_path = probe.odirect_warning_for_path
