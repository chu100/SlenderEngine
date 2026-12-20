"""Scoped Hugging Face downloads through the v1 ``hf download`` CLI.

Uses ``hf`` (huggingface_hub >= 1.0), never the removed ``huggingface-cli``.  A
dry-run size check and ``--include`` scoping run before any large transfer, and a
gated-repo (HTTP 403) response offers a masked token prompt.  Tokens are passed only
through the child process environment and are never logged or written to presets.
"""
from __future__ import annotations

import getpass
import os
import re
import shutil
import subprocess
from collections.abc import Callable, Iterable
from pathlib import Path

from . import storage

GIB = 1024 ** 3
MIB = 1024 ** 2

QUANT_PATTERNS = {
    "q8_0": ["*Q8_0*", "*q8_0*"],
    "q4_k_m": ["*Q4_K_M*", "*q4_k_m*"],
    "q4_k": ["*Q4_K*", "*q4_k*"],
    "iq4_xs": ["*IQ4_XS*", "*iq4_xs*"],
    "iq3_s": ["*IQ3_S*", "*iq3_s*"],
    "iq2_s": ["*IQ2_S*", "*iq2_s*"],
    "q2_0": ["*Q2_0*", "*q2_0*"],
    "nvfp4": ["*NVFP4*", "*nvfp4*"],
    "mxfp4": ["*MXFP4*", "*mxfp4*"],
    "bf16": ["*BF16*", "*bf16*"],
    "fp8": ["*FP8*", "*fp8*"],
}


def hf_executable() -> str | None:
    return shutil.which("hf")


def hf_download_command(
    repo_id: str,
    *,
    include: Iterable[str] | None = None,
    local_dir: str | os.PathLike[str] | None = None,
    dry_run: bool = False,
    quiet: bool = False,
) -> list[str]:
    cmd = ["hf", "download", repo_id]
    if local_dir is not None:
        cmd.extend(["--local-dir", str(local_dir)])
    if include:
        cmd.append("--include")
        cmd.extend(str(p) for p in include)
    if dry_run:
        cmd.append("--dry-run")
    if quiet:
        cmd.append("--quiet")
    return cmd


def patterns_for_quant(quant: str, family: str = "") -> list[str]:
    key = (quant or "").lower().replace("-", "_")
    patterns = list(QUANT_PATTERNS.get(key, []))
    if not patterns:
        patterns = [f"*{quant}*"]
    if family in ("qwen4exp", "qwen4", "flashnext", "nemochonk", "inkling2"):
        # Keep tokenizer/config companions with a quant-scoped GGUF.
        patterns.extend(["*.json", "*.txt"])
    return patterns


def _parse_hf_size(output: str) -> int | None:
    """Parse the largest human-readable size from ``hf download --dry-run`` output."""
    best = 0
    for match in re.finditer(r"(\d+(?:\.\d+)?)\s*(B|KB|MB|GB|KiB|MiB|GiB|TB|TiB|bytes?)\b", output, re.I):
        value = float(match.group(1))
        unit = match.group(2).lower()
        mult = {
            "b": 1, "byte": 1, "bytes": 1,
            "kb": 1024, "kib": 1024, "mb": 1024 ** 2, "mib": 1024 ** 2,
            "gb": 1024 ** 3, "gib": 1024 ** 3, "tb": 1024 ** 4, "tib": 1024 ** 4,
        }.get(unit, 1)
        best = max(best, int(value * mult))
    if best:
        return best
    # Some versions print raw byte counts in a "total" row.
    m = re.search(r"(?i)(?:total[^0-9]*)([0-9][0-9,]{3,})", output)
    if m:
        try:
            return int(m.group(1).replace(",", ""))
        except ValueError:
            pass
    return None


def estimate_repo_bytes(repo_id: str, include: Iterable[str] | None = None) -> int | None:
    """Optional metadata query through huggingface_hub; returns None when unavailable."""
    try:
        from huggingface_hub import HfApi  # type: ignore

        info = HfApi().model_info(repo_id, files_metadata=True)
        siblings = getattr(info, "siblings", None) or []
        total = 0
        patterns = list(include or [])
        for sib in siblings:
            name = getattr(sib, "rfilename", "")
            size = getattr(sib, "size", None)
            if not name or not size:
                continue
            if patterns and not any(_glob_match(name, pat) for pat in patterns):
                continue
            total += int(size)
        return total or None
    except Exception:
        return None


def _glob_match(name: str, pattern: str) -> bool:
    import fnmatch

    return fnmatch.fnmatch(name, pattern)


def dry_run(
    repo_id: str,
    *,
    include: Iterable[str] | None = None,
    local_dir: str | os.PathLike[str] | None = None,
    target: str | os.PathLike[str] | None = None,
    timeout: float = 120.0,
    run: Callable[..., subprocess.CompletedProcess] | None = None,
) -> dict:
    """Run ``hf download --dry-run`` (when available) and compare size with free disk."""
    include = list(include or [])
    if hf_executable() is None:
        return {
            "ok": False,
            "command": hf_download_command(repo_id, include=include, local_dir=local_dir, dry_run=True),
            "message": "the `hf` command is not installed; install huggingface_hub>=1.0 (about 10 MiB) in the setup venv",
            "estimated_bytes": None,
        }
    cmd = hf_download_command(repo_id, include=include, local_dir=local_dir, dry_run=True)
    runner = run or subprocess.run
    try:
        proc = runner(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "command": cmd, "message": f"hf download --dry-run failed: {exc}", "estimated_bytes": None}
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0:
        gated = is_gated_error(out)
        return {
            "ok": False,
            "gated": gated,
            "command": cmd,
            "output": out,
            "estimated_bytes": None,
            "message": "access is gated; request access on Hugging Face, then provide a token" if gated
            else "hf download --dry-run failed",
        }
    size = _parse_hf_size(out) or estimate_repo_bytes(repo_id, include)
    free = storage.free_space_bytes(target or local_dir or ".")
    enough = size is None or free >= size
    return {
        "ok": True,
        "command": cmd,
        "output": out,
        "estimated_bytes": size,
        "free_bytes": free,
        "enough_space": enough,
        "message": (
            f"dry run: ~{storage.human_bytes(size)} needed, {storage.human_bytes(free)} free"
            if size is not None
            else f"dry run completed; {storage.human_bytes(free)} free"
        )
        + ("" if enough else " - NOT enough free space"),
    }


def is_gated_error(text: str) -> bool:
    low = (text or "").lower()
    if "403" in low or "forbidden" in low or "gated" in low or "private" in low or "unauthorized" in low or "401" in low:
        if "403" in low or "gated" in low or "access to model" in low or "requires" in low or "login" in low or "token" in low:
            return True
    return False


def masked_token_prompt(prompt: str = "Hugging Face access token (hidden, Enter to cancel): ") -> str | None:
    try:
        token = getpass.getpass(prompt)
    except (EOFError, KeyboardInterrupt, OSError):
        return None
    token = token.strip()
    return token or None


def download(
    repo_id: str,
    *,
    include: Iterable[str] | None = None,
    local_dir: str | os.PathLike[str] | None = None,
    token: str | None = None,
    timeout: float | None = None,
    progress: Callable[[str], None] | None = None,
    run: Callable[..., subprocess.CompletedProcess] | None = None,
) -> dict:
    """Run a scoped `hf download`; token travels only in the child environment.

    The caller can intercept a gated result and call ``masked_token_prompt``, then retry
    with the token.  ``token`` must never be stored in a preset or a launcher.
    """
    if hf_executable() is None:
        return {
            "ok": False,
            "command": hf_download_command(repo_id, include=include, local_dir=local_dir),
            "message": "the `hf` command is not installed; install huggingface_hub>=1.0",
        }
    cmd = hf_download_command(repo_id, include=include, local_dir=local_dir)
    env = dict(os.environ)
    if token:
        env["HF_TOKEN"] = token
        env.pop("HUGGING_FACE_HUB_TOKEN", None)
    runner = run or subprocess.run
    try:
        if runner is subprocess.run:
            proc = subprocess.run(cmd, env=env, timeout=timeout)
        else:
            proc = runner(cmd, env=env, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "command": cmd, "message": f"hf download failed: {exc}"}
    return {
        "ok": getattr(proc, "returncode", 1) == 0,
        "command": cmd,
        "returncode": getattr(proc, "returncode", 1),
        "message": "download complete" if getattr(proc, "returncode", 1) == 0 else "hf download failed",
    }
