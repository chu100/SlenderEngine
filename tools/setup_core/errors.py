"""Human-readable error translation and redacted diagnostics logs."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from . import storage


def translate_error(text: str) -> str | None:
    """Return a one-line actionable fix for a known error, or None."""
    low = (text or "").casefold()
    checks: list[tuple[tuple[str, ...], str]] = [
        (
            ("winerror 5", "access is denied", "error 5", "permission denied"),
            "Permission denied: choose a folder you can write (not Program Files), close programs holding the file, or run from a shell with normal user rights.",
        ),
        (
            ("winerror 112", "not enough space", "no space left", "disk full", "errno 28", "error 112"),
            "The target drive is full: free space or pick another drive/folder for the model, pack, or bank.",
        ),
        (
            ("c1128", "number of sections exceeded"),
            "MSVC C1128: the object file hit the section limit. Delete the build directory, rebuild Release, and update Visual Studio 2022 Build Tools.",
        ),
        (
            ("vcvars64.bat", "vcvars64", "vcvarsall", "cl.exe' is not recognized", "cl.exe is not recognized"),
            "The MSVC build environment is missing. Run START.bat, or open 'x64 Native Tools Command Prompt for VS 2022' and run setup there.",
        ),
        (
            ("einval", "o_direct", "direct i/o", "direct i/o may not", "cannot open second bank", "directfile"),
            "O_DIRECT was refused by the filesystem: move the bank/pack to a local ext4/xfs/NVMe path (not tmpfs, overlayfs, WSL /mnt, NFS/CIFS).",
        ),
        (
            ("403", "gated", "access to model", "private repo", "requires authentication", "hf_token"),
            "Hugging Face returned 403 / gated access: request access on the model page, then run setup and enter a masked token (never paste it into a script or log).",
        ),
        (
            ("address already in use", "eaddrinuse", "port 8080", "port is in use", "10048"),
            "The port is already in use: let setup pick the next free port (8081+) or stop the program using the port.",
        ),
        (
            ("no kernel image", "compute_70", "compute_75", "compute_89", "cuda version", "unsupported gpu architecture", "cuda error: no kernel"),
            "CUDA architecture/toolkit mismatch: build with the preset for this card (and CUDA 12.8 for sm_70, CUDA 13+ for RTX 50).",
        ),
        (
            ("0xc0000005", "access violation", "defender", "slow loading", "severely slow"),
            "If loading is very slow or crashes with 0xC0000005, Windows Defender may be scanning multi-GB files. Optionally exclude your models/packs/build folder after checking the risk.",
        ),
        (
            ("fetchcontent", "failed to download", "git clone failed", "could not resolve host"),
            "The build could not fetch llama.cpp/ggml: set SLENDER_GGML_DIR to a local llama.cpp checkout or restore the network.",
        ),
        (
            ("unknown model family", "no model family", "not a model family"),
            "The file did not identify a supported family. Check that it is a complete GGUF, NemoChonk params.json snapshot, or native config.json + safetensors directory.",
        ),
        (
            ("truncated", "bad magic", "not a gguf", "invalid safetensors"),
            "The model file is incomplete or corrupt. Re-download it and check that every split shard is present and non-zero.",
        ),
    ]
    for needles, fix in checks:
        if any(needle in low for needle in needles):
            return fix
    return None


def translate_errors(text: str) -> list[str]:
    """Return every known translation that matches, de-duplicated."""
    low = (text or "").casefold()
    fixes: list[str] = []
    for line in (text or "").splitlines():
        fix = translate_error(line)
        if fix and fix not in fixes:
            fixes.append(fix)
    if not fixes:
        fix = translate_error(text)
        if fix:
            fixes.append(fix)
    return fixes


_SECRET_PATTERNS = [
    # Authorization headers (with or without Bearer) and generic bearer tokens.
    (re.compile(r"(?i)(authorization\s*[:=]\s*)(?:bearer\s+)?\S+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{6,}"), "Bearer [REDACTED]"),
    # Hugging Face tokens.
    (re.compile(r"\bhf_[A-Za-z0-9]{10,}\b"), "hf_[REDACTED]"),
    # OpenAI / Anthropic style keys.
    (re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"), "sk-[REDACTED]"),
    (re.compile(r"\bsk-ant-[A-Za-z0-9_-]{12,}\b"), "sk-ant-[REDACTED]"),
    # key=value / key: value forms for common secret names.
    (
        re.compile(
            r"(?i)\b((?:hf|huggingface|api|openai|anthropic|access|auth|token|secret|password|passwd|pwd)[A-Za-z0-9_-]*"
            r"\s*[=:]\s*)(?:\"[^\"]*\"|'[^']*'|[^\s,;]+)"
        ),
        r"\1[REDACTED]",
    ),
    # URL userinfo and query tokens.
    (re.compile(r"(?i)(https?://[^/\s:@]+:)[^@\s/]+(@)"), r"\1[REDACTED]\2"),
    (re.compile(r"(?i)([?&](?:token|key|api_key|access_token)=)[^&\s]+"), r"\1[REDACTED]"),
]


def redact(text: str) -> str:
    """Scrub tokens, API keys, passwords and Authorization headers from free text."""
    out = str(text or "")
    for pattern, repl in _SECRET_PATTERNS:
        out = pattern.sub(repl, out)
    return out


def redact_obj(value):
    """Recursively redact all strings in a JSON-like object."""
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {redact(str(k)): redact_obj(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_obj(v) for v in value]
    return value


def export_diagnostics(
    path: str | os.PathLike[str],
    *,
    probe: dict | None = None,
    toolchain: dict | None = None,
    log_text: str = "",
    extra: dict | None = None,
) -> Path:
    """Write ``setup-diagnostics.log`` with all secrets redacted.

    The file is plain text (easy to attach to an issue) with selected environment
    facts and the supplied log; it never includes environment values that look like
    secrets.
    """
    safe_env = {}
    for key in ("OS", "PROCESSOR_ARCHITECTURE", "CUDA_PATH", "ROCM_PATH", "HF_HOME", "SLENDER_GGML_DIR"):
        if key in os.environ:
            safe_env[key] = redact(os.environ[key])
    safe_probe = redact_obj(probe or {})
    safe_tc = redact_obj(toolchain or {})
    sections = [
        "SlenderEngine setup diagnostics (redacted)",
        "==========================================",
        "Environment:",
        json.dumps(safe_env, indent=2, sort_keys=True),
        "",
        "Hardware/drive probe:",
        json.dumps(safe_probe, indent=2, sort_keys=True, default=str),
        "",
        "Toolchain:",
        json.dumps(safe_tc, indent=2, sort_keys=True, default=str),
        "",
    ]
    if extra:
        sections.extend(["Extra:", json.dumps(redact_obj(extra), indent=2, sort_keys=True, default=str), ""])
    if log_text:
        sections.extend(["Log:", redact(log_text), ""])
    return storage.atomic_write_text(path, "\n".join(sections) + "\n")
