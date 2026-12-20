"""Build detection, local CMake + Ninja builds, and prebuilt-release hooks.

The build output defaults to ``<repo>/build/<preset>``; callers may pass an explicit
``build_dir`` (the CLI/tests for this pass use ``nemochonk-work/build``).  No network
access happens unless the prebuilt hook is explicitly called.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

IS_WIN = platform.system() == "Windows"
BUILD_INFO_NAME = "slender_build_info.json"
NEMOCHONK_BANK_BYTES = 47_915_728_896


def _exe(name: str) -> str:
    return name + (".exe" if IS_WIN else "")


def binary_name(target: str) -> str:
    return _exe("slenderengine" if target == "slender" else target)


def preset_for_compute_cap(compute_cap: float, *, win: bool | None = None) -> tuple[str, str]:
    """Return (cmake preset, cuda arch) for a detected NVIDIA compute capability."""
    win = IS_WIN if win is None else win
    if 6.95 <= compute_cap < 7.45:
        return ("cuda-sm70-volta", "70")
    if 7.45 <= compute_cap < 8.0:
        return (("win-msvc-cuda-sm75" if win else "cuda-sm75"), "75")
    if 8.55 <= compute_cap < 8.85:
        return (("win-msvc-cuda-sm86" if win else "cuda-sm86"), "86")
    if 8.85 <= compute_cap < 9.0:
        return (("win-msvc-cuda-sm89" if win else "cuda-sm89"), "89")
    if 9.0 <= compute_cap < 10.0:
        # Hopper/Ada-class data-center parts: 89 is the closest consumer preset.
        return (("win-msvc-cuda-native" if win else "cuda-native"), "native")
    if compute_cap >= 12.0:
        return (("win-msvc-cuda-native" if win else "cuda-sm120"), "120a")
    return (("win-msvc-cuda-native" if win else "cuda-native"), "native")


def build_dir_for(repo_root: str | os.PathLike[str], preset: str, override: str | os.PathLike[str] | None = None) -> Path:
    if override:
        return Path(override)
    return Path(repo_root) / "build" / preset


def git_head(repo_root: str | os.PathLike[str]) -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=8,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return ""


def read_build_info(build_dir: str | os.PathLike[str]) -> dict:
    path = Path(build_dir) / BUILD_INFO_NAME
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else {}
    except (OSError, ValueError):
        return {}


def write_build_info(build_dir: str | os.PathLike[str], info: dict) -> Path:
    path = Path(build_dir) / BUILD_INFO_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def target_exists(build_dir: str | os.PathLike[str], target: str) -> bool:
    d = Path(build_dir)
    name = binary_name(target)
    return (d / name).is_file() or (d / "Release" / name).is_file()


def target_path(build_dir: str | os.PathLike[str], target: str) -> Path | None:
    d = Path(build_dir)
    name = binary_name(target)
    for candidate in (d / name, d / "Release" / name):
        if candidate.is_file():
            return candidate
    return None


def stale_build(repo_root: str | os.PathLike[str], build_dir: str | os.PathLike[str]) -> dict:
    info = read_build_info(build_dir)
    head = git_head(repo_root)
    built = info.get("git_head", "")
    stale = bool(head and built and head != built)
    return {
        "stale": stale,
        "repo_head": head,
        "built_head": built,
        "built_at": info.get("built_at", ""),
        "info": info,
        "reason": "the build was made from a different git commit" if stale else "",
    }


def cmake_configure_command(
    preset: str,
    *,
    cuda_arch: str | None = None,
    build_tests: bool = False,
    build_split: bool = False,
    native_experts: bool = True,
    ggml_dir: str | None = None,
    build_dir: str | os.PathLike[str] | None = None,
    extra_defs: list[str] | None = None,
) -> list[str]:
    cmd = ["cmake", "--preset", preset]
    if build_dir is not None:
        cmd.extend(["-B", str(build_dir)])
    if cuda_arch:
        cmd.extend([f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch}"])
    cmd.extend(
        [
            f"-DSLENDER_BUILD_TESTS={'ON' if build_tests else 'OFF'}",
            f"-DSLENDER_BUILD_SPLIT={'ON' if build_split else 'OFF'}",
            f"-DSLENDER_NATIVE_EXPERTS={'ON' if native_experts else 'OFF'}",
        ]
    )
    if ggml_dir:
        cmd.append(f"-DSLENDER_GGML_DIR={ggml_dir}")
    for extra in extra_defs or []:
        cmd.append(extra)
    return cmd


def cmake_build_command(preset: str, targets: list[str], build_dir: str | os.PathLike[str] | None = None) -> list[str]:
    cmd = ["cmake", "--build", "--preset", preset]
    if build_dir is not None:
        cmd.extend(["-B", str(build_dir)])
    cmd.extend(["--target", *targets])
    return cmd


def _cmdline(cmd: list[str]) -> str:
    if IS_WIN:
        return subprocess.list2cmdline(cmd)
    import shlex

    return shlex.join(cmd)


def _windows_cmd_with_vcvars(cmd: list[str], vcvars: str | None) -> list[str]:
    if not IS_WIN or not vcvars:
        return cmd
    # One cmd.exe process so vcvars64's environment applies to the whole cmake call.
    joined = subprocess.list2cmdline([str(c) for c in cmd])
    return ["cmd", "/d", "/s", "/c", f'call "{vcvars}" >nul && {joined}']


def classify_build_error(text: str) -> str:
    low = text.lower()
    if "c1128" in low:
        return (
            "MSVC C1128 (object file section limit): clean the build directory, rebuild Release, and update "
            "Visual Studio 2022 Build Tools. Avoid debug builds."
        )
    if "vcvars" in low or "cl.exe" in low and "not recognized" in low:
        return "The MSVC environment is missing. Run START.bat, or open an 'x64 Native Tools Command Prompt for VS 2022'."
    if "no kernel image" in low or "compute_" in low and "not supported" in low:
        return "The built CUDA architecture does not match this GPU. Delete the build dir and build with the detected arch."
    if "cuda" in low and ("not found" in low or "version" in low and "mismatch" in low):
        return "CUDA toolkit mismatch: install the CUDA version needed by your GPU (12.8+ for Blackwell) and re-run setup."
    if "ninja" in low and "not found" in low:
        return "Ninja is missing. Install Ninja (about 3 MiB) or use the Visual Studio generator."
    if "failed to download" in low or "fetchcontent" in low and "error" in low:
        return "llama.cpp/ggml could not be downloaded. Set SLENDER_GGML_DIR to a local llama.cpp checkout."
    return ""


def build_local(
    preset: str,
    repo_root: str | os.PathLike[str],
    *,
    build_dir: str | os.PathLike[str] | None = None,
    targets: list[str] | None = None,
    cuda_arch: str | None = None,
    build_tests: bool = False,
    build_split: bool = False,
    native_experts: bool = True,
    ggml_dir: str | None = None,
    vcvars: str | None = None,
    dry_run: bool = False,
    extra_defs: list[str] | None = None,
    run=subprocess.run,
) -> dict:
    """Configure + build locally.  Returns ``{ok, commands, stdout, stderr, hint}``."""
    targets = targets or ["slender"]
    where = build_dir_for(repo_root, preset, build_dir)
    cfg = cmake_configure_command(
        preset,
        cuda_arch=cuda_arch,
        build_tests=build_tests,
        build_split=build_split,
        native_experts=native_experts,
        ggml_dir=ggml_dir,
        build_dir=where,
        extra_defs=extra_defs,
    )
    bld = cmake_build_command(preset, targets, build_dir=where)
    result = {"ok": True, "commands": [cfg, bld], "stdout": "", "stderr": "", "hint": "", "build_dir": str(where)}
    if dry_run:
        return result
    logs: list[str] = []
    for cmd in (cfg, bld):
        actual = _windows_cmd_with_vcvars(cmd, vcvars) if IS_WIN and vcvars else cmd
        try:
            proc = run(actual, cwd=str(repo_root), capture_output=True, text=True, encoding="utf-8", errors="replace")
        except OSError as exc:
            result["ok"] = False
            result["stderr"] = str(exc)
            result["hint"] = classify_build_error(str(exc))
            return result
        out = (proc.stdout or "") + (proc.stderr or "")
        logs.append(out)
        if proc.returncode != 0:
            result["ok"] = False
            result["stdout"] = "\n".join(logs)
            result["stderr"] = out
            result["hint"] = classify_build_error(out)
            return result
    result["stdout"] = "\n".join(logs)
    return result


def build_and_record(
    preset: str,
    repo_root: str | os.PathLike[str],
    *,
    build_dir: str | os.PathLike[str] | None = None,
    targets: list[str] | None = None,
    cuda_arch: str | None = None,
    toolchain: str = "",
    **kwargs,
) -> dict:
    result = build_local(preset, repo_root, build_dir=build_dir, targets=targets, cuda_arch=cuda_arch, **kwargs)
    if result.get("ok") and not kwargs.get("dry_run"):
        where = Path(result["build_dir"])
        info = {
            "git_head": git_head(repo_root),
            "cuda_arch": cuda_arch or "",
            "toolchain": toolchain,
            "targets": list(targets or ["slender"]),
            "built_at": datetime.now(timezone.utc).isoformat(),
            "build_dir": str(where),
        }
        write_build_info(where, info)
        result["build_info"] = info
    return result


def prebuilt_release_hook(
    repo_slug: str = "rafid-dev/SlenderEngine",
    *,
    tag: str = "latest",
    asset_pattern: str = "slenderengine",
    timeout: float = 3.0,
) -> dict:
    """Check the GitHub Releases API for a prebuilt engine.

    A clean miss/unreachable result reports exactly the wording the UI expects:
    "no prebuilt release available - building locally".  This never downloads.
    """
    url = f"https://api.github.com/repos/{repo_slug}/releases/{tag}"
    if tag == "latest":
        url = f"https://api.github.com/repos/{repo_slug}/releases/latest"
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json", "User-Agent": "slender-setup"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            doc = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, TimeoutError, ValueError):
        return {
            "available": False,
            "message": "no prebuilt release available - building locally",
            "assets": [],
            "url": url,
        }
    assets = doc.get("assets") if isinstance(doc, dict) else None
    names = [a.get("name") for a in assets or [] if isinstance(a, dict)]
    matches = [n for n in names if n and asset_pattern.lower() in n.lower()]
    if not matches:
        return {
            "available": False,
            "message": "no prebuilt release available - building locally",
            "assets": names,
            "url": url,
        }
    return {
        "available": True,
        "message": f"prebuilt release asset found: {matches[0]}",
        "assets": matches,
        "url": url,
        "tag": doc.get("tag_name", "") if isinstance(doc, dict) else "",
    }


def download_prebuilt_asset(url: str, dest: str | os.PathLike[str], *, timeout: float = 30.0) -> dict:
    """Optional hook: download one release asset to ``dest`` atomically through ``.part``."""
    if not url.lower().startswith("https://"):
        return {"ok": False, "message": "prebuilt asset URL must be https"}
    from . import storage

    dest_p = Path(dest)
    part = dest_p.with_name(dest_p.name + ".part")
    dest_p.parent.mkdir(parents=True, exist_ok=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "slender-setup"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(part, "wb") as fh:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(part, dest_p)
        return {"ok": True, "path": dest_p, "message": f"downloaded {url}"}
    except Exception as exc:
        try:
            part.unlink()
        except OSError:
            pass
        return {"ok": False, "message": f"prebuilt download failed: {exc}"}
