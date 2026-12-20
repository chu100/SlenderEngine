"""Detect git, CMake, Ninja, a C++ toolchain (VS vcvars64 / g++), CUDA/HIP, and cached ggml.

Missing items carry a size estimate and a confirm-first install command.  Nothing is
installed silently.
"""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
from pathlib import Path

IS_WIN = platform.system() == "Windows"
IS_LINUX = platform.system() == "Linux"

# Approximate download sizes for the confirm-first install hints.
INSTALL_HINTS: dict[str, dict] = {
    "git": {
        "win": "winget install --id Git.Git -e",
        "linux": "sudo apt-get install git    # or: sudo dnf install git",
        "size_mib": 70,
    },
    "cmake": {
        "win": "winget install --id Kitware.CMake -e",
        "linux": "sudo apt-get install cmake    # or: sudo dnf install cmake",
        "size_mib": 80,
    },
    "ninja": {
        "win": "winget install --id Ninja-build.Ninja -e",
        "linux": "sudo apt-get install ninja-build",
        "size_mib": 3,
    },
    "python": {
        "win": "winget install --id Python.Python.3.12 -e",
        "linux": "sudo apt-get install python3 python3-venv",
        "size_mib": 60,
    },
    "cuda": {
        "win": "winget install --id Nvidia.CUDA -e    # match your GPU; CUDA 13 is required for RTX 50",
        "linux": "https://developer.nvidia.com/cuda-downloads    # use the CUDA 13 runfile for RTX 50",
        "size_mib": 3000,
    },
    "msvc": {
        "win": "winget install --id Microsoft.VisualStudio.2022.BuildTools -e    # select 'Desktop development with C++'",
        "linux": "sudo apt-get install build-essential",
        "size_mib": 2500,
    },
    "hip": {
        "win": "https://www.amd.com/en/developer/resources/rocm-hub.html",
        "linux": "https://rocm.docs.amd.com/projects/install-on-linux/en/latest/",
        "size_mib": 6000,
    },
}


def find_executable(name: str, extra: list[str | Path] | None = None) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    for item in extra or []:
        p = Path(item)
        if p.is_file():
            return str(p)
        cand = p / (name + (".exe" if IS_WIN else ""))
        if cand.is_file():
            return str(cand)
    return None


def _version(cmd: list[str]) -> str:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=6)
        text = (proc.stdout or "") + "\n" + (proc.stderr or "")
        m = re.search(r"\d+(?:\.\d+)+", text)
        return m.group(0) if m else text.strip().splitlines()[0][:80] if text.strip() else ""
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return ""


def vswhere_path() -> Path | None:
    candidates = [
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
        / "Microsoft Visual Studio/Installer/vswhere.exe",
        Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
        / "Microsoft Visual Studio/Installer/vswhere.exe",
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def vs_install_paths() -> list[Path]:
    """Direct scan of the common VS 2022/2026 Community/Pro/Enterprise/BuildTools roots."""
    bases = [
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Microsoft Visual Studio",
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft Visual Studio",
    ]
    roots: list[Path] = []
    for base in bases:
        if not base.is_dir():
            continue
        for version in ("2026", "2022", "2019"):
            for edition in ("Community", "Professional", "Enterprise", "BuildTools", "Preview"):
                p = base / version / edition
                if p.is_dir():
                    roots.append(p)
    return roots


def find_vcvars64() -> Path | None:
    """Prefer vswhere, then scan the direct VS roots."""
    if not IS_WIN:
        return None
    vswhere = vswhere_path()
    if vswhere is not None:
        try:
            proc = subprocess.run(
                [
                    str(vswhere),
                    "-latest",
                    "-products",
                    "*",
                    "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-property",
                    "installationPath",
                ],
                capture_output=True,
                text=True,
                timeout=8,
            )
            install = proc.stdout.strip().splitlines()[0].strip() if proc.stdout.strip() else ""
            if install:
                cand = Path(install) / "VC/Auxiliary/Build/vcvars64.bat"
                if cand.is_file():
                    return cand
        except (OSError, subprocess.TimeoutExpired, ValueError):
            pass
    for root in vs_install_paths():
        cand = root / "VC/Auxiliary/Build/vcvars64.bat"
        if cand.is_file():
            return cand
    return None


def find_vs_cmake() -> str | None:
    """VS bundles CMake under Common7/IDE; use it if CMake is not on PATH."""
    for root in vs_install_paths():
        for rel in (
            "Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin/cmake.exe",
            "Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin/cmake",
        ):
            p = root / rel
            if p.is_file():
                return str(p)
    return None


def find_ggml_dir(root: str | os.PathLike[str] | None = None) -> str | None:
    """Find a local llama.cpp/ggml checkout so offline FetchContent is not needed."""
    root_p = Path(root) if root else Path(__file__).resolve().parents[2]
    candidates = [
        os.environ.get("SLENDER_GGML_DIR"),
        root_p / "third_party" / "llama.cpp",
        root_p / "third_party" / "llama.cpp-3cf03257",
        root_p / "build" / "_deps" / "llama.cpp-src",
        root_p / "build" / "ggml",
    ]
    # Explicit sibling work directory used by this project's tests/builds.
    candidates.append(root_p.parent / "nemochonk-work" / "llama.cpp-3cf03257")
    for cand in candidates:
        if not cand:
            continue
        p = Path(cand)
        if p.is_dir() and (p / "CMakeLists.txt").is_file():
            return str(p)
    return None


def detect_cuda() -> dict:
    cuda_path = os.environ.get("CUDA_PATH") or os.environ.get("CUDAToolkit_ROOT") or ""
    nvcc = find_executable("nvcc", [Path(cuda_path) / "bin"] if cuda_path else None)
    version = None
    raw = ""
    if nvcc:
        try:
            proc = subprocess.run([nvcc, "--version"], capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", timeout=6)
            raw = (proc.stdout or "") + (proc.stderr or "")
            m = re.search(r"release\s+(\d+)\.(\d+)", raw)
            if m:
                version = (int(m.group(1)), int(m.group(2)))
        except (OSError, subprocess.TimeoutExpired, ValueError):
            pass
    return {
        "cuda_path": cuda_path or None,
        "nvcc": nvcc,
        "version": f"{version[0]}.{version[1]}" if version else "",
        "version_tuple": version,
        "raw": raw.strip(),
    }


def detect_hip() -> dict:
    hipcc = find_executable("hipcc")
    rocm_path = os.environ.get("ROCM_PATH") or os.environ.get("HIP_PATH") or ""
    if not hipcc and rocm_path:
        hipcc = find_executable("hipcc", [Path(rocm_path) / "bin"])
    return {"rocm_path": rocm_path or None, "hipcc": hipcc, "version": _version([hipcc, "--version"]) if hipcc else ""}


def detect_toolchain(root: str | os.PathLike[str] | None = None, ggml_dir: str | None = None) -> dict:
    root_p = Path(root) if root else Path(__file__).resolve().parents[2]
    git = find_executable("git")
    cmake = find_executable("cmake")
    cmake_source = "PATH" if cmake else ""
    if not cmake:
        cmake = find_vs_cmake()
        cmake_source = "Visual Studio" if cmake else ""
    ninja = find_executable("ninja")
    gxx = find_executable("g++")
    cl = find_executable("cl")
    vcvars = find_vcvars64()
    cuda = detect_cuda()
    hip = detect_hip()
    ggml = ggml_dir if ggml_dir and Path(ggml_dir).is_dir() else find_ggml_dir(root_p)
    compiler = {
        "vcvars64": str(vcvars) if vcvars else None,
        "g++": gxx,
        "gxx_version": _version([gxx, "--version"]) if gxx else "",
        "cl": cl,
        "msvc_visible": bool(cl),
    }
    toolchain = {
        "os": platform.system(),
        "git": {"path": git, "version": _version([git, "--version"]) if git else ""},
        "cmake": {"path": cmake, "version": _version([cmake, "--version"]) if cmake else "", "source": cmake_source},
        "ninja": {"path": ninja, "version": _version([ninja, "--version"]) if ninja else ""},
        "compiler": compiler,
        "cuda": cuda,
        "hip": hip,
        "ggml_dir": ggml,
        "python": {"path": shutil.which("python") or shutil.which("python3") or "", "version": platform.python_version()},
    }
    toolchain["missing"] = missing_items(toolchain)
    toolchain["warnings"] = compatibility_warnings(toolchain)
    return toolchain


def missing_items(tc: dict) -> list[dict]:
    missing: list[dict] = []
    for key, path in (
        ("git", tc.get("git", {}).get("path")),
        ("cmake", tc.get("cmake", {}).get("path")),
        ("ninja", tc.get("ninja", {}).get("path")),
    ):
        if not path:
            hint = INSTALL_HINTS[key]
            missing.append({"item": key, "size_mib": hint["size_mib"], "install": hint["win" if IS_WIN else "linux"]})
    if not tc.get("cuda", {}).get("nvcc") and not tc.get("hip", {}).get("hipcc"):
        hint = INSTALL_HINTS["cuda"]
        missing.append({"item": "cuda", "size_mib": hint["size_mib"], "install": hint["win" if IS_WIN else "linux"]})
    if IS_WIN and not tc.get("compiler", {}).get("vcvars64") and not tc.get("compiler", {}).get("g++"):
        hint = INSTALL_HINTS["msvc"]
        missing.append({"item": "msvc", "size_mib": hint["size_mib"], "install": hint["win"]})
    elif IS_LINUX and not tc.get("compiler", {}).get("g++"):
        hint = INSTALL_HINTS["msvc"]
        missing.append({"item": "g++", "size_mib": hint["size_mib"], "install": hint["linux"]})
    return missing


def compatibility_warnings(tc: dict, compute_cap: float | None = None) -> list[str]:
    warnings: list[str] = []
    nvcc = tc.get("cuda", {}).get("nvcc")
    version = tc.get("cuda", {}).get("version_tuple")
    if compute_cap is not None:
        if compute_cap >= 12.0 and version is not None and version < (12, 8):
            warnings.append(
                f"Blackwell/RTX 50 (sm_{int(round(compute_cap * 10))}) detected with CUDA {version[0]}.{version[1]}: "
                "CUDA 12.8 or newer (13.0+ for stable long prompts) is required."
            )
        elif 6.95 <= compute_cap < 7.45 and version is not None and version[0] >= 13:
            warnings.append(
                "Volta/V100 (sm_70) detected with CUDA 13.x: CUDA 13 dropped sm_70. Use CUDA 12.8."
            )
    if not tc.get("ggml_dir"):
        warnings.append(
            "No local llama.cpp/ggml cache found (SLENDER_GGML_DIR or third_party/llama.cpp); "
            "a configure that needs it may try FetchContent and fail offline."
        )
    if IS_WIN and not tc.get("compiler", {}).get("vcvars64") and not tc.get("compiler", {}).get("msvc_visible"):
        warnings.append(
            "MSVC is not on PATH and vcvars64.bat was not found. Open an 'x64 Native Tools Command Prompt for VS 2022' "
            "or pass the BuildTools vcvars64.bat path."
        )
    return warnings


def refresh_windows_path_from_registry() -> str:
    """Refresh the current process PATH from the Machine + User registry values."""
    if not IS_WIN:
        return os.environ.get("PATH", "")
    try:
        import winreg

        def read(root, key_path: str) -> str:
            try:
                with winreg.OpenKey(root, key_path) as key:
                    value, _ = winreg.QueryValueEx(key, "Path")
                    return str(value)
            except OSError:
                return ""

        machine = read(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment")
        user = read(winreg.HKEY_CURRENT_USER, "Environment")
        parts = [p for p in (machine, user, os.environ.get("PATH", "")) if p]
        os.environ["PATH"] = os.pathsep.join(parts)
    except Exception:
        pass
    return os.environ.get("PATH", "")


def vcvars_environment(vcvars: str | os.PathLike[str], base_env: dict | None = None) -> dict:
    """Run ``vcvars64.bat`` and return the resulting environment dict."""
    if not IS_WIN:
        return dict(os.environ if base_env is None else base_env)
    env = dict(os.environ if base_env is None else base_env)
    try:
        proc = subprocess.run(
            ["cmd", "/d", "/s", "/c", f'call "{vcvars}" >nul && set'],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"could not load {vcvars}: {exc}") from exc
    if proc.returncode != 0:
        raise RuntimeError(f"vcvars64 failed ({proc.returncode}): {proc.stderr.strip()}")
    for line in proc.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            if k and not k.startswith("="):
                env[k] = v
    return env


def install_hints(tc: dict) -> list[dict]:
    return tc.get("missing", []) or missing_items(tc)
