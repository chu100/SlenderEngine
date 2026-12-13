#!/usr/bin/env python3
"""Interactive SlenderEngine setup wizard for Windows and Linux.

Detects your GPU(s) (including Volta sm_70, Turing sm_75, Ampere sm_86, Ada sm_89,
Blackwell sm_120, and AMD ROCm/HIP), checks CUDA toolkit compatibility, builds
`slenderengine` with the matching CMake preset, optionally runs `tools/iq_pack.py`
and `tools/dflash2_pack.py` for Qwen4, and writes BOTH:
  - `config-<model>.json` + `run-<model>-cli.sh/.bat`  (direct CLI / benchmark launcher)
  - `server-<model>.json` + `run-<model>-web.sh/.bat`  (Web UI & OpenAI/Anthropic/Codex API on http://127.0.0.1:8080)
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IS_WIN = platform.system() == "Windows"
DEFAULT_WEB_PORT = 8080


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


def build_engine(preset: str, dry_run: bool) -> bool:
    cmd_cfg = ["cmake", "--preset", preset]
    cmd_bld = ["cmake", "--build", "--preset", preset, "--target", "strata"]
    print(f"\nBuilding SlenderEngine with preset '{preset}' ...")
    print("  $", " ".join(cmd_cfg))
    print("  $", " ".join(cmd_bld))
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
    """Convert a flat engine CLI config dict into a `server` PresetStore engine block."""
    key_map = {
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
    if extra:
        engine["extra_args"] = extra
    return engine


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
) -> tuple[Path, Path, Path, Path]:
    """Write engine CLI config/launcher AND `python -m server` preset/Web UI launcher."""
    cli_cfg_path = ROOT / f"config-{slug}.json"
    srv_cfg_path = ROOT / f"server-{slug}.json"
    cli_launcher = ROOT / (f"run-{slug}-cli.bat" if IS_WIN else f"run-{slug}-cli.sh")
    web_launcher = ROOT / (f"run-{slug}-web.bat" if IS_WIN else f"run-{slug}-web.sh")

    # Engine CLI config (do not force --serve so CLI benchmarks & --tokens work directly)
    cli_cfg = {k: v for k, v in engine_cfg.items() if k != "serve"}

    # `python -m server` PresetStore file (spawns `slenderengine --serve` internally and serves web/ + OpenAI/Anthropic/Codex APIs)
    srv_cfg = {
        "version": 1,
        "presets": [
            {
                "id": slug,
                "name": title,
                "description": f"{model_name} ({arch})",
                "engine": engine_cfg_to_preset(cli_cfg),
                "sampling": {},
                "system_prompt": "",
            }
        ],
    }
    bin_dir = str(Path(bin_rel).parent).replace("\\", "/")

    if IS_WIN:
        bin_win = bin_rel.replace("/", "\\")
        bin_dir_win = bin_dir.replace("/", "\\")
        cli_text = (
            "@echo off\r\n"
            f"rem Direct SlenderEngine CLI / benchmark launcher ({title})\r\n"
            "setlocal\r\n"
            f"title SlenderEngine CLI - {title}\r\n"
            'cd /d "%~dp0"\r\n'
            f'"{bin_win}" --config "{cli_cfg_path.name}" %*\r\n'
            "if errorlevel 1 pause\r\n"
        )
        web_text = (
            "@echo off\r\n"
            f"rem Launch SlenderEngine Web UI & OpenAI/Anthropic/Codex API ({title}) at http://127.0.0.1:{port}\r\n"
            "setlocal\r\n"
            f"title SlenderEngine Web UI - {title}\r\n"
            'cd /d "%~dp0"\r\n'
            f"echo Starting Web UI and API server at http://127.0.0.1:{port} ...\r\n"
            f'python -m server --presets-file "{srv_cfg_path.name}" --preset "{slug}" --bin-dir "{bin_dir_win}" --port {port} %*\r\n'
            "if errorlevel 1 pause\r\n"
        )
    else:
        cli_text = (
            "#!/usr/bin/env sh\n"
            f"# Direct SlenderEngine CLI / benchmark launcher ({title})\n"
            'cd "$(dirname "$0")" || exit 1\n'
            f'exec "./{bin_rel}" --config "{cli_cfg_path.name}" "$@"\n'
        )
        web_text = (
            "#!/usr/bin/env sh\n"
            f"# Launch SlenderEngine Web UI & OpenAI/Anthropic/Codex API ({title}) at http://127.0.0.1:{port}\n"
            'cd "$(dirname "$0")" || exit 1\n'
            f'echo "Starting Web UI and API server at http://127.0.0.1:{port} ..."\n'
            f'exec python3 -m server --presets-file "{srv_cfg_path.name}" --preset "{slug}" --bin-dir "{bin_dir}" --port {port} "$@"\n'
        )

    print(f"\nWriting {cli_cfg_path.name}, {srv_cfg_path.name}, {cli_launcher.name}, and {web_launcher.name} ...")
    if dry_run:
        print("  [engine config]", json.dumps(cli_cfg, indent=2))
        print("  [server config]", json.dumps(srv_cfg, indent=2))
        return cli_cfg_path, srv_cfg_path, cli_launcher, web_launcher

    cli_cfg_path.write_text(json.dumps(cli_cfg, indent=2) + "\n", encoding="utf-8")
    srv_cfg_path.write_text(json.dumps(srv_cfg, indent=2) + "\n", encoding="utf-8")
    cli_launcher.write_text(cli_text, encoding="utf-8")
    web_launcher.write_text(web_text, encoding="utf-8")
    if not IS_WIN:
        cli_launcher.chmod(0o755)
        web_launcher.chmod(0o755)
    return cli_cfg_path, srv_cfg_path, cli_launcher, web_launcher


def run_qwen4_pack(
    gguf_path: str,
    pack_dir: str,
    cold_gguf: str | None,
    hot_profile: str | None,
    hot_frac: float,
    dry_run: bool,
) -> bool:
    cmd = [sys.executable, str(ROOT / "tools" / "iq_pack.py"), "--gguf", gguf_path, "--out", pack_dir, "--compat-bf16"]
    if cold_gguf:
        cmd.extend(["--cold-gguf", cold_gguf, "--hot-profile", hot_profile or "data/expert-profile-qwen4-40x256.bin",
                    "--hot-frac", str(hot_frac)])
    print("\nPacking Qwen4 native metadata/experts:")
    print("  $", " ".join(cmd))
    if dry_run:
        return True
    return subprocess.run(cmd, cwd=ROOT).returncode == 0


def run_dflash2_pack(
    src_path: str,
    out_pack: str,
    cfg_path: str | None,
    dry_run: bool,
) -> bool:
    cmd = [sys.executable, str(ROOT / "tools" / "dflash2_pack.py"), src_path, out_pack, "--q4_0", "--q4_0-selector"]
    if cfg_path:
        cmd.extend(["--config", cfg_path])
    print("\nPacking DFlash2 Q4_0 drafter (~380 MiB VRAM):")
    print("  $", " ".join(cmd))
    if dry_run:
        return True
    return subprocess.run(cmd, cwd=ROOT).returncode == 0


def prompt_model_path(default_path: str, label: str, provided: str | None, interactive: bool) -> str:
    if provided:
        return provided
    if not interactive:
        return default_path
    ans = input(f"Path to {label} [{default_path}]: ").strip().strip('"')
    return ans or default_path


def prompt_optional(label: str, provided: str | None, interactive: bool) -> str | None:
    if provided:
        return provided
    if not interactive:
        return None
    ans = input(f"{label} (Enter to skip): ").strip().strip('"')
    return ans or None


def main() -> int:
    ap = argparse.ArgumentParser(description="SlenderEngine interactive setup")
    ap.add_argument("--model", choices=["qwen4", "qwen36", "inkling2", "minicpm5", "gemma4", "flashnext", "build-only"])
    ap.add_argument("--model-path", help="Path to your GGUF file or safetensors directory")
    ap.add_argument("--pack-dir", help="Qwen4 / Flash-Next pack directory (built by tools/iq_pack.py)")
    ap.add_argument("--cold-gguf", help="Optional cold GGUF (e.g. GSQ-RCO IQ2_S) for Qwen4 mixed per-expert quant")
    ap.add_argument("--hot-profile", default="data/expert-profile-qwen4-40x256.bin",
                    help="STRP v1 expert profile for --cold-gguf (default: data/expert-profile-qwen4-40x256.bin)")
    ap.add_argument("--hot-frac", type=float, default=0.40, help="Hot expert fraction for --cold-gguf (default: 0.40)")
    ap.add_argument("--ple-gguf", help="Optional separate Unsloth engram/PLE .gguf_file for Qwen4-35B-A3B")
    ap.add_argument("--mtp-path", help="Optional MTP drafter GGUF path (e.g. Gemma 4 Assistant Q8_0 MTP)")
    ap.add_argument("--dflash2-src", help="Optional DFlash2 safetensors file/dir to pack via tools/dflash2_pack.py")
    ap.add_argument("--dflash2-config", help="Optional config.json path for tools/dflash2_pack.py --config")
    ap.add_argument("--dflash2-pack", help="Existing DFlash2 .pack file to wire into Qwen4 config")
    ap.add_argument("--mmproj", help="Optional vision projector mmproj GGUF path (Qwen4 / Gemma 4)")
    ap.add_argument("--gpu", help="Comma-separated GPU IDs (e.g. '0', '0,1', '0,1,2,3')")
    ap.add_argument("--port", type=int, default=DEFAULT_WEB_PORT, help=f"Web UI / OpenAI API port (default: {DEFAULT_WEB_PORT})")
    ap.add_argument("--no-build", action="store_true", help="Skip building slenderengine")
    ap.add_argument("--no-pack", action="store_true", help="Skip running tools/iq_pack.py / tools/dflash2_pack.py")
    ap.add_argument("--dry-run", action="store_true", help="Show what setup would do without writing or building")
    args = ap.parse_args()

    vendor, gpu_name, vram_gib, cc, gpu_count = detect_gpus()
    cuda_ver = detect_cuda_version() if vendor == "nvidia" else None
    ram_gib = detect_ram_gib()
    preset, arch_label, bin_rel = pick_preset(cc)
    low_vram = (0.0 < vram_gib <= 4.5)
    low_ram = (0.0 < ram_gib <= 20.0)
    interactive = args.model is None and args.model_path is None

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
        print("  Build:  AMD ROCm / HIP (see docs/AMD_HIP.md — build with -DSTRATA_ENABLE_HIP=ON)")
    else:
        print(f"  Build:  {preset} [{arch_label}]")
    if low_vram:
        print("  Tier:   4 GB Low-VRAM profile (auto low_vram_profile + lazy 262K KV enabled)")
    print("=" * 68)

    if vendor == "amd" and not args.no_build and not args.dry_run:
        print("\nAMD GPU detected. CUDA presets do not apply; build with:")
        print("  cmake -S . -B build/hip -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON")
        print("  cmake --build build/hip --target strata")
        print("Re-run slender_setup.py with --no-build after building to generate configs/launchers.")
        return 0

    cuda_ok = check_cuda_toolkit_compat(cc, cuda_ver)

    choice = args.model
    if not choice:
        print("\nChoose what to set up:\n")
        if low_vram:
            print("  1) Qwen4-35B-A3B       (4 GB/16 GB: GSQ-RCO IQ2_S or 40/60 Mixed + DFlash2 Q4_0, lazy 262K KV)")
            print("  4) MiniCPM5-15B-A2.5B  (4 GB/16 GB: Q4_K_M / IQ4_XS + 25 GGML quants + DSpark)")
        else:
            print("  1) Qwen4-35B-A3B       (up to 1M context · in-process vision · MTP / DFlash2 · 4 GB–4× GPU)")
            print("  4) MiniCPM5-15B-A2.5B  (25 GGML quants incl. Pure Q8_0 / Q4_K_M · DSpark · 4–16 GB GPU)")
        print("  2) Qwen3.6-35B-A3B     (262K context · 12 GB+ GPU, 32 GB RAM)")
        print("  3) Inkling-2-Mini      (Native NVFP4 + 24 GGUF quants · DSpark · 262K PagedSparseKV)")
        print("  5) Gemma 4 26B-A4B     (64K–256K context · Q8_0 MTP · in-process vision · 12 GB+ GPU)")
        print("  6) Qwen3.8-Flash-Next  (SSD-streamed IQ3_S · MTP / DFlash2 · 12 GB+ GPU, 32 GB RAM)")
        print("  7) Build SlenderEngine binary only\n")
        pick = input("Enter 1-7 [1]: ").strip() or "1"
        mapping = {
            "1": "qwen4", "2": "qwen36", "3": "inkling2",
            "4": "minicpm5", "5": "gemma4", "6": "flashnext", "7": "build-only",
        }
        choice = mapping.get(pick)
        if not choice:
            print(f"Invalid choice: {pick}")
            return 2

    if choice == "build-only":
        if not cuda_ok and not args.dry_run:
            return 1
        return 0 if build_engine(preset, args.dry_run) else 1

    if not args.no_build and not (ROOT / bin_rel).exists():
        if not cuda_ok and not args.dry_run:
            return 1
        if not build_engine(preset, args.dry_run):
            return 1

    tokenizer_hint = ""
    if choice == "qwen4":
        default_gguf = (
            "models/Qwen4-35B-A3B-IQ2_S-00001-of-00002.gguf"
            if low_vram
            else "models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
        )
        mpath = prompt_model_path(default_gguf, "Qwen4-35B-A3B GGUF (shard 1)", args.model_path, interactive)
        default_pack = "pack/qwen4-4gb-mixed" if args.cold_gguf else ("pack/qwen4-iq2s" if low_vram else "pack/qwen4-ud-q4km")
        pack_dir = prompt_model_path(default_pack, "Qwen4 pack output directory", args.pack_dir, interactive)
        cold_gguf = args.cold_gguf
        if low_vram and not cold_gguf and interactive:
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
        df2_pack = args.dflash2_pack
        df2_src = args.dflash2_src
        if not df2_pack and not df2_src and interactive:
            df2_src = prompt_optional(
                "Optional DFlash2 drafter safetensors dir/file or .pack (recommended for 4 GB VRAM)",
                None,
                interactive,
            )
            if df2_src and df2_src.endswith(".pack"):
                df2_pack, df2_src = df2_src, None

        if df2_src and not df2_pack:
            df2_pack = str(Path(pack_dir) / "dflash2-q4_0.pack")
            if not args.no_pack:
                if not run_dflash2_pack(df2_src, df2_pack, args.dflash2_config, args.dry_run):
                    print("Warning: DFlash2 packing failed; continuing without DFlash2.")
                    df2_pack = None

        if not args.no_pack and not (ROOT / pack_dir / "native_experts.txt").exists():
            if args.dry_run or Path(mpath).exists() or (ROOT / mpath).exists():
                run_qwen4_pack(mpath, pack_dir, cold_gguf, args.hot_profile, args.hot_frac, args.dry_run)
            else:
                print(f"\nNote: {mpath} does not exist yet. After downloading, build the pack with:")
                extra = f" --cold-gguf {cold_gguf} --hot-profile {args.hot_profile} --hot-frac {args.hot_frac}" if cold_gguf else ""
                print(f"  python3 tools/iq_pack.py --gguf {mpath} --out {pack_dir} --compat-bf16{extra}")

        gpu_arg = args.gpu
        if not gpu_arg and gpu_count >= 2 and interactive:
            default_gpus = ",".join(str(i) for i in range(min(gpu_count, 4)))
            ans = input(f"Detected {gpu_count} GPUs. GPU IDs to use [{default_gpus} or 0 for single GPU]: ").strip()
            gpu_arg = ans or default_gpus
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
            "pack": pack_dir,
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
        tok_dir = f"{pack_dir}/tokenizer"
        _, _, cli_l, web_l = write_configs_and_launchers(
            "qwen4", "Qwen4-35B-A3B", "qwen4exp", "qwen4-35b-a3b", cfg, tok_dir, bin_rel, args.port, args.dry_run
        )
        if multi_gpu:
            print("Tip: see examples/config.qwen4-2gpu.json and examples/config.qwen4-4gpu.json for tuned multi-GPU presets.")
        elif low_vram:
            print("Tip: see examples/config.qwen4-4gb-16gb-iq2s.json and examples/config.qwen4-4gb-16gb-mixed.json.")
    elif choice == "qwen36":
        mpath = prompt_model_path("models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf", "Qwen3.6-35B-A3B GGUF", args.model_path, interactive)
        cfg = {
            "model": mpath,
            "max-context": 262144 if (ram_gib >= 28 or ram_gib == 0) else 32768,
            "kv": "q8_0",
            "mtp": 2,
            "vram-budget": "auto",
            "gpu": args.gpu or "0",
        }
        tok_dir = "pack/qwen36/tokenizer"
        tokenizer_hint = f"python3 tools/strata_tokenizer.py --gguf {mpath} --out pack/qwen36"
        _, _, cli_l, web_l = write_configs_and_launchers(
            "qwen36", "Qwen3.6-35B-A3B", "qwen35moe", "qwen3.6-35b-a3b", cfg, tok_dir, bin_rel, args.port, args.dry_run
        )
    elif choice == "inkling2":
        mpath = prompt_model_path("models/inkling2-mini-native", "Inkling-2-Mini safetensors folder or GGUF", args.model_path, interactive)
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
        tokenizer_hint = f"python3 tools/strata_tokenizer.py {src_flag} {mpath} --out pack/inkling2"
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
        tokenizer_hint = f"python3 tools/strata_tokenizer.py --gguf {mpath} --out pack/minicpm5"
        _, _, cli_l, web_l = write_configs_and_launchers(
            "minicpm5", "MiniCPM5-15B-A2.5B", "minicpm5_moe", "minicpm5-15b", cfg, tok_dir, bin_rel, args.port, args.dry_run
        )
    elif choice == "gemma4":
        mpath = prompt_model_path("models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf", "Gemma 4 26B-A4B GGUF", args.model_path, interactive)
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
        tokenizer_hint = f"python3 tools/strata_tokenizer.py --gguf {mpath} --out pack/gemma4"
        _, _, cli_l, web_l = write_configs_and_launchers(
            "gemma4", "Gemma 4 26B-A4B", "gemma4", "gemma-4-26b-a4b", cfg, tok_dir, bin_rel, args.port, args.dry_run
        )
    else:  # flashnext
        pack_dir = prompt_model_path("pack/full", "Qwen3.8-Flash-Next pack folder", args.pack_dir or args.model_path, interactive)
        cfg = {
            "pack": pack_dir,
            "max-context": 262144,
            "kv": "int8",
            "gpu": args.gpu or "0",
        }
        tok_dir = f"{pack_dir}/tokenizer"
        _, _, cli_l, web_l = write_configs_and_launchers(
            "flashnext", "Qwen3.8-Flash-Next", "qwen4exp", "qwen3.8-flash-next", cfg, tok_dir, bin_rel, args.port, args.dry_run
        )

    print("\nAll set!")
    print(f"  - Web UI & OpenAI/Anthropic/Codex API (http://127.0.0.1:{args.port}):  ./{web_l.name}")
    print(f"  - Direct CLI / benchmark (--bench-pp 512 --bench-tg 128): ./{cli_l.name} --bench-pp 512 --bench-tg 128")
    if tokenizer_hint and not (ROOT / tok_dir / "vocab.json").exists():
        print(f"  - Note: `python -m server` reads GGUF tokenizers directly; to export standalone tokenizer files run:\n      {tokenizer_hint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
