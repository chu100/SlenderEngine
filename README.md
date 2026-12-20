# SlenderEngine

**Run large open-weight MoE and hybrid-attention models fast on real consumer and workstation GPUs — from 4 GB laptops to 16 GB desktops, RTX 20 / V100 cards, and 2×–4× multi-GPU rigs.**

SlenderEngine ships **one `slenderengine` / `slenderengine.exe` binary** that auto-detects **5 model families** — Qwen4-35B-A3B / Qwen3.8-Flash-Next, NemoChonk-Nano-95B-A7B, Inkling-2-Mini, MiniCPM5-15B-A2.5B and Gemma 4 26B-A4B — directly from GGUF, `safetensors`, or a NemoChonk snapshot directory with its packed expert bank. It includes **in-process multi-GPU tensor parallelism (`--tp 2/4/auto`, Qwen4 / Flash-Next)** on both **Linux and Windows MSVC + WDDM**, pairs lossless speculative decoding (**MTP**, **DFlash2**, **DSpark**) with overlapped GPU/RAM/NVMe expert streaming and native **`--kv nvfp4`** (`-45%` KV VRAM vs `int8`), and keeps full numerical accuracy on by default. The fastest way in is the one-command setup — see [Quick Start](#quick-start): it builds, packs, optionally mirrors the experts to a second SSD, and writes ready-to-run launchers.

**Supported GPUs:**
- **NVIDIA CUDA (Linux & Windows):** RTX 50 (`sm_120a`, CUDA 13.0+, native FP4 MMA) · RTX 40 (`sm_89`, TensorBridge) · RTX 30 (`sm_86`) · RTX 20 & GTX 16xx (`sm_75`, incl. **4 GB GTX 1650**) · Tesla V100 (`sm_70`, **CUDA 12.8 required**) + mixed `V100 + P100` (`sm_60;70`) · 2×–4× matched & **mismatched** multi-GPU (`--tp auto` built into the single binary)
- **AMD Radeon (ROCm/HIP — Linux & Windows 11):** RDNA4 (`gfx1200/1201`), RDNA3 (`gfx1100/1101/1102`), RDNA2 (`gfx1030/1031/1032` incl. **RX 6600** native Wave 1–4 HIP kernels, zero `libhipblaslt` deps by default), Strix Halo (`gfx1151`), MI50 (`gfx906`), plus opt-in HIP builds for Inkling-2, MiniCPM5, Gemma 4 & Vision — see [docs/AMD_HIP.md](docs/AMD_HIP.md)

[Supported Models](#supported-models) · [Which Setup Fits My PC?](#which-setup-fits-my-pc) · [Quick Start](#quick-start) · [Web UI & API](#web-ui--openai--anthropic--codex-api) · [DFlash2 & Speculative Decoding](#dflash2--speculative-decoding) · [Benchmarks](#speed--benchmarks) · [CLI & Configs](#configuration--cli) · [Docs Index](docs/README.md)

---

## Supported Models

One `slenderengine` binary detects the model architecture automatically from your GGUF, `safetensors` or NemoChonk snapshot directory (`slenderengine --families` prints every compiled family; the 5-family build prints `qwen4exp inkling2 minicpm5_moe gemma4 nemochonk`):

| Model Family | Formats & Quants | Vision / Drafter | Max Tested Context | Top Measured Speed |
|---|---|---|---|---|
| **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** / **Qwen3.8-Flash-Next** (`qwen4exp`) | Qwen4: `Q8_0`, `UD-Q4_K_M`, standard mixed `gate != up` GGUFs (`Q4_K_M`, `Q5_K_M`, `Q6_K`, `IQ3_M`), `IQ1_S`–`IQ4_XS`, `NVFP4`, **40/60 Mixed v6** · Flash-Next: `IQ3_S`, `Q2_0`, `IQ2_XS` SSD-streamed | In-process 0-MiB Vision (`--mmproj`) · **MTP** & **DFlash2** · native **`--kv nvfp4`** (`-45%` KV VRAM) | **1M** (`2.23 GiB/card` TP4 `--kv nvfp4` · 256K `1.41 GiB` single-GPU · lazy 262K on 4 GB/16 GB); Flash-Next **262K** | **135.7–147.1 tok/s** (1× RTX 5060 Ti 16 GB, `UD-Q4_K_M`) · **61.6–67.1 tok/s** (4 GB/16 GB IQ2_S/Mixed) · **245.6 tok/s** (2× TP2) · **320.4–391.7 tok/s** (4× TP4) · Flash-Next **44.1 tok/s** · **2,881 tok/s** 50K read (RTX 4070 Ti 12 GB) |
| **[NemoChonk-Nano-95B-A7B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)** (`nemochonk`) | Hugging Face snapshot (`params.json` + `tekken.json`, four `consolidated-*-of-00004.safetensors` shards) + packed `nc_experts.bank` (47,915,728,896 B = 44.625 GiB) | None — **Day-0 greedy, text only** (no vision, MTP or speculative decoding) | **4,096** | **2.6–3.0 tok/s** decode · **2.2–2.4 tok/s** prefill (RTX 4070 Ti 12 GB, 32 GB DDR5-6000, Windows 11) |
| **Inkling-2-Mini** (`inkling2`) | Native **NVFP4** `safetensors` + **24 GGML GGUF quants** | **DSpark** (`--drafter auto --spec 8`) | **262K** (`--sparse-kv --sparse-topk 16384`) | **156.9 tok/s** · **5,514 tok/s** 4K read (RTX 5060 Ti 16 GB) |
| **MiniCPM5-15B-A2.5B** (`minicpm5_moe`) | **All 25 GGML quants** (`Q2_0`..`Q8_0`, `IQ1`..`IQ4`, `MXFP4`, `NVFP4`) | **DSpark** (`--drafter auto --spec 8`) | **32K** (512K extended) | **145.7 tok/s** (Pure `Q8_0`, 16 GB) · 4 GB GTX 1650 non-TC supported (`Q4_K_M` / `IQ4_XS`) |
| **Gemma 4 26B-A4B** (`gemma4`) | `UD-Q4_K_M`, `Q4_K`–`Q8_0` GGUF | In-process 0-MiB Vision (`--mmproj`) · **MTP** (`--mtp`, auto `--mtp-q4` on `<=16 GiB`) · Speed Pack (`NQ=4` shared-KV, `ADAPT_FETCH=2`) | **64K–256K** (CUDA Graphs) | **96.7 tok/s** plain · **127.5 tok/s** w/ MTP · **3,260 tok/s** prefill (RTX 5060 Ti 16 GB) |

See [docs/MODELS_QUICKREF.md](docs/MODELS_QUICKREF.md) for the full per-family flag and quantization matrix, and [docs/models/NEMOCHONK.md](docs/models/NEMOCHONK.md) for the NemoChonk Day-0 guide (bank packing, expert flags, dual-SSD, measured numbers).

---

## Which Setup Fits My PC?

| Hardware Tier | Recommended Models & Quants | Ready Preset / Guide |
|---|---|---|
| **4 GB VRAM / 16 GB RAM** (GTX 1650 `sm_75`, RTX 3050 4 GB `sm_86`) | **Qwen4-35B-A3B** (`GSQ-RCO IQ2_S` or **40% Hot `UD-Q4_K_M` + 60% Cold `IQ2_S`** + `DFlash2 Q4_0`, auto `low_vram_profile`, lazy 16K-chunked 262K `--kv int8`), **MiniCPM5-15B** (`Q4_K_M`/`IQ4_XS`) | [`config.qwen4-4gb-16gb-iq2s.json`](examples/config.qwen4-4gb-16gb-iq2s.json) · [`config.qwen4-4gb-16gb-mixed.json`](examples/config.qwen4-4gb-16gb-mixed.json) · [4 GB Guide](docs/HARDWARE_GUIDES.md#4-gb-vram--16-gb-ram-gtx-1650--rtx-3050-4-gb) |
| **8–10 GB VRAM** (RTX 4060, RTX 3080 10 GB, RTX 2060–2080) | **Qwen4-35B-A3B** (`UD-Q4_K_M`, 128K `--kv-resident 20480`), **Inkling-2-Mini** (`--vram-budget 5.0`/`7.0`), **MiniCPM5-15B** (`Q4_K_M`/`Q6_K`) | [`config.qwen4-8gb-128k.json`](examples/config.qwen4-8gb-128k.json) · [`config.qwen4-rtx20.json`](examples/config.qwen4-rtx20.json) · [8–10 GB Guide](docs/HARDWARE_GUIDES.md#810-gb-vram-rtx-4060--rtx-3080-10-gb--rtx-20-series) |
| **12–16 GB VRAM** (RTX 4070 Ti, RTX 5060 Ti 16 GB, RTX 3060 12 GB, RTX 4080/5080) | **Qwen4-35B-A3B**, **Qwen3.8-Flash-Next**, **Inkling-2-Mini**, **MiniCPM5-15B**, **Gemma 4 26B-A4B** (`UD-Q4_K_M`–`Q8_0` / `NVFP4`, 64K–256K ctx, 1M Qwen4) · **NemoChonk-Nano-95B-A7B** (Day-0; measured on a 12 GB card with 32 GB RAM: 8,001–8,400 MiB VRAM peak) | [`config.qwen4-12gb-16gb.json`](examples/config.qwen4-12gb-16gb.json) · [`config.qwen4.json`](examples/config.qwen4.json) · [12–16 GB Guide](docs/HARDWARE_GUIDES.md#1216-gb-vram-rtx-4070-ti--rtx-5060-ti--rtx-3060-12-gb) · [NemoChonk guide](docs/models/NEMOCHONK.md) |
| **RTX 20-series / GTX 16xx (`sm_75`)** | First-class Turing Tensor Cores on RTX 20; non-TC SIMT safety on GTX 16xx | `cmake --preset cuda-sm75` · [`config.qwen4-rtx20.json`](examples/config.qwen4-rtx20.json) · [RTX 20 / GTX 16 Guide](docs/HARDWARE_GUIDES.md#rtx-20-series--gtx-16xx-sm_75-turing) |
| **Tesla V100 16/32 GB (`sm_70` Volta)** | First-class Volta WMMA & `m8n8k4` fast paths (all 19 opts default-ON) — **requires CUDA 12.8** | `cmake --preset cuda-sm70-volta` · [`config.qwen4-v100.json`](examples/config.qwen4-v100.json) · [V100 Guide](docs/HARDWARE_GUIDES.md#tesla-v100-sm_70-volta--cuda-128-required) |
| **2×–4× Multi-GPU (Matched & Mismatched — Linux & Windows)** | **Qwen4-35B-A3B** (`UD-Q4_K_M` / `Q8_0` / mixed `gate != up` GGUFs): **single binary** `--tp auto` / `--tp 2` / `--tp 4` + `--tp-weights auto\|w0,w1,...` + `--kv nvfp4` (multi-arch fatbins `-DSLENDER_SPLIT_ARCHS="86;120"` for e.g. RTX 5060 Ti 16 GB + RTX 3060 12 GB, TP2/TP4 LoRA, automatic Windows WDDM `FNX_CUDA_MEMOP`). `--tp` works only for **Qwen4 / Flash-Next**; every other family is single-GPU. | [`config.qwen4-2gpu.json`](examples/config.qwen4-2gpu.json) · [`config.qwen4-4gpu.json`](examples/config.qwen4-4gpu.json) · [Multi-GPU Guide](docs/HARDWARE_GUIDES.md#multi-gpu-2x--4x) · [MULTI_GPU.md](docs/MULTI_GPU.md) |
| **AMD RX 6600 (`gfx1032`) & RDNA2–4 (Linux & Windows 11)** | **Qwen4-35B-A3B** (`UD-Q4_K_M` w/ Wave 1–4 native RDNA HIP kernels, zero `libhipblaslt` DLLs, `--kv nvfp4`, auto `SLENDER_HC_Q8` + `bf16` GDN) + opt-in HIP builds for Inkling-2, MiniCPM5, Gemma 4 & Vision | [RX 6600 Guide](docs/HARDWARE_GUIDES.md#amd-rx-6600-gfx1032--windows-11--linux) · [AMD_HIP.md](docs/AMD_HIP.md) |

---

## Quick Start

### Do I need a pack?

| Model family | Pack required? | What it means |
|---|---|---|
| **Inkling 2 Mini**, **MiniCPM5-15B-A2.5B**, **Gemma 4 26B-A4B** (`inkling2`, `minicpm5`, `gemma4`) | **No** | Runs directly from the GGUF or native checkpoint directory. No `iq_pack` or `nc_pack_bank` step. |
| **Qwen4-35B-A3B / Qwen3.8-Flash-Next** (`qwen4`, `flashnext`) | **Opt-in** | Direct GGUF load is the default when the model fits in VRAM + RAM. Enable the full pack (`iq_pack` / `experts.bin`) for SSD streaming (`--ssd` / `--ssd2`) or when using DFlash2. |
| **NemoChonk-Nano-95B-A7B** (`nemochonk`) | **Required** | `nc_experts.bank` (exactly `47,915,728,896` B = 44.625 GiB for the real 95B) is required for 4K-aligned NVMe streaming on 12 GB-class cards. Setup checks free space and runs `nc_pack_bank` automatically when it is missing. |

### Quick start (recommended)

- **Windows:** double-click [`START.bat`](START.bat).
- **Linux / macOS:** run `./start.sh`.
- **Check your PC first (any OS):** `python tools/slender_setup.py --check` prints GPU/VRAM, RAM, free disk, the built binary status, and which of the five models fit right now.

The bootstrapper reuses a repo-local `.venv`, installs the small setup UI dependencies from `tools/requirements-setup.txt` when needed, and opens the full-screen Textual wizard. If Textual is unavailable or the terminal is not a real one, it uses the numbered-prompt `--plain` fallback. Missing tools are installed only after you confirm; nothing is silent. Wizard progress is saved in `slender_setup_state.json` (git-ignored) so closing mid-run can resume cleanly.

```bash
# 1. Clone and run the check or the wizard (pick your model from the menu, or pass --model <name>)
git clone https://github.com/rafid-dev/SlenderEngine.git && cd SlenderEngine
python tools/slender_setup.py --check
python tools/slender_setup.py              # numbered menu; add --tui for the full-screen wizard

# 2. Launch the browser Web UI + OpenAI / Anthropic / Codex API (http://127.0.0.1:8080), or a direct CLI benchmark
./run-qwen4-web.sh     # Web UI (web/) + /v1/chat/completions, /v1/messages, /v1/responses
./run-qwen4-cli.sh     # Direct CLI / benchmark launcher
```

Requirements: CMake 3.24+, Ninja, an NVIDIA CUDA Toolkit matching your GPU (see Supported GPUs), Python 3, and a fast drive with room for the model and any pack you opt into.

Short manual equivalents if you prefer not to use a launcher:

```bash
# HTTP server + Web UI (the engine binary is auto-discovered under build/<preset>/)
python -m server -m <model.gguf> --port 8080

# NemoChonk bank (required for NVMe streaming): build once, then launch
build/<preset>/nc_pack_bank "<snapshot_dir>" "<bank_path>/nc_experts.bank"
python -m server -m "<snapshot_dir>" --ssd "<bank_path>/nc_experts.bank" --port 8080

# Direct engine CLI / benchmark
slenderengine --model <model.gguf> --ctx 65536 --bench-pp 512 --bench-tg 128
```

> **Windows (MSVC + CUDA, single-GPU & multi-GPU TP):** Open **"x64 Native Tools Command Prompt for VS 2022"** first, then run `python tools\slender_setup.py` from the `SlenderEngine` folder. Setup builds with the preset for your GPU (`win-msvc-cuda-sm75` for RTX 20 / GTX 16xx, `win-msvc-cuda-sm89` for RTX 40, `win-msvc-cuda-native` otherwise; RTX 30 / RTX 50 use `cuda-sm86` / `cuda-sm120`); the launchers are `.bat` files (`run-qwen4-web.bat`, `run-qwen4-cli.bat`, ...). Multi-GPU TP (`--tp 2`, `--tp 4`, `--tp auto`, **Qwen4 / Flash-Next only**) is **built directly into `slenderengine.exe`** by default on CUDA (`SLENDER_BUILD_SPLIT=ON`, `SLENDER_BUILD_SPLIT_EMBEDDED=ON`) with zero separate `-split-*` binaries needed. For mismatched GPUs (e.g., **RTX 5060 Ti 16 GB + RTX 3060 12 GB**), configure with `-DCMAKE_CUDA_ARCHITECTURES="86;120a" -DSLENDER_SPLIT_ARCHS="86;120"`.

**What setup does, per family** (`--model` skips the menu; `--no-build` skips the build; `--no-pack` skips automatic packing — including the NemoChonk mirror copy — and prints the manual commands; `--dry-run` prints the plan and writes nothing; `--check` prints the fit readout and exits; `--tui` / `--plain` choose the wizard or fallback; `--no-install` never offers tool installs). Prompts appear only in an interactive terminal; in a script or CI the wizard uses the flags you pass or its defaults:

- **NemoChonk (`--model nemochonk`):** builds `slender` + `nc_pack_bank`; prompts for the snapshot directory and a bank path; checks for ~45 GiB free; runs `nc_pack_bank` if the bank is missing or not the exact 47,915,728,896-byte size; optionally copies the bank to a second SSD (`--ssd2`) and wires `--ssd`/`--ssd2`; writes the preset + launchers. The bank is required for 4K-aligned NVMe streaming on 12 GB-class cards.
- **Qwen4 / Flash-Next (`--model qwen4` / `--model flashnext`):** builds `slender` and loads directly from the GGUF by default. The full pack is opt-in: `--ssd`/`--ssd2` (SSD offload), `--pack`, `--pack-dir`, `--cold-gguf`, or a DFlash2 source/pack. When opted in it runs `tools/iq_pack.py` (and `tools/dflash2_pack.py` for a DFlash2 source) if the pack is missing, can copy the pack/expert files to a second SSD for striping, and writes the preset + launchers.
- **Inkling 2 Mini / MiniCPM5-15B-A2.5B / Gemma 4 (`--model inkling2` / `minicpm5` / `gemma4`):** no pack step needed; writes the preset + launchers (with the family's VRAM/RAM budget flags where they apply).
- **Build only (`--model build-only`):** builds `slender` + `nc_pack_bank` and stops.

> **Launchers and config files:** setup writes `config-<model>.json`, `server-<model>.json`, `run-<model>-cli` and `run-<model>-web`. For NemoChonk the generated `config-nemochonk.json` holds only the model (`model`/`ctx`/`max-context`) and the launcher passes `--ssd "<bank>"` (and `--ssd2 "<bank2>"` when given) as real CLI arguments; the engine's `--config` parser also accepts the bank/RAM/placement flags now, and `python -m server` plus saved presets forward the NemoChonk flags directly.

> **Fast-build defaults:** `SLENDER_BUILD_TESTS=OFF` (pass `-DSLENDER_BUILD_TESTS=ON` for `ctest`) and `SLENDER_FAST_BUILD=ON` (auto-wires `sccache`/`ccache`, `nvcc --threads=0`, and `mold`/`lld` on Linux) keep builds fast out of the box. `nc_pack_bank` is a standard target, so it does not need tests enabled. See [docs/SOURCE_INSTALL.md](docs/SOURCE_INSTALL.md) for all CUDA and AMD HIP build commands.

<details>
<summary><strong>Manual commands (if you prefer to run each step yourself)</strong></summary>

<br>

```bash
# Build the engine and the NemoChonk bank packer.
# Binaries: build/<preset>/slenderengine[.exe] and build/<preset>/nc_pack_bank[.exe]
cmake --preset cuda-native
cmake --build --preset cuda-native --target slender nc_pack_bank
# Windows: cmake --preset win-msvc-cuda-native; cmake --build --preset win-msvc-cuda-native --target slender nc_pack_bank

# Pack the NemoChonk routed-expert bank (real 95B only; exactly 44.625 GiB = 47,915,728,896 B;
# ~2-3 min measured on: RTX 4070 Ti 12 GB, i7-14700KF, 32 GB DDR5-6000, two NVMe, Windows 11)
build/cuda-native/nc_pack_bank "<snapshot_dir>" "<bank_path>/nc_experts.bank"
# Windows: build\win-msvc-cuda-native\nc_pack_bank.exe "<snapshot_dir>" "<bank_path>\nc_experts.bank"

# Qwen4 / Flash-Next run directly from the GGUF by default. Opt in to the full pack only for SSD
# streaming or DFlash2 (pass shard 1; --compat-bf16 keeps zero-copy GGUF streaming):
python tools/iq_pack.py --gguf <shard1.gguf> --out pack/qwen4 --compat-bf16
# Optional DFlash2 drafter (~380 MiB VRAM): python tools/dflash2_pack.py <dflash2 dir> pack/qwen4-dflash2-q4_0.pack --q4_0 --q4_0-selector

# Launch the HTTP server + Web UI (default port 8080). The server auto-discovers build/<preset>/slenderengine;
# pass --bin-dir build/<preset> only if you built somewhere else.
python -m server -m "<snapshot_dir>" --ssd "<bank_path>/nc_experts.bank" --port 8080                 # NemoChonk
python -m server -m <shard1.gguf> --port 8080                                                      # Qwen4 / Flash-Next (direct)
python -m server -m <shard1.gguf> --pack pack/qwen4 --ssd D:\ssd1 --ssd2 E:\ssd2 --port 8080        # Qwen4 / Flash-Next (SSD pack)
# For Qwen4 / Flash-Next two-drive striping, D:\ssd1 and E:\ssd2 must each hold the same expert payload
# (experts.bin, or the matching GGUF shard files); the wizard copies it for you.
```

</details>

<details>
<summary><strong>All CMake build presets (CUDA 12.8 Volta, Turing, Ampere, Ada, Blackwell, Windows)</strong></summary>

<br>

| Preset | Platform | CUDA Arch | Notes |
|---|---|---|---|
| `cuda-native` | Linux / Windows | `native` | Auto-detects the GPU installed in this PC |
| `cuda-sm70-volta` | Linux / Windows | `70` | **Tesla V100 / Titan V — requires CUDA Toolkit 12.8** (CUDA 13 dropped `sm_70`) |
| `cuda-sm75` | Linux / Windows | `75` | RTX 2060/2070/2080/2080 Ti, GTX 1650/1660, T4 |
| `cuda-sm86` | Linux / Windows | `86` | RTX 3050/3060/3070/3080/3090 |
| `cuda-sm89` | Linux / Windows | `89` | RTX 4060/4070/4070 Ti/4080/4090 |
| `cuda-sm120` | Linux / Windows | `120a` | RTX 5060 Ti/5070/5080/5090 (requires CUDA 13.0+) |
| `win-msvc-cuda-native` | Windows | `native` | MSVC + Ninja from VS 2022 x64 Native Tools prompt |
| `win-msvc-cuda-sm75` | Windows | `75` | Windows RTX 20 / GTX 1650 4 GB |
| `win-msvc-cuda-sm89` | Windows | `89` | Windows RTX 40 series (alias: `win-sm89`) |
| `multi-arch` | Linux / Windows | `89;120a` | Single binary for Ada + Blackwell (CUDA 13.0+) |

Compiled binary location: `build/<preset>/slenderengine`; the NemoChonk bank packer is `build/<preset>/nc_pack_bank` (a standard target — no test build needed). `python -m server` auto-discovers `build/<preset>/` (and `build/<preset>/Release/`), so `--bin-dir` is optional. Never omit `-DSLENDER_ENABLE_CUDA=ON` on manual CMake builds (presets enable CUDA and `Release` automatically).

</details>

---

## Web UI & OpenAI / Anthropic / Codex API

> [!IMPORTANT]
> **`slenderengine --serve` is NOT an HTTP server.** It is the internal headless stdin/stdout worker (`READY` / `GEN` / `GENI` / `BGEN` line protocol) supervised by the async Python HTTP server (`server/`).
>
> To start the **browser Web UI (`web/`) and OpenAI / Anthropic / Codex HTTP API** (default port **`8080`**), run **`python -m server`** (or the `run-<model>-web.sh/.bat` launcher generated by `tools/slender_setup.py`). `--port` belongs to `python -m server` only; the engine has no `--port`.

### The 5-flag happy path

Every family starts from the same five ideas. The server warns once and drops any family flag that does not apply instead of silently ignoring it:

| Flag | Purpose | By family |
|---|---|---|
| `--model` / `-m` | What to load | A GGUF file, a native checkpoint directory (`config.json` + `.safetensors`, e.g. Inkling 2 Mini), or a NemoChonk snapshot directory (`params.json` + `tekken.json`). The engine CLI also accepts `--native`. |
| `--ctx` | Context length; alias of `--max-context` | `python -m server` takes an integer token count (`--ctx 262144`); the engine CLI also accepts `-c 262k` / `--ctx 262k`. NemoChonk was measured at `--ctx 4096`. |
| `--ram` / `--vram-budget` | The model's big memory budget | `--ram` / `--ram-cache-gib <GiB>` = NemoChonk pinned host-RAM expert cache (`0` = pure SSD streaming; auto when omitted — see [NEMOCHONK.md](docs/models/NEMOCHONK.md)). `--vram-budget` / `--expert-vram <GiB\|auto>` = Inkling 2 Mini / MiniCPM5 VRAM budget. Gemma 4 uses `--reserve-mib` / `--host-cap` (its `--vram-reserve-mib` is mapped to `--reserve-mib`). Qwen4 / Flash-Next keep `--resident-budget-gib`, `--ram-keep-gib` and `--vram-reserve-mib`. |
| `--ssd` / `--ssd2` | Put experts on a drive | NemoChonk: bank **file** paths (`--ssd <bank>`; optional `--ssd2 <bank2>` is a full copy of the bank). Qwen4 / Flash-Next: two expert **directories**, mapped to the engine's `--ssd-stripe <dir1>,<dir2>` when both are given (each must hold the same `experts.bin` or matching GGUF shard files; `--ssd` alone warns that it has no effect; `--ssd-stripe <dir1>,<dir2>` is also first-class on the server). Inkling 2 Mini / MiniCPM5 / Gemma 4: not applicable — they run from their GGUF or native checkpoint, so `--ssd`/`--ssd2` are warned about and dropped. |
| `--port` | HTTP port for the Web UI + API | `python -m server` only (default `8080`). The engine has no `--port`. |

- `--tp 2/4/auto` works only for **Qwen4 / Flash-Next**; every other family is single-GPU. `--tp > 1` or `--tp auto` on another family fails with a clear error telling you to drop `--tp` and pick a card with `--gpu`.
- `--batch > 1` on a single-slot family (NemoChonk, Inkling 2 Mini, MiniCPM5, Gemma 4): the engine reports `INFO batch_slots=1`, and the server clamps to 1 with a `[warn]` line and sends solo `GEN` (never a `BGEN` the engine would reject).
- NemoChonk is Day-0: greedy, text only, one slot, no vision/MTP/speculative decoding. `--kv`, `--lora`, `--draft`, `--spec`, `--pack` and other Qwen4-only flags are warned about and dropped by the server; `--pack` tells you to use `--model <snapshot_dir>` + `--ssd`. `--tp` is not supported at all (see above). `--ram`, `--host-embed`/`--no-host-embed` and `--vram-slots` work through the server too.
- On Qwen4 / Flash-Next, when `--conversation-cache-mib` is not set and `--park` is `ram`/`both`, the server passes an explicit conversation-cache cap sized from available host RAM (0 below 12 GiB, 2 GiB on 16–24 GB-class machines, 4 GiB on 32 GB+) instead of letting the engine's auto value grow to 8 GiB. An explicit `--conversation-cache-mib` still wins; `--park off`/`--park ssd` keep 0.

### Direct launch examples

```bash
# NemoChonk-Nano-95B-A7B: snapshot directory + packed expert bank file
# (the server auto-discovers build/<preset>/slenderengine; pass --bin-dir build/<preset> only if needed)
python -m server -m "<snapshot_dir>" --ssd "<bank_path>/nc_experts.bank" --ctx 4096 --port 8080

# Qwen4-35B-A3B / Qwen3.8-Flash-Next: GGUF shard 1 + packed experts; two expert directories become --ssd-stripe <dir1>,<dir2>
python -m server -m <shard1.gguf> --pack pack/qwen4 --ssd D:\ssd1 --ssd2 E:\ssd2 --ctx 262144 --port 8080

# Gemma 4 26B-A4B: GGUF + its own memory knobs (--reserve-mib / --host-cap); assistant MTP via --mtp
python -m server -m models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf --ctx 65536 --kv q8_0 --port 8080

# Inkling-2-Mini (native checkpoint dir) / MiniCPM5-15B: GGUF or native dir + VRAM budget; DSpark via --drafter
python -m server -m models/inkling2-mini-native --ctx 262144 --vram-budget 9.0 --port 8080
python -m server -m models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf --ctx 32768 --vram-budget auto --port 8080

# Model-directory discovery: --model-dir lists GGUF files AND native checkpoint directories (config.json + .safetensors,
# and NemoChonk params.json snapshots) — e.g. models/ holding Qwen4-35B-A3B, Qwen3.8-Flash-Next, NemoChonk-Nano-95B-A7B,
# Inkling-2-Mini, MiniCPM5-15B-A2.5B and Gemma 4 26B-A4B. Multi-GPU TP (--tp) is Qwen4 / Flash-Next only.
python -m server --model-dir models/ --gpu 0,1 --tp auto --tp-weights auto --lora adapters/style.gguf:0.8 --port 8080

# Or start from a saved preset file generated by tools/slender_setup.py
python -m server --presets-file server-qwen4.json --preset qwen4 --port 8080
```

- **Web UI (`web/`):** Built-in **Model Switcher** (scans `--model-dir` — GGUF files plus native checkpoint directories (`config.json` + `.safetensors`, and NemoChonk `params.json` snapshots) — with automatic sibling `mmproj`/`pack`/`ple`/`dflash`/`lora` detection and live Load/Unload/Restart), **Presets** manager, **Split Settings** panel (engine launch flags, sampling parameters, and system prompts), live decode speedometer (`tok/s`), context-usage ring, reasoning effort selector, native checkpoint & Inkling-2-Mini control-tag support, NemoChonk's Tekken v15 tokenizer / Mistral v15 chat template, and drag-and-drop **in-process CUDA vision** (`0 MiB` VRAM at rest).
- **API Endpoints:** OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/models`; Anthropic `/v1/messages`, `/v1/messages/count_tokens`; Codex `/v1/responses`; plus `/health`, `/metrics`, `/props`, `/slots`, `/v1/status` (with structured `vision` & `context` blocks), and `/v1/presets` / `/v1/engine/*` admin routes.
- See [docs/SERVING_AND_WEBUI.md](docs/SERVING_AND_WEBUI.md) for the full `python -m server` CLI flag table (`--ctx`, `--ssd`/`--ssd2`, `--ram`, `--vram-budget`, `--drafter`, `--mtp`, `--spec-min-p`, `--draft-fallback`, `--extra-arg`, etc.), preset JSON schema, `--batch` / `SLENDER_COALESCE_PREFILL`, `--lora`, `--tp`, and Bearer/`x-api-key` auth.

---

## DFlash2 & Speculative Decoding

SlenderEngine supports three lossless speculative drafters (every accepted token is verified against the target model):

| Drafter | Supported Models | Best For | Key Flags |
|---|---|---|---|
| **MTP** (built-in or Assistant GGUF) | Qwen4, Flash-Next, Gemma 4 | High VRAM (8–16 GB+), multi-user `--batch-mtp` | Qwen4 / Flash-Next: `--mtp <shard1.gguf> --mtp-q4 head --mtp-draft-vocab en --spec 4 --spec-min-p 0.5`<br>Gemma 4: `--mtp <assistant-Q8_0.gguf> --draft-n 4 --draft-pmin 0.25` |
| **DFlash2** (compact block drafter) | **Qwen4-35B-A3B**, Qwen3.8-Flash-Next | **4 GB VRAM** (`Q4_0` uses only `~380 MiB` VRAM!), fast long-context/structured decode | `--draft dflash2 --draft-pack <file.pack> --draft-fallback none --spec 6 --draft-conf 0.5` |
| **DSpark** (native drafter) | **Inkling-2-Mini**, **MiniCPM5-15B** | Default lossless speedup on Inkling-2 & MiniCPM-5 | `--drafter auto --spec 8` (or `--dspark <path>`) |

**On `python -m server`:** `--draft <pack>` stays the DFlash2 pack flag for Qwen4 / Flash-Next; `--drafter auto --spec 8` is first-class for Inkling 2 Mini / MiniCPM5 (the server maps `--draft` to `--drafter` for those two families); Gemma 4's assistant drafter is `--mtp <path>` (its `--draft`/`--drafter`/`--spec` are warned about and dropped); NemoChonk has no speculative decoding on Day 0. `--tp 2/4/auto` is Qwen4 / Flash-Next only.

**Packing a DFlash2 drafter (`tools/dflash2_pack.py`):**

```bash
# Compact Q4_0 + Q4_0 selector (~380 MiB VRAM). Works even if RadixArk/Qwen4-35B-A3B-Dflash2 has no config.json!
python3 tools/dflash2_pack.py \
  models/RadixArk/Qwen4-35B-A3B-Dflash2 \
  pack/qwen4-dflash2-q4_0.pack \
  --q4_0 --q4_0-selector

# Optional overrides: --config <local_config.json>  --target-layers "1,10,19,28,37"  --source "RadixArk/Qwen4-35B-A3B-Dflash2"
```

Full DFlash2, MTP, DSpark, and **Mixed Per-Expert Quant v6** (`tools/iq_pack.py --cold-gguf --hot-profile --hot-frac`) instructions live in [docs/DFLASH2_AND_SPECULATIVE.md](docs/DFLASH2_AND_SPECULATIVE.md).

---

## Speed & Benchmarks

All numbers below were **measured on real hardware** (no estimates). Click any model to expand full measurements.

<details>
<summary><strong>Qwen4-35B-A3B</strong> — 4 GB/16 GB (61.6–67.1 tok/s) · 1× 16 GB (135.7–147.1 tok/s Q4, 75.3 Q8) · 2× TP2 (245.6) · 4× TP4 (320.4)</summary>

<br>

#### 4 GB VRAM / 16 GB RAM Budget Tier (262K `--kv int8 --kv-resident 4096` + `DFlash2 Q4_0`, auto `low_vram_profile`)

| Pack / Quant | Pure Engine VRAM | System RAM | `50K` Decode | `100K` Decode | Quality vs `UD-Q4_K_M` |
|---|---:|---:|---:|---:|---|
| **GSQ-RCO `IQ2_S`** | **2.21 GiB** | **9.39 GiB** (0% NVMe) | **67.13 tok/s** | **66.74 tok/s** | TF-KL `0.0556` |
| **Mixed 40% `UD-Q4_K_M` + 60% `IQ2_S` (v6)** | **2.21–2.23 GiB** | **9.5 GiB** (auto `T=4`) | **61.62 tok/s** | **64.47 tok/s** | **3.7× lower KL** (`0.0150`, TF Top-1 `95.8%`, Top-5 `100%`) |

#### Single-GPU Results (1× RTX 5060 Ti 16 GB, `--kv int8`)

| Workload | Quant | Measured Speed | Notes / Quality |
|---|---|---:|---|
| Single user, plain (`c=1`) | `UD-Q4_K_M` | **81.8 tok/s** | 3.35× llama.cpp (`24.4 tok/s`) · Bit-exact |
| Single user + MTP (`c=1`) | `UD-Q4_K_M` | **135.7–147.1 tok/s** | `65%` accept, `2.50 tok/round` · Bit-exact |
| 12 GB / 8 GB GPU budget + MTP (`c=1`) | `UD-Q4_K_M` | **120.2 / 86.4 tok/s** | 32 GB RAM budget · zero OOM · Bit-exact |
| Prompt read (`4K`, `pp4080`) | `UD-Q4_K_M` | **3,519–3,875 tok/s** | `16K` ctx · Bit-exact |
| Multi-user (`12` chats, 16 GB / 12 GB) | `UD-Q4_K_M` | **286.8 / 196.3 tok/s** | Continuous batching · Bit-exact |
| Single user, plain / + MTP (`Q8` / compact `Q4`) | `Q8_0` | **43.4 / 58.6 / 75.3 tok/s** | Cold first turn **86.8 tok/s** · Bit-exact |
| Prompt read (`4K`, `pp4080`) | `Q8_0` | **2,415.5 tok/s** | Bit-exact |
| Multi-user (`4` / `8` / `12` chats) | `Q8_0` | **95.0 / 178.3 / 187.4 tok/s** | **219+ tok/s** shared prefix · Bit-exact |
| In-process GPU vision (`mmproj-F16`) | `F16` | **23 ms** (256 px) / **216 ms** (1024 px) | 0 MiB VRAM at rest |

#### Multi-GPU Results (2× & 4× RTX 5060 Ti 16 GB, `--kv int8`)

| Setup | Quant | `c=1` + MTP | `4K` Prompt Read | Multi-User Throughput | Notes |
|---|---|---:|---:|---:|---|
| **2× GPUs (TP2, P2P)** | `UD-Q4_K_M` | **245.6 tok/s** | **4,666 tok/s** | — | Non-P2P fallback: `217.7 tok/s` |
| **4× GPUs (TP4, P2P)** | `Q8_0` | **287.3 tok/s** | **4,870 tok/s** | **400.4 tok/s** (`c=8`) | `33.0 ms` TTFT · non-P2P: `212.9` / `310.8` |
| **4× GPUs (TP4, P2P)** | `UD-Q4_K_M` | **320.4 tok/s** | **5,005 tok/s** | **501.0 tok/s** (`c=8`) | `30.9 ms` TTFT · Bit-exact |
| **4× GPUs (PP4, 100% VRAM)** | `Q8_0` | **141.5–143.0 tok/s** | **3,393 tok/s** | **703.4 tok/s** (`c=12`) | 256K full-VRAM residency |

</details>

<details>
<summary><strong>Gemma 4 26B-A4B</strong> — 96.7 tok/s plain · 127.5 tok/s w/ Q8_0 MTP · 3,260 tok/s prefill · In-process Vision</summary>

<br>

Measured on **1× RTX 5060 Ti 16 GB (`sm_120`, Linux)**, `UD-Q4_K_M`, `--kv q8_0` (`>= 1,024 MiB` free VRAM):

| Mode | `1K–2K` Decode | `64K` Decode | Prefill (`pp512` / `pp2048` / `pp8192` / `pp16384`) | Quality |
|---|---:|---:|---:|---|
| **Default (CUDA Graphs + FlashDecoding + SLRU + TC Prefill)** | **96.7 tok/s** | **94.0 tok/s** | **3,084–3,260 / 3,021 / 2,822 / 2,593 tok/s** | **quality gate passed (top-1 1.000, 66/66)** |
| **Default + Q8_0 Assistant MTP (`--mtp`)** | **127.5 tok/s** | **113.9 tok/s** | **3,084–3,260 tok/s** | **Lossless 65/65 greedy parity** |
| Simulated 12 GB VRAM (`--reserve-mib 5120`, PCIe x8) | **51.5** plain · **55.7** MTP | — | **1,737 tok/s** (`pp2048`) | Lossless |

- **In-process Vision (0 MiB VRAM at rest):** Pass `--mmproj <mmproj-F16.gguf>` (or place it beside the model and pass `--vision` / `--image <file.png>`).
- **Do not pass `--fast`:** Full speed (CUDA Graphs, TC prefill, bit-plane head, MTP) is already ON by default; legacy `--fast` is deprecated and ignored with a warning.

</details>

<details>
<summary><strong>NemoChonk-Nano-95B-A7B</strong> — Day-0 on a 12 GB card · 2.6–3.0 tok/s decode · 2.2–2.4 tok/s prefill · 44.625 GiB expert bank</summary>

<br>

Measured on **Windows 11 (RTX 4070 Ti 12 GB, i7-14700KF, 32 GB DDR5-6000, two NVMe SSDs, CUDA 13.4 sm_89)**, `NemoChonk-Nano-95B-A7B-Preview` snapshot of 2026-12-18, greedy, `--ctx 4096`, `SLENDER_NC_HOST_EMBED=1`, `SLENDER_NC_RAM_CACHE_GIB=8` (full details in [docs/models/NEMOCHONK.md](docs/models/NEMOCHONK.md)):

| Metric | Measured |
|---|---|
| Bank pack (`nc_pack_bank`) | 47,915,728,896 B (44.625 GiB); **121.5 s** loop / **129.3 s** end to end (0.37 GiB/s) |
| Load (spawn → `nemochonk: opened`) | **94.4 s** for the Prompt A `--n 96` run; 96–101 s across the other warm runs; 118.3 s on the first run ever |
| Prefill | **2.2–2.4 tok/s** (29 tokens in 12.1–13.0 s, token by token) |
| Decode | **2.6–3.0 tok/s** (24 tokens in 8.3 s; 46 tokens in 15.3 s) |
| VRAM peak (`nvidia-smi`) | **8,001–8,400 MiB** total on a 12,282 MiB card (desktop baseline 621–868 MiB) |
| Host RAM | ~**9.5 GiB** anonymous (8 GiB pinned RAM cache + 1.5 GiB host embeddings); peak working set 11,675 MiB during load; post-load working set ~10.0 GiB |

Day-0 limits: token-by-token prefill (no chunking or batching), greedy only, one slot, no vision / MTP / speculative decoding. The bank is packed once; a repack takes ~2–3 minutes and 44.625 GiB free.

</details>

<details>
<summary><strong>Inkling-2-Mini</strong> — Native NVFP4 + 24 GGUF quants · up to 156.9 tok/s · 262K PagedSparseKV</summary>

<br>

Measured on **RTX 5060 Ti 16 GB (`sm_120`, Linux)** using native NVFP4 `safetensors` (12/12 bit-exact):

| Task | Prompt Read | Plain (`--spec 1`) | DSpark (`--spec 8`) |
|---|---:|---:|---:|
| Coding / JSON (`4K` ctx) | **5,513.6 tok/s** | 67.5–74.8 tok/s | **126.4–156.9 tok/s** |
| `50K` Copy / Reasoning | **3,900–3,943 tok/s** | 52.8 tok/s | **51.1–62.3 tok/s** |
| 12 GB (`--vram-budget 9.0`) / 10 GB (`7.0`) / 8 GB (`5.0`) | — | 27.8 / 19.1 / 10.4 tok/s | **40.3 / 28.7 / 14.9 tok/s** |

Also supports **24 GGML GGUF quant types** (`Q4_K_M`, `IQ4_XS`, `Q8_0`, etc.) and `--sparse-kv --sparse-topk 16384` (tokens, auto-converted to 64-token pages) with `--inkling-sparse-kv-fmt q8_q4|q8_q8|q4_q4|nvfp4|f32`.

</details>

<details>
<summary><strong>MiniCPM5-15B-A2.5B</strong> — All 25 GGML quants · up to 145.7 tok/s (Q8_0, 16 GB) + 4 GB GTX 1650 path</summary>

<br>

Measured on **RTX 5060 Ti 16 GB (`sm_120`, Linux)** using Pure `Q8_0` GGUF (5/5 bit-exact):

| Task | Plain (`--spec 1`) | DSpark (`--spec 8`) |
|---|---:|---:|
| Reasoning / Coding | 109.5–109.7 tok/s | **142.8–145.7 tok/s** |
| `4K` Context | — | **92.6 tok/s** |
| `12 GB` GPU limit (`Q8_0`) | 12.9 tok/s | **32.0 tok/s** |
| Prompt Read (`4K`) | **7,351.5 tok/s** | — |

On **4–8 GB GPUs** (including **4 GB GTX 1650 `sm_75` non-TC**), use `Q4_K_M` / `IQ4_XS` (all 25 GGML quant types supported on GPU, CPU, and DSpark) with `--vram-budget 3.0` (4 GB) or `auto`.

</details>

<details>
<summary><strong>Qwen3.8-Flash-Next</strong> — SSD-streamed IQ3_S · 44.1 tok/s · 2,881 tok/s 50K read (RTX 4070 Ti 12 GB)</summary>

<br>

Measured on **Windows 11 (RTX 4070 Ti 12 GB, 32 GB DDR5)**, `IQ3_S`, `--kv int8`, 262K context (see [docs/models/PERFORMANCE.md](docs/models/PERFORMANCE.md)): **42.8–44.1 tok/s** short answers, **36.6–43.0 tok/s** after 50K prompt, **2,864–2,881 tok/s** 50K prompt read.

</details>

---

## Configuration & CLI

### Zero-Config CLI, LoRA, In-Process Vision & `--help-env`

Run directly with zero config file — SlenderEngine auto-sizes KV streaming, expert caching, prefill chunks, and sibling `*mmproj*.gguf` vision discovery, and prints a 1-line `slenderengine: auto: ...` summary at startup. NemoChonk auto-sizes its pinned host-RAM expert cache from available RAM and picks host vs VRAM embedding from free VRAM (`nemochonk: host_embed: auto ...` and `nemochonk: RAM cache: auto ...` lines; details in [docs/models/NEMOCHONK.md](docs/models/NEMOCHONK.md)):

```bash
# Zero-config serve worker (shorthand -m, --draft <pack>, -c 262k; add --kv nvfp4 for -45% KV VRAM)
slenderengine --serve -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --draft pack/qwen4-dflash2-q4_0.pack -c 262k --kv nvfp4

# Stack dense + 3D MoE GGUF LoRA adapters (repeatable; works on single-GPU and TP2/TP4 with 0.00 ms overhead when unused)
slenderengine -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --lora adapter.gguf:0.8 --bench-pp 512 --bench-tg 128

# Mismatched or matched multi-GPU (Linux & Windows): single binary --tp auto / --tp 2 / --tp 4 (Qwen4 / Flash-Next only)
slenderengine --gpu 0,1 --tp auto --kv nvfp4 -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --draft pack/qwen4-dflash2-q4_0.pack -c 262k

# NemoChonk-Nano-95B-A7B engine CLI: snapshot dir + packed bank (+ optional second bank on a second SSD).
# --tokens is a comma-separated list of Tekken token IDs; use python -m server for chat.
slenderengine --model "<snapshot_dir>" --ssd "<bank_path>/nc_experts.bank" --ctx 4096 --tokens <comma-separated ids> --n 128 --stop-eos

# Print all canonical SLENDER_* environment variables
slenderengine --help-env
```

- **Native `--kv nvfp4` (alias `--kv fp4`):** Works across single-GPU CUDA/HIP, multi-GPU TP2/TP4, RAM/SSD `--park` snapshots, and the Web UI. Cuts KV VRAM **`-45%` vs `int8`** (`1.41 GiB` for 256K single-GPU = **`+645` hot VRAM expert slots**; `0.95 GiB/card` TP2 256K; **`2.23 GiB/card` TP4 1M** = `-5.50 GiB` total) with **better KL than `int8`** on Qwen4-35B-A3B (`9.42e-3` vs `1.16e-2`), zero Hadamard rotation, and fused sigmoid gate ON. Multi-arch Phase 2 fast prefill delivers **`+8.2%` faster 64K prefill than `int8`** on Blackwell `sm_120a` (native FP4 MMA), Ada `sm_89` TensorBridge (`f16.e4m3.e4m3.f16`), Ampere `sm_80/86` IMMA, and full HIP / RX 6600 support.
- **Standard mixed `gate != up` GGUFs:** Standard `llama.cpp` `Q4_K_M`, `Q5_K_M`, `Q6_K`, and `IQ3_M` GGUFs (including `nokeepai/Qwen4-35B-A3B-Unbound-GGUF`) work out of the box on both single-GPU (`tools/iq_pack.py --compat-bf16`, 100% zero-copy GGUF streaming) and multi-GPU TP.
- **In-process Vision (`libslender_vision`, 0 MiB VRAM at rest):** Works everywhere on CUDA (and opt-in on HIP via `-DSLENDER_HIP_VISION=ON`) — auto-discovers sibling `*mmproj*.gguf` (or pass `--mmproj <path>`, opt out with `--no-mmproj`) and runs in-process over `GENI`/`BGENI` under `python -m server` with no separate `slender-vision` executable or 2 GiB VRAM reserve. See [docs/VISION.md](docs/VISION.md).

Save engine flags in a flat JSON file (keys are CLI flags without `--`; keys starting with `//` or `_` are comments). **Any CLI flag passed after `--config` overrides the JSON file across all 5 model families.** A `--config` file may carry only flags the engine accepts; the engine's parser now accepts NemoChonk's bank/RAM/placement flags (`ssd`, `ssd2`, `bank`, `bank2`, `ram-cache-gib`, `ram`, `host-embed`, `no-host-embed`, `vram-slots`) too, while the setup-generated NemoChonk launcher still passes its `--ssd`/`--ssd2` values as real CLI arguments.

```bash
# Direct CLI benchmark using an example preset (override paths on the CLI)
slenderengine --config examples/config.qwen4-12gb-16gb.json \
  --pack pack/qwen4-ud-q4km \
  --model models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --mtp models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --bench-pp 512 --bench-tg 128

# 4 GB VRAM / 16 GB RAM Qwen4 (Mixed 40% UD-Q4_K_M + 60% IQ2_S + DFlash2 Q4_0)
slenderengine --config examples/config.qwen4-4gb-16gb-mixed.json --bench-pp 512 --bench-tg 128

# Gemma 4 26B-A4B with Q8_0 MTP + in-process Vision (0 MiB VRAM at rest)
slenderengine --model models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf \
  --mtp models/mtp-gemma-4-26B-A4B-it-Q8_0.gguf \
  --mmproj models/mmproj-F16.gguf --ctx 65536 --kv q8_0 --bench-pp 512 --bench-tg 128

# Inkling-2-Mini (NVFP4 dir or GGUF + DSpark + 262K PagedSparseKV, topk in tokens)
slenderengine --model models/inkling2-mini-native \
  --ctx 262144 --sparse-kv --sparse-topk 16384 --drafter auto --spec 8 --bench-pp 512 --bench-tg 128

# MiniCPM5-15B-A2.5B (Q4_K_M on 4-8 GB or Q8_0 on 12-16 GB + DSpark)
slenderengine --model models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
  --drafter auto --spec 8 --vram-budget auto --bench-pp 512 --bench-tg 128
```

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ERR_CONNECTION_REFUSED` in browser on `:8080` | `slenderengine --serve` is only the stdin/stdout engine worker. Launch the Web UI/HTTP server with `python -m server -m <model> --port 8080` (or `./run-<model>-web.sh`); `<model>` is a GGUF file, a native checkpoint directory, or a NemoChonk snapshot directory. |
| `SlenderEngine binary not found` when starting `python -m server` | Build for your GPU (`cmake --preset ...`) so the binary lands in `build/<preset>/slenderengine`; the server auto-discovers `build/<preset>/`, or pass `--bin-dir <dir>`. |
| `no kernel image available` / `compute_70` build error | Build with the preset matching your GPU (`cuda-native`, `cuda-sm75`, `cuda-sm86`, `cuda-sm89`, `cuda-sm120`, or **`cuda-sm70-volta` with CUDA 12.8** for V100 — CUDA 13 dropped `sm_70`). |
| `cmake -S . -B build` did not build `slenderengine` | Use `cmake --preset cuda-native` (or pass `-DSLENDER_ENABLE_CUDA=ON`). |
| Windows MSVC build says compiler not found or runs slowly | Build from **"x64 Native Tools Command Prompt for VS 2022"** using a `win-msvc-cuda-*` preset (always Release). |
| Missing Qwen4 shard 2 (Unsloth split) | Pass `--ple-gguf path/to/engram.gguf_file` directly, or stamp shard 2 with `python3 tools/stamp_gguf_split.py`. |
| `dflash2_pack.py` missing `config.json` on RadixArk Qwen4 | Fixed: `tools/dflash2_pack.py` auto-derives Qwen4 geometry from `model.safetensors` headers (or accepts `--config` / `--target-layers` / `--source`). |
| NemoChonk: `primary bank open failed`, `bank size mismatch`, or `second bank size mismatch` | `--ssd` (or `SLENDER_NC_BANK`) must point at a full `nc_experts.bank` written by `nc_pack_bank` (exactly 47,915,728,896 B = 44.625 GiB); `--ssd2`/`SLENDER_NC_BANK2` must be a full copy of the same bank. Re-run `nc_pack_bank` if the pack was partial and check the path. |
| Server warns `--ssd alone has no effect for Qwen4 / Flash-Next` | Two-drive striping for Qwen4 / Flash-Next needs both directories: `--ssd <dir1> --ssd2 <dir2>`, each holding the same `experts.bin` (or matching GGUF shard files); the setup wizard copies them for you. Drop `--ssd` to use one drive. |
| Server prints `[warn] --xxx is not supported for <family>; ignoring it` | That flag belongs to another family, so the server warns once and drops it instead of silently ignoring it. NemoChonk: `--ram`/`--ram-cache-gib`, `--ssd`/`--ssd2`, `--host-embed`/`--no-host-embed`, `--vram-slots`; Inkling 2 Mini / MiniCPM5: `--vram-budget`/`--expert-vram`, `--drafter`; Gemma 4: `--reserve-mib`, `--host-cap`, `--mtp`; `--tp` is Qwen4 / Flash-Next only. |
| `--tp` fails on a non-Qwen4 model | `--tp 2/4/auto` works only for Qwen4 / Flash-Next; every other family is single-GPU. Drop `--tp` and pick a card with `--gpu <id>` if needed. |
| Qwen4 MTP shows ~0% acceptance | Pass `--mtp <shard1.gguf>` in addition to `--spec 4 --mtp-q4 head` (or switch to `--draft dflash2 --draft-pack <pack>`). |
| `slenderengine` rejects a key in `config.json` | Keys are CLI flag names without `--`; only flags the engine accepts belong in a `--config` file (for NemoChonk, the bank/RAM flags go on the command line); comments must start with `//` or `_`. |

---

## Documentation & Credits

- **Core Guides:** [Docs Index](docs/README.md) · [Hardware Guides (4 GB → 4× GPU, RTX 20, V100)](docs/HARDWARE_GUIDES.md) · [DFlash2, MTP, DSpark & Mixed Quant](docs/DFLASH2_AND_SPECULATIVE.md) · [In-Process Vision](docs/VISION.md) · [Serving, Web UI & OpenAI API](docs/SERVING_AND_WEBUI.md) · [Models & CLI Quick Reference](docs/MODELS_QUICKREF.md) · [Benchmarks](docs/BENCHMARKS.md)
- **Engineering Notes:** [Quality Testing](docs/models/QUALITY.md) · [Paged Experts](docs/PAGED_EXPERTS.md) · [NemoChonk-Nano-95B-A7B Day-0](docs/models/NEMOCHONK.md) · [AMD HIP](docs/AMD_HIP.md) · [Architecture & Fork History](FORK.md)
- **Credits:** SlenderEngine is an independent CUDA inference engine originally forked from the upstream project (see [LICENSE](LICENSE)) (`c62d5e3`); multi-GPU split execution (`src/split/`) builds on **sFNX** (`third_party/sfnx/`), GGUF & quant formats follow [llama.cpp](https://github.com/ggml-org/llama.cpp), and paged-expert overlap / SLRU designs are inspired by [SGLang](https://github.com/sgl-project/sglang).
- **License:** [MIT](LICENSE) (model weights carry their own licenses).
