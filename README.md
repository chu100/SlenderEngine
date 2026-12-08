# SlenderEngine

**Run large open-weight MoE and hybrid-attention models fast on real consumer and workstation GPUs — from 4 GB laptops to 16 GB desktops, RTX 20 / V100 cards, and 2×–4× multi-GPU rigs.**

SlenderEngine ships **one unified `slenderengine` / `slenderengine.exe` binary** that auto-detects **5 model families** (plus Qwen3.8-Flash-Next) directly from GGUF or `safetensors` checkpoints, includes **in-process multi-GPU tensor parallelism (`--tp 2/4/auto`)** on both **Linux and Windows MSVC + WDDM**, pairs lossless speculative decoding (**MTP**, **DFlash2**, **DSpark**) with overlapped GPU/RAM/NVMe expert streaming and native **`--kv nvfp4`** (`-45%` KV VRAM vs `int8`), and keeps full numerical accuracy on by default.

**Supported GPUs:**
- **NVIDIA CUDA (Linux & Windows):** RTX 50 (`sm_120a`, CUDA 13.0+, native FP4 MMA) · RTX 40 (`sm_89`, TensorBridge) · RTX 30 (`sm_86`) · RTX 20 & GTX 16xx (`sm_75`, incl. **4 GB GTX 1650**) · Tesla V100 (`sm_70`, **CUDA 12.8 required**) + mixed `V100 + P100` (`sm_60;70`) · 2×–4× matched & **mismatched** multi-GPU (`--tp auto` built into the single binary)
- **AMD Radeon (ROCm/HIP — Linux & Windows 11):** RDNA4 (`gfx1200/1201`), RDNA3 (`gfx1100/1101/1102`), RDNA2 (`gfx1030/1031/1032` incl. **RX 6600** native Wave 1–4 HIP kernels, zero `libhipblaslt` deps by default), Strix Halo (`gfx1151`), MI50 (`gfx906`), plus opt-in HIP builds for all 5 model families & vision — see [docs/AMD_HIP.md](docs/AMD_HIP.md)

[Supported Models](#supported-models) · [Which Setup Fits My PC?](#which-setup-fits-my-pc) · [Quick Start](#quick-start) · [Web UI & API](#web-ui--openai--anthropic--codex-api) · [DFlash2 & Speculative Decoding](#dflash2--speculative-decoding) · [Benchmarks](#speed--benchmarks) · [CLI & Configs](#configuration--cli) · [Docs Index](docs/README.md)

---

## Supported Models

One `slenderengine` binary detects the model architecture automatically from your GGUF or `safetensors` checkpoint (`slenderengine --families` prints every compiled family):

| Model Family | Formats & Quants | Vision / Drafter | Max Tested Context | Top Measured Speed |
|---|---|---|---|---|
| **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** (`qwen4exp`) | `Q8_0`, `UD-Q4_K_M`, standard mixed `gate != up` GGUFs (`Q4_K_M`, `Q5_K_M`, `Q6_K`, `IQ3_M`), `IQ1_S`–`IQ4_XS`, `NVFP4`, **40/60 Mixed v6** | In-process 0-MiB Vision (`--mmproj`) · **MTP** & **DFlash2** · native **`--kv nvfp4`** (`-45%` KV VRAM) | **1M** (`2.23 GiB/card` TP4 `--kv nvfp4` · 256K `1.41 GiB` single-GPU · lazy 262K on 4 GB/16 GB) | **135.7–147.1 tok/s** (1× Q4) · **61.6–67.1 tok/s** (4 GB/16 GB IQ2_S/Mixed) · **245.6 tok/s** (2× TP2) · **320.4–391.7 tok/s** (4× TP4) |
| **Gemma 4 26B-A4B** (`gemma4`) | `UD-Q4_K_M`, `Q4_K`–`Q8_0` GGUF | In-process 0-MiB Vision (`--mmproj`) · **MTP** (`--mtp`, auto `--mtp-q4` on `<=16 GiB`) · Speed Pack (`NQ=4` shared-KV, `ADAPT_FETCH=2`) | **64K–256K** (CUDA Graphs) | **96.7 tok/s** plain · **127.5 tok/s** w/ MTP · **3,260 tok/s** prefill (RTX 5060 Ti 16 GB) |
| **[Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)** (`qwen35moe`) | `UD-Q4_K_M`, K-quants, I-quants GGUF | Pre-encoded SVE1 (`--emb`) · built-in **MTP** (`--mtp 2`) | **262K** (RAM-paged KV on 12 GB) | **134 tok/s** · **~4,500 tok/s** 50K read (RTX 4070 Ti 12 GB) |
| **Inkling-2-Mini** (`inkling2`) | Native **NVFP4** `safetensors` + **24 GGML GGUF quants** | **DSpark** (`--drafter auto --spec 8`) | **262K** (`--sparse-kv --sparse-topk 16384`) | **156.9 tok/s** · **5,514 tok/s** 4K read (RTX 5060 Ti 16 GB) |
| **MiniCPM5-15B-A2.5B** (`minicpm5_moe`) | **All 25 GGML quants** (`Q2_0`..`Q8_0`, `IQ1`..`IQ4`, `MXFP4`, `NVFP4`) | **DSpark** (`--drafter auto --spec 8`) | **32K** (512K extended) | **145.7 tok/s** (Pure `Q8_0`, 16 GB) · 4 GB GTX 1650 non-TC supported (`Q4_K_M` / `IQ4_XS`) |
| **Qwen3.8-Flash-Next** (`qwen4exp`) | `IQ3_S`, `Q2_0`, `IQ2_XS` SSD-streamed | **MTP** & **DFlash2** | **262K** | **44.1 tok/s** · **2,881 tok/s** 50K read (RTX 4070 Ti 12 GB) |

See [docs/MODELS_QUICKREF.md](docs/MODELS_QUICKREF.md) for the full per-family flag and quantization matrix.

---

## Which Setup Fits My PC?

| Hardware Tier | Recommended Models & Quants | Ready Preset / Guide |
|---|---|---|
| **4 GB VRAM / 16 GB RAM** (GTX 1650 `sm_75`, RTX 3050 4 GB `sm_86`) | **Qwen4-35B-A3B** (`GSQ-RCO IQ2_S` or **40% Hot `UD-Q4_K_M` + 60% Cold `IQ2_S`** + `DFlash2 Q4_0`, auto `low_vram_profile`, lazy 16K-chunked 262K `--kv int8`), **MiniCPM5-15B** (`Q4_K_M`/`IQ4_XS`) | [`config.qwen4-4gb-16gb-iq2s.json`](examples/config.qwen4-4gb-16gb-iq2s.json) · [`config.qwen4-4gb-16gb-mixed.json`](examples/config.qwen4-4gb-16gb-mixed.json) · [4 GB Guide](docs/HARDWARE_GUIDES.md#4-gb-vram--16-gb-ram-gtx-1650--rtx-3050-4-gb) |
| **8–10 GB VRAM** (RTX 4060, RTX 3080 10 GB, RTX 2060–2080) | **Qwen4-35B-A3B** (`UD-Q4_K_M`, 128K `--kv-resident 20480`), **Inkling-2-Mini** (`--vram-budget 5.0`/`7.0`), **MiniCPM5-15B** (`Q4_K_M`/`Q6_K`) | [`config.qwen4-8gb-128k.json`](examples/config.qwen4-8gb-128k.json) · [`config.qwen4-rtx20.json`](examples/config.qwen4-rtx20.json) · [8–10 GB Guide](docs/HARDWARE_GUIDES.md#810-gb-vram-rtx-4060--rtx-3080-10-gb--rtx-20-series) |
| **12–16 GB VRAM** (RTX 4070 Ti, RTX 5060 Ti 16 GB, RTX 3060 12 GB, RTX 4080/5080) | All 5 models (`UD-Q4_K_M`–`Q8_0` / `NVFP4`, 64K–256K ctx, 1M Qwen4) | [`config.qwen4-12gb-16gb.json`](examples/config.qwen4-12gb-16gb.json) · [`config.qwen4.json`](examples/config.qwen4.json) · [12–16 GB Guide](docs/HARDWARE_GUIDES.md#1216-gb-vram-rtx-4070-ti--rtx-5060-ti--rtx-3060-12-gb) |
| **RTX 20-series / GTX 16xx (`sm_75`)** | First-class Turing Tensor Cores on RTX 20; non-TC SIMT safety on GTX 16xx | `cmake --preset cuda-sm75` · [`config.qwen4-rtx20.json`](examples/config.qwen4-rtx20.json) · [RTX 20 / GTX 16 Guide](docs/HARDWARE_GUIDES.md#rtx-20-series--gtx-16xx-sm_75-turing) |
| **Tesla V100 16/32 GB (`sm_70` Volta)** | First-class Volta WMMA & `m8n8k4` fast paths (all 19 opts default-ON) — **requires CUDA 12.8** | `cmake --preset cuda-sm70-volta` · [`config.qwen4-v100.json`](examples/config.qwen4-v100.json) · [V100 Guide](docs/HARDWARE_GUIDES.md#tesla-v100-sm_70-volta--cuda-128-required) |
| **2×–4× Multi-GPU (Matched & Mismatched — Linux & Windows)** | **Qwen4-35B-A3B** (`UD-Q4_K_M` / `Q8_0` / mixed `gate != up` GGUFs): **unified single binary** `--tp auto` / `--tp 2` / `--tp 4` + `--tp-weights auto\|w0,w1,...` + `--kv nvfp4` (multi-arch fatbins `-DSTRATA_SPLIT_ARCHS="86;120"` for e.g. RTX 5060 Ti 16 GB + RTX 3060 12 GB, TP2/TP4 LoRA, automatic Windows WDDM `FNX_CUDA_MEMOP`) | [`config.qwen4-2gpu.json`](examples/config.qwen4-2gpu.json) · [`config.qwen4-4gpu.json`](examples/config.qwen4-4gpu.json) · [Multi-GPU Guide](docs/HARDWARE_GUIDES.md#multi-gpu-2x--4x) · [MULTI_GPU.md](docs/MULTI_GPU.md) |
| **AMD RX 6600 (`gfx1032`) & RDNA2–4 (Linux & Windows 11)** | **Qwen4-35B-A3B** (`UD-Q4_K_M` w/ Wave 1–4 native RDNA HIP kernels, zero `libhipblaslt` DLLs, `--kv nvfp4`, auto `STRATA_HC_Q8` + `bf16` GDN) + opt-in HIP builds for Inkling-2, MiniCPM5, Gemma 4 & Vision | [RX 6600 Guide](docs/HARDWARE_GUIDES.md#amd-rx-6600-gfx1032--windows-11--linux) · [AMD_HIP.md](docs/AMD_HIP.md) |

---

## Quick Start

Go from clone to running in **3 commands**:

```bash
# 1. Clone and build for your local NVIDIA GPU (requires CMake 3.24+, Ninja, CUDA Toolkit)
git clone https://github.com/rafid-dev/SlenderEngine.git && cd SlenderEngine
cmake --preset cuda-native && cmake --build --preset cuda-native --target strata

# 2. Generate configs + launchers (auto-detects your GPU/VRAM/RAM and runs iq_pack / dflash2_pack if needed)
python3 tools/slender_setup.py

# 3. Launch the browser Web UI & OpenAI / Anthropic / Codex API (http://127.0.0.1:8080) OR run a direct CLI benchmark
./run-qwen4-web.sh                                 # Web UI (web/) + /v1/chat/completions, /v1/messages, /v1/responses
# python3 -m server -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --draft pack/qwen4-dflash2-q4_0.pack --max-context 262144
# ./run-qwen4-cli.sh --bench-pp 512 --bench-tg 128 # Direct CLI benchmark
```

> **Windows (MSVC + CUDA, single-GPU & multi-GPU TP):** Open **"x64 Native Tools Command Prompt for VS 2022"** first, then run `cmake --preset win-msvc-cuda-native && cmake --build --preset win-msvc-cuda-native --target strata` (or `win-msvc-cuda-sm75` / `win-msvc-cuda-sm89`), then `python tools\slender_setup.py`. Multi-GPU TP (`--tp 2`, `--tp 4`, `--tp auto`) is **built directly into `slenderengine.exe`** by default on CUDA (`STRATA_BUILD_SPLIT=ON`, `STRATA_BUILD_SPLIT_EMBEDDED=ON`) with zero separate `-split-*` binaries needed. For mismatched GPUs (e.g., **RTX 5060 Ti 16 GB + RTX 3060 12 GB**), configure with `-DCMAKE_CUDA_ARCHITECTURES="86;120a" -DSTRATA_SPLIT_ARCHS="86;120"`.
>
> **Fast-build defaults:** `STRATA_BUILD_TESTS=OFF` (pass `-DSTRATA_BUILD_TESTS=ON` for `ctest`) and `STRATA_FAST_BUILD=ON` (auto-wires `sccache`/`ccache`, `nvcc --threads=0`, and `mold`/`lld` on Linux) keep builds fast out of the box. See [docs/SOURCE_INSTALL.md](docs/SOURCE_INSTALL.md) for all CUDA and AMD HIP build commands.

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

Compiled binary location: `build/<preset>/slenderengine` (with a `strata` alias beside it). Never omit `-DSTRATA_ENABLE_CUDA=ON` on manual CMake builds (presets enable CUDA and `Release` automatically).

</details>

---

## Web UI & OpenAI / Anthropic / Codex API

> [!IMPORTANT]
> **`slenderengine --serve` is NOT an HTTP server.** It is the headless stdin/stdout worker (`READY` / `GEN` / `GENI` / `BGEN` line protocol) supervised by the async Python HTTP server (`server/`).
>
> To start the **browser Web UI (`web/`) and OpenAI / Anthropic / Codex HTTP API** (default port **`8080`**), run **`python -m server`** (or the `run-<model>-web.sh/.bat` launcher generated by `tools/slender_setup.py`):

```bash
# Direct launch (reads the GGUF tokenizer/chat template automatically; sibling *mmproj*.gguf & pack/ auto-detected)
python -m server -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --draft pack/qwen4-dflash2-q4_0.pack --max-context 262144 --port 8080

# Multi-GPU tensor-parallel (--tp 2, 3, 4, or auto + --tp-weights), stacked LoRAs (incl. TP2/TP4), and model-directory discovery
python -m server --model-dir models/ --gpu 0,1 --tp auto --tp-weights auto --lora adapters/style.gguf:0.8 --port 8080

# Native safetensors directory (e.g. Inkling-2-Mini — reads HF config.json + tokenizer.json + Inkling2 control-tag parser automatically)
python -m server -m models/inkling2-mini-native --inkling-kv q8_0 --max-context 262144 --port 8080

# Or start from a saved preset file generated by tools/slender_setup.py
python -m server --presets-file server-qwen4.json --preset qwen4 --port 8080
```

- **Web UI (`web/`):** Built-in **Model Switcher** (scans `--model-dir` with automatic sibling `mmproj`/`pack`/`ple`/`dflash`/`lora` detection and live Load/Unload/Restart), **Presets** manager, **Split Settings** panel (engine launch flags, sampling parameters, and system prompts), live decode speedometer (`tok/s`), context-usage ring, reasoning effort selector, native safetensors checkpoint & Inkling-2-Mini control-tag support, and drag-and-drop **in-process CUDA vision** (`0 MiB` VRAM at rest).
- **API Endpoints:** OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/models`; Anthropic `/v1/messages`, `/v1/messages/count_tokens`; Codex `/v1/responses`; plus `/health`, `/metrics`, `/props`, `/slots`, `/v1/status` (with structured `vision` & `context` blocks), and `/v1/presets` / `/v1/engine/*` admin routes.
- See [docs/SERVING_AND_WEBUI.md](docs/SERVING_AND_WEBUI.md) for the full `python -m server` CLI flag table (`--mtp`, `--ple-io`, `--expert-profile`, `--ram-keep-gib`, `--inkling-kv`, `--spec-min-p`, `--draft-fallback`, `--extra-arg`, etc.), preset JSON schema, `--batch` / `SLENDER_COALESCE_PREFILL`, `--lora`, `--tp`, and Bearer/`x-api-key` auth.

---

## DFlash2 & Speculative Decoding

SlenderEngine supports three lossless speculative drafters (every accepted token is verified against the target model):

| Drafter | Supported Models | Best For | Key Flags |
|---|---|---|---|
| **MTP** (built-in or Assistant GGUF) | Qwen4, Gemma 4, Qwen3.6, Flash-Next | High VRAM (8–16 GB+), multi-user `--batch-mtp` | Qwen4: `--mtp <shard1.gguf> --mtp-q4 head --mtp-draft-vocab en --spec 4 --spec-min-p 0.5`<br>Gemma 4: `--mtp <assistant-Q8_0.gguf> --draft-n 4 --draft-pmin 0.25`<br>Qwen3.6: `--mtp 2` |
| **DFlash2** (compact block drafter) | **Qwen4-35B-A3B**, Qwen3.8-Flash-Next | **4 GB VRAM** (`Q4_0` uses only `~380 MiB` VRAM!), fast long-context/structured decode | `--draft dflash2 --draft-pack <file.pack> --draft-fallback none --spec 6 --draft-conf 0.5` |
| **DSpark** (native drafter) | **Inkling-2-Mini**, **MiniCPM5-15B** | Default lossless speedup on Inkling-2 & MiniCPM-5 | `--drafter auto --spec 8` (or `--dspark <path>`) |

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
| **Default (CUDA Graphs + FlashDecoding + SLRU + TC Prefill)** | **96.7 tok/s** | **94.0 tok/s** | **3,084–3,260 / 3,021 / 2,822 / 2,593 tok/s** | **Q-STD PASS** (`top-1 1.000`, 66/66) |
| **Default + Q8_0 Assistant MTP (`--mtp`)** | **127.5 tok/s** | **113.9 tok/s** | **3,084–3,260 tok/s** | **Lossless 65/65 greedy parity** |
| Simulated 12 GB VRAM (`--reserve-mib 5120`, PCIe x8) | **51.5** plain · **55.7** MTP | — | **1,737 tok/s** (`pp2048`) | Lossless |

- **In-process Vision (0 MiB VRAM at rest):** Pass `--mmproj <mmproj-F16.gguf>` (or place it beside the model and pass `--vision` / `--image <file.png>`).
- **Do not pass `--fast`:** Full speed (CUDA Graphs, TC prefill, bit-plane head, MTP) is already ON by default; legacy `--fast` is deprecated and ignored with a warning.

</details>

<details>
<summary><strong>Qwen3.6-35B-A3B</strong> — 134 tok/s · ~4,500 tok/s 50K read (RTX 4070 Ti 12 GB, 262K ctx)</summary>

<br>

Measured on **Windows 11 (RTX 4070 Ti 12 GB, i7-14700KF, 32 GB DDR5)** with `--kv-ram` (`SLENDER_Q36_KV_RAM=1`) and 262K `--kv q8_0` (full details in [docs/fork/QWEN36-12GB.md](docs/fork/QWEN36-12GB.md)):

| Task | SlenderEngine (`--mtp 2`) | SlenderEngine (Plain) | llama.cpp (131K, same PC) |
|---|---:|---:|---:|
| Short answers | **134 tok/s** | 93.0–99.3 tok/s | 43–45 tok/s |
| Writing after a 50K prompt | **~98 tok/s** | 80.5–83.3 tok/s | 42 tok/s |
| Reading a 50K prompt | **~4,500 tok/s** | 4,418–4,531 tok/s | 599 tok/s (`1,588` w/ `-ub 2048`) |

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

Measured on **Windows 11 (RTX 4070 Ti 12 GB, 32 GB DDR5)**, `IQ3_S`, `--kv int8`, 262K context (see [docs/fork/PERFORMANCE.md](docs/fork/PERFORMANCE.md)): **42.8–44.1 tok/s** short answers, **36.6–43.0 tok/s** after 50K prompt, **2,864–2,881 tok/s** 50K prompt read.

</details>

---

## Configuration & CLI

### Zero-Config CLI, LoRA, In-Process Vision & `--help-env`

Run directly with zero config file — SlenderEngine auto-sizes KV streaming, expert caching, prefill chunks, and sibling `*mmproj*.gguf` vision discovery, and prints a 1-line `slenderengine: auto: ...` summary at startup:

```bash
# Zero-config serve worker (shorthand -m, --draft <pack>, -c 262k; add --kv nvfp4 for -45% KV VRAM)
slenderengine --serve -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --draft pack/qwen4-dflash2-q4_0.pack -c 262k --kv nvfp4

# Stack dense + 3D MoE GGUF LoRA adapters (repeatable; works on single-GPU and TP2/TP4 with 0.00 ms overhead when unused)
slenderengine -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --lora adapter.gguf:0.8 --bench-pp 512 --bench-tg 128

# Mismatched or matched multi-GPU (Linux & Windows): unified single binary --tp auto / --tp 2 / --tp 4
slenderengine --gpu 0,1 --tp auto --kv nvfp4 -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --draft pack/qwen4-dflash2-q4_0.pack -c 262k

# Print all canonical SLENDER_* environment variables (STRATA_* accepted as alias)
slenderengine --help-env
```

- **Native `--kv nvfp4` (alias `--kv fp4`):** Works across single-GPU CUDA/HIP, multi-GPU TP2/TP4, RAM/SSD `--park` snapshots, and the Web UI. Cuts KV VRAM **`-45%` vs `int8`** (`1.41 GiB` for 256K single-GPU = **`+645` hot VRAM expert slots**; `0.95 GiB/card` TP2 256K; **`2.23 GiB/card` TP4 1M** = `-5.50 GiB` total) with **better KL than `int8`** on Qwen4-35B-A3B (`9.42e-3` vs `1.16e-2`), zero Hadamard rotation, and fused sigmoid gate ON. Multi-arch Phase 2 fast prefill delivers **`+8.2%` faster 64K prefill than `int8`** on Blackwell `sm_120a` (native FP4 MMA), Ada `sm_89` TensorBridge (`f16.e4m3.e4m3.f16`), Ampere `sm_80/86` IMMA, and full HIP / RX 6600 support.
- **Standard mixed `gate != up` GGUFs:** Standard `llama.cpp` `Q4_K_M`, `Q5_K_M`, `Q6_K`, and `IQ3_M` GGUFs (including `nokeepai/Qwen4-35B-A3B-Unbound-GGUF`) work out of the box on both single-GPU (`tools/iq_pack.py --compat-bf16`, 100% zero-copy GGUF streaming) and multi-GPU TP.
- **In-process Vision (`libstrata_vision`, 0 MiB VRAM at rest):** Works everywhere on CUDA (and opt-in on HIP via `-DSTRATA_HIP_VISION=ON`) — auto-discovers sibling `*mmproj*.gguf` (or pass `--mmproj <path>`, opt out with `--no-mmproj`) and runs in-process over `GENI`/`BGENI` under `python -m server` with no separate `strata-vision` executable or 2 GiB VRAM reserve. See [docs/VISION.md](docs/VISION.md).

Save engine flags in a flat JSON file (keys are CLI flags without `--`; keys starting with `//` or `_` are comments). **Any CLI flag passed after `--config` overrides the JSON file across all 5 model families.**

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

# Qwen3.6-35B-A3B (262K on 12 GB GPU + 32 GB RAM — pass --kv-ram for 262K KV in RAM!)
slenderengine --model models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
  --ctx 262144 --kv q8_0 --kv-ram --mtp 2 --bench-pp 512 --bench-tg 128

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
| `ERR_CONNECTION_REFUSED` in browser on `:8080` | `slenderengine --serve` is only the stdin/stdout engine worker. Launch the Web UI/HTTP server with `python -m server -m <model.gguf> --port 8080` (or `./run-<model>-web.sh`). |
| `no kernel image available` / `compute_70` build error | Build with the preset matching your GPU (`cuda-native`, `cuda-sm75`, `cuda-sm86`, `cuda-sm89`, `cuda-sm120`, or **`cuda-sm70-volta` with CUDA 12.8** for V100 — CUDA 13 dropped `sm_70`). |
| `cmake -S . -B build` did not build `slenderengine` | Use `cmake --preset cuda-native` (or pass `-DSTRATA_ENABLE_CUDA=ON`). |
| Windows MSVC build says compiler not found or runs slowly | Build from **"x64 Native Tools Command Prompt for VS 2022"** using a `win-msvc-cuda-*` preset (always Release). |
| Missing Qwen4 shard 2 (Unsloth split) | Pass `--ple-gguf path/to/engram.gguf_file` directly, or stamp shard 2 with `python3 tools/stamp_gguf_split.py`. |
| `dflash2_pack.py` missing `config.json` on RadixArk Qwen4 | Fixed: `tools/dflash2_pack.py` auto-derives Qwen4 geometry from `model.safetensors` headers (or accepts `--config` / `--target-layers` / `--source`). |
| Qwen3.6 OOMs 12 GB VRAM at 262K context | Pass `--kv-ram` (or export `SLENDER_Q36_KV_RAM=1`) so the 262K KV cache is paged in host RAM. |
| Qwen4 MTP shows ~0% acceptance | Pass `--mtp <shard1.gguf>` in addition to `--spec 4 --mtp-q4 head` (or switch to `--draft dflash2 --draft-pack <pack>`). |
| `slenderengine` rejects a key in `config.json` | Keys are CLI flag names without `--`; comments must start with `//` or `_`. |

---

## Documentation & Credits

- **Core Guides:** [Docs Index](docs/README.md) · [Hardware Guides (4 GB → 4× GPU, RTX 20, V100)](docs/HARDWARE_GUIDES.md) · [DFlash2, MTP, DSpark & Mixed Quant](docs/DFLASH2_AND_SPECULATIVE.md) · [In-Process Vision](docs/VISION.md) · [Serving, Web UI & OpenAI API](docs/SERVING_AND_WEBUI.md) · [Models & CLI Quick Reference](docs/MODELS_QUICKREF.md) · [Benchmarks](docs/BENCHMARKS.md)
- **Engineering Notes:** [Quality Testing (Q-STD)](docs/fork/QUALITY.md) · [Paged Experts](docs/PAGED_EXPERTS.md) · [Qwen3.6 12 GB](docs/fork/QWEN36-12GB.md) · [AMD HIP](docs/AMD_HIP.md) · [Architecture & Fork History](FORK.md)
- **Credits:** SlenderEngine is an independent CUDA inference engine originally forked from [Strata](https://github.com/Niko1221/Strata) (`c62d5e3`); multi-GPU split execution (`src/split/`) builds on **sFNX** (`third_party/sfnx/`), GGUF & quant formats follow [llama.cpp](https://github.com/ggml-org/llama.cpp), and paged-expert overlap / SLRU designs are inspired by [SGLang](https://github.com/sgl-project/sglang).
- **License:** [MIT](LICENSE) (model weights carry their own licenses).
