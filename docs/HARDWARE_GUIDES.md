# SlenderEngine Hardware Guides

Complete copy-paste build, pack, and run recipes for every supported NVIDIA hardware tier (plus AMD ROCm/HIP pointers).

All example configs referenced below are validated against `src/runtime/cli.cpp` and live in [`examples/`](../examples/). For all current verified measurements across tiers, see [BENCHMARKS.md](BENCHMARKS.md); for Web UI & OpenAI / Anthropic / Codex API serving on port `8080` (`python -m server`), see [SERVING_AND_WEBUI.md](SERVING_AND_WEBUI.md).

> [!TIP]
> **Zero-Config Quick Invocation & Native `--kv nvfp4`:** You don't need a config file to get started — run:
> ```bash
> slenderengine --serve -m <model.gguf> --draft <dflash2.pack> -c 262k --kv nvfp4
> ```
> SlenderEngine auto-sizes KV streaming, expert residency, `low_vram_profile`, and sibling `*mmproj*.gguf` in-process vision (`libslender_vision`, 0 MiB VRAM at rest), printing a 1-line `slenderengine: auto: ...` startup summary. Pass `--kv nvfp4` (alias `--kv fp4`) for **`-45%` KV VRAM vs `int8`** (`1.41 GiB` for 256K single-GPU = **`+645` hot VRAM expert slots**; better KL than `int8` on Qwen4-35B-A3B: `9.42e-3` vs `1.16e-2`, zero Hadamard rotation, fused sigmoid gate ON; **`+8.2%` faster 64K prefill than `int8`** on Blackwell `sm_120a`, Ada `sm_89` TensorBridge `f16.e4m3.e4m3.f16`, Ampere `sm_80/86` IMMA, and HIP/RX 6600 support). Add `--lora <file.gguf>[:scale]` to stack dense + 3D MoE GGUF LoRAs (0.00 ms overhead when unused), or run `slenderengine --help-env` for canonical `SLENDER_*` environment variables (`SLENDER_*` accepted as alias).

---

## 4 GB VRAM / 16 GB RAM (GTX 1650 / RTX 3050 4 GB)

SlenderEngine includes a dedicated **automatic low-VRAM profile** (`low_vram_profile`) that activates automatically whenever total VRAM is `<= 4.5 GiB` (or free VRAM is `<= 3.0 GiB` at start — opt out with `SLENDER_LOW_VRAM_PROFILE=0`):

- Automatically configures low-VRAM defaults (`--gdn-state bf16`, `--prefill 256` with `--no-prefill-borrow`, `--kv-resident 4096`, and disables optional side buffers).
- Uses **lazy 16K-chunked host KV allocation** (`0.63 GiB` RAM at 50K / `1.10 GiB` at 100K vs `2.58 GiB` upfront) and **FP16 `idx_pooled`** (`-160 MiB` VRAM at 262K) + UVA host RoPE (`-64 MiB`), keeping `output.weight` resident in VRAM.
- Scales Windows RAM safety headroom smoothly to `clamp(total_ram * 0.20, 2.0 GiB, 8.0 GiB)` (`~3.2 GiB` on 16 GB RAM instead of `8 GiB`).
- Pair with **DFlash2 Q4_0** (`~380 MiB` VRAM total) instead of the larger MTP layer!

### 1. Build for GTX 1650 (`sm_75`) or RTX 3050 4 GB (`sm_86`)

```bash
# GTX 1650 4 GB (sm_75, Linux)
cmake --preset cuda-sm75 && cmake --build --preset cuda-sm75 --target slender

# GTX 1650 4 GB (sm_75, Windows — inside "x64 Native Tools Command Prompt for VS 2022")
cmake --preset win-msvc-cuda-sm75 && cmake --build --preset win-msvc-cuda-sm75 --target slender

# RTX 3050 4 GB (sm_86, Linux or Windows)
cmake --preset cuda-sm86 && cmake --build --preset cuda-sm86 --target slender
```

### 2. Option A — Qwen4-35B-A3B GSQ-RCO `IQ2_S` + DFlash2 Q4_0 (`~2.21 GiB` engine VRAM, `~9.39 GiB` RAM, 0% NVMe)

```bash
# Pack Qwen4 IQ2_S metadata/tokenizer (experts remain in-place in the GGUF)
python3 tools/iq_pack.py \
  --gguf models/Qwen4-35B-A3B-IQ2_S-00001-of-00002.gguf \
  --out pack/qwen4-iq2s --compat-bf16

# Pack compact DFlash2 Q4_0 (~380 MiB VRAM)
python3 tools/dflash2_pack.py \
  models/RadixArk/Qwen4-35B-A3B-Dflash2 \
  pack/qwen4-dflash2-q4_0.pack \
  --q4_0 --q4_0-selector

# Run using the 4 GB / 16 GB IQ2_S preset (262K lazy --kv int8)
slenderengine --config examples/config.qwen4-4gb-16gb-iq2s.json \
  --bench-pp 512 --bench-tg 128
```

### 3. Option B — Qwen4-35B-A3B Mixed 40% Hot `UD-Q4_K_M` + 60% Cold `IQ2_S` (v6) + DFlash2 Q4_0

Delivers **3.7× lower KL** vs pure `IQ2_S` (`0.0150` vs `0.0556`, TF Top-1 `95.8%`, Top-5 `100%`) at `2.21–2.23 GiB` engine VRAM and `~9.5 GiB` RAM:

```bash
# Build single-pack per-expert mixed quant v6
python3 tools/iq_pack.py \
  --gguf models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --cold-gguf models/Qwen4-35B-A3B-IQ2_S-00001-of-00002.gguf \
  --hot-profile data/expert-profile-qwen4-40x256.bin \
  --hot-frac 0.40 \
  --out pack/qwen4-4gb-mixed --compat-bf16

# Run using the 4 GB / 16 GB Mixed preset
slenderengine --config examples/config.qwen4-4gb-16gb-mixed.json \
  --bench-pp 512 --bench-tg 128
```

### 4. Option C — MiniCPM5-15B-A2.5B (`Q4_K_M` / `IQ4_XS`) on 4 GB GTX 1650

MiniCPM-5 supports all 25 GGML quant types and has a dedicated GTX 1650 `sm_75` non-Tensor-Core SIMT path:

```bash
slenderengine --model models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
  --ctx 16384 --vram-budget 3.0 --drafter auto --spec 4 \
  --bench-pp 512 --bench-tg 128
```

> **Windows 16 GB RAM tip:** Close heavy browsers/games and run `powershell -ExecutionPolicy Bypass -File tools\windows\prep_ram.ps1` before launch to reclaim standby RAM.

---

## 8–10 GB VRAM (RTX 4060 / RTX 3080 10 GB / RTX 20-Series)

### 1. Build

```bash
cmake --preset cuda-sm89 && cmake --build --preset cuda-sm89 --target slender   # RTX 4060 / 4060 Ti 8 GB
cmake --preset cuda-sm86 && cmake --build --preset cuda-sm86 --target slender   # RTX 3060 Ti / 3070 / 3080 10 GB
cmake --preset cuda-sm75 && cmake --build --preset cuda-sm75 --target slender   # RTX 2060 / 2070 / 2080 8 GB
```

### 2. Qwen4-35B-A3B (`UD-Q4_K_M`, 128K `--kv int8` w/ 20K VRAM window)

```bash
python3 tools/iq_pack.py \
  --gguf models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --out pack/qwen4-ud-q4km --compat-bf16

slenderengine --config examples/config.qwen4-8gb-128k.json \
  --pack pack/qwen4-ud-q4km \
  --native models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --mtp models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --bench-pp 512 --bench-tg 128
```

### 3. Inkling-2-Mini & MiniCPM5-15B on 8–10 GB

```bash
# Inkling-2-Mini (use --vram-budget 5.0 on 8 GB, 7.0 on 10 GB)
slenderengine --model models/inkling2-mini-native \
  --ctx 32768 --kv q8_0 --sparse-kv --sparse-topk 16384 \
  --vram-budget 5.0 --drafter auto --spec 8 --bench-pp 512 --bench-tg 128

# MiniCPM5-15B (Q4_K_M or Q6_K fits comfortably)
slenderengine --model models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
  --ctx 32768 --vram-budget auto --drafter auto --spec 8 --bench-pp 512 --bench-tg 128
```

---

## 12–16 GB VRAM (RTX 4070 Ti / RTX 5060 Ti / RTX 3060 12 GB)

### 1. Build

```bash
cmake --preset cuda-sm120 && cmake --build --preset cuda-sm120 --target slender  # RTX 5060 Ti 16 GB / 5080 (CUDA 13.0+)
cmake --preset cuda-sm89  && cmake --build --preset cuda-sm89  --target slender  # RTX 4070 Ti 12 GB / 4080 16 GB
cmake --preset cuda-sm86  && cmake --build --preset cuda-sm86  --target slender  # RTX 3060 12 GB / 3090
```

### 2. Copy-Paste Recipes Across All 5 Models

```bash
# Qwen4-35B-A3B (12–16 GB preset; add --kv nvfp4 for 1.41 GiB 256K KV & +645 VRAM slots; works with standard mixed gate!=up GGUFs too!)
slenderengine --config examples/config.qwen4-12gb-16gb.json \
  --pack pack/qwen4-ud-q4km \
  --model models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --mtp models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --kv nvfp4 --bench-pp 512 --bench-tg 128

# Gemma 4 26B-A4B (64K ctx + MTP with Speed Pack: auto --mtp-q4 on <=16 GiB, NQ=4 shared-KV, ADAPT_FETCH=2 + 0-MiB Vision)
slenderengine --model models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf \
  --mtp models/mtp-gemma-4-26B-A4B-it-Q8_0.gguf \
  --mmproj models/mmproj-F16.gguf \
  --ctx 65536 --kv q8_0 --reserve-mib 1024 --bench-pp 512 --bench-tg 128

# Qwen3.6-35B-A3B (262K on 12 GB GPU + 32 GB RAM — pass --kv-ram for host-paged KV!)
slenderengine --model models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
  --ctx 262144 --kv q8_0 --kv-ram --mtp 2 --vram-budget auto --bench-pp 512 --bench-tg 128

# Inkling-2-Mini (NVFP4 dir or GGUF; use --vram-budget 9.0 on 12 GB, auto on 16 GB)
slenderengine --model models/inkling2-mini-native \
  --ctx 262144 --kv q8_0 --sparse-kv --sparse-topk 16384 \
  --vram-budget auto --drafter auto --spec 8 --bench-pp 512 --bench-tg 128

# MiniCPM5-15B-A2.5B (Pure Q8_0 + DSpark)
slenderengine --model models/MiniCPM5-15B-A2.5B-Q8_0.gguf \
  --ctx 32768 --vram-budget auto --drafter auto --spec 8 --bench-pp 512 --bench-tg 128
```

### 3. Gemma 4 Speed Pack, Compact PLE `Q5_0`, & Windows 32 GB RAM / 524K Improvements

- **Gemma 4 Speed Pack (default-ON on `<= 16 GiB` GPUs):**
  - **`--mtp-q4 all|proj|head|off` (env `SLENDER_G4_MTP_Q4`):** Auto-ON on `<= 16 GiB` GPUs, cutting MTP 2D VRAM by **`47.1%`** (`~428 -> ~215 MiB` = **`+66` expert slots** on 12 GB GPUs; pass `--mtp-q4 off` or `SLENDER_G4_MTP_Q4=0` to opt out).
  - **`NQ=4` shared-KV global attention (`g4_attn_flash.cu`):** `1.14–1.15×` faster on `q8_0` at 32K–131K (`SLENDER_G4_GLOBAL_NQ4=0` opts out).
  - **`ADAPT_FETCH=2` 3-way decode overlap:** Zero-D2H cold-miss tracking overlapped with GPU hits + CPU GeGLU misses (`SLENDER_G4_ADAPT_FETCH=0` opts out; automatically disabled under `--deterministic`).
- **Standard mixed `gate != up` GGUFs:** Standard `llama.cpp` `Q4_K_M`, `Q5_K_M`, `Q6_K`, and `IQ3_M` GGUFs (including `nokeepai/Qwen4-35B-A3B-Unbound-GGUF`) now pack cleanly with `python3 tools/iq_pack.py --gguf <file> --out <dir> --compat-bf16` while preserving 100% zero-copy GGUF expert streaming on both single-GPU and multi-GPU TP.
- **Compact GPU PLE `Q5_0` + Direct I/O:** GPU-side compact PLE dequantization supports `IQ4_NL`, `Q8_0`, and **`Q5_0`** across both `--ple-io direct` (Direct I/O) and `--ple-io mmap`.
- **Windows 32 GB RAM / `--max-context 524288` & Explicit `--vram-reserve-mib`:**
  - On constrained-RAM hosts (`<= 40 GiB`), upfront uncommitted lazy-KV deduction is capped (`min(2 GiB, 12% RAM)`), reclaiming **`+3.14 GiB`** of resident-expert / pin headroom on 32 GB hosts at `--max-context 524288`.
  - When partial `--resident-experts` leaves cold experts on disk, SlenderEngine now automatically enables `SLENDER_RAM_ADAPT=4` and `SLENDER_DIRECT_AHEAD=2` (explicit env overrides are always honored).
  - An explicit `--vram-reserve-mib N` is honored directly without stacking a hidden `256 MiB` late-alloc margin on top (and Windows logs a one-shot diagnostic if the DXGI local VRAM budget clamps CUDA/NVML free memory by `> 512 MiB`).
  - `SLENDER_BG_COMPLEMENT=0` is the default so resident expert staging completes synchronously before `READY` (opt-in `SLENDER_BG_COMPLEMENT=1` for background complement staging; `python -m server` forwards post-`READY` warming / complement / `WARNING` lines to stderr).

> **Optional PCIe x16 / Gen5 decode lookahead (Wave 2D):** On PCIe x16 or Gen5 hosts where routed experts spill to RAM, you can test the 0-ULP opt-in `L -> L+1` expert lookahead pre-copy via `SLENDER_EXPERT_LOOKAHEAD=2` (default `0` so speculative copies do not contend on PCIe x8 / DDR4). See [PAGED_EXPERTS.md](PAGED_EXPERTS.md) for `SLENDER_EXPERT_LOOKAHEAD_CAP`, `_MIN_VOTES`, and `_STATS`.

---

## RTX 20-Series & GTX 16xx (`sm_75` Turing)

SlenderEngine provides first-class `sm_75` Turing support across all 5 model families:

- **RTX 20-series** (RTX 2060/2070/2080/2080 Ti, T4): Automatically enables Turing FP16 Tensor-Core GEMM, GDN chunking, QSA prompt attention, and Gemma 4 / Qwen4 fast paths.
- **GTX 16xx** (GTX 1650 / 1660 / 1660 Ti — Turing without Tensor Cores): Runtime device detection automatically guards Tensor-Core kernels and routes safely to SIMT fast paths with zero crashes or illegal-instruction errors.

```bash
# Build
cmake --preset cuda-sm75 && cmake --build --preset cuda-sm75 --target slender
# (Windows: cmake --preset win-msvc-cuda-sm75 && cmake --build --preset win-msvc-cuda-sm75 --target slender)

# Run Qwen4 on RTX 2060/2070/2080 (8 GB) or RTX 2080 Ti (11 GB)
slenderengine --config examples/config.qwen4-rtx20.json \
  --pack pack/qwen4-ud-q4km \
  --native models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --mtp models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --bench-pp 512 --bench-tg 128
```

For **GTX 1650 4 GB**, follow the [4 GB VRAM / 16 GB RAM](#4-gb-vram--16-gb-ram-gtx-1650--rtx-3050-4-gb) section above.

---

## Tesla V100 (`sm_70` Volta — CUDA 12.8 Required)

> [!IMPORTANT]
> **CUDA Toolkit 12.8 is REQUIRED for Tesla V100 (`sm_70`).**
> NVIDIA CUDA 13.0+ dropped `sm_70` code generation (configuring with CUDA 13 fails with `compute_70` unsupported). Install CUDA 12.8 and put `/usr/local/cuda-12.8/bin` first on `PATH` (or pass `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc`).

Volta (`sm_70`) is **first-class** in SlenderEngine (no experimental CMake flags needed). All 19 verified Volta optimizations are **default-ON** with zero manual environment variables:

- Volta FP16→FP32 WMMA grouped MoE prefill
- Volta WMMA chunked GDN (`HV=32` CH=32 and `HV=48` CH=64)
- Volta `mma.m8n8k4` QSA prompt attention + fused SIMT selection
- `q80_screen` 2-bit LM-head screener, fused layer/head/HC kernels, and adaptive fetch on `<= 17 GiB` V100 16 GB

```bash
# Build with CUDA 12.8
export PATH=/usr/local/cuda-12.8/bin:$PATH
cmake --preset cuda-sm70-volta && cmake --build --preset cuda-sm70-volta --target slender

# Or manual CMake:
# cmake -S . -B build/sm70 -G Ninja -DCMAKE_BUILD_TYPE=Release \
#       -DSLENDER_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
#       -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc

# Run Qwen4 on V100 16 GB or 32 GB
slenderengine --config examples/config.qwen4-v100.json \
  --pack pack/qwen4-ud-q4km \
  --native models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --mtp models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --bench-pp 512 --bench-tg 128
```

On **V100 32 GB**, you can run `Q8_0` directly and add `--batch 4 --batch-mtp` for concurrent serving.

---

## Multi-GPU (2×–4×, Matched & Mismatched GPUs)

Pass `--gpu 0,1` (2× GPUs) or `--gpu 0,1,2,3` (4× GPUs) — SlenderEngine sets `CUDA_VISIBLE_DEVICES` and `CUDA_DEVICE_ORDER=PCI_BUS_ID` internally before CUDA init, auto-detects P2P vs non-P2P (falling back seamlessly to pinned-host staging on consumer boards without P2P), and rebalances Stage 3 (`lm_head` + MTP) automatically on 4-GPU splits (`10/10/11/9`).

### Unified Single-Binary `--tp [N|auto]` (Linux & Windows MSVC + WDDM)

Multi-GPU tensor parallelism (`--tp 2`, `--tp 4`, `--tp auto`, `--tp-weights auto`) is **built directly into the single unified `slenderengine` / `slenderengine.exe` binary** by default on CUDA (**both Linux and Windows MSVC + WDDM**) — zero separate `-split-*` executables required! SlenderEngine supports **heterogeneous consumer multi-GPU pairs** (e.g. `RTX 5060 Ti 16 GB + RTX 3060 12 GB` or `RTX 3060 Ti 8 GB + RTX 4060 8 GB`) in both Tensor Parallel and Layer-Split modes:

- **Multi-arch fatbin build:** Compile one unified `slenderengine` / `slenderengine.exe` for mixed compute capabilities with `-DCMAKE_CUDA_ARCHITECTURES="86;120a" -DSLENDER_SPLIT_ARCHS="86;120"` (or `"86;89;120"`). Windows WDDM automatically probes stream-memop support via `FNX_CUDA_MEMOP=auto` and falls back to bit-exact kernel `write_u32`/`wait_u32` sync when needed.
- **Automatic mode routing (`--tp auto`):** Probes each GPU's bandwidth, free VRAM, and compute capability (`min_cc = 75`, `max_bw_ratio = 2.2`). When the model fits across the cards with acceptable BW balance, `--tp auto` dispatches in-process **Weighted Asymmetric TP** (`--tp-weights auto`, water-filling BW/VRAM weights with a `1.05` symmetry deadband — e.g. `56:44` on `5060 Ti 16 GB + 3060 12 GB`); otherwise it falls back cleanly to **Smart Asymmetric Layer-Split** (`proportional_layers_bw`, placing the fastest/largest GPU on `last_st` for LM head + drafter — e.g. `3060 Ti 8 GB + 4060 8 GB`).
- **Native `--kv nvfp4` on TP2/TP4:** Cuts KV VRAM **`-45%` vs `int8`** (`0.95 GiB/card` for TP2 256K; **`2.23 GiB/card` for TP4 1M context**, saving `-5.50 GiB` total).
- **Explicit weights:** Override auto weighting via `--tp-weights 56,44` (or `SLENDER_TP_WEIGHTS=56,44`).

```bash
# Unified --tp auto (auto-picks Weighted Asymmetric TP vs Smart Asymmetric Layer-Split; Linux & Windows)
slenderengine --gpu 0,1 --tp auto --kv nvfp4 \
  -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --draft pack/qwen4-dflash2-q4_0.pack -c 262k

# Explicit weighted asymmetric TP2 (e.g. RTX 5060 Ti 16 GB + RTX 3060 12 GB) + Multi-GPU LoRA
slenderengine --gpu 0,1 --tp 2 --tp-weights auto --kv nvfp4 \
  -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --lora adapters/style.gguf:1.0 --draft pack/qwen4-dflash2-q4_0.pack -c 262k

# TP4 1M context in 2.23 GiB/card KV (--kv nvfp4)
slenderengine --gpu 0,1,2,3 --tp 4 --kv nvfp4 \
  -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --draft pack/qwen4-dflash2-q4_0.pack -c 1048576

# 2x GPUs layer-split preset (128K --kv int8, 4 concurrent batch slots with pipelined MTP)
slenderengine --config examples/config.qwen4-2gpu.json --gpu 0,1 \
  --pack pack/qwen4-q8 \
  --native models/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --mtp models/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --bench-pp 4080 --bench-tg 128

# 4x GPUs layer-split preset (256K 100% VRAM residency, 12 concurrent batch slots with pipelined MTP)
slenderengine --config examples/config.qwen4-4gpu.json --gpu 0,1,2,3 \
  --pack pack/qwen4-q8 \
  --native models/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --mtp models/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --bench-pp 4080 --bench-tg 128
```

For deeper multi-GPU options (`--layer-split`, `--tp-weights`, Multi-GPU LoRA, Wave 3C `SLENDER_HEAD_SCREEN` / `SLENDER_DF2_SHARD_HEAD` / `SLENDER_TP4_HIER_AR`, NUMA stage ordering on `V100 + 2× P100`, `--peer-device`, `--batch-groups`, `--pipeline-windows`, `--trim-stage-weights`), see [MULTI_GPU.md](MULTI_GPU.md), [SPLIT_ENGINE.md](SPLIT_ENGINE.md), and [NVIDIA_V100.md](NVIDIA_V100.md).

---

## AMD Radeon (ROCm / HIP)

For AMD RDNA2 (`gfx1030/1031/1032` incl. **RX 6600**), RDNA3 (`gfx1100/1101/1102`), RDNA4 (`gfx1200/1201`), Strix Halo (`gfx1151`), and Instinct MI50 (`gfx906`), build with `-DSLENDER_ENABLE_HIP=ON` (or `-DSLENDER_HIP_GFX906=ON` for MI50) and follow [AMD_HIP.md](AMD_HIP.md). **`SLENDER_USE_HIPBLASLT=OFF` is the default** (zero `libhipblaslt` DLL/SO dependencies), and all 5 model families + Vision are available on HIP via opt-in `-DSLENDER_HIP_INKLING2=ON`, `-DSLENDER_HIP_MINICPM5=ON`, `-DSLENDER_HIP_GEMMA4=ON`, and `-DSLENDER_HIP_VISION=ON`.

### AMD RX 6600 (`gfx1032`) — Windows 11 & Linux

**RX 6600 / 6600M / 6600 XT (`gfx1032`)** is a validated target with Wave 1–4 native RDNA2 HIP kernels (decode/prefill MoE, QSA prompt attention, dense prefill GEMM, dense decode GEMV, and Q8_0 Hyper-Connections; opt-outs `SLENDER_HIP_NATIVE_{MOE,PREFILL_MOE,QSA,GEMM,GEMV,HC}=0`), auto `SLENDER_HC_Q8`, auto `qsa_rope_on_host`, auto `--gdn-state bf16`, `SLENDER_Q8_PACKED=0` on `<= 10 GB` VRAM, and native `--kv nvfp4` support:

- **Windows 11 + AMD HIP SDK:** **Never set `HSA_OVERRIDE_GFX_VERSION`** (that env var is Linux ROCr-only). Build natively with `-DCMAKE_HIP_ARCHITECTURES="gfx1032"`. SlenderEngine automatically reserves `800 MiB` for the Windows WDDM compositor (`--vram-reserve-mib` / `SLENDER_WDDM_RESERVE_MIB` overrides), caps auto prefill chunks at `4096` tokens for TDR safety, and bypasses Windows rocBLAS's weak `gfx1032` Tensile tables with native RDNA2 kernels.
- **Linux ROCm:** Build with `-DCMAKE_HIP_ARCHITECTURES="gfx1032"` (set `HSA_OVERRIDE_GFX_VERSION=10.3.0` only if your Linux ROCm install requires it).
- **Verified RX 6600M 8 GB (Qwen4-35B-A3B `UD-Q4_K_M`, 262K ctx, 100% RAM-resident):** `946–954 tok/s` `pp4096`, `45.9–48.3 tok/s` 6-core i5-10400 sim decode, `1,757` VRAM expert slots.

```bash
# Linux or Windows 11 (AMD HIP SDK clang++) — native RX 6600 (gfx1032) build
cmake -S . -B build-hip-rx6600 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSLENDER_ENABLE_HIP=ON -DSLENDER_ENABLE_CUDA=OFF \
  -DCMAKE_HIP_ARCHITECTURES="gfx1032"
cmake --build build-hip-rx6600 --target slender -j
```

### Strix Halo (`gfx1151`)

On Ryzen AI Max+ "Strix Halo" APUs (Radeon 8060S, `gfx1151`, up to 124 GB UMA), build single-arch for `gfx1151` (which automatically sets `SLENDER_TK_T=512` for QSA top-k while keeping multi-arch RDNA2/3/4 builds at `1024`):

```bash
cmake -S . -B build-hip-gfx1151 \
  -DCMAKE_BUILD_TYPE=Release \
  -DSLENDER_ENABLE_HIP=ON -DSLENDER_ENABLE_CUDA=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151
cmake --build build-hip-gfx1151 --target slender -j
```

For **Qwen4-35B-A3B `Q8_0`** on Linux ROCm 7.14 (Radeon 8060S, 124 GB UMA), the opt-in WMMA prompt switches unlock a ~3.7× prefill speedup (verified in PR #7):

| Mode | Environment switches | Prefill throughput |
| --- | --- | ---: |
| Default | *(none)* | 622–645 tok/s |
| Opt-in WMMA prompt set + fused F16 `Q8_0` experts | `SLENDER_IGPU_PROMPT_SET=1 SLENDER_PF_FUSED=1 SLENDER_PF_F16=1 SLENDER_PF_HCDOWN=1` | 2,256–2,324 tok/s |
| + Narrow BF16 WMMA GEMMs (`N<=512`, `K>=64`) | `+ SLENDER_PF_BF16_SMALL=1` *(or `SLENDER_PF_BF16_SMALL=1`)* | **2,318 tok/s @ 4.2K / 2,389–2,398 tok/s @ 19.8K** |

```bash
SLENDER_IGPU_PROMPT_SET=1 \
SLENDER_PF_FUSED=1 \
SLENDER_PF_F16=1 \
SLENDER_PF_HCDOWN=1 \
SLENDER_PF_BF16_SMALL=1 \
./build-hip-gfx1151/slender --serve \
  --pack pack/qwen4-q8 \
  --native models/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --mtp models/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --kv int8
```

See [AMD_HIP.md](AMD_HIP.md) for ROCm wheel setup, hipBLASLt tuning tables, and additional RDNA switches.
