# NVIDIA Tesla V100 / Titan V (Volta, `sm_70`)

Volta (`sm_70`) is a **first-class** target in SlenderEngine — no experimental CMake flags or manual environment variables are required.

> [!IMPORTANT]
> **CUDA Toolkit 12.8 is REQUIRED for Tesla V100 / Titan V (`sm_70`).**
> NVIDIA CUDA 13.0+ dropped `sm_70` code generation. Put `/usr/local/cuda-12.8/bin` first on `PATH` (or pass `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc`).

For copy-paste run recipes and presets (`examples/config.qwen4-v100.json`), see [HARDWARE_GUIDES.md](HARDWARE_GUIDES.md#tesla-v100-sm_70-volta--cuda-128-required). For all current verified measurements across GPUs, see [BENCHMARKS.md](BENCHMARKS.md).

---

## Build from Source

`-DSLENDER_EXPERIMENTAL_SM60=ON` is **no longer needed** for Volta (`sm_70`). Use the dedicated CMake preset with CUDA 12.8:

```bash
export PATH=/usr/local/cuda-12.8/bin:$PATH
cmake --preset cuda-sm70-volta && cmake --build --preset cuda-sm70-volta --target slender
```

Manual CMake equivalent (for mixed rigs such as V100 + Ampere, set `-DCMAKE_CUDA_ARCHITECTURES="70;86"`):

```bash
cmake -S . -B build/sm70 -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DSLENDER_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc
cmake --build build/sm70 --target slender -j
```

## Quick Run

```bash
# Zero-config serve worker (auto-sizes KV streaming, expert cache, and Volta defaults)
slenderengine --serve -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --draft pack/qwen4-dflash2-q4_0.pack -c 262k

# Or use the V100 preset directly
slenderengine --config examples/config.qwen4-v100.json \
  --pack pack/qwen4-ud-q4km \
  -m models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --mtp models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --bench-pp 512 --bench-tg 128
```

On **V100 32 GB**, `Q8_0` runs directly and supports concurrent `--batch 4 --batch-mtp` serving.

---

## What Runs by Default on Volta (`sm_70`)

All 19 verified Volta optimizations are **default-ON** in SlenderEngine (`SLENDER_SM70_PERF=0` or `SLENDER_NV_DEFAULTS=0` opts out; legacy `SLENDER_*` env names remain accepted as aliases — run `slenderengine --help-env` for public switches):

| Subsystem | Default `sm_70` Behavior |
|---|---|
| **MoE Prompt Experts** | Volta FP16→FP32 WMMA grouped MoE prefill (alongside MMQ for formats without WMMA paths). |
| **Dense & BF16 Projections** | FP16 Tensor-Core GEMMs (cuBLAS / CUTLASS `s884`); BF16 projections converted cleanly to FP16 Tensor Cores (`SLENDER_BF16_TC=0` falls back to cuBLAS FP32 SIMT). |
| **GDN Recurrence (Prefill)** | Volta WMMA chunked GDN (`HV=32` CH=32 and `HV=48` CH=64). |
| **QSA Prompt Attention** | `prompt_attn_v70_kernel` using `mma.m8n8k4` + fused SIMT selection (`SLENDER_PROMPT_ATTN_OLD=1` restores the decode kernel). |
| **QSA Decode & Verify** | Low-shuffle pre-75 decode attention (`SLENDER_ATTN_PRE75=0` restores the standard kernel). |
| **Decode MoE, Dense & Head** | Expert mode 8 (shared-memory codebook + fused SwiGLU), Volta-tuned interleaved `native_mmvq_il`, latency-hidden hyper-connection projections, `q80_screen` 2-bit LM-head screener, and `SLENDER_ADAPT_FETCH` on `<= 17 GiB` V100 16 GB (pass `--deterministic` for bit-exact repeatability). |

Volta's tensor cores take FP16 inputs with FP32 accumulation (`BF16` weights are converted on the fly).

### Batched Co-Read (`BCO`/`BCOK`) & `SLENDER_COALESCE_PREFILL`

Volta `PF_WMMA` supports single-pass batched prompt coalescing (`BCO`/`BCOK`) in `--batch > 1` serving — including alongside **DFlash2** prompt taps (lead-segment taps run cleanly inside `run_multi()`/`lm_run()` without aborting `co_run()`). `python -m server` coalesces up to `SLENDER_COALESCE_PREFILL` (default `4`; set `0` or `1` to disable) concurrent text prompts into a single prefill pass (see [BATCHING.md](BATCHING.md)).

---

## Mixed Volta + Pascal (`V100 + 2× P100`) & Cross-NUMA

SlenderEngine supports mixed **Volta (`sm_70`) + Pascal (`sm_60`)** multi-GPU workstations (e.g. `Tesla V100 16 GB + 2× Tesla P100 16 GB` = 48 GB HBM2 across dual CPU sockets) in a single CUDA 12.8 fatbin:

```bash
# Mixed sm_60 + sm_70 CUDA 12.8 fatbin (portable dp4a & guarded sm_70+ intrinsics)
export PATH=/usr/local/cuda-12.8/bin:$PATH
cmake -S . -B build/sm60-70 -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DSLENDER_ENABLE_CUDA=ON \
      -DSLENDER_EXPERIMENTAL_SM60=ON \
      -DCMAKE_CUDA_ARCHITECTURES="60;70" \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc
cmake --build build/sm60-70 --target slender -j
```

*(Single-arch Volta builds do **not** need `-DSLENDER_EXPERIMENTAL_SM60=ON`; add it only when targeting Pascal `sm_60` alongside `sm_70`.)*

Key mixed-arch & dual-socket NUMA behaviors (all ON by default):

| Feature / Env Var | Default | Behavior |
|---|---|---|
| **Per-device `SLENDER_PF_WMMA` + `SLENDER_SM70_TABLE`** | `auto` / `1` | Evaluated **per GPU** (`pf_wmma_on(device)` / `mmq_plan(device)`), so the V100 (`sm_70`) keeps FP16 WMMA prefill and `SLENDER_SM70_TABLE=1` decode optimizations even while running alongside `sm_60` P100 stages (`SLENDER_PF_WMMA=0` disables globally). |
| **`SLENDER_NUMA_STAGE_ORDER`** | `1` (`0` opts out) | Discovers GPU NUMA affinity via Linux sysfs (zero `libnuma` dependency) and orders multi-GPU layer-split stages contiguously by socket, **capping cross-socket UPI crossings at 1**. Auto-pins `df2_first` when `cc(stage 0) > cc(last_st)` and applies a `1.25×` `sm_60` layer weight. |
| **NUMA-local pinned staging** | Always ON (Linux) | Allocates inter-stage pinned staging buffers on the receiver/local GPU's NUMA node via `mmap` + `SYS_mbind` + `cudaHostRegister`. |
| **`SLENDER_HIER_NUMA`** | `1` (`0` opts out) | Enables 0-spill, zero-peer-API 3-card socket-local hierarchical all-reduce (`k_ring_hier3`) in `src/split/` when 2 cards share a socket and 1 sits across UPI. |

---

## Parity & Verification

```bash
cmake -S . -B build/sm70 -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DSLENDER_ENABLE_CUDA=ON -DSLENDER_PARITY_PROMPT_ATTN=ON \
      -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc
cmake --build build/sm70 --target qsa_prompt_attn_parity
CUDA_VISIBLE_DEVICES=0 ./build/sm70/qsa_prompt_attn_parity 32768 2048 5
```

For current benchmark baselines and mandatory verification rules across all GPUs, see [BENCHMARKS.md](BENCHMARKS.md).
