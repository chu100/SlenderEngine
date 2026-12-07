# NVIDIA Tesla V100 / Titan V (Volta, `sm_70`)

Volta (`sm_70`) is a **first-class** target in SlenderEngine — no experimental CMake flags or manual environment variables are required.

> [!IMPORTANT]
> **CUDA Toolkit 12.8 is REQUIRED for Tesla V100 / Titan V (`sm_70`).**
> NVIDIA CUDA 13.0+ dropped `sm_70` code generation. Put `/usr/local/cuda-12.8/bin` first on `PATH` (or pass `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc`).

For copy-paste run recipes and presets (`examples/config.qwen4-v100.json`), see [HARDWARE_GUIDES.md](HARDWARE_GUIDES.md#tesla-v100-sm_70-volta--cuda-128-required). For all current verified measurements across GPUs, see [BENCHMARKS.md](BENCHMARKS.md).

---

## Build from Source

`-DSTRATA_EXPERIMENTAL_SM60=ON` is **no longer needed** for Volta (`sm_70`). Use the dedicated CMake preset with CUDA 12.8:

```bash
export PATH=/usr/local/cuda-12.8/bin:$PATH
cmake --preset cuda-sm70-volta && cmake --build --preset cuda-sm70-volta --target strata
```

Manual CMake equivalent (for mixed rigs such as V100 + Ampere, set `-DCMAKE_CUDA_ARCHITECTURES="70;86"`):

```bash
cmake -S . -B build/sm70 -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc
cmake --build build/sm70 --target strata -j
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

All 19 verified Volta optimizations are **default-ON** in SlenderEngine (`SLENDER_SM70_PERF=0` or `SLENDER_NV_DEFAULTS=0` opts out; legacy `STRATA_*` env names remain accepted as aliases — run `slenderengine --help-env` for public switches):

| Subsystem | Default `sm_70` Behavior |
|---|---|
| **MoE Prompt Experts** | Volta FP16→FP32 WMMA grouped MoE prefill (alongside MMQ for formats without WMMA paths). |
| **Dense & BF16 Projections** | FP16 Tensor-Core GEMMs (cuBLAS / CUTLASS `s884`); BF16 projections converted cleanly to FP16 Tensor Cores (`SLENDER_BF16_TC=0` falls back to cuBLAS FP32 SIMT). |
| **GDN Recurrence (Prefill)** | Volta WMMA chunked GDN (`HV=32` CH=32 and `HV=48` CH=64). |
| **QSA Prompt Attention** | `prompt_attn_v70_kernel` using `mma.m8n8k4` + fused SIMT selection (`SLENDER_PROMPT_ATTN_OLD=1` restores the decode kernel). |
| **QSA Decode & Verify** | Low-shuffle pre-75 decode attention (`SLENDER_ATTN_PRE75=0` restores the standard kernel). |
| **Decode MoE, Dense & Head** | Expert mode 8 (shared-memory codebook + fused SwiGLU), Volta-tuned interleaved `native_mmvq_il`, latency-hidden hyper-connection projections, `q80_screen` 2-bit LM-head screener, and `SLENDER_ADAPT_FETCH` on `<= 17 GiB` V100 16 GB (pass `--deterministic` for bit-exact repeatability). |

Volta's tensor cores take FP16 inputs with FP32 accumulation (`BF16` weights are converted on the fly).

## Parity & Verification

```bash
cmake -S . -B build/sm70 -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_ENABLE_CUDA=ON -DSTRATA_PARITY_PROMPT_ATTN=ON \
      -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc
cmake --build build/sm70 --target qsa_prompt_attn_parity
CUDA_VISIBLE_DEVICES=0 ./build/sm70/qsa_prompt_attn_parity 32768 2048 5
```

For current benchmark baselines and mandatory verification rules across all GPUs, see [BENCHMARKS.md](BENCHMARKS.md).
