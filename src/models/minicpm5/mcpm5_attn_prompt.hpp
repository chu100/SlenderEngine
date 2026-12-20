#pragma once
// MiniCPM5 Prefill: Clean Causal GQA 16:1 FlashAttention-2 over Q8_0 KV cache.
// HD=128, NH=32, NKVH=2, scale=1/sqrt(128), fused `out * sigmoid(gate)` epilogue.
// Uses sm_80+ PTX (`mma.m16n8k16.{f32,f16}`, `ldmatrix`, `cp.async.cg 16B`, magic-bias Q8_0 -> FP16 unpack),
// portable to BOTH Ada (sm_89) and Blackwell (sm_120) with 0 stack spills.

#include <cstdint>

#if !defined(SLENDER_USE_HIP)   // HIP: cudaStream_t is hipStream_t (hip_compat/cuda_runtime.h)
struct CUstream_st;
typedef struct CUstream_st* cudaStream_t;
#endif

namespace slender::mcpm5gpu {

/// Pre-load CUDA module & configure dynamic SMEM attribute at model open.
void mcpm5_attn_prompt_warmup();

/// Causal GQA 16:1 FlashAttention-2 prefill over Q8_0 KV cache with optional fused `out * sigmoid(gate)`.
/// - `q`:       FP32 `[ncols][32 * 128]` (already NeoX-RoPE-rotated)
/// - `k_cache`: Q8_0 `[cap][272 B]` (rows `0 .. pos0 + ncols - 1` populated)
/// - `v_cache`: Q8_0 `[cap][272 B]` (rows `0 .. pos0 + ncols - 1` populated)
/// - `gate`:    FP32 `[ncols][32 * 128]` (optional; if non-null, multiplies output by `sigmoid(gate)`)
/// - `out`:     FP32 `[ncols][32 * 128]`
void mcpm5_attn_prompt_q8_tc(const float* q, const void* k_cache, const void* v_cache,
                             const float* gate, float* out,
                             int ncols, int64_t pos0, cudaStream_t s);

}  // namespace slender::mcpm5gpu
