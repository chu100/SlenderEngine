#pragma once
// Stage 2 Prefill: Direct INT8 Tensor-Core GEMM for GGML Q8_0 weights (`mma.sync.aligned.m16n8k32.s8`, sm_80+ portable).
//
// Reads Q8_0 weights directly in place via coalesced `cp.async.cg 16B` (zero BF16 dequantization traffic, zero extra
// VRAM, works identically on Blackwell sm_120 and Ada sm_89 RTX 4070 Ti at 2x-4x higher TC throughput than BF16).
// Supports multi-segment epilogue scattering so fused trunk `b.proj` (`q|rel|gate|sink[|k|v]`) runs in ONE launch!

#include <cstddef>
#include <cstdint>

namespace slender::ink2gpu::q8pf {

constexpr int kMaxSegs = 6;

struct OutSeg {
    float* dst = nullptr;   // [T][rows] row-major FP32 output buffer
    int row0 = 0;           // starting row inside the weight matrix (multiple of 8)
    int rows = 0;           // number of rows in this segment (multiple of 8)
};

/// Bytes needed inside caller scratch (`pf_x`) for quantized activation planes (`int8_t[T][K]` + `float[T][K/32]`).
size_t act_bytes(int T, int K);

/// Quantize FP32 `x[T][K]` (`K % 128 == 0`) into block-32 Q8 activation planes inside `act_buf`.
void quantize_act(const float* x, void* act_buf, int T, int K, void* stream);

/// Fused RMSNorm + block-32 Q8 activation quantize (`x[ncols][K]` -> `q8_out` in `act_bytes(ncols, K)` layout).
/// Applies `y[t][k] = x[t][k] * (1 / sqrt(mean(x[t]^2) + eps)) * (w ? w[k] : 1)` then quantizes into `q8_out`.
/// Requires `K % 32 == 0` (and `x`, `w` 16B-aligned). Accepts `cudaStream_t` or `void*` for `stream`.
void rmsnorm_quantize_q8_act(const float* x, const float* w, float eps, void* q8_out, int ncols, int K, void* stream);

/// Compute `Y_seg[t][r - seg.row0] = dot(X[t], W_q8_0[r])` directly on INT8 Tensor Cores (`m16n8k32.s8`).
/// Requires `K % 256 == 0` (so every Q8_0 weight row is 16-byte aligned: `NE=2304`, `3072`) and `w_q8` 16B-aligned.
void gemm_q8_0_multi(const void* w_q8, const void* act_buf, int T, int N, int K,
                     const OutSeg* segs, int n_segs, void* stream);

/// Pre-load CUDA module and query kernel attributes at model open.
void warmup();

/// Single-output convenience wrapper.
inline void gemm_q8_0(const void* w_q8, const void* act_buf, float* y, int T, int N, int K, void* stream) {
    OutSeg s{y, 0, N};
    gemm_q8_0_multi(w_q8, act_buf, T, N, K, &s, 1, stream);
}

}  // namespace slender::ink2gpu::q8pf
