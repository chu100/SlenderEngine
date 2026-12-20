// include/slender/kernels/hip_dense_gemm.hpp - Native AMD RDNA wave32 FP16/BF16 -> FP32 dense prefill GEMM.
//
// Computes Y_f32[T, N] = X[T, K] * W[N, K]^T + beta * Y_f32[T, N] with exact FP32 accumulation & FP32 output:
//   - RDNA 2 (gfx103x): double-buffered wave32 register-tiled 128x128 & 64x64 micro-kernels using native
//     v_dot2_f32_f16 (__builtin_amdgcn_fdot2) for FP16 and exact FP32 FMA for BF16, plus a skinny wave32
//     DPP kernel for N = 1..8 (eliminates the 418 ms rocBLAS stall on HC inject N=4, K=8192).
//   - RDNA 3/3.5/4 (gfx11xx/gfx120x): compile-guarded native WMMA FP16/BF16 -> FP32.
//
// Opt-out: SLENDER_HIP_NATIVE_GEMM=0.
#pragma once

#include <cstdint>

namespace slender::kernels {

/// Returns true if native HIP dense prefill GEMM is enabled on the current device
/// (false off HIP, on gfx906, or when SLENDER_HIP_NATIVE_GEMM=0).
bool hip_dense_gemm_enabled();

/// Launch native HIP FP16 -> FP32 dense GEMM: Y[t*ldy + n] = X[t*ldx + :] . W[n*K + :] + beta * Y.
/// Returns false if unsupported (shape/alignment/disabled), leaving Y untouched so caller falls back.
bool hip_dense_gemm_f16(const uint16_t* X, const uint16_t* W, float* Y,
                        int64_t T, int64_t N, int64_t K, int64_t ldx, int64_t ldy,
                        float beta, void* stream);

/// Launch native HIP BF16 -> FP32 dense GEMM: Y[t*ldy + n] = X[t*ldx + :] . W[n*K + :] + beta * Y.
/// Returns false if unsupported (shape/alignment/disabled), leaving Y untouched so caller falls back.
bool hip_dense_gemm_bf16(const uint16_t* X, const uint16_t* W, float* Y,
                         int64_t T, int64_t N, int64_t K, int64_t ldx, int64_t ldy,
                         float beta, void* stream);

}  // namespace slender::kernels
