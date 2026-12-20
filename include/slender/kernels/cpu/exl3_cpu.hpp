// include/slender/kernels/cpu/exl3_cpu.hpp - Native ExLlamaV3 (EXL3) CPU reference and
// AVX2/FMA/F16C decode kernels (matvec, multi-token nt=1..8, and self-contained expert
// gate/up+SwiGLU and down projections).
//
// Matches `include/slender/kernels/exl3_common.hpp` and upstream `turboderp-org/exllamav3`
// across all supported bitrates (bpw_x2 in {2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16}) and all
// 3 codebooks (cb_id in {0=3inst, 1=mcg, 2=mul1}), with a clean portable scalar fallback
// whenever AVX2+FMA+F16C is not enabled at compile time.
#pragma once

#include "slender/kernels/exl3_common.hpp"

#include <cstddef>
#include <cstdint>

namespace slender::kernels::cpu {

/// Maximum token batch size decoded per pass (larger `nt` values are automatically chunked).
inline constexpr int kExl3MaxBatchTokens = 8;

/// Returns true if this translation unit was compiled with the AVX2+FMA+F16C fast path.
bool exl3_cpu_has_avx2_kernel() noexcept;

/// Lazy, thread-safe 128 KiB IEEE-754 binary16 LUT (65536 uint16_t entries) for `cb_id` in {0, 1, 2}.
/// Built from `exl3_codebook_f16_bits()` so every entry is 0-ULP identical to GPU.
const uint16_t* exl3_codebook_lut_f16(uint8_t cb_id);

/// In-place 128-point normalized Sylvester Walsh-Hadamard transform (`scale = 1/sqrt(128)`).
/// `n` must be divisible by 128. Scalar reference and AVX2/portable entry point.
void hadamard128_f32_scalar(float* x, int n);
void hadamard128_f32(float* x, int n);

/// Fused `out = H_128(suh_f16 * x)` (length `n`, divisible by 128; supports `out == x`).
void exl3_apply_suh_had128(const float* x, const uint16_t* suh_f16, float* out, int n);

/// Fused `out = svh_f16 * H_128(in)` (length `n`, divisible by 128; supports `out == in`).
void exl3_apply_had128_svh(const float* in, const uint16_t* svh_f16, float* out, int n);

/// Deterministic K-split reduction + output Hadamard & svh:
/// `dst = svh_f16 * H_128(acc_lo + acc_hi)` (length `n`, divisible by 128; supports `dst == acc_lo`).
void exl3_reduce_add_had128_svh(const float* acc_lo, const float* acc_hi,
                                const uint16_t* svh_f16, float* dst, int n);

/// Vectorized activation pair: `out[i] = act_fn==1 ? gelu_tanh(g[i])*u[i] : silu(g[i])*u[i]`
/// (supports `out == g`). Uses <=1-ULP AVX2 expf when compiled with AVX2+FMA.
void exl3_apply_act_pair_row(const float* g, const float* u, float* out, int n, int act_fn = 0);

/// Inner matvec on pre-rotated activations `x_rot[t][0..K-1]` over K-slice `[k_start, k_end)`
/// (multiples of 16) and 128-aligned column strip `[col_start, col_end)`.
/// Writes `col_end - col_start` floats per token into `acc_out[t][0 .. col_end - col_start - 1]`
/// (does NOT apply `svh * H_128`).
void exl3_matvec_inner_prerot(const float* const* x_rot, int nt, const uint16_t* trellis,
                              int K, int N, int bpw_x2, uint8_t cb_id,
                              int k_start, int k_end, int col_start, int col_end,
                              float* const* acc_out);

/// Full-K matvec on pre-rotated activations `x_rot[t][0..K-1]` over 128-aligned column strip
/// `[col_start, col_end)`, applying `svh * H_128(acc)` directly into `y_out[t] + col_start`.
void exl3_matvec_prerot_strip(const float* const* x_rot, int nt, const uint16_t* trellis,
                              const uint16_t* svh_f16, int K, int N, int bpw_x2, uint8_t cb_id,
                              int col_start, int col_end, float* const* y_out);

/// Reconstruct inner-basis FP16 weight matrix `W_hat[K, N]` (row-major `uint16_t[K * N]`).
void exl3_reconstruct_inner_f16(const uint16_t* trellis, int K, int N, int bpw_x2, uint8_t cb_id,
                                uint16_t* out_f16);

/// Reconstruct full original-basis FP32 weight matrix `W[K, N] = diag(suh) H_128 W_hat H_128 diag(svh)`
/// in row-major `[K, N]` order (`y = x @ W`).
void exl3_reconstruct_f32(const uint16_t* trellis, const uint16_t* suh_f16, const uint16_t* svh_f16,
                          int K, int N, int bpw_x2, uint8_t cb_id, float* out_f32);

/// Pure scalar reference matvec: `y_out[N] = svh * H_128((H_128(suh * x_f32)) @ W_hat)`.
void exl3_matvec_scalar(const float* x_f32, const uint16_t* trellis, const uint16_t* suh_f16,
                        const uint16_t* svh_f16, int K, int N, int bpw_x2, uint8_t cb_id,
                        float* y_out);

/// Fast multi-token EXL3 matvec (AVX2/FMA/F16C when available, else portable scalar fallback).
/// `x_f32` is contiguous `[nt, K]`, `y_out` is contiguous `[nt, N]`.
/// Writes output columns `[col_start, col_end)` (`col_end < 0` means `N`), safely handling
/// arbitrary non-128-aligned column ranges via covering 128-element Hadamard blocks.
void exl3_matvec_nt(const float* x_f32, int nt, const uint16_t* trellis, const uint16_t* suh_f16,
                    const uint16_t* svh_f16, int K, int N, int bpw_x2, uint8_t cb_id,
                    float* y_out, int col_start = 0, int col_end = -1);

/// Self-contained EXL3 expert gate/up + SwiGLU projection for `nt` contiguous tokens:
/// `x_f32[nt, n_embd]` -> `h_out[nt, n_ff]` for rows `[row_start, row_end)`.
/// Reads `Exl3ExpertHeader` at `blob` and reuses rotated `x` when `kExl3FlagSharedGuSuh` is set.
void exl3_expert_gu_swiglu_nt(const uint8_t* blob, const float* x_f32, int nt, int n_embd, int n_ff,
                              float* h_out, int row_start, int row_end);

/// Self-contained EXL3 expert down projection for `nt` contiguous tokens:
/// `h_f32[nt, n_ff]` -> `y_out[nt, n_embd]` for rows `[row_start, row_end)`.
void exl3_expert_down_nt(const uint8_t* blob, const float* h_f32, int nt, int n_embd, int n_ff,
                         float* y_out, int row_start, int row_end);

/// Pointer-array entry points for `native_gu_rows` / `native_down_rows` (zero extra copies).
/// `act[t]` points to `n_embd` raw FP32 floats; `hq[t]` points to `n_ff` raw FP32 floats.
/// `act_fn`: 0 = SwiGLU `silu(g) * u`, 1 = GeGLU `gelu_tanh(g) * u`.
void exl3_expert_gu_rows(const uint8_t* blob, const void* const* act, int nt, int n_embd, int n_ff,
                         float* const* ff, int row_start, int row_end, int act_fn = 0);

void exl3_expert_down_rows(const uint8_t* blob, const void* const* hq, int nt, int n_embd, int n_ff,
                           float* const* out, int row_start, int row_end);

}  // namespace slender::kernels::cpu
