// include/slender/kernels/lora.hpp - CUDA/HIP LoRA kernels for decode, verify, and prefill (2D dense + 3D MoE).
//
// All kernels are CUDA-graph-capture-safe (zero allocations, zero host sync) and written for STACK 0 / LOCAL 0.
// Uses opaque `void* stream` and `void* blas` handles (implicitly convertible from `cudaStream_t` / `hipStream_t`
// and `cublasHandle_t` / `hipblasHandle_t`) so host headers need not pull in CUDA/cuBLAS headers.
// When `SLENDER_HAVE_LORA` is not defined (Metal / SYCL / CPU-only builds), inline no-op stubs keep linking clean.
#pragma once

#include <cstdint>

#include "slender/core/lora.hpp"

namespace slender::kernels {

#if defined(SLENDER_HAVE_LORA)

/// Dense FP32 decode/verify LoRA: `y[t, :] += (x[t, :] @ A^T * scales) @ B_T` for `t in [0, n_tok)`.
/// - `x`:         device FP32 [n_tok, ldx] (if `ldx <= 0`, uses `lt.in_dim`)
/// - `lt`:        loaded 2D `LoraTensor` (`d_a` F16 [rank, in_dim], `d_b_t` F16 [rank, out_dim], `d_scales` FP32 [rank])
/// - `y`:         device FP32 [n_tok, ldy] (if `ldy <= 0`, uses `lt.out_dim`)
/// - `scratch_h`: caller-owned device FP32 scratch of at least `n_tok * lt.rank` floats
/// - `stream`:    `cudaStream_t` / `hipStream_t` (or nullptr for default stream)
void lora_add_f32(const float* x, const slender::core::LoraTensor& lt, float* y, int n_tok,
                  float* scratch_h, int ldx, int ldy, void* stream);

/// Token embedding LoRA lookup: `emb[t, d] += sum_k (A_emb[tok[t], k] * scales[k]) * B_T_emb[k, d]`.
/// - `tok`:    device int32 [n_tok]
/// - `lt`:     loaded `token_embd.weight` `LoraTensor` (`d_a` F16 [V, rank], `d_b_t` F16 [rank, N])
/// - `emb`:    device FP32 [n_tok, ld_emb] (if `ld_emb <= 0`, uses `lt.out_dim`)
/// - `stream`: `cudaStream_t` / `hipStream_t`
void lora_embd_add_f32(const int32_t* tok, const slender::core::LoraTensor& lt, float* emb, int n_tok,
                       void* stream, int ld_emb = 0);

/// Fused 1-launch 3D MoE grouped decode/verify LoRA matching `native_expert_grouped` indexing:
/// - `x_by_tok == true` (gate / up):
///     input row for entry `idx` is `x_rows + ent_tok[idx] * lt.in_dim`,
///     output row for entry `idx` is `out_rows + idx * out_stride`.
/// - `x_by_tok == false` (down):
///     input row for entry `idx` is `x_rows + idx * lt.in_dim`,
///     output row for entry `idx` is `out_rows + (ent_dst ? ent_dst[idx] : idx) * out_stride`.
/// - Expert id per group `g < *n_groups` is resolved on device as `e = ent_ids[ent_dst ? ent_dst[grp_start[g]] : grp_start[g]]`.
void lora_moe_grouped_add(const float* x_rows, bool x_by_tok, const int32_t* ent_tok, const int32_t* ent_dst,
                          const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_ids,
                          int cap_groups, const slender::core::LoraMoeTensor& lt, float* out_rows,
                          int out_stride, void* stream);

/// Dense F16-input prefill LoRA via cuBLAS/hipBLAS (`CUBLAS_COMPUTE_32F`):
///   `H_f16 = X_f16 @ A^T` (using scratch `pf_h` of `n_tok * lt.rank` halfs),
///   optional per-rank scale pass when `!lt.uniform_scale`,
///   `Y_f32 += scale * (H_f16 @ B_T)` respecting `ldx` / `ldy` (<= 0 defaults to `in_dim` / `out_dim`).
void lora_prefill_add_f16(const void* x_f16, const slender::core::LoraTensor& lt, float* y, int n_tok,
                          void* pf_h, int ldx, int ldy, void* blas, void* stream);

/// Dense BF16-input prefill LoRA:
///   Stage 1 computes `H_f16 = (X_bf16 @ A_f16^T) * scales` into `pf_h` (`n_tok * lt.rank` halfs),
///   Stage 2 accumulates `Y_f32 += H_f16 @ B_T_f16` via cuBLAS/hipBLAS (`CUBLAS_COMPUTE_32F`).
void lora_prefill_add_bf16(const void* x_bf16, const slender::core::LoraTensor& lt, float* y, int n_tok,
                           void* pf_h, int ldx, int ldy, void* blas, void* stream);

/// Grouped tiled 3D MoE prefill LoRA over device `(expert_ids, row_bounds)` arrays (`n_groups` active experts).
/// Expert `g in [0, n_groups)` has expert id `expert_ids[g]` and row range `[row_bounds[g], row_bounds[g + 1])`.
/// - `x_is_f16 == false`: `x` is FP32 (`const float*`), row stride `ldx` (<= 0 defaults to `lt.in_dim`).
/// - `x_is_f16 == true`:  `x` is F16 (`const uint16_t*` / `const half*`), row stride `ldx` (<= 0 defaults to `lt.in_dim`).
/// - If `src_idx != nullptr`, row `r` reads `x` at row `src_idx[r]`; else reads `x` at row `r - x_row_base`.
/// - Output row `r` writes `y[(r - y_row_base) * ldy + o * out_col_stride] += delta` (`ldy <= 0` defaults to `lt.out_dim`).
///   (`out_col_stride = 2` directly supports interleaved gate/up `GU` buffers; `1` supports split `GU` and `Dm`.)
/// Input activation encoding for `lora_moe_prefill_add_kind`:
/// - `F32`: dense float32 rows (`ldx` elements per row)
/// - `F16`: dense float16 rows (`ldx` elements per row)
/// - `FusedI8_80B`: moe_fused / moe_fused_iq int8 SwiGLU rows (80 bytes per 64 elements: 64 int8 + `{float d0, float d1, s0, s1}`)
enum class LoraXKind : int { F32 = 0, F16 = 1, FusedI8_80B = 2 };

void lora_moe_prefill_add(const void* x, bool x_is_f16, const int32_t* expert_ids, const int32_t* row_bounds,
                          int n_groups, const slender::core::LoraMoeTensor& lt, float* y, int ldx, int ldy,
                          void* stream, const int32_t* src_idx = nullptr, int out_col_stride = 1,
                          int x_row_base = 0, int y_row_base = 0);

void lora_moe_prefill_add_kind(const void* x, LoraXKind x_kind, const int32_t* expert_ids, const int32_t* row_bounds,
                               int n_groups, const slender::core::LoraMoeTensor& lt, float* y, int ldx, int ldy,
                               void* stream, const int32_t* src_idx = nullptr, int out_col_stride = 1,
                               int x_row_base = 0, int y_row_base = 0);

#else

inline void lora_add_f32(const float*, const slender::core::LoraTensor&, float*, int, float*, int, int, void*) {}
inline void lora_embd_add_f32(const int32_t*, const slender::core::LoraTensor&, float*, int, void*, int = 0) {}
inline void lora_moe_grouped_add(const float*, bool, const int32_t*, const int32_t*, const int32_t*,
                                 const int32_t*, const int32_t*, int, const slender::core::LoraMoeTensor&,
                                 float*, int, void*) {}
inline void lora_prefill_add_f16(const void*, const slender::core::LoraTensor&, float*, int, void*, int, int,
                                 void*, void*) {}
inline void lora_prefill_add_bf16(const void*, const slender::core::LoraTensor&, float*, int, void*, int, int,
                                  void*, void*) {}
enum class LoraXKind : int { F32 = 0, F16 = 1, FusedI8_80B = 2 };
inline void lora_moe_prefill_add(const void*, bool, const int32_t*, const int32_t*, int,
                                 const slender::core::LoraMoeTensor&, float*, int, int, void*,
                                 const int32_t* = nullptr, int = 1, int = 0, int = 0) {}
inline void lora_moe_prefill_add_kind(const void*, LoraXKind, const int32_t*, const int32_t*, int,
                                      const slender::core::LoraMoeTensor&, float*, int, int, void*,
                                      const int32_t* = nullptr, int = 1, int = 0, int = 0) {}

#endif

}  // namespace slender::kernels
