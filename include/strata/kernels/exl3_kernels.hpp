// include/strata/kernels/exl3_kernels.hpp - Native ExLlamaV3 (EXL3) GPU kernels:
//   - CUDA sm_80+ (sm_86 / sm_89 / sm_120) Tensor-Core mma.sync.m16n8k16 decode & verify kernels
//   - AMD RDNA2 (gfx1032) HIP Wave32 v_dot2_f32_f16 decode & verify kernels
//   - Fused 2D H_128 FP16 weight reconstruction kernels for prefill HGEMM & parity verification.
#pragma once

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

#include "strata/kernels/exl3_common.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

/// Whether native EXL3 GPU expert kernels are supported on the current device for the given
/// (gate, up, down) type IDs and (n_embd, n_ff) dimensions.
/// Returns true on CUDA sm_80+ (Ampere / Ada / Blackwell) and AMD HIP (Wave32) when all three
/// types are valid kExl3_* IDs and n_embd, n_ff are positive multiples of 128.
bool exl3_expert_supported(int gate_type, int up_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept;

/// Grouped EXL3 MoE expert forward pass (decode / verify):
///   For each active group g in [0, *n_groups):
///     blob = (const uint8_t*) grp_ptr[g]  (starts with 64-byte Exl3ExpertHeader)
///     For each entry e in [grp_start[g], grp_start[g+1]):
///       x     = x_f32[ent_tok[e] * n_embd .. +n_embd)
///       g_val = svh_g * H_128(H_128(suh_g * x) @ W_gate)
///       u_val = svh_u * H_128(H_128(suh_u * x) @ W_up)
///       h[e]  = act(g_val) * u_val          (L.act == 0: SwiGLU, L.act == 1: GeGLU)
///       out[ent_dst[e] * n_embd .. +n_embd) = svh_d * H_128(H_128(suh_d * h[e]) @ W_down)
///
/// `scratch` must hold at least `cap_entries * n_ff * sizeof(float)` bytes (satisfied by
/// `native_expert_scratch_bytes`). Zero host sync; 100% CUDA Graph capture safe.
void exl3_expert_grouped(const NativeExpertLayout& L,
                         const unsigned long long* grp_ptr,
                         const int32_t* grp_start,
                         const int32_t* n_groups,
                         const int32_t* ent_dst,
                         const int32_t* ent_tok,
                         int64_t cap_groups,
                         int64_t cap_entries,
                         const float* x_f32,
                         void* scratch,
                         float* out,
                         void* stream,
                         int64_t grid_groups = 0);

/// Reconstruct a single EXL3 matrix W = diag(suh) @ H_128 @ W_hat @ H_128 @ diag(svh) (logical [K, N])
/// into row-major transposed FP16 [N, K] (row n has K contiguous FP16 elements, matching cuBLAS/GGUF layout).
/// Optional `row_stride` (in half elements; 0 => K) and `row_offset` (in half elements) support interleaved outputs.
void exl3_reconstruct_matrix_f16(const uint16_t* trellis,
                                 const uint16_t* suh,
                                 const uint16_t* svh,
                                 int64_t K,
                                 int64_t N,
                                 int bpw_x2,
                                 uint8_t cb_id,
                                 uint16_t* dst_nk,
                                 void* stream,
                                 int64_t row_stride = 0,
                                 int64_t row_offset = 0);

/// Reconstruct gate and up projections from an EXL3 expert blob into separate [n_ff, n_embd] FP16 matrices.
void exl3_reconstruct_gu_f16(const void* blob,
                             int64_t n_embd,
                             int64_t n_ff,
                             uint16_t* W_gate_out,
                             uint16_t* W_up_out,
                             void* stream);

/// Reconstruct gate and up projections from an EXL3 expert blob into prefill's interleaved [2*n_ff, n_embd]
/// FP16 layout (row 2*r = gate row r, row 2*r+1 = up row r), matching `iq_dequant_gu_f16`.
void exl3_reconstruct_gu_interleaved_f16(const void* blob,
                                         int64_t n_embd,
                                         int64_t n_ff,
                                         uint16_t* dst_interleaved,
                                         void* stream);

/// Reconstruct down projection from an EXL3 expert blob into row-major [n_embd, n_ff] FP16,
/// matching `iq_dequant_f16`.
void exl3_reconstruct_down_f16(const void* blob,
                               int64_t n_embd,
                               int64_t n_ff,
                               uint16_t* W_down_out,
                               void* stream);

}  // namespace strata::kernels
