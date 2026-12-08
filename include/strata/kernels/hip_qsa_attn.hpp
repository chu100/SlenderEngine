// include/strata/kernels/hip_qsa_attn.hpp - Native AMD RDNA wave32 QSA int8-KV prompt attention.
//
// RDNA 2 (gfx103x): Wave32 FlashAttention with 2-level INT8 Q split + v_dot4_i32_i8 (sdot4) for Q*K^T,
// 1-cycle DPP online softmax, v_dot2_f32_f16 (fdot2) for P*V, and optional fused sigmoid output gate -> FP16.
// RDNA 3/3.5/4 (gfx11xx/gfx120x): Compile-guarded native v_wmma_i32_16x16x16_iu8_w32(_gfx12) for Q*K^T
// + FP16 WMMA P*V + fused sigmoid output gate.
//
// Opt-out: SLENDER_HIP_NATIVE_QSA=0.
#pragma once

#include "strata/kernels/qsa_decode_attn.hpp"

#include <cstdint>

namespace strata::kernels {

/// Returns true if the native HIP QSA int8-KV prompt attention kernel is enabled and supported on the
/// current device (false off HIP, on gfx906, or when SLENDER_HIP_NATIVE_QSA=0).
bool hip_qsa_prompt_attn_enabled();

/// Launch native HIP int8-KV prompt attention.
/// When `qf != nullptr && o16 != nullptr`, fuses `o16[qi * ld16 + h * 256 + d] = half(attn * sigmoid(gate))`
/// and does not write `attn`. Otherwise writes FP32 `attn[n_q, n_head, 256]`.
/// Returns false (nothing launched) if unsupported (geometry, KV format, disabled, or non-RDNA device).
bool hip_qsa_prompt_attn_launch(const float* q, const QsaAttnPools& pools, const int32_t* ids,
                                const int32_t* steps, int64_t cap, const QsaShapes& s, float* attn,
                                int64_t n_q, void* stream, const float* qf = nullptr,
                                uint16_t* o16 = nullptr, int64_t ld16 = 0);

}  // namespace strata::kernels
