// include/slender/kernels/hip_qsa_attn.hpp - Native AMD RDNA wave32 QSA int8/NVFP4-KV prompt attention.
//
// RDNA 2 (gfx103x): Wave32 FlashAttention with 2-level INT8 Q split + v_dot4_i32_i8 (sdot4) for INT8 Q*K^T,
// or exact FP16 E2M1/UE4M3 unpack + v_dot2_f32_f16 (fdot2) for NVFP4 Q*K^T & P*V, 1-cycle DPP online softmax,
// and optional fused sigmoid output gate -> FP16.
// RDNA 3/3.5/4 (gfx11xx/gfx120x): Compile-guarded native v_wmma_i32_16x16x16_iu8_w32(_gfx12) for INT8 Q*K^T
// + FP16 WMMA P*V, and wave32 fdot2 NVFP4 FlashAttention + fused sigmoid output gate.
//
// Opt-out: SLENDER_HIP_NATIVE_QSA=0.
#pragma once

#include "slender/kernels/qsa_decode_attn.hpp"

#include <cstdint>

namespace slender::kernels {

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

/// Launch native HIP NVFP4-KV (`--kv nvfp4`) wave32 prompt FlashAttention on RDNA 2/3/4.
/// When `qf != nullptr && o16 != nullptr`, fuses `o16[qi * ld16 + h * 256 + d] = half(attn * sigmoid(gate))`
/// and does not write `attn`. Otherwise writes FP32 `attn[n_q, n_head, 256]`.
/// Returns false (nothing launched) if unsupported (geometry, KV format, disabled, or non-RDNA device).
bool hip_qsa_prompt_attn_nvfp4_launch(const float* q, const QsaAttnPools& pools, const int32_t* ids,
                                      const int32_t* steps, int64_t cap, const QsaShapes& s, float* attn,
                                      int64_t n_q, void* stream, const float* qf = nullptr,
                                      uint16_t* o16 = nullptr, int64_t ld16 = 0);

}  // namespace slender::kernels
