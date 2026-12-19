// include/slender/kernels/qsa_prompt_attn_nvfp4.hpp - Phase 2 dedicated multi-arch NVFP4 fast prompt attention.
//
// Compiled in static library `slender_qsa_nvfp4_tc` (with `120 -> 120a` architecture upgrade matching
// `slender_moe_nvfp4_tc`) and dispatched from `qsa_prompt_attn.cu` when `pools.k_nvfp4 != nullptr` on sm_80+ CUDA:
//   - Path A (Blackwell sm_120a): native block-scaled FP4 MMA (`mxf4nvf4.scale_vec::4X.m16n8k64`) directly on
//     `Nvfp4KvRow` (CH=64, 8Q block-union for G=8, 1Q for G=12 / small n_q).
//   - Path B (Ada sm_89+): TensorBridge FP8 MMA (2-term FP16 QK + `m16n8k32.f32.e4m3.e4m3.f32` PV,
//     0-ULP 1-PRMT E2M1->E4M3 bridge, zero V-rescaling; selectable via `SLENDER_NVFP4_PF_PATH=fp8`).
//   - Path C (Ampere sm_80/86, Ada sm_89, & plain sm_120): fast 2-part INT8 IMMA (`m16n8k16` QK + `m16n8k32` PV
//     at full 4x peak rate with exact INT32 accumulation and 1-PRMT `2*E2M1 -> int8_t` decode on `Nvfp4KvRow`).
//
// Environment controls:
//   - SLENDER_NVFP4_FAST_PF=0 : opt out back to universal Phase 1 KV_MODE=5 kernel in qsa_prompt_attn.cu.
//   - SLENDER_NVFP4_PF_PATH=auto|fp4|fp8|imma : force a specific architecture path (for A/B & parity testing).
#pragma once

#include "slender/kernels/qsa_decode_attn.hpp"

#include <cstdint>

namespace slender::kernels {

/// Launch fast multi-arch NVFP4 prompt attention. Returns true if launched, false to fall back to KV_MODE=5.
bool qsa_prompt_attn_nvfp4_fast(const float* q, const QsaAttnPools& pools, const int32_t* ids,
                                const int32_t* steps, int64_t cap, const QsaShapes& s, float* attn,
                                int64_t n_q, void* stream, const float* qf = nullptr,
                                uint16_t* o16 = nullptr, int64_t ld16 = 0);

/// Test/benchmark helper: override path selector (-1 = env/auto, 0 = auto, 1 = fp4, 2 = imma, 3 = fp8).
void qsa_prompt_attn_nvfp4_set_path(int path);

}  // namespace slender::kernels
