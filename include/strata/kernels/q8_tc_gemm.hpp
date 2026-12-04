#pragma once
// Portable sm_80+ Direct INT8 Tensor-Core GEMM for GGML Q8_0 weights (`mma.sync.aligned.m16n8k32.s8`).
//
// Reads Q8_0 weights directly in place via coalesced `cp.async.cg 16B` (zero FP16/BF16 dequantization traffic,
// zero extra VRAM, 0-spill on Ada sm_89 and Blackwell sm_120).

#include <cstddef>
#include <cstdint>

namespace strata::kernels::q8tc {

/// Bytes needed for quantized activation planes (`int8_t[T][K]` + `float[T][K/32]`, each 256-byte aligned).
size_t act_bytes(int T, int K);

/// True when `dev` (default `-1` = current CUDA device) is sm_80+ with compiled sm_80+ Q8 TC kernels.
/// Also configures the 72 KiB dynamic shared-memory opt-in on the 128x128 kernel once per device.
bool available(int dev = -1);

/// Quantize FP16 `x_f16[T][K]` (`K % 32 == 0`, 8-byte aligned) into block-32 Q8 activation planes inside `act_buf`.
void quantize_act_f16(const uint16_t* x_f16, void* act_buf, int T, int K, void* stream);

/// Compute `Y[t][n] = dot(X_q8[t], W_q8_0[n])` (row stride `ldy >= N`) directly on INT8 Tensor Cores.
/// Requires `K >= 256`, `K % 256 == 0`, and `W_q8_0` 16-byte aligned.
void gemm_q8_0(const void* W_q8_0, const void* act_buf, float* Y, int T, int N, int K, int ldy, void* stream);

}  // namespace strata::kernels::q8tc
