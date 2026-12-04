#pragma once
// Portable sm_80+ Direct INT8 Tensor-Core GEMM for GGML Q8_0 (8), Q4_K (12), Q5_K (13), and Q6_K (14) weights
// (`mma.sync.aligned.m16n8k32.s8` / `m16n8k16.s8`).
//
// Reads quantized weights directly in place via coalesced `cp.async.cg 16B` (zero FP16/BF16 dequantization traffic,
// zero extra VRAM, 0-spill on Ampere sm_86, Ada sm_89, and Blackwell sm_120).

#include <cstddef>
#include <cstdint>

namespace strata::kernels::q8tc {

/// Bytes needed for quantized activation planes (`int8_t[T][K]` + `float[T][K/32]`, each 256-byte aligned).
size_t act_bytes(int T, int K);

/// Bytes needed for K-quant activation planes (`int8_t[T][K]` + `float[T][K/32]` scales + `float[T][K/32]` sums,
/// each 256-byte aligned), used by Q4_K (12) and Q5_K (13) for exact `dmin * sum_x` accumulation.
size_t act_bytes_kq(int T, int K);

/// True when `dev` (default `-1` = current CUDA device) is sm_80+ with compiled sm_80+ Q8 TC kernels.
/// Also configures the 72 KiB dynamic shared-memory opt-in on the 128x128 kernel once per device.
bool available(int dev = -1);

/// Quantize FP16 `x_f16[T][K]` (`K % 32 == 0`, 8-byte aligned) into block-32 Q8 activation planes inside `act_buf`.
void quantize_act_f16(const uint16_t* x_f16, void* act_buf, int T, int K, void* stream);

/// Quantize FP16 `x_f16[T][K]` (`K % 32 == 0`, 8-byte aligned) into block-32 Q8 activation planes + exact FP32 block
/// sums inside `act_buf` (sized by `act_bytes_kq`).
void quantize_act_f16_kq(const uint16_t* x_f16, void* act_buf, int T, int K, void* stream);

/// Compute `Y[t][n] = dot(X_q8[t], W_q8_0[n])` (row stride `ldy >= N`) directly on INT8 Tensor Cores.
/// Requires `K >= 256`, `K % 256 == 0`, and `W_q8_0` 16-byte aligned.
void gemm_q8_0(const void* W_q8_0, const void* act_buf, float* Y, int T, int N, int K, int ldy, void* stream);

/// Compute `Y[t][n] = dot(X_q8[t], W_kq[n])` (row stride `ldy >= N`) directly on INT8 Tensor Cores for
/// `ggml_type` in `{12 (Q4_K), 13 (Q5_K), 14 (Q6_K)}`.
/// `act_buf` must be prepared with `quantize_act_f16_kq` for Q4_K/Q5_K or `quantize_act_f16` for Q6_K.
/// Requires `K >= 256`, `K % 256 == 0`, `N >= 64`, `N % 64 == 0`, and `W_kq` 16-byte aligned.
void gemm_kq(int ggml_type, const void* W_kq, const void* act_buf, float* Y, int T, int N, int K, int ldy,
             void* stream);

}  // namespace strata::kernels::q8tc
