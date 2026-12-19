// include/slender/kernels/hip_dense_gemv.hpp - Native AMD RDNA wave32 decode dense GEMV (Q8_0, Q4_K, Q5_K, Q6_K, BF16, FP16).
//
// Zero-extra-VRAM, zero-LDS-barrier, 1-cycle DPP wave32 decode GEMVs for T = 1..8:
//   - Q8_0 x Q8_1 (single & dual-matrix fused pair): 4-byte-aligned 8-block (256-elem) coalesced loads,
//     1-cycle DPP quad broadcast + row_shl:1 unpack, native sdot4 (gfx103x) / sudot4 (gfx11/gfx12),
//     zero dead warps on small-K shapes (shared_down n_in=512).
//   - Q4_K / Q5_K / Q6_K x Q8_1 (single & dual-matrix fused pair): coalesced 64-bit/32-bit superblock loads,
//     branchless scale unpack, native sdot4 (gfx103x) / sudot4 (gfx11/gfx12) + 1-cycle DPP wave32 reduction.
//   - BF16 x FP32 (single & aux-fused router + shared_gate_inp): 128-bit uint4/float4 coalesced loads,
//     1-cycle DPP wave32 reduction, 1-wave-per-block CU spreading for small n_out (ab, k_idx).
//   - FP16 x FP32: 128-bit uint4/float4 coalesced loads, native v_dot2_f32_f16 (fdot2) + DPP reduction.
//
// Opt-out: SLENDER_HIP_NATIVE_GEMV=0.
#pragma once

#include "slender/kernels/native_mmvq.hpp"

#include <cstdint>

namespace slender::kernels {

/// Returns true if native RDNA wave32 HIP decode dense GEMV is enabled on the current device
/// (false off HIP, on gfx906, or when SLENDER_HIP_NATIVE_GEMV=0).
bool hip_dense_gemv_enabled();

/// Returns true if zero-extra-VRAM in-place SoA Q8S repack is enabled on the current HIP device
/// (false off HIP, on gfx906, when SLENDER_Q8S_INPLACE=0, SLENDER_Q8_PACKED=1, or SLENDER_DENSE_MMQ=1).
bool hip_dense_gemv_q8s_enabled();

/// Native RDNA wave32 multi-segment (1..3) SoA Q8S x Q8_1 decode GEMV for ncols in 1..16 sharing X_q8_1.
/// Used for single Q8S matrices, fused GDN qkv+z, and fused QSA K+V / Q+K+V.
/// On RDNA3/4 (gfx110x/gfx120x), dispatches to native INT8 WMMA for ncols >= 4.
/// Returns false if any segment is not registered as 16B-aligned SoA Q8S or unsupported.
bool hip_dense_gemv_q8s_segs(const Q8SegDesc* segs, int n_segs, const void* x_q8_1,
                             int n_in, int ncols, void* stream);

/// Native RDNA wave32 Q8_0 x Q8_1 decode GEMV for ncols in 1..8:
///   y[c * n_out + o] = W_q8_0[o, :] . X_q8_1[c, :]
/// Returns false if unsupported/disabled (leaving y untouched so caller falls back).
bool hip_dense_gemv_q8_0(const void* w_q8_0, const void* x_q8_1, float* y,
                         int n_in, int n_out, int ncols, void* stream);

/// Native RDNA wave32 dual-matrix Q8_0 x Q8_1 decode GEMV for ncols in 1..8 sharing X_q8_1:
///   y1[c * n_out1 + o] = W1[o, :] . X[c, :]
///   y2[c * n_out2 + o] = W2[o, :] . X[c, :]
/// When n_out1 == n_out2 (shared_gate + shared_up), computes both rows in the same wave to halve X reads.
/// When n_out1 != n_out2 (gdn_qkv + gdn_z), runs both matrices in one fused launch.
/// Returns false if unsupported/disabled.
bool hip_dense_gemv_q8_0_dual(const void* w1_q8_0, const void* w2_q8_0, const void* x_q8_1,
                              float* y1, float* y2, int n_in, int n_out1, int n_out2,
                              int ncols, void* stream);

/// Native RDNA wave32 Q4_K x Q8_1 decode GEMV for ncols in 1..8:
///   y[c * ldy + o] = W_q4k[o, :] . X_q8_1[c, :]
/// When ldy <= 0, defaults to n_out. Returns false if unsupported/disabled.
bool hip_dense_gemv_q4k(const void* w_q4k, const void* x_q8_1, float* y,
                        int n_in, int n_out, int ncols, int64_t ldy, void* stream);

/// Native RDNA wave32 dual-matrix Q4_K x Q8_1 decode GEMV for ncols in 1..8 sharing X_q8_1.
bool hip_dense_gemv_q4k_dual(const void* w1_q4k, const void* w2_q4k, const void* x_q8_1,
                             float* y1, float* y2, int n_in, int n_out1, int n_out2,
                             int ncols, int64_t ldy1, int64_t ldy2, void* stream);

/// Native RDNA wave32 Q5_K x Q8_1 decode GEMV for ncols in 1..8:
///   y[c * ldy + o] = W_q5k[o, :] . X_q8_1[c, :]
/// When ldy <= 0, defaults to n_out. Returns false if unsupported/disabled.
bool hip_dense_gemv_q5k(const void* w_q5k, const void* x_q8_1, float* y,
                        int n_in, int n_out, int ncols, int64_t ldy, void* stream);

/// Native RDNA wave32 dual-matrix Q5_K x Q8_1 decode GEMV for ncols in 1..8 sharing X_q8_1.
bool hip_dense_gemv_q5k_dual(const void* w1_q5k, const void* w2_q5k, const void* x_q8_1,
                             float* y1, float* y2, int n_in, int n_out1, int n_out2,
                             int ncols, int64_t ldy1, int64_t ldy2, void* stream);

/// Native RDNA wave32 Q6_K x Q8_1 decode GEMV for ncols in 1..8:
///   y[c * ldy + o] = W_q6k[o, :] . X_q8_1[c, :]
/// When ldy <= 0, defaults to n_out. Returns false if unsupported/disabled.
bool hip_dense_gemv_q6k(const void* w_q6k, const void* x_q8_1, float* y,
                        int n_in, int n_out, int ncols, int64_t ldy, void* stream);

/// Native RDNA wave32 dual-matrix Q6_K x Q8_1 decode GEMV for ncols in 1..8 sharing X_q8_1.
bool hip_dense_gemv_q6k_dual(const void* w1_q6k, const void* w2_q6k, const void* x_q8_1,
                             float* y1, float* y2, int n_in, int n_out1, int n_out2,
                             int ncols, int64_t ldy1, int64_t ldy2, void* stream);

/// Native RDNA wave32 BF16 x FP32 decode GEMV for ncols in 1..8:
///   y[c * ldy + o] = W_bf16[o, :] . X_f32[c * ldx + :]
/// Optional 1-row auxiliary matrix (w_aux, y_aux, ldy_aux) fuses router + shared_gate_inp in 1 launch.
/// Returns false if unsupported/disabled.
bool hip_dense_gemv_bf16(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                         int n_in, int n_out, int ncols, void* stream,
                         const uint16_t* w_aux = nullptr, float* y_aux = nullptr, int64_t ldy_aux = 0);

/// Native RDNA wave32 FP16 x FP32 decode GEMV for ncols in 1..8:
///   y[c * ldy + o] = W_f16[o, :] . X_f32[c * ldx + :]
/// Returns false if unsupported/disabled.
bool hip_dense_gemv_f16(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                        int n_in, int n_out, int ncols, void* stream);

}  // namespace slender::kernels
