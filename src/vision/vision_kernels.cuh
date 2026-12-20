// src/vision/vision_kernels.cuh - device kernels for the Slender CUDA vision encoder (Qwen4 + Gemma 4).
//
// Activations:
//   x   : fp32 residual stream [n][E] (E = 1152)
//   act : bf16 GEMM input
//   g   : fp32 GEMM output
//   q,k,v: fp16 head-major [16 heads][n][80] (72 real dims + 8 zero-padded cols)
#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace slender::vision {

// ---- Shared / FlashAttention ----------------------------------------------------------------------------------------

/// Full attention of queries [q_begin, q_end) over all n keys, 16 heads of `head_dim` (72 or 64).
/// Output: [q_end - q_begin][16 * head_dim] bf16 (head h at columns h * head_dim).
void launch_attention(const __half* q, const __half* k, const __half* v, __nv_bfloat16* out, int n, int q_begin,
                      int q_end, int head_dim, float scale_log2, cudaStream_t s);

/// y[i] = bf16(x[i]) for i < count.
void launch_to_bf16(const float* x, __nv_bfloat16* y, size_t count, cudaStream_t s);

/// y[i] = fp16(clamp(bf16_to_f32(x[i]), -65504, 65504)) for i < count (pre-sm_80 FP16 TC GEMM path).
void launch_bf16_to_fp16(const __nv_bfloat16* x, __half* y, size_t count, cudaStream_t s);

// ---- GPU 2-Pass Separable Bicubic Resize (Pillow-exact 22-bit fixed-point taps) -------------------------------------

/// Number of filter taps along one axis for bicubic resampling from `in_n` to `out_n`.
int bicubic_ksize(int in_n, int out_n);

/// Exact device scratch bytes required by `launch_resize_rgb_bicubic` for (sw, sh) -> (dw, dh).
size_t resize_rgb_scratch_bytes(int sw, int sh, int dw, int dh);

/// Resizes interleaved uint8 RGB `d_src` (sw x sh) into `d_dst` (dw x dh) on GPU using 2-pass separable bicubic
/// resampling (horizontal then vertical, Pillow a = -0.5, 22-bit fixed-point weights). `d_scratch` must have at
/// least `resize_rgb_scratch_bytes(sw, sh, dw, dh)` bytes (256-byte aligned).
void launch_resize_rgb_bicubic(const uint8_t* d_src, int sw, int sh, uint8_t* d_dst, int dw, int dh, void* d_scratch,
                               size_t scratch_bytes, cudaStream_t s);

// ---- Qwen3-VL / Qwen4 Tower (E = 1152, H = 16, D = 72, DP = 80, P = 16, merge = 2) ----------------------------------

/// GPU RGB-u8 -> normalized BF16 patchify in 2x2 merge order: rows [n][3 * 16 * 16] (channel, row, col).
/// When `std_half` is true (mean = 0.5, std = 0.5), computes exact (v - 127.5f) / 127.5f; otherwise uses mean/std.
void launch_qwen_patch_rows(const uint8_t* rgb, int w, int gx, float m0, float m1, float m2, float s0, float s1,
                            float s2, bool std_half, __nv_bfloat16* rows, int n, cudaStream_t s);

/// x[t] += patch bias + bilinear position embedding (48x48 table) for merge-order patch row t.
void launch_embed_finish(float* x, const float* bias, const float* pos_table, int n, int gx, int gy, cudaStream_t s);

/// tab[t][j] = (cos, sin) of the 2D rotary angle for pair j (0..35) at merge-order row t.
void launch_rope_table(float* tab, int n, int gx, cudaStream_t s);

/// y[t] = bf16((x[t] - mean) / sqrt(var + eps) * w + b); rows of `cols` (1152 or 1024).
void launch_layernorm(const float* x, const float* w, const float* b, __nv_bfloat16* y, int n, int cols, float eps,
                      cudaStream_t s);

/// g [n][3456] + bias, 2D RoPE on q and k, split into fp16 head-major q, k, v ([16][n][80]).
void launch_qkv_epilogue(const float* g, const float* bias, const float* rope, __half* q, __half* k, __half* v, int n,
                         cudaStream_t s);

/// x[t][c] += g[t][c] + bias[c].
void launch_bias_residual(float* x, const float* g, const float* bias, int n, int cols, cudaStream_t s);

/// Fused residual + LayerNorm -> bf16 (E = 1152):
///   x[t][c] += g[t][c] + res_bias[c];
///   y[t][c]  = bf16((x[t][c] - mean) / sqrt(var + eps) * lnw[c] + lnb[c]);
void launch_bias_residual_layernorm(float* x, const float* g, const float* res_bias, const float* lnw,
                                    const float* lnb, __nv_bfloat16* y, int n, float eps, cudaStream_t s);

/// y[t][c] = bf16(gelu_tanh(g[t][c] + bias[c])).
void launch_bias_gelu(const float* g, const float* bias, __nv_bfloat16* y, int n, int cols, cudaStream_t s);

/// y[t][c] = g[t][c] + bias[c].
void launch_bias_copy(const float* g, const float* bias, float* y, int n, int cols, cudaStream_t s);

// ---- Gemma 4 Pooled Tower (E = 1152, H = 16, D = 72, DP = 80, P = 16, pool k = 3) -----------------------------------

/// GPU RGB-u8 -> normalized BF16 patchify in pool order (k x k cells): bf16(2 * (v / 255 - 0.5)).
void launch_pool_patch_rows(const uint8_t* rgb, int w, int gx, int k, __nv_bfloat16* rows, int n, cudaStream_t s);

/// x[t] += col_table[px] + row_table[py] for pool-order row t (`tables`: col table then row table, `size` rows each).
void launch_pool_embed(float* x, const float* tables, int n, int gx, int k, int size, cudaStream_t s);

/// tab[t][j] = (cos, sin) for pool-order row t and pair j (0..35) with rotary base `theta`.
void launch_rope_pool(float* tab, int n, int gx, int k, float theta, cudaStream_t s);

/// y[t] = bf16(x[t] / sqrt(mean(x[t]^2) + eps) * w); rows of 1152.
void launch_rmsnorm(const float* x, const float* w, __nv_bfloat16* y, int n, float eps, cudaStream_t s);

/// g [n][3456] -> head-major fp16 q, k, v: per-head RMS norm (q/k weighted, v unweighted) + 2D RoPE on q and k.
void launch_qkv_normed(const float* g, const float* q_norm, const float* k_norm, const float* rope, __half* q,
                       __half* k, __half* v, int n, float eps, cudaStream_t s);

/// x[t] += rms(g[t]) * w; rows of 1152.
void launch_norm_residual(float* x, const float* g, const float* w, int n, float eps, cudaStream_t s);

/// Fused post-norm residual + next-sublayer RMSNorm -> bf16 (E = 1152):
///   x[t] += rms(g[t]) * post_w;
///   y[t]  = bf16(rms(x[t]) * next_ln_w);
void launch_norm_residual_rmsnorm(float* x, const float* g, const float* post_w, const float* next_ln_w,
                                  __nv_bfloat16* y, int n, float eps, cudaStream_t s);

/// y[t][c] = bf16(gelu_tanh(g[t][c]) * g[t][f + c]) for c < f; g is [n][2f].
void launch_gelu_gate(const float* g, __nv_bfloat16* y, int n, int f, cudaStream_t s);

/// y[i] = bf16(rms(((mean of k^2 patch rows of cell i) * sqrt(1152) - bias) * scale)); m rows of 1152.
void launch_pool_finish(const float* x, const float* bias, const float* scale, __nv_bfloat16* y, int m, int k,
                        float eps, cudaStream_t s);

}  // namespace slender::vision
