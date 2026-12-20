// src/models/muse_glimmer/mg_kernels.hpp - Explicit-stream CUDA kernels for Muse Glimmer 1.5 Day-0.
//
// Zero <cuda_runtime.h> or slender_env.hpp in this header; stream is passed as `void*` (`cudaStream_t`).
// No launcher calls cudaDeviceSynchronize().
#pragma once

#include <cstdint>
#include <string>

#include "slender/kernels/int_groups.hpp"

namespace slender::muse_glimmer {

/// GPU INT4 asym g256 embedding row gather (low_nibble_even_col, W = (q + offset_f16) * scale_f16).
bool mg_embed_lookup_q4(const uint8_t* d_packed, const uint16_t* d_scales_f16, const uint16_t* d_offsets_f16,
                        int hidden, int32_t token_id, float* d_out, void* stream, std::string& err);

/// RMSNorm over `n` FP32 elements using optional BF16 `weight`.
/// - `d_weight_bf16 == nullptr`: weightless RMSNorm (embedding norm).
/// - `weight_offset == 1.0f`: Gemma-style centered RMSNorm `x * inv_rms * (1 + w)` (4 per-layer sandwich norms).
/// - `weight_offset == 0.0f`: raw RMSNorm `x * inv_rms * w` (final norm).
/// Supports both `rms_norm_eps` (1e-5) and `post_norm_eps` (1e-8).
bool mg_rmsnorm(const float* d_x, const uint16_t* d_weight_bf16, int n, float eps, float* d_out,
                void* stream, std::string& err, float weight_offset = 0.0f);

/// Parameter-free RMSNorm per head scaled by `qk_scale_factor` (3.87). Operates in-place when d_out == d_x.
bool mg_qk_norm_scaled(const float* d_x, int n_heads, int head_dim, float eps, float scale_factor,
                       float* d_out, void* stream, std::string& err);

/// HF half-split (`rotate_half`) RoPE applied in-place to `[n_heads, head_dim]` FP32 tensor (SWA layers only).
bool mg_rope_half_split(float* d_x, int n_heads, int head_dim, int pos, float rope_theta,
                        void* stream, std::string& err);

/// Stores one token's FP32 K and V vectors (`kv_dim = n_kv_heads * head_dim`) into BF16 KV cache at `slot`.
bool mg_kv_store_bf16(const float* d_k, const float* d_v, int kv_dim, int slot,
                      uint16_t* d_k_cache, uint16_t* d_v_cache, void* stream, std::string& err);

/// Single-token GQA decode attention over BF16 KV cache.
/// - For SWA layers: `start_pos = max(0, pos - window + 1)`, `kv_cap = min(max_ctx, window)`.
/// - For Global NoPE layers: `start_pos = 0`, `kv_cap = max_ctx`.
bool mg_gqa_attn_decode_bf16(const float* d_q, const uint16_t* d_k_cache, const uint16_t* d_v_cache,
                             int n_q_heads, int n_kv_heads, int head_dim,
                             int pos, int start_pos, int kv_cap, float scale,
                             float* d_out, void* stream, std::string& err);

/// Elementwise attention gate: `d_out[i] = sigmoid(d_gate[i]) * d_x[i]`.
bool mg_sigmoid_gate_mul(const float* d_gate, const float* d_x, int n, float* d_out,
                         void* stream, std::string& err);

/// Elementwise SwiGLU: `d_out[i] = silu(d_gate[i]) * d_up[i]`.
bool mg_swiglu(const float* d_gate, const float* d_up, int n, float* d_out,
               void* stream, std::string& err);

/// In-place residual add: `d_dst[i] += d_src[i]`.
bool mg_add_inplace(float* d_dst, const float* d_src, int n, void* stream, std::string& err);

/// Output logit scaling + softcap: `d_logits[i] = softcap * tanh((d_logits[i] * output_mul) / softcap)`.
bool mg_logit_mul_softcap(float* d_logits, int n, float output_mul, float softcap,
                          void* stream, std::string& err);

/// Deterministic single-CTA device argmax over `d_logits[0..n-1]` (lowest index breaks ties).
bool mg_argmax_f32(const float* d_logits, int n, int32_t* d_out_idx, void* stream, std::string& err);

/// MG-4: Exact fractional_q4 g32 global KV store & decode attention (4,160 B/tok vs 8,192 B/tok BF16).
/// Stores packed 4-bit codes (`kv_dim / 2` bytes per K/V) and F16 group scales + mins (`kv_dim / 32` each).
bool mg_kv_store_q4g32(const float* d_k, const float* d_v, int kv_dim, int slot,
                       uint8_t* d_k_q4, uint16_t* d_k_scales_f16, uint16_t* d_k_mins_f16,
                       uint8_t* d_v_q4, uint16_t* d_v_scales_f16, uint16_t* d_v_mins_f16,
                       void* stream, std::string& err);
bool mg_gqa_attn_decode_q4g32(const float* d_q,
                              const uint8_t* d_k_q4, const uint16_t* d_k_scales_f16, const uint16_t* d_k_mins_f16,
                              const uint8_t* d_v_q4, const uint16_t* d_v_scales_f16, const uint16_t* d_v_mins_f16,
                              int n_q_heads, int n_kv_heads, int head_dim,
                              int pos, int start_pos, int kv_cap, float scale,
                              float* d_out, void* stream, std::string& err);

/// Linear projection `Y[m, rows] = X[m, cols] @ W[rows, cols]^T` via CodeStrips W4A16 on explicit stream.
bool mg_linear_w4a16(const slender::kernels::IntGroups& desc, const slender::kernels::StripLayout& layout,
                     const uint8_t* d_w_buf, const float* d_x, int64_t m, float* d_y,
                     void* stream, std::string& err);

}  // namespace slender::muse_glimmer
