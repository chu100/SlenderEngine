// src/models/nemochonk/nc_kernels.hpp - plain CUDA kernels for the Day-0 NemoChonk forward (parity first).
#pragma once

#include <cstdint>
#include <string>

namespace slender::nemochonk {

// Every launcher returns false and fills `err` when the launch/copy fails.  Weight tables and vectors are BF16 bits
// (uint16_t) on the device and widened to FP32 in-register (`uint32_t(u16) << 16`); activations are float32.  The
// other device tensors are float32 unless the name says bytes (fp8/e2m1) or scales (one byte per 32 values, E8M0).

bool nc_copy(const float* src, int n, float* dst, std::string& err);
bool nc_zero(float* dst, int n, std::string& err);
bool nc_scale_add(float* dst, const float* src, float alpha, int n, std::string& err);
bool nc_embed(const uint16_t* table, int hidden, int tok, float* out, std::string& err);
bool nc_rmsnorm(const float* x, const uint16_t* weight, int n, float eps, float* out, std::string& err);
bool nc_layernorm(const float* x, const uint16_t* weight, const uint16_t* bias, int n, float eps, float* out,
                  std::string& err);
bool nc_silu(const float* x, int n, float* out, std::string& err);
bool nc_clamped_relu2(const float* x, int n, bool bf16_clamp, float* out, std::string& err);
bool nc_wide_read(const float* s0, const float* s1, const float* s2, int n, float f0, float f1, float f2,
                  float* out, std::string& err);
bool nc_wide_write(float* s0, float* s1, float* s2, const float* update, int n, float ret0, float ret1, float ret2,
                   float w0, float w1, float w2, std::string& err);

// Plain FP32 matmul with BF16 weights (weight is [out, in] BF16 bits, row-major).
bool nc_linear(const float* x, const uint16_t* W, int in, int out, float* y, std::string& err);
// Dynamic per-32-block MXFP8 activation quantisation of x (length n, n % 32 == 0).
bool nc_mxfp8_quant_act(const float* x, int n, uint8_t* qbytes, uint8_t* scales, std::string& err);
// MXFP8 matmul: xq/xs are the quantised activation, Wq/Ws are the converted weights [out, in] / [out, in/32].
bool nc_linear_mxfp8(const uint8_t* xq, const uint8_t* xs, const uint8_t* Wq, const uint8_t* Ws, int in, int out,
                     float* y, std::string& err);

bool nc_causal_conv_silu(const float* x, const uint16_t* w, float* state, int conv_dim, int K, float* out,
                         std::string& err);
bool nc_l2norm_rows(const float* x, int rows, int dim, float eps, float scale, float* out, std::string& err);
bool nc_gdp_gates(const float* decay, const float* beta_logits, const uint16_t* dt_bias, const uint16_t* A_log,
                  int heads, int H, float* g, float* beta, std::string& err);
bool nc_gdp_recurrence(const float* qn, const float* kn, const float* v, const float* g, const float* beta,
                       float* state, int heads, int H, int qk, int vdim, float* out, std::string& err);
bool nc_rmsnorm_gated(const float* y, const float* gate, const uint16_t* weight, int heads, int vdim, float eps,
                      float* out, std::string& err);

// Sparse MQA + DSA: quantise/store one KV row, store one indexer key row, quantise indexer q + weights, score, attend.
bool nc_kv_quant_store(const float* kvec, const float* vvec, int head_dim, int kv_block, int pos, uint8_t* k_cache,
                       float* k_scales, uint8_t* v_cache, float* v_scales, std::string& err);
bool nc_indexer_k_store(const float* kraw, const uint16_t* ln_w, const uint16_t* ln_b, int idx_dim, float ln_eps,
                        int pos, uint8_t* cache, float* scales, std::string& err);
bool nc_indexer_q_quant(const float* qraw, const float* weights, float wscale, int heads, int idx_dim,
                        uint8_t* qbytes, float* wprime, std::string& err);
bool nc_indexer_scores(const uint8_t* qbytes, const float* wprime, int heads, int idx_dim, const uint8_t* kcache,
                       const float* kscales, int n_positions, float* scores, std::string& err);
bool nc_sparse_attn(const float* q, const uint8_t* kcache, const float* kscales, const uint8_t* vcache,
                    const float* vscales, const int32_t* selected, int sel_count, int n_heads, int head_dim,
                    int kv_block, float scale, float* out, std::string& err);

// MXFP4 routed expert linear: codes are adjacent nibbles (low = even K), scales E8M0 per 32; y = alpha * (x @ W^T).
bool nc_mxfp4_linear(const float* x, const uint8_t* codes, const uint8_t* scales, int in, int out, float alpha,
                     float* y, std::string& err);

}  // namespace slender::nemochonk
