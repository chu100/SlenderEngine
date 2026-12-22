// src/models/nemochonk/nc_kernels.hpp - plain CUDA kernels for the Day-0 NemoChonk forward (parity first).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "slender/kernels/int_groups.hpp"

namespace slender::nemochonk {

// Every launcher returns false and fills `err` when the launch/copy fails.  Weight tables and vectors are BF16 bits
// (uint16_t) on the device and widened to FP32 in-register (`uint32_t(u16) << 16`); activations are float32.  The
// other device tensors are float32 unless the name says bytes (fp8/e2m1) or scales (one byte per 32 values, E8M0).
// Explicit stream is passed as `void*` (`cudaStream_t`) to keep this header free of `<cuda_runtime.h>`.

bool nc_copy(const float* src, int n, float* dst, std::string& err, void* stream = nullptr);
bool nc_zero(float* dst, int n, std::string& err, void* stream = nullptr);
bool nc_iota_i32(int32_t* dst, int n, std::string& err, void* stream = nullptr);
bool nc_moe_router_topk(const float* logits, const float* biases, int num_experts, int top_k, float routed_scale,
                        int32_t* out_ids, float* out_weights, std::string& err, void* stream = nullptr);
// NC-3: Same deterministic router top-k, also writing results + release-fenced sequence counter to mapped pinned host RAM.
bool nc_moe_router_topk_mapped(const float* logits, const float* biases, int num_experts, int top_k, float routed_scale,
                               int32_t* out_ids, float* out_weights,
                               int32_t* mapped_ids, float* mapped_weights, uint32_t* mapped_seq, uint32_t seq_val,
                               std::string& err, void* stream = nullptr);
// Phase 3A.7: ONE-LAUNCH fused MoE router: wide-read RMSNorm(S0,S1,S2 -> h_sc, shared per CTA) + gate GEMV
// (gate_w [E,H], 3072->512) + down GEMV (down_w [LD,H], 3072->768 -> latent_out) + parallel in-kernel top-k.
// Bit-exact to nc_wide_read_rmsnorm(S0,S1,S2,f0,f1,f2,norm_w,H,eps,h_sc) + nc_linear(h_sc,gate_w,H,E,logits) +
// nc_moe_router_topk[_mapped](logits,biases,E,top_k,routed_scale,...) + nc_linear(h_sc,down_w,H,LD,latent_out):
// same rmsnorm 256-thread tree, same GEMV lane/FMA/reduction order, same score/key/weight arithmetic and
// leftmost tie-break (strict '>' NaN semantics included).  mapped_ids/mapped_weights/mapped_seq may be
// nullptr (all-VRAM and fallback paths): only the mapped path writes them and does the __threadfence_system()
// + seq store.  `gate_done` is a persistent 4-byte device ticket counter, zeroed once at engine open and
// self-reset by the last gate row warp inside each launch (graph-capture/replay safe; no host sync, no alloc).
// Returns false (and leaves the caller to fall back) if the shape is not eligible; see nc_moe_router_fused_ok.
bool nc_moe_router_fused_ok(int hidden_dim, int num_experts, int latent_dim, int top_k);
bool nc_moe_router_fused(const float* s0, const float* s1, const float* s2,
                         float f0, float f1, float f2, const uint16_t* norm_w, int hidden_dim, float eps,
                         const uint16_t* gate_w, const uint16_t* down_w, int num_experts, int latent_dim,
                         const float* biases, int top_k, float routed_scale,
                         float* logits, float* latent_out,
                         int32_t* out_ids, float* out_weights,
                         int32_t* mapped_ids, float* mapped_weights, uint32_t* mapped_seq, uint32_t seq_val,
                         uint32_t* gate_done, std::string& err, void* stream = nullptr,
                         uint32_t* seq_counter = nullptr);
// Phase 3B.5b: GPU d=+1 lookahead predictor (one launch per MoE layer; replaces the host-side 36 KB stream D2H +
// CPU BF16 GEMV).  Computes h_sc = RMSNorm_w(f0*S0+f1*S1+f2*S2) in shared memory (same expression/order as the fused
// router), scores[e] = sigmoid(gate[e] . h_sc) + bias[e] (same double-precision sigmoid+bias form as the CPU
// reference nc_lookahead_topk_bf16), then the deterministic top-K (descending score, lower id wins ties, same strict
// '>' insertion).  out_ids[0..K-1] and out_scores[0..K] are written to device or mapped pinned memory: out_scores[0..K-1]
// are the chosen scores and out_scores[K] is the rank-(K+1) score (0 when E <= K).  `score_scratch` is a device
// [num_experts] float buffer; `ticket` is a persistent 4-byte device counter (zeroed once at open; self-reset in the
// last warp, capture/replay safe).  Eligible shapes are those of nc_moe_router_fused_ok (hidden multiple of 8, E<=1024).
bool nc_lookahead_topk_gpu(const float* s0, const float* s1, const float* s2,
                           float f0, float f1, float f2, const uint16_t* norm_w, int hidden_dim, float eps,
                           const uint16_t* gate_w, const float* biases, int num_experts, int top_k,
                           int32_t* out_ids, float* out_scores, float* score_scratch, uint32_t* ticket,
                           std::string& err, void* stream = nullptr);
// Phase 3B.5b: confidence gate over a GPU/CPU lookahead top-K (pure host).  Keeps predicted expert i when
// scores[i] >= min_score (when min_score > 0) and scores[0] - scores[i] <= margin (when margin > 0); min_score <= 0
// and margin <= 0 disable the respective gate.  `scores` is descending (scores[0] = top-1).  Returns the kept count
// (<= min(k, max_out)); kept ids keep their predicted order.
int nc_lookahead_gate_select(const int32_t* ids, const float* scores, int k, float min_score, float margin,
                             int32_t* out_ids, int max_out);
bool nc_scale_add(float* dst, const float* src, float alpha, int n, std::string& err, void* stream = nullptr);
// Phase 3A.7: fused copy + scale_add (one launch; bitwise-exact to nc_copy(src0->dst) + nc_scale_add(dst, src1, alpha)).
bool nc_copy_scale_add(float* dst, const float* src0, const float* src1, float alpha, int n, std::string& err,
                       void* stream = nullptr);
// NC-4: join the CPU-expert partial routed sum into routed_sum.  `mapped` is the device alias of a NON-WRITE-COMBINED
// mapped pinned host buffer [n] written by the P-core vpdpwssd pool (Mode A1, zero H2D copy of weights).  With
// had_gpu=true routed_sum already holds the hot-VRAM experts' sum (add); false -> copy the CPU partial (no hot expert).
bool nc_cpu_partial_join(const float* mapped, float* routed_sum, int n, bool had_gpu, std::string& err,
                         void* stream = nullptr);
bool nc_embed(const uint16_t* table, int hidden, int tok, float* out, std::string& err, void* stream = nullptr);
// Phase 3A.7: fused embed + 3 stream copies (one launch; writes h0 and S0/S1/S2 with the embedding row).
bool nc_embed_wide(const uint16_t* table, int hidden, int tok, float* h0, float* s0, float* s1, float* s2,
                   std::string& err, void* stream = nullptr);
bool nc_bf16_to_f32(const uint16_t* src, float* dst, int64_t n, std::string& err, void* stream = nullptr);
bool nc_rmsnorm(const float* x, const uint16_t* weight, int n, float eps, float* out, std::string& err,
                void* stream = nullptr);
// NC-3: Fused wide residual read + RMSNorm in one launch (eliminates global read_tmp round-trip).
bool nc_wide_read_rmsnorm(const float* s0, const float* s1, const float* s2,
                          float f0, float f1, float f2, const uint16_t* weight,
                          int n, float eps, float* out, std::string& err, void* stream = nullptr);
bool nc_layernorm(const float* x, const uint16_t* weight, const uint16_t* bias, int n, float eps, float* out,
                  std::string& err, void* stream = nullptr);
bool nc_silu(const float* x, int n, float* out, std::string& err, void* stream = nullptr);
bool nc_clamped_relu2(const float* x, int n, bool bf16_clamp, float* out, std::string& err, void* stream = nullptr);
// NC-3: Fused clamped_relu2 + dynamic per-32 MXFP8 activation quantization (saves 1 launch per dense/shared FFN).
bool nc_clamped_relu2_mxfp8_quant(const float* x, int n, bool bf16_clamp, uint8_t* qbytes, uint8_t* scales,
                                  std::string& err, void* stream = nullptr);
bool nc_wide_read(const float* s0, const float* s1, const float* s2, int n, float f0, float f1, float f2,
                  float* out, std::string& err, void* stream = nullptr);
bool nc_wide_write(float* s0, float* s1, float* s2, const float* update, int n, float ret0, float ret1, float ret2,
                   float w0, float w1, float w2, std::string& err, void* stream = nullptr);
// Phase 3A.7: fused wide residual write + wide-read RMSNorm (one launch, 1 CTA). Bitwise-exact to
// nc_wide_write(s0,s1,s2, update, n, ret0,ret1,ret2, w0,w1,w2) followed by
// nc_wide_read_rmsnorm(s0,s1,s2, f0,f1,f2, weight, n, eps, out): the FP32 contraction order of both
// standalone kernels is pinned with intrinsics (see k_wide_write_rmsnorm).
bool nc_wide_write_rmsnorm(float* s0, float* s1, float* s2, const float* update, int n,
                           float ret0, float ret1, float ret2, float w0, float w1, float w2,
                           float f0, float f1, float f2, const uint16_t* weight, float eps,
                           float* out, std::string& err, void* stream = nullptr);

// Plain FP32 matmul with BF16 weights (weight is [out, in] BF16 bits, row-major).
bool nc_linear(const float* x, const uint16_t* W, int in, int out, float* y, std::string& err, void* stream = nullptr);
// Dynamic per-32-block MXFP8 activation quantisation of x (length n, n % 32 == 0).
bool nc_mxfp8_quant_act(const float* x, int n, uint8_t* qbytes, uint8_t* scales, std::string& err,
                        void* stream = nullptr);
// MXFP8 matmul: xq/xs are the quantised activation, Wq/Ws are the converted weights [out, in] / [out, in/32].
bool nc_linear_mxfp8(const uint8_t* xq, const uint8_t* xs, const uint8_t* Wq, const uint8_t* Ws, int in, int out,
                     float* y, std::string& err, void* stream = nullptr);

bool nc_causal_conv_silu(const float* x, const uint16_t* w, float* state, int conv_dim, int K, float* out,
                         std::string& err, void* stream = nullptr);
bool nc_l2norm_rows(const float* x, int rows, int dim, float eps, float scale, float* out, std::string& err,
                    void* stream = nullptr);
bool nc_gdp_gates(const float* decay, const float* beta_logits, const uint16_t* dt_bias, const uint16_t* A_log,
                  int heads, int H, float* g, float* beta, std::string& err, void* stream = nullptr);
// NC-3: Fused L2-norm(q) + L2-norm(k) + GDP decay/beta gates in one warp-per-row launch (3 -> 1).
bool nc_gdp_l2norm_gates(const float* qc, const float* kc, const float* decay, const float* beta_logits,
                         const uint16_t* dt_bias, const uint16_t* A_log,
                         int heads, int H, int qk, float qscale, float eps,
                         float* gqn_out, float* gkn_out, float* gg_out, float* gbeta_out,
                         std::string& err, void* stream = nullptr);
bool nc_gdp_recurrence(const float* qn, const float* kn, const float* v, const float* g, const float* beta,
                       float* state, int heads, int H, int qk, int vdim, float* out, std::string& err,
                       void* stream = nullptr);
bool nc_rmsnorm_gated(const float* y, const float* gate, const uint16_t* weight, int heads, int vdim, float eps,
                      float* out, std::string& err, void* stream = nullptr);

// Sparse MQA + DSA: quantise/store one KV row, store one indexer key row, quantise indexer q + weights, score, attend.
bool nc_kv_quant_store(const float* kvec, const float* vvec, int head_dim, int kv_block, int pos, uint8_t* k_cache,
                       float* k_scales, uint8_t* v_cache, float* v_scales, std::string& err, void* stream = nullptr);
// Phase 3B.5c Task 3: KV quant/store into mapped pinned host KV (RAM-KV decode path); adds
// `__threadfence_system()` so the host gather sees the row after the stream event.  Same arithmetic/bytes.
bool nc_kv_quant_store_ram(const float* kvec, const float* vvec, int head_dim, int kv_block, int pos, uint8_t* k_cache,
                           float* k_scales, uint8_t* v_cache, float* v_scales, std::string& err, void* stream = nullptr);
// Phase 3B.5c Task 3: publish selected top-k ids to mapped non-WC pinned memory for the host gather (fenced).
bool nc_ram_kv_publish_selected(const int32_t* selected, int n, int32_t* mapped_out, std::string& err,
                                void* stream = nullptr);
bool nc_indexer_k_store(const float* kraw, const uint16_t* ln_w, const uint16_t* ln_b, int idx_dim, float ln_eps,
                        int pos, uint8_t* cache, float* scales, std::string& err, void* stream = nullptr);
bool nc_indexer_q_quant(const float* qraw, const float* weights, float wscale, int heads, int idx_dim,
                        uint8_t* qbytes, float* wprime, std::string& err, void* stream = nullptr);
bool nc_indexer_scores(const uint8_t* qbytes, const float* wprime, int heads, int idx_dim, const uint8_t* kcache,
                       const float* kscales, int n_positions, float* scores, std::string& err, void* stream = nullptr);
// Phase S2: 100% GPU-resident top-k selector over scores[0..n-1] -> out_ids[0..k-1] (zero host sync).
bool nc_dsa_topk_gpu(const float* scores, int n, int k, int32_t* out_ids, std::string& err, void* stream = nullptr);
bool nc_sparse_attn(const float* q, const uint8_t* kcache, const float* kscales, const uint8_t* vcache,
                    const float* vscales, const int32_t* selected, int sel_count, int n_heads, int head_dim,
                    int kv_block, float scale, float* out, std::string& err, void* stream = nullptr,
                    float* split_scratch = nullptr, int split_k = 1);

// MXFP4 routed expert linear (scalar oracle): codes are adjacent nibbles (low = even K), scales E8M0 per 32;
// y = alpha * (x @ W^T).
bool nc_mxfp4_linear(const float* x, const uint8_t* codes, const uint8_t* scales, int in, int out, float alpha,
                     float* y, std::string& err, void* stream = nullptr);
// Phase 3A.7: raw-layout MXFP4 linear for one selected expert, keyed by DEVICE expert id d_ids[k]
// (raw-bank all-VRAM / full-graph capture; no host id read, no pager). Same per-output scalar arithmetic as
// nc_mxfp4_linear on record blk_base + d_ids[k]*rec_bytes + {codes_off, scales_off}: alpha is the given
// value when use_wt is false, else d_wts[k] (the w2 route weight).
bool nc_mxfp4_linear_raw_idx(const float* x, const uint8_t* blk_base, int64_t rec_bytes, int64_t codes_off,
                             int64_t scales_off, const int32_t* d_ids, const float* d_wts, int k, int in, int out,
                             float alpha, bool use_wt, float* y, std::string& err, void* stream = nullptr);

// Opt-in CodeStrips MXFP4 helpers (lossless Col4Interleaved packing + W4A16 dispatch on explicit stream).
bool nc_mxfp4_pack_codestrips(const uint8_t* codes, const uint8_t* scales_e8m0, int rows, int cols,
                              slender::kernels::IntGroups& out_desc, slender::kernels::StripLayout& out_layout,
                              std::vector<uint8_t>& out_buf, std::string& err);
bool nc_mxfp4_linear_codestrips(const slender::kernels::IntGroups& desc, const slender::kernels::StripLayout& layout,
                                const uint8_t* d_buf, const float* d_x, int out, float alpha, float* d_y,
                                std::string& err, void* stream = nullptr);

// Lossless 12-bit BF16 exponent-palette (pal12_opt) representation + sparse CSR escapes.
// Saves 25.0% VRAM on GDP BF16 weights with zero reconstruction loss and ~1.26x cold DRAM GEMV speedup.
struct NcPal12Host {
    int in = 0;
    int out = 0;
    uint32_t pal32[16] = {};
    std::vector<uint8_t> sm;
    std::vector<uint8_t> e4;
    std::vector<uint32_t> esc_off;
    std::vector<uint32_t> esc_col;
    std::vector<uint8_t> esc_exp;
};

struct NcPal12Dev {
    int in = 0;
    int out = 0;
    uint8_t* sm = nullptr;
    uint8_t* e4 = nullptr;
    uint32_t* pal32 = nullptr;
    uint32_t* esc_off = nullptr;
    uint32_t* esc_col = nullptr;
    uint8_t* esc_exp = nullptr;
    bool valid() const { return sm != nullptr && e4 != nullptr && pal32 != nullptr && esc_off != nullptr; }
};

bool nc_pal12_pack(const uint16_t* w_bf16, int in, int out, NcPal12Host& dst, std::string& err);
bool nc_linear_pal12(const float* x, const NcPal12Dev& W, float* y, std::string& err, void* stream = nullptr);
bool nc_pal12_unpack_to_bf16(const NcPal12Dev& W, uint16_t* out_bf16, std::string& err, void* stream = nullptr);

// NC-3: Fused 6-way M=1 pal12 GDP input projection (shares h_mix in SMEM, 6 launches -> 1).
struct NcPal12Proj6 {
    NcPal12Dev w[6];
    float* y[6] = {};
    int in_dim = 0;
};
bool nc_linear_pal12_fused6(const float* x, const NcPal12Proj6& p, std::string& err, void* stream = nullptr);

// NC-3: Grouped M=1 Col4Interleaved MXFP4 MoE (1 launch w1+relu2 + 1 launch w2+deterministic reduce = 51 -> 2 launches).
static constexpr int kNcMoeM1MaxK = 16;
struct NcMoeM1Batch {
    const uint8_t* rec[kNcMoeM1MaxK] = {};
    float wt[kNcMoeM1MaxK] = {};
    int top_k = 0;
    int latent_dim = 0;
    int hidden_dim = 0;
    int64_t w1_low_off = 0;
    int64_t w1_sc_off = 0;
    int64_t w1_chunks = 0;
    int64_t w1_groups = 0;
    int64_t w1_strips = 0;
    int64_t w2_base_off = 0;
    int64_t w2_low_off = 0;
    int64_t w2_sc_off = 0;
    int64_t w2_chunks = 0;
    int64_t w2_groups = 0;
    int64_t w2_strips = 0;
};
bool nc_moe_grouped_m1(const NcMoeM1Batch& b, const float* latent,
                       float* expert_act_buf, float* expert_out_buf, int32_t* done_cnt,
                       float* routed_sum, std::string& err, void* stream = nullptr);
// Phase 3A.5: Zero-sync GPU-indexed variant for 100%-VRAM-resident mode (slot == moe_block*num_experts + ids[k]).
bool nc_moe_grouped_m1_indexed(const uint8_t* vram_base, int64_t rec_bytes,
                               int moe_block, int num_experts,
                               const int32_t* d_ids, const float* d_wts, int top_k,
                               int latent_dim, int hidden_dim,
                               int64_t w1_low_off, int64_t w1_sc_off, int64_t w1_chunks, int64_t w1_groups, int64_t w1_strips,
                               int64_t w2_base_off, int64_t w2_low_off, int64_t w2_sc_off, int64_t w2_chunks, int64_t w2_groups, int64_t w2_strips,
                               const float* latent, float* expert_act_buf, float* expert_out_buf,
                               int32_t* done_cnt, float* routed_sum,
                               std::string& err, void* stream = nullptr);

// NC-2b: Batched GDP sequence prefill (eliminates 6*C serial kernel launches; keeps state[qk] in registers).
bool nc_causal_conv_silu_batched(const float* x, int ld_x, const uint16_t* w, float* state, int conv_dim, int K,
                                 int m, float* out, std::string& err, void* stream = nullptr);
bool nc_gdp_l2norm_gates_batched(const float* gconv, const float* gdecay_in, const float* gbeta_in,
                                 const uint16_t* dt_bias, const uint16_t* A_log,
                                 int heads, int H, int qk, int vdim, int conv_dim, int m,
                                 float qscale, float eps,
                                 float* gqn_out, float* gkn_out, float* gg_out, float* gbeta_out,
                                 std::string& err, void* stream = nullptr);
bool nc_gdp_recurrence_batched(const float* qn, const float* kn, const float* v_base, int ld_v,
                               const float* g, const float* beta,
                               float* state, int heads, int H, int qk, int vdim, int m,
                               float* out, std::string& err, void* stream = nullptr);
bool nc_rmsnorm_gated_batched(const float* y, const float* gate, const uint16_t* weight,
                              int heads, int vdim, int m, float eps, float* out,
                              std::string& err, void* stream = nullptr);

// NC-2b: Tiled batched DSA indexer scoring (loads each cached key row once per TQ query tile)
// and multi-CTA parallel deterministic radix top-k across TQ query tokens.
bool nc_indexer_scores_batched(const uint8_t* qbytes_tile, const float* wprime_tile,
                               int heads, int idx_dim,
                               const uint8_t* kcache, const float* kscales,
                               int tq, int base_pos, int ld_scores, float* scores_tile,
                               std::string& err, void* stream = nullptr);
bool nc_dsa_topk_gpu_batched(const float* scores_tile, int ld_scores, int tq, int base_pos, int k,
                             int32_t* out_ids_tile, std::string& err, void* stream = nullptr);

// Phase 1b: Fully batched Sparse MQA + DSA prefill helpers (eliminates 1.31M per-token launches at C=32K).
bool nc_layernorm_batched(const float* x, const uint16_t* weight, const uint16_t* bias,
                          int h, int m, float eps, float* out, std::string& err, void* stream = nullptr);
bool nc_indexer_q_quant_batched(const float* qraw, const float* weights, float wscale,
                                int heads, int idx_dim, int m,
                                uint8_t* qbytes, float* wprime, std::string& err, void* stream = nullptr);
bool nc_indexer_k_store_batched(const float* kraw, const uint16_t* ln_w, const uint16_t* ln_b,
                                int idx_dim, float ln_eps, int base_pos, int m,
                                uint8_t* cache, float* scales, std::string& err, void* stream = nullptr);
bool nc_kv_quant_store_batched(const float* kvec, const float* vvec, int head_dim, int kv_block,
                               int base_pos, int m, uint8_t* k_cache, float* k_scales,
                               uint8_t* v_cache, float* v_scales, std::string& err, void* stream = nullptr);
bool nc_e4m3_to_bf16_u16(const uint8_t* src, uint16_t* dst, int64_t n, std::string& err, void* stream = nullptr);
bool nc_indexer_scores_tc_batched(const uint8_t* qbytes_tile, const float* wprime_tile,
                                  int heads, int idx_dim,
                                  const uint16_t* k_bf16_cache, const float* kscales,
                                  int tq, int base_pos, int ld_scores, float* scores_tile,
                                  uint16_t* q_bf16_scratch, float* dots_scratch,
                                  std::string& err, void* stream = nullptr);
// Wave 1d-3: Direct E4M3 mma.sync.m16n8k32 indexer scoring (sm_89+, zero BF16 cache, zero dots_scratch).
bool nc_indexer_scores_e4m3_sm89(const uint8_t* qbytes_tile, const float* wprime_tile,
                                 int heads, int idx_dim,
                                 const uint8_t* kcache, const float* kscales,
                                 int tq, int base_pos, int ld_scores, float* scores_tile,
                                 std::string& err, void* stream = nullptr);
bool nc_sparse_attn_batched(const float* q_tile, const uint8_t* kcache, const float* kscales,
                            const uint8_t* vcache, const float* vscales,
                            const int32_t* selected_tile, int ld_sel,
                            int tq, int base_pos, int max_sel,
                            int n_heads, int head_dim, int kv_block, float scale,
                            float* out_tile, std::string& err, void* stream = nullptr,
                            float* split_scratch = nullptr, int split_k = 1);

// Phase 4b B1-B4 batched chunked-prefill kernels (M tokens contiguous row-major).
bool nc_wide_read_batched(const float* s0, const float* s1, const float* s2, int h, int m,
                          float f0, float f1, float f2, float* out, std::string& err, void* stream = nullptr);
bool nc_wide_write_batched(float* s0, float* s1, float* s2, const float* update, int h, int m,
                           float ret0, float ret1, float ret2, float w0, float w1, float w2,
                           std::string& err, void* stream = nullptr);
bool nc_rmsnorm_batched(const float* x, const uint16_t* weight, int h, int m, float eps, float* out,
                        std::string& err, void* stream = nullptr);
bool nc_linear_batched(const float* x, const uint16_t* W, int in, int out, int m, float* y,
                       std::string& err, void* stream = nullptr);
bool nc_linear_batched_strided(const float* x, const uint16_t* W, int in, int out, int m, float* y, int ldy,
                               std::string& err, void* stream = nullptr);
bool nc_linear_mxfp8_batched(const float* x, const uint8_t* Wq, const uint8_t* Ws, int in, int out, int m, float* y,
                             std::string& err, void* stream = nullptr);
bool nc_moe_router_topk_batched(const float* logits, const float* biases, int num_experts, int top_k,
                                float routed_scale, int m, int32_t* out_ids, float* out_weights,
                                std::string& err, void* stream = nullptr);
bool nc_gather_rows(const float* src, const int32_t* ids, int dim, int count, float* dst,
                    std::string& err, void* stream = nullptr);
bool nc_scatter_add_rows(float* dst, const float* src, const int32_t* ids, const float* weights,
                         int dim, int count, std::string& err, void* stream = nullptr);
bool nc_mxfp4_linear_codestrips_batched(const slender::kernels::IntGroups& desc,
                                        const slender::kernels::StripLayout& layout,
                                        const uint8_t* d_buf, const float* d_x, int m, int out, float* d_y,
                                        std::string& err, void* stream = nullptr);

// Phase 1c: Lossless BF16-path helpers (dequant-once per expert / layer, zero redundant F32<->BF16 conversions).
bool nc_f32_to_bf16(const float* src, uint16_t* dst, int64_t n, std::string& err, void* stream = nullptr);
bool nc_linear_bf16x_bf16w(const uint16_t* x_bf16, const uint16_t* W_bf16, int in, int out, int m,
                           float* y, int ldy, std::string& err, void* stream = nullptr);
bool nc_mxfp8_dequant_to_bf16(const uint8_t* Wq, const uint8_t* Ws, int in, int out,
                              uint16_t* out_bf16, std::string& err, void* stream = nullptr);
bool nc_mxfp4_dequant_col4_to_bf16(const slender::kernels::StripLayout& layout, const uint8_t* d_buf,
                                   uint16_t* out_bf16, std::string& err, void* stream = nullptr);
bool nc_mxfp4_expert_mlp_bf16(const uint16_t* w1_bf16, const uint16_t* w2_bf16,
                              const float* d_x, int m, int lh, int eh, float* d_y,
                              std::string& err, void* stream = nullptr);
bool nc_mxfp4_expert_mlp_gathered_bf16(const uint16_t* w1_bf16, const uint16_t* w2_bf16,
                                       const float* c_latent, const int32_t* d_bids,
                                       int m, int lh, int eh, float* d_y,
                                       std::string& err, void* stream = nullptr);

// Wave 1d-1: >= sm_89 native block-scaled per-32 UE8M0 mma.sync.aligned.m16n8k32 kernels.
// Default ON on sm_89+ unless SLENDER_NC_NATIVE_MXFP8_PREFILL=0. Automatic BF16 fallback below sm_89.
bool nc_native_mxfp8_prefill_enabled();
bool nc_mxfp8_quant_act_ue8m0(const float* x, int m, int k, bool safe_fp16,
                              uint8_t* q_out, uint8_t* s_out, std::string& err, void* stream = nullptr);
bool nc_gather_mxfp8_quant_act_ue8m0(const float* src, const int32_t* ids, int m, int k, bool safe_fp16,
                                     uint8_t* q_out, uint8_t* s_out, std::string& err, void* stream = nullptr);
bool nc_mxfp4_mxfp8_gemm_sm89(const uint8_t* a_q, const uint8_t* a_s,
                              const slender::kernels::StripLayout& b_layout, const uint8_t* b_buf,
                              int m, int n, int k, float* c_out, int ldc,
                              std::string& err, void* stream = nullptr);
bool nc_mxfp4_mxfp8_gemm_relu2_quant_sm89(const uint8_t* a_q, const uint8_t* a_s,
                                          const slender::kernels::StripLayout& b_layout, const uint8_t* b_buf,
                                          int m, int n, int k, uint8_t* c_q_out, uint8_t* c_s_out,
                                          std::string& err, void* stream = nullptr);
bool nc_mxfp8_mxfp8_gemm_sm89(const uint8_t* a_q, const uint8_t* a_s,
                              const uint8_t* b_q, const uint8_t* b_s,
                              int m, int n, int k, float* c_out, int ldc,
                              std::string& err, void* stream = nullptr);
bool nc_mxfp4_expert_mlp_gathered_sm89(const slender::kernels::StripLayout& w1_layout, const uint8_t* w1_buf,
                                       const slender::kernels::StripLayout& w2_layout, const uint8_t* w2_buf,
                                       const float* c_latent, const int32_t* d_bids,
                                       int m, int lh, int eh,
                                       uint8_t* x_q_scratch, uint8_t* x_s_scratch,
                                       uint8_t* mid_q_scratch, uint8_t* mid_s_scratch,
                                       float* d_y, std::string& err, void* stream = nullptr);

// Wave 1d-2: Device-side grouped MoE dispatch (collapses 44K per-expert launches to ~840 grouped launches)
// and fused routed+shared wide residual write.
struct NcMoeGroupMeta {
    int32_t num_experts = 0;
    int32_t total_rows = 0;
    int32_t total_m_tiles = 0;
    const uint8_t* const* d_w1_low = nullptr;
    const uint8_t* const* d_w1_sc = nullptr;
    const uint8_t* const* d_w2_low = nullptr;
    const uint8_t* const* d_w2_sc = nullptr;
    const int32_t* d_row_off = nullptr;
    const int32_t* d_row_cnt = nullptr;
    const int32_t* d_tile_off = nullptr;  // [num_experts + 1]
    const int32_t* d_src_ids = nullptr;   // [total_rows]
    const float* d_src_wts = nullptr;     // [total_rows]
    int64_t w1_chunks = 0;
    int64_t w1_groups = 0;
    int64_t w2_chunks = 0;
    int64_t w2_groups = 0;
    // Wave 1d-3: Optional L2-tiled token-range bin permutation for grouped w2 atomicAdd locality.
    const int32_t* d_tile_order = nullptr;
    int32_t num_bins = 1;
    int32_t bin_off[16] = {};
    int32_t bin_cnt[16] = {};
};
bool nc_moe_grouped_mlp_sm89(const NcMoeGroupMeta& meta,
                             const float* c_latent, float* c_routed_sum,
                             int lh, int eh,
                             uint8_t* x_q, uint8_t* x_s,
                             uint8_t* mid_q, uint8_t* mid_s,
                             std::string& err, void* stream = nullptr);
bool nc_add_wide_write_batched(float* s0, float* s1, float* s2,
                               const float* a, const float* b, int h, int m,
                               float ret0, float ret1, float ret2,
                               float w0, float w1, float w2,
                               std::string& err, void* stream = nullptr);

// Phase 3A.6: Runtime SM count, sm_80 branchless E4M3->FP16 bit-trick test, and device-pointer decode helpers
// for full-token single CUDA Graph capture (all_vram_resident() mode).
int nc_sm_count();
// Phase 3A.7: adaptive Split-K count for the MQA16xD256 sparse-attention split kernel.
// One 64-thread CTA per split; each CTA walks its key chunk through 16 serial head-softmax chains, so the
// kernel is latency-bound on chunk = ceil(active_keys / split_k) (see k_sparse_attn_mqa16_d256_split SASS:
// 80 SHFL.BFLY + 32 MUFU.EX2 per key per thread, 2 warps/CTA). Target chunk <= 32 keys:
// split_k = clamp(ceil(active_keys / 32), 1, 64) from the active key count min(seq_len, dsa_topk) only (no
// SM-count term): 2048 -> 64, 1024 -> 32, 512 -> 16, 256 -> 8, 128 -> 4. Optional tuning override:
// SLENDER_NC_M1_SP_SPLIT_K=1..128 forces the split count for both forward and the bench.
int nc_m1_sp_split_k(int active_keys);
bool nc_test_e4m3_sm8_trick(int& tested, int& mismatches, std::string& err);
bool nc_linear_mxfp8_sm8_trick(const uint8_t* xq, const uint8_t* xs, const uint8_t* Wq, const uint8_t* Ws,
                               int in, int out, float* y, std::string& err, void* stream = nullptr);
// Phase 3A.7: normal-range FP16 __hfma2 "block dot" path for the sm_80 M=1 GEMVs (MXFP4 Col4 grouped M=1 and
// MXFP8).  Runtime toggle: SLENDER_NC_SM80_FP16=1 forces the FP16 kernels on any arch (local sm_89 parity/bench
// verification), =0 forces the legacy FP32 kernels, unset -> FP16 only on real sm_80 (compute capability < 8.9);
// sm_89+ keeps its native / FP32 path untouched by default.  All FP16 kernels are compiled for every arch.
bool nc_sm80_fp16_dot_enabled();
// Explicit override for unit tests / bench: 0 = legacy FP32, 1 = force FP16, <0 = back to env/arch auto.
// Returns the previously resolved mode (for save/restore).
int nc_sm80_fp16_dot_set(int mode);
// Phase 3A.7 self-test: normal-range E2M1 -> FP16 half2 unpack exact for all 16 E2M1 codes (tested = 16,
// mismatches = number of differing bit patterns over 512 decoded values; 0 expected).
bool nc_test_mxfp4_fp16_unpack(int& tested, int& mismatches, std::string& err);

bool nc_embed_dev(const uint16_t* table, int hidden, const int32_t* d_tok, float* out, std::string& err,
                  void* stream = nullptr);
// Phase 3A.7: device-position variant of the fused embed + 3 stream copies (full-graph/1-graph decode).
bool nc_embed_wide_dev(const uint16_t* table, int hidden, const int32_t* d_tok, float* h0, float* s0, float* s1,
                       float* s2, std::string& err, void* stream = nullptr);
bool nc_iota_i32_dev(int32_t* dst, const int32_t* d_pos, int max_n, std::string& err, void* stream = nullptr);
bool nc_kv_quant_store_dev(const float* kvec, const float* vvec, int head_dim, int kv_block, const int32_t* d_pos,
                           uint8_t* k_cache, float* k_scales, uint8_t* v_cache, float* v_scales,
                           std::string& err, void* stream = nullptr);
// Phase 3B.5c Task 3: device-position RAM-KV store twin (mapped pinned host KV, `__threadfence_system()`).
bool nc_kv_quant_store_dev_ram(const float* kvec, const float* vvec, int head_dim, int kv_block, const int32_t* d_pos,
                               uint8_t* k_cache, float* k_scales, uint8_t* v_cache, float* v_scales,
                               std::string& err, void* stream = nullptr);
bool nc_indexer_k_store_dev(const float* kraw, const uint16_t* ln_w, const uint16_t* ln_b, int idx_dim, float ln_eps,
                            const int32_t* d_pos, uint8_t* cache, float* scales,
                            std::string& err, void* stream = nullptr);
bool nc_indexer_scores_dev(const uint8_t* qbytes, const float* wprime, int heads, int idx_dim,
                           const uint8_t* kcache, const float* kscales, const int32_t* d_pos, int max_n,
                           float* scores, std::string& err, void* stream = nullptr);
bool nc_dsa_topk_gpu_dev(const float* scores, const int32_t* d_pos, int max_k, int max_n, int32_t* out_ids,
                         std::string& err, void* stream = nullptr);
// Phase 3B.5c: pre-allocates the exact multi-CTA top-k scratch (1 row x 32 splits) so a long-context dev-pos
// top-k sequence can be captured into a local CUDA graph without a cudaMalloc inside the capture.
bool nc_dsa_topk_mcta_prepare(std::string& err);
bool nc_sparse_attn_dev(const float* q, const uint8_t* kcache, const float* kscales,
                        const uint8_t* vcache, const float* vscales, const int32_t* selected,
                        const int32_t* d_pos, int max_sel, int n_heads, int head_dim,
                        int kv_block, float scale, float* out, std::string& err, void* stream = nullptr,
                        float* split_scratch = nullptr, int split_k = 1, int sel_count_hint = -1);
bool nc_argmax_f32(const float* logits, int n, int32_t* d_argmax, std::string& err, void* stream = nullptr);

}  // namespace slender::nemochonk
