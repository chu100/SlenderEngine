// src/models/gemma4/g4_fast.hpp - the `--fast` lane of the Gemma 4 26B-A4B forward (G1b-2).
//
// The exact lane (g4_glue.cu / g4_attn.cu) is g4ref's arithmetic, kernel for kernel, so gate E2 can demand byte-identical
// logits.  It is also slow, and g1b measured why: every GEMV in it is one 128-thread block per output row with a
// shared-memory tree sum, which tops out at 111-133 GB/s on a card that reads 480 GB/s, and the tied 262,144 x 2,816 head
// alone costs 5.9-6.1 ms of a ~68 ms step.
//
// This header is the other lane: SlenderEngine's existing, already-verified `native_mmvq` / `iq_mmvq` dp4a kernels,
// called at the same shapes.  Measured on this PC (g1b2-runs/ab-gemv.txt, g1b2-runs/ab-grouped.txt):
//
//   Q8_0 N->4096 dense GEMV        0.098 ms -> 0.015 ms   (125 -> 823 GB/s)
//   Q8_0 N->262144 tied head       5.905 ms -> 1.72 ms    (133 -> 457 GB/s)
//   8 experts Q4_K + Q5_1, per layer 0.42 ms -> 0.036 ms  (142 -> 819 GB/s)
//
// It is NOT bit-identical to the exact lane and is never claimed to be: dp4a sums int8 products in a different tree and
// its block scales are fp16, so the logits move by ~1e-4 relative.  The gate for this lane is Q-STD's numerical one -
// 24/24 greedy agreement with the exact lane (or KL < 0.05 and top-1 >= 0.95) plus 3x byte-identical determinism - and
// `--exact` (the default) keeps the oracle intact.
#pragma once

#include <cstddef>
#include <cstdint>

#include "g4_cpu_experts.hpp"
#include "g4_kernels.hpp"

namespace slender::models::gemma4::gpu {

/// The q8_1 activation image of `n` floats (llama.cpp's 36 bytes per 32 values).
size_t q8_1_bytes(int n);
/// x -> its q8_1 image.  One call per sublayer, shared by every matrix that reads x (the projections of a layer all read
/// the same normed vector: quantizing once instead of seven times).
void act_q8(const float* x, void* xq, int n, void* stream);

/// y[o] = W[o] . x for one column, W in the GGUF block layout of its own type.  `w` is the matrix's first byte; the
/// rows are `iq_row_bytes(type, n_in)` apart and `n_out` of them.
void mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, void* stream);

/// Coalesced warp-per-row FP32-activation GEMV (M1): no q8_1 activation quantization, hardware FP16->FP32 conversion,
/// warp-shuffle reduction.  Supports F32 (0), F16 (1), Q5_1 (7), Q8_0 (8), Q4_K (12), Q6_K (14), BF16 (30).
void fp32_gemv(int type, const void* w, size_t row_bytes, const float* x, float* y, int n_in, int n_out, void* stream);

/// Fused pair FP32-activation GEMV (e.g. ffn_gate + ffn_up): reads `x` once into registers for both `w0` and `w1`.
void fp32_gemv_pair(int type, const void* w0, const void* w1, size_t row_bytes, const float* x,
                    float* y0, float* y1, int n_in, int n_out, void* stream);
/// Fused pair FP32-activation GEMV + tanh GeGLU: `out[r] = gelu_tanh(w0[r].x) * (w1[r].x)` in one launch.
void fp32_gemv_pair_geglu(int type, const void* w0, const void* w1, size_t row_bytes, const float* x,
                          float* out, int n_in, int n_out, void* stream);


/// The grouped expert pass: gate/up, GeGLU into a q8_1 image, then down, for the selections of one layer.  `ptrs` is a
/// device array of the `n_sel` selections' expert blobs (one pointer each, `n_sel` entries), and `grp_start` / `n_groups`
/// the grouping `native_expert_grouped` reads: that kernel's contract is one group per distinct expert, so the caller
/// building `ptrs` from `ids` has already sorted them.  `out` is [n_sel][n_embd].  `gu_type` / `d_type` are the GGML type
/// ids of the layer's gate+up and down tensors.  `xq` is the input's q8_1 image (n_embd wide) and `scratch` the kernel's
/// own intermediate (size it with `experts_scratch_bytes`).
void experts_grouped(const void* const* ptrs, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                     const int32_t* ent_tok, int n_sel, int n_ff, int n_embd, int gu_type, int d_type, const void* xq,
                     void* scratch, float* out, void* stream);

/// size of the scratch `experts_grouped` needs for `n_sel` entries.
size_t experts_scratch_bytes(int n_sel, int n_ff);

/// The router, on the device: the same curve the host computes (softmax over 128 in float exp / double sum, then top-8
/// with ties to the lower index, renormalised, times the per-expert down scale), so `ids` and `weights` are the host's
/// values and the 30 host round trips a step are gone.  `scale` is the layer's ffn_down_exps.scale (device, 128 floats).
void router(int n_expert, int top_k, const float* logits, const float* scale, int32_t* ids, float* wts);

/// The selections -> native_expert_grouped's grouping.  One group per DISTINCT expert: ids ascending, and for ENTRY i
/// (the index the kernel reads) `ent_dst[i]` is the output row it writes and `ent_sel[i]` (= the same value) the selection
/// it came from, so a caller can build its blob array in entry order.  A decode step's 8 picks are nearly always distinct.
void group_picks(const int32_t* ids, int n_sel, int32_t* grp_start, int32_t* n_groups, int32_t* ent_dst,
                 int32_t* ent_tok, int32_t* ent_sel, void* stream);

// ---- M2: zero-doorbell device router, fused norm/RoPE/KV/combine kernels, and GPU argmax ---------------------------

/// Single-warp zero-spill device router + grouping + expert pointer resolution + GPU tier stats / SLRU cold-hit update.
void route_and_plan(const float* logits, const float* down_scale, const uint64_t* d_slot_ptrs_l,
                    const uint8_t* d_is_cold_l, uint64_t blob_bytes, unsigned long long* d_stats,
                    int n_expert, int top_k, int32_t* ids, float* wts, int32_t* grp_start, int32_t* n_groups,
                    int32_t* ent_dst, int32_t* ent_tok, uint64_t* eptr, void* stream,
                    uint32_t* d_cold_hits_l = nullptr);

/// Device-arg embedding row gather (`tok = d_args->tok`), coalesced, zero stack/local spill.
void embed_row_dev(const W& w, const G4StepArgs* d_args, float scale, float* out, void* stream);

/// Fast RMSNorm (128 threads, warp shuffle + 4-float SMEM, rsqrtf) on `stream`.
void rms_fast(const float* x, const float* w, float* y, int n, int groups, float eps, void* stream);

/// Fused per-head Q RMSNorm + NEOX RoPE (`pos = d_args->pos`), using 2-table `rtab` when provided (zero trig/pow).
struct G4RopeTab {
    float2* lo = nullptr;   // [256][n_pairs], x = cos, y = sin
    float2* hi = nullptr;   // [n_hi][n_pairs], n_hi = max(1, (ctx + 255) / 256)
    int n_pairs = 0;        // active turned pairs (128 SWA, 64 Global)
    int n_rot = 0;          // NEOX width (256 SWA, 512 Global)
    int n_hi = 0;
};

inline constexpr int kMaxFlashSplits = 128;

/// Build 2-table cos/sin RoPE lookup tables on host in FP64 and upload to device (~0.4-1.9 MiB total).
G4RopeTab rope_tab_build(const G4Rope& rope, int ctx);
void rope_tab_free(G4RopeTab& tab);

/// M3: Coalesced GQA Split-K FlashDecoding for sliding-window layers (hd=256, separate K/V, scale=1.0).
/// Reads `pos` from `d_args->pos` when `d_args != nullptr`, otherwise `pos_arg`.
void attn_flash_swa_dev(const G4KvLayer& kv, const float* q, float* out, float* part, int n_head, int D, int window,
                        const G4StepArgs* d_args, int pos_arg, void* stream);

/// M3: Coalesced GQA Split-K FlashDecoding for global `k_eq_v` layers (hd=512, V-only cache, in-register
/// `K = rope(V * k_norm)` via 2-table `rtab`, scale=1.0).  Reads `pos` from `d_args->pos` when non-null.
void attn_flash_global_keqv_dev(const G4KvLayer& kv, const float* q, const float* k_norm, const G4RopeTab& rtab,
                                float* out, float* part, int n_head, int D, const G4StepArgs* d_args, int pos_arg,
                                int n_bucket, void* stream);

void q_norm_rope_dev(float* q, const float* q_norm, int H, int D, const G4Rope& rope,
                     const G4StepArgs* d_args, float eps, void* stream, const G4RopeTab* rtab = nullptr);

/// Fused K/V per-head norm + K RoPE + KV cache store (`pos = d_args->pos`; handles both SWA and k_eq_v).
void kv_norm_rope_store_dev(const float* k, const float* v, const float* k_norm, const G4KvLayer& c,
                            const G4Rope& rope, const G4StepArgs* d_args, bool k_eq_v, float eps, void* stream,
                            const G4RopeTab* rtab = nullptr);

/// Fused post-attn norm + residual add + dense ffn_norm + router pre-norm/scale + expert pre-norm (6 -> 1 launch).
void post_attn_and_pre_ffn_fast(const float* x, const float* y, const float* post_attn_norm,
                                const float* ffn_norm, const float* gate_inp_scale, const float* pre_ffw_norm_2,
                                float* x1, float* h, float* rt, float* he, int N, float eps, void* stream);

/// Fast tanh GeGLU on `stream`.
void gelu_mul_fast(const float* dg, const float* du, float* dh, int n, void* stream);

/// Fused MoE weighted sum + post_ffw_norm_2 + add2 + post_ffw_norm + residual scale (5 -> 1 launch).
void post_moe_combine_fast(const float* x1, const float* dy, const float* ey, const float* wts,
                           const float* post_ffw_norm_2, const float* post_ffw_norm, const float* out_scale,
                           float* x, int N, int K, float eps, void* stream);

/// Fused in-place logit softcap + 2-stage GPU argmax (tie-break to lower index).
void softcap_and_argmax_fast(float* logits, float cap, int n_vocab, float* d_block_val, int32_t* d_block_idx,
                             int32_t* d_argmax, void* stream);

// ---- M6: Multi-token verify window kernels (`T = 1..8`, 0-ULP row-invariant with `T = 1`) -------------------------

inline constexpr int kMaxVerify = 8;

/// Multi-row FP32-activation GEMM (`T = 1..8`): reads each weight block ONCE and accumulates `acc[0..T-1]`.
/// `T == 1` dispatches to `fp32_gemv`. Supports F32, F16, Q5_1, Q8_0 (with `__ldcs` for `n_out >= 65536`), Q4_K, Q6_K, BF16.
void fp32_gemm_small(int type, const void* w, size_t row_bytes, const float* x, float* y, int n_in, int n_out,
                     int T, void* stream);

/// Multi-row fused pair FP32-activation GEMM (e.g. `ffn_gate + ffn_up` for `T = 1..8`).
void fp32_gemm_small_pair(int type, const void* w0, const void* w1, size_t row_bytes, const float* x,
                          float* y0, float* y1, int n_in, int n_out, int T, void* stream);
/// Multi-row fused pair FP32-activation GEMM + tanh GeGLU: `out[t][r] = gelu_tanh(w0[r].x[t]) * (w1[r].x[t])`.
void fp32_gemm_small_pair_geglu(int type, const void* w0, const void* w1, size_t row_bytes, const float* x,
                                float* out, int n_in, int n_out, int T, void* stream);

/// Quantize `n_rows` contiguous FP32 activation rows (`n_cols` wide) into `q8_1` blocks on `stream`.
void act_q8_rows(const float* x, int n_rows, int n_cols, void* xq, void* stream);

/// Gather and scale `T` token embeddings (`d_toks[0..T-1]`) into `out[t * n_in + i]`.
void embed_rows_small(const W& w, const int32_t* d_toks, int T, float scale, float* out, void* stream);

/// Batched per-head Q RMSNorm + NEOX RoPE for `T` rows at positions `pos0 .. pos0 + T - 1` (reads `d_args->pos` when non-null).
void q_norm_rope_batch(float* q, const float* q_norm, int T, int H, int D, const G4Rope& rope,
                       int pos0, float eps, void* stream, const G4RopeTab* rtab = nullptr,
                       const G4StepArgs* d_args = nullptr);

/// Batched K/V per-head norm + K RoPE + KV cache store for `T` rows at positions `pos0 .. pos0 + T - 1` (reads `d_args->pos` when non-null).
void kv_norm_rope_store_batch(const float* k, const float* v, const float* k_norm, const G4KvLayer& c,
                              const G4Rope& rope, int pos0, int T, bool k_eq_v, float eps, void* stream,
                              const G4RopeTab* rtab = nullptr, const G4StepArgs* d_args = nullptr);

/// Batched post-attn norm + residual add + dense/router/expert pre-norms (`grid = T` blocks).
void post_attn_and_pre_ffn_batch(const float* x, const float* y, const float* post_attn_norm,
                                 const float* ffn_norm, const float* gate_inp_scale, const float* pre_ffw_norm_2,
                                 float* x1, float* h, float* rt, float* he, int T, int N, float eps, void* stream);

/// Batched device router + cross-token expert grouping + pointer resolution (`1` block of `T * 32` threads, `T <= 8`).
/// Merges identical experts across all `T` tokens into shared groups so `experts_grouped` reads each expert blob ONCE.
void route_and_plan_batch(const float* logits, const float* down_scale, const uint64_t* d_slot_ptrs_l,
                          const uint8_t* d_is_cold_l, uint64_t blob_bytes, unsigned long long* d_stats,
                          int n_expert, int top_k, int T, int32_t* ids, float* wts, int32_t* grp_start,
                          int32_t* n_groups, int32_t* ent_dst, int32_t* ent_tok, uint64_t* eptr, void* stream,
                          uint32_t* d_cold_hits_l = nullptr);

/// Batched MoE weighted sum + post_ffw_norm_2 + add2 + post_ffw_norm + residual scale (`grid = T` blocks).
void post_moe_combine_batch(const float* x1, const float* dy, const float* ey, const float* wts,
                            const float* post_ffw_norm_2, const float* post_ffw_norm, const float* out_scale,
                            float* x, int T, int N, int K, float eps, void* stream);

/// Batched in-place logit softcap + 2-stage GPU argmax for `T` rows (`d_argmax_batch[0..T-1]`).
void softcap_and_argmax_batch(float* logits, float cap, int n_vocab, int T, float* d_block_val, int32_t* d_block_idx,
                              int32_t* d_argmax_batch, void* stream);

/// Batched SWA Split-K FlashDecoding (`grid.z = T`, causal `[p0(pos0+t) .. pos0+t]`, 0-ULP row-invariant with `T = 1`).
void attn_flash_swa_batch(const G4KvLayer& kv, const float* q, float* out, float* part, int n_head, int D, int window,
                          int pos0, int T, void* stream, const G4StepArgs* d_args = nullptr);

/// Batched Global `k_eq_v` Split-K FlashDecoding (`grid.z = T`, causal `[0 .. pos0+t]`, 0-ULP row-invariant with `T = 1`).
void attn_flash_global_keqv_batch(const G4KvLayer& kv, const float* q, const float* k_norm, const G4RopeTab& rtab,
                                  float* out, float* part, int n_head, int D, int pos0, int T, void* stream,
                                  const G4StepArgs* d_args = nullptr, int n_bucket = 0);

// ---- Tier 2: Hybrid GPU-hit + CPU-doorbell cold MoE kernels (100% CUDA-Graph capturable for T = 1..8) -------------

/// Runs device router for `T` rows (`1 <= T <= 8`), plans ONLY VRAM-resident picks into `grp_start/n_groups/eptr`,
/// copies `ids` + normalized `he` (only for rows with cold picks) into mapped host memory, and rings `bell_dev`.
/// When zero picks are cold, sets `*d_layer_rang = 0` and does NOT ring the doorbell.
void route_plan_and_ring(const float* logits, const float* down_scale, const float* he,
                         const uint64_t* d_slot_ptrs_l, const uint8_t* d_is_cold_l, uint32_t* d_cold_hits_l,
                         uint64_t blob_bytes, unsigned long long* d_stats, int layer, int n_expert, int top_k,
                         int T, int N, int32_t* ids, float* wts, int32_t* grp_start, int32_t* n_groups,
                         int32_t* ent_dst, int32_t* ent_tok, uint64_t* eptr, float* x_dev, int32_t* ids_dev,
                         G4MoeBell* bell_dev, uint32_t* d_seq, uint32_t* d_layer_rang, void* stream);

/// Fused doorbell wait (skipped in 0 PCIe reads when `*d_layer_rang == 0`) + hybrid MoE weighted sum reading GPU
/// `ey` for VRAM hits and mapped `ey_cpu_dev` (`__ldcv`) for cold picks + post_ffw_norm_2 + add2 + post_ffw_norm +
/// residual scale (`grid = T` blocks, `1 <= T <= 8`).
void post_moe_combine_hybrid(const float* x1, const float* dy, const float* ey, const float* ey_cpu_dev,
                             const int32_t* ids, const uint8_t* d_is_cold_l, const float* wts,
                             const float* post_ffw_norm_2, const float* post_ffw_norm, const float* out_scale,
                             G4MoeBell* bell_dev, const uint32_t* d_layer_rang, float* x, int T, int N, int K,
                             float eps, void* stream);

// ---- Fast GPU top-K sampling candidates (`k <= 512`, exact tie-break matching host `sample()`) --------------------

inline constexpr int kTopKChunk = 2048;
inline constexpr int kTopKMax = 512;

/// Multi-stage exact GPU top-K over `n_vocab` logits (`k <= kTopKMax`), returning the device buffer (`d_buf_a` or
/// `d_buf_b`) containing the `k` packed `(logit_desc, id_asc)` uint64 keys.  When `n_ids > 0`, also gathers
/// `d_vals[i] = logits[d_ids[i]]` on `stream`.
const uint64_t* topk_row(const float* logits, int n_vocab, int k, uint64_t* d_buf_a, uint64_t* d_buf_b,
                         const int32_t* d_ids, int n_ids, float* d_vals, void* stream);

}  // namespace slender::models::gemma4::gpu
