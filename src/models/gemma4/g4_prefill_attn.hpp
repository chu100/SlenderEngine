// src/models/gemma4/g4_prefill_attn.hpp - Queue 10 Milestone 5 (M5):
// Standalone Tensor-Core FlashAttention-2 Prefill module for Gemma 4 26B-A4B.
//
// Targets both Ada (sm_89, RTX 4070 Ti) and Blackwell (sm_120, RTX 5060 Ti) using standard sm_80+ PTX
// (mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32, ldmatrix.m8n8.x4{,.trans}, cp.async.cg.shared.global).
//
// Supports:
//   - SWA layers:    hd = 256, GQA 2:1 (H = 16, HKV = 8), sliding window = 1024, scale = 1.0
//   - Global layers: hd = 512, GQA 8:1 (H = 16, HKV = 2), k_eq_v derived K = rope(V * k_norm), scale = 1.0
//   - All 4 KV cache storage types (KvType::F32, F16, Fp8, Q8_0).
#pragma once

#include <cuda_runtime_api.h>

#include "g4_common.hpp"
#include "g4_kv.hpp"

namespace slender::models::gemma4::gpu {

/// Pre-compute FP16 derived keys K = rope(V * k_norm) for positions [0, n_total) of a global k_eq_v layer
/// into contiguous `k16_buf` ([n_kv][n_total][hd] __half), once per prefill chunk.
void prefill_derive_k16(const G4KvLayer& kv, int n_total, const float* k_norm,
                        const float2* rope_lo, const float2* rope_hi, int rope_pairs,
                        void* k16_buf, void* stream);

/// Batch Q/K/V per-head RMSNorm + 2-table NEOX RoPE + KV cache store for `n_tok` prompt rows
/// starting at `pos0`.
///
/// Tensor layouts:
///   - `q`:         [n_tok][H][D] float (input; updated in-place only if `q16_out == nullptr`)
///   - `k`:         [n_tok][HKV][D] float (input; for `k_eq_v`, holds the raw K/V projection)
///   - `v`:         [n_tok][HKV][D] float (input; may be nullptr when `k_eq_v == true`)
///   - `q16_out`:   [n_tok][H][D] __half (output for FA2; optional)
///   - `k16_chunk`: [HKV][n_tok][D] __half (SWA chunk-local FP16 keys for FA2; ignored when `k_eq_v == true`)
///   - `v16_chunk`: [HKV][n_tok][D] __half (SWA chunk-local FP16 values for FA2; ignored when `k_eq_v == true`)
///
/// KV ring safety:
///   - For global `k_eq_v` layers (`kv.ring == false`), normed V is always written directly into `kv.v` at
///     `[pos0, pos0 + n_tok)`.
///   - For SWA ring layers (`!k_eq_v && kv.ring`): when `pos0 == 0` or `pos0 + n_tok <= kv.cap`, the final
///     `min(n_tok, kv.cap)` rows are committed into `kv.k`/`kv.v` right inside this kernel. When `pos0 > 0`
///     and `pos0 + n_tok > kv.cap` (which would overwrite live past ring slots before FA2 reads them), the
///     ring commit is automatically deferred to the end of `prefill_attn_fa2` (or may be invoked explicitly via
///     `prefill_kv_commit_swa`).
void prefill_qkv_prep(float* q, float* k, float* v,
                      const float* q_norm, const float* k_norm,
                      int n_tok, int pos0, int H, int HKV, int D,
                      const float2* rope_lo, const float2* rope_hi, int rope_pairs,
                      bool k_eq_v, float eps,
                      const G4KvLayer& kv,
                      void* q16_out, void* k16_chunk, void* v16_chunk,
                      void* stream);

/// Explicitly commit the final `min(n_tok, kv.cap)` rows of SWA chunk-local FP16 `k16_chunk`/`v16_chunk`
/// ([HKV][n_tok][D] __half) into the typed KV ring cache `kv`. Called automatically by `prefill_attn_fa2`
/// when `prefill_qkv_prep` deferred the commit to protect live past ring slots.
void prefill_kv_commit_swa(const G4KvLayer& kv, const void* k16_chunk, const void* v16_chunk,
                           int n_tok, int pos0, void* stream);

/// One contiguous `<|image|>` span `[start, end)` in absolute prompt positions.
/// On Gemma 4's 25 SWA window layers (`hd = 256`, `!k_eq_v`), tokens inside `[start, end)` attend bidirectionally
/// to every key in `[max(0, q - window + 1), end - 1]` while all other tokens stay strictly causal and the 5 global
/// `k_eq_v` layers (`hd = 512`) stay strictly causal.
struct G4ImageSpan {
    int start = 0;   ///< inclusive absolute position of first image token
    int end = 0;     ///< exclusive absolute position past last image token
};

static constexpr int kMaxFa2ImageSpans = 16;

/// Causal (and optional SWA window + bidirectional image-span) Tensor-Core FlashAttention-2 prefill using
/// `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` for BOTH `hd = 256` (SWA, GQA 2:1, window = 1024)
/// and `hd = 512` (global `k_eq_v`, GQA 8:1), scale = 1.0.
///
/// Layouts:
///   - `q16`:              [n_tok][H][D] __half
///   - `k16_all_or_chunk`: for `k_eq_v == true`, either `[HKV][pos0 + n_tok][D] __half` (`k16_buf` from `prefill_derive_k16`)
///                         OR `nullptr` when `k_norm != nullptr` (fused on-the-fly `K = rope(V * k_norm)`, zero extra VRAM);
///                         for `k_eq_v == false`, `[HKV][n_tok][D] __half` (`k16_chunk` from `prefill_qkv_prep`, or nullptr)
///   - `v16_chunk`:        for `k_eq_v == false`, `[HKV][n_tok][D] __half` (`v16_chunk` from `prefill_qkv_prep`, or nullptr);
///                         ignored when `k_eq_v == true` (V is read directly from `kv.v`)
///   - `att_out`:          [n_tok][H][D] float
///
/// Schedules longest causal tiles first across KV heads to eliminate tail waves on both 60-SM sm_89 and 36-SM sm_120.
void prefill_attn_fa2(const G4KvLayer& kv, const void* q16, const void* k16_all_or_chunk, const void* v16_chunk,
                      float* att_out, int n_tok, int pos0, int H, int D, int window, bool swa, bool k_eq_v,
                      void* stream,
                      const float* k_norm = nullptr,
                      const float2* rope_lo = nullptr, const float2* rope_hi = nullptr, int rope_pairs = 0,
                      const G4ImageSpan* image_spans = nullptr, int n_image_spans = 0);

}  // namespace slender::models::gemma4::gpu
