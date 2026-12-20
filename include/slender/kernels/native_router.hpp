#pragma once
#include <cstdint>

namespace slender::kernels {
// Configure before session capture. Existing graphs retain their selected kernels.
// This experiment is off by default and does not modify the legacy router.
void native_router_set_enabled(bool enabled);
bool native_router_enabled();

// Pinned CUDA topk-moe contract for ONE token, 512 experts, top 10, softmax,
// no selection bias, lower normalization clamp 2^-14, and scale 1.
// Reads 512 finite F32 logits; writes 10 I32 IDs and 10 F32 weights. Equal
// computed probabilities select the lower expert index. All spans must be
// four-byte aligned and outputs disjoint from each other and the input.
// Requires a nonnull ordered CUDA stream. No allocation or synchronization.
void native_router_top10(const float* logits, int32_t* ids, float* weights, void* stream);
/// n_tok rows at once (logits [n,512], ids/weights [n,10]); each row exactly as the single call.
void native_router_top10_multi(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream);
/// The same contract for a model family's (experts, top-k): 512 / 10 (Flash-Next: the two calls above, unchanged) and
/// 256 / 8 (Qwen3.6-35B-A3B).  logits [n_tok, n_expert], ids / weights [n_tok, k].  CUDA / HIP.
bool native_router_topk_supported(int n_expert, int k);
void native_router_topk(const float* logits, int32_t* ids, float* weights, int n_expert, int k, int n_tok, void* stream);
/// Item D6-a: True when native_router_topk_plan supports (n_expert, k):
/// n_expert in [32, 512] (multiple of 32) and k in [1, 16].
bool native_router_topk_plan_supported(int n_expert, int k);
/// Item D6-a: Single 1-CTA fused top-K router + all-resident grouped plan builder for all-resident zero-doorbell graphs.
/// Computes the exact 0-ULP bitwise identical FP32 softmax-before-top-K + normalized top-K weights and ids as
/// native_router_topk (1 warp per token row, 1 <= n_tok <= 16, n_expert <= 512, 1 <= k <= 16) and immediately builds
/// the resident grouped plan (counts | start | dst | tok | pad | ptr | ptr2 | start2, capx entries) from res_layer +
/// cache_base + slot_off in shared memory inside the same kernel launch.
/// On any non-resident entry (res_layer[e] < 0), leaves counts[0..2] = 0 and sets *plan_err = 1 (if non-null).
void native_router_topk_plan(const float* logits, int32_t* ids, float* weights, int n_expert, int k, int n_tok,
                             const int32_t* res_layer, const uint8_t* cache_base, const unsigned long long* slot_off,
                             long long blob, int32_t* plan, long long capx, void* stream,
                             uint32_t* plan_err = nullptr);
/// W5-D1: True when native_router_topk_doorbell_hitplan supports (n_expert, k, n_tok) on the current device
/// (CUDA sm_70+, 1 <= n_tok <= 4, n_tok * k <= 32, (n_expert, k) in {(256, 8), (128, 8), (512, 10)}).
bool native_router_topk_doorbell_hitplan_supported(int n_expert, int k, int n_tok);
/// W5-D1: Single 1-CTA (128 threads = 4 warps) fused top-K router + conditional float4 doorbell publish +
/// 1-warp __match_any_sync partial-hit plan builder for partial-VRAM gpu_hit_overlap / gpu_hit_plan graphs.
/// Computes exact 0-ULP softmax-before-top-K ids/weights, publishes ids_out (and coalesced float4 x -> x_out iff
/// any routed expert misses in res_layer), system-fences and stores *d_seq = ring, and builds hit_pl (exact match
/// to resident_hits_plan).
void native_router_topk_doorbell_hitplan(const float* logits, int32_t* ids, float* weights,
                                         int n_expert, int k, int n_tok,
                                         const float* x, int64_t n_x, float* x_out, int32_t* ids_out,
                                         uint32_t* d_seq, uint32_t ring,
                                         const int32_t* res_layer, const uint8_t* cache_base,
                                         const unsigned long long* slot_off, long long blob,
                                         int32_t* hit_pl, long long capx, void* stream);
/// SLENDER_ROUTE_RESIDENT: swap non-resident tail-rank experts for resident ones within `margin` logits (see the .cu).
/// `stats` is nullptr or 4 device uint64 counters: tail entries seen, swaps, non-resident before, non-resident after.
void native_route_resident(const float* logits, int32_t* ids, float* weights, const int32_t* res_layer, int n_tok, float margin,
                           int rank_lo, int rank_hi, unsigned long long* stats, void* stream, int drop = 0,
                           float wmax = 0.0f);
/// drop != 0 (SUB-KLD research): a non-resident entry in ranks lo..hi is not swapped but gets weight 0 (no renormalisation,
/// as SLENDER_ROUTE_TAIL_SKIP); the others keep the router's weights.  wmax > 0 (ROUTE70, drop mode only): also any non-resident
/// entry whose router weight is below wmax, whatever its rank.
}
