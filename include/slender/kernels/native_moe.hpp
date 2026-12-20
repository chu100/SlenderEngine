#pragma once
#include <cstdint>

namespace slender::kernels {
// Configure before constructing/capturing sessions. Existing captures keep their
// selected kernels; changing this flag does not rewrite an existing graph.
void native_moe_combine_set_enabled(bool enabled);
bool native_moe_combine_enabled();

// Pinned CUDA weighted-reduction contract for one token, k in [1, 15].
// The backend fuses k=2..15; k=1 is its ordinary multiply/contiguous/add path.
// parts: k contiguous F32 rows of n_embd; weights: k F32 values. The first
// product rounds to F32, following products accumulate with FMA in expert order,
// and optional shared is added once afterward. Shared is not router weighted.
// Requires a nonnull ordered stream and disjoint output. No allocation or sync.
void native_moe_combine(const float* parts, const float* weights, const float* shared,
                        float* output, int64_t n_embd, int64_t k, void* stream);
/// n_tok rows (parts [n,k,N], weights [n,k], shared/output [n,N]) in one launch, each as the single call.
/// 143-amdk: native_moe_combine_multi with moe_hit_add folded in: for the rows listed in dst[0, *count) (entry index = token * k + expert,
/// relative to `parts` and `hits`) the expert's part is parts + hits (the add moe_hit_add made in place), then the combine as before.
/// Only the k = 10 vec4 case; `native_moe_combine_hits_supported` says whether a call may use it.
bool native_moe_combine_hits_supported(const float* parts, const float* shared, const float* output, int64_t n_embd, int64_t k, int n_tok);
void native_moe_combine_multi_hits_added(const float* parts, const float* hits, const int32_t* dst, const int32_t* count,
                                         const float* weights, const float* shared, float* output, int64_t n_embd, int64_t k,
                                         int n_tok, void* stream);
void native_moe_combine_multi(const float* parts, const float* weights, const float* shared, float* output,
                              int64_t n_embd, int64_t k, int n_tok, void* stream);
/// SLENDER_VERIFY_RESIDENT: the same, reading every part as `0.0f + hit[i]` - bitwise what a zeroed part row plus
/// moe_hit_add (parts += hit) gave, without the zero fill and the add launch.
void native_moe_combine_multi_hits(const float* hits, const float* weights, const float* shared, float* output,
                                   int64_t n_embd, int64_t k, int n_tok, void* stream);
/// S26 SLENDER_LFUSE: the same with `shared` unscaled and shared_gate[t] the shared expert's raw gate logit: the
/// row is scaled by sigmoid(shared_gate[t]) here, bitwise what shared_expert_multi's sigmoid + scale gave.
void native_moe_combine_multi_hits_gated(const float* hits, const float* weights, const float* shared,
                                         const float* shared_gate, float* output, int64_t n_embd, int64_t k, int n_tok,
                                         void* stream);
/// W5-D1: native_moe_combine_multi_hits_added with deferred shared-expert gate (shared_gate[t] raw logit).
void native_moe_combine_multi_hits_added_gated(const float* parts, const float* hits, const int32_t* dst,
                                               const int32_t* count, const float* weights, const float* shared,
                                               const float* shared_gate, float* output, int64_t n_embd, int64_t k,
                                               int n_tok, void* stream);
/// W5-D1: native_moe_combine_multi with deferred shared-expert gate (shared_gate[t] raw logit, no ZADD).
void native_moe_combine_multi_gated(const float* parts, const float* weights, const float* shared,
                                    const float* shared_gate, float* output, int64_t n_embd, int64_t k, int n_tok,
                                    void* stream);
/// W5-D1 / Wave E2 / Wave 4A: Fused mapped-host CPU miss read + GPU hit combine (0-ULP bit-exact with
/// copy_rows_from_mapped + moe_hit_add + combine). Hit rows listed in dst[0, *count) read ONLY hits[row] with
/// 0.0f + hit normalization (zero read of parts_out or mapped); CPU miss rows read directly from mapped host memory.
/// When `wait_flag != nullptr`, each CTA that needs CPU miss rows (plus CTA (0, 0)) polls `*wait_flag >= wait_val`
/// with `__threadfence_system()` before reading `mapped`, eliminating the separate `wait_flag_ge` kernel launch.
/// When `t_in != nullptr` (dynamic PCIe balancer `m_bal_`), CTA (0, 0) thread 0 stamps GPU time (ns) before the flag
/// wait, matching `wait_flag_ge_stamped` / `copy_rows_from_mapped_after`. When `skip != nullptr && *skip == wait_val`
/// (all-hit fast bypass), every CTA skips the host flag wait entirely (0 host stall). Optional shared_gate[t] applies
/// deferred sigmoid(shared_gate[t]) * shared[t] in registers.
bool native_moe_combine_hits_mapped_supported(const float* mapped, const float* hits, const float* shared,
                                              const float* output, int64_t n_embd, int64_t k, int n_tok);
void native_moe_combine_multi_hits_mapped(const float* mapped, const float* hits, const int32_t* dst,
                                          const int32_t* count, const float* weights, const float* shared,
                                          float* output, int64_t n_embd, int64_t k, int n_tok, void* stream,
                                          const float* shared_gate = nullptr,
                                          const uint32_t* wait_flag = nullptr, uint32_t wait_val = 0,
                                          unsigned long long* t_in = nullptr,
                                          const uint32_t* skip = nullptr);
}
