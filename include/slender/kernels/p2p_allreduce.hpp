// include/slender/kernels/p2p_allreduce.hpp - Portable CUDA PLX/PXB custom 1-shot & 2-shot P2P all-reduce,
// automatic non-P2P pinned-host staged fallback, vocab-parallel local argmax reduction, and Hyper-Connections
// (HC) sequence-parallel reduce-scatter / all-gather.
//
// Portability contract:
//   - Strictly sm_80 / sm_89 / sm_120 portable CUDA (cudaDeviceEnablePeerAccess + __threadfence_system()).
//     Zero sm_100-only instructions (no multimem, no MNNVL, no tcgen05).
//   - CUDA-Graph-safe on the P2P direct path (device-resident monotonic per-block generation counters and
//     double-buffered P2P staging slots; zero host synchronizations during launch).
//   - Mandatory automatic non-P2P fallback: checks P2PMatrix::all_p2p() / p2p_can(i, j). Whenever any link
//     lacks verified P2P (consumer boards, ACS, Windows WDDM, SLENDER_NO_P2P=1), all collectives seamlessly
//     stage through portable pinned host RAM (cudaHostAllocPortable) under the exact same API.
#pragma once

#include "slender/core/p2p.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace slender::kernels {

inline constexpr int kP2pMaxGpus = 4;
/// Payload threshold separating 1-shot all-reduce (<= 256 KiB, low-latency decode) from 2-shot
/// reduce-scatter + all-gather (> 256 KiB, halves PLX PCIe traffic on large prefill chunks).
inline constexpr size_t kP2pTwoShotThresholdBytes = 256ull * 1024ull;
/// Default per-slot P2P/host staging capacity (8 MiB). Larger tensors are automatically chunked.
inline constexpr size_t kP2pDefaultBufferBytes = 8ull * 1024ull * 1024ull;
/// Default max tokens per vocab-parallel local argmax reduction call (decode / verify windows).
inline constexpr int kP2pMaxArgmaxTokens = 64;

enum class ReduceDtype : uint8_t {
    F32 = 0,
    F16 = 1,
    BF16 = 2,
};

inline constexpr size_t reduce_dtype_bytes(ReduceDtype dt) {
    return dt == ReduceDtype::F32 ? 4u : 2u;
}

/// Packed 8-byte per-token local argmax result (vs 496 KiB/tok for full 124K FP32 logits).
/// Tie-breaking is deterministic: larger `val` wins; on equal `val`, smaller global `id` wins.
struct alignas(8) LocalArgmax {
    float val;
    int32_t id;
};
static_assert(sizeof(LocalArgmax) == 8, "LocalArgmax must be exactly 8 bytes");

/// Multi-GPU collective context supporting NGPU = 2, 3, 4 (plus safe 1-GPU passthrough).
///
/// Transport selection is decided once in `init(...)`:
///   - `uses_p2p() == true`:  every off-diagonal pair has verified P2P (`P2PMatrix::all_p2p()`).
///                            Uses custom 1-shot (<= 256 KiB) / 2-shot (> 256 KiB) CUDA P2P kernels
///                            with device-side monotonic generation counters and `__threadfence_system()`.
///   - `uses_p2p() == false`: non-P2P or partial-P2P topology (or HIP / SLENDER_NO_P2P=1).
///                            Uses pinned host staging (`cudaHostAllocPortable`) with FP32 reduction.
class P2pAllReduceContext {
public:
    P2pAllReduceContext();
    ~P2pAllReduceContext();

    P2pAllReduceContext(const P2pAllReduceContext&) = delete;
    P2pAllReduceContext& operator=(const P2pAllReduceContext&) = delete;
    P2pAllReduceContext(P2pAllReduceContext&&) noexcept;
    P2pAllReduceContext& operator=(P2pAllReduceContext&&) noexcept;

    /// Probes & enables P2P across `devs` via `slender::core::enable_p2p_matrix(devs, probe_bw)`, then
    /// initializes P2P direct buffers (if `all_p2p()`) or pinned host staging buffers (fallback).
    /// Returns true on success (including when falling back to host-staged mode); false only on invalid
    /// arguments or fatal memory allocation failure.
    bool init(const std::vector<int>& devs, size_t max_bytes = kP2pDefaultBufferBytes, bool probe_bw = false);

    /// Initializes from a pre-probed `P2PMatrix` (checks `matrix.all_p2p()` and `matrix.p2p_can(i, j)`).
    bool init(const slender::core::P2PMatrix& matrix, size_t max_bytes = kP2pDefaultBufferBytes);

    /// Releases all device P2P buffers, signal flags, and pinned host staging buffers.
    void destroy();

    bool initialized() const;
    int ngpu() const;
    const std::vector<int>& devs() const;
    /// True iff the P2P direct kernel path is active; false iff pinned host-staged fallback is active.
    bool uses_p2p() const;
    /// True iff verified P2P is available from rank `i` to rank `j`.
    bool p2p_can(int i, int j) const;
    const slender::core::P2PMatrix& p2p_matrix() const;
    size_t buffer_bytes() const;

    size_t two_shot_threshold_bytes() const;
    void set_two_shot_threshold_bytes(size_t bytes);
    bool use_two_shot(size_t bytes) const;

    /// Human-readable 1-line summary of the active collective transport.
    std::string transport_summary() const;

    /// Returns true if any device P2P barrier recorded a timeout error bit.
    bool has_error() const;

    // ---- All-Reduce (exact same API for P2P direct 1-shot/2-shot and non-P2P host fallback) ----

    /// Collective all-reduce driven by one host thread across all `ngpu()` ranks.
    /// `ins[r]`, `outs[r]` may alias (`ins[r] == outs[r]`). `streams[r]` is `cudaStream_t` for rank `r`
    /// (null selects default stream on rank `r`).
    void all_reduce(const void* const* ins, void* const* outs, size_t n_elems, ReduceDtype dtype,
                    void* const* streams);

    void all_reduce_f32(const float* const* ins, float* const* outs, size_t n_elems, void* const* streams) {
        all_reduce(reinterpret_cast<const void* const*>(ins), reinterpret_cast<void* const*>(outs), n_elems,
                   ReduceDtype::F32, streams);
    }
    void all_reduce_f16(const uint16_t* const* ins, uint16_t* const* outs, size_t n_elems, void* const* streams) {
        all_reduce(reinterpret_cast<const void* const*>(ins), reinterpret_cast<void* const*>(outs), n_elems,
                   ReduceDtype::F16, streams);
    }
    void all_reduce_bf16(const uint16_t* const* ins, uint16_t* const* outs, size_t n_elems, void* const* streams) {
        all_reduce(reinterpret_cast<const void* const*>(ins), reinterpret_cast<void* const*>(outs), n_elems,
                   ReduceDtype::BF16, streams);
    }

    /// Per-rank all-reduce for multi-threaded callers (one host thread per rank, or per-rank CUDA Graph
    /// capture when `uses_p2p() == true`). In non-P2P fallback mode, synchronizes the `ngpu()` calling
    /// threads at an internal host barrier, reduces in pinned RAM, and broadcasts H2D.
    void all_reduce_rank(int rank, const void* in, void* out, size_t n_elems, ReduceDtype dtype, void* stream);

    // ---- Vocab-Parallel Local Argmax Reduction (NGPU x 8 B/tok vs full logits) ----

    /// Finds local `(max_val, global_tok_id)` over each rank's vocab shard `[v_lo[r], v_hi[r])` on
    /// `rank_logits[r]` (`[n_tokens, v_hi[r] - v_lo[r]]`), then exchanges only `NGPU * 8 B/tok` across
    /// ranks (P2P direct or pinned host fallback) to produce exact global argmax token IDs.
    ///
    /// - `rank_out_ids`:  optional array of `ngpu()` device `int32_t[n_tokens]` pointers (may be null)
    /// - `rank_out_vals`: optional array of `ngpu()` device `float[n_tokens]` pointers (may be null)
    /// - `host_out_ids`:  optional host `int32_t[n_tokens]` output (if null on P2P path: zero host sync!)
    /// - `host_out_vals`: optional host `float[n_tokens]` output (may be null)
    void vocab_local_argmax_reduce(const void* const* rank_logits, const int32_t* v_lo, const int32_t* v_hi,
                                   int n_tokens, ReduceDtype logits_dtype, int32_t* const* rank_out_ids,
                                   float* const* rank_out_vals, void* const* streams,
                                   int32_t* host_out_ids = nullptr, float* host_out_vals = nullptr);

    /// Reduces pre-computed per-rank `LocalArgmax[n_tokens]` device buffers (`8 B/tok`) across all ranks.
    void reduce_local_argmax(const LocalArgmax* const* rank_locals, int n_tokens, int32_t* const* rank_out_ids,
                             float* const* rank_out_vals, void* const* streams, int32_t* host_out_ids = nullptr,
                             float* host_out_vals = nullptr);

    // ---- Hyper-Connections (HC) Sequence Parallel Reduce-Scatter & All-Gather ----

    /// Computes vector-aligned column range `[col_lo, col_hi)` owned by `rank` when partitioning
    /// `inner_dim` (`hc_streams * hidden_dim`) across `ngpu` ranks.
    /// For 4-stream HC (`hc_streams=4, hidden_dim=N`) on `ngpu=4`, rank `r` owns stream `r` (`N` elems,
    /// cutting per-rank communication by 4x vs `4*N`); on `ngpu=2`, rank `r` owns 2 streams (`2*N`, 2x).
    static void hc_shard_bounds(int rank, int ngpu, int inner_dim, int vec_align, int& col_lo, int& col_hi);

    int hc_shard_lo(int rank, int hidden_dim, int hc_streams = 1, ReduceDtype dtype = ReduceDtype::F32) const;
    int hc_shard_hi(int rank, int hidden_dim, int hc_streams = 1, ReduceDtype dtype = ReduceDtype::F32) const;
    int hc_shard_len(int rank, int hidden_dim, int hc_streams = 1, ReduceDtype dtype = ReduceDtype::F32) const;

    /// Reduces partial `[n_tokens, hc_streams * hidden_dim]` tensors across ranks and scatters ONLY rank `r`'s
    /// owned slice `[col_lo(r), col_hi(r))` into `shard_outs[r]` (`[n_tokens, shard_len(r)]`).
    void hc_reduce_scatter(const void* const* ins, void* const* shard_outs, int n_tokens, int hidden_dim,
                           int hc_streams, ReduceDtype dtype, void* const* streams);

    /// Gathers each rank's owned shard `shard_ins[r]` (`[n_tokens, shard_len(r)]`) into full
    /// `full_outs[r]` (`[n_tokens, hc_streams * hidden_dim]`) on every rank.
    void hc_all_gather(const void* const* shard_ins, void* const* full_outs, int n_tokens, int hidden_dim,
                       int hc_streams, ReduceDtype dtype, void* const* streams);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Free-function convenience wrappers matching the collective entry points.
inline void vocab_local_argmax_reduce(P2pAllReduceContext& ctx, const void* const* rank_logits,
                                      const int32_t* v_lo, const int32_t* v_hi, int n_tokens,
                                      ReduceDtype logits_dtype, int32_t* const* rank_out_ids,
                                      float* const* rank_out_vals, void* const* streams,
                                      int32_t* host_out_ids = nullptr, float* host_out_vals = nullptr) {
    ctx.vocab_local_argmax_reduce(rank_logits, v_lo, v_hi, n_tokens, logits_dtype, rank_out_ids, rank_out_vals,
                                  streams, host_out_ids, host_out_vals);
}

inline void hc_reduce_scatter(P2pAllReduceContext& ctx, const void* const* ins, void* const* shard_outs,
                              int n_tokens, int hidden_dim, int hc_streams, ReduceDtype dtype,
                              void* const* streams) {
    ctx.hc_reduce_scatter(ins, shard_outs, n_tokens, hidden_dim, hc_streams, dtype, streams);
}

inline void hc_all_gather(P2pAllReduceContext& ctx, const void* const* shard_ins, void* const* full_outs,
                          int n_tokens, int hidden_dim, int hc_streams, ReduceDtype dtype, void* const* streams) {
    ctx.hc_all_gather(shard_ins, full_outs, n_tokens, hidden_dim, hc_streams, dtype, streams);
}

}  // namespace slender::kernels
