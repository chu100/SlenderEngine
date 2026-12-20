#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#if defined(SLENDER_HAS_P2P_PREFILL_POOL) && !defined(SLENDER_USE_HIP) && !defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
#define SLENDER_P2P_PREFILL_POOL_ENABLED 1
#else
#define SLENDER_P2P_PREFILL_POOL_ENABLED 0
#endif

namespace slender::core {
class PeerExperts;
class RemoteExperts;
}  // namespace slender::core

namespace slender::prefill {

/// Descriptor for one secondary GPU hosting resident expert blobs (`PeerExperts` or `RemoteExperts`).
struct P2pPeerSource {
    int device = -1;
    core::PeerExperts* peer = nullptr;
    core::RemoteExperts* remote = nullptr;
};

/// Expert execution mode dispatched on peer GPUs for a layer.
enum class P2pLayerMode {
    None = 0,
    Exl3Fused,        ///< Fused EXL3 Tensor-Core prefill (`exl3_prefill_experts`, FP16 `mixed_h` input -> FP32 `Dm`)
    GgufFusedNative,  ///< Fused native GGUF int8/TC prefill (`fused::experts_native`, int8 `Xq` input -> FP32 `Dm`)
};

/// Cumulative telemetry for `P2pPrefillPool` across a prompt run.
struct P2pPrefillStats {
    int64_t layers = 0;
    int64_t peer_experts = 0;
    int64_t p2p_blob_pulls = 0;
    int num_peers = 0;
};

/// Main-engine GPU-Direct P2P multi-GPU prefill pool (`sm_80+` CUDA, PLX/NVLink P2P).
///
/// Dispatches peer-resident routed experts directly on peer GPUs `1..K` in parallel with
/// primary GPU 0 using the exact same fused EXL3 Tensor-Core (`exl3_prefill_experts`) or
/// fused native GGUF (`fused::experts_native`) kernels, reduces exact FP32 per-token sums
/// across peers over PLX P2P (`cudaMemcpyPeerAsync`, zero CPU host-RAM bounce, zero FP16
/// truncation), and combines with GPU 0's local rows in strict FP32.
///
/// Runtime-gated strictly on `p2p_verified && !SLENDER_USE_HIP && !SLENDER_NO_P2P_PREFILL`.
/// Single-GPU CUDA, non-P2P hosts, HIP, and Metal remain 100% unchanged.
class P2pPrefillPool {
public:
    P2pPrefillPool();
    ~P2pPrefillPool();
    P2pPrefillPool(const P2pPrefillPool&) = delete;
    P2pPrefillPool& operator=(const P2pPrefillPool&) = delete;

    /// Returns true if P2P prefill is globally disabled by env (`SLENDER_NO_P2P_PREFILL`, `SLENDER_NO_P2P`, `SLENDER_PEER_NO_P2P`).
    static bool env_disabled();

    /// Initializes the P2P prefill pool for `primary_dev` and verified P2P peers in `sources`.
    /// Returns true if at least 1 P2P-verified peer was initialized cleanly; returns false (with `err`
    /// empty for normal decline, or non-empty on unexpected CUDA error) otherwise.
    bool init(int primary_dev,
              const std::vector<P2pPeerSource>& sources,
              int64_t n_layers,
              int64_t n_expert,
              int64_t max_T,
              int64_t K,
              int64_t n_embd,
              int64_t n_ff,
              std::string& err);

    void close();

    bool active() const noexcept;
    int num_peers() const noexcept;
    int64_t max_tokens() const noexcept;

    /// Refreshes per-(layer, expert) ownership tables from `primary_host_res` and live peer caches
    /// (safe across adaptive decode swaps between prompts). Uploads tiny ownership masks asynchronously.
    bool refresh_residency(const int32_t* primary_host_res,
                           int64_t n_layers,
                           int64_t n_expert,
                           void* primary_stream,
                           std::string& err);

    /// True if any P2P peer holds `(layer, expert)` as of the last `refresh_residency`.
    bool has_peer_expert(int64_t layer, int64_t expert) const noexcept;

    /// True if any P2P peer owns at least one expert in `layer`.
    bool layer_has_peer(int64_t layer) const noexcept;

    /// True if EVERY expert `[0, n_expert)` in `layer` is resident on primary GPU 0 or a P2P peer
    /// (zero host-streamed misses on `layer`).
    bool layer_all_gpu_resident(int64_t layer) const noexcept;

    /// Direct GPU-to-GPU P2P blob copy into primary's staging buffer (`dst_on_primary`) for non-fused
    /// fallback layers (replaces CPU host-RAM staging on P2P-verified peers). Returns true if `(layer, expert)`
    /// was found on a P2P peer and queued on `primary_copy_stream`.
    bool copy_blob_p2p(int64_t layer,
                       int64_t expert,
                       void* dst_on_primary,
                       size_t bytes,
                       void* primary_copy_stream);

    /// Launches parallel peer expert execution for `layer` over `T` tokens.
    ///   - `act_dev`: `m.mixed_h` (FP16 `[T][N]`) for `Exl3Fused`, or `m.Xq` (`fused::act_bytes(T, N)`) for `GgufFusedNative`.
    ///   - `ids_dev`: `[T * K]` int32 routed expert IDs on primary GPU.
    ///   - `w_dev`: `[T * K]` float32 routing weights on primary GPU.
    ///   - `primary_stream`: primary compute stream (`m.cs`) where `act_dev`, `ids_dev`, `w_dev` were produced.
    /// Non-blocking: records an event on `primary_stream` and queues all peer P2P copies, fused kernels,
    /// and strict-FP32 tree reduction asynchronously while GPU 0 computes its local experts.
    bool launch_layer(int64_t layer,
                      P2pLayerMode mode,
                      int64_t T,
                      const void* act_dev,
                      const int32_t* ids_dev,
                      const float* w_dev,
                      void* primary_stream,
                      std::string& err);

    /// Waits on `primary_stream` for peer FP32 partial sums to land in primary's receive buffer,
    /// then runs vectorized strict-FP32 combine of GPU 0 local `Dm` rows + peer FP32 partial sums +
    /// `shared * sigm(sg)` into `bo_dev` `[T][N]`.
    bool finish_and_combine(int64_t layer,
                            int64_t T,
                            const float* dm_dev,
                            const int32_t* ids_dev,
                            const int32_t* slot_dev,
                            const float* w_dev,
                            const float* shared_dev,
                            const float* sg_dev,
                            float* bo_dev,
                            void* primary_stream,
                            std::string& err);

    /// Synchronizes all peer streams (call at chunk end or before teardown).
    void sync_all();

    P2pPrefillStats stats() const noexcept;
    void reset_stats() noexcept;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

#if !SLENDER_P2P_PREFILL_POOL_ENABLED
inline P2pPrefillPool::P2pPrefillPool() = default;
inline P2pPrefillPool::~P2pPrefillPool() = default;
inline bool P2pPrefillPool::env_disabled() { return true; }
inline bool P2pPrefillPool::init(int, const std::vector<P2pPeerSource>&, int64_t, int64_t, int64_t, int64_t,
                                 int64_t, int64_t, std::string&) { return false; }
inline void P2pPrefillPool::close() {}
inline bool P2pPrefillPool::active() const noexcept { return false; }
inline int P2pPrefillPool::num_peers() const noexcept { return 0; }
inline int64_t P2pPrefillPool::max_tokens() const noexcept { return 0; }
inline bool P2pPrefillPool::refresh_residency(const int32_t*, int64_t, int64_t, void*, std::string&) { return true; }
inline bool P2pPrefillPool::has_peer_expert(int64_t, int64_t) const noexcept { return false; }
inline bool P2pPrefillPool::layer_has_peer(int64_t) const noexcept { return false; }
inline bool P2pPrefillPool::layer_all_gpu_resident(int64_t) const noexcept { return false; }
inline bool P2pPrefillPool::copy_blob_p2p(int64_t, int64_t, void*, size_t, void*) { return false; }
inline bool P2pPrefillPool::launch_layer(int64_t, P2pLayerMode, int64_t, const void*, const int32_t*,
                                         const float*, void*, std::string&) { return false; }
inline bool P2pPrefillPool::finish_and_combine(int64_t, int64_t, const float*, const int32_t*, const int32_t*,
                                               const float*, const float*, const float*, float*, void*,
                                               std::string&) { return false; }
inline void P2pPrefillPool::sync_all() {}
inline P2pPrefillStats P2pPrefillPool::stats() const noexcept { return {}; }
inline void P2pPrefillPool::reset_stats() noexcept {}
#endif

}  // namespace slender::prefill
