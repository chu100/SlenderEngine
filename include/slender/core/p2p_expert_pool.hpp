// include/slender/core/p2p_expert_pool.hpp - Multi-GPU Pillar MG15:
// Unified GPU-Direct PLX P2P Expert-Parallel Pool for --peer-device, --expert-cache-device1..3, and --prefill-gpu.
//
// When bidirectional CUDA P2P direct stores + system-scope release/acquire fences are verified between the
// primary GPU (GPU 0) and 1..3 peer GPUs:
//   - GPU 0's captured decode/verify graph dispatches routed (xm, compact peer plans) directly into each
//     peer GPU's VRAM over PLX P2P and signals each peer's VRAM go_flag (st.release.sys).
//   - Each peer GPU replays its own captured CUDA graph (launched once per window alongside GPU 0's graph),
//     computes its resident native GGUF or EXL3 (single- or multi-tier) experts with the EXACT same kernels
//     as GPU 0 (0-ULP bit-identical FP32 outputs), and pushes its output rows directly into GPU 0's VRAM
//     (parts_out in 100% all-resident mode, or d_p2p_out_ in partial-resident mode) + done_flag (st.release.sys).
//   - In 100% multi-GPU VRAM-resident mode (GPU 0 + Peers 1..K hold all experts): ZERO CPU doorbell, ZERO
//     host-RAM bounce, ZERO CPU thread involvement per layer!
//   - In partial-resident mode (CPU misses remain): peers still run over GPU-Direct PLX P2P with zero host
//     bounce for the peer GPUs, overlaid onto GPU 0's parts_out before FP32 combine.
//   - On HIP, Metal, gfx906, single-GPU, or non-P2P hosts: completely inert (zero overhead, zero behavior change).
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
#include <cuda_runtime.h>
#endif

namespace slender::core {

class Verifier;
class PeerExperts;
class RemoteExperts;

struct P2pPeerDesc {
    int device = -1;
    const PeerExperts* peer = nullptr;       // non-null for --peer-device
    const RemoteExperts* remote = nullptr;   // non-null for --expert-cache-device1..3
};

class P2pExpertPool {
public:
    static constexpr int kMaxPeers = 3;
    static constexpr int kMaxGroups = 2;
    static constexpr int kMaxCap = 256;

    P2pExpertPool() = default;
    ~P2pExpertPool();
    P2pExpertPool(const P2pExpertPool&) = delete;
    P2pExpertPool& operator=(const P2pExpertPool&) = delete;

    /// Probe bidirectional PLX/NVLink P2P between `primary_dev` and `peers` (1..3 peers), allocate VRAM
    /// staging & control slabs, and upload the `(layer, expert) -> (peer_idx, device_ptr)` residency table.
    /// Returns false with `why` when P2P is unavailable, disabled, or fails direct-store verification
    /// (caller cleanly falls back to the existing host-staged PeerExperts / RemoteExperts path).
    bool open(int primary_dev, const std::vector<P2pPeerDesc>& peers,
              const int32_t* primary_host_res,
              int64_t n_layers, int64_t n_expert, int64_t n_embd, int64_t n_ff, int64_t k,
              std::string& why);
    void close();

    /// Refresh peer residency table on GPU 0 (call between windows if adaptive swaps modified a peer).
    bool sync_peer_residency(const int32_t* primary_host_res, std::string& err);

    bool valid() const { return valid_; }
    bool p2p_verified() const { return p2p_verified_; }
    /// True when 100% of experts across [0, n_layers) x [0, n_expert) reside on GPU 0 or a P2P peer GPU.
    bool all_resident() const { return all_resident_; }
    int num_peers() const { return n_peers_; }
    int64_t total_gpu_resident() const { return total_gpu_resident_; }
    int64_t peer_resident() const { return peer_resident_; }
    const std::string& probe_summary() const { return probe_summary_; }
    float* partial_out_buf() const { return d_p2p_out_; }

    /// Emit GPU 0's per-layer P2P dispatch node into GPU 0's capture stream `cs`.
    /// When `build_gpu0_plan` is true (Mode 1: 100% multi-GPU VRAM resident), also builds GPU 0's local
    /// grouped plan in `gpu0_plan` (exact `resident_plan` binary layout).
    void emit_dispatch(int64_t layer, int grp, int n_tok, int k, int64_t n_embd,
                       const float* xm, const int32_t* ids,
                       const int32_t* gpu0_res, int n_expert,
                       const uint8_t* gpu0_cache_base, const unsigned long long* gpu0_slot_off, int64_t gpu0_blob,
                       int32_t* gpu0_plan, int64_t cap_plan, uint32_t* d_plan_err,
                       bool build_gpu0_plan, void* cs);

    /// Emit GPU 0's wait-for-peers node (Mode 1: peers already wrote directly into GPU 0's `parts_out`).
    void emit_wait_peers(int grp, void* cs);

    /// Emit GPU 0's wait-for-peers + local HBM overlay node (Mode 2: peers wrote into `d_p2p_out_`,
    /// overlaid onto GPU 0's `parts_out` after `copy_rows_from_mapped`).
    void emit_wait_and_overlay(int grp, int tb, int k, int64_t n_embd, float* parts_out, void* cs);

    /// Capture (and cache by `(T, G, dst_base)`) each peer GPU's CUDA graph matching GPU 0's window.
    bool capture_peer_graphs(int T, int G, const int tb[2], const int te[2],
                             int64_t lb, int64_t le, int64_t n_expert, int64_t n_embd, int64_t n_ff, int64_t k,
                             float* gpu0_dst_base, std::string& err);

    /// Async-launch every peer GPU's cached CUDA graph for window `(T, G, gpu0_dst_base)` right before
    /// GPU 0 launches its own verify graph.
    bool launch_peers(int T, int G, float* gpu0_dst_base, std::string& err);

    /// Release all spin-waits on GPU 0 and all peer GPUs (called from Verifier::release_gpu_waits on abort).
    void release_waits();

private:
    bool valid_ = false;
    bool p2p_verified_ = false;
    bool all_resident_ = false;
    int primary_dev_ = 0;
    int n_peers_ = 0;
    int64_t n_layers_ = 0, n_expert_ = 0, n_embd_ = 0, n_ff_ = 0, k_ = 0;
    int64_t total_gpu_resident_ = 0, peer_resident_ = 0;
    std::string probe_summary_;
    std::vector<P2pPeerDesc> peer_descs_;

    // GPU 0 buffers (device primary_dev_)
    int8_t* d_peer_owner_ = nullptr;        // [n_layers * n_expert] -> peer idx [0..n_peers-1] or -1
    uint64_t* d_peer_ptr_ = nullptr;        // [n_layers * n_expert] -> peer VRAM blob pointer
    uint32_t* d_done_flags_ = nullptr;      // [kMaxGroups * kMaxPeers * 32] (128-byte cacheline per flag)
    uint32_t* d_seq_0_ = nullptr;           // [kMaxGroups * 32] monotonic sequence per group slot
    uint32_t* d_abort_0_ = nullptr;         // [32] abort flag on GPU 0
    int32_t* d_peer_entries_ = nullptr;     // [kMaxGroups * (kMaxCap + 1)] Mode 2 entry list
    float* d_p2p_out_ = nullptr;            // [kMaxCap * n_embd] Mode 2 staging on GPU 0

#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
    struct PeerState {
        int dev = -1;
        cudaStream_t stream = nullptr;
        cudaStream_t cond_stream = nullptr;
        float* d_x[kMaxGroups] = {};
        void* d_meta[kMaxGroups] = {};      // P2pPeerMeta*
        uint32_t* d_go_flag[kMaxGroups] = {};
        uint32_t* d_seq[kMaxGroups] = {};
        uint32_t* d_abort = nullptr;
        float* d_out = nullptr;
        uint8_t* d_q8 = nullptr;
        float* d_scales = nullptr;
        void* d_scratch = nullptr;
        uint8_t* d_expert_tier = nullptr;
        void* d_mixed_bucket = nullptr;
        const float* d_sx = nullptr;
        const float* d_sh = nullptr;
        std::unordered_map<uint64_t, cudaGraphExec_t> execs;
    };
    PeerState peers_[kMaxPeers];
#endif
};

/// Attach (or detach with nullptr) a P2pExpertPool to a Verifier without altering verify.hpp.
void verify_set_p2p_pool(Verifier* v, P2pExpertPool* pool);
P2pExpertPool* verify_get_p2p_pool(const Verifier* v);

#if defined(SLENDER_USE_HIP) || defined(SLENDER_HIP_GFX906) || defined(SLENDER_GPU_METAL)
inline P2pExpertPool::~P2pExpertPool() {}
inline bool P2pExpertPool::open(int, const std::vector<P2pPeerDesc>&, const int32_t*,
                                int64_t, int64_t, int64_t, int64_t, int64_t, std::string& why) {
    why = "P2pExpertPool requires CUDA";
    return false;
}
inline void P2pExpertPool::close() {}
inline bool P2pExpertPool::sync_peer_residency(const int32_t*, std::string&) { return true; }
inline void P2pExpertPool::emit_dispatch(int64_t, int, int, int, int64_t, const float*, const int32_t*,
                                         const int32_t*, int, const uint8_t*, const unsigned long long*, int64_t,
                                         int32_t*, int64_t, uint32_t*, bool, void*) {}
inline void P2pExpertPool::emit_wait_peers(int, void*) {}
inline void P2pExpertPool::emit_wait_and_overlay(int, int, int, int64_t, float*, void*) {}
inline bool P2pExpertPool::capture_peer_graphs(int, int, const int[2], const int[2], int64_t, int64_t,
                                               int64_t, int64_t, int64_t, int64_t, float*, std::string&) { return false; }
inline bool P2pExpertPool::launch_peers(int, int, float*, std::string&) { return false; }
inline void P2pExpertPool::release_waits() {}
inline void verify_set_p2p_pool(Verifier*, P2pExpertPool*) {}
inline P2pExpertPool* verify_get_p2p_pool(const Verifier*) { return nullptr; }
#endif

}  // namespace slender::core
