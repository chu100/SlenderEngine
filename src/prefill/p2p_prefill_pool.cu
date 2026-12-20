// src/prefill/p2p_prefill_pool.cu - Main-engine GPU-Direct P2P multi-GPU prefill pool (MG16).
//
// Strict FP32 lossless reduction over verified PLX/NVLink P2P links (`cudaMemcpyPeerAsync`),
// zero CPU host-RAM bounce, zero host sync per layer, supporting both fused EXL3 Tensor-Core
// (`exl3_prefill_experts`) and fused native GGUF (`fused::experts_native`) expert execution
// across 1..3 peer GPUs (2..4 GPUs total) with full-duplex multi-slice pipelined binary-tree
// broadcast & reduction (`s_in`, `s_comp`, `s_out`).

#include "slender/prefill/p2p_prefill_pool.hpp"

#if SLENDER_P2P_PREFILL_POOL_ENABLED

#include "slender/core/p2p.hpp"
#include "slender/core/peer_experts.hpp"
#include "slender/core/remote_experts.hpp"
#include "slender/kernels/cpu/expert_layout.hpp"
#include "slender/kernels/exl3_kernels.hpp"
#include "slender/prefill/moe_fused.hpp"
#include "slender/prefill/moe_fused_iq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace slender::prefill {
namespace {

constexpr int kMaxP2pPeers = 3;          // up to 3 peers (+ 1 primary = 4 GPUs)
constexpr int kMaxSlices = 32;           // up to 32 token slices (handles T up to 32768 at 1024 tok/slice)
constexpr int64_t kTargetSliceT2Gpu = 2048;  // 2048*8/256 = 64 rows/expert (full 64-row TC tile, 2x compute/weight-read)
constexpr int64_t kTargetSliceT4Gpu = 1024;  // 4GPU peers hold ~17% experts each; 1024-tok slices halve 2-hop chain drain
constexpr size_t kPeerHeadroomBytes = 256ull << 20;  // keep >= 256 MiB free on every peer GPU

inline int64_t target_slice_for_peers(int n_peers) {
    static const int64_t env_slice = []() -> int64_t {
        const char* v = std::getenv("SLENDER_P2P_SLICE_T");
        if (v == nullptr || v[0] == '\0') return 0;
        const int64_t n = std::atoll(v);
        return n >= 128 ? n : 0;
    }();
    if (env_slice > 0) return env_slice;
    return (n_peers >= 3) ? kTargetSliceT4Gpu : kTargetSliceT2Gpu;
}

struct ScopedDev {
    int prev = 0;
    bool restore = false;
    explicit ScopedDev(int dev) {
        if (dev >= 0 && cudaGetDevice(&prev) == cudaSuccess && prev != dev) {
            cudaSetDevice(dev);
            restore = true;
        }
    }
    ~ScopedDev() {
        if (restore) cudaSetDevice(prev);
    }
};

inline bool ck(cudaError_t e, const char* what, int dev, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("p2p prefill (GPU ") + std::to_string(dev) + "): " + what + ": " + cudaGetErrorString(e);
    return false;
}

inline unsigned grid_for(int64_t n, unsigned threads = 256u) {
    if (n <= 0) return 0u;
    const uint64_t g = (static_cast<uint64_t>(n) + threads - 1u) / threads;
    return static_cast<unsigned>(g > 2147483647ull ? 2147483647ull : g);
}

// ============================================================================
// Zero-spill CUDA kernels (STACK:0 LOCAL:0 verified via cuobjdump)
// ============================================================================

__device__ __forceinline__ float p2p_sigm(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__global__ void k_p2p_filter_ids(
    const int32_t* __restrict__ ids_in,
    const int8_t* __restrict__ layer_mask,
    int32_t* __restrict__ ids_out,
    int64_t n_rows,
    int n_expert)
{
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_rows) return;
    const int32_t e = ids_in[i];
    ids_out[i] = (static_cast<unsigned>(e) < static_cast<unsigned>(n_expert) && layer_mask[e] != 0) ? e : -1;
}

template <int K_FIXED>
__global__ void k_p2p_reduce_peer_f32_vec4(
    const float4* __restrict__ dm4,
    const int32_t* __restrict__ ids_filt,
    const int32_t* __restrict__ slot,
    const float* __restrict__ w,
    float4* __restrict__ sum4,
    int64_t T,
    int n4,
    int k_dyn)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = T * static_cast<int64_t>(n4);
    if (idx >= total) return;
    const int64_t t = idx / n4;
    const int d4 = static_cast<int>(idx - t * n4);
    const int K = (K_FIXED > 0) ? K_FIXED : k_dyn;
    const int64_t base = t * static_cast<int64_t>(K);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
    for (int k = 0; k < (K_FIXED > 0 ? K_FIXED : k_dyn); ++k) {
        const int32_t e = ids_filt[base + k];
        if (e >= 0) {
            const int32_t r = slot[base + k];
            const float wk = w[base + k];
            const float4 v = __ldg(dm4 + static_cast<int64_t>(r) * n4 + d4);
            a0 = fmaf(wk, v.x, a0);
            a1 = fmaf(wk, v.y, a1);
            a2 = fmaf(wk, v.z, a2);
            a3 = fmaf(wk, v.w, a3);
        }
    }
    sum4[idx] = make_float4(a0, a1, a2, a3);
}

__global__ void k_p2p_reduce_peer_f32_scalar(
    const float* __restrict__ dm,
    const int32_t* __restrict__ ids_filt,
    const int32_t* __restrict__ slot,
    const float* __restrict__ w,
    float* __restrict__ sum,
    int64_t T,
    int N,
    int K)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = T * static_cast<int64_t>(N);
    if (idx >= total) return;
    const int64_t t = idx / N;
    const int d = static_cast<int>(idx - t * N);
    const int64_t base = t * static_cast<int64_t>(K);
    float a = 0.0f;
    for (int k = 0; k < K; ++k) {
        const int32_t e = ids_filt[base + k];
        if (e >= 0) {
            const int32_t r = slot[base + k];
            a = fmaf(w[base + k], __ldg(dm + static_cast<int64_t>(r) * N + d), a);
        }
    }
    sum[idx] = a;
}

__global__ void k_p2p_add_f32_vec4(
    float4* __restrict__ dst,
    const float4* __restrict__ src0,
    const float4* __restrict__ src1,
    int64_t n4)
{
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 v = dst[i];
    const float4 a = src0[i];
    v.x += a.x;
    v.y += a.y;
    v.z += a.z;
    v.w += a.w;
    if (src1 != nullptr) {
        const float4 b = src1[i];
        v.x += b.x;
        v.y += b.y;
        v.z += b.z;
        v.w += b.w;
    }
    dst[i] = v;
}

__global__ void k_p2p_add_f32_scalar(
    float* __restrict__ dst,
    const float* __restrict__ src0,
    const float* __restrict__ src1,
    int64_t n)
{
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = dst[i] + src0[i];
    if (src1 != nullptr) v += src1[i];
    dst[i] = v;
}

template <int K_FIXED>
__global__ void k_p2p_combine_f32_vec4(
    const float4* __restrict__ dm4,
    const int32_t* __restrict__ ids,
    const int32_t* __restrict__ slot,
    const float* __restrict__ w,
    const int8_t* __restrict__ local_mask,
    const float4* __restrict__ peer_sum4,
    const float4* __restrict__ shared4,
    const float* __restrict__ sg,
    float4* __restrict__ bo4,
    int64_t T,
    int n4,
    int n_expert,
    int k_dyn)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = T * static_cast<int64_t>(n4);
    if (idx >= total) return;
    const int64_t t = idx / n4;
    const int d4 = static_cast<int>(idx - t * n4);
    const int K = (K_FIXED > 0) ? K_FIXED : k_dyn;
    const int64_t base = t * static_cast<int64_t>(K);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
    for (int k = 0; k < (K_FIXED > 0 ? K_FIXED : k_dyn); ++k) {
        const int32_t e = ids[base + k];
        if (static_cast<unsigned>(e) < static_cast<unsigned>(n_expert) && local_mask[e] != 0) {
            const int32_t r = slot[base + k];
            const float wk = w[base + k];
            const float4 v = __ldg(dm4 + static_cast<int64_t>(r) * n4 + d4);
            a0 = fmaf(wk, v.x, a0);
            a1 = fmaf(wk, v.y, a1);
            a2 = fmaf(wk, v.z, a2);
            a3 = fmaf(wk, v.w, a3);
        }
    }
    const float4 ps = peer_sum4[idx];
    const float4 sh = shared4[idx];
    const float gate = p2p_sigm(sg[t]);
    bo4[idx] = make_float4(
        (a0 + ps.x) + sh.x * gate,
        (a1 + ps.y) + sh.y * gate,
        (a2 + ps.z) + sh.z * gate,
        (a3 + ps.w) + sh.w * gate);
}

__global__ void k_p2p_combine_f32_scalar(
    const float* __restrict__ dm,
    const int32_t* __restrict__ ids,
    const int32_t* __restrict__ slot,
    const float* __restrict__ w,
    const int8_t* __restrict__ local_mask,
    const float* __restrict__ peer_sum,
    const float* __restrict__ shared,
    const float* __restrict__ sg,
    float* __restrict__ bo,
    int64_t T,
    int N,
    int n_expert,
    int K)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = T * static_cast<int64_t>(N);
    if (idx >= total) return;
    const int64_t t = idx / N;
    const int d = static_cast<int>(idx - t * N);
    const int64_t base = t * static_cast<int64_t>(K);
    float a = 0.0f;
    for (int k = 0; k < K; ++k) {
        const int32_t e = ids[base + k];
        if (static_cast<unsigned>(e) < static_cast<unsigned>(n_expert) && local_mask[e] != 0) {
            const int32_t r = slot[base + k];
            a = fmaf(w[base + k], __ldg(dm + static_cast<int64_t>(r) * N + d), a);
        }
    }
    bo[idx] = (a + peer_sum[idx]) + shared[idx] * p2p_sigm(sg[t]);
}

inline void launch_reduce_peer_f32(
    const float* dm,
    const int32_t* ids_filt,
    const int32_t* slot,
    const float* w,
    float* sum,
    int64_t T,
    int64_t N,
    int64_t K,
    cudaStream_t s)
{
    if (T <= 0 || N <= 0) return;
    const bool aligned4 = (N % 4 == 0) &&
                          ((reinterpret_cast<uintptr_t>(dm) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(sum) & 15u) == 0u);
    if (aligned4) {
        const int n4 = static_cast<int>(N / 4);
        const unsigned nb = grid_for(T * static_cast<int64_t>(n4), 256u);
        if (K == 8) {
            k_p2p_reduce_peer_f32_vec4<8><<<nb, 256, 0, s>>>(
                reinterpret_cast<const float4*>(dm), ids_filt, slot, w,
                reinterpret_cast<float4*>(sum), T, n4, 8);
        } else if (K == 10) {
            k_p2p_reduce_peer_f32_vec4<10><<<nb, 256, 0, s>>>(
                reinterpret_cast<const float4*>(dm), ids_filt, slot, w,
                reinterpret_cast<float4*>(sum), T, n4, 10);
        } else {
            k_p2p_reduce_peer_f32_vec4<0><<<nb, 256, 0, s>>>(
                reinterpret_cast<const float4*>(dm), ids_filt, slot, w,
                reinterpret_cast<float4*>(sum), T, n4, static_cast<int>(K));
        }
    } else {
        const unsigned nb = grid_for(T * N, 256u);
        k_p2p_reduce_peer_f32_scalar<<<nb, 256, 0, s>>>(
            dm, ids_filt, slot, w, sum, T, static_cast<int>(N), static_cast<int>(K));
    }
}

inline void launch_add_f32(float* dst, const float* src0, const float* src1, int64_t n, cudaStream_t s) {
    if (n <= 0 || src0 == nullptr) return;
    const bool aligned4 = (n % 4 == 0) &&
                          ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(src0) & 15u) == 0u) &&
                          (src1 == nullptr || (reinterpret_cast<uintptr_t>(src1) & 15u) == 0u);
    if (aligned4) {
        const int64_t n4 = n / 4;
        k_p2p_add_f32_vec4<<<grid_for(n4, 256u), 256, 0, s>>>(
            reinterpret_cast<float4*>(dst),
            reinterpret_cast<const float4*>(src0),
            reinterpret_cast<const float4*>(src1), n4);
    } else {
        k_p2p_add_f32_scalar<<<grid_for(n, 256u), 256, 0, s>>>(dst, src0, src1, n);
    }
}

inline void launch_combine_f32(
    const float* dm,
    const int32_t* ids,
    const int32_t* slot,
    const float* w,
    const int8_t* local_mask,
    const float* peer_sum,
    const float* shared,
    const float* sg,
    float* bo,
    int64_t T,
    int64_t N,
    int64_t n_expert,
    int64_t K,
    cudaStream_t s)
{
    if (T <= 0 || N <= 0) return;
    const bool aligned4 = (N % 4 == 0) &&
                          ((reinterpret_cast<uintptr_t>(dm) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(peer_sum) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(shared) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(bo) & 15u) == 0u);
    if (aligned4) {
        const int n4 = static_cast<int>(N / 4);
        const unsigned nb = grid_for(T * static_cast<int64_t>(n4), 256u);
        if (K == 8) {
            k_p2p_combine_f32_vec4<8><<<nb, 256, 0, s>>>(
                reinterpret_cast<const float4*>(dm), ids, slot, w, local_mask,
                reinterpret_cast<const float4*>(peer_sum),
                reinterpret_cast<const float4*>(shared), sg,
                reinterpret_cast<float4*>(bo), T, n4, static_cast<int>(n_expert), 8);
        } else if (K == 10) {
            k_p2p_combine_f32_vec4<10><<<nb, 256, 0, s>>>(
                reinterpret_cast<const float4*>(dm), ids, slot, w, local_mask,
                reinterpret_cast<const float4*>(peer_sum),
                reinterpret_cast<const float4*>(shared), sg,
                reinterpret_cast<float4*>(bo), T, n4, static_cast<int>(n_expert), 10);
        } else {
            k_p2p_combine_f32_vec4<0><<<nb, 256, 0, s>>>(
                reinterpret_cast<const float4*>(dm), ids, slot, w, local_mask,
                reinterpret_cast<const float4*>(peer_sum),
                reinterpret_cast<const float4*>(shared), sg,
                reinterpret_cast<float4*>(bo), T, n4, static_cast<int>(n_expert), static_cast<int>(K));
        }
    } else {
        const unsigned nb = grid_for(T * N, 256u);
        k_p2p_combine_f32_scalar<<<nb, 256, 0, s>>>(
            dm, ids, slot, w, local_mask, peer_sum, shared, sg, bo,
            T, static_cast<int>(N), static_cast<int>(n_expert), static_cast<int>(K));
    }
}

const uint8_t* query_peer_slot(const P2pPeerSource& src, int64_t l, int64_t e) {
    if (src.peer != nullptr) return src.peer->slot_ptr(l, e);
    if (src.remote != nullptr) return src.remote->slot_ptr(l, e);
    return nullptr;
}

}  // namespace

struct P2pPrefillPool::Impl {
    struct PeerState {
        P2pPeerSource src;
        int dev = -1;
        cudaStream_t s_in = nullptr;           // full-duplex P2P broadcast ingress
        cudaStream_t s_comp = nullptr;         // fused Tensor-Core compute + FP32 per-token reduce
        cudaStream_t s_out = nullptr;          // tree-add + full-duplex P2P egress
        cudaEvent_t ev_act_in[kMaxSlices] = {};
        cudaEvent_t ev_comp_done[kMaxSlices] = {};
        cudaEvent_t ev_tx_done[kMaxSlices] = {};
        int64_t slice_cap_T = 0;               // max tokens per slice (d_dm/d_h hold slice_cap_T * K rows)

        int32_t* d_ids = nullptr;              // [max_T * K] (disjoint slices)
        float* d_w = nullptr;                  // [max_T * K] (disjoint slices)
        int32_t* d_ids_filt = nullptr;         // [slice_cap_T * K] (reused in-order on s_comp)
        int32_t* d_slot = nullptr;             // [slice_cap_T * K]
        int32_t* d_src = nullptr;              // [slice_cap_T * K]
        int8_t* d_owner_mask = nullptr;        // [n_layers * n_expert]
        void* d_grp = nullptr;                 // tile tables scratch for slice_cap_T * K
        void* d_act = nullptr;                 // [max_T] activations (disjoint slices)
        void* d_h = nullptr;                   // [slice_cap_T * K] intermediate H
        float* d_dm = nullptr;                 // [slice_cap_T * K * N] FP32
        float* d_sum = nullptr;                // [max_T * N] FP32 (disjoint slices)
        float* d_sum_rx = nullptr;             // [max_T * N] FP32 (receives child peer's d_sum in chain)

        std::vector<int8_t> h_owner_mask;      // [n_layers * n_expert]
        std::vector<const uint8_t*> slot_ptrs; // [n_layers * n_expert]
        std::vector<int32_t> layer_count;      // [n_layers]
        std::vector<void*> owned;
    };

    int primary_dev = -1;
    int64_t n_layers = 0;
    int64_t n_expert = 0;
    int64_t max_T = 0;
    int64_t K = 0;
    int64_t N = 0;
    int64_t FF = 0;
    bool is_active = false;

    std::vector<PeerState> peers;

    // Primary GPU resources
    cudaEvent_t ev_in = nullptr;
    cudaEvent_t ev_sum_consumed = nullptr;
    bool sum_consumed_live = false;
    int8_t* d_local_mask = nullptr;            // [n_layers * n_expert]
    float* d_peer_sum = nullptr;               // [max_T * N] FP32
    float* d_peer_sum_extra[kMaxP2pPeers] = {}; // non-mesh star fallback only

    // Host residency tables
    std::vector<int8_t> h_local_mask;          // [n_layers * n_expert] (1 = primary owns/streams, 0 = peer owns)
    std::vector<int8_t> h_owner_peer;          // [n_layers * n_expert] (-1 = none, 0..P-1 = peer idx)
    std::vector<uint8_t> h_layer_has_peer;     // [n_layers]
    std::vector<uint8_t> h_layer_all_res;      // [n_layers]

    // Per-layer in-flight state (for finish_and_combine)
    int last_root_peer = -1;
    int last_n_slices = 0;
    int last_direct_count = 0;
    int last_direct_peers[kMaxP2pPeers] = {};
    int64_t last_layer = -1;

    P2pPrefillStats st{};

    void release() {
        for (PeerState& P : peers) {
            if (P.dev < 0) continue;
            ScopedDev on(P.dev);
            if (P.s_in) cudaStreamSynchronize(P.s_in);
            if (P.s_comp) cudaStreamSynchronize(P.s_comp);
            if (P.s_out) cudaStreamSynchronize(P.s_out);
            for (void* ptr : P.owned) {
                if (ptr) cudaFree(ptr);
            }
            P.owned.clear();
            for (int s = 0; s < kMaxSlices; ++s) {
                if (P.ev_act_in[s]) cudaEventDestroy(P.ev_act_in[s]);
                if (P.ev_comp_done[s]) cudaEventDestroy(P.ev_comp_done[s]);
                if (P.ev_tx_done[s]) cudaEventDestroy(P.ev_tx_done[s]);
            }
            if (P.s_in) cudaStreamDestroy(P.s_in);
            if (P.s_comp) cudaStreamDestroy(P.s_comp);
            if (P.s_out) cudaStreamDestroy(P.s_out);
            P.dev = -1;
        }
        peers.clear();

        if (primary_dev >= 0) {
            ScopedDev on(primary_dev);
            if (ev_in) { cudaEventDestroy(ev_in); ev_in = nullptr; }
            if (ev_sum_consumed) { cudaEventDestroy(ev_sum_consumed); ev_sum_consumed = nullptr; }
            if (d_local_mask) { cudaFree(d_local_mask); d_local_mask = nullptr; }
            if (d_peer_sum) { cudaFree(d_peer_sum); d_peer_sum = nullptr; }
            for (int i = 0; i < kMaxP2pPeers; ++i) {
                if (d_peer_sum_extra[i]) { cudaFree(d_peer_sum_extra[i]); d_peer_sum_extra[i] = nullptr; }
            }
            primary_dev = -1;
        }
        sum_consumed_live = false;
        is_active = false;
        last_root_peer = -1;
        last_n_slices = 0;
        last_direct_count = 0;
        last_layer = -1;
    }

    ~Impl() { release(); }
};

P2pPrefillPool::P2pPrefillPool() = default;
P2pPrefillPool::~P2pPrefillPool() { close(); }

bool P2pPrefillPool::env_disabled() {
    auto flag_on = [](const char* name) {
        const char* v = std::getenv(name);
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    };
    return flag_on("SLENDER_NO_P2P_PREFILL") || flag_on("SLENDER_NO_P2P") || flag_on("SLENDER_PEER_NO_P2P");
}

void P2pPrefillPool::close() {
    if (impl_ != nullptr) {
        delete impl_;
        impl_ = nullptr;
    }
}

bool P2pPrefillPool::active() const noexcept {
    return impl_ != nullptr && impl_->is_active;
}

int P2pPrefillPool::num_peers() const noexcept {
    return impl_ != nullptr && impl_->is_active ? static_cast<int>(impl_->peers.size()) : 0;
}

int64_t P2pPrefillPool::max_tokens() const noexcept {
    return impl_ != nullptr ? impl_->max_T : 0;
}

P2pPrefillStats P2pPrefillPool::stats() const noexcept {
    return impl_ != nullptr ? impl_->st : P2pPrefillStats{};
}

void P2pPrefillPool::reset_stats() noexcept {
    if (impl_ != nullptr) {
        const int np = static_cast<int>(impl_->peers.size());
        impl_->st = P2pPrefillStats{};
        impl_->st.num_peers = np;
    }
}

bool P2pPrefillPool::init(int primary_dev,
                          const std::vector<P2pPeerSource>& sources,
                          int64_t n_layers,
                          int64_t n_expert,
                          int64_t max_T,
                          int64_t K,
                          int64_t n_embd,
                          int64_t n_ff,
                          std::string& err) {
    close();
    if (env_disabled()) return false;
    if (primary_dev < 0 || sources.empty() || n_layers <= 0 || n_expert <= 0 ||
        max_T <= 0 || K <= 0 || n_embd <= 0 || n_ff <= 0) {
        return false;
    }

    std::vector<int> probe_devs;
    probe_devs.push_back(primary_dev);
    for (const P2pPeerSource& s : sources) {
        if (s.device >= 0 && s.device != primary_dev &&
            std::find(probe_devs.begin(), probe_devs.end(), s.device) == probe_devs.end()) {
            probe_devs.push_back(s.device);
        }
    }
    if (probe_devs.size() < 2) return false;

    bool need_probe = false;
    for (size_t i = 0; i < probe_devs.size() && !need_probe; ++i) {
        for (size_t j = i + 1; j < probe_devs.size(); ++j) {
            if (!core::p2p_verified(probe_devs[i], probe_devs[j])) {
                need_probe = true;
                break;
            }
        }
    }
    if (need_probe) {
        (void) core::enable_p2p_matrix(probe_devs, /*probe_bw=*/false);
    }

    std::vector<P2pPeerSource> verified;
    for (const P2pPeerSource& s : sources) {
        if (s.device < 0 || s.device == primary_dev) continue;
        if (!core::p2p_verified(primary_dev, s.device)) continue;
        if (static_cast<int>(verified.size()) >= kMaxP2pPeers) break;
        verified.push_back(s);
    }
    if (verified.empty()) return false;

    auto* im = new Impl();
    im->primary_dev = primary_dev;
    im->n_layers = n_layers;
    im->n_expert = n_expert;
    im->max_T = max_T;
    im->K = K;
    im->N = n_embd;
    im->FF = n_ff;

    const size_t n_pairs = static_cast<size_t>(n_layers) * static_cast<size_t>(n_expert);
    const size_t max_rows = static_cast<size_t>(max_T) * static_cast<size_t>(K);
    const size_t sum_bytes = static_cast<size_t>(max_T) * static_cast<size_t>(n_embd) * sizeof(float);

    // Slice sizing: 2048 tok/slice on 2-3 GPU (full 64-row TC tile), 1024 tok/slice on 4 GPU (halves chain drain).
    const int64_t min_slice_T = std::max<int64_t>(1, (max_T + kMaxSlices - 1) / kMaxSlices);
    const int64_t want_slice_T = std::max<int64_t>(
        min_slice_T, std::min<int64_t>(max_T, target_slice_for_peers(static_cast<int>(verified.size()))));

    const size_t act_exl3_b = static_cast<size_t>(max_T) * static_cast<size_t>(n_embd) * sizeof(uint16_t);
#if defined(SLENDER_PREFILL_FUSED)
    const size_t act_fz_b = fused::act_bytes(max_T, n_embd);
    const size_t h_row_fz = fused::act_bytes(1, n_ff);
#else
    const size_t act_fz_b = 0;
    const size_t h_row_fz = 0;
#endif
    const size_t act_bytes = std::max<size_t>(act_exl3_b, act_fz_b);
    const size_t h_row_exl3 = static_cast<size_t>(n_ff) * sizeof(uint16_t);
    const size_t h_row_bytes = std::max<size_t>(h_row_exl3, h_row_fz);
    const size_t dm_row_bytes = static_cast<size_t>(n_embd) * sizeof(float);
    const size_t per_row_bytes = dm_row_bytes + h_row_bytes + 3u * sizeof(int32_t);

    // 1) Allocate primary GPU buffers (1x [max_T, N] FP32 sum + residency mask + 2 events).
    {
        ScopedDev on(primary_dev);
        size_t fb = 0, tb = 0;
        if (cudaMemGetInfo(&fb, &tb) != cudaSuccess || fb <= sum_bytes + (64ull << 20)) {
            (void) cudaGetLastError();
            delete im;
            return false;
        }
        bool ok =
            ck(cudaEventCreateWithFlags(&im->ev_in, cudaEventDisableTiming), "ev_in", primary_dev, err) &&
            ck(cudaEventCreateWithFlags(&im->ev_sum_consumed, cudaEventDisableTiming), "ev_sum_consumed", primary_dev, err) &&
            ck(cudaMalloc(reinterpret_cast<void**>(&im->d_local_mask), n_pairs), "d_local_mask", primary_dev, err) &&
            ck(cudaMalloc(reinterpret_cast<void**>(&im->d_peer_sum), sum_bytes), "d_peer_sum", primary_dev, err);
        if (!ok) {
            delete im;
            return false;
        }
    }

    // 2) Allocate each peer GPU's full-duplex pipelined buffers (keeping >= 256 MiB free headroom).
    im->peers.resize(verified.size());
    for (size_t pi = 0; pi < verified.size(); ++pi) {
        Impl::PeerState& P = im->peers[pi];
        P.src = verified[pi];
        P.dev = verified[pi].device;
        ScopedDev on(P.dev);

        size_t fb = 0, tb = 0;
        if (!ck(cudaMemGetInfo(&fb, &tb), "cudaMemGetInfo", P.dev, err)) {
            delete im;
            return false;
        }

        const bool want_rx = (pi + 1 < verified.size());
        const size_t fixed_bytes =
            max_rows * (sizeof(int32_t) + sizeof(float)) +
            n_pairs + act_bytes + sum_bytes + (want_rx ? sum_bytes : 0u) + (16ull << 20);
        if (fb <= kPeerHeadroomBytes + fixed_bytes + static_cast<size_t>(min_slice_T) * static_cast<size_t>(K) * per_row_bytes) {
            err.clear();
            delete im;
            return false;
        }
        const size_t avail_slice_bytes = fb - kPeerHeadroomBytes - fixed_bytes;
        const int64_t fit_T = static_cast<int64_t>(avail_slice_bytes / (static_cast<size_t>(K) * per_row_bytes));
        P.slice_cap_T = std::max<int64_t>(min_slice_T, std::min<int64_t>(want_slice_T, fit_T));
        const size_t slice_rows = static_cast<size_t>(P.slice_cap_T) * static_cast<size_t>(K);
#if defined(SLENDER_PREFILL_FUSED)
        const size_t grp_fz_b = fused::group_bytes(static_cast<int64_t>(slice_rows), static_cast<int>(n_expert));
#else
        const size_t grp_fz_b = 0;
#endif
        const size_t grp_exl3_b = slender::kernels::exl3_prefill_group_bytes(
            static_cast<int64_t>(slice_rows), static_cast<int>(n_expert));
        const size_t grp_bytes = (std::max<size_t>(grp_exl3_b, grp_fz_b) + 255u) & ~size_t(255u);

        bool ok =
            ck(cudaStreamCreateWithFlags(&P.s_in, cudaStreamNonBlocking), "s_in", P.dev, err) &&
            ck(cudaStreamCreateWithFlags(&P.s_comp, cudaStreamNonBlocking), "s_comp", P.dev, err) &&
            ck(cudaStreamCreateWithFlags(&P.s_out, cudaStreamNonBlocking), "s_out", P.dev, err);
        for (int s = 0; ok && s < kMaxSlices; ++s) {
            ok = ck(cudaEventCreateWithFlags(&P.ev_act_in[s], cudaEventDisableTiming), "ev_act_in", P.dev, err) &&
                 ck(cudaEventCreateWithFlags(&P.ev_comp_done[s], cudaEventDisableTiming), "ev_comp_done", P.dev, err) &&
                 ck(cudaEventCreateWithFlags(&P.ev_tx_done[s], cudaEventDisableTiming), "ev_tx_done", P.dev, err);
        }

        auto take = [&](size_t bytes, const char* what) -> void* {
            void* ptr = nullptr;
            if (!ok) return nullptr;
            if (!ck(cudaMalloc(&ptr, bytes), what, P.dev, err)) {
                ok = false;
                return nullptr;
            }
            P.owned.push_back(ptr);
            return ptr;
        };

        P.d_ids = static_cast<int32_t*>(take(max_rows * sizeof(int32_t), "d_ids"));
        P.d_w = static_cast<float*>(take(max_rows * sizeof(float), "d_w"));
        P.d_ids_filt = static_cast<int32_t*>(take(slice_rows * sizeof(int32_t), "d_ids_filt"));
        P.d_slot = static_cast<int32_t*>(take(slice_rows * sizeof(int32_t), "d_slot"));
        P.d_src = static_cast<int32_t*>(take(slice_rows * sizeof(int32_t), "d_src"));
        P.d_owner_mask = static_cast<int8_t*>(take(n_pairs, "d_owner_mask"));
        P.d_grp = take(grp_bytes, "d_grp");
        P.d_act = take(act_bytes, "d_act");
        P.d_h = take(slice_rows * h_row_bytes, "d_h");
        P.d_dm = static_cast<float*>(take(slice_rows * dm_row_bytes, "d_dm"));
        P.d_sum = static_cast<float*>(take(sum_bytes, "d_sum"));
        if (want_rx) {
            P.d_sum_rx = static_cast<float*>(take(sum_bytes, "d_sum_rx"));
        }
        if (!ok) {
            delete im;
            return false;
        }
        P.h_owner_mask.assign(n_pairs, 0);
        P.slot_ptrs.assign(n_pairs, nullptr);
        P.layer_count.assign(static_cast<size_t>(n_layers), 0);
    }

    im->h_local_mask.assign(n_pairs, 1);
    im->h_owner_peer.assign(n_pairs, -1);
    im->h_layer_has_peer.assign(static_cast<size_t>(n_layers), 0);
    im->h_layer_all_res.assign(static_cast<size_t>(n_layers), 0);
    im->is_active = true;
    im->st.num_peers = static_cast<int>(im->peers.size());
    impl_ = im;

    std::string peer_list;
    for (size_t pi = 0; pi < im->peers.size(); ++pi) {
        if (pi > 0) peer_list += ",";
        peer_list += std::to_string(im->peers[pi].dev);
    }
    std::fprintf(stderr,
                 "slenderengine prefill: P2pPrefillPool active (GPU %d + peer GPU%s [%s], "
                 "strict FP32 pipelined PLX P2P, max_T=%lld, slice_T=%lld, zero host-RAM staging)\n",
                 primary_dev, im->peers.size() > 1 ? "s" : "", peer_list.c_str(),
                 (long long) max_T, (long long) im->peers[0].slice_cap_T);
    return true;
}

bool P2pPrefillPool::refresh_residency(const int32_t* primary_host_res,
                                       int64_t n_layers,
                                       int64_t n_expert,
                                       void* primary_stream,
                                       std::string& err) {
    if (!active()) return true;
    Impl& im = *impl_;
    if (n_layers != im.n_layers || n_expert != im.n_expert) {
        err = "p2p prefill: residency geometry mismatch";
        return false;
    }

    const size_t n_pairs = static_cast<size_t>(n_layers) * static_cast<size_t>(n_expert);
    std::fill(im.h_local_mask.begin(), im.h_local_mask.end(), static_cast<int8_t>(1));
    std::fill(im.h_owner_peer.begin(), im.h_owner_peer.end(), static_cast<int8_t>(-1));
    std::fill(im.h_layer_has_peer.begin(), im.h_layer_has_peer.end(), static_cast<uint8_t>(0));
    std::fill(im.h_layer_all_res.begin(), im.h_layer_all_res.end(), static_cast<uint8_t>(0));

    for (auto& P : im.peers) {
        std::fill(P.h_owner_mask.begin(), P.h_owner_mask.end(), static_cast<int8_t>(0));
        std::fill(P.slot_ptrs.begin(), P.slot_ptrs.end(), nullptr);
        std::fill(P.layer_count.begin(), P.layer_count.end(), 0);
    }

    for (int64_t l = 0; l < n_layers; ++l) {
        bool all_res = true;
        bool any_peer = false;
        const size_t base = static_cast<size_t>(l) * static_cast<size_t>(n_expert);
        for (int64_t e = 0; e < n_expert; ++e) {
            const size_t idx = base + static_cast<size_t>(e);
            const bool on_primary = (primary_host_res != nullptr && primary_host_res[idx] >= 0);
            if (on_primary) {
                im.h_local_mask[idx] = 1;
                continue;
            }
            bool found_peer = false;
            for (size_t pi = 0; pi < im.peers.size(); ++pi) {
                const uint8_t* ptr = query_peer_slot(im.peers[pi].src, l, e);
                if (ptr != nullptr) {
                    im.h_local_mask[idx] = 0;
                    im.h_owner_peer[idx] = static_cast<int8_t>(pi);
                    im.peers[pi].h_owner_mask[idx] = 1;
                    im.peers[pi].slot_ptrs[idx] = ptr;
                    im.peers[pi].layer_count[static_cast<size_t>(l)]++;
                    found_peer = true;
                    any_peer = true;
                    break;
                }
            }
            if (!found_peer) {
                im.h_local_mask[idx] = 1;
                all_res = false;
            }
        }
        im.h_layer_has_peer[static_cast<size_t>(l)] = any_peer ? 1 : 0;
        im.h_layer_all_res[static_cast<size_t>(l)] = all_res ? 1 : 0;
    }

    {
        ScopedDev on(im.primary_dev);
        if (!ck(cudaMemcpyAsync(im.d_local_mask, im.h_local_mask.data(), n_pairs,
                                cudaMemcpyHostToDevice, static_cast<cudaStream_t>(primary_stream)),
                "upload local_mask", im.primary_dev, err)) {
            return false;
        }
    }
    for (auto& P : im.peers) {
        ScopedDev on(P.dev);
        if (!ck(cudaMemcpyAsync(P.d_owner_mask, P.h_owner_mask.data(), n_pairs,
                                cudaMemcpyHostToDevice, P.s_comp),
                "upload owner_mask", P.dev, err)) {
            return false;
        }
    }
    return true;
}

bool P2pPrefillPool::has_peer_expert(int64_t layer, int64_t expert) const noexcept {
    if (!active()) return false;
    const Impl& im = *impl_;
    if (layer < 0 || layer >= im.n_layers || expert < 0 || expert >= im.n_expert) return false;
    return im.h_owner_peer[static_cast<size_t>(layer) * static_cast<size_t>(im.n_expert) + static_cast<size_t>(expert)] >= 0;
}

bool P2pPrefillPool::layer_has_peer(int64_t layer) const noexcept {
    if (!active()) return false;
    const Impl& im = *impl_;
    if (layer < 0 || layer >= im.n_layers) return false;
    return im.h_layer_has_peer[static_cast<size_t>(layer)] != 0;
}

bool P2pPrefillPool::layer_all_gpu_resident(int64_t layer) const noexcept {
    if (!active()) return false;
    const Impl& im = *impl_;
    if (layer < 0 || layer >= im.n_layers) return false;
    return im.h_layer_all_res[static_cast<size_t>(layer)] != 0;
}

bool P2pPrefillPool::copy_blob_p2p(int64_t layer,
                                   int64_t expert,
                                   void* dst_on_primary,
                                   size_t bytes,
                                   void* primary_copy_stream) {
    if (!active() || dst_on_primary == nullptr || bytes == 0) return false;
    Impl& im = *impl_;
    if (layer < 0 || layer >= im.n_layers || expert < 0 || expert >= im.n_expert) return false;
    const size_t idx = static_cast<size_t>(layer) * static_cast<size_t>(im.n_expert) + static_cast<size_t>(expert);
    const int8_t pi = im.h_owner_peer[idx];
    if (pi < 0 || static_cast<size_t>(pi) >= im.peers.size()) return false;
    const uint8_t* src_ptr = im.peers[static_cast<size_t>(pi)].slot_ptrs[idx];
    if (src_ptr == nullptr) return false;
    const cudaError_t e = cudaMemcpyPeerAsync(
        dst_on_primary, im.primary_dev,
        src_ptr, im.peers[static_cast<size_t>(pi)].dev,
        bytes, static_cast<cudaStream_t>(primary_copy_stream));
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    ++im.st.p2p_blob_pulls;
    return true;
}

bool P2pPrefillPool::launch_layer(int64_t layer,
                                  P2pLayerMode mode,
                                  int64_t T,
                                  const void* act_dev,
                                  const int32_t* ids_dev,
                                  const float* w_dev,
                                  void* primary_stream,
                                  std::string& err) {
    if (!active() || mode == P2pLayerMode::None || T <= 0 || T > impl_->max_T) return false;
    Impl& im = *impl_;
    if (layer < 0 || layer >= im.n_layers || !im.h_layer_has_peer[static_cast<size_t>(layer)]) return false;
    if (act_dev == nullptr || ids_dev == nullptr || w_dev == nullptr) return false;

    const auto& lay = slender::kernels::cpu::expert_layout();
    size_t act_row_stride = 0;
    if (mode == P2pLayerMode::Exl3Fused) {
        act_row_stride = static_cast<size_t>(im.N) * sizeof(uint16_t);
    } else if (mode == P2pLayerMode::GgufFusedNative) {
#if defined(SLENDER_PREFILL_FUSED)
        act_row_stride = fused::act_bytes(1, im.N);
#else
        return false;
#endif
    } else {
        return false;
    }

    int act_peers[kMaxP2pPeers];
    int n_act = 0;
    int64_t total_peer_exp = 0;
    int64_t min_cap_T = T;
    for (size_t pi = 0; pi < im.peers.size(); ++pi) {
        const int32_t cnt = im.peers[pi].layer_count[static_cast<size_t>(layer)];
        if (cnt > 0) {
            act_peers[n_act++] = static_cast<int>(pi);
            total_peer_exp += cnt;
            min_cap_T = std::min<int64_t>(min_cap_T, im.peers[pi].slice_cap_T);
        }
    }
    if (n_act == 0) return false;

    // Partition [0, T) into S slices for full-duplex binary-tree pipeline overlap.
    const int64_t t_slice = std::max<int64_t>(1, std::min<int64_t>(min_cap_T, target_slice_for_peers(n_act)));
    int n_slices = static_cast<int>((T + t_slice - 1) / t_slice);
    if (n_slices > kMaxSlices) {
        n_slices = kMaxSlices;
    }
    const int64_t slice_step = (T + n_slices - 1) / n_slices;
    int64_t s_t0[kMaxSlices], s_tc[kMaxSlices];
    int real_slices = 0;
    for (int s = 0; s < n_slices; ++s) {
        const int64_t t0 = static_cast<int64_t>(s) * slice_step;
        if (t0 >= T) break;
        s_t0[real_slices] = t0;
        s_tc[real_slices] = std::min<int64_t>(slice_step, T - t0);
        ++real_slices;
    }
    n_slices = real_slices;

    // Record input-ready event on primary stream.
    {
        ScopedDev on(im.primary_dev);
        if (!ck(cudaEventRecord(im.ev_in, static_cast<cudaStream_t>(primary_stream)),
                "record ev_in", im.primary_dev, err)) {
            return false;
        }
    }

    const size_t layer_base = static_cast<size_t>(layer) * static_cast<size_t>(im.n_expert);

    // 1) Broadcast slices [0..n_slices-1] via binary tree on `s_in`:
    //    - p0 pulls from primary (intra-PIX on 2x2 PLX switches)
    //    - p1 pulls from primary
    //    - p2 (4-GPU) pulls from p0 when p2p_verified(p0, p2) -> avoids 3rd egress copy from primary
    //      and keeps p2's egress link completely dedicated to reduction chain p2 -> p1!
    const bool p2_from_p0 = (n_act == 3) &&
                            core::p2p_verified(im.peers[static_cast<size_t>(act_peers[0])].dev,
                                               im.peers[static_cast<size_t>(act_peers[2])].dev);
    for (int a = 0; a < n_act; ++a) {
        const int pi = act_peers[a];
        Impl::PeerState& P = im.peers[static_cast<size_t>(pi)];
        ScopedDev on(P.dev);
        const bool from_p0 = (a == 2 && p2_from_p0);
        if (!from_p0) {
            if (!ck(cudaStreamWaitEvent(P.s_in, im.ev_in, 0), "s_in wait ev_in", P.dev, err)) return false;
        }
        const int src_dev = from_p0 ? im.peers[static_cast<size_t>(act_peers[0])].dev : im.primary_dev;
        const uint8_t* src_act_base = from_p0
                                          ? static_cast<const uint8_t*>(im.peers[static_cast<size_t>(act_peers[0])].d_act)
                                          : static_cast<const uint8_t*>(act_dev);
        const int32_t* src_ids_base = from_p0 ? im.peers[static_cast<size_t>(act_peers[0])].d_ids : ids_dev;
        const float* src_w_base = from_p0 ? im.peers[static_cast<size_t>(act_peers[0])].d_w : w_dev;

        for (int s = 0; s < n_slices; ++s) {
            if (from_p0) {
                if (!ck(cudaStreamWaitEvent(P.s_in, im.peers[static_cast<size_t>(act_peers[0])].ev_act_in[s], 0),
                        "p2 wait p0 ev_act_in", P.dev, err)) {
                    return false;
                }
            }
            const int64_t t0 = s_t0[s], tc = s_tc[s];
            const size_t nr = static_cast<size_t>(tc) * static_cast<size_t>(im.K);
            const size_t act_off = static_cast<size_t>(t0) * act_row_stride;
            const size_t act_sz = static_cast<size_t>(tc) * act_row_stride;
            if (!ck(cudaMemcpyPeerAsync(static_cast<uint8_t*>(P.d_act) + act_off, P.dev,
                                        src_act_base + act_off, src_dev, act_sz, P.s_in),
                    "p2p copy act slice", P.dev, err) ||
                !ck(cudaMemcpyPeerAsync(P.d_ids + t0 * im.K, P.dev,
                                        src_ids_base + t0 * im.K, src_dev, nr * sizeof(int32_t), P.s_in),
                    "p2p copy ids slice", P.dev, err) ||
                !ck(cudaMemcpyPeerAsync(P.d_w + t0 * im.K, P.dev,
                                        src_w_base + t0 * im.K, src_dev, nr * sizeof(float), P.s_in),
                    "p2p copy w slice", P.dev, err) ||
                !ck(cudaEventRecord(P.ev_act_in[s], P.s_in), "record ev_act_in", P.dev, err)) {
                return false;
            }
        }
    }

    // 2) Compute slices [0..n_slices-1] back-to-back on every peer's `s_comp` (100% overlapped with `s_in` and `s_out`).
    for (int a = 0; a < n_act; ++a) {
        const int pi = act_peers[a];
        Impl::PeerState& P = im.peers[static_cast<size_t>(pi)];
        ScopedDev on(P.dev);
        const cudaStream_t ps = P.s_comp;
        const int8_t* layer_mask_dev = P.d_owner_mask + layer_base;

        for (int s = 0; s < n_slices; ++s) {
            if (!ck(cudaStreamWaitEvent(ps, P.ev_act_in[s], 0), "s_comp wait ev_act_in", P.dev, err)) return false;

            const int64_t t0 = s_t0[s], tc = s_tc[s];
            const int64_t nr = tc * im.K;
            const int32_t* ids_in = P.d_ids + t0 * im.K;
            const float* w_in = P.d_w + t0 * im.K;
            const uint8_t* act_in = static_cast<const uint8_t*>(P.d_act) + static_cast<size_t>(t0) * act_row_stride;
            float* sum_out = P.d_sum + t0 * im.N;

            k_p2p_filter_ids<<<grid_for(nr, 256u), 256, 0, ps>>>(
                ids_in, layer_mask_dev, P.d_ids_filt, nr, static_cast<int>(im.n_expert));

            if (mode == P2pLayerMode::Exl3Fused) {
                slender::kernels::exl3_prefill_group(
                    P.d_ids_filt, nr, static_cast<int>(im.K), static_cast<int>(im.n_expert),
                    P.d_grp, P.d_slot, P.d_src, ps);

                for (int e0 = 0; e0 < static_cast<int>(im.n_expert); e0 += slender::kernels::kExl3PrefillMaxBatch) {
                    const int e1 = std::min<int>(static_cast<int>(im.n_expert), e0 + slender::kernels::kExl3PrefillMaxBatch);
                    slender::kernels::Exl3PrefillBatch eb;
                    eb.e0 = e0;
                    eb.e1 = e1;
                    eb.keep_unrotated_h = false;
                    bool any_e = false;
                    for (int e = e0; e < e1; ++e) {
                        const uint8_t* bp = P.slot_ptrs[layer_base + static_cast<size_t>(e)];
                        eb.blob[e - e0] = bp;
                        any_e = any_e || (bp != nullptr);
                    }
                    if (any_e) {
                        slender::kernels::exl3_prefill_experts(
                            eb, static_cast<int>(im.n_expert), nr, im.N, im.FF, 0,
                            P.d_grp, reinterpret_cast<const uint16_t*>(act_in), P.d_src,
                            reinterpret_cast<uint16_t*>(P.d_h), P.d_dm, ps);
                    }
                }
            } else {
#if defined(SLENDER_PREFILL_FUSED)
                fused::group(P.d_ids_filt, nr, static_cast<int>(im.K), static_cast<int>(im.n_expert),
                             P.d_grp, P.d_slot, P.d_src, ps);

                for (int e0 = 0; e0 < static_cast<int>(im.n_expert); e0 += fused::kMaxBatch) {
                    const int e1 = std::min<int>(static_cast<int>(im.n_expert), e0 + fused::kMaxBatch);
                    if (lay.has_cold(layer)) {
                        const int nt = lay.num_tiers(layer);
                        for (int ti = 0; ti < nt; ++ti) {
                            const auto& tf = lay.tier_format(layer, ti);
                            const fused::NativeGeom ng{tf.gu_type, tf.d_type, tf.gu_row, tf.d_row,
                                                       tf.up_off, tf.down_off, static_cast<int>(im.N), static_cast<int>(im.FF)};
                            fused::Batch bt;
                            bt.e0 = e0;
                            bt.e1 = e1;
                            bool any_t = false;
                            for (int e = e0; e < e1; ++e) {
                                const uint8_t* bp = (static_cast<int>(lay.expert_tier(layer, e)) == ti)
                                                        ? P.slot_ptrs[layer_base + static_cast<size_t>(e)]
                                                        : nullptr;
                                bt.blob[e - e0] = bp;
                                any_t = any_t || (bp != nullptr);
                            }
                            if (any_t) {
                                fused::experts_native(bt, ng, static_cast<int>(im.n_expert), nr,
                                                      P.d_grp, act_in, P.d_src, P.d_h, P.d_dm, ps);
                            }
                        }
                    } else {
                        const auto& f = lay.fmt[static_cast<size_t>(layer)];
                        const fused::NativeGeom ng{f.gu_type, f.d_type, f.gu_row, f.d_row,
                                                   f.up_off, f.down_off, static_cast<int>(im.N), static_cast<int>(im.FF)};
                        fused::Batch bt;
                        bt.e0 = e0;
                        bt.e1 = e1;
                        bool any_e = false;
                        for (int e = e0; e < e1; ++e) {
                            const uint8_t* bp = P.slot_ptrs[layer_base + static_cast<size_t>(e)];
                            bt.blob[e - e0] = bp;
                            any_e = any_e || (bp != nullptr);
                        }
                        if (any_e) {
                            fused::experts_native(bt, ng, static_cast<int>(im.n_expert), nr,
                                                  P.d_grp, act_in, P.d_src, P.d_h, P.d_dm, ps);
                        }
                    }
                }
#endif
            }

            launch_reduce_peer_f32(P.d_dm, P.d_ids_filt, P.d_slot, w_in, sum_out, tc, im.N, im.K, ps);
            if (!ck(cudaEventRecord(P.ev_comp_done[s], ps), "record ev_comp_done", P.dev, err)) return false;
        }
        if (!ck(cudaGetLastError(), "peer compute+reduce", P.dev, err)) return false;
    }

    // 3) Strict-FP32 pipelined chain reduction on `s_out`:
    //    p_{n_act-1} -> ... -> p_1 -> p_0 -> primary (zero link contention: 1 sender & 1 receiver per PLX link!).
    bool chain_ok = true;
    for (int a = 1; a < n_act; ++a) {
        const Impl::PeerState& C = im.peers[static_cast<size_t>(act_peers[a])];
        const Impl::PeerState& Par = im.peers[static_cast<size_t>(act_peers[a - 1])];
        if (!core::p2p_verified(C.dev, Par.dev) || Par.d_sum_rx == nullptr) {
            chain_ok = false;
            break;
        }
    }

    im.last_layer = layer;
    im.last_n_slices = n_slices;
    im.last_root_peer = act_peers[0];
    im.last_direct_count = 0;

    if (chain_ok) {
        for (int a = n_act - 1; a >= 0; --a) {
            Impl::PeerState& P = im.peers[static_cast<size_t>(act_peers[a])];
            ScopedDev on(P.dev);
            for (int s = 0; s < n_slices; ++s) {
                const int64_t t0 = s_t0[s], tc = s_tc[s];
                const size_t slice_sum_bytes = static_cast<size_t>(tc) * static_cast<size_t>(im.N) * sizeof(float);

                if (!ck(cudaStreamWaitEvent(P.s_out, P.ev_comp_done[s], 0), "s_out wait ev_comp_done", P.dev, err)) {
                    return false;
                }
                if (a + 1 < n_act) {
                    const Impl::PeerState& C = im.peers[static_cast<size_t>(act_peers[a + 1])];
                    if (!ck(cudaStreamWaitEvent(P.s_out, C.ev_tx_done[s], 0), "s_out wait child ev_tx_done", P.dev, err)) {
                        return false;
                    }
                    launch_add_f32(P.d_sum + t0 * im.N, P.d_sum_rx + t0 * im.N, nullptr, tc * im.N, P.s_out);
                }
                if (a > 0) {
                    Impl::PeerState& Par = im.peers[static_cast<size_t>(act_peers[a - 1])];
                    if (!ck(cudaMemcpyPeerAsync(Par.d_sum_rx + t0 * im.N, Par.dev,
                                                P.d_sum + t0 * im.N, P.dev, slice_sum_bytes, P.s_out),
                            "p2p chain sum->parent", P.dev, err)) {
                        return false;
                    }
                } else {
                    if (s == 0 && im.sum_consumed_live) {
                        if (!ck(cudaStreamWaitEvent(P.s_out, im.ev_sum_consumed, 0),
                                "root s_out wait ev_sum_consumed", P.dev, err)) {
                            return false;
                        }
                    }
                    if (!ck(cudaMemcpyPeerAsync(im.d_peer_sum + t0 * im.N, im.primary_dev,
                                                P.d_sum + t0 * im.N, P.dev, slice_sum_bytes, P.s_out),
                            "p2p root sum->primary", P.dev, err)) {
                        return false;
                    }
                }
                if (!ck(cudaEventRecord(P.ev_tx_done[s], P.s_out), "record ev_tx_done", P.dev, err)) return false;
            }
            if (!ck(cudaGetLastError(), "peer s_out chain", P.dev, err)) return false;
        }
    } else {
        // Non-mesh star fallback: each peer pushes directly to primary's receive buffer.
        for (int a = 0; a < n_act; ++a) {
            const int pi = act_peers[a];
            Impl::PeerState& P = im.peers[static_cast<size_t>(pi)];
            float* dst_base = (a == 0) ? im.d_peer_sum : im.d_peer_sum_extra[pi];
            if (a > 0 && dst_base == nullptr) {
                ScopedDev on0(im.primary_dev);
                if (!ck(cudaMalloc(reinterpret_cast<void**>(&im.d_peer_sum_extra[pi]),
                                   static_cast<size_t>(im.max_T) * static_cast<size_t>(im.N) * sizeof(float)),
                        "lazy d_peer_sum_extra", im.primary_dev, err)) {
                    return false;
                }
                dst_base = im.d_peer_sum_extra[pi];
            }
            ScopedDev on(P.dev);
            if (im.sum_consumed_live) {
                if (!ck(cudaStreamWaitEvent(P.s_out, im.ev_sum_consumed, 0), "star wait ev_sum_consumed", P.dev, err)) {
                    return false;
                }
            }
            for (int s = 0; s < n_slices; ++s) {
                const int64_t t0 = s_t0[s], tc = s_tc[s];
                const size_t slice_sum_bytes = static_cast<size_t>(tc) * static_cast<size_t>(im.N) * sizeof(float);
                if (!ck(cudaStreamWaitEvent(P.s_out, P.ev_comp_done[s], 0), "star wait ev_comp_done", P.dev, err) ||
                    !ck(cudaMemcpyPeerAsync(dst_base + t0 * im.N, im.primary_dev,
                                            P.d_sum + t0 * im.N, P.dev, slice_sum_bytes, P.s_out),
                        "star p2p sum->primary", P.dev, err) ||
                    !ck(cudaEventRecord(P.ev_tx_done[s], P.s_out), "star record ev_tx_done", P.dev, err)) {
                    return false;
                }
            }
            if (a > 0) im.last_direct_peers[im.last_direct_count++] = pi;
        }
    }

    ++im.st.layers;
    im.st.peer_experts += total_peer_exp;
    return true;
}

bool P2pPrefillPool::finish_and_combine(int64_t layer,
                                        int64_t T,
                                        const float* dm_dev,
                                        const int32_t* ids_dev,
                                        const int32_t* slot_dev,
                                        const float* w_dev,
                                        const float* shared_dev,
                                        const float* sg_dev,
                                        float* bo_dev,
                                        void* primary_stream,
                                        std::string& err) {
    if (!active() || impl_->last_root_peer < 0 || impl_->last_layer != layer || impl_->last_n_slices <= 0) {
        err = "p2p prefill: finish_and_combine called without matching launch_layer";
        return false;
    }
    Impl& im = *impl_;
    ScopedDev on(im.primary_dev);
    const cudaStream_t cs = static_cast<cudaStream_t>(primary_stream);
    const int last_s = im.last_n_slices - 1;

    if (!ck(cudaStreamWaitEvent(cs, im.peers[static_cast<size_t>(im.last_root_peer)].ev_tx_done[last_s], 0),
            "wait root ev_tx_done", im.primary_dev, err)) {
        return false;
    }

    if (im.last_direct_count > 0) {
        for (int i = 0; i < im.last_direct_count; ++i) {
            const int pi = im.last_direct_peers[i];
            if (!ck(cudaStreamWaitEvent(cs, im.peers[static_cast<size_t>(pi)].ev_tx_done[last_s], 0),
                    "wait direct ev_tx_done", im.primary_dev, err)) {
                return false;
            }
        }
        const float* s0 = im.d_peer_sum_extra[im.last_direct_peers[0]];
        const float* s1 = im.last_direct_count > 1 ? im.d_peer_sum_extra[im.last_direct_peers[1]] : nullptr;
        launch_add_f32(im.d_peer_sum, s0, s1, T * im.N, cs);
        if (im.last_direct_count > 2) {
            launch_add_f32(im.d_peer_sum, im.d_peer_sum_extra[im.last_direct_peers[2]], nullptr, T * im.N, cs);
        }
    }

    const int8_t* local_mask_l = im.d_local_mask + static_cast<size_t>(layer) * static_cast<size_t>(im.n_expert);
    launch_combine_f32(dm_dev, ids_dev, slot_dev, w_dev, local_mask_l, im.d_peer_sum,
                       shared_dev, sg_dev, bo_dev, T, im.N, im.n_expert, im.K, cs);
    if (!ck(cudaGetLastError(), "p2p combine", im.primary_dev, err)) return false;

    if (!ck(cudaEventRecord(im.ev_sum_consumed, cs), "record ev_sum_consumed", im.primary_dev, err)) {
        return false;
    }
    im.sum_consumed_live = true;
    im.last_root_peer = -1;
    im.last_n_slices = 0;
    im.last_direct_count = 0;
    im.last_layer = -1;
    return true;
}

void P2pPrefillPool::sync_all() {
    if (!active()) return;
    Impl& im = *impl_;
    for (auto& P : im.peers) {
        if (P.dev < 0) continue;
        ScopedDev on(P.dev);
        if (P.s_in) (void) cudaStreamSynchronize(P.s_in);
        if (P.s_comp) (void) cudaStreamSynchronize(P.s_comp);
        if (P.s_out) (void) cudaStreamSynchronize(P.s_out);
    }
}

}  // namespace slender::prefill

#endif  // SLENDER_P2P_PREFILL_POOL_ENABLED
