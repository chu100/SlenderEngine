// src/core/p2p_expert_pool.cu - Multi-GPU Pillar MG15:
// Unified GPU-Direct PLX P2P Expert-Parallel Pool (zero host bounce, strict 0-ULP FP32 parity).
#include "slender/core/p2p_expert_pool.hpp"

#include "slender/core/peer_experts.hpp"
#include "slender/core/remote_experts.hpp"
#include "slender/kernels/cpu/expert_layout.hpp"
#include "slender/kernels/cpu/hadamard.hpp"
#include "slender/kernels/exl3_kernels.hpp"
#include "slender/kernels/iq_kernels.hpp"
#include "slender/kernels/quantize_act.hpp"
#include "slender/kernels/s2_expert_grouped.hpp"
#include "slender/kernels/window_limits.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace slender::core {

namespace {

bool env_eq(const char* name, const char* val) {
    const char* s = std::getenv(name);
    return s != nullptr && std::strcmp(s, val) == 0;
}

struct OnDev {
    int prev = 0;
    bool ok = false;
    explicit OnDev(int dev) {
        if (cudaGetDevice(&prev) == cudaSuccess) {
            ok = (prev == dev) || (cudaSetDevice(dev) == cudaSuccess);
        } else {
            cudaGetLastError();
        }
    }
    ~OnDev() {
        int cur = 0;
        if (cudaGetDevice(&cur) == cudaSuccess && cur != prev) {
            if (cudaSetDevice(prev) != cudaSuccess) cudaGetLastError();
        }
    }
};

// System-scope P2P acquire/release primitives (matching split_cuda_peer.cu on sm_70..sm_120).
__device__ __forceinline__ uint32_t ld_sys_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    return *(const volatile uint32_t*) p;
#endif
}

__device__ __forceinline__ void st_sys_u32(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    *(volatile uint32_t*) p = v;
#endif
}

// ---------------------------------------------------------------------------
// Self-contained PLX / NVLink bidirectional P2P direct-store + ping-pong probe
// (Zero dependency on src/split/, works under SLENDER_BUILD_SPLIT=ON and OFF.)
// ---------------------------------------------------------------------------
__global__ void k_p2p_probe_fill(uint32_t* p, size_t n, uint32_t seed) {
    for (size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x; e < n; e += (size_t) gridDim.x * blockDim.x) {
        p[e] = seed ^ (uint32_t) (e * 2654435761u);
    }
    __threadfence_system();
}

__global__ void k_p2p_probe_cmp(const uint32_t* p, size_t n, uint32_t seed, uint32_t* bad) {
    uint32_t b = 0;
    for (size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x; e < n; e += (size_t) gridDim.x * blockDim.x) {
        const uint32_t got = __ldcv(p + e);
        b += (got != (seed ^ (uint32_t) (e * 2654435761u))) ? 1u : 0u;
    }
    if (b) atomicAdd(bad, b);
}

__global__ void k_p2p_probe_ping(uint32_t* mine, uint32_t* theirs, int trips, int first,
                                 long long limit_cycles, uint32_t* ok) {
    if (threadIdx.x != 0) return;
    for (int i = 1; i <= trips; ++i) {
        if (first) {
            __threadfence_system();
            st_sys_u32(theirs, (uint32_t) i);
            __threadfence_system();
        }
        const long long t0 = clock64();
        while (ld_sys_u32(mine) < (uint32_t) i) {
            if (clock64() - t0 > limit_cycles) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            __nanosleep(32);
#endif
        }
        if (!first) {
            __threadfence_system();
            st_sys_u32(theirs, (uint32_t) i);
            __threadfence_system();
        }
    }
    *ok = 1u;
}

long long one_second_cycles(int dev) {
    int khz = 0;
    if (cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, dev) != cudaSuccess || khz <= 0) {
        cudaGetLastError();
        return 2000000000LL;
    }
    return (long long) khz * 1000LL;
}

bool p2p_enable_and_probe(int primary_dev, const std::vector<int>& peer_devs, std::string& summary, std::string& why) {
    if (env_eq("SLENDER_NO_P2P", "1")) { why = "disabled by SLENDER_NO_P2P=1"; return false; }
    if (env_eq("SLENDER_PEER_NO_P2P", "1")) { why = "disabled by SLENDER_PEER_NO_P2P=1"; return false; }
    if (env_eq("SLENDER_P2P_EXPERT_POOL", "0")) { why = "disabled by SLENDER_P2P_EXPERT_POOL=0"; return false; }
    if (env_eq("FNX_PEER", "0")) { why = "disabled by FNX_PEER=0"; return false; }
    if (env_eq("FNX_PEER_PROBE_FAIL", "1")) { why = "forced failure (FNX_PEER_PROBE_FAIL=1)"; return false; }
    if (peer_devs.empty()) { why = "no peer devices"; return false; }

    // 1. Check and enable bidirectional peer access between primary_dev and each peer_dev.
    for (int pd : peer_devs) {
        if (pd == primary_dev) { why = "peer device equals primary device"; return false; }
        int c01 = 0, c10 = 0;
        if (cudaDeviceCanAccessPeer(&c01, primary_dev, pd) != cudaSuccess || !c01 ||
            cudaDeviceCanAccessPeer(&c10, pd, primary_dev) != cudaSuccess || !c10) {
            cudaGetLastError();
            why = "GPU " + std::to_string(primary_dev) + " <-> GPU " + std::to_string(pd) + " cannot access peer";
            return false;
        }
        {
            OnDev on0(primary_dev);
            if (!on0.ok) { why = "set primary device failed"; return false; }
            cudaError_t e = cudaDeviceEnablePeerAccess(pd, 0);
            if (e == cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); }
            else if (e != cudaSuccess) {
                cudaGetLastError();
                why = std::string("enable peer access 0->") + std::to_string(pd) + ": " + cudaGetErrorString(e);
                return false;
            }
        }
        {
            OnDev on1(pd);
            if (!on1.ok) { why = "set peer device failed"; return false; }
            cudaError_t e = cudaDeviceEnablePeerAccess(primary_dev, 0);
            if (e == cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); }
            else if (e != cudaSuccess) {
                cudaGetLastError();
                why = std::string("enable peer access ") + std::to_string(pd) + "->0: " + cudaGetErrorString(e);
                return false;
            }
        }
    }

    // 2. Verify real direct-store payload + system-scope flag ping-pong for every (primary <-> peer) pair.
    constexpr size_t kN = 1u << 18;   // 1 MiB (256K u32 words)
    constexpr size_t kBytes = kN * sizeof(uint32_t);
    double min_gbs = 1e300;
    double worst_rtt_us = 0.0;

    uint32_t *buf0 = nullptr, *ctrl0 = nullptr;
    cudaStream_t st0 = nullptr;
    const long long lim0 = one_second_cycles(primary_dev);
    {
        OnDev on0(primary_dev);
        if (cudaMalloc(&buf0, kBytes) != cudaSuccess ||
            cudaMalloc(&ctrl0, 4096) != cudaSuccess ||
            cudaStreamCreateWithFlags(&st0, cudaStreamNonBlocking) != cudaSuccess) {
            cudaGetLastError();
            if (st0) cudaStreamDestroy(st0);
            if (buf0) cudaFree(buf0);
            if (ctrl0) cudaFree(ctrl0);
            why = "primary probe allocation failed";
            return false;
        }
    }

    bool all_ok = true;
    for (int pd : peer_devs) {
        uint32_t *buf1 = nullptr, *ctrl1 = nullptr;
        cudaStream_t st1 = nullptr;
        const long long lim1 = one_second_cycles(pd);
        {
            OnDev on1(pd);
            if (cudaMalloc(&buf1, kBytes) != cudaSuccess ||
                cudaMalloc(&ctrl1, 4096) != cudaSuccess ||
                cudaStreamCreateWithFlags(&st1, cudaStreamNonBlocking) != cudaSuccess) {
                cudaGetLastError();
                if (st1) cudaStreamDestroy(st1);
                if (buf1) cudaFree(buf1);
                if (ctrl1) cudaFree(ctrl1);
                why = "peer " + std::to_string(pd) + " probe allocation failed";
                all_ok = false;
                break;
            }
        }

        // Direction A: primary -> peer direct store + compare on peer
        // Direction B: peer -> primary direct store + compare on primary
        for (int dir = 0; dir < 2 && all_ok; ++dir) {
            const int src_d = dir == 0 ? primary_dev : pd;
            const int dst_d = dir == 0 ? pd : primary_dev;
            uint32_t* dst_buf = dir == 0 ? buf1 : buf0;
            uint32_t* dst_ctrl = dir == 0 ? ctrl1 : ctrl0;
            cudaStream_t src_st = dir == 0 ? st0 : st1;
            cudaStream_t dst_st = dir == 0 ? st1 : st0;
            const uint32_t seed = 0xA53C0001u + (uint32_t) (pd * 17 + dir);

            {
                OnDev on_dst(dst_d);
                (void) cudaMemsetAsync(dst_buf, 0, kBytes, dst_st);
                (void) cudaMemsetAsync(dst_ctrl, 0, 256, dst_st);
                if (cudaStreamSynchronize(dst_st) != cudaSuccess) {
                    cudaGetLastError();
                    why = "probe dst memset failed";
                    all_ok = false;
                    break;
                }
            }
            // Untimed warmup so module load / JIT doesn't skew measured PLX bandwidth.
            {
                OnDev on_src(src_d);
                k_p2p_probe_fill<<<128, 256, 0, src_st>>>(dst_buf, kN, seed ^ 0x5555u);
                if (cudaStreamSynchronize(src_st) != cudaSuccess) {
                    cudaGetLastError();
                    why = "direct store warmup failed (" + std::to_string(src_d) + "->" + std::to_string(dst_d) + ")";
                    all_ok = false;
                    break;
                }
            }
            constexpr int kBwReps = 4;
            const auto t0 = std::chrono::steady_clock::now();
            {
                OnDev on_src(src_d);
                for (int rep = 0; rep < kBwReps; ++rep) {
                    k_p2p_probe_fill<<<128, 256, 0, src_st>>>(dst_buf, kN, seed);
                }
                if (cudaStreamSynchronize(src_st) != cudaSuccess) {
                    cudaGetLastError();
                    why = "direct store failed (" + std::to_string(src_d) + "->" + std::to_string(dst_d) + ")";
                    all_ok = false;
                    break;
                }
            }
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (sec > 0.0) min_gbs = std::min(min_gbs, ((double) (kBytes * kBwReps) / 1e9) / sec);

            uint32_t bad = 1u;
            {
                OnDev on_dst(dst_d);
                k_p2p_probe_cmp<<<128, 256, 0, dst_st>>>(dst_buf, kN, seed, dst_ctrl);
                if (cudaMemcpyAsync(&bad, dst_ctrl, sizeof(uint32_t), cudaMemcpyDeviceToHost, dst_st) != cudaSuccess ||
                    cudaStreamSynchronize(dst_st) != cudaSuccess) {
                    cudaGetLastError();
                    why = "probe compare failed";
                    all_ok = false;
                    break;
                }
            }
            if (bad != 0u) {
                why = "direct store data mismatch (" + std::to_string(src_d) + "->" + std::to_string(dst_d) +
                      ", " + std::to_string(bad) + " bad words)";
                all_ok = false;
                break;
            }
        }

        // Bidirectional system-scope flag ping-pong (warmup + 64 timed round trips)
        if (all_ok) {
            constexpr int kWarmTrips = 8;
            constexpr int kTrips = 64;
            for (int pass = 0; pass < 2 && all_ok; ++pass) {
                const int trips = pass == 0 ? kWarmTrips : kTrips;
                {
                    OnDev on0(primary_dev);
                    (void) cudaMemsetAsync(ctrl0, 0, 1024, st0);
                    (void) cudaStreamSynchronize(st0);
                }
                {
                    OnDev on1(pd);
                    (void) cudaMemsetAsync(ctrl1, 0, 1024, st1);
                    (void) cudaStreamSynchronize(st1);
                }
                const auto t0 = std::chrono::steady_clock::now();
                {
                    OnDev on0(primary_dev);
                    k_p2p_probe_ping<<<1, 32, 0, st0>>>(ctrl0 + 64, ctrl1 + 64, trips, 1, lim0, ctrl0 + 128);
                }
                {
                    OnDev on1(pd);
                    k_p2p_probe_ping<<<1, 32, 0, st1>>>(ctrl1 + 64, ctrl0 + 64, trips, 0, lim1, ctrl1 + 128);
                }
                uint32_t ok0 = 0, ok1 = 0;
                {
                    OnDev on0(primary_dev);
                    if (cudaStreamSynchronize(st0) != cudaSuccess ||
                        cudaMemcpy(&ok0, ctrl0 + 128, sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
                        cudaGetLastError();
                        ok0 = 0;
                    }
                }
                {
                    OnDev on1(pd);
                    if (cudaStreamSynchronize(st1) != cudaSuccess ||
                        cudaMemcpy(&ok1, ctrl1 + 128, sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
                        cudaGetLastError();
                        ok1 = 0;
                    }
                }
                if (pass == 1) {
                    const double rtt_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (double) trips;
                    worst_rtt_us = std::max(worst_rtt_us, rtt_us);
                }
                if (!ok0 || !ok1) {
                    why = "system-scope P2P flag ping-pong timed out (" + std::to_string(primary_dev) + "<->" + std::to_string(pd) + ")";
                    all_ok = false;
                }
            }
        }

        {
            OnDev on1(pd);
            if (st1) cudaStreamDestroy(st1);
            if (buf1) cudaFree(buf1);
            if (ctrl1) cudaFree(ctrl1);
        }
    }

    {
        OnDev on0(primary_dev);
        if (st0) cudaStreamDestroy(st0);
        if (buf0) cudaFree(buf0);
        if (ctrl0) cudaFree(ctrl0);
    }

    if (!all_ok) return false;
    char buf[128];
    std::snprintf(buf, sizeof(buf), "verified %.1f GB/s direct-store, %.1f us ping-pong RTT", min_gbs, worst_rtt_us);
    summary = buf;
    return true;
}

// ---------------------------------------------------------------------------
// Per-peer compact metadata block (lives in each peer GPU's VRAM; written by GPU 0 over PLX P2P)
// ---------------------------------------------------------------------------
struct alignas(16) P2pPeerMeta {
    unsigned long long ptr[P2pExpertPool::kMaxCap];
    int32_t start[P2pExpertPool::kMaxCap + 1];
    int32_t dst[P2pExpertPool::kMaxCap];
    int32_t tok[P2pExpertPool::kMaxCap];
    int32_t out_row[P2pExpertPool::kMaxCap];
    int32_t ids[P2pExpertPool::kMaxCap];
    int32_t count[4];   // [0] = groups, [1] = rows, [2] = n_tok, [3] = reserved
};

struct P2pDispatchArgs {
    int n_peers;
    int64_t n_expert;
    int64_t n_embd;
    int64_t cap_plan;
    int n_tok;
    int k;
    int build_gpu0_plan;
    int all_resident;
    const float* xm;
    const int32_t* ids;
    const int32_t* gpu0_res;
    const uint8_t* gpu0_cache_base;
    const unsigned long long* gpu0_slot_off;
    int64_t gpu0_blob;
    const int8_t* peer_owner;
    const uint64_t* peer_ptr;
    int32_t* gpu0_plan;
    uint32_t* d_plan_err;
    uint32_t* d_seq;
    int32_t* peer_entry_list;
    float* peer_x[P2pExpertPool::kMaxPeers];
    P2pPeerMeta* peer_meta[P2pExpertPool::kMaxPeers];
    uint32_t* peer_go_flag[P2pExpertPool::kMaxPeers];
};

// ---------------------------------------------------------------------------
// GPU 0 Kernel 1: Fused local-plan + P2P peer-plan + P2P xm push + st.release.sys go_flag
// Single CTA (256 threads): ZERO local/stack arrays (STACK:0 LOCAL:0).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_p2p_dispatch(P2pDispatchArgs a) {
    __shared__ int32_t s_ids[P2pExpertPool::kMaxCap];
    __shared__ int8_t s_owner[P2pExpertPool::kMaxCap];   // -2 = GPU 0, 0..n_peers-1 = peer, -1 = unowned/CPU
    __shared__ uint64_t s_ptr[P2pExpertPool::kMaxCap];
    __shared__ int32_t s_peer_groups[P2pExpertPool::kMaxPeers];
    __shared__ uint32_t s_seq;

    const int tid = (int) threadIdx.x;
    const int n = a.n_tok * a.k;

    // Step 1: Parallel ownership + blob-pointer lookup across all routed entries.
    if (tid < n) {
        const int32_t e = a.ids[tid];
        s_ids[tid] = e;
        int32_t sl = (e >= 0 && e < a.n_expert) ? a.gpu0_res[e] : -1;
        if (sl >= 0) {
            s_owner[tid] = -2;
            const uint64_t off = a.gpu0_slot_off ? a.gpu0_slot_off[sl] : ((uint64_t) sl * (uint64_t) a.gpu0_blob);
            s_ptr[tid] = (uint64_t) (a.gpu0_cache_base + off);
        } else {
            const int8_t po = (e >= 0 && e < a.n_expert) ? a.peer_owner[e] : (int8_t) -1;
            s_owner[tid] = po;
            s_ptr[tid] = (po >= 0) ? a.peer_ptr[e] : 0ull;
        }
    }
    if (tid == 0) {
        const uint32_t seq = (*a.d_seq) + 1u;
        *a.d_seq = seq;
        s_seq = seq;
    }
    __syncthreads();

    // Step 2: Parallel plan building:
    //   - tid == 0 builds GPU 0's local resident_plan (Mode 1) or peer_entry_list (Mode 2)
    //   - tid == 1..n_peers builds each peer's compact plan DIRECTLY into peer VRAM over PLX P2P
    if (tid == 0) {
        if (a.build_gpu0_plan) {
            int32_t* pl = a.gpu0_plan;
            const int64_t capx = a.cap_plan;
            int32_t* p_counts = pl;
            int32_t* p_start = pl + 4;
            int32_t* p_dst = p_start + capx + 1;
            int32_t* p_tok = p_dst + capx;
            const int64_t ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
            unsigned long long* p_ptr = (unsigned long long*) (pl + ptr_off);

            int groups = 0, entries = 0;
            bool missing = false;
            for (int i = 0; i < n; ++i) {
                if (s_owner[i] == -1) { missing = true; continue; }
                if (s_owner[i] != -2) continue;
                const int32_t ei = s_ids[i];
                bool seen = false;
                for (int j = 0; j < i; ++j) {
                    if (s_owner[j] == -2 && s_ids[j] == ei) { seen = true; break; }
                }
                if (seen) continue;
                p_ptr[groups] = (unsigned long long) s_ptr[i];
                p_start[groups] = entries;
                for (int j = i; j < n; ++j) {
                    if (s_owner[j] == -2 && s_ids[j] == ei) {
                        p_dst[entries] = j;
                        p_tok[entries] = j / a.k;
                        ++entries;
                    }
                }
                ++groups;
            }
            p_start[groups] = entries;
            p_counts[0] = groups;
            p_counts[1] = entries;
            p_counts[2] = 0;
            p_counts[3] = 0;
            if (missing && a.all_resident && a.d_plan_err != nullptr) {
                *a.d_plan_err = 1u;
                __threadfence_system();
            }
        } else if (a.peer_entry_list != nullptr) {
            int cnt = 0;
            for (int i = 0; i < n; ++i) {
                if (s_owner[i] >= 0) {
                    a.peer_entry_list[1 + cnt] = i;
                    ++cnt;
                }
            }
            a.peer_entry_list[0] = cnt;
        }
    } else if (tid >= 1 && tid <= a.n_peers) {
        const int p = tid - 1;
        P2pPeerMeta* pm = a.peer_meta[p];
        int groups = 0, rows = 0;
        for (int i = 0; i < n; ++i) {
            if (s_owner[i] != (int8_t) p) continue;
            const int32_t ei = s_ids[i];
            bool seen = false;
            for (int j = 0; j < i; ++j) {
                if (s_owner[j] == (int8_t) p && s_ids[j] == ei) { seen = true; break; }
            }
            if (seen) continue;
            pm->ptr[groups] = (unsigned long long) s_ptr[i];
            pm->start[groups] = rows;
            for (int j = i; j < n; ++j) {
                if (s_owner[j] == (int8_t) p && s_ids[j] == ei) {
                    pm->dst[rows] = rows;
                    pm->tok[rows] = j / a.k;
                    pm->out_row[rows] = j;
                    pm->ids[rows] = ei;
                    ++rows;
                }
            }
            ++groups;
        }
        pm->start[groups] = rows;
        pm->count[0] = groups;
        pm->count[1] = rows;
        pm->count[2] = a.n_tok;
        pm->count[3] = 0;
        s_peer_groups[p] = groups;
    }
    __syncthreads();

    // Step 3: Coalesced float4 PLX P2P push of xm ONLY to peers with >= 1 active expert on this layer.
    const int64_t total_f = (int64_t) a.n_tok * a.n_embd;
    const int64_t n_vec4 = total_f / 4;
    const float4* src4 = (const float4*) a.xm;
    for (int p = 0; p < a.n_peers; ++p) {
        if (s_peer_groups[p] > 0) {
            float4* dst4 = (float4*) a.peer_x[p];
            for (int64_t i = tid; i < n_vec4; i += 256) {
                dst4[i] = src4[i];
            }
        }
    }
    // Every thread flushes its PLX P2P writes (metadata + xm) to peer VRAM before signaling go_flag.
    __threadfence_system();
    __syncthreads();

    // Step 4: Signal each peer's VRAM go_flag with system-scope release semantics.
    if (tid < a.n_peers) {
        st_sys_u32(a.peer_go_flag[tid], s_seq);
        __threadfence_system();
    }
}

// ---------------------------------------------------------------------------
// Peer GPU Kernel 1: Spin on peer-local VRAM go_flag; set CUDA Graph conditional handle if present.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(32) k_p2p_peer_wait_go(const uint32_t* __restrict__ d_go_flag,
                                                         uint32_t* __restrict__ d_seq,
                                                         const P2pPeerMeta* __restrict__ d_meta,
                                                         const uint32_t* __restrict__ d_abort,
                                                         unsigned long long cond_handle) {
    if (threadIdx.x != 0) return;
    const uint32_t s = (*d_seq) + 1u;
    *d_seq = s;
    while (ld_sys_u32(d_go_flag) < s && ld_sys_u32(d_abort) == 0u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        __nanosleep(32);
#endif
    }
    if (cond_handle != 0ull) {
        const uint32_t aborted = ld_sys_u32(d_abort);
        const int32_t ng = aborted ? 0 : ((const volatile int32_t*) d_meta->count)[0];
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
        cudaGraphSetConditional((cudaGraphConditionalHandle) cond_handle, ng > 0 ? 1u : 0u);
#endif
    }
}

// ---------------------------------------------------------------------------
// Peer GPU Kernel 2: Coalesced float4 PLX P2P push of peer rows into GPU 0 VRAM + st.release.sys done_flag.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_p2p_peer_push_signal(const float* __restrict__ d_out,
                                                              const P2pPeerMeta* __restrict__ d_meta,
                                                              float* __restrict__ gpu0_dst,
                                                              uint32_t* __restrict__ gpu0_done_flag,
                                                              const uint32_t* __restrict__ d_seq,
                                                              const uint32_t* __restrict__ d_abort,
                                                              int64_t n_embd) {
    __shared__ int32_t s_rows;
    __shared__ uint32_t s_seq;
    __shared__ uint32_t s_aborted;
    const int tid = (int) threadIdx.x;
    if (tid == 0) {
        s_aborted = ld_sys_u32(d_abort);
        s_rows = s_aborted ? 0 : ((const volatile int32_t*) d_meta->count)[1];
        s_seq = *d_seq;
    }
    __syncthreads();

    const int rows = s_rows;
    const int64_t n_vec4 = n_embd / 4;
    for (int r = 0; r < rows; ++r) {
        const int out_r = d_meta->out_row[r];
        const float4* src4 = (const float4*) (d_out + (size_t) r * (size_t) n_embd);
        float4* dst4 = (float4*) (gpu0_dst + (size_t) out_r * (size_t) n_embd);
        for (int64_t i = tid; i < n_vec4; i += 256) {
            dst4[i] = src4[i];
        }
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        st_sys_u32(gpu0_done_flag, s_seq);
        __threadfence_system();
    }
}

// ---------------------------------------------------------------------------
// GPU 0 Kernel 2 (Mode 1: all-resident): Spin on GPU 0 local VRAM done_flags for all peers.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(32) k_p2p_gpu0_wait_peers(const uint32_t* __restrict__ d_done_flags,
                                                            const uint32_t* __restrict__ d_seq,
                                                            const uint32_t* __restrict__ d_abort,
                                                            int n_peers) {
    if (threadIdx.x != 0) return;
    const uint32_t s = *d_seq;
    for (int p = 0; p < n_peers; ++p) {
        const uint32_t* fp = d_done_flags + (size_t) p * 32u;
        while (ld_sys_u32(fp) < s && ld_sys_u32(d_abort) == 0u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            __nanosleep(32);
#endif
        }
    }
}

// ---------------------------------------------------------------------------
// GPU 0 Kernel 3 (Mode 2: partial): Spin on done_flags then overlay peer rows from d_p2p_out -> parts_out.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_p2p_gpu0_wait_overlay(const uint32_t* __restrict__ d_done_flags,
                                                               const uint32_t* __restrict__ d_seq,
                                                               const uint32_t* __restrict__ d_abort,
                                                               int n_peers,
                                                               const int32_t* __restrict__ peer_entry_list,
                                                               const float* __restrict__ p2p_out,
                                                               float* __restrict__ parts_out,
                                                               int64_t n_embd) {
    __shared__ int32_t s_cnt;
    const int tid = (int) threadIdx.x;
    if (tid == 0) {
        const uint32_t s = *d_seq;
        for (int p = 0; p < n_peers; ++p) {
            const uint32_t* fp = d_done_flags + (size_t) p * 32u;
            while (ld_sys_u32(fp) < s && ld_sys_u32(d_abort) == 0u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                __nanosleep(32);
#endif
            }
        }
        s_cnt = (ld_sys_u32(d_abort) == 0u) ? peer_entry_list[0] : 0;
    }
    __syncthreads();

    const int cnt = s_cnt;
    const int64_t n_vec4 = n_embd / 4;
    for (int idx = 0; idx < cnt; ++idx) {
        const int row = peer_entry_list[1 + idx];
        const float4* src4 = (const float4*) (p2p_out + (size_t) row * (size_t) n_embd);
        float4* dst4 = (float4*) (parts_out + (size_t) row * (size_t) n_embd);
        for (int64_t i = tid; i < n_vec4; i += 256) {
            dst4[i] = src4[i];
        }
    }
}

uint64_t graph_key(int T, int G, float* dst_base) {
    const uint64_t ptr_h = ((uint64_t) (uintptr_t) dst_base) * 11400714819323198485ull;
    return ptr_h ^ ((uint64_t) (uint32_t) T << 32) ^ ((uint64_t) (uint32_t) G << 16);
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
template <typename Fn>
bool add_peer_cond_if(cudaStream_t target_s, cudaStream_t helper_s, cudaGraphConditionalHandle h_cond, Fn&& emit_body,
                      std::string& err) {
    cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
    cudaGraph_t pg = nullptr;
    const cudaGraphNode_t* deps = nullptr;
    size_t nd = 0;
#if CUDART_VERSION >= 13000
    const cudaError_t qe = cudaStreamGetCaptureInfo(target_s, &cst, nullptr, &pg, &deps, nullptr, &nd);
#else
    const cudaError_t qe = cudaStreamGetCaptureInfo_v2(target_s, &cst, nullptr, &pg, &deps, &nd);
#endif
    if (qe != cudaSuccess || cst != cudaStreamCaptureStatusActive || pg == nullptr) {
        err = "p2p_expert_pool: conditional graph query failed";
        return false;
    }
    cudaGraphNodeParams cnp{};
    cnp.type = cudaGraphNodeTypeConditional;
    cnp.conditional.handle = h_cond;
    cnp.conditional.type = cudaGraphCondTypeIf;
    cnp.conditional.size = 1;
    cudaGraphNode_t cnode = nullptr;
#if CUDART_VERSION >= 13000
    const cudaError_t ae = cudaGraphAddNode(&cnode, pg, deps, nullptr, nd, &cnp);
#else
    const cudaError_t ae = cudaGraphAddNode(&cnode, pg, deps, nd, &cnp);
#endif
    if (ae != cudaSuccess || cnode == nullptr || cnp.conditional.phGraph_out == nullptr ||
        cnp.conditional.phGraph_out[0] == nullptr) {
        err = std::string("p2p_expert_pool: conditional node create failed: ") + cudaGetErrorString(ae);
        return false;
    }
    cudaGraph_t body_g = cnp.conditional.phGraph_out[0];
    const cudaError_t be = cudaStreamBeginCaptureToGraph(helper_s, body_g, nullptr, nullptr, 0,
                                                         cudaStreamCaptureModeThreadLocal);
    if (be != cudaSuccess) {
        err = std::string("p2p_expert_pool: conditional body begin capture failed: ") + cudaGetErrorString(be);
        return false;
    }
    emit_body(helper_s);
    cudaGraph_t ended_g = nullptr;
    const cudaError_t ee = cudaStreamEndCapture(helper_s, &ended_g);
    if (ee != cudaSuccess) {
        err = std::string("p2p_expert_pool: conditional body end capture failed: ") + cudaGetErrorString(ee);
        return false;
    }
#if CUDART_VERSION >= 13000
    const cudaError_t ue = cudaStreamUpdateCaptureDependencies(target_s, &cnode, nullptr, 1,
                                                               cudaStreamSetCaptureDependencies);
#else
    const cudaError_t ue = cudaStreamUpdateCaptureDependencies(target_s, &cnode, 1,
                                                               cudaStreamSetCaptureDependencies);
#endif
    if (ue != cudaSuccess) {
        err = std::string("p2p_expert_pool: conditional update deps failed: ") + cudaGetErrorString(ue);
        return false;
    }
    return true;
}
#endif

// Side-table linking Verifier* -> P2pExpertPool* without modifying verify.hpp.
std::mutex& p2p_vmap_mutex() {
    static std::mutex m;
    return m;
}
std::unordered_map<const Verifier*, P2pExpertPool*>& p2p_vmap() {
    static std::unordered_map<const Verifier*, P2pExpertPool*> mp;
    return mp;
}

}  // namespace

void verify_set_p2p_pool(Verifier* v, P2pExpertPool* pool) {
    if (v == nullptr) return;
    std::lock_guard<std::mutex> lk(p2p_vmap_mutex());
    if (pool == nullptr) p2p_vmap().erase(v);
    else p2p_vmap()[v] = pool;
}

P2pExpertPool* verify_get_p2p_pool(const Verifier* v) {
    if (v == nullptr) return nullptr;
    std::lock_guard<std::mutex> lk(p2p_vmap_mutex());
    auto it = p2p_vmap().find(v);
    return it != p2p_vmap().end() ? it->second : nullptr;
}

P2pExpertPool::~P2pExpertPool() { close(); }

void P2pExpertPool::close() {
    if (!valid_ && n_peers_ == 0 && d_peer_owner_ == nullptr) return;
    release_waits();
    for (int p = 0; p < n_peers_; ++p) {
        PeerState& ps = peers_[p];
        if (ps.dev < 0) continue;
        OnDev on(ps.dev);
        if (ps.stream) cudaStreamSynchronize(ps.stream);
        for (auto& kv : ps.execs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        ps.execs.clear();
        for (int g = 0; g < kMaxGroups; ++g) {
            if (ps.d_x[g]) cudaFree(ps.d_x[g]);
            if (ps.d_meta[g]) cudaFree(ps.d_meta[g]);
            if (ps.d_go_flag[g]) cudaFree(ps.d_go_flag[g]);
            if (ps.d_seq[g]) cudaFree(ps.d_seq[g]);
            ps.d_x[g] = nullptr;
            ps.d_meta[g] = nullptr;
            ps.d_go_flag[g] = nullptr;
            ps.d_seq[g] = nullptr;
        }
        if (ps.d_abort) cudaFree(ps.d_abort);
        if (ps.d_out) cudaFree(ps.d_out);
        if (ps.d_q8) cudaFree(ps.d_q8);
        if (ps.d_scales) cudaFree(ps.d_scales);
        if (ps.d_scratch) cudaFree(ps.d_scratch);
        if (ps.d_expert_tier) cudaFree(ps.d_expert_tier);
        if (ps.d_mixed_bucket) cudaFree(ps.d_mixed_bucket);
        if (ps.cond_stream) cudaStreamDestroy(ps.cond_stream);
        if (ps.stream) cudaStreamDestroy(ps.stream);
        ps = PeerState{};
    }
    {
        OnDev on0(primary_dev_);
        if (d_peer_owner_) cudaFree(d_peer_owner_);
        if (d_peer_ptr_) cudaFree(d_peer_ptr_);
        if (d_done_flags_) cudaFree(d_done_flags_);
        if (d_seq_0_) cudaFree(d_seq_0_);
        if (d_abort_0_) cudaFree(d_abort_0_);
        if (d_peer_entries_) cudaFree(d_peer_entries_);
        if (d_p2p_out_) cudaFree(d_p2p_out_);
    }
    d_peer_owner_ = nullptr;
    d_peer_ptr_ = nullptr;
    d_done_flags_ = nullptr;
    d_seq_0_ = nullptr;
    d_abort_0_ = nullptr;
    d_peer_entries_ = nullptr;
    d_p2p_out_ = nullptr;
    valid_ = false;
    p2p_verified_ = false;
    all_resident_ = false;
    n_peers_ = 0;
    total_gpu_resident_ = 0;
    peer_resident_ = 0;
    peer_descs_.clear();
}

bool P2pExpertPool::open(int primary_dev, const std::vector<P2pPeerDesc>& peers,
                         const int32_t* primary_host_res,
                         int64_t n_layers, int64_t n_expert, int64_t n_embd, int64_t n_ff, int64_t k,
                         std::string& why) {
    close();
    if (peers.empty() || (int) peers.size() > kMaxPeers || n_layers <= 0 || n_expert <= 0 ||
        n_embd <= 0 || (n_embd & 3) != 0 || n_ff <= 0 || k <= 0 || primary_host_res == nullptr) {
        why = "invalid P2pExpertPool parameters";
        return false;
    }

    std::vector<int> peer_devs;
    peer_devs.reserve(peers.size());
    for (const auto& pd : peers) {
        if (pd.device < 0 || pd.device == primary_dev || (pd.peer == nullptr && pd.remote == nullptr)) {
            why = "invalid peer descriptor";
            return false;
        }
        peer_devs.push_back(pd.device);
    }

    if (!p2p_enable_and_probe(primary_dev, peer_devs, probe_summary_, why)) {
        return false;
    }

    p2p_verified_ = true;
    primary_dev_ = primary_dev;
    n_peers_ = (int) peers.size();
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    n_embd_ = n_embd;
    n_ff_ = n_ff;
    k_ = k;
    peer_descs_ = peers;

    const auto& lay = slender::kernels::cpu::expert_layout();
    int64_t max_ff = n_ff;
    if (lay.native) {
        for (int64_t l = 0; l < (int64_t) lay.fmt.size(); ++l) {
            const int nt = lay.num_tiers(l);
            for (int ti = 0; ti < nt; ++ti) {
                const auto& tf = lay.tier_format(l, ti);
                if (tf.n_ff > max_ff) max_ff = tf.n_ff;
            }
        }
    }

    const size_t total_ex = (size_t) n_layers * (size_t) n_expert;
    // Allocate GPU 0 control + residency + Mode-2 partial staging buffers.
    {
        OnDev on0(primary_dev_);
        const bool ok0 =
            on0.ok &&
            cudaMalloc(&d_peer_owner_, total_ex * sizeof(int8_t)) == cudaSuccess &&
            cudaMalloc(&d_peer_ptr_, total_ex * sizeof(uint64_t)) == cudaSuccess &&
            cudaMalloc(&d_done_flags_, (size_t) kMaxGroups * (size_t) kMaxPeers * 32u * sizeof(uint32_t)) == cudaSuccess &&
            cudaMalloc(&d_seq_0_, (size_t) kMaxGroups * 32u * sizeof(uint32_t)) == cudaSuccess &&
            cudaMalloc(&d_abort_0_, 32u * sizeof(uint32_t)) == cudaSuccess &&
            cudaMalloc(&d_peer_entries_, (size_t) kMaxGroups * (size_t) (kMaxCap + 1) * sizeof(int32_t)) == cudaSuccess &&
            cudaMalloc(&d_p2p_out_, (size_t) kMaxCap * (size_t) n_embd * sizeof(float)) == cudaSuccess &&
            cudaMemset(d_done_flags_, 0, (size_t) kMaxGroups * (size_t) kMaxPeers * 32u * sizeof(uint32_t)) == cudaSuccess &&
            cudaMemset(d_seq_0_, 0, (size_t) kMaxGroups * 32u * sizeof(uint32_t)) == cudaSuccess &&
            cudaMemset(d_abort_0_, 0, 32u * sizeof(uint32_t)) == cudaSuccess &&
            cudaMemset(d_peer_entries_, 0, (size_t) kMaxGroups * (size_t) (kMaxCap + 1) * sizeof(int32_t)) == cudaSuccess;
        if (!ok0) {
            cudaGetLastError();
            why = "GPU 0 P2pExpertPool allocation failed";
            close();
            return false;
        }
    }

    // Allocate per-peer VRAM staging, control flags, scratch, and optional mixed-tier tables.
    const size_t scratch_bytes = std::max<size_t>(
        (size_t) slender::kernels::moe_hit_grouped_scratch_bytes(kMaxCap, n_embd, max_ff),
        slender::kernels::native_expert_scratch_bytes(kMaxCap, max_ff));
    const size_t mixed_bucket_bytes = lay.mixed_experts
                                          ? slender::kernels::native_expert_mixed_bucket_bytes(kMaxCap, kMaxCap)
                                          : 0;

    for (int p = 0; p < n_peers_; ++p) {
        PeerState& ps = peers_[p];
        ps.dev = peers[(size_t) p].device;
        OnDev on(ps.dev);
        bool okp = on.ok &&
                   cudaStreamCreateWithFlags(&ps.stream, cudaStreamNonBlocking) == cudaSuccess &&
                   cudaStreamCreateWithFlags(&ps.cond_stream, cudaStreamNonBlocking) == cudaSuccess &&
                   cudaMalloc(&ps.d_abort, 32u * sizeof(uint32_t)) == cudaSuccess &&
                   cudaMemset(ps.d_abort, 0, 32u * sizeof(uint32_t)) == cudaSuccess &&
                   cudaMalloc(&ps.d_out, (size_t) kMaxCap * (size_t) n_embd * sizeof(float)) == cudaSuccess &&
                   cudaMalloc(&ps.d_q8, (size_t) kMaxCap * (size_t) (n_embd / 32) * 36) == cudaSuccess &&
                   cudaMalloc(&ps.d_scales, (size_t) kMaxCap * (size_t) (n_embd / 32) * sizeof(float)) == cudaSuccess &&
                   cudaMalloc(&ps.d_scratch, scratch_bytes) == cudaSuccess;
        for (int g = 0; g < kMaxGroups && okp; ++g) {
            okp = cudaMalloc(&ps.d_x[g], (size_t) kMaxCap * (size_t) n_embd * sizeof(float)) == cudaSuccess &&
                  cudaMalloc(&ps.d_meta[g], sizeof(P2pPeerMeta)) == cudaSuccess &&
                  cudaMalloc(&ps.d_go_flag[g], 32u * sizeof(uint32_t)) == cudaSuccess &&
                  cudaMalloc(&ps.d_seq[g], 32u * sizeof(uint32_t)) == cudaSuccess &&
                  cudaMemset(ps.d_meta[g], 0, sizeof(P2pPeerMeta)) == cudaSuccess &&
                  cudaMemset(ps.d_go_flag[g], 0, 32u * sizeof(uint32_t)) == cudaSuccess &&
                  cudaMemset(ps.d_seq[g], 0, 32u * sizeof(uint32_t)) == cudaSuccess;
        }
        if (okp && lay.mixed_experts && !lay.expert_class.empty()) {
            okp = cudaMalloc(&ps.d_expert_tier, lay.expert_class.size()) == cudaSuccess &&
                  cudaMemcpy(ps.d_expert_tier, lay.expert_class.data(), lay.expert_class.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMalloc(&ps.d_mixed_bucket, mixed_bucket_bytes) == cudaSuccess;
        }
        if (!okp) {
            cudaGetLastError();
            why = "peer GPU " + std::to_string(ps.dev) + " P2pExpertPool allocation failed";
            close();
            return false;
        }
        if (slender::kernels::cpu::hadamard_spec().any()) {
            ps.d_sx = slender::kernels::hadamard_device_signs(slender::kernels::cpu::hadamard_signs((int) n_embd), (int) n_embd);
            ps.d_sh = slender::kernels::hadamard_device_signs(slender::kernels::cpu::hadamard_signs((int) max_ff), (int) max_ff);
        }
    }

    if (!sync_peer_residency(primary_host_res, why)) {
        close();
        return false;
    }

    valid_ = true;
    return true;
}

bool P2pExpertPool::sync_peer_residency(const int32_t* primary_host_res, std::string& err) {
    const size_t total_ex = (size_t) n_layers_ * (size_t) n_expert_;
    std::vector<int8_t> h_owner(total_ex, (int8_t) -1);
    std::vector<uint64_t> h_ptr(total_ex, 0ull);
    int64_t total_gpu = 0;
    int64_t peer_cnt = 0;
    for (int64_t l = 0; l < n_layers_; ++l) {
        for (int64_t e = 0; e < n_expert_; ++e) {
            const size_t idx = (size_t) l * (size_t) n_expert_ + (size_t) e;
            const bool on_primary = (primary_host_res != nullptr && primary_host_res[idx] >= 0);
            int8_t own = -1;
            uint64_t ptr = 0ull;
            for (int p = 0; p < n_peers_; ++p) {
                const auto& pd = peer_descs_[(size_t) p];
                const uint8_t* sp = pd.peer ? pd.peer->slot_ptr(l, e)
                                            : (pd.remote ? pd.remote->slot_ptr(l, e) : nullptr);
                if (sp != nullptr) {
                    own = (int8_t) p;
                    ptr = (uint64_t) (uintptr_t) sp;
                    break;
                }
            }
            h_owner[idx] = own;
            h_ptr[idx] = ptr;
            if (on_primary) {
                ++total_gpu;
            } else if (own >= 0) {
                ++total_gpu;
                ++peer_cnt;
            }
        }
    }
    total_gpu_resident_ = total_gpu;
    peer_resident_ = peer_cnt;
    all_resident_ = (total_gpu == n_layers_ * n_expert_);

    OnDev on0(primary_dev_);
    if (!on0.ok ||
        cudaMemcpy(d_peer_owner_, h_owner.data(), total_ex * sizeof(int8_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_peer_ptr_, h_ptr.data(), total_ex * sizeof(uint64_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        err = "P2pExpertPool: residency upload failed";
        return false;
    }
    return true;
}

void P2pExpertPool::emit_dispatch(int64_t layer, int grp, int n_tok, int k, int64_t n_embd,
                                  const float* xm, const int32_t* ids,
                                  const int32_t* gpu0_res, int n_expert,
                                  const uint8_t* gpu0_cache_base, const unsigned long long* gpu0_slot_off, int64_t gpu0_blob,
                                  int32_t* gpu0_plan, int64_t cap_plan, uint32_t* d_plan_err,
                                  bool build_gpu0_plan, void* cs) {
    P2pDispatchArgs a{};
    a.n_peers = n_peers_;
    a.n_expert = n_expert;
    a.n_embd = n_embd;
    a.cap_plan = cap_plan;
    a.n_tok = n_tok;
    a.k = k;
    a.build_gpu0_plan = build_gpu0_plan ? 1 : 0;
    a.all_resident = all_resident_ ? 1 : 0;
    a.xm = xm;
    a.ids = ids;
    a.gpu0_res = gpu0_res;
    a.gpu0_cache_base = gpu0_cache_base;
    a.gpu0_slot_off = gpu0_slot_off;
    a.gpu0_blob = gpu0_blob;
    const size_t loff = (size_t) layer * (size_t) n_expert_;
    a.peer_owner = d_peer_owner_ + loff;
    a.peer_ptr = d_peer_ptr_ + loff;
    a.gpu0_plan = gpu0_plan;
    a.d_plan_err = d_plan_err;
    a.d_seq = d_seq_0_ + (size_t) grp * 32u;
    a.peer_entry_list = d_peer_entries_ + (size_t) grp * (size_t) (kMaxCap + 1);
    for (int p = 0; p < n_peers_; ++p) {
        a.peer_x[p] = peers_[p].d_x[grp];
        a.peer_meta[p] = (P2pPeerMeta*) peers_[p].d_meta[grp];
        a.peer_go_flag[p] = peers_[p].d_go_flag[grp];
    }
    k_p2p_dispatch<<<1, 256, 0, (cudaStream_t) cs>>>(a);
}

void P2pExpertPool::emit_wait_peers(int grp, void* cs) {
    const uint32_t* done_g = d_done_flags_ + (size_t) grp * (size_t) kMaxPeers * 32u;
    const uint32_t* seq_g = d_seq_0_ + (size_t) grp * 32u;
    k_p2p_gpu0_wait_peers<<<1, 32, 0, (cudaStream_t) cs>>>(done_g, seq_g, d_abort_0_, n_peers_);
}

void P2pExpertPool::emit_wait_and_overlay(int grp, int tb, int k, int64_t n_embd, float* parts_out, void* cs) {
    const uint32_t* done_g = d_done_flags_ + (size_t) grp * (size_t) kMaxPeers * 32u;
    const uint32_t* seq_g = d_seq_0_ + (size_t) grp * 32u;
    const int32_t* elist = d_peer_entries_ + (size_t) grp * (size_t) (kMaxCap + 1);
    const float* p2p_src = d_p2p_out_ + (size_t) tb * (size_t) k * (size_t) n_embd;
    k_p2p_gpu0_wait_overlay<<<1, 256, 0, (cudaStream_t) cs>>>(done_g, seq_g, d_abort_0_, n_peers_,
                                                              elist, p2p_src, parts_out, n_embd);
}

bool P2pExpertPool::capture_peer_graphs(int T, int G, const int tb[2], const int te[2],
                                        int64_t lb, int64_t le, int64_t n_expert, int64_t n_embd,
                                        int64_t n_ff, int64_t k, float* gpu0_dst_base, std::string& err) {
    if (!valid_) { err = "P2pExpertPool not open"; return false; }
    const uint64_t key = graph_key(T, G, gpu0_dst_base);
    bool all_cached = true;
    for (int p = 0; p < n_peers_; ++p) {
        if (peers_[p].execs.find(key) == peers_[p].execs.end()) { all_cached = false; break; }
    }
    if (all_cached) return true;

    const auto& lay = slender::kernels::cpu::expert_layout();
    for (int p = 0; p < n_peers_; ++p) {
        PeerState& ps = peers_[p];
        if (ps.execs.find(key) != ps.execs.end()) continue;
        OnDev on(ps.dev);
        if (!on.ok) { err = "P2pExpertPool: set peer device failed for capture"; return false; }

        if (cudaStreamBeginCapture(ps.stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            cudaGetLastError();
            err = "P2pExpertPool: begin peer graph capture failed";
            return false;
        }

        bool cap_ok = true;
        for (int64_t l = lb; l < le && cap_ok; ++l) {
            for (int grp = 0; grp < G && cap_ok; ++grp) {
                const int n = te[grp] - tb[grp];
                const int64_t cap = (int64_t) n * k;
                P2pPeerMeta* dm = (P2pPeerMeta*) ps.d_meta[grp];
                float* dx = ps.d_x[grp];
                float* gpu0_dst = gpu0_dst_base + (size_t) tb[grp] * (size_t) k * (size_t) n_embd;
                uint32_t* gpu0_done = d_done_flags_ + ((size_t) grp * (size_t) kMaxPeers + (size_t) p) * 32u;

                auto emit_experts = [&](cudaStream_t bs) {
                    if (lay.native) {
                        const int nt = lay.num_tiers(l);
                        bool all_exl3_l = (nt > 0);
                        int bpw_g_u = 0, bpw_u_u = 0, bpw_d_u = 0;
                        for (int ti = 0; ti < nt && all_exl3_l; ++ti) {
                            const auto& tf = lay.tier_format(l, ti);
                            if (!slender::kernels::is_exl3_type(tf.gu_type) ||
                                !slender::kernels::is_exl3_type(tf.eff_up_type()) ||
                                !slender::kernels::is_exl3_type(tf.d_type)) {
                                all_exl3_l = false;
                                break;
                            }
                            const int bg = slender::kernels::exl3_bpw_x2(tf.gu_type);
                            const int bu = slender::kernels::exl3_bpw_x2(tf.eff_up_type());
                            const int bd = slender::kernels::exl3_bpw_x2(tf.d_type);
                            if (ti == 0) {
                                bpw_g_u = bg; bpw_u_u = bu; bpw_d_u = bd;
                            } else {
                                if (bg != bpw_g_u) bpw_g_u = 0;
                                if (bu != bpw_u_u) bpw_u_u = 0;
                                if (bd != bpw_d_u) bpw_d_u = 0;
                            }
                        }
                        if (all_exl3_l) {
                            const auto& f0 = lay.tier_format(l, 0);
                            slender::kernels::exl3_expert_grouped_mixed(
                                f0.n_embd, f0.n_ff, 0, bpw_g_u, bpw_u_u, bpw_d_u,
                                dm->ptr, dm->start, dm->count, dm->dst, dm->tok,
                                cap, cap, dx, ps.d_scratch, ps.d_out, bs);
                        } else if (lay.has_cold(l) && ps.d_expert_tier != nullptr && ps.d_mixed_bucket != nullptr) {
                            const auto& f0 = lay.fmt[(size_t) l];
                            if (f0.had_gu) slender::kernels::hadamard_rows(dx, dx, n, n_embd, f0.had_block, ps.d_sx, bs);
                            slender::kernels::quantize_q8_1_rows(dx, n, n_embd, ps.d_q8, bs);
                            slender::kernels::NativeExpertLayout tiers[slender::kernels::cpu::kMaxExpertTiers];
                            for (int ti = 0; ti < nt; ++ti) {
                                const auto& tf = lay.tier_format(l, ti);
                                tiers[ti] = slender::kernels::native_expert_layout(tf.gu_type, tf.eff_up_type(), tf.d_type, tf.n_embd, tf.n_ff);
                                if (tf.had_d) { tiers[ti].had_block = tf.had_block; tiers[ti].d_signs = ps.d_sh; }
                            }
                            slender::kernels::native_expert_grouped_mixed(
                                tiers, nt, ps.d_expert_tier + (size_t) l * (size_t) n_expert, dm->ids,
                                dm->ptr, dm->start, dm->count, dm->dst, dm->tok,
                                cap, cap, ps.d_q8, ps.d_scratch, ps.d_mixed_bucket, ps.d_out, bs, 0, dx);
                        } else {
                            const auto& f = lay.fmt[(size_t) l];
                            if (f.had_gu) slender::kernels::hadamard_rows(dx, dx, n, n_embd, f.had_block, ps.d_sx, bs);
                            slender::kernels::quantize_q8_1_rows(dx, n, n_embd, ps.d_q8, bs);
                            auto L = slender::kernels::native_expert_layout(f.gu_type, f.eff_up_type(), f.d_type, f.n_embd, f.n_ff);
                            if (f.had_d) { L.had_block = f.had_block; L.d_signs = ps.d_sh; }
                            slender::kernels::native_expert_grouped(
                                L, dm->ptr, dm->start, dm->count, dm->dst, dm->tok,
                                cap, cap, ps.d_q8, ps.d_scratch, ps.d_out, bs, 0, dx);
                        }
                    } else {
                        slender::kernels::quantize_q8_0_scaled(dx, ps.d_q8, ps.d_scales, (int64_t) n * n_embd, bs);
                        slender::kernels::moe_grouped_s2_window(
                            dm->ptr, dm->start, dm->count, dm->dst, dm->tok,
                            cap, cap, ps.d_q8, ps.d_scales, ps.d_scratch, ps.d_out, bs, n);
                    }
                };

                bool used_cond = false;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
                cudaGraphConditionalHandle h_run = 0;
                cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
                cudaGraph_t cap_g = nullptr;
#if CUDART_VERSION >= 13000
                const cudaError_t qe = cudaStreamGetCaptureInfo(ps.stream, &cst, nullptr, &cap_g, nullptr, nullptr, nullptr);
#else
                const cudaError_t qe = cudaStreamGetCaptureInfo_v2(ps.stream, &cst, nullptr, &cap_g, nullptr, nullptr);
#endif
                if (qe == cudaSuccess && cst == cudaStreamCaptureStatusActive && cap_g != nullptr &&
                    cudaGraphConditionalHandleCreate(&h_run, cap_g, 0, cudaGraphCondAssignDefault) == cudaSuccess) {
                    k_p2p_peer_wait_go<<<1, 32, 0, ps.stream>>>(ps.d_go_flag[grp], ps.d_seq[grp], dm, ps.d_abort,
                                                                (unsigned long long) h_run);
                    if (!add_peer_cond_if(ps.stream, ps.cond_stream, h_run, emit_experts, err)) {
                        cap_ok = false;
                        break;
                    }
                    used_cond = true;
                } else {
                    (void) cudaGetLastError();
                }
#endif
                if (!used_cond) {
                    k_p2p_peer_wait_go<<<1, 32, 0, ps.stream>>>(ps.d_go_flag[grp], ps.d_seq[grp], dm, ps.d_abort, 0ull);
                    emit_experts(ps.stream);
                }

                k_p2p_peer_push_signal<<<1, 256, 0, ps.stream>>>(ps.d_out, dm, gpu0_dst, gpu0_done,
                                                                 ps.d_seq[grp], ps.d_abort, n_embd);
            }
        }

        cudaGraph_t graph = nullptr;
        const cudaError_t ee = cudaStreamEndCapture(ps.stream, &graph);
        if (!cap_ok || ee != cudaSuccess || graph == nullptr) {
            if (graph) cudaGraphDestroy(graph);
            cudaGetLastError();
            if (err.empty()) err = std::string("P2pExpertPool: end peer capture failed: ") + cudaGetErrorString(ee);
            return false;
        }
        cudaGraphExec_t exec = nullptr;
        const cudaError_t ie = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
        cudaGraphDestroy(graph);
        if (ie != cudaSuccess || exec == nullptr) {
            cudaGetLastError();
            err = std::string("P2pExpertPool: instantiate peer graph failed: ") + cudaGetErrorString(ie);
            return false;
        }
        ps.execs[key] = exec;
    }
    return true;
}

bool P2pExpertPool::launch_peers(int T, int G, float* gpu0_dst_base, std::string& err) {
    if (!valid_) return true;
    const uint64_t key = graph_key(T, G, gpu0_dst_base);
    for (int p = 0; p < n_peers_; ++p) {
        PeerState& ps = peers_[p];
        auto it = ps.execs.find(key);
        if (it == ps.execs.end() || it->second == nullptr) {
            err = "P2pExpertPool: missing captured peer graph for window";
            return false;
        }
        OnDev on(ps.dev);
        if (!on.ok) { err = "P2pExpertPool: set peer device failed for launch"; return false; }
        const cudaError_t le = cudaGraphLaunch(it->second, ps.stream);
        if (le != cudaSuccess) {
            cudaGetLastError();
            err = std::string("P2pExpertPool: peer ") + std::to_string(ps.dev) + " graph launch failed: " + cudaGetErrorString(le);
            return false;
        }
    }
    return true;
}

void P2pExpertPool::release_waits() {
    const uint32_t one = 1u;
    if (d_abort_0_ != nullptr) {
        OnDev on0(primary_dev_);
        (void) cudaMemcpy(d_abort_0_, &one, sizeof(uint32_t), cudaMemcpyHostToDevice);
        cudaGetLastError();
    }
    for (int p = 0; p < n_peers_; ++p) {
        if (peers_[p].dev >= 0 && peers_[p].d_abort != nullptr) {
            OnDev on(peers_[p].dev);
            (void) cudaMemcpy(peers_[p].d_abort, &one, sizeof(uint32_t), cudaMemcpyHostToDevice);
            cudaGetLastError();
        }
    }
}

}  // namespace slender::core
