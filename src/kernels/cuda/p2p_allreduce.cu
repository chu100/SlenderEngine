// src/kernels/cuda/p2p_allreduce.cu - Portable CUDA PLX/PXB custom 1-shot & 2-shot P2P all-reduce,
// automatic non-P2P pinned-host staged fallback, vocab-parallel local argmax reduction, and HC sequence
// parallel reduce-scatter / all-gather.
//
// Strictly portable sm_80 / sm_89 / sm_120 CUDA (cudaDeviceEnablePeerAccess + __threadfence_system()).
// ZERO sm_100-only instructions (no multimem, no MNNVL, no tcgen05).
// Compiles cleanly under HIP (__HIPCC__) via host-staged fallback stubs.
#include "slender/kernels/p2p_allreduce.hpp"
#include "slender/kernels/bf16_bits.hpp"
#include "slender/kernels/f16_bits.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>

namespace slender::kernels {
namespace {

constexpr int kP2pBlocks = 16;
constexpr int kBlockThreads = 256;
constexpr int kArgmaxBlocks = 16;
constexpr int kArgmaxThreads = 256;
constexpr long long kSpinTimeoutCycles = 5000000000LL;

struct ScopedDevice {
    int prev = 0;
    bool restore = false;
    explicit ScopedDevice(int dev) {
        if (cudaGetDevice(&prev) == cudaSuccess && prev != dev) {
            cudaSetDevice(dev);
            restore = true;
        }
    }
    ~ScopedDevice() {
        if (restore) cudaSetDevice(prev);
    }
};

inline bool env_p2p_disabled() {
    if (const char* p = std::getenv("SLENDER_NO_P2P"); p != nullptr && std::atoi(p) != 0) return true;
    if (const char* p = std::getenv("SLENDER_PEER_NO_P2P"); p != nullptr && std::atoi(p) != 0) return true;
    return false;
}

inline int vec_elems_of(ReduceDtype dt) {
    return dt == ReduceDtype::F32 ? 4 : 8;
}

inline bool argmax_better_host(const LocalArgmax& a, const LocalArgmax& b) {
    const bool a_nan = std::isnan(a.val);
    const bool b_nan = std::isnan(b.val);
    if (a_nan && b_nan) return a.id < b.id;
    if (a_nan) return false;
    if (b_nan) return true;
    if (a.val != b.val) return a.val > b.val;
    return a.id < b.id;
}

// Host-side exact FP32 accumulation across `ngpu` pinned staging buffers into `bufs[0]`.
void host_reduce_inplace(void* const* bufs, int ngpu, size_t n_elems, ReduceDtype dt) {
    if (ngpu <= 1 || n_elems == 0) return;
    if (dt == ReduceDtype::F32) {
        float* dst = static_cast<float*>(bufs[0]);
        for (int r = 1; r < ngpu; ++r) {
            const float* src = static_cast<const float*>(bufs[r]);
            for (size_t i = 0; i < n_elems; ++i) dst[i] += src[i];
        }
    } else if (dt == ReduceDtype::F16) {
        uint16_t* dst = static_cast<uint16_t*>(bufs[0]);
        for (size_t i = 0; i < n_elems; ++i) {
            float acc = f32_from_f16(dst[i]);
            for (int r = 1; r < ngpu; ++r) {
                const uint16_t* src = static_cast<const uint16_t*>(bufs[r]);
                acc += f32_from_f16(src[i]);
            }
            dst[i] = f16_from_f32(acc);
        }
    } else {
        uint16_t* dst = static_cast<uint16_t*>(bufs[0]);
        for (size_t i = 0; i < n_elems; ++i) {
            float acc = f32_from_bf16(dst[i]);
            for (int r = 1; r < ngpu; ++r) {
                const uint16_t* src = static_cast<const uint16_t*>(bufs[r]);
                acc += f32_from_bf16(src[i]);
            }
            dst[i] = bf16_from_f32(acc);
        }
    }
}

void host_reduce_slice(void* const* src_bufs, int ngpu, void* dst_buf, int n_tokens, int inner_dim,
                       int col_lo, int col_hi, ReduceDtype dt) {
    const int shard_len = col_hi - col_lo;
    if (shard_len <= 0 || n_tokens <= 0) return;
    if (dt == ReduceDtype::F32) {
        float* dst = static_cast<float*>(dst_buf);
        for (int t = 0; t < n_tokens; ++t) {
            const size_t src_row = static_cast<size_t>(t) * inner_dim + col_lo;
            float* out_row = dst + static_cast<size_t>(t) * shard_len;
            const float* s0 = static_cast<const float*>(src_bufs[0]) + src_row;
            for (int c = 0; c < shard_len; ++c) out_row[c] = s0[c];
            for (int r = 1; r < ngpu; ++r) {
                const float* sr = static_cast<const float*>(src_bufs[r]) + src_row;
                for (int c = 0; c < shard_len; ++c) out_row[c] += sr[c];
            }
        }
    } else if (dt == ReduceDtype::F16) {
        uint16_t* dst = static_cast<uint16_t*>(dst_buf);
        for (int t = 0; t < n_tokens; ++t) {
            const size_t src_row = static_cast<size_t>(t) * inner_dim + col_lo;
            uint16_t* out_row = dst + static_cast<size_t>(t) * shard_len;
            for (int c = 0; c < shard_len; ++c) {
                float acc = 0.0f;
                for (int r = 0; r < ngpu; ++r) {
                    const uint16_t* sr = static_cast<const uint16_t*>(src_bufs[r]) + src_row;
                    acc += f32_from_f16(sr[c]);
                }
                out_row[c] = f16_from_f32(acc);
            }
        }
    } else {
        uint16_t* dst = static_cast<uint16_t*>(dst_buf);
        for (int t = 0; t < n_tokens; ++t) {
            const size_t src_row = static_cast<size_t>(t) * inner_dim + col_lo;
            uint16_t* out_row = dst + static_cast<size_t>(t) * shard_len;
            for (int c = 0; c < shard_len; ++c) {
                float acc = 0.0f;
                for (int r = 0; r < ngpu; ++r) {
                    const uint16_t* sr = static_cast<const uint16_t*>(src_bufs[r]) + src_row;
                    acc += f32_from_bf16(sr[c]);
                }
                out_row[c] = bf16_from_f32(acc);
            }
        }
    }
}

struct HostThreadBarrier {
    std::mutex mu;
    std::condition_variable cv;
    int arrived = 0;
    uint64_t generation = 0;

    void wait(int parties) {
        std::unique_lock<std::mutex> lk(mu);
        const uint64_t g = generation;
        if (++arrived == parties) {
            arrived = 0;
            ++generation;
            cv.notify_all();
        } else {
            cv.wait(lk, [&] { return generation != g; });
        }
    }
};

// ---- CUDA Device Kernels (portable sm_80 / sm_89 / sm_120, zero sm_100-only ops) ----
#if !defined(__HIPCC__)

__device__ __forceinline__ void p2p_nanosleep() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __nanosleep(32);
#endif
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    uint32_t v = *reinterpret_cast<const volatile uint32_t*>(p);
    __threadfence_system();
    return v;
#endif
}

__device__ __forceinline__ void st_release_sys_u32(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u32 [%0], %1;" : : "l"(p), "r"(v) : "memory");
#else
    __threadfence_system();
    *reinterpret_cast<volatile uint32_t*>(p) = v;
#endif
}

__device__ __forceinline__ uint4 ld_cv_u4(const uint4* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ uint2 ld_cv_u2(const uint2* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint2 v;
    asm volatile("ld.global.cv.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
#else
    return *p;
#endif
}

struct PeerPtrs {
    void* buf[kP2pMaxGpus][2];          // double-buffered P2P staging buffers
    uint32_t* start_flag[kP2pMaxGpus];  // [2][kP2pBlocks][kP2pMaxGpus]
    uint32_t* mid_flag[kP2pMaxGpus];    // [2][kP2pBlocks][kP2pMaxGpus] (2-shot phase 2)
    uint32_t* block_gen;                // [kP2pBlocks] local device monotonic counter (CUDA-Graph-safe)
    uint32_t* err_flag;                 // bit 0: barrier timeout
};

struct ArgmaxPeerPtrs {
    LocalArgmax* buf[kP2pMaxGpus][2];   // [kP2pMaxArgmaxTokens] per slot
    uint32_t* flag[kP2pMaxGpus];        // [2][kP2pMaxGpus]
    uint32_t* gen;                      // [1] local device monotonic counter (CUDA-Graph-safe)
    uint32_t* err_flag;                 // bit 0: barrier timeout
};

// Block-level P2P barrier using monotonic generation counter + __threadfence_system().
// Caller must have executed __threadfence_system(); __syncthreads(); before calling so every
// thread's prior stores to global memory are visible at system scope.
template <int NGPU>
__device__ __forceinline__ void p2p_block_barrier(uint32_t* const flags[kP2pMaxGpus], int rank,
                                                  uint32_t slot, int blk, uint32_t gen,
                                                  uint32_t* err_flag) {
    const size_t base = (static_cast<size_t>(slot) * kP2pBlocks + static_cast<size_t>(blk)) * kP2pMaxGpus;
    if (threadIdx.x < static_cast<unsigned>(NGPU) && static_cast<int>(threadIdx.x) != rank) {
        const int peer = static_cast<int>(threadIdx.x);
        st_release_sys_u32(flags[peer] + base + rank, gen);
        const uint32_t* my_flag = flags[rank] + base + peer;
        const long long t0 = clock64();
        while (static_cast<int32_t>(ld_acquire_sys_u32(my_flag) - gen) < 0) {
            if (clock64() - t0 > kSpinTimeoutCycles) {
                atomicOr(err_flag, 1u);
                break;
            }
            p2p_nanosleep();
        }
    }
    __syncthreads();
}

template <ReduceDtype DT>
__device__ __forceinline__ float load_scalar_f32(const void* base, size_t idx) {
    if constexpr (DT == ReduceDtype::F32) {
        return reinterpret_cast<const volatile float*>(base)[idx];
    } else if constexpr (DT == ReduceDtype::F16) {
        const uint16_t h = reinterpret_cast<const volatile uint16_t*>(base)[idx];
        return __half2float(__ushort_as_half(h));
    } else {
        const uint16_t h = reinterpret_cast<const volatile uint16_t*>(base)[idx];
        return f32_from_bf16(h);
    }
}

template <ReduceDtype DT>
__device__ __forceinline__ void store_scalar_f32(void* base, size_t idx, float v) {
    if constexpr (DT == ReduceDtype::F32) {
        reinterpret_cast<float*>(base)[idx] = v;
    } else if constexpr (DT == ReduceDtype::F16) {
        reinterpret_cast<uint16_t*>(base)[idx] = __half_as_ushort(__float2half_rn(v));
    } else {
        reinterpret_cast<uint16_t*>(base)[idx] = bf16_from_f32(v);
    }
}

template <ReduceDtype DT>
__device__ __forceinline__ uint4 load_u4_safe(const void* base, size_t vec_idx, bool aligned) {
    if (aligned) return reinterpret_cast<const uint4*>(base)[vec_idx];
    uint4 out;
    const uint8_t* src = reinterpret_cast<const uint8_t*>(base) + vec_idx * 16;
    uint32_t w[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        w[k] = static_cast<uint32_t>(src[k * 4 + 0]) |
               (static_cast<uint32_t>(src[k * 4 + 1]) << 8) |
               (static_cast<uint32_t>(src[k * 4 + 2]) << 16) |
               (static_cast<uint32_t>(src[k * 4 + 3]) << 24);
    }
    out.x = w[0];
    out.y = w[1];
    out.z = w[2];
    out.w = w[3];
    return out;
}

template <ReduceDtype DT>
__device__ __forceinline__ void store_u4_safe(void* base, size_t vec_idx, uint4 v, bool aligned) {
    if (aligned) {
        reinterpret_cast<uint4*>(base)[vec_idx] = v;
        return;
    }
    uint8_t* dst = reinterpret_cast<uint8_t*>(base) + vec_idx * 16;
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        dst[k * 4 + 0] = static_cast<uint8_t>(w[k] & 0xFFu);
        dst[k * 4 + 1] = static_cast<uint8_t>((w[k] >> 8) & 0xFFu);
        dst[k * 4 + 2] = static_cast<uint8_t>((w[k] >> 16) & 0xFFu);
        dst[k * 4 + 3] = static_cast<uint8_t>((w[k] >> 24) & 0xFFu);
    }
}

template <ReduceDtype DT>
__device__ __forceinline__ void unpack_u4(uint4 raw, float acc[8]) {
    if constexpr (DT == ReduceDtype::F32) {
        acc[0] = __uint_as_float(raw.x);
        acc[1] = __uint_as_float(raw.y);
        acc[2] = __uint_as_float(raw.z);
        acc[3] = __uint_as_float(raw.w);
    } else if constexpr (DT == ReduceDtype::F16) {
        const uint32_t ws[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&ws[k]));
            acc[2 * k + 0] = f.x;
            acc[2 * k + 1] = f.y;
        }
    } else {
        const uint32_t ws[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            acc[2 * k + 0] = f32_from_bf16(static_cast<uint16_t>(ws[k] & 0xFFFFu));
            acc[2 * k + 1] = f32_from_bf16(static_cast<uint16_t>(ws[k] >> 16));
        }
    }
}

template <ReduceDtype DT>
__device__ __forceinline__ void add_u4(uint4 raw, float acc[8]) {
    if constexpr (DT == ReduceDtype::F32) {
        acc[0] += __uint_as_float(raw.x);
        acc[1] += __uint_as_float(raw.y);
        acc[2] += __uint_as_float(raw.z);
        acc[3] += __uint_as_float(raw.w);
    } else if constexpr (DT == ReduceDtype::F16) {
        const uint32_t ws[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&ws[k]));
            acc[2 * k + 0] += f.x;
            acc[2 * k + 1] += f.y;
        }
    } else {
        const uint32_t ws[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            acc[2 * k + 0] += f32_from_bf16(static_cast<uint16_t>(ws[k] & 0xFFFFu));
            acc[2 * k + 1] += f32_from_bf16(static_cast<uint16_t>(ws[k] >> 16));
        }
    }
}

template <ReduceDtype DT>
__device__ __forceinline__ uint4 pack_u4(const float acc[8]) {
    uint4 out;
    if constexpr (DT == ReduceDtype::F32) {
        out.x = __float_as_uint(acc[0]);
        out.y = __float_as_uint(acc[1]);
        out.z = __float_as_uint(acc[2]);
        out.w = __float_as_uint(acc[3]);
    } else if constexpr (DT == ReduceDtype::F16) {
        uint32_t ws[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const __half2 h = __floats2half2_rn(acc[2 * k + 0], acc[2 * k + 1]);
            ws[k] = *reinterpret_cast<const uint32_t*>(&h);
        }
        out.x = ws[0];
        out.y = ws[1];
        out.z = ws[2];
        out.w = ws[3];
    } else {
        uint32_t ws[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t lo = static_cast<uint32_t>(bf16_from_f32(acc[2 * k + 0]));
            const uint32_t hi = static_cast<uint32_t>(bf16_from_f32(acc[2 * k + 1]));
            ws[k] = lo | (hi << 16);
        }
        out.x = ws[0];
        out.y = ws[1];
        out.z = ws[2];
        out.w = ws[3];
    }
    return out;
}

// -----------------------------------------------------------------------------
// 1-Shot P2P All-Reduce (bytes <= 256 KiB):
// Every rank stages its input into its P2P buffer, executes ONE block-level
// __threadfence_system() barrier, and directly loads + reduces all NGPU peers
// via 128-bit uint4/float4 loads in a single kernel launch.
// -----------------------------------------------------------------------------
template <ReduceDtype DT, int NGPU>
__global__ void __launch_bounds__(kBlockThreads)
k_p2p_allreduce_1shot(PeerPtrs p, int rank, const void* __restrict__ in, void* __restrict__ out,
                      size_t n_elems, bool in_aligned, bool out_aligned) {
    constexpr size_t kV = (DT == ReduceDtype::F32) ? 4u : 8u;
    const int blk = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ uint32_t s_gen;
    if (tid == 0) {
        const uint32_t g = p.block_gen[blk] + 1u;
        p.block_gen[blk] = g;
        s_gen = g;
    }
    __syncthreads();
    const uint32_t gen = s_gen;
    const uint32_t slot = gen & 1u;

    const size_t n_vecs = n_elems / kV;
    const size_t tail = n_elems - n_vecs * kV;
    const size_t v0 = (n_vecs * static_cast<size_t>(blk)) / static_cast<size_t>(gridDim.x);
    const size_t v1 = (n_vecs * static_cast<size_t>(blk + 1)) / static_cast<size_t>(gridDim.x);

    uint4* self_v = reinterpret_cast<uint4*>(p.buf[rank][slot]);
    for (size_t idx = v0 + tid; idx < v1; idx += kBlockThreads) {
        self_v[idx] = load_u4_safe<DT>(in, idx, in_aligned);
    }
    if (blk == 0 && static_cast<size_t>(tid) < tail) {
        const size_t ei = n_vecs * kV + static_cast<size_t>(tid);
        store_scalar_f32<DT>(p.buf[rank][slot], ei, load_scalar_f32<DT>(in, ei));
    }

    __threadfence_system();
    __syncthreads();
    p2p_block_barrier<NGPU>(p.start_flag, rank, slot, blk, gen, p.err_flag);

    for (size_t idx = v0 + tid; idx < v1; idx += kBlockThreads) {
        float acc[8];
        unpack_u4<DT>(self_v[idx], acc);
#pragma unroll
        for (int peer = 0; peer < NGPU; ++peer) {
            if (peer == rank) continue;
            const uint4* pv = reinterpret_cast<const uint4*>(p.buf[peer][slot]);
            add_u4<DT>(ld_cv_u4(pv + idx), acc);
        }
        store_u4_safe<DT>(out, idx, pack_u4<DT>(acc), out_aligned);
    }
    if (blk == 0 && static_cast<size_t>(tid) < tail) {
        const size_t ei = n_vecs * kV + static_cast<size_t>(tid);
        float acc = 0.0f;
#pragma unroll
        for (int peer = 0; peer < NGPU; ++peer) {
            acc += load_scalar_f32<DT>(p.buf[peer][slot], ei);
        }
        store_scalar_f32<DT>(out, ei, acc);
    }
}

// -----------------------------------------------------------------------------
// 2-Shot P2P Reduce-Scatter + All-Gather (bytes > 256 KiB):
// Phase 1: Each rank reduces ONLY its 1/NGPU slice from all peers (writing the
//          reduced slice to both local `out` and its own P2P buffer).
// Phase 2: Barrier, then each rank gathers the other (NGPU - 1) reduced slices
//          from peers into `out`. Halves PLX PCIe traffic for large tensors.
// -----------------------------------------------------------------------------
template <ReduceDtype DT, int NGPU>
__global__ void __launch_bounds__(kBlockThreads)
k_p2p_allreduce_2shot(PeerPtrs p, int rank, const void* __restrict__ in, void* __restrict__ out,
                      size_t n_elems, bool in_aligned, bool out_aligned) {
    constexpr size_t kV = (DT == ReduceDtype::F32) ? 4u : 8u;
    const int blk = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const size_t G = static_cast<size_t>(gridDim.x);

    __shared__ uint32_t s_gen;
    if (tid == 0) {
        const uint32_t g = p.block_gen[blk] + 1u;
        p.block_gen[blk] = g;
        s_gen = g;
    }
    __syncthreads();
    const uint32_t gen = s_gen;
    const uint32_t slot = gen & 1u;

    const size_t n_vecs = n_elems / kV;
    const size_t tail = n_elems - n_vecs * kV;

    auto sub_bounds = [&](int r, size_t& lo, size_t& hi) {
        const size_t slo = (n_vecs * static_cast<size_t>(r)) / static_cast<size_t>(NGPU);
        const size_t shi = (n_vecs * static_cast<size_t>(r + 1)) / static_cast<size_t>(NGPU);
        const size_t slen = shi - slo;
        lo = slo + (slen * static_cast<size_t>(blk)) / G;
        hi = slo + (slen * static_cast<size_t>(blk + 1)) / G;
    };

    uint4* self_v = reinterpret_cast<uint4*>(p.buf[rank][slot]);

    // Stage all NGPU slice sub-ranges belonging to this block `blk`.
#pragma unroll
    for (int r = 0; r < NGPU; ++r) {
        size_t lo, hi;
        sub_bounds(r, lo, hi);
        for (size_t idx = lo + tid; idx < hi; idx += kBlockThreads) {
            self_v[idx] = load_u4_safe<DT>(in, idx, in_aligned);
        }
    }
    if (blk == 0 && static_cast<size_t>(tid) < tail) {
        const size_t ei = n_vecs * kV + static_cast<size_t>(tid);
        store_scalar_f32<DT>(p.buf[rank][slot], ei, load_scalar_f32<DT>(in, ei));
    }

    __threadfence_system();
    __syncthreads();
    p2p_block_barrier<NGPU>(p.start_flag, rank, slot, blk, gen, p.err_flag);

    // Phase 1 (Reduce-Scatter): rank reduces ONLY its owned slice `rank`.
    {
        size_t lo, hi;
        sub_bounds(rank, lo, hi);
        for (size_t idx = lo + tid; idx < hi; idx += kBlockThreads) {
            float acc[8];
            unpack_u4<DT>(self_v[idx], acc);
#pragma unroll
            for (int peer = 0; peer < NGPU; ++peer) {
                if (peer == rank) continue;
                const uint4* pv = reinterpret_cast<const uint4*>(p.buf[peer][slot]);
                add_u4<DT>(ld_cv_u4(pv + idx), acc);
            }
            const uint4 res = pack_u4<DT>(acc);
            self_v[idx] = res;
            store_u4_safe<DT>(out, idx, res, out_aligned);
        }
        if (blk == 0 && rank == 0 && static_cast<size_t>(tid) < tail) {
            const size_t ei = n_vecs * kV + static_cast<size_t>(tid);
            float acc = 0.0f;
#pragma unroll
            for (int peer = 0; peer < NGPU; ++peer) {
                acc += load_scalar_f32<DT>(p.buf[peer][slot], ei);
            }
            store_scalar_f32<DT>(p.buf[0][slot], ei, acc);
            store_scalar_f32<DT>(out, ei, acc);
        }
    }

    __threadfence_system();
    __syncthreads();
    p2p_block_barrier<NGPU>(p.mid_flag, rank, slot, blk, gen, p.err_flag);

    // Phase 2 (All-Gather): pull the other (NGPU - 1) reduced slices from peers.
#pragma unroll
    for (int r = 0; r < NGPU; ++r) {
        if (r == rank) continue;
        size_t lo, hi;
        sub_bounds(r, lo, hi);
        const uint4* pv = reinterpret_cast<const uint4*>(p.buf[r][slot]);
        for (size_t idx = lo + tid; idx < hi; idx += kBlockThreads) {
            store_u4_safe<DT>(out, idx, ld_cv_u4(pv + idx), out_aligned);
        }
    }
    if (blk == 0 && rank != 0 && static_cast<size_t>(tid) < tail) {
        const size_t ei = n_vecs * kV + static_cast<size_t>(tid);
        store_scalar_f32<DT>(out, ei, load_scalar_f32<DT>(p.buf[0][slot], ei));
    }
}

// -----------------------------------------------------------------------------
// HC Sequence Parallel P2P Reduce-Scatter & All-Gather:
// Partitions inner_dim (= hc_streams * hidden_dim) into NGPU shards per token.
// On 4 GPUs with 4-stream HC, each GPU owns 1 stream (N vs 4*N -> 4x savings).
// -----------------------------------------------------------------------------
struct HcShardTable {
    int col_lo[kP2pMaxGpus];
    int col_hi[kP2pMaxGpus];
    size_t pack_vec_off[kP2pMaxGpus];  // vector offset in staging buf when vectorized
    size_t pack_elem_off[kP2pMaxGpus]; // element offset in staging buf when scalar
};

template <ReduceDtype DT, int NGPU>
__global__ void __launch_bounds__(kBlockThreads)
k_p2p_hc_reduce_scatter(PeerPtrs p, int rank, const void* __restrict__ in, void* __restrict__ shard_out,
                        int n_tokens, int inner_dim, HcShardTable tab, bool vec_path,
                        bool in_aligned, bool out_aligned) {
    constexpr int kV = (DT == ReduceDtype::F32) ? 4 : 8;
    const int blk = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const size_t G = static_cast<size_t>(gridDim.x);

    __shared__ uint32_t s_gen;
    if (tid == 0) {
        const uint32_t g = p.block_gen[blk] + 1u;
        p.block_gen[blk] = g;
        s_gen = g;
    }
    __syncthreads();
    const uint32_t gen = s_gen;
    const uint32_t slot = gen & 1u;

    if (vec_path) {
        const size_t inner_v = static_cast<size_t>(inner_dim / kV);
        uint4* self_v = reinterpret_cast<uint4*>(p.buf[rank][slot]);
        // Stage each destination rank's shard contiguously in `self_v`.
#pragma unroll
        for (int r = 0; r < NGPU; ++r) {
            const size_t clo_v = static_cast<size_t>(tab.col_lo[r] / kV);
            const size_t slen_v = static_cast<size_t>((tab.col_hi[r] - tab.col_lo[r]) / kV);
            const size_t total_v = static_cast<size_t>(n_tokens) * slen_v;
            const size_t lo = (total_v * static_cast<size_t>(blk)) / G;
            const size_t hi = (total_v * static_cast<size_t>(blk + 1)) / G;
            const size_t base_v = tab.pack_vec_off[r];
            for (size_t e = lo + tid; e < hi; e += kBlockThreads) {
                const size_t t = e / slen_v;
                const size_t c = e - t * slen_v;
                self_v[base_v + e] = load_u4_safe<DT>(in, t * inner_v + clo_v + c, in_aligned);
            }
        }
        __threadfence_system();
        __syncthreads();
        p2p_block_barrier<NGPU>(p.start_flag, rank, slot, blk, gen, p.err_flag);

        // Reduce ONLY rank `rank`'s contiguous shard from all peers into `shard_out`.
        const size_t my_slen_v = static_cast<size_t>((tab.col_hi[rank] - tab.col_lo[rank]) / kV);
        const size_t my_total_v = static_cast<size_t>(n_tokens) * my_slen_v;
        const size_t lo = (my_total_v * static_cast<size_t>(blk)) / G;
        const size_t hi = (my_total_v * static_cast<size_t>(blk + 1)) / G;
        const size_t my_base_v = tab.pack_vec_off[rank];
        for (size_t e = lo + tid; e < hi; e += kBlockThreads) {
            float acc[8];
            unpack_u4<DT>(self_v[my_base_v + e], acc);
#pragma unroll
            for (int peer = 0; peer < NGPU; ++peer) {
                if (peer == rank) continue;
                const uint4* pv = reinterpret_cast<const uint4*>(p.buf[peer][slot]);
                add_u4<DT>(ld_cv_u4(pv + my_base_v + e), acc);
            }
            store_u4_safe<DT>(shard_out, e, pack_u4<DT>(acc), out_aligned);
        }
    } else {
        // General scalar fallback for arbitrary non-vector-aligned inner_dim.
#pragma unroll
        for (int r = 0; r < NGPU; ++r) {
            const size_t clo = static_cast<size_t>(tab.col_lo[r]);
            const size_t slen = static_cast<size_t>(tab.col_hi[r] - tab.col_lo[r]);
            const size_t total_e = static_cast<size_t>(n_tokens) * slen;
            const size_t lo = (total_e * static_cast<size_t>(blk)) / G;
            const size_t hi = (total_e * static_cast<size_t>(blk + 1)) / G;
            const size_t base_e = tab.pack_elem_off[r];
            for (size_t e = lo + tid; e < hi; e += kBlockThreads) {
                const size_t t = e / slen;
                const size_t c = e - t * slen;
                store_scalar_f32<DT>(p.buf[rank][slot], base_e + e,
                                     load_scalar_f32<DT>(in, t * static_cast<size_t>(inner_dim) + clo + c));
            }
        }
        __threadfence_system();
        __syncthreads();
        p2p_block_barrier<NGPU>(p.start_flag, rank, slot, blk, gen, p.err_flag);

        const size_t my_slen = static_cast<size_t>(tab.col_hi[rank] - tab.col_lo[rank]);
        const size_t my_total = static_cast<size_t>(n_tokens) * my_slen;
        const size_t lo = (my_total * static_cast<size_t>(blk)) / G;
        const size_t hi = (my_total * static_cast<size_t>(blk + 1)) / G;
        const size_t my_base = tab.pack_elem_off[rank];
        for (size_t e = lo + tid; e < hi; e += kBlockThreads) {
            float acc = 0.0f;
#pragma unroll
            for (int peer = 0; peer < NGPU; ++peer) {
                acc += load_scalar_f32<DT>(p.buf[peer][slot], my_base + e);
            }
            store_scalar_f32<DT>(shard_out, e, acc);
        }
    }
}

template <ReduceDtype DT, int NGPU>
__global__ void __launch_bounds__(kBlockThreads)
k_p2p_hc_all_gather(PeerPtrs p, int rank, const void* __restrict__ shard_in, void* __restrict__ full_out,
                    int n_tokens, int inner_dim, HcShardTable tab, bool vec_path,
                    bool in_aligned, bool out_aligned) {
    constexpr int kV = (DT == ReduceDtype::F32) ? 4 : 8;
    const int blk = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const size_t G = static_cast<size_t>(gridDim.x);

    __shared__ uint32_t s_gen;
    if (tid == 0) {
        const uint32_t g = p.block_gen[blk] + 1u;
        p.block_gen[blk] = g;
        s_gen = g;
    }
    __syncthreads();
    const uint32_t gen = s_gen;
    const uint32_t slot = gen & 1u;

    if (vec_path) {
        const size_t inner_v = static_cast<size_t>(inner_dim / kV);
        const size_t my_clo_v = static_cast<size_t>(tab.col_lo[rank] / kV);
        const size_t my_slen_v = static_cast<size_t>((tab.col_hi[rank] - tab.col_lo[rank]) / kV);
        const size_t my_total_v = static_cast<size_t>(n_tokens) * my_slen_v;
        const size_t my_lo = (my_total_v * static_cast<size_t>(blk)) / G;
        const size_t my_hi = (my_total_v * static_cast<size_t>(blk + 1)) / G;

        uint4* self_v = reinterpret_cast<uint4*>(p.buf[rank][slot]);
        for (size_t e = my_lo + tid; e < my_hi; e += kBlockThreads) {
            const uint4 v = load_u4_safe<DT>(shard_in, e, in_aligned);
            self_v[e] = v;
            const size_t t = e / my_slen_v;
            const size_t c = e - t * my_slen_v;
            store_u4_safe<DT>(full_out, t * inner_v + my_clo_v + c, v, out_aligned);
        }

        __threadfence_system();
        __syncthreads();
        p2p_block_barrier<NGPU>(p.start_flag, rank, slot, blk, gen, p.err_flag);

#pragma unroll
        for (int peer = 0; peer < NGPU; ++peer) {
            if (peer == rank) continue;
            const size_t clo_v = static_cast<size_t>(tab.col_lo[peer] / kV);
            const size_t slen_v = static_cast<size_t>((tab.col_hi[peer] - tab.col_lo[peer]) / kV);
            const size_t total_v = static_cast<size_t>(n_tokens) * slen_v;
            const size_t lo = (total_v * static_cast<size_t>(blk)) / G;
            const size_t hi = (total_v * static_cast<size_t>(blk + 1)) / G;
            const uint4* pv = reinterpret_cast<const uint4*>(p.buf[peer][slot]);
            for (size_t e = lo + tid; e < hi; e += kBlockThreads) {
                const size_t t = e / slen_v;
                const size_t c = e - t * slen_v;
                store_u4_safe<DT>(full_out, t * inner_v + clo_v + c, ld_cv_u4(pv + e), out_aligned);
            }
        }
    } else {
        const size_t my_clo = static_cast<size_t>(tab.col_lo[rank]);
        const size_t my_slen = static_cast<size_t>(tab.col_hi[rank] - tab.col_lo[rank]);
        const size_t my_total = static_cast<size_t>(n_tokens) * my_slen;
        const size_t my_lo = (my_total * static_cast<size_t>(blk)) / G;
        const size_t my_hi = (my_total * static_cast<size_t>(blk + 1)) / G;
        for (size_t e = my_lo + tid; e < my_hi; e += kBlockThreads) {
            const float v = load_scalar_f32<DT>(shard_in, e);
            store_scalar_f32<DT>(p.buf[rank][slot], e, v);
            const size_t t = e / my_slen;
            const size_t c = e - t * my_slen;
            store_scalar_f32<DT>(full_out, t * static_cast<size_t>(inner_dim) + my_clo + c, v);
        }

        __threadfence_system();
        __syncthreads();
        p2p_block_barrier<NGPU>(p.start_flag, rank, slot, blk, gen, p.err_flag);

#pragma unroll
        for (int peer = 0; peer < NGPU; ++peer) {
            if (peer == rank) continue;
            const size_t clo = static_cast<size_t>(tab.col_lo[peer]);
            const size_t slen = static_cast<size_t>(tab.col_hi[peer] - tab.col_lo[peer]);
            const size_t total_e = static_cast<size_t>(n_tokens) * slen;
            const size_t lo = (total_e * static_cast<size_t>(blk)) / G;
            const size_t hi = (total_e * static_cast<size_t>(blk + 1)) / G;
            for (size_t e = lo + tid; e < hi; e += kBlockThreads) {
                const float v = load_scalar_f32<DT>(p.buf[peer][slot], e);
                const size_t t = e / slen;
                const size_t c = e - t * slen;
                store_scalar_f32<DT>(full_out, t * static_cast<size_t>(inner_dim) + clo + c, v);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Vocab-Parallel Local Argmax Reduction (8 B/tok exchanged across GPUs)
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t float_to_order_key(float v) {
    if (isnan(v)) v = -INFINITY;
    if (v == 0.0f) v = 0.0f;
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float order_key_to_float(uint32_t k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k);
}

__device__ __forceinline__ bool argmax_better_dev(LocalArgmax a, LocalArgmax b) {
    const bool a_nan = isnan(a.val);
    const bool b_nan = isnan(b.val);
    if (a_nan && b_nan) return a.id < b.id;
    if (a_nan) return false;
    if (b_nan) return true;
    if (a.val != b.val) return a.val > b.val;
    return a.id < b.id;
}

template <ReduceDtype DT>
__global__ void __launch_bounds__(kArgmaxThreads)
k_local_argmax_shard(const void* __restrict__ logits, int v_len, unsigned long long* __restrict__ keys) {
    const int t = static_cast<int>(blockIdx.y);
    if (v_len <= 0) return;
    const int chunk = (v_len + kArgmaxBlocks - 1) / kArgmaxBlocks;
    const int i0 = static_cast<int>(blockIdx.x) * chunk;
    const int i1 = min(v_len, i0 + chunk);
    const size_t row_off = static_cast<size_t>(t) * static_cast<size_t>(v_len);

    unsigned long long best = 0ull;
    for (int i = i0 + static_cast<int>(threadIdx.x); i < i1; i += kArgmaxThreads) {
        const float v = load_scalar_f32<DT>(logits, row_off + static_cast<size_t>(i));
        const unsigned long long k = (static_cast<unsigned long long>(float_to_order_key(v)) << 32) |
                                     static_cast<unsigned long long>(~static_cast<uint32_t>(i));
        if (k > best) best = k;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const unsigned long long ok = __shfl_xor_sync(0xFFFFFFFFu, best, o);
        if (ok > best) best = ok;
    }
    if ((threadIdx.x & 31) == 0 && best > 0ull) {
        atomicMax(&keys[t], best);
    }
}

__global__ void __launch_bounds__(64)
k_local_argmax_decode(unsigned long long* __restrict__ keys, int n_tokens, int v_lo, int v_len,
                      LocalArgmax* __restrict__ out_local) {
    for (int t = static_cast<int>(threadIdx.x); t < n_tokens; t += static_cast<int>(blockDim.x)) {
        const unsigned long long k = keys[t];
        keys[t] = 0ull;
        if (v_len <= 0 || k == 0ull) {
            out_local[t] = LocalArgmax{-INFINITY, INT_MAX};
        } else {
            const float val = order_key_to_float(static_cast<uint32_t>(k >> 32));
            const int32_t local_idx = static_cast<int32_t>(~static_cast<uint32_t>(k));
            out_local[t] = LocalArgmax{val, v_lo + local_idx};
        }
    }
}

// Single-block P2P reduction of NGPU x LocalArgmax (8 B/tok), CUDA-Graph-safe.
template <int NGPU>
__global__ void __launch_bounds__(64)
k_p2p_argmax_reduce(ArgmaxPeerPtrs p, int rank, unsigned long long* __restrict__ keys,
                    const LocalArgmax* __restrict__ direct_local, int n_tokens, int v_lo, int v_len,
                    int32_t* __restrict__ out_ids, float* __restrict__ out_vals) {
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ uint32_t s_gen;
    if (tid == 0) {
        const uint32_t g = p.gen[0] + 1u;
        p.gen[0] = g;
        s_gen = g;
    }
    __syncthreads();
    const uint32_t gen = s_gen;
    const uint32_t slot = gen & 1u;

    LocalArgmax* self_buf = p.buf[rank][slot];
    for (int t = tid; t < n_tokens; t += static_cast<int>(blockDim.x)) {
        LocalArgmax cur;
        if (direct_local) {
            cur = direct_local[t];
        } else {
            const unsigned long long k = keys[t];
            keys[t] = 0ull;
            if (v_len <= 0 || k == 0ull) {
                cur = LocalArgmax{-INFINITY, INT_MAX};
            } else {
                const float val = order_key_to_float(static_cast<uint32_t>(k >> 32));
                const int32_t local_idx = static_cast<int32_t>(~static_cast<uint32_t>(k));
                cur = LocalArgmax{val, v_lo + local_idx};
            }
        }
        self_buf[t] = cur;
    }

    __threadfence_system();
    __syncthreads();

    // 1-block P2P barrier across NGPU peers.
    const size_t fbase = static_cast<size_t>(slot) * kP2pMaxGpus;
    if (tid < NGPU && tid != rank) {
        st_release_sys_u32(p.flag[tid] + fbase + rank, gen);
        const uint32_t* my_flag = p.flag[rank] + fbase + tid;
        const long long t0 = clock64();
        while (static_cast<int32_t>(ld_acquire_sys_u32(my_flag) - gen) < 0) {
            if (clock64() - t0 > kSpinTimeoutCycles) {
                atomicOr(p.err_flag, 1u);
                break;
            }
            p2p_nanosleep();
        }
    }
    __syncthreads();

    // Each thread reduces NGPU x 8-byte LocalArgmax structs for its token(s).
    for (int t = tid; t < n_tokens; t += static_cast<int>(blockDim.x)) {
        LocalArgmax best = self_buf[t];
#pragma unroll
        for (int peer = 0; peer < NGPU; ++peer) {
            if (peer == rank) continue;
            const uint2 raw = ld_cv_u2(reinterpret_cast<const uint2*>(p.buf[peer][slot] + t));
            LocalArgmax cand;
            cand.val = __uint_as_float(raw.x);
            cand.id = static_cast<int32_t>(raw.y);
            if (argmax_better_dev(cand, best)) best = cand;
        }
        if (out_ids) out_ids[t] = best.id;
        if (out_vals) out_vals[t] = best.val;
    }
}

#endif  // !defined(__HIPCC__)

}  // namespace

// =============================================================================
// P2pAllReduceContext::Impl
// =============================================================================
struct P2pAllReduceContext::Impl {
    bool initialized = false;
    bool uses_p2p = false;
    int ngpu = 0;
    size_t max_bytes = 0;
    size_t two_shot_threshold = kP2pTwoShotThresholdBytes;
    slender::core::P2PMatrix matrix;

    // P2P direct device resources (allocated when uses_p2p == true, CUDA only).
    void* dev_buf[kP2pMaxGpus][2] = {};
    uint32_t* dev_start_flag[kP2pMaxGpus] = {};
    uint32_t* dev_mid_flag[kP2pMaxGpus] = {};
    uint32_t* dev_block_gen[kP2pMaxGpus] = {};
    uint32_t* dev_err_flag[kP2pMaxGpus] = {};

    // Argmax device scratch (allocated on every GPU for both P2P and host-staged paths).
    unsigned long long* dev_argmax_keys[kP2pMaxGpus] = {};
    LocalArgmax* dev_argmax_buf[kP2pMaxGpus][2] = {};
    uint32_t* dev_argmax_flag[kP2pMaxGpus] = {};
    uint32_t* dev_argmax_gen[kP2pMaxGpus] = {};
    int32_t* dev_argmax_r0_ids = nullptr;
    float* dev_argmax_r0_vals = nullptr;

    // Automatic non-P2P pinned host staging buffers (cudaHostAllocPortable).
    void* host_buf[kP2pMaxGpus] = {};
    void* host_aux = nullptr;
    LocalArgmax* host_argmax[kP2pMaxGpus] = {};
    int32_t* host_argmax_ids = nullptr;
    float* host_argmax_vals = nullptr;

    // Thread barrier for multi-threaded `all_reduce_rank` on the non-P2P host fallback path.
    HostThreadBarrier rank_barrier;

    ~Impl() { release(); }

    void release() {
        for (int r = 0; r < kP2pMaxGpus; ++r) {
            if (r < static_cast<int>(matrix.devs.size())) {
                ScopedDevice on(matrix.devs[r]);
                for (int s = 0; s < 2; ++s) {
                    if (dev_buf[r][s]) { cudaFree(dev_buf[r][s]); dev_buf[r][s] = nullptr; }
                    if (dev_argmax_buf[r][s]) { cudaFree(dev_argmax_buf[r][s]); dev_argmax_buf[r][s] = nullptr; }
                }
                if (dev_start_flag[r]) { cudaFree(dev_start_flag[r]); dev_start_flag[r] = nullptr; }
                if (dev_mid_flag[r]) { cudaFree(dev_mid_flag[r]); dev_mid_flag[r] = nullptr; }
                if (dev_block_gen[r]) { cudaFree(dev_block_gen[r]); dev_block_gen[r] = nullptr; }
                if (dev_err_flag[r]) { cudaFree(dev_err_flag[r]); dev_err_flag[r] = nullptr; }
                if (dev_argmax_keys[r]) { cudaFree(dev_argmax_keys[r]); dev_argmax_keys[r] = nullptr; }
                if (dev_argmax_flag[r]) { cudaFree(dev_argmax_flag[r]); dev_argmax_flag[r] = nullptr; }
                if (dev_argmax_gen[r]) { cudaFree(dev_argmax_gen[r]); dev_argmax_gen[r] = nullptr; }
                if (r == 0) {
                    if (dev_argmax_r0_ids) { cudaFree(dev_argmax_r0_ids); dev_argmax_r0_ids = nullptr; }
                    if (dev_argmax_r0_vals) { cudaFree(dev_argmax_r0_vals); dev_argmax_r0_vals = nullptr; }
                }
            }
            if (host_buf[r]) { cudaFreeHost(host_buf[r]); host_buf[r] = nullptr; }
            if (host_argmax[r]) { cudaFreeHost(host_argmax[r]); host_argmax[r] = nullptr; }
        }
        if (host_aux) { cudaFreeHost(host_aux); host_aux = nullptr; }
        if (host_argmax_ids) { cudaFreeHost(host_argmax_ids); host_argmax_ids = nullptr; }
        if (host_argmax_vals) { cudaFreeHost(host_argmax_vals); host_argmax_vals = nullptr; }
        initialized = false;
        uses_p2p = false;
        ngpu = 0;
        max_bytes = 0;
        matrix = {};
    }

    bool alloc_host_staging() {
        for (int r = 0; r < ngpu; ++r) {
            if (!host_buf[r]) {
                if (cudaHostAlloc(&host_buf[r], max_bytes, cudaHostAllocPortable) != cudaSuccess) {
                    cudaGetLastError();
                    return false;
                }
            }
            if (!host_argmax[r]) {
                if (cudaHostAlloc(reinterpret_cast<void**>(&host_argmax[r]),
                                  static_cast<size_t>(kP2pMaxArgmaxTokens) * sizeof(LocalArgmax),
                                  cudaHostAllocPortable) != cudaSuccess) {
                    cudaGetLastError();
                    return false;
                }
            }
        }
        if (!host_aux) {
            if (cudaHostAlloc(&host_aux, max_bytes, cudaHostAllocPortable) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
        }
        if (!host_argmax_ids) {
            if (cudaHostAlloc(reinterpret_cast<void**>(&host_argmax_ids),
                              static_cast<size_t>(kP2pMaxArgmaxTokens) * sizeof(int32_t),
                              cudaHostAllocPortable) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
        }
        if (!host_argmax_vals) {
            if (cudaHostAlloc(reinterpret_cast<void**>(&host_argmax_vals),
                              static_cast<size_t>(kP2pMaxArgmaxTokens) * sizeof(float),
                              cudaHostAllocPortable) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
        }
        return true;
    }

    bool alloc_argmax_dev_local() {
#if !defined(__HIPCC__)
        for (int r = 0; r < ngpu; ++r) {
            ScopedDevice on(matrix.devs[r]);
            if (!dev_argmax_keys[r]) {
                const size_t kb = static_cast<size_t>(kP2pMaxArgmaxTokens) * sizeof(unsigned long long);
                if (cudaMalloc(&dev_argmax_keys[r], kb) != cudaSuccess ||
                    cudaMemset(dev_argmax_keys[r], 0, kb) != cudaSuccess) {
                    cudaGetLastError();
                    return false;
                }
            }
            if (!dev_argmax_buf[r][0]) {
                const size_t ab = static_cast<size_t>(kP2pMaxArgmaxTokens) * sizeof(LocalArgmax);
                if (cudaMalloc(&dev_argmax_buf[r][0], ab) != cudaSuccess) {
                    cudaGetLastError();
                    return false;
                }
            }
        }
#endif
        return true;
    }

    bool alloc_p2p_device_buffers() {
#if defined(__HIPCC__)
        return false;
#else
        const size_t flag_bytes = static_cast<size_t>(2) * kP2pBlocks * kP2pMaxGpus * sizeof(uint32_t);
        const size_t gen_bytes = static_cast<size_t>(kP2pBlocks) * sizeof(uint32_t);
        const size_t arg_buf_bytes = static_cast<size_t>(kP2pMaxArgmaxTokens) * sizeof(LocalArgmax);
        const size_t arg_flag_bytes = static_cast<size_t>(2) * kP2pMaxGpus * sizeof(uint32_t);

        for (int r = 0; r < ngpu; ++r) {
            ScopedDevice on(matrix.devs[r]);
            for (int s = 0; s < 2; ++s) {
                if (cudaMalloc(&dev_buf[r][s], max_bytes) != cudaSuccess) { cudaGetLastError(); return false; }
                if (!dev_argmax_buf[r][s]) {
                    if (cudaMalloc(&dev_argmax_buf[r][s], arg_buf_bytes) != cudaSuccess) {
                        cudaGetLastError();
                        return false;
                    }
                }
            }
            if (cudaMalloc(&dev_start_flag[r], flag_bytes) != cudaSuccess ||
                cudaMemset(dev_start_flag[r], 0, flag_bytes) != cudaSuccess ||
                cudaMalloc(&dev_mid_flag[r], flag_bytes) != cudaSuccess ||
                cudaMemset(dev_mid_flag[r], 0, flag_bytes) != cudaSuccess ||
                cudaMalloc(&dev_block_gen[r], gen_bytes) != cudaSuccess ||
                cudaMemset(dev_block_gen[r], 0, gen_bytes) != cudaSuccess ||
                cudaMalloc(&dev_err_flag[r], sizeof(uint32_t)) != cudaSuccess ||
                cudaMemset(dev_err_flag[r], 0, sizeof(uint32_t)) != cudaSuccess ||
                cudaMalloc(&dev_argmax_flag[r], arg_flag_bytes) != cudaSuccess ||
                cudaMemset(dev_argmax_flag[r], 0, arg_flag_bytes) != cudaSuccess ||
                cudaMalloc(&dev_argmax_gen[r], sizeof(uint32_t)) != cudaSuccess ||
                cudaMemset(dev_argmax_gen[r], 0, sizeof(uint32_t)) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            if (r == 0) {
                if (cudaMalloc(&dev_argmax_r0_ids, static_cast<size_t>(kP2pMaxArgmaxTokens) * sizeof(int32_t)) != cudaSuccess ||
                    cudaMalloc(&dev_argmax_r0_vals, static_cast<size_t>(kP2pMaxArgmaxTokens) * sizeof(float)) != cudaSuccess) {
                    cudaGetLastError();
                    return false;
                }
            }
        }
        return true;
#endif
    }

    void free_p2p_device_buffers_only() {
        for (int r = 0; r < ngpu; ++r) {
            ScopedDevice on(matrix.devs[r]);
            for (int s = 0; s < 2; ++s) {
                if (dev_buf[r][s]) { cudaFree(dev_buf[r][s]); dev_buf[r][s] = nullptr; }
            }
            if (dev_argmax_buf[r][1]) { cudaFree(dev_argmax_buf[r][1]); dev_argmax_buf[r][1] = nullptr; }
            if (dev_start_flag[r]) { cudaFree(dev_start_flag[r]); dev_start_flag[r] = nullptr; }
            if (dev_mid_flag[r]) { cudaFree(dev_mid_flag[r]); dev_mid_flag[r] = nullptr; }
            if (dev_block_gen[r]) { cudaFree(dev_block_gen[r]); dev_block_gen[r] = nullptr; }
            if (dev_err_flag[r]) { cudaFree(dev_err_flag[r]); dev_err_flag[r] = nullptr; }
            if (dev_argmax_flag[r]) { cudaFree(dev_argmax_flag[r]); dev_argmax_flag[r] = nullptr; }
            if (dev_argmax_gen[r]) { cudaFree(dev_argmax_gen[r]); dev_argmax_gen[r] = nullptr; }
            if (r == 0) {
                if (dev_argmax_r0_ids) { cudaFree(dev_argmax_r0_ids); dev_argmax_r0_ids = nullptr; }
                if (dev_argmax_r0_vals) { cudaFree(dev_argmax_r0_vals); dev_argmax_r0_vals = nullptr; }
            }
        }
    }

#if !defined(__HIPCC__)
    PeerPtrs make_peer_ptrs(int rank) const {
        PeerPtrs p{};
        for (int r = 0; r < ngpu; ++r) {
            p.buf[r][0] = dev_buf[r][0];
            p.buf[r][1] = dev_buf[r][1];
            p.start_flag[r] = dev_start_flag[r];
            p.mid_flag[r] = dev_mid_flag[r];
        }
        p.block_gen = dev_block_gen[rank];
        p.err_flag = dev_err_flag[rank];
        return p;
    }

    ArgmaxPeerPtrs make_argmax_peer_ptrs(int rank) const {
        ArgmaxPeerPtrs p{};
        for (int r = 0; r < ngpu; ++r) {
            p.buf[r][0] = dev_argmax_buf[r][0];
            p.buf[r][1] = dev_argmax_buf[r][1];
            p.flag[r] = dev_argmax_flag[r];
        }
        p.gen = dev_argmax_gen[rank];
        p.err_flag = dev_err_flag[rank];
        return p;
    }

    template <ReduceDtype DT>
    void launch_p2p_allreduce_rank_dt(int rank, const void* in, void* out, size_t n_elems,
                                      bool two_shot, cudaStream_t st) const {
        const PeerPtrs p = make_peer_ptrs(rank);
        const bool in_al = (reinterpret_cast<uintptr_t>(in) & 15u) == 0;
        const bool out_al = (reinterpret_cast<uintptr_t>(out) & 15u) == 0;
        if (two_shot) {
            switch (ngpu) {
                case 2: k_p2p_allreduce_2shot<DT, 2><<<kP2pBlocks, kBlockThreads, 0, st>>>(p, rank, in, out, n_elems, in_al, out_al); break;
                case 3: k_p2p_allreduce_2shot<DT, 3><<<kP2pBlocks, kBlockThreads, 0, st>>>(p, rank, in, out, n_elems, in_al, out_al); break;
                case 4: k_p2p_allreduce_2shot<DT, 4><<<kP2pBlocks, kBlockThreads, 0, st>>>(p, rank, in, out, n_elems, in_al, out_al); break;
                default: break;
            }
        } else {
            switch (ngpu) {
                case 2: k_p2p_allreduce_1shot<DT, 2><<<kP2pBlocks, kBlockThreads, 0, st>>>(p, rank, in, out, n_elems, in_al, out_al); break;
                case 3: k_p2p_allreduce_1shot<DT, 3><<<kP2pBlocks, kBlockThreads, 0, st>>>(p, rank, in, out, n_elems, in_al, out_al); break;
                case 4: k_p2p_allreduce_1shot<DT, 4><<<kP2pBlocks, kBlockThreads, 0, st>>>(p, rank, in, out, n_elems, in_al, out_al); break;
                default: break;
            }
        }
    }

    void launch_p2p_allreduce_rank(int rank, const void* in, void* out, size_t n_elems,
                                   ReduceDtype dtype, bool two_shot, cudaStream_t st) const {
        switch (dtype) {
            case ReduceDtype::F32:  launch_p2p_allreduce_rank_dt<ReduceDtype::F32>(rank, in, out, n_elems, two_shot, st); break;
            case ReduceDtype::F16:  launch_p2p_allreduce_rank_dt<ReduceDtype::F16>(rank, in, out, n_elems, two_shot, st); break;
            case ReduceDtype::BF16: launch_p2p_allreduce_rank_dt<ReduceDtype::BF16>(rank, in, out, n_elems, two_shot, st); break;
        }
    }

    template <ReduceDtype DT>
    void launch_p2p_hc_rs_dt(int rank, const void* in, void* shard_out, int n_tokens, int inner_dim,
                             const HcShardTable& tab, bool vec_path, cudaStream_t st) const {
        const PeerPtrs p = make_peer_ptrs(rank);
        const bool in_al = (reinterpret_cast<uintptr_t>(in) & 15u) == 0;
        const bool out_al = (reinterpret_cast<uintptr_t>(shard_out) & 15u) == 0;
        switch (ngpu) {
            case 2: k_p2p_hc_reduce_scatter<DT, 2><<<kP2pBlocks, kBlockThreads, 0, st>>>(p, rank, in, shard_out, n_tokens, inner_dim, tab, vec_path, in_al, out_al); break;
            case 3: k_p2p_hc_reduce_scatter<DT, 3><<<kP2pBlocks, kBlockThreads, 0, st>>>(p, rank, in, shard_out, n_tokens, inner_dim, tab, vec_path, in_al, out_al); break;
            case 4: k_p2p_hc_reduce_scatter<DT, 4><<<kP2pBlocks, kBlockThreads, 0, st>>>(p, rank, in, shard_out, n_tokens, inner_dim, tab, vec_path, in_al, out_al); break;
            default: break;
        }
    }

    template <ReduceDtype DT>
    void launch_p2p_hc_ag_dt(int rank, const void* shard_in, void* full_out, int n_tokens, int inner_dim,
                             const HcShardTable& tab, bool vec_path, cudaStream_t st) const {
        const PeerPtrs p = make_peer_ptrs(rank);
        const bool in_al = (reinterpret_cast<uintptr_t>(shard_in) & 15u) == 0;
        const bool out_al = (reinterpret_cast<uintptr_t>(full_out) & 15u) == 0;
        switch (ngpu) {
            case 2: k_p2p_hc_all_gather<DT, 2><<<kP2pBlocks, kBlockThreads, 0, st>>>(p, rank, shard_in, full_out, n_tokens, inner_dim, tab, vec_path, in_al, out_al); break;
            case 3: k_p2p_hc_all_gather<DT, 3><<<kP2pBlocks, kBlockThreads, 0, st>>>(p, rank, shard_in, full_out, n_tokens, inner_dim, tab, vec_path, in_al, out_al); break;
            case 4: k_p2p_hc_all_gather<DT, 4><<<kP2pBlocks, kBlockThreads, 0, st>>>(p, rank, shard_in, full_out, n_tokens, inner_dim, tab, vec_path, in_al, out_al); break;
            default: break;
        }
    }
#endif
};

// =============================================================================
// P2pAllReduceContext Public Methods
// =============================================================================
P2pAllReduceContext::P2pAllReduceContext() : impl_(std::make_unique<Impl>()) {}
P2pAllReduceContext::~P2pAllReduceContext() = default;
P2pAllReduceContext::P2pAllReduceContext(P2pAllReduceContext&&) noexcept = default;
P2pAllReduceContext& P2pAllReduceContext::operator=(P2pAllReduceContext&&) noexcept = default;

bool P2pAllReduceContext::init(const std::vector<int>& devs, size_t max_bytes, bool probe_bw) {
    slender::core::P2PMatrix m = slender::core::enable_p2p_matrix(devs, probe_bw);
    return init(m, max_bytes);
}

bool P2pAllReduceContext::init(const slender::core::P2PMatrix& matrix, size_t max_bytes) {
    impl_->release();
    const int n = static_cast<int>(matrix.devs.size());
    if (n < 1 || n > kP2pMaxGpus) return false;

    // Align staging buffer capacity up to 256 bytes, minimum 64 KiB.
    const size_t min_bytes = 64ull * 1024ull;
    const size_t aligned_bytes = ((std::max(max_bytes, min_bytes) + 255ull) & ~255ull);

    impl_->matrix = matrix;
    impl_->ngpu = n;
    impl_->max_bytes = aligned_bytes;

    if (!impl_->alloc_argmax_dev_local()) {
        impl_->release();
        return false;
    }

    // Mandatory P2P check: ONLY enable P2P direct path when ngpu >= 2, CUDA (non-HIP),
    // env override is not set, and EVERY off-diagonal pair has verified P2P.
    bool want_p2p = false;
#if !defined(__HIPCC__)
    if (n >= 2 && !env_p2p_disabled() && matrix.all_p2p()) {
        want_p2p = true;
        for (int i = 0; i < n && want_p2p; ++i)
            for (int j = 0; j < n && want_p2p; ++j)
                if (i != j && !matrix.p2p_can(i, j)) want_p2p = false;
    }
#endif

    if (want_p2p) {
        if (impl_->alloc_p2p_device_buffers()) {
            impl_->uses_p2p = true;
        } else {
            // Graceful automatic downgrade to host-staged fallback if P2P device allocation fails.
            impl_->free_p2p_device_buffers_only();
            impl_->uses_p2p = false;
        }
    }

    // Allocate pinned host staging buffers whenever host-staged fallback is active (or for host
    // argmax readback). On P2P systems we only allocate the tiny argmax host buffers lazily or now.
    if (!impl_->uses_p2p) {
        if (!impl_->alloc_host_staging()) {
            impl_->release();
            return false;
        }
    } else {
        // Tiny pinned readback buffers (512 B) for optional host_out_ids/vals in vocab argmax.
        if (cudaHostAlloc(reinterpret_cast<void**>(&impl_->host_argmax_ids),
                          static_cast<size_t>(kP2pMaxArgmaxTokens) * sizeof(int32_t),
                          cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc(reinterpret_cast<void**>(&impl_->host_argmax_vals),
                          static_cast<size_t>(kP2pMaxArgmaxTokens) * sizeof(float),
                          cudaHostAllocPortable) != cudaSuccess) {
            cudaGetLastError();
            impl_->release();
            return false;
        }
    }

    impl_->initialized = true;
    return true;
}

void P2pAllReduceContext::destroy() { impl_->release(); }

bool P2pAllReduceContext::initialized() const { return impl_->initialized; }
int P2pAllReduceContext::ngpu() const { return impl_->ngpu; }
const std::vector<int>& P2pAllReduceContext::devs() const { return impl_->matrix.devs; }
bool P2pAllReduceContext::uses_p2p() const { return impl_->uses_p2p; }
bool P2pAllReduceContext::p2p_can(int i, int j) const { return impl_->matrix.p2p_can(i, j); }
const slender::core::P2PMatrix& P2pAllReduceContext::p2p_matrix() const { return impl_->matrix; }
size_t P2pAllReduceContext::buffer_bytes() const { return impl_->max_bytes; }
size_t P2pAllReduceContext::two_shot_threshold_bytes() const { return impl_->two_shot_threshold; }
void P2pAllReduceContext::set_two_shot_threshold_bytes(size_t bytes) { impl_->two_shot_threshold = bytes; }
bool P2pAllReduceContext::use_two_shot(size_t bytes) const {
    return impl_->uses_p2p && impl_->ngpu >= 2 && bytes > impl_->two_shot_threshold;
}

std::string P2pAllReduceContext::transport_summary() const {
    if (!impl_->initialized) return "uninitialized";
    if (impl_->ngpu < 2) return impl_->matrix.transport_summary();
    if (impl_->uses_p2p) {
        return impl_->matrix.transport_summary() + " [1-shot <= " +
               std::to_string(impl_->two_shot_threshold >> 10) + " KiB, 2-shot > " +
               std::to_string(impl_->two_shot_threshold >> 10) + " KiB]";
    }
    return impl_->matrix.transport_summary() + " [pinned host staging]";
}

bool P2pAllReduceContext::has_error() const {
    if (!impl_->initialized || !impl_->uses_p2p) return false;
    for (int r = 0; r < impl_->ngpu; ++r) {
        if (!impl_->dev_err_flag[r]) continue;
        ScopedDevice on(impl_->matrix.devs[r]);
        uint32_t v = 0;
        if (cudaMemcpy(&v, impl_->dev_err_flag[r], sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess && v != 0)
            return true;
    }
    return false;
}

// =============================================================================
// All-Reduce (Multi-Rank Collective & Per-Rank)
// =============================================================================
void P2pAllReduceContext::all_reduce(const void* const* ins, void* const* outs, size_t n_elems,
                                     ReduceDtype dtype, void* const* streams) {
    if (!impl_->initialized || n_elems == 0 || !ins || !outs) return;
    const size_t elem_bytes = reduce_dtype_bytes(dtype);
    const size_t total_bytes = n_elems * elem_bytes;

    // 1-GPU safe passthrough.
    if (impl_->ngpu == 1) {
        if (ins[0] != outs[0]) {
            ScopedDevice on(impl_->matrix.devs[0]);
            cudaStream_t st = streams ? static_cast<cudaStream_t>(streams[0]) : nullptr;
            cudaMemcpyAsync(outs[0], ins[0], total_bytes, cudaMemcpyDeviceToDevice, st);
        }
        return;
    }

    const size_t chunk_elems_max = (impl_->max_bytes / elem_bytes) & ~static_cast<size_t>(15u);

#if !defined(__HIPCC__)
    if (impl_->uses_p2p) {
        const bool two_shot = use_two_shot(total_bytes);
        for (size_t off = 0; off < n_elems; off += chunk_elems_max) {
            const size_t cnt = std::min(chunk_elems_max, n_elems - off);
            const size_t byte_off = off * elem_bytes;
            for (int r = 0; r < impl_->ngpu; ++r) {
                ScopedDevice on(impl_->matrix.devs[r]);
                cudaStream_t st = streams ? static_cast<cudaStream_t>(streams[r]) : nullptr;
                const uint8_t* in_p = static_cast<const uint8_t*>(ins[r]) + byte_off;
                uint8_t* out_p = static_cast<uint8_t*>(outs[r]) + byte_off;
                impl_->launch_p2p_allreduce_rank(r, in_p, out_p, cnt, dtype, two_shot, st);
            }
        }
        return;
    }
#endif

    // Automatic Non-P2P Pinned-Host Staged Fallback.
    for (size_t off = 0; off < n_elems; off += chunk_elems_max) {
        const size_t cnt = std::min(chunk_elems_max, n_elems - off);
        const size_t byte_off = off * elem_bytes;
        const size_t chunk_bytes = cnt * elem_bytes;

        for (int r = 0; r < impl_->ngpu; ++r) {
            ScopedDevice on(impl_->matrix.devs[r]);
            cudaStream_t st = streams ? static_cast<cudaStream_t>(streams[r]) : nullptr;
            cudaMemcpyAsync(impl_->host_buf[r], static_cast<const uint8_t*>(ins[r]) + byte_off,
                            chunk_bytes, cudaMemcpyDeviceToHost, st);
        }
        for (int r = 0; r < impl_->ngpu; ++r) {
            ScopedDevice on(impl_->matrix.devs[r]);
            cudaStream_t st = streams ? static_cast<cudaStream_t>(streams[r]) : nullptr;
            cudaStreamSynchronize(st);
        }

        host_reduce_inplace(impl_->host_buf, impl_->ngpu, cnt, dtype);

        for (int r = 0; r < impl_->ngpu; ++r) {
            ScopedDevice on(impl_->matrix.devs[r]);
            cudaStream_t st = streams ? static_cast<cudaStream_t>(streams[r]) : nullptr;
            cudaMemcpyAsync(static_cast<uint8_t*>(outs[r]) + byte_off, impl_->host_buf[0],
                            chunk_bytes, cudaMemcpyHostToDevice, st);
        }
        // When chunking across multiple slices, ensure H2D finishes before next chunk reuses host_buf[0].
        if (off + cnt < n_elems) {
            for (int r = 0; r < impl_->ngpu; ++r) {
                ScopedDevice on(impl_->matrix.devs[r]);
                cudaStream_t st = streams ? static_cast<cudaStream_t>(streams[r]) : nullptr;
                cudaStreamSynchronize(st);
            }
        }
    }
}

void P2pAllReduceContext::all_reduce_rank(int rank, const void* in, void* out, size_t n_elems,
                                          ReduceDtype dtype, void* stream) {
    if (!impl_->initialized || n_elems == 0 || rank < 0 || rank >= impl_->ngpu) return;
    const size_t elem_bytes = reduce_dtype_bytes(dtype);
    const size_t total_bytes = n_elems * elem_bytes;
    cudaStream_t st = static_cast<cudaStream_t>(stream);

    if (impl_->ngpu == 1) {
        if (in != out) {
            ScopedDevice on(impl_->matrix.devs[0]);
            cudaMemcpyAsync(out, in, total_bytes, cudaMemcpyDeviceToDevice, st);
        }
        return;
    }

    const size_t chunk_elems_max = (impl_->max_bytes / elem_bytes) & ~static_cast<size_t>(15u);

#if !defined(__HIPCC__)
    if (impl_->uses_p2p) {
        ScopedDevice on(impl_->matrix.devs[rank]);
        const bool two_shot = use_two_shot(total_bytes);
        for (size_t off = 0; off < n_elems; off += chunk_elems_max) {
            const size_t cnt = std::min(chunk_elems_max, n_elems - off);
            const size_t byte_off = off * elem_bytes;
            impl_->launch_p2p_allreduce_rank(rank,
                                             static_cast<const uint8_t*>(in) + byte_off,
                                             static_cast<uint8_t*>(out) + byte_off,
                                             cnt, dtype, two_shot, st);
        }
        return;
    }
#endif

    // Multi-threaded Non-P2P host-staged fallback: synchronize all `ngpu` calling threads.
    ScopedDevice on(impl_->matrix.devs[rank]);
    for (size_t off = 0; off < n_elems; off += chunk_elems_max) {
        const size_t cnt = std::min(chunk_elems_max, n_elems - off);
        const size_t byte_off = off * elem_bytes;
        const size_t chunk_bytes = cnt * elem_bytes;

        cudaMemcpyAsync(impl_->host_buf[rank], static_cast<const uint8_t*>(in) + byte_off,
                        chunk_bytes, cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);

        impl_->rank_barrier.wait(impl_->ngpu);
        if (rank == 0) host_reduce_inplace(impl_->host_buf, impl_->ngpu, cnt, dtype);
        impl_->rank_barrier.wait(impl_->ngpu);

        cudaMemcpyAsync(static_cast<uint8_t*>(out) + byte_off, impl_->host_buf[0],
                        chunk_bytes, cudaMemcpyHostToDevice, st);
        if (off + cnt < n_elems) {
            cudaStreamSynchronize(st);
            impl_->rank_barrier.wait(impl_->ngpu);
        }
    }
}

// =============================================================================
// Vocab-Parallel Local Argmax Reduction (NGPU x 8 B/tok)
// =============================================================================
void P2pAllReduceContext::vocab_local_argmax_reduce(const void* const* rank_logits, const int32_t* v_lo,
                                                    const int32_t* v_hi, int n_tokens, ReduceDtype logits_dtype,
                                                    int32_t* const* rank_out_ids, float* const* rank_out_vals,
                                                    void* const* streams, int32_t* host_out_ids,
                                                    float* host_out_vals) {
    if (!impl_->initialized || n_tokens <= 0 || !rank_logits || !v_lo || !v_hi) return;

    const int max_t = kP2pMaxArgmaxTokens;
    for (int t0 = 0; t0 < n_tokens; t0 += max_t) {
        const int nt = std::min(max_t, n_tokens - t0);
        const size_t elem_bytes = reduce_dtype_bytes(logits_dtype);

#if !defined(__HIPCC__)
        // Step 1: Launch local shard argmax on each GPU over [v_lo[r], v_hi[r]).
        for (int r = 0; r < impl_->ngpu; ++r) {
            ScopedDevice on(impl_->matrix.devs[r]);
            cudaStream_t st = streams ? static_cast<cudaStream_t>(streams[r]) : nullptr;
            const int v_len = v_hi[r] - v_lo[r];
            const uint8_t* logits_p =
                static_cast<const uint8_t*>(rank_logits[r]) +
                static_cast<size_t>(t0) * static_cast<size_t>(std::max(0, v_len)) * elem_bytes;
            const dim3 grid(static_cast<unsigned>(kArgmaxBlocks), static_cast<unsigned>(nt));
            if (v_len > 0) {
                switch (logits_dtype) {
                    case ReduceDtype::F32:
                        k_local_argmax_shard<ReduceDtype::F32><<<grid, kArgmaxThreads, 0, st>>>(logits_p, v_len, impl_->dev_argmax_keys[r]);
                        break;
                    case ReduceDtype::F16:
                        k_local_argmax_shard<ReduceDtype::F16><<<grid, kArgmaxThreads, 0, st>>>(logits_p, v_len, impl_->dev_argmax_keys[r]);
                        break;
                    case ReduceDtype::BF16:
                        k_local_argmax_shard<ReduceDtype::BF16><<<grid, kArgmaxThreads, 0, st>>>(logits_p, v_len, impl_->dev_argmax_keys[r]);
                        break;
                }
            }
        }

        // Step 2A: P2P direct path (NGPU x 8 B/tok, zero host sync unless host_out requested).
        if (impl_->uses_p2p && impl_->ngpu >= 2) {
            int32_t* dev_id_r0 = (rank_out_ids && rank_out_ids[0]) ? (rank_out_ids[0] + t0)
                                                                   : (host_out_ids ? impl_->dev_argmax_r0_ids : nullptr);
            float* dev_val_r0 = (rank_out_vals && rank_out_vals[0]) ? (rank_out_vals[0] + t0)
                                                                    : (host_out_vals ? impl_->dev_argmax_r0_vals : nullptr);
            // Launch ALL ranks before any host sync so P2P barriers cannot deadlock!
            for (int r = 0; r < impl_->ngpu; ++r) {
                ScopedDevice on(impl_->matrix.devs[r]);
                cudaStream_t st = streams ? static_cast<cudaStream_t>(streams[r]) : nullptr;
                const ArgmaxPeerPtrs ap = impl_->make_argmax_peer_ptrs(r);
                const int v_len = v_hi[r] - v_lo[r];
                int32_t* out_id = (r == 0) ? dev_id_r0 : ((rank_out_ids && rank_out_ids[r]) ? (rank_out_ids[r] + t0) : nullptr);
                float* out_val = (r == 0) ? dev_val_r0 : ((rank_out_vals && rank_out_vals[r]) ? (rank_out_vals[r] + t0) : nullptr);
                switch (impl_->ngpu) {
                    case 2:
                        k_p2p_argmax_reduce<2><<<1, 64, 0, st>>>(ap, r, impl_->dev_argmax_keys[r], nullptr, nt, v_lo[r], v_len,
                                                                 out_id, out_val);
                        break;
                    case 3:
                        k_p2p_argmax_reduce<3><<<1, 64, 0, st>>>(ap, r, impl_->dev_argmax_keys[r], nullptr, nt, v_lo[r], v_len,
                                                                 out_id, out_val);
                        break;
                    case 4:
                        k_p2p_argmax_reduce<4><<<1, 64, 0, st>>>(ap, r, impl_->dev_argmax_keys[r], nullptr, nt, v_lo[r], v_len,
                                                                 out_id, out_val);
                        break;
                    default: break;
                }
            }
            if (host_out_ids || host_out_vals) {
                ScopedDevice on(impl_->matrix.devs[0]);
                cudaStream_t st0 = streams ? static_cast<cudaStream_t>(streams[0]) : nullptr;
                if (host_out_ids) {
                    cudaMemcpyAsync(impl_->host_argmax_ids, dev_id_r0, static_cast<size_t>(nt) * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, st0);
                }
                if (host_out_vals) {
                    cudaMemcpyAsync(impl_->host_argmax_vals, dev_val_r0, static_cast<size_t>(nt) * sizeof(float),
                                    cudaMemcpyDeviceToHost, st0);
                }
                cudaStreamSynchronize(st0);
                if (host_out_ids) std::memcpy(host_out_ids + t0, impl_->host_argmax_ids, static_cast<size_t>(nt) * sizeof(int32_t));
                if (host_out_vals) std::memcpy(host_out_vals + t0, impl_->host_argmax_vals, static_cast<size_t>(nt) * sizeof(float));
            }
            continue;
        }

        // Step 2B: Non-P2P host-staged fallback (or 1-GPU): decode local 8 B/tok -> D2H -> CPU reduce -> H2D.
        for (int r = 0; r < impl_->ngpu; ++r) {
            ScopedDevice on(impl_->matrix.devs[r]);
            cudaStream_t st = streams ? static_cast<cudaStream_t>(streams[r]) : nullptr;
            const int v_len = v_hi[r] - v_lo[r];
            k_local_argmax_decode<<<1, 64, 0, st>>>(impl_->dev_argmax_keys[r], nt, v_lo[r], v_len,
                                                    impl_->dev_argmax_buf[r][0]);
            cudaMemcpyAsync(impl_->host_argmax[r], impl_->dev_argmax_buf[r][0],
                            static_cast<size_t>(nt) * sizeof(LocalArgmax), cudaMemcpyDeviceToHost, st);
        }
        for (int r = 0; r < impl_->ngpu; ++r) {
            ScopedDevice on(impl_->matrix.devs[r]);
            cudaStream_t st = streams ? static_cast<cudaStream_t>(streams[r]) : nullptr;
            cudaStreamSynchronize(st);
        }
#else
        // HIP clean host-staged stub: scan shard logits on host from pinned staging.
        for (int r = 0; r < impl_->ngpu; ++r) {
            ScopedDevice on(impl_->matrix.devs[r]);
            cudaStream_t st = streams ? static_cast<cudaStream_t>(streams[r]) : nullptr;
            const int v_len = v_hi[r] - v_lo[r];
            const size_t row_bytes = static_cast<size_t>(std::max(0, v_len)) * elem_bytes;
            for (int t = 0; t < nt; ++t) {
                if (v_len <= 0) {
                    impl_->host_argmax[r][t] = LocalArgmax{-INFINITY, INT_MAX};
                    continue;
                }
                LocalArgmax best{-INFINITY, INT_MAX};
                const size_t chunk_e = std::max<size_t>(1, impl_->max_bytes / elem_bytes);
                const uint8_t* row_p = static_cast<const uint8_t*>(rank_logits[r]) +
                                       static_cast<size_t>(t0 + t) * row_bytes;
                for (int off = 0; off < v_len; off += static_cast<int>(chunk_e)) {
                    const int cnt = std::min(v_len - off, static_cast<int>(chunk_e));
                    cudaMemcpyAsync(impl_->host_buf[r], row_p + static_cast<size_t>(off) * elem_bytes,
                                    static_cast<size_t>(cnt) * elem_bytes, cudaMemcpyDeviceToHost, st);
                    cudaStreamSynchronize(st);
                    for (int i = 0; i < cnt; ++i) {
                        float v = -INFINITY;
                        if (logits_dtype == ReduceDtype::F32)
                            v = static_cast<const float*>(impl_->host_buf[r])[i];
                        else if (logits_dtype == ReduceDtype::F16)
                            v = f32_from_f16(static_cast<const uint16_t*>(impl_->host_buf[r])[i]);
                        else
                            v = f32_from_bf16(static_cast<const uint16_t*>(impl_->host_buf[r])[i]);
                        const LocalArgmax cand{v, v_lo[r] + off + i};
                        if (argmax_better_host(cand, best)) best = cand;
                    }
                }
                impl_->host_argmax[r][t] = best;
            }
        }
#endif

        // Reduce NGPU x 8 B/tok on host and broadcast 4 B/tok IDs (+ optional vals).
        for (int t = 0; t < nt; ++t) {
            LocalArgmax best = impl_->host_argmax[0][t];
            for (int r = 1; r < impl_->ngpu; ++r) {
                if (argmax_better_host(impl_->host_argmax[r][t], best)) best = impl_->host_argmax[r][t];
            }
            impl_->host_argmax_ids[t] = best.id;
            impl_->host_argmax_vals[t] = best.val;
        }
        if (host_out_ids)
            std::memcpy(host_out_ids + t0, impl_->host_argmax_ids, static_cast<size_t>(nt) * sizeof(int32_t));
        if (host_out_vals)
            std::memcpy(host_out_vals + t0, impl_->host_argmax_vals, static_cast<size_t>(nt) * sizeof(float));

        for (int r = 0; r < impl_->ngpu; ++r) {
            const bool want_id = rank_out_ids && rank_out_ids[r];
            const bool want_val = rank_out_vals && rank_out_vals[r];
            if (!want_id && !want_val) continue;
            ScopedDevice on(impl_->matrix.devs[r]);
            cudaStream_t st = streams ? static_cast<cudaStream_t>(streams[r]) : nullptr;
            if (want_id) {
                cudaMemcpyAsync(rank_out_ids[r] + t0, impl_->host_argmax_ids,
                                static_cast<size_t>(nt) * sizeof(int32_t), cudaMemcpyHostToDevice, st);
            }
            if (want_val) {
                cudaMemcpyAsync(rank_out_vals[r] + t0, impl_->host_argmax_vals,
                                static_cast<size_t>(nt) * sizeof(float), cudaMemcpyHostToDevice, st);
            }
            if (t0 + nt < n_tokens) cudaStreamSynchronize(st);
        }
    }
}

void P2pAllReduceContext::reduce_local_argmax(const LocalArgmax* const* rank_locals, int n_tokens,
                                              int32_t* const* rank_out_ids, float* const* rank_out_vals,
                                              void* const* streams, int32_t* host_out_ids,
                                              float* host_out_vals) {
    if (!impl_->initialized || n_tokens <= 0 || !rank_locals) return;
    const int max_t = kP2pMaxArgmaxTokens;

    for (int t0 = 0; t0 < n_tokens; t0 += max_t) {
        const int nt = std::min(max_t, n_tokens - t0);

#if !defined(__HIPCC__)
        if (impl_->uses_p2p && impl_->ngpu >= 2) {
            int32_t* dev_id_r0 = (rank_out_ids && rank_out_ids[0]) ? (rank_out_ids[0] + t0)
                                                                   : (host_out_ids ? impl_->dev_argmax_r0_ids : nullptr);
            float* dev_val_r0 = (rank_out_vals && rank_out_vals[0]) ? (rank_out_vals[0] + t0)
                                                                    : (host_out_vals ? impl_->dev_argmax_r0_vals : nullptr);
            // Launch ALL ranks before any host sync so P2P barriers cannot deadlock!
            for (int r = 0; r < impl_->ngpu; ++r) {
                ScopedDevice on(impl_->matrix.devs[r]);
                cudaStream_t st = streams ? static_cast<cudaStream_t>(streams[r]) : nullptr;
                const ArgmaxPeerPtrs ap = impl_->make_argmax_peer_ptrs(r);
                int32_t* out_id = (r == 0) ? dev_id_r0 : ((rank_out_ids && rank_out_ids[r]) ? (rank_out_ids[r] + t0) : nullptr);
                float* out_val = (r == 0) ? dev_val_r0 : ((rank_out_vals && rank_out_vals[r]) ? (rank_out_vals[r] + t0) : nullptr);
                switch (impl_->ngpu) {
                    case 2:
                        k_p2p_argmax_reduce<2><<<1, 64, 0, st>>>(ap, r, nullptr, rank_locals[r] + t0, nt, 0, 0,
                                                                 out_id, out_val);
                        break;
                    case 3:
                        k_p2p_argmax_reduce<3><<<1, 64, 0, st>>>(ap, r, nullptr, rank_locals[r] + t0, nt, 0, 0,
                                                                 out_id, out_val);
                        break;
                    case 4:
                        k_p2p_argmax_reduce<4><<<1, 64, 0, st>>>(ap, r, nullptr, rank_locals[r] + t0, nt, 0, 0,
                                                                 out_id, out_val);
                        break;
                    default: break;
                }
            }
            if (host_out_ids || host_out_vals) {
                ScopedDevice on(impl_->matrix.devs[0]);
                cudaStream_t st0 = streams ? static_cast<cudaStream_t>(streams[0]) : nullptr;
                if (host_out_ids)
                    cudaMemcpyAsync(impl_->host_argmax_ids, dev_id_r0, static_cast<size_t>(nt) * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, st0);
                if (host_out_vals)
                    cudaMemcpyAsync(impl_->host_argmax_vals, dev_val_r0, static_cast<size_t>(nt) * sizeof(float),
                                    cudaMemcpyDeviceToHost, st0);
                cudaStreamSynchronize(st0);
                if (host_out_ids) std::memcpy(host_out_ids + t0, impl_->host_argmax_ids, static_cast<size_t>(nt) * sizeof(int32_t));
                if (host_out_vals) std::memcpy(host_out_vals + t0, impl_->host_argmax_vals, static_cast<size_t>(nt) * sizeof(float));
            }
            continue;
        }
#endif

        // Non-P2P host-staged fallback (or 1-GPU): D2H 8 B/tok -> reduce -> H2D 4 B/tok.
        for (int r = 0; r < impl_->ngpu; ++r) {
            ScopedDevice on(impl_->matrix.devs[r]);
            cudaStream_t st = streams ? static_cast<cudaStream_t>(streams[r]) : nullptr;
            cudaMemcpyAsync(impl_->host_argmax[r], rank_locals[r] + t0,
                            static_cast<size_t>(nt) * sizeof(LocalArgmax), cudaMemcpyDeviceToHost, st);
        }
        for (int r = 0; r < impl_->ngpu; ++r) {
            ScopedDevice on(impl_->matrix.devs[r]);
            cudaStream_t st = streams ? static_cast<cudaStream_t>(streams[r]) : nullptr;
            cudaStreamSynchronize(st);
        }
        for (int t = 0; t < nt; ++t) {
            LocalArgmax best = impl_->host_argmax[0][t];
            for (int r = 1; r < impl_->ngpu; ++r) {
                if (argmax_better_host(impl_->host_argmax[r][t], best)) best = impl_->host_argmax[r][t];
            }
            impl_->host_argmax_ids[t] = best.id;
            impl_->host_argmax_vals[t] = best.val;
        }
        if (host_out_ids)
            std::memcpy(host_out_ids + t0, impl_->host_argmax_ids, static_cast<size_t>(nt) * sizeof(int32_t));
        if (host_out_vals)
            std::memcpy(host_out_vals + t0, impl_->host_argmax_vals, static_cast<size_t>(nt) * sizeof(float));
        for (int r = 0; r < impl_->ngpu; ++r) {
            const bool want_id = rank_out_ids && rank_out_ids[r];
            const bool want_val = rank_out_vals && rank_out_vals[r];
            if (!want_id && !want_val) continue;
            ScopedDevice on(impl_->matrix.devs[r]);
            cudaStream_t st = streams ? static_cast<cudaStream_t>(streams[r]) : nullptr;
            if (want_id)
                cudaMemcpyAsync(rank_out_ids[r] + t0, impl_->host_argmax_ids,
                                static_cast<size_t>(nt) * sizeof(int32_t), cudaMemcpyHostToDevice, st);
            if (want_val)
                cudaMemcpyAsync(rank_out_vals[r] + t0, impl_->host_argmax_vals,
                                static_cast<size_t>(nt) * sizeof(float), cudaMemcpyHostToDevice, st);
            if (t0 + nt < n_tokens) cudaStreamSynchronize(st);
        }
    }
}

// =============================================================================
// Hyper-Connections (HC) Sequence Parallel Reduce-Scatter & All-Gather
// =============================================================================
void P2pAllReduceContext::hc_shard_bounds(int rank, int ngpu, int inner_dim, int vec_align,
                                          int& col_lo, int& col_hi) {
    if (ngpu <= 1 || inner_dim <= 0) {
        col_lo = 0;
        col_hi = inner_dim > 0 ? inner_dim : 0;
        return;
    }
    const int va = vec_align > 0 ? vec_align : 1;
    if (inner_dim % (ngpu * va) == 0) {
        const int per = inner_dim / ngpu;
        col_lo = rank * per;
        col_hi = (rank + 1) * per;
        return;
    }
    const int n_vecs = inner_dim / va;
    if (n_vecs >= ngpu) {
        const int v0 = (n_vecs * rank) / ngpu;
        const int v1 = (n_vecs * (rank + 1)) / ngpu;
        col_lo = v0 * va;
        col_hi = (rank == ngpu - 1) ? inner_dim : v1 * va;
        return;
    }
    col_lo = (inner_dim * rank) / ngpu;
    col_hi = (inner_dim * (rank + 1)) / ngpu;
}

int P2pAllReduceContext::hc_shard_lo(int rank, int hidden_dim, int hc_streams, ReduceDtype dtype) const {
    int lo = 0, hi = 0;
    hc_shard_bounds(rank, std::max(1, impl_->ngpu), hidden_dim * std::max(1, hc_streams),
                    vec_elems_of(dtype), lo, hi);
    return lo;
}

int P2pAllReduceContext::hc_shard_hi(int rank, int hidden_dim, int hc_streams, ReduceDtype dtype) const {
    int lo = 0, hi = 0;
    hc_shard_bounds(rank, std::max(1, impl_->ngpu), hidden_dim * std::max(1, hc_streams),
                    vec_elems_of(dtype), lo, hi);
    return hi;
}

int P2pAllReduceContext::hc_shard_len(int rank, int hidden_dim, int hc_streams, ReduceDtype dtype) const {
    int lo = 0, hi = 0;
    hc_shard_bounds(rank, std::max(1, impl_->ngpu), hidden_dim * std::max(1, hc_streams),
                    vec_elems_of(dtype), lo, hi);
    return hi - lo;
}

void P2pAllReduceContext::hc_reduce_scatter(const void* const* ins, void* const* shard_outs,
                                            int n_tokens, int hidden_dim, int hc_streams,
                                            ReduceDtype dtype, void* const* streams) {
    if (!impl_->initialized || n_tokens <= 0 || hidden_dim <= 0 || hc_streams <= 0 || !ins || !shard_outs) return;
    const int inner_dim = hidden_dim * hc_streams;
    const size_t elem_bytes = reduce_dtype_bytes(dtype);
    const int va = vec_elems_of(dtype);

    if (impl_->ngpu == 1) {
        if (ins[0] != shard_outs[0]) {
            ScopedDevice on(impl_->matrix.devs[0]);
            cudaStream_t st = streams ? static_cast<cudaStream_t>(streams[0]) : nullptr;
            cudaMemcpyAsync(shard_outs[0], ins[0], static_cast<size_t>(n_tokens) * inner_dim * elem_bytes,
                            cudaMemcpyDeviceToDevice, st);
        }
        return;
    }

    int clo[kP2pMaxGpus] = {}, chi[kP2pMaxGpus] = {};
    bool vec_ok = (inner_dim % va) == 0;
    for (int r = 0; r < impl_->ngpu; ++r) {
        hc_shard_bounds(r, impl_->ngpu, inner_dim, va, clo[r], chi[r]);
        if ((clo[r] % va) != 0 || ((chi[r] - clo[r]) % va) != 0) vec_ok = false;
    }

    const size_t row_bytes = static_cast<size_t>(inner_dim) * elem_bytes;
    const int max_chunk_tok = std::max(1, static_cast<int>(impl_->max_bytes / std::max<size_t>(1, row_bytes)));

#if !defined(__HIPCC__)
    if (impl_->uses_p2p) {
        for (int t0 = 0; t0 < n_tokens; t0 += max_chunk_tok) {
            const int nt = std::min(max_chunk_tok, n_tokens - t0);
            HcShardTable tab{};
            size_t v_acc = 0, e_acc = 0;
            for (int r = 0; r < impl_->ngpu; ++r) {
                tab.col_lo[r] = clo[r];
                tab.col_hi[r] = chi[r];
                tab.pack_vec_off[r] = v_acc;
                tab.pack_elem_off[r] = e_acc;
                const size_t slen = static_cast<size_t>(chi[r] - clo[r]);
                v_acc += static_cast<size_t>(nt) * (slen / static_cast<size_t>(va));
                e_acc += static_cast<size_t>(nt) * slen;
            }
            for (int r = 0; r < impl_->ngpu; ++r) {
                ScopedDevice on(impl_->matrix.devs[r]);
                cudaStream_t st = streams ? static_cast<cudaStream_t>(streams[r]) : nullptr;
                const size_t my_slen = static_cast<size_t>(chi[r] - clo[r]);
                const uint8_t* in_p = static_cast<const uint8_t*>(ins[r]) + static_cast<size_t>(t0) * row_bytes;
                uint8_t* out_p = static_cast<uint8_t*>(shard_outs[r]) +
                                 static_cast<size_t>(t0) * my_slen * elem_bytes;
                switch (dtype) {
                    case ReduceDtype::F32:  impl_->launch_p2p_hc_rs_dt<ReduceDtype::F32>(r, in_p, out_p, nt, inner_dim, tab, vec_ok, st); break;
                    case ReduceDtype::F16:  impl_->launch_p2p_hc_rs_dt<ReduceDtype::F16>(r, in_p, out_p, nt, inner_dim, tab, vec_ok, st); break;
                    case ReduceDtype::BF16: impl_->launch_p2p_hc_rs_dt<ReduceDtype::BF16>(r, in_p, out_p, nt, inner_dim, tab, vec_ok, st); break;
                }
            }
        }
        return;
    }
#endif

    // Automatic Non-P2P host-staged fallback for HC reduce-scatter.
    for (int t0 = 0; t0 < n_tokens; t0 += max_chunk_tok) {
        const int nt = std::min(max_chunk_tok, n_tokens - t0);
        const size_t in_bytes = static_cast<size_t>(nt) * row_bytes;
        for (int r = 0; r < impl_->ngpu; ++r) {
            ScopedDevice on(impl_->matrix.devs[r]);
            cudaStream_t st = streams ? static_cast<cudaStream_t>(streams[r]) : nullptr;
            cudaMemcpyAsync(impl_->host_buf[r],
                            static_cast<const uint8_t*>(ins[r]) + static_cast<size_t>(t0) * row_bytes,
                            in_bytes, cudaMemcpyDeviceToHost, st);
        }
        for (int r = 0; r < impl_->ngpu; ++r) {
            ScopedDevice on(impl_->matrix.devs[r]);
            cudaStream_t st = streams ? static_cast<cudaStream_t>(streams[r]) : nullptr;
            cudaStreamSynchronize(st);
        }
        // Reduce each rank's owned slice directly into host_aux and H2D ONLY that shard.
        for (int r = 0; r < impl_->ngpu; ++r) {
            const size_t my_slen = static_cast<size_t>(chi[r] - clo[r]);
            const size_t shard_bytes = static_cast<size_t>(nt) * my_slen * elem_bytes;
            host_reduce_slice(impl_->host_buf, impl_->ngpu, impl_->host_aux, nt, inner_dim,
                              clo[r], chi[r], dtype);
            ScopedDevice on(impl_->matrix.devs[r]);
            cudaStream_t st = streams ? static_cast<cudaStream_t>(streams[r]) : nullptr;
            cudaMemcpyAsync(static_cast<uint8_t*>(shard_outs[r]) +
                                static_cast<size_t>(t0) * my_slen * elem_bytes,
                            impl_->host_aux, shard_bytes, cudaMemcpyHostToDevice, st);
            cudaStreamSynchronize(st);
        }
    }
}

void P2pAllReduceContext::hc_all_gather(const void* const* shard_ins, void* const* full_outs,
                                        int n_tokens, int hidden_dim, int hc_streams,
                                        ReduceDtype dtype, void* const* streams) {
    if (!impl_->initialized || n_tokens <= 0 || hidden_dim <= 0 || hc_streams <= 0 || !shard_ins || !full_outs) return;
    const int inner_dim = hidden_dim * hc_streams;
    const size_t elem_bytes = reduce_dtype_bytes(dtype);
    const int va = vec_elems_of(dtype);

    if (impl_->ngpu == 1) {
        if (shard_ins[0] != full_outs[0]) {
            ScopedDevice on(impl_->matrix.devs[0]);
            cudaStream_t st = streams ? static_cast<cudaStream_t>(streams[0]) : nullptr;
            cudaMemcpyAsync(full_outs[0], shard_ins[0], static_cast<size_t>(n_tokens) * inner_dim * elem_bytes,
                            cudaMemcpyDeviceToDevice, st);
        }
        return;
    }

    int clo[kP2pMaxGpus] = {}, chi[kP2pMaxGpus] = {};
    bool vec_ok = (inner_dim % va) == 0;
    for (int r = 0; r < impl_->ngpu; ++r) {
        hc_shard_bounds(r, impl_->ngpu, inner_dim, va, clo[r], chi[r]);
        if ((clo[r] % va) != 0 || ((chi[r] - clo[r]) % va) != 0) vec_ok = false;
    }

    const size_t row_bytes = static_cast<size_t>(inner_dim) * elem_bytes;
    const int max_chunk_tok = std::max(1, static_cast<int>(impl_->max_bytes / std::max<size_t>(1, row_bytes)));

#if !defined(__HIPCC__)
    if (impl_->uses_p2p) {
        for (int t0 = 0; t0 < n_tokens; t0 += max_chunk_tok) {
            const int nt = std::min(max_chunk_tok, n_tokens - t0);
            HcShardTable tab{};
            for (int r = 0; r < impl_->ngpu; ++r) {
                tab.col_lo[r] = clo[r];
                tab.col_hi[r] = chi[r];
            }
            for (int r = 0; r < impl_->ngpu; ++r) {
                ScopedDevice on(impl_->matrix.devs[r]);
                cudaStream_t st = streams ? static_cast<cudaStream_t>(streams[r]) : nullptr;
                const size_t my_slen = static_cast<size_t>(chi[r] - clo[r]);
                const uint8_t* in_p = static_cast<const uint8_t*>(shard_ins[r]) +
                                      static_cast<size_t>(t0) * my_slen * elem_bytes;
                uint8_t* out_p = static_cast<uint8_t*>(full_outs[r]) +
                                 static_cast<size_t>(t0) * row_bytes;
                switch (dtype) {
                    case ReduceDtype::F32:  impl_->launch_p2p_hc_ag_dt<ReduceDtype::F32>(r, in_p, out_p, nt, inner_dim, tab, vec_ok, st); break;
                    case ReduceDtype::F16:  impl_->launch_p2p_hc_ag_dt<ReduceDtype::F16>(r, in_p, out_p, nt, inner_dim, tab, vec_ok, st); break;
                    case ReduceDtype::BF16: impl_->launch_p2p_hc_ag_dt<ReduceDtype::BF16>(r, in_p, out_p, nt, inner_dim, tab, vec_ok, st); break;
                }
            }
        }
        return;
    }
#endif

    // Automatic Non-P2P host-staged fallback for HC all-gather.
    for (int t0 = 0; t0 < n_tokens; t0 += max_chunk_tok) {
        const int nt = std::min(max_chunk_tok, n_tokens - t0);
        for (int r = 0; r < impl_->ngpu; ++r) {
            ScopedDevice on(impl_->matrix.devs[r]);
            cudaStream_t st = streams ? static_cast<cudaStream_t>(streams[r]) : nullptr;
            const size_t my_slen = static_cast<size_t>(chi[r] - clo[r]);
            cudaMemcpyAsync(impl_->host_buf[r],
                            static_cast<const uint8_t*>(shard_ins[r]) +
                                static_cast<size_t>(t0) * my_slen * elem_bytes,
                            static_cast<size_t>(nt) * my_slen * elem_bytes,
                            cudaMemcpyDeviceToHost, st);
        }
        for (int r = 0; r < impl_->ngpu; ++r) {
            ScopedDevice on(impl_->matrix.devs[r]);
            cudaStream_t st = streams ? static_cast<cudaStream_t>(streams[r]) : nullptr;
            cudaStreamSynchronize(st);
        }

        // Assemble full [nt, inner_dim] into host_aux.
        uint8_t* full_h = static_cast<uint8_t*>(impl_->host_aux);
        for (int r = 0; r < impl_->ngpu; ++r) {
            const size_t slen_b = static_cast<size_t>(chi[r] - clo[r]) * elem_bytes;
            const size_t col_b = static_cast<size_t>(clo[r]) * elem_bytes;
            const uint8_t* src_h = static_cast<const uint8_t*>(impl_->host_buf[r]);
            for (int t = 0; t < nt; ++t) {
                std::memcpy(full_h + static_cast<size_t>(t) * row_bytes + col_b,
                            src_h + static_cast<size_t>(t) * slen_b, slen_b);
            }
        }

        const size_t full_bytes = static_cast<size_t>(nt) * row_bytes;
        for (int r = 0; r < impl_->ngpu; ++r) {
            ScopedDevice on(impl_->matrix.devs[r]);
            cudaStream_t st = streams ? static_cast<cudaStream_t>(streams[r]) : nullptr;
            cudaMemcpyAsync(static_cast<uint8_t*>(full_outs[r]) + static_cast<size_t>(t0) * row_bytes,
                            impl_->host_aux, full_bytes, cudaMemcpyHostToDevice, st);
        }
        if (t0 + nt < n_tokens) {
            for (int r = 0; r < impl_->ngpu; ++r) {
                ScopedDevice on(impl_->matrix.devs[r]);
                cudaStream_t st = streams ? static_cast<cudaStream_t>(streams[r]) : nullptr;
                cudaStreamSynchronize(st);
            }
        }
    }
}

}  // namespace slender::kernels
