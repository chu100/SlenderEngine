// What both models' prompt paths (prefill.cu, s27_prefill.cu) share: their error checks, the zeroed owned allocation
// every buffer comes from, the dequantizations and grid helper, and the copy-engine ring (pf_ring_plan.hpp's steps: a
// card's addend packed to fp16, added to what came in, the gathered sum read back), each setting the window's error
// bit 2 past fp16's range. The ring round itself is pf_ring_run, which both files' ring shapes run.
#pragma once

#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

#include "env.hpp"
#include "kernels.hpp"
#include "owned.hpp"
#include "pf_ring_plan.hpp"
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
#include "slender/kernels/split_cuda_peer.hpp"
#endif

#ifndef FNX_ZERO_DEV
#define FNX_ZERO_DEV(p, bytes) cudaMemset((p), 0, (bytes))
#endif

#include "fnx_ns.hpp"
namespace FNX_NS {

inline void ckc(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("prefill: ") + what + ": " + cudaGetErrorString(e));
}
inline void ckb(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string("prefill: cublas ") + what + ": " + std::to_string((int) s));
}
inline void cud(CUresult e, const char* what) {
    if (e != CUDA_SUCCESS) {
        const char* s = nullptr;
        cuGetErrorString(e, &s);
        throw std::runtime_error(std::string("prefill: ") + what + ": " + (s ? s : "?"));
    }
}

#if !FNX_HIP
// Windows WDDM / device stream memory-op fallback kernels: 1-thread system-coherent write & GEQ wait.
static __global__ void __launch_bounds__(32) k_fnx_write_u32(volatile uint32_t* p, uint32_t v) {
    if (threadIdx.x == 0) {
        __threadfence_system();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        uint32_t* raw = const_cast<uint32_t*>(p);
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(raw), "r"(v) : "memory");
#else
        *p = v;
#endif
        __threadfence_system();
    }
}

static __global__ void __launch_bounds__(32) k_fnx_wait_u32(const volatile uint32_t* p, uint32_t v) {
    if (threadIdx.x != 0) return;
    for (;;) {
        uint32_t cur;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        const uint32_t* raw = const_cast<const uint32_t*>(p);
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(cur) : "l"(raw) : "memory");
#else
        cur = *p;
#endif
        if (static_cast<int32_t>(cur - v) >= 0) break;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        __nanosleep(64);
#endif
    }
    __threadfence_system();
}

namespace detail {
inline std::atomic<int>& stream_memop_state() {
    static std::atomic<int> state{-1};  // -1 = uninitialized, 0 = native, 1 = kernel fallback
    return state;
}
inline std::mutex& stream_memop_mu() {
    static std::mutex mu;
    return mu;
}
}  // namespace detail

inline bool fnx_stream_memop_init(const int* devs, int n) {
    std::lock_guard<std::mutex> lk(detail::stream_memop_mu());
    const int prev = detail::stream_memop_state().load(std::memory_order_acquire);
    if (prev >= 0) return prev != 0;

    const char* raw = env_raw("FNX_CUDA_MEMOP");
    std::string mode = (raw && raw[0]) ? std::string(raw) : std::string("auto");
    bool use_kernel = false;
    if (mode == "kernel") {
        use_kernel = true;
        std::fprintf(stderr, "split: FNX_CUDA_MEMOP=kernel: using kernel wait/write fallback\n");
    } else if (mode == "native") {
        use_kernel = false;
    } else if (mode == "auto") {
        (void) cuInit(0);
#if defined(CUDA_VERSION) && CUDA_VERSION >= 11070
        constexpr CUdevice_attribute kStreamMemOpAttr = CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1;
#else
        constexpr CUdevice_attribute kStreamMemOpAttr = CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS;
#endif
        bool attr_all_ok = (n > 0);
        for (int i = 0; i < n; ++i) {
            CUdevice cudev = 0;
            int ok = 0;
            if (cuDeviceGet(&cudev, devs[i]) != CUDA_SUCCESS ||
                cuDeviceGetAttribute(&ok, kStreamMemOpAttr, cudev) != CUDA_SUCCESS ||
                ok == 0) {
                attr_all_ok = false;
                break;
            }
        }
        // Live v2 write+wait+sync probe on pinned mapped host memory when V1 attr is 0 (CUDA 12/13+ deprecates
        // the V1 attr even when v2 works natively, e.g. Blackwell Linux) or always on Windows WDDM.
        bool all_ok = attr_all_ok;
#if defined(_WIN32)
        const bool run_live_probe = (n > 0);
#else
        const bool run_live_probe = (!attr_all_ok && n > 0);
#endif
        if (run_live_probe) {
            all_ok = true;
            int prev_dev = -1;
            const bool had_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
            if (!had_prev) (void) cudaGetLastError();
            uint32_t* probe_flag = nullptr;
            if (cudaHostAlloc((void**) &probe_flag, 64, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess || !probe_flag) {
                (void) cudaGetLastError();
                all_ok = false;
            } else {
                *probe_flag = 0u;
                for (int i = 0; i < n && all_ok; ++i) {
                    if (cudaSetDevice(devs[i]) != cudaSuccess) {
                        (void) cudaGetLastError();
                        all_ok = false;
                        break;
                    }
                    cudaStream_t pst = nullptr;
                    if (cudaStreamCreateWithFlags(&pst, cudaStreamNonBlocking) != cudaSuccess) {
                        (void) cudaGetLastError();
                        all_ok = false;
                        break;
                    }
                    const uint32_t expect = static_cast<uint32_t>(i + 1);
                    const CUresult rw = cuStreamWriteValue32((CUstream) pst, (CUdeviceptr) probe_flag, expect, 0);
                    const CUresult rwait = (rw == CUDA_SUCCESS)
                        ? cuStreamWaitValue32((CUstream) pst, (CUdeviceptr) probe_flag, expect, CU_STREAM_WAIT_VALUE_GEQ)
                        : rw;
                    const cudaError_t es = (rwait == CUDA_SUCCESS) ? cudaStreamSynchronize(pst) : cudaErrorNotSupported;
                    if (rw != CUDA_SUCCESS || rwait != CUDA_SUCCESS || es != cudaSuccess ||
                        *static_cast<volatile uint32_t*>(probe_flag) != expect) {
                        (void) cudaGetLastError();
                        all_ok = false;
                    }
                    (void) cudaStreamDestroy(pst);
                }
                (void) cudaFreeHost(probe_flag);
            }
            if (had_prev && prev_dev >= 0) {
                if (cudaSetDevice(prev_dev) != cudaSuccess) (void) cudaGetLastError();
            }
        }
        if (!all_ok) {
            use_kernel = true;
            std::fprintf(stderr, "split: WDDM/device stream memops unavailable, using kernel wait/write fallback\n");
        }
    } else {
        throw std::runtime_error("FNX_CUDA_MEMOP: expected auto, native, or kernel, got '" + mode + "'");
    }
    detail::stream_memop_state().store(use_kernel ? 1 : 0, std::memory_order_release);
    return use_kernel;
}

inline bool fnx_stream_memop_use_kernel() {
    const int s = detail::stream_memop_state().load(std::memory_order_acquire);
    if (s >= 0) return s != 0;
    int devs[NCARD];
    for (int c = 0; c < NCARD; ++c) devs[c] = c;
    return fnx_stream_memop_init(devs, NCARD);
}
#endif  // !FNX_HIP

inline void fnx_stream_write32(cudaStream_t s, volatile uint32_t* p, uint32_t v, const char* what = "stream write32") {
#if FNX_HIP
    cud(cuStreamWriteValue32((CUstream) s, (CUdeviceptr) const_cast<uint32_t*>(p), v, 0), what);
#else
    if (fnx_stream_memop_use_kernel()) {
        k_fnx_write_u32<<<1, 1, 0, s>>>(p, v);
        ckc(cudaGetLastError(), what);
    } else {
        cud(cuStreamWriteValue32((CUstream) s, (CUdeviceptr) const_cast<uint32_t*>(p), v, 0), what);
    }
#endif
}

inline void fnx_stream_wait32_geq(cudaStream_t s, const volatile uint32_t* p, uint32_t v, const char* what = "stream wait32") {
#if FNX_HIP
    cud(cuStreamWaitValue32((CUstream) s, (CUdeviceptr) const_cast<uint32_t*>(p), v, CU_STREAM_WAIT_VALUE_GEQ), what);
#else
    if (fnx_stream_memop_use_kernel()) {
        k_fnx_wait_u32<<<1, 1, 0, s>>>(p, v);
        ckc(cudaGetLastError(), what);
    } else {
        cud(cuStreamWaitValue32((CUstream) s, (CUdeviceptr) const_cast<uint32_t*>(p), v, CU_STREAM_WAIT_VALUE_GEQ), what);
    }
#endif
}

// the prompt path's allocations on the card being set up: reset per card as it is built; Flash-Next's later stages
// save and restore it around their own, and the 27B allocates nothing after prefill_alloc
inline size_t pf_card_bytes = 0;
// a buffer of n T's, zeroed and owned. A failure names the card, what is free there and what the prompt path already
// holds: which of the two this allocation died between is the whole question when the pool is sized from free VRAM
template <typename T> T* palloc(size_t n) {
    void* p = nullptr;
    const cudaError_t e = cudaMalloc(&p, n * sizeof(T));
    if (e != cudaSuccess) {
        cudaGetLastError();
        size_t fr = 0, tot = 0;
        cudaMemGetInfo(&fr, &tot);
        int dev = -1;
        cudaGetDevice(&dev);
        throw std::runtime_error("prefill: cudaMalloc of " + std::to_string(n * sizeof(T) >> 20) + " MiB on card " + std::to_string(dev) +
                                 ": " + cudaGetErrorString(e) + " (" + std::to_string(fr >> 20) + " MiB free; the prompt path holds " +
                                 std::to_string(pf_card_bytes >> 20) + " MiB there already)");
    }
    pf_card_bytes += n * sizeof(T);
    ckc(FNX_ZERO_DEV(p, n * sizeof(T)), "cudaMemset");
    own_dev(p);
    return (T*) p;
}

// FNX_HOSTRING: n zeroed values of page-locked, mapped, portable host memory both cards reach (the prompt path's exchange
// buffers and flags), released by ~Engine
template <typename T> T* hpalloc(size_t n) {
    void* p = nullptr;
    const cudaError_t e = cudaHostAlloc(&p, n * sizeof(T), cudaHostAllocPortable | cudaHostAllocMapped);
    if (e != cudaSuccess) throw std::runtime_error("prefill: cudaHostAlloc of " + std::to_string(n * sizeof(T) >> 20) + " MiB: " + cudaGetErrorString(e));
    std::memset(p, 0, n * sizeof(T));
    own_pinned(p);
    return (T*) p;
}

#if FNX_HIP
// FNX_PF_PEER: n zeroed values of fine-grained device memory on the current card (the other cards' kernels store into it; hip/peer.h enabled the access), released by ~Engine
template <typename T> T* ppalloc(size_t n) {
    void* p = nullptr;
    if (hipExtMallocWithFlags(&p, n * sizeof(T), hipDeviceMallocFinegrained) != hipSuccess)
        throw std::runtime_error("prefill: fine-grained device allocation of " + std::to_string(n * sizeof(T) >> 10) + " KiB failed");
    pf_card_bytes += n * sizeof(T);
    ckc(FNX_ZERO_DEV(p, n * sizeof(T)), "peer buffer clear");
    own_dev(p);
    return (T*) p;
}
#elif defined(FNX_CUDA_PEER) && FNX_CUDA_PEER
template <typename T> T* ppalloc(size_t n) {
    void* p = slender::kernels::slender_cuda_peer_alloc(n * sizeof(T));
    if (!p) throw std::runtime_error("prefill: CUDA peer device allocation of " + std::to_string(n * sizeof(T) >> 10) + " KiB failed");
    pf_card_bytes += n * sizeof(T);
    const int d = current_card();
    own([d, p] {
        cudaSetDevice(d);
        slender::kernels::slender_cuda_peer_free(p);
    });
    return (T*) p;
}
#endif

// a grid of at most 4096 blocks over n values, 256 threads each
inline unsigned grid_for(size_t n) { return (unsigned) (std::min<size_t>)(4096, (n + 255) / 256); }

// Vectorized split Q8_0 (int8 rows, f16 scale per 32) to f16: 4-byte uint32 reads + 1 scale load per 32-elem block
// (shared via __shfl_sync across 8 lanes) + 2x __half2 stores. 0-ULP identical to scalar k_q8s_f16.
static __global__ void __launch_bounds__(256)
k_q8s_f16_v4(const int8_t* __restrict__ q, const uint16_t* __restrict__ d, size_t n4, __half2* __restrict__ out2) {
    const uint32_t* __restrict__ q4 = reinterpret_cast<const uint32_t*>(q);
    for (size_t base = blockIdx.x * (size_t) blockDim.x; base < n4; base += (size_t) gridDim.x * blockDim.x) {
        const size_t e4 = base + threadIdx.x;
        const bool in = e4 < n4;
        float sc = 0.0f;
        if ((threadIdx.x & 7) == 0 && in) sc = __half2float(__ushort_as_half(d[e4 >> 3]));
        sc = __shfl_sync(0xffffffffu, sc, threadIdx.x & ~7);
        if (in) {
            const uint32_t v = q4[e4];
            const int8_t q0 = (int8_t) (v & 0xffu);
            const int8_t q1 = (int8_t) ((v >> 8) & 0xffu);
            const int8_t q2 = (int8_t) ((v >> 16) & 0xffu);
            const int8_t q3 = (int8_t) ((v >> 24) & 0xffu);
            out2[2 * e4] = __floats2half2_rn(sc * (float) q0, sc * (float) q1);
            out2[2 * e4 + 1] = __floats2half2_rn(sc * (float) q2, sc * (float) q3);
        }
    }
}
static __global__ void k_q8s_f16(const int8_t* __restrict__ q, const uint16_t* __restrict__ d, size_t n, __half* __restrict__ out) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < n; e += (size_t) gridDim.x * blockDim.x)
        out[e] = __float2half(__half2float(__ushort_as_half(d[e / 32])) * (float) q[e]);
}
inline void launch_q8s_f16(const int8_t* q, const uint16_t* d, size_t n, __half* out, cudaStream_t s) {
    if ((n & 3u) == 0u && (((uintptr_t) q) & 3u) == 0u && (((uintptr_t) out) & 3u) == 0u) {
        k_q8s_f16_v4<<<grid_for(n >> 2), 256, 0, s>>>(q, d, n >> 2, reinterpret_cast<__half2*>(out));
    } else {
        k_q8s_f16<<<grid_for(n), 256, 0, s>>>(q, d, n, out);
    }
}
static __global__ void k_f32_f16(const float* __restrict__ x, size_t n, __half* __restrict__ y) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < n; e += (size_t) gridDim.x * blockDim.x) y[e] = __float2half(x[e]);
}
static __global__ void k_f32_bf16(const float* __restrict__ x, size_t n, uint16_t* __restrict__ y) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < n; e += (size_t) gridDim.x * blockDim.x) {
        const unsigned u = __float_as_uint(x[e]);
        const unsigned r = u + (0x7fffu + ((u >> 16) & 1u));
        y[e] = (uint16_t) (r >> 16);
    }
}

constexpr int PF_RING_STEPS = pf_ring_steps(NCARD);   // flags a set holds

// out = f16(x) over n values (n even); optional sysfence for direct P2P stores
static __global__ void k_pfr_pack(const float2* __restrict__ x, int n2, __half2* __restrict__ out, unsigned* err, int sysfence = 0) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n2; e += gridDim.x * blockDim.x) {
        const float2 v = x[e];
        if (!(fabsf(v.x) <= RING_MAX && fabsf(v.y) <= RING_MAX)) atomicOr(err, 2u);   // past fp16's range (or NaN)
        out[e] = __floats2half2_rn(v.x, v.y);
    }
#if FNX_HIP || (defined(FNX_CUDA_PEER) && FNX_CUDA_PEER)
    if (sysfence) __threadfence_system();
#endif
}
// out = f16(in + x) over n values (n even); optional sysfence for direct P2P stores
static __global__ void k_pfr_add(const __half2* __restrict__ in, const float2* __restrict__ x, int n2, __half2* __restrict__ out,
                                 unsigned* err, int sysfence = 0) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n2; e += gridDim.x * blockDim.x) {
        const float2 a = __half22float2(in[e]), b = x[e];
        const float2 v = make_float2(a.x + b.x, a.y + b.y);
        if (!(fabsf(v.x) <= RING_MAX && fabsf(v.y) <= RING_MAX)) atomicOr(err, 2u);
        out[e] = __floats2half2_rn(v.x, v.y);
    }
#if FNX_HIP || (defined(FNX_CUDA_PEER) && FNX_CUDA_PEER)
    if (sysfence) __threadfence_system();
#endif
}
// out0 = out1 = f16(in0 + in1) for PIX-first 4-card prefill ring (fuses final add + PXB all-gather push).
static __global__ void k_pfr_add_f16_dual(const __half2* __restrict__ in0, const __half2* __restrict__ in1, int n2,
                                          __half2* __restrict__ out0, __half2* __restrict__ out1, unsigned* err) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n2; e += gridDim.x * blockDim.x) {
        const float2 a = __half22float2(in0[e]), b = __half22float2(in1[e]);
        const float2 v = make_float2(a.x + b.x, a.y + b.y);
        if (!(fabsf(v.x) <= RING_MAX && fabsf(v.y) <= RING_MAX)) atomicOr(err, 2u);
        const __half2 h = __floats2half2_rn(v.x, v.y);
        out0[e] = h;
        if (out1) out1[e] = h;
    }
#if FNX_HIP || (defined(FNX_CUDA_PEER) && FNX_CUDA_PEER)
    if (out1) __threadfence_system();
#endif
}
// out = f32(f16(in0 + in1)) for PIX-first 4-card prefill ring own_out (HCSPLIT).
static __global__ void k_pfr_add_f16_f32(const __half2* __restrict__ in0, const __half2* __restrict__ in1, int n2,
                                         float2* __restrict__ out, unsigned* err) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n2; e += gridDim.x * blockDim.x) {
        const float2 a = __half22float2(in0[e]), b = __half22float2(in1[e]);
        const float2 v = make_float2(a.x + b.x, a.y + b.y);
        if (!(fabsf(v.x) <= RING_MAX && fabsf(v.y) <= RING_MAX)) atomicOr(err, 2u);
        out[e] = __half22float2(__floats2half2_rn(v.x, v.y));
    }
}
// FNX_HOSTRING: a finished part from this card's gather buffer to the next card's, both in host memory, copied by a kernel. A host-to-host
// cudaMemcpyAsync blocks the calling thread until the stream has caught up, and the prompt path enqueues the cards one after the other on
// one thread: card 0's copy waits for a flag only card 1's (not yet enqueued) work sets, so the first read stalled. A kernel does not block.
static __global__ void k_pfr_copy(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n16, int sysfence = 0) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < n16; e += (size_t) gridDim.x * blockDim.x) dst[e] = src[e];
#if FNX_HIP || (defined(FNX_CUDA_PEER) && FNX_CUDA_PEER)
    if (sysfence) __threadfence_system();   // (the destination is the next card's memory)
#endif
}
static __global__ void k_pfr_copy_u32(const unsigned* __restrict__ src, unsigned* __restrict__ dst, size_t n4, int sysfence = 0) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < n4; e += (size_t) gridDim.x * blockDim.x) dst[e] = src[e];
#if FNX_HIP || (defined(FNX_CUDA_PEER) && FNX_CUDA_PEER)
    if (sysfence) __threadfence_system();
#endif
}
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
// Device-VRAM peer flag signal/wait (system-coherent release/acquire without requiring driver cross-GPU stream memops).
static __global__ void __launch_bounds__(32) k_pf_signal_sys(unsigned* flag, unsigned seq) {
    if (threadIdx.x == 0) {
        __threadfence_system();
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(flag), "r"(seq) : "memory");
    }
}
static __global__ void __launch_bounds__(32) k_pf_wait_sys(const unsigned* flag, unsigned seq, unsigned* err) {
    if (threadIdx.x != 0) return;
    const long long t0 = clock64();
    for (;;) {
        unsigned v;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(flag) : "memory");
        if ((int) (v - seq) >= 0) break;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        __nanosleep(32);
#endif
        if (clock64() - t0 > 120000000000LL) {
            if (err) atomicOr(err, 1u);
            break;
        }
    }
}
#endif
// the direct gather's finishing add: f16(in + x) stored into every card's gathered rows (up to NCARD destinations, all host memory)
struct PfGatherDst {
    __half2* p[NCARD];
    int sysfence;   // DMA readers (FNX_PF_DMA=1) need the stores visible system-wide at once; kernel readers never did, and the fence flushes the L2
};
static __global__ void k_pfr_add_gather(const __half2* __restrict__ in, const float2* __restrict__ x, int n2, PfGatherDst dst, unsigned* err) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n2; e += gridDim.x * blockDim.x) {
        const float2 a = __half22float2(in[e]), b = x[e];
        const float2 v = make_float2(a.x + b.x, a.y + b.y);
        if (!(fabsf(v.x) <= RING_MAX && fabsf(v.y) <= RING_MAX)) atomicOr(err, 2u);
        const __half2 h = __floats2half2_rn(v.x, v.y);
#pragma unroll
        for (int d = 0; d < NCARD; ++d) dst.p[d][e] = h;
    }
#if FNX_HIP || (defined(FNX_CUDA_PEER) && FNX_CUDA_PEER)
    // the stores into the other cards' buffers must be visible system-wide before the stream's flag write tells them so
    if (dst.sysfence) __threadfence_system();
#endif
}
#if FNX_HIP || (defined(FNX_CUDA_PEER) && FNX_CUDA_PEER)
// FNX_PF_PEER, small chunks (rows <= p.a2a_rows): vectorized FP16 uint4 (8x FP16 = 16 B, 2x less wire traffic)
// push into every peer's device mailbox + single doorbell, then deterministic FP32 sum in fixed card order 0..NCARD-1
// (zero local arrays -> STACK 0 / LOCAL 0).
static __global__ void __launch_bounds__(256)
k_pfa_push(const float4* __restrict__ x, int n8, uint4* const* __restrict__ peer_box, unsigned* const* __restrict__ peer_flag,
           unsigned* __restrict__ counter, int g, unsigned seq, size_t set_off8, size_t slot8, unsigned* err) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n8; e += gridDim.x * blockDim.x) {
        const float4 a = x[2 * e];
        const float4 b = x[2 * e + 1];
        if (!(fabsf(a.x) <= RING_MAX && fabsf(a.y) <= RING_MAX &&
              fabsf(a.z) <= RING_MAX && fabsf(a.w) <= RING_MAX &&
              fabsf(b.x) <= RING_MAX && fabsf(b.y) <= RING_MAX &&
              fabsf(b.z) <= RING_MAX && fabsf(b.w) <= RING_MAX)) {
            atomicOr(err, 2u);
        }
        const __half2 h0 = __floats2half2_rn(a.x, a.y);
        const __half2 h1 = __floats2half2_rn(a.z, a.w);
        const __half2 h2 = __floats2half2_rn(b.x, b.y);
        const __half2 h3 = __floats2half2_rn(b.z, b.w);
        uint4 pack;
        pack.x = *reinterpret_cast<const unsigned*>(&h0);
        pack.y = *reinterpret_cast<const unsigned*>(&h1);
        pack.z = *reinterpret_cast<const unsigned*>(&h2);
        pack.w = *reinterpret_cast<const unsigned*>(&h3);
#pragma unroll
        for (int d = 0; d < NCARD; ++d)
            if (d != g) peer_box[d][set_off8 + (size_t) g * slot8 + e] = pack;
    }
    __threadfence_system();
    __syncthreads();
    __shared__ bool last;
    if (threadIdx.x == 0) last = atomicAdd(counter, 1u) == gridDim.x - 1;
    __syncthreads();
    if (last && threadIdx.x == 0) {
        __threadfence_system();
        *counter = 0u;
#pragma unroll
        for (int d = 0; d < NCARD; ++d)
            if (d != g) {
#if FNX_HIP
                *(volatile unsigned*) (peer_flag[d] + g) = seq;
#else
                asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(peer_flag[d] + g), "r"(seq) : "memory");
#endif
            }
        __threadfence_system();
    }
}
static __global__ void __launch_bounds__(256)
k_pfa_sum(float* __restrict__ x, int C, const uint4* __restrict__ box, const unsigned* __restrict__ flag, int g, unsigned seq,
          size_t set_off8, size_t slot8, unsigned* err) {
    if (threadIdx.x < NCARD && (int) threadIdx.x != g) {
        const long long t0 = clock64();
        for (;;) {
            unsigned v;
#if FNX_HIP
            v = *(volatile const unsigned*) (flag + threadIdx.x);
#else
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(flag + threadIdx.x) : "memory");
#endif
            if ((int) (v - seq) >= 0) break;
#if FNX_HIP
            __builtin_amdgcn_s_sleep(1);
#elif __CUDA_ARCH__ >= 700
            __nanosleep(32);
#endif
            if (clock64() - t0 > 4000000000LL) { atomicOr(err, 1u); break; }
        }
    }
    __syncthreads();
    __threadfence();
    const int n8 = C * (N / 8);
    float4* x4 = reinterpret_cast<float4*>(x);
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n8; e += gridDim.x * blockDim.x) {
        float2 s0 = make_float2(0.f, 0.f), s1 = make_float2(0.f, 0.f);
        float2 s2 = make_float2(0.f, 0.f), s3 = make_float2(0.f, 0.f);
#pragma unroll
        for (int c = 0; c < NCARD; ++c) {
            float2 w0, w1, w2, w3;
            if (c == g) {
                const float4 a = x4[2 * e];
                const float4 b = x4[2 * e + 1];
                w0 = __half22float2(__floats2half2_rn(a.x, a.y));
                w1 = __half22float2(__floats2half2_rn(a.z, a.w));
                w2 = __half22float2(__floats2half2_rn(b.x, b.y));
                w3 = __half22float2(__floats2half2_rn(b.z, b.w));
            } else {
                const unsigned* src = reinterpret_cast<const unsigned*>(box + set_off8 + (size_t) c * slot8 + e);
                uint4 pk;
#if FNX_HIP
                pk.x = *(const volatile unsigned*) (src + 0);
                pk.y = *(const volatile unsigned*) (src + 1);
                pk.z = *(const volatile unsigned*) (src + 2);
                pk.w = *(const volatile unsigned*) (src + 3);
#else
                pk.x = __ldcv(src + 0);
                pk.y = __ldcv(src + 1);
                pk.z = __ldcv(src + 2);
                pk.w = __ldcv(src + 3);
#endif
                w0 = __half22float2(*reinterpret_cast<const __half2*>(&pk.x));
                w1 = __half22float2(*reinterpret_cast<const __half2*>(&pk.y));
                w2 = __half22float2(*reinterpret_cast<const __half2*>(&pk.z));
                w3 = __half22float2(*reinterpret_cast<const __half2*>(&pk.w));
            }
            if (c == 0) {
                s0 = w0; s1 = w1; s2 = w2; s3 = w3;
            } else {
                s0 = make_float2(s0.x + w0.x, s0.y + w0.y);
                s1 = make_float2(s1.x + w1.x, s1.y + w1.y);
                s2 = make_float2(s2.x + w2.x, s2.y + w2.y);
                s3 = make_float2(s3.x + w3.x, s3.y + w3.y);
            }
        }
        x4[2 * e] = make_float4(s0.x, s0.y, s1.x, s1.y);
        x4[2 * e + 1] = make_float4(s2.x, s2.y, s3.x, s3.y);
    }
}
#endif
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
// MG05: Local VRAM exact-FP32 vectorized adds (high-priority ring_st, 427 GB/s local VRAM)
// paired with hardware Copy-Engine cudaMemcpyPeerAsync (0% SM occupancy during PCIe transfer).
static __global__ void __launch_bounds__(256)
k_pfr_add_f32_v4(float4* __restrict__ dst, const float4* __restrict__ src, int n4) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n4; e += gridDim.x * blockDim.x) {
        const float4 a = dst[e];
        const float4 b = src[e];
        dst[e] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
}
static __global__ void __launch_bounds__(256)
k_pfr_add_f32_dual_v4(float4* __restrict__ dst0, const float4* __restrict__ src0, int n4_0,
                      float4* __restrict__ dst1, const float4* __restrict__ src1, int n4_1) {
    const int n4_max = n4_0 > n4_1 ? n4_0 : n4_1;
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n4_max; e += gridDim.x * blockDim.x) {
        if (e < n4_0) {
            const float4 a = dst0[e];
            const float4 b = src0[e];
            dst0[e] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        }
        if (e < n4_1) {
            const float4 c = dst1[e];
            const float4 d = src1[e];
            dst1[e] = make_float4(c.x + d.x, c.y + d.y, c.z + d.z, c.w + d.w);
        }
    }
}
// MG05: Single-kernel, single-fence, XOR-staggered exact-FP32 P2P all-reduce for small chunks (C <= a2a_rows).
// Caller MUST cap gridDim.x <= resident CTAs per GPU (<= sm_count) so all CTAs are simultaneously resident.
static __global__ void __launch_bounds__(256)
k_pfa_allreduce_f32(float4* __restrict__ x4, int n4,
                    float4* const* __restrict__ peer_box, unsigned* const* __restrict__ peer_flag,
                    const float4* __restrict__ my_box, const unsigned* __restrict__ my_flag,
                    unsigned* __restrict__ counter, int g, unsigned seq,
                    size_t set_off4, size_t slot4, unsigned* err) {
    // 1. XOR-staggered exact-FP32 128-bit peer stores (zero incast on PEX88096 crossbar).
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n4; e += gridDim.x * blockDim.x) {
        const float4 v = x4[e];
#pragma unroll
        for (int k = 1; k < NCARD; ++k) {
            const int d = (NCARD == 2 || NCARD == 4) ? (g ^ k) : ((g + k) % NCARD);
            peer_box[d][set_off4 + (size_t) g * slot4 + e] = v;
        }
    }
    // 2. Single system-scope fence per CTA so all remote stores are globally visible before CTA arrival.
    __threadfence_system();
    __syncthreads();
    __shared__ int is_last;
    if (threadIdx.x == 0) {
        unsigned prev;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(prev) : "l"(counter) : "memory");
#else
        prev = atomicAdd(counter, 1u);
#endif
        is_last = (prev == (unsigned) (gridDim.x - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (is_last && threadIdx.x == 0) {
        *counter = 0u;
#pragma unroll
        for (int k = 1; k < NCARD; ++k) {
            const int d = (NCARD == 2 || NCARD == 4) ? (g ^ k) : ((g + k) % NCARD);
            asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(peer_flag[d] + g), "r"(seq) : "memory");
        }
    }
    // 3. Wait on local VRAM peer flags (ld.acquire.sys guarantees visibility of peer_box stores).
    if (threadIdx.x < NCARD && (int) threadIdx.x != g) {
        const long long t0 = clock64();
        for (;;) {
            unsigned v;
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(my_flag + threadIdx.x) : "memory");
            if ((int) (v - seq) >= 0) break;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            __nanosleep(32);
#endif
            if (clock64() - t0 > 4000000000LL) {
                if (err) atomicOr(err, 1u);
                break;
            }
        }
    }
    __syncthreads();
    // 4. Deterministic exact-FP32 reduction in fixed card order 0..NCARD-1.
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n4; e += gridDim.x * blockDim.x) {
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int c = 0; c < NCARD; ++c) {
            float4 w;
            if (c == g) {
                w = x4[e];
            } else {
                const float4* src4 = my_box + set_off4 + (size_t) c * slot4 + e;
                asm volatile("ld.global.cv.v4.f32 {%0, %1, %2, %3}, [%4];"
                             : "=f"(w.x), "=f"(w.y), "=f"(w.z), "=f"(w.w)
                             : "l"(src4));
            }
            if (c == 0) {
                acc = w;
            } else {
                acc.x += w.x;
                acc.y += w.y;
                acc.z += w.z;
                acc.w += w.w;
            }
        }
        x4[e] = acc;
    }
}

// MG05: Pure Hardware Copy-Engine (cudaMemcpyPeerAsync) exact-FP32 Reduce-Scatter / All-Reduce
// across all NCARD GPUs (NCARD == 2 or NCARD == 4, 2-step PIX-first / hypercube).
// Enqueues all cudaEventRecord calls across cards before any cudaStreamWaitEvent -> 100% deadlock-free,
// 0% SM occupancy during PCIe transfers, 0% SM flag spinning, 100% exact FP32.
template <typename Ring>
inline void pf_ring_ce_f32_all(const Ring* const rings[NCARD], const int devs[NCARD],
                               float* const xs[NCARD], const cudaStream_t st[NCARD],
                               int C, unsigned seq, bool own_out,
                               const cudaEvent_t done[NCARD] = nullptr) {
    static_assert(N % 4 == 0, "N must be a multiple of 4 for float4 exact-FP32 CE ring");
    const int set = (int) (seq & 1u);
    auto r0 = [&](int k) { return k * C / NCARD; };
    auto rows = [&](int k) { return r0(k + 1) - r0(k); };
    auto add_grid = [](int n4) -> unsigned {
        return (unsigned) (std::min<int>)(512, (n4 + 255) / 256);
    };
    if constexpr (NCARD == 2) {
        // Phase 1: Bidirectional Reduce-Scatter via Copy Engine (0->1 part 0, 1->0 part 1).
        for (int g = 0; g < 2; ++g) {
            const int peer = 1 - g;
            const int peer_part = g;
            ckc(cudaSetDevice(devs[g]), "ce ring set");
            ckc(cudaStreamWaitEvent(st[g], rings[peer]->ev_ce_free[set], 0), "ce ring free wait");
            const int nr = rows(peer_part);
            if (nr > 0) {
                ckc(cudaMemcpyPeerAsync(rings[peer]->in_f32[0][set], devs[peer],
                                        xs[g] + (size_t) r0(peer_part) * N, devs[g],
                                        (size_t) nr * N * sizeof(float), st[g]), "ce ring rs2");
            }
            ckc(cudaEventRecord(rings[g]->ev_ce_s1[set], st[g]), "ce ring s1 rec");
        }
        // Phase 2: Local VRAM exact-FP32 add on owned half + mark receive slot free.
        for (int g = 0; g < 2; ++g) {
            const int peer = 1 - g;
            const int my_part = (g + 1) % 2;
            ckc(cudaSetDevice(devs[g]), "ce ring set");
            ckc(cudaStreamWaitEvent(st[g], rings[peer]->ev_ce_s1[set], 0), "ce ring s1 wait");
            const int nr = rows(my_part);
            if (nr > 0) {
                const int n4 = nr * (N / 4);
                k_pfr_add_f32_v4<<<add_grid(n4), 256, 0, st[g]>>>(
                    reinterpret_cast<float4*>(xs[g] + (size_t) r0(my_part) * N),
                    reinterpret_cast<const float4*>(rings[g]->in_f32[0][set]), n4);
            }
            ckc(cudaEventRecord(rings[g]->ev_ce_free[set], st[g]), "ce ring free rec");
            if (own_out && done && done[g]) ckc(cudaEventRecord(done[g], st[g]), "ce ring done");
        }
        if (own_out) return;
        // Phase 3: Bidirectional All-Gather via Copy Engine directly into peer xs[peer] (peer already read peer_part in Phase 1).
        for (int g = 0; g < 2; ++g) {
            const int peer = 1 - g;
            const int my_part = (g + 1) % 2;
            ckc(cudaSetDevice(devs[g]), "ce ring set");
            const int nr = rows(my_part);
            if (nr > 0) {
                ckc(cudaMemcpyPeerAsync(xs[peer] + (size_t) r0(my_part) * N, devs[peer],
                                        xs[g] + (size_t) r0(my_part) * N, devs[g],
                                        (size_t) nr * N * sizeof(float), st[g]), "ce ring ag2");
            }
            ckc(cudaEventRecord(rings[g]->ev_ce_s2[set], st[g]), "ce ring s2 rec");
        }
        // Phase 4: Wait for peer All-Gather completion.
        for (int g = 0; g < 2; ++g) {
            const int peer = 1 - g;
            ckc(cudaSetDevice(devs[g]), "ce ring set");
            ckc(cudaStreamWaitEvent(st[g], rings[peer]->ev_ce_s2[set], 0), "ce ring s2 wait");
            if (done && done[g]) ckc(cudaEventRecord(done[g], st[g]), "ce ring done");
        }
        return;
    } else if constexpr (NCARD == 4) {
        // 2-step PIX-first / hypercube: Step 1 pairs g<->p (0<->1 || 2<->3), Step 2 pairs g<->q (0<->2 || 1<->3).
        // Phase 1: Send pix_q & far_q (2 quarters = S/2) to partner p via Copy Engine.
        for (int g = 0; g < 4; ++g) {
            const int p = rings[g]->ce_p, f = rings[g]->ce_f;
            const int pix_q = (p + 1) % 4, far_q = (f + 1) % 4;
            ckc(cudaSetDevice(devs[g]), "ce ring set");
            ckc(cudaStreamWaitEvent(st[g], rings[p]->ev_ce_free[set], 0), "ce ring free wait p");
            if (rows(pix_q) > 0) {
                ckc(cudaMemcpyPeerAsync(rings[p]->in_f32[0][set], devs[p],
                                        xs[g] + (size_t) r0(pix_q) * N, devs[g],
                                        (size_t) rows(pix_q) * N * sizeof(float), st[g]), "ce ring rs4 s1a");
            }
            if (rows(far_q) > 0) {
                ckc(cudaMemcpyPeerAsync(rings[p]->in_f32[1][set], devs[p],
                                        xs[g] + (size_t) r0(far_q) * N, devs[g],
                                        (size_t) rows(far_q) * N * sizeof(float), st[g]), "ce ring rs4 s1b");
            }
            ckc(cudaEventRecord(rings[g]->ev_ce_s1[set], st[g]), "ce ring s1 rec");
        }
        // Phase 2: Wait for p, fused local VRAM exact-FP32 dual add (my_q into xs[g], pxb_q into in_f32[1]),
        // then send pxb_q partial sum (1 quarter = S/4) to partner q via Copy Engine.
        for (int g = 0; g < 4; ++g) {
            const int p = rings[g]->ce_p, q = rings[g]->ce_q;
            const int my_q = (g + 1) % 4, pxb_q = (q + 1) % 4;
            ckc(cudaSetDevice(devs[g]), "ce ring set");
            ckc(cudaStreamWaitEvent(st[g], rings[p]->ev_ce_s1[set], 0), "ce ring s1 wait");
            const int n4_0 = rows(my_q) * (N / 4);
            const int n4_1 = rows(pxb_q) * (N / 4);
            const int n4_max = n4_0 > n4_1 ? n4_0 : n4_1;
            if (n4_max > 0) {
                k_pfr_add_f32_dual_v4<<<add_grid(n4_max), 256, 0, st[g]>>>(
                    reinterpret_cast<float4*>(xs[g] + (size_t) r0(my_q) * N),
                    reinterpret_cast<const float4*>(rings[g]->in_f32[0][set]), n4_0,
                    reinterpret_cast<float4*>(rings[g]->in_f32[1][set]),
                    reinterpret_cast<const float4*>(xs[g] + (size_t) r0(pxb_q) * N), n4_1);
            }
            ckc(cudaStreamWaitEvent(st[g], rings[q]->ev_ce_free[set], 0), "ce ring free wait q");
            if (rows(pxb_q) > 0) {
                ckc(cudaMemcpyPeerAsync(rings[q]->in_f32[2][set], devs[q],
                                        rings[g]->in_f32[1][set], devs[g],
                                        (size_t) rows(pxb_q) * N * sizeof(float), st[g]), "ce ring rs4 s2");
            }
            ckc(cudaEventRecord(rings[g]->ev_ce_s2[set], st[g]), "ce ring s2 rec");
        }
        // Phase 3: Wait for q, local VRAM exact-FP32 final add on my_q, mark all in_f32[0..2][set] free.
        for (int g = 0; g < 4; ++g) {
            const int q = rings[g]->ce_q;
            const int my_q = (g + 1) % 4;
            ckc(cudaSetDevice(devs[g]), "ce ring set");
            ckc(cudaStreamWaitEvent(st[g], rings[q]->ev_ce_s2[set], 0), "ce ring s2 wait");
            const int nr = rows(my_q);
            if (nr > 0) {
                const int n4 = nr * (N / 4);
                k_pfr_add_f32_v4<<<add_grid(n4), 256, 0, st[g]>>>(
                    reinterpret_cast<float4*>(xs[g] + (size_t) r0(my_q) * N),
                    reinterpret_cast<const float4*>(rings[g]->in_f32[2][set]), n4);
            }
            ckc(cudaEventRecord(rings[g]->ev_ce_free[set], st[g]), "ce ring free rec");
            if (own_out && done && done[g]) ckc(cudaEventRecord(done[g], st[g]), "ce ring done");
        }
        if (own_out) return;
        // Phase 4 (All-Gather Step 1 along q): push finished my_q (S/4) straight into xs[q][my_q].
        for (int g = 0; g < 4; ++g) {
            const int q = rings[g]->ce_q;
            const int my_q = (g + 1) % 4;
            ckc(cudaSetDevice(devs[g]), "ce ring set");
            if (rows(my_q) > 0) {
                ckc(cudaMemcpyPeerAsync(xs[q] + (size_t) r0(my_q) * N, devs[q],
                                        xs[g] + (size_t) r0(my_q) * N, devs[g],
                                        (size_t) rows(my_q) * N * sizeof(float), st[g]), "ce ring ag4 s3");
            }
            ckc(cudaEventRecord(rings[g]->ev_ce_s3[set], st[g]), "ce ring s3 rec");
        }
        // Phase 5 (All-Gather Step 2 along p): wait q, push my_q & pxb_q (S/2) straight into xs[p].
        for (int g = 0; g < 4; ++g) {
            const int p = rings[g]->ce_p, q = rings[g]->ce_q;
            const int my_q = (g + 1) % 4, pxb_q = (q + 1) % 4;
            ckc(cudaSetDevice(devs[g]), "ce ring set");
            ckc(cudaStreamWaitEvent(st[g], rings[q]->ev_ce_s3[set], 0), "ce ring s3 wait");
            if (rows(my_q) > 0) {
                ckc(cudaMemcpyPeerAsync(xs[p] + (size_t) r0(my_q) * N, devs[p],
                                        xs[g] + (size_t) r0(my_q) * N, devs[g],
                                        (size_t) rows(my_q) * N * sizeof(float), st[g]), "ce ring ag4 s4a");
            }
            if (rows(pxb_q) > 0) {
                ckc(cudaMemcpyPeerAsync(xs[p] + (size_t) r0(pxb_q) * N, devs[p],
                                        xs[g] + (size_t) r0(pxb_q) * N, devs[g],
                                        (size_t) rows(pxb_q) * N * sizeof(float), st[g]), "ce ring ag4 s4b");
            }
            ckc(cudaEventRecord(rings[g]->ev_ce_s4[set], st[g]), "ce ring s4 rec");
        }
        // Phase 6: Wait p All-Gather completion.
        for (int g = 0; g < 4; ++g) {
            const int p = rings[g]->ce_p;
            ckc(cudaSetDevice(devs[g]), "ce ring set");
            ckc(cudaStreamWaitEvent(st[g], rings[p]->ev_ce_s4[set], 0), "ce ring s4 wait");
            if (done && done[g]) ckc(cudaEventRecord(done[g], st[g]), "ce ring done");
        }
        return;
    }
}
#endif
// FNX_PF_DMA_CHECK=1: the device copy a DMA made against the host buffer it read, compared by a kernel right after the copy; a block that finds a
// difference prints once (the DMA saw older data than a later load: the peer's stores were not visible to the copy engine yet)
static __global__ void k_pfr_cmp(const uint4* __restrict__ dev, const uint4* __restrict__ host, size_t n16, int card, int what, int rows0, unsigned* err) {
    unsigned bad = 0;
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < n16; e += (size_t) gridDim.x * blockDim.x) {
        const uint4 a = dev[e];
        const unsigned* h = reinterpret_cast<const unsigned*>(host + e);   // uncached loads: what the memory holds now
#if FNX_HIP
        const unsigned b0 = __hip_atomic_load(h + 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM), b1 = __hip_atomic_load(h + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM),
                       b2 = __hip_atomic_load(h + 2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM), b3 = __hip_atomic_load(h + 3, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
        const unsigned b0 = __ldcv(h + 0), b1 = __ldcv(h + 1), b2 = __ldcv(h + 2), b3 = __ldcv(h + 3);   // NVIDIA: uncached loads (ld.global.cv)
#endif
        if (a.x != b0 || a.y != b1 || a.z != b2 || a.w != b3) ++bad;
    }
    if (bad) atomicOr(err, what ? 128u : 64u);   // "prefill: ring error 64" (receive) / 128 (gather)
    (void) card; (void) what; (void) rows0;
}
static __global__ void k_pfr_out(const __half2* __restrict__ ag, float2* __restrict__ x, int n2) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n2; e += gridDim.x * blockDim.x) x[e] = __half22float2(ag[e]);
}
// RCCL's fp16 sum back to x as f32, with the range check the host exchange's adds make (a sum past fp16's range, or NaN: error bit 2)
static __global__ void k_pfr_out_chk(const __half2* __restrict__ ag, float2* __restrict__ x, int n2, unsigned* err) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n2; e += gridDim.x * blockDim.x) {
        const float2 v = __half22float2(ag[e]);
        if (!(fabsf(v.x) <= RING_MAX && fabsf(v.y) <= RING_MAX)) atomicOr(err, 2u);
        x[e] = v;
    }
}

// one direction's sum of x (C rows of N) over the cards, on stream s; this card is at position g of the direction's
// ring (its next card: g + 1 there), by the steps of r.plan (pf_ring_plan.hpp, which describes the algorithm). Each
// copy into the next card is followed by a flag there; the step after waits on this card's flag (stream memory
// operations: no SM time, no host). Both files' ring shapes run it: Flash-Next's PfRing and the 27B's Pf, which holds
// the same buffers and takes its sequence number and copy-engine stream from itself rather than from the caller.
//
// own_out (FNX_PF_HCSPLIT): the sum's consumer works on this card's own part of the rows alone (the part it finishes, (g + 1) % n), so the
// gather half of the ring is skipped: no PASS, no gather flags, and OUT converts only the finished part into x. The part's values are the
// ones the full OUT would give.
template <typename Ring>
inline void pf_ring_run(const Ring& r, int dev, int g, float* x, int C, unsigned seq, unsigned* err, cudaStream_t s, bool own_out = false) {
    if (r.plan.empty() || r.plan.front().part != g) throw std::runtime_error("prefill: the ring's plan is not card " + std::to_string(g) + "'s");
    const int set = (int) (seq & 1u), fin_part = (g + 1) % NCARD;   // the part this card finishes (pf_ring_plan)
    __half* const own_ag = r.dma ? r.dag[set] : r.ag[set];             // where this card's gathered rows are (device with DMA, host without)
    auto r0 = [&](int k) { return k * C / NCARD; };
    auto rows = [&](int k) { return r0(k + 1) - r0(k); };
    auto signal_to = [&](unsigned* dst_flags, int step) {
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        if (r.peer_flags) {
            k_pf_signal_sys<<<1, 32, 0, s>>>(dst_flags + set * PF_RING_STEPS + step, seq);
            return;
        }
#endif
        fnx_stream_write32(s, dst_flags + set * PF_RING_STEPS + step, seq, "ring flag");
    };
    auto wait_at = [&](int step) {
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
        if (r.peer_flags) {
            k_pf_wait_sys<<<1, 32, 0, s>>>(r.flags + set * PF_RING_STEPS + step, seq, err);
            return;
        }
#endif
        fnx_stream_wait32_geq(s, r.flags + set * PF_RING_STEPS + step, seq, "ring wait");
    };
#if FNX_NCARD == 4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    if (r.hier_pix && r.pix_peer >= 0 && r.pxb_peer >= 0 && r.far_peer >= 0) {
        const int p = r.pix_peer, q = r.pxb_peer, f = r.far_peer;
        const int my_q = (g + 1) % 4;
        const int pxb_q = (q + 1) % 4;
        const int pix_q = (p + 1) % 4;
        const int far_q = (f + 1) % 4;
        // Phase 1 (PIX RS): pack pix_q & far_q straight into PIX partner's in[0..1], wait, then add my_q locally and
        // fuse pxb_q add+push straight into PXB partner's in[2].
        if (rows(pix_q) > 0)
            k_pfr_pack<<<grid_for((size_t) rows(pix_q) * N / 2), 256, 0, s>>>(
                (const float2*) (x + (size_t) r0(pix_q) * N), rows(pix_q) * N / 2, (__half2*) r.pin[p][0][set], err, 1);
        if (rows(far_q) > 0)
            k_pfr_pack<<<grid_for((size_t) rows(far_q) * N / 2), 256, 0, s>>>(
                (const float2*) (x + (size_t) r0(far_q) * N), rows(far_q) * N / 2, (__half2*) r.pin[p][1][set], err, 1);
        signal_to(r.pflags[p], 0);
        wait_at(0);
        if (rows(my_q) > 0)
            k_pfr_add<<<grid_for((size_t) rows(my_q) * N / 2), 256, 0, s>>>(
                (const __half2*) r.in[0][set], (const float2*) (x + (size_t) r0(my_q) * N),
                rows(my_q) * N / 2, (__half2*) (own_ag + (size_t) r0(my_q) * N), err, 0);
        if (rows(pxb_q) > 0)
            k_pfr_add<<<grid_for((size_t) rows(pxb_q) * N / 2), 256, 0, s>>>(
                (const __half2*) r.in[1][set], (const float2*) (x + (size_t) r0(pxb_q) * N),
                rows(pxb_q) * N / 2, (__half2*) r.pin[q][2][set], err, 1);
        // Phase 2 (PXB RS): exchange single quarter (C/4) across PXB.
        signal_to(r.pflags[q], 1);
        wait_at(1);
        if (own_out) {
            if (rows(my_q) > 0)
                k_pfr_add_f16_f32<<<grid_for((size_t) rows(my_q) * N / 2), 256, 0, s>>>(
                    (const __half2*) (own_ag + (size_t) r0(my_q) * N), (const __half2*) r.in[2][set],
                    rows(my_q) * N / 2, (float2*) (x + (size_t) r0(my_q) * N), err);
            return;
        }
        // Fused final add + PXB all-gather push of my_q to PXB partner q.
        if (rows(my_q) > 0)
            k_pfr_add_f16_dual<<<grid_for((size_t) rows(my_q) * N / 2), 256, 0, s>>>(
                (const __half2*) (own_ag + (size_t) r0(my_q) * N), (const __half2*) r.in[2][set],
                rows(my_q) * N / 2, (__half2*) (own_ag + (size_t) r0(my_q) * N),
                (__half2*) (r.pag[q][set] + (size_t) r0(my_q) * N), err);
        signal_to(r.pflags[q], 2);
        wait_at(2);
        // Phase 3b (PIX AG): push my_q and pxb_q (2 quarters) over fast PIX to partner p.
        if (rows(my_q) > 0)
            k_pfr_copy<<<grid_for((size_t) rows(my_q) * N / 8), 256, 0, s>>>(
                (const uint4*) (own_ag + (size_t) r0(my_q) * N), (uint4*) (r.pag[p][set] + (size_t) r0(my_q) * N),
                (size_t) rows(my_q) * N / 8, 1);
        if (rows(pxb_q) > 0)
            k_pfr_copy<<<grid_for((size_t) rows(pxb_q) * N / 8), 256, 0, s>>>(
                (const uint4*) (own_ag + (size_t) r0(pxb_q) * N), (uint4*) (r.pag[p][set] + (size_t) r0(pxb_q) * N),
                (size_t) rows(pxb_q) * N / 8, 1);
        signal_to(r.pflags[p], 3);
        wait_at(3);
        k_pfr_out<<<grid_for((size_t) C * N / 2), 256, 0, s>>>((const __half2*) own_ag, (float2*) x, C * N / 2);
        return;
    }
#endif
    auto signal = [&](int step) { signal_to(r.nflags, step); };
    auto wait = [&](int step) { wait_at(step); };
    auto copy = [&](__half* dst, const __half* src, int nrows) {
        if (r.send_kernel) {   // FNX_PF_SEND=kernel or CUDA peer push: kernel copy with optional system fence
            if (nrows > 0)
                k_pfr_copy<<<grid_for((size_t) nrows * N / 8), 256, 0, s>>>((const uint4*) src, (uint4*) dst, (size_t) nrows * N / 8,
                                                                            r.peer_fence ? 1 : 0);
            return;
        }
        ckc(cudaMemcpyAsync(dst, src, (size_t) nrows * N * sizeof(__half), cudaMemcpyDefault, s), "ring copy");   // device -> host buffer
    };
    // FNX_PF_DMA_BARRIER=1 (HIP): after a host -> device copy, an event recorded and waited on in the same stream, so no later kernel of the stream starts
    // before the copy engine is done (a copy engine's completion is not otherwise ordered against the compute queue's next kernel on every runtime)
    auto dma_fence = [&] {
        if (r.fence_ev) {
            ckc(cudaEventRecord(r.fence_ev, s), "dma fence");
            ckc(cudaStreamWaitEvent(s, r.fence_ev, 0), "dma fence");
        }
    };
    // a part can be empty (a chunk of fewer rows than cards: a read cut at a checkpoint): its kernels are skipped, its
    // copies move nothing, its flags still step
    auto add = [&](const __half* in, int part, __half* out) {
        if (rows(part) == 0) return;
        k_pfr_add<<<grid_for((size_t) rows(part) * N / 2), 256, 0, s>>>((const __half2*) in, (const float2*) (x + (size_t) r0(part) * N),
                                                                       rows(part) * N / 2, (__half2*) out, err);
    };
    for (const PfRingOp& o : r.plan) {
        if (own_out) {   // only the reduce-scatter half and this card's finished part
            if (o.k == PfRingOp::PASS || o.k == PfRingOp::SIGNALA || o.k == PfRingOp::WAITA) continue;
            if ((o.k == PfRingOp::SIGNAL || o.k == PfRingOp::WAIT) && o.step >= NCARD - 1) continue;
            if (o.k == PfRingOp::GADD) {   // the finishing add into this card's rows alone
                if (rows(o.part) > 0) {
                    if (r.dma) {
                        ckc(cudaMemcpyAsync(r.din[o.hop][set], r.in[o.hop][set], (size_t) rows(o.part) * N * sizeof(__half), cudaMemcpyDefault, s), "ring in");
                        dma_fence();
                    }
                    add(r.dma ? r.din[o.hop][set] : r.in[o.hop][set], o.part, own_ag + (size_t) r0(o.part) * N);
                }
                continue;
            }
            if (o.k == PfRingOp::OUT) {
                if (rows(fin_part) > 0)
                    k_pfr_out<<<grid_for((size_t) rows(fin_part) * N / 2), 256, 0, s>>>((const __half2*) (own_ag + (size_t) r0(fin_part) * N),
                                                                                     (float2*) (x + (size_t) r0(fin_part) * N), rows(fin_part) * N / 2);
                continue;
            }
        }
        switch (o.k) {
            case PfRingOp::PACK:
                if (rows(o.part) > 0)
                    k_pfr_pack<<<grid_for((size_t) rows(o.part) * N / 2), 256, 0, s>>>((const float2*) (x + (size_t) r0(o.part) * N),
                                                                                       rows(o.part) * N / 2, (__half2*) r.send, err);
                break;
            case PfRingOp::ADD:
                // the slot that arrived in host memory goes to device memory on the copy engine (asynchronous, beside the next chunk's
                // compute), and the add reads it there: a kernel reading host memory stalls its SMs at PCIe speed (FNX_PF_DMA=0: it reads the host slot)
                if (rows(o.part) > 0 && r.dma) {
                    ckc(cudaMemcpyAsync(r.din[o.hop][set], r.in[o.hop][set], (size_t) rows(o.part) * N * sizeof(__half), cudaMemcpyDefault, s),
                        "ring in");
                    dma_fence();
                    if (r.dma_check)
                        k_pfr_cmp<<<grid_for((size_t) rows(o.part) * N / 8), 256, 0, s>>>((const uint4*) r.din[o.hop][set], (const uint4*) r.in[o.hop][set],
                                                                                          (size_t) rows(o.part) * N / 8, g, 0, rows(o.part), err);
                }
                add(r.dma ? r.din[o.hop][set] : r.in[o.hop][set], o.part, o.fin ? own_ag + (size_t) r0(o.part) * N : r.send);
                break;
            case PfRingOp::SEND: copy(r.nin[o.hop][set], r.send, rows(o.part)); break;
            case PfRingOp::PASS:
                if (rows(o.part) > 0) {
                    const size_t off = (size_t) r0(o.part) * N;
                    if (o.part == fin_part && r.dma)   // the part finished here: device -> the next card's host gather buffer, by DMA
                        ckc(cudaMemcpyAsync(r.nag[set] + off, r.dag[set] + off, (size_t) rows(o.part) * N * sizeof(__half), cudaMemcpyDefault, s),
                            "ring gather");
                    else   // a part that arrived (three or more cards), or no DMA: kernel copy
                        k_pfr_copy<<<grid_for((size_t) rows(o.part) * N / 8), 256, 0, s>>>((const uint4*) (r.ag[set] + off), (uint4*) (r.nag[set] + off),
                                                                                       (size_t) rows(o.part) * N / 8, r.peer_fence ? 1 : 0);
                }
                break;
            case PfRingOp::GADD:
                if (rows(o.part) > 0) {
                    // the received slot to device memory by DMA (as ADD), the sum stored into this card's device rows and every other card's
                    // host rows (stores to host memory are posted, they do not stall the SMs as loads do)
                    if (r.dma) {
                        ckc(cudaMemcpyAsync(r.din[o.hop][set], r.in[o.hop][set], (size_t) rows(o.part) * N * sizeof(__half), cudaMemcpyDefault, s),
                            "ring in");
                        dma_fence();
                        if (r.dma_check)
                            k_pfr_cmp<<<grid_for((size_t) rows(o.part) * N / 8), 256, 0, s>>>((const uint4*) r.din[o.hop][set], (const uint4*) r.in[o.hop][set],
                                                                                              (size_t) rows(o.part) * N / 8, g, 0, rows(o.part), err);
                    }
                    PfGatherDst dst;
                    dst.sysfence = (r.dma || r.peer_fence) ? 1 : 0;
                    for (int d = 0; d < NCARD; ++d)
                        dst.p[d] = (__half2*) ((d == g ? own_ag : r.pag[d][set]) + (size_t) r0(o.part) * N);
                    k_pfr_add_gather<<<grid_for((size_t) rows(o.part) * N / 2), 256, 0, s>>>((const __half2*) (r.dma ? r.din[o.hop][set] : r.in[o.hop][set]),
                                                                                           (const float2*) (x + (size_t) r0(o.part) * N),
                                                                                           rows(o.part) * N / 2, dst, err);
                }
                break;
            case PfRingOp::SIGNALA:
                for (int d = 0; d < NCARD; ++d)
                    if (d != g) signal_to(r.pflags[d], NCARD - 1 + pf_gather_slot(NCARD, g, d));
                break;
            case PfRingOp::WAITA:
                for (int j = 0; j < NCARD - 1; ++j) wait_at(NCARD - 1 + j);
                break;
            case PfRingOp::SIGNAL: signal(o.step); break;
            case PfRingOp::WAIT: wait(o.step); break;
            case PfRingOp::OUT:
                // the parts that arrived (everything but the one finished here) go to device memory by DMA, then one kernel reads it all
                if (r.dma)
                    for (int p = 0; p < NCARD; ++p)
                        if (p != fin_part && rows(p) > 0)
                        {
                            ckc(cudaMemcpyAsync(r.dag[set] + (size_t) r0(p) * N, r.ag[set] + (size_t) r0(p) * N, (size_t) rows(p) * N * sizeof(__half),
                                                cudaMemcpyDefault, s), "ring out");
                            dma_fence();
                            if (r.dma_check)
                                k_pfr_cmp<<<grid_for((size_t) rows(p) * N / 8), 256, 0, s>>>((const uint4*) (r.dag[set] + (size_t) r0(p) * N),
                                                                                             (const uint4*) (r.ag[set] + (size_t) r0(p) * N),
                                                                                             (size_t) rows(p) * N / 8, g, 1, rows(p), err);
                        }
                k_pfr_out<<<grid_for((size_t) C * N / 2), 256, 0, s>>>((const __half2*) own_ag, (float2*) x, C * N / 2);
                break;
            default: throw std::runtime_error("prefill: a ring step of unknown kind " + std::to_string((int) o.k));
        }
    }
}

}  // namespace fnx
