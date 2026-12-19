#pragma once
// dma_batch.hpp - independent host-to-device blob copies as one submission: copy_blobs.
//
// The batched path is midhatn's (PR #807, MIT-compatible contribution): cudaMemcpyBatchAsync for independent
// pinned expert uploads on CUDA 13+, with the Windows alias lookup it found necessary.  eddoursul's fork (F12) uses
// the same call for the adaptive tier's and the prefetch's copies: under WDDM a copy submitted alone raises an
// interrupt when it lands, on the processor its GPU's interrupts go to; a batch raises one.
//
// Modes (SLENDER_DMA_BATCH, read once; `dma_batch_mode()`):
//   0  one cudaMemcpyAsync per blob: exactly the loop the engine always ran
//   1  cudaMemcpyBatchAsync (CUDA 13+, groups of 2..128), the copies in any order, the batch in the stream's
//   2  as 1, plus CUDA 13.4's cudaMemcpyFlagPreferOverlapWithCompute (a hint)
// Every other build (HIP, CUDA before 13) and every single copy or group over 128 takes the loop.  A batch the
// runtime refuses is redone as the loop (with one warning), never dropped: readiness is signalled only for
// uploads that were submitted.
#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace slender::core {

/// The mode: SLENDER_DMA_BATCH (0, 1, 2); unset = the engine's default (`default_mode`, set at the call site's first
/// use; 0 until a measured win makes it 1).
inline int dma_batch_mode(int default_mode = 0) {
    static const int mode = [default_mode] {
        const char* e = std::getenv("SLENDER_DMA_BATCH");
        return e != nullptr && e[0] != '\0' ? std::atoi(e) : default_mode;
    }();
    return mode;
}

/// Default batch mode for dedicated-stream asynchronous refills & adaptive swaps:
/// CUDA 13.4+ defaults to 2 (cudaMemcpyFlagPreferOverlapWithCompute), CUDA 13.0-13.3 to 1, others to 0.
/// Respects SLENDER_DMA_BATCH when set.
inline int dma_batch_async_mode() {
    static const int mode = [] {
        const char* e = std::getenv("SLENDER_DMA_BATCH");
        if (e != nullptr && e[0] != '\0') return std::atoi(e);
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL) && \
    defined(CUDART_VERSION) && CUDART_VERSION >= 13040
        return 2;
#elif !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL) && \
    defined(CUDART_VERSION) && CUDART_VERSION >= 13000
        return 1;
#else
        return 0;
#endif
    }();
    return mode;
}

namespace detail {

// Lock-free O(1) registered host-range table: [host_lo, host_hi) -> dev_base.
// Replaces per-pointer mutex + unordered_map lookups (128x per batch) with a seqlock-protected flat table
// holding the few contiguous pinned arenas (complement, exchange slab, stage buffers).
struct HostRangeTable {
    static constexpr size_t kMaxRanges = 64;
    struct Entry {
        std::atomic<uintptr_t> lo{0};
        std::atomic<uintptr_t> hi{0};
        std::atomic<uintptr_t> dev{0};
    };
    std::mutex write_mu;
    std::atomic<uint32_t> seq{0};
    std::atomic<size_t> count{0};
    Entry entries[kMaxRanges];

    void register_range(const void* host, const void* dev, size_t bytes) {
        if (host == nullptr || dev == nullptr || bytes == 0) return;
        const uintptr_t lo = (uintptr_t) host;
        const uintptr_t hi = lo + (uintptr_t) bytes;
        if (hi <= lo) return;
        const uintptr_t dev_base = (uintptr_t) dev;
        std::lock_guard<std::mutex> lk(write_mu);
        const uint32_t s = seq.load(std::memory_order_relaxed);
        seq.store(s + 1u, std::memory_order_release);
        const size_t n = count.load(std::memory_order_relaxed);
        for (size_t i = 0; i < n; ++i) {
            if (entries[i].lo.load(std::memory_order_relaxed) == lo) {
                entries[i].hi.store(hi, std::memory_order_relaxed);
                entries[i].dev.store(dev_base, std::memory_order_relaxed);
                seq.store(s + 2u, std::memory_order_release);
                return;
            }
        }
        if (n < kMaxRanges) {
            entries[n].lo.store(lo, std::memory_order_relaxed);
            entries[n].hi.store(hi, std::memory_order_relaxed);
            entries[n].dev.store(dev_base, std::memory_order_relaxed);
            count.store(n + 1u, std::memory_order_relaxed);
        }
        seq.store(s + 2u, std::memory_order_release);
    }

    void unregister_range(const void* host) {
        if (host == nullptr) return;
        const uintptr_t lo = (uintptr_t) host;
        std::lock_guard<std::mutex> lk(write_mu);
        const size_t n = count.load(std::memory_order_relaxed);
        size_t idx = n;
        for (size_t i = 0; i < n; ++i) {
            if (entries[i].lo.load(std::memory_order_relaxed) == lo) { idx = i; break; }
        }
        if (idx == n) return;
        const uint32_t s = seq.load(std::memory_order_relaxed);
        seq.store(s + 1u, std::memory_order_release);
        const size_t last = n - 1u;
        if (idx != last) {
            entries[idx].lo.store(entries[last].lo.load(std::memory_order_relaxed), std::memory_order_relaxed);
            entries[idx].hi.store(entries[last].hi.load(std::memory_order_relaxed), std::memory_order_relaxed);
            entries[idx].dev.store(entries[last].dev.load(std::memory_order_relaxed), std::memory_order_relaxed);
        }
        count.store(last, std::memory_order_relaxed);
        seq.store(s + 2u, std::memory_order_release);
    }

    bool lookup(const void* p, const void** out) const {
        const uintptr_t addr = (uintptr_t) p;
        for (;;) {
            const uint32_t s0 = seq.load(std::memory_order_acquire);
            if (s0 & 1u) continue;
            const size_t n = count.load(std::memory_order_relaxed);
            const void* found = nullptr;
            for (size_t i = 0; i < n; ++i) {
                const uintptr_t lo = entries[i].lo.load(std::memory_order_relaxed);
                const uintptr_t hi = entries[i].hi.load(std::memory_order_relaxed);
                if (addr >= lo && addr < hi) {
                    found = (const void*) (entries[i].dev.load(std::memory_order_relaxed) + (addr - lo));
                    break;
                }
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            if (seq.load(std::memory_order_relaxed) == s0) {
                if (found != nullptr) { *out = found; return true; }
                return false;
            }
        }
    }
};

inline HostRangeTable& host_range_table() {
    static HostRangeTable table;
    return table;
}

// Permanent error latch shared across translation units if the driver/runtime ever refuses cudaMemcpyBatchAsync.
inline std::atomic<bool>& batch_disabled() {
    static std::atomic<bool> disabled{false};
    return disabled;
}

// Resolve device-visible alias for a pinned host pointer: lock-free O(1) range table first, runtime fallback otherwise.
inline cudaError_t host_alias(const void* p, const void** out) {
    if (host_range_table().lookup(p, out)) return cudaSuccess;
    void* alias = nullptr;
    const cudaError_t e = cudaHostGetDevicePointer(&alias, const_cast<void*>(p), 0);
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        return e;
    }
    *out = alias;
    return cudaSuccess;
}

}  // namespace detail

inline void dma_register_host_range(const void* host, const void* dev, size_t bytes) {
    detail::host_range_table().register_range(host, dev, bytes);
}

inline void dma_unregister_host_range(const void* host) {
    detail::host_range_table().unregister_range(host);
}

/// Optional post-H2D and pre-D2H hooks (e.g. Pillar S02 transparent EXL3-LA GPU repack / safe D2H unpack).
/// Default nullptr (zero overhead and zero link dependency for callers like dma_batch_parity).
using DmaH2dPostHook = cudaError_t (*)(void* const* dst, const void* const* src, const size_t* bytes, size_t n,
                                       cudaStream_t stream);
using DmaD2hInterceptHook = bool (*)(void* const* dst, const void* const* src, const size_t* bytes, size_t n,
                                     cudaStream_t stream, cudaError_t& out_err);

namespace detail {
inline std::atomic<DmaH2dPostHook>& dma_h2d_post_hook() {
    static std::atomic<DmaH2dPostHook> fn{nullptr};
    return fn;
}
inline std::atomic<DmaD2hInterceptHook>& dma_d2h_intercept_hook() {
    static std::atomic<DmaD2hInterceptHook> fn{nullptr};
    return fn;
}
}  // namespace detail

inline void dma_set_h2d_post_hook(DmaH2dPostHook fn) noexcept {
    detail::dma_h2d_post_hook().store(fn, std::memory_order_release);
}
inline void dma_set_d2h_intercept_hook(DmaD2hInterceptHook fn) noexcept {
    detail::dma_d2h_intercept_hook().store(fn, std::memory_order_release);
}

/// `n` independent H2D copies, dst[i] <- src[i] (bytes[i] each), on `stream`.  The sources are immutable pinned host
/// blobs and the destinations disjoint; the caller keeps them alive until the stream completes.  Ordering with
/// earlier and later work on the stream is that of the copies one by one.  Returns the first error (the loop
/// continues past none: the first failing copy ends it).
inline cudaError_t copy_blobs(void* const* dst, const void* const* src, const size_t* bytes, size_t n,
                              cudaStream_t stream, int batch_mode) {
    if (n == 0) return cudaSuccess;
    size_t off = 0;
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL) && \
    defined(CUDART_VERSION) && CUDART_VERSION >= 13000
    constexpr size_t cap = 128;
    // CUDA 13 forbids legacy NULL stream (0) in cudaMemcpyBatchAsync (returns cudaErrorInvalidValue).
    if (batch_mode != 0 && n > 1 && stream != nullptr &&
        !detail::batch_disabled().load(std::memory_order_relaxed)) {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); dev = 0; }
        cudaMemcpyAttributes attr{};
        attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
        attr.srcLocHint.type = cudaMemLocationTypeHost;
        attr.srcLocHint.id = 0;
        attr.dstLocHint.type = cudaMemLocationTypeDevice;
        attr.dstLocHint.id = dev;
#if CUDART_VERSION >= 13040
        if (batch_mode >= 2) attr.flags = cudaMemcpyFlagPreferOverlapWithCompute;
#endif
        while (off < n) {
            const size_t rem = n - off;
            if (rem == 1) break;
            const size_t m = rem < cap ? rem : cap;
            std::array<const void*, cap> srcs{};
            bool aliased = true;
            for (size_t i = 0; i < m; ++i) {
                if (detail::host_alias(src[off + i], &srcs[i]) != cudaSuccess) { aliased = false; break; }
            }
            if (!aliased) {
                // Non-pinned/unmapped source in this slice: submit this slice via cudaMemcpyAsync without latching.
                for (size_t i = 0; i < m; ++i) {
                    const cudaError_t e = cudaMemcpyAsync(dst[off + i], src[off + i], bytes[off + i],
                                                          cudaMemcpyHostToDevice, stream);
                    if (e != cudaSuccess) return e;
                }
                off += m;
                continue;
            }
            size_t first = 0;
            std::array<void*, cap> dsts{};
            std::array<size_t, cap> sizes{};
            for (size_t i = 0; i < m; ++i) { dsts[i] = dst[off + i]; sizes[i] = bytes[off + i]; }
            const cudaError_t e = cudaMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), m,
                                                       &attr, &first, 1, stream);
            if (e == cudaSuccess) {
                off += m;
                continue;
            }
            if (!detail::batch_disabled().exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr, "slender: cudaMemcpyBatchAsync failed (%s); the uploads go one copy at a time\n",
                             cudaGetErrorString(e));
            }
            (void) cudaGetLastError();
            break;
        }
    }
#else
    (void) batch_mode;
#endif
    for (size_t i = off; i < n; ++i) {
        const cudaError_t e = cudaMemcpyAsync(dst[i], src[i], bytes[i], cudaMemcpyHostToDevice, stream);
        if (e != cudaSuccess) return e;
    }
    if (const DmaH2dPostHook hook = detail::dma_h2d_post_hook().load(std::memory_order_acquire); hook != nullptr) {
        return hook(dst, src, bytes, n, stream);
    }
    return cudaSuccess;
}

/// `n` independent D2H copies, dst[i] <- src[i] (bytes[i] each), on `stream`.  Destinations are disjoint pinned host
/// buffers and sources are device pointers.
inline cudaError_t copy_blobs_d2h(void* const* dst, const void* const* src, const size_t* bytes, size_t n,
                                  cudaStream_t stream, int batch_mode) {
    if (n == 0) return cudaSuccess;
    if (const DmaD2hInterceptHook hook = detail::dma_d2h_intercept_hook().load(std::memory_order_acquire); hook != nullptr) {
        cudaError_t hook_err = cudaSuccess;
        if (hook(dst, src, bytes, n, stream, hook_err)) return hook_err;
    }
    size_t off = 0;
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL) && \
    defined(CUDART_VERSION) && CUDART_VERSION >= 13000
    constexpr size_t cap = 128;
    if (batch_mode != 0 && n > 1 && stream != nullptr &&
        !detail::batch_disabled().load(std::memory_order_relaxed)) {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); dev = 0; }
        cudaMemcpyAttributes attr{};
        attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
        attr.srcLocHint.type = cudaMemLocationTypeDevice;
        attr.srcLocHint.id = dev;
        attr.dstLocHint.type = cudaMemLocationTypeHost;
        attr.dstLocHint.id = 0;
#if CUDART_VERSION >= 13040
        if (batch_mode >= 2) attr.flags = cudaMemcpyFlagPreferOverlapWithCompute;
#endif
        while (off < n) {
            const size_t rem = n - off;
            if (rem == 1) break;
            const size_t m = rem < cap ? rem : cap;
            std::array<void*, cap> dsts{};
            bool aliased = true;
            for (size_t i = 0; i < m; ++i) {
                const void* alias = nullptr;
                if (detail::host_alias(dst[off + i], &alias) != cudaSuccess) { aliased = false; break; }
                dsts[i] = const_cast<void*>(alias);
            }
            if (!aliased) {
                for (size_t i = 0; i < m; ++i) {
                    const cudaError_t e = cudaMemcpyAsync(dst[off + i], src[off + i], bytes[off + i],
                                                          cudaMemcpyDeviceToHost, stream);
                    if (e != cudaSuccess) return e;
                }
                off += m;
                continue;
            }
            size_t first = 0;
            std::array<const void*, cap> srcs{};
            std::array<size_t, cap> sizes{};
            for (size_t i = 0; i < m; ++i) { srcs[i] = src[off + i]; sizes[i] = bytes[off + i]; }
            const cudaError_t e = cudaMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), m,
                                                       &attr, &first, 1, stream);
            if (e == cudaSuccess) {
                off += m;
                continue;
            }
            if (!detail::batch_disabled().exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr, "slender: cudaMemcpyBatchAsync failed (%s); the uploads go one copy at a time\n",
                             cudaGetErrorString(e));
            }
            (void) cudaGetLastError();
            break;
        }
    }
#else
    (void) batch_mode;
#endif
    for (size_t i = off; i < n; ++i) {
        const cudaError_t e = cudaMemcpyAsync(dst[i], src[i], bytes[i], cudaMemcpyDeviceToHost, stream);
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

/// The verifier's form: `n` blobs of `bytes` each into consecutive slots of `dst`.
inline cudaError_t copy_expert_blobs(uint8_t* dst, const uint8_t* const* src, int n, size_t bytes,
                                     cudaStream_t stream, int batch_mode) {
    if (n <= 0) return cudaSuccess;
    constexpr int cap = 128;
    if (batch_mode == 0 || stream == nullptr) {   // the old loop, with no staging of its own
        for (int i = 0; i < n; ++i) {
            const cudaError_t e = cudaMemcpyAsync(dst + (size_t) i * bytes, src[i], bytes, cudaMemcpyHostToDevice, stream);
            if (e != cudaSuccess) return e;
        }
        return cudaSuccess;
    }
    void* d[cap] = {};   // plain arrays: nvcc on Linux (13.0, g++) rejects std::array<T, cap> here ("template argument 2 is invalid")
    const void* s[cap] = {};
    size_t b[cap] = {};
    for (int off = 0; off < n; off += cap) {
        const int m = (n - off) < cap ? (n - off) : cap;
        for (int i = 0; i < m; ++i) {
            d[i] = dst + (size_t) (off + i) * bytes;
            s[i] = src[off + i];
            b[i] = bytes;
        }
        const cudaError_t e = copy_blobs(d, s, b, (size_t) m, stream, batch_mode);
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

}  // namespace slender::core
