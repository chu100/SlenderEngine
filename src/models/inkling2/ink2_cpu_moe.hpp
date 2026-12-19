// src/models/inkling2/ink2_cpu_moe.hpp - MR-7b.2 P3b: the pinned layers' routed experts on the CPU (AVX2/FMA).
//
// **Why this exists.**  P3a cut a decode step from 70.2 to 54.4 ms by capturing the 36-slot resident loop core as one
// CUDA graph, and what was left was the 11 pinned layers: every one of them read its router's picks back to the host,
// staged 8 x (gate/up, down) slices over PCIe, and launched its three product kernels eagerly - 451 eager launches and
// 19.2 ms/token of staging.  But those 11 layers' weights are ALREADY in host RAM (the pinned arena,
// `ink2_residency.hpp`): the H2D copy exists only because the GPU was assumed to be the only thing that could multiply.
// An AVX2/FMA pool over DDR5 does the same 8-expert Situ MoE in place, and the GPU reaches it through a doorbell in
// host-mapped memory, so a pinned layer becomes ONE kernel inside the step's graph instead of a host round trip.
//
// **The protocol** (the shape `src/models/qwen36/`'s HO_GRAPH / HO_THREAD pair proved out):
//
//   GPU: one kernel packs `cur2`, the router's ids and weights into `CpuMoeIo`, publishes `req_seq` after a
//        `__threadfence_system`, polls `done_seq` with `__nanosleep`, then unpacks `out` back into `work.moe`.
//   CPU: a persistent pool polls `req_seq`, computes the layer's top-8 Situ MoE from the pinned arena, release-stores
//        `done_seq`.
//
// **The arithmetic** is the GPU's (`ink2_kernels.cu`'s `moe_gu_kernel` / `situ_kernel` / `moe_down_kernel` /
// `moe_combine_kernel`), operation for operation and in the same order: lane `j` of a 32-wide warp takes elements
// `j, j+32, ...` of a row, the reduction is the same stride-16/8/4/2/1 float tree, Situ is the same expression, each
// product takes the same per-expert scale at the same place, and the combine is `double` over the 8 ranks.  The AVX2
// code keeps 32 lanes as four 8-wide accumulators precisely so the reduction tree is the GPU's (`reduce32`).
//
// **Threading.**  Thread 0 owns the doorbell and is also a compute thread; the rest of the pool parks on a condition
// variable and the request's three phases are delimited by barriers.  `SLENDER_INK2_CPU_THREADS` overrides the width.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "ink2_kernels.hpp"

namespace slender::ink2gpu {

/// The most tokens one doorbell request carries (M = 1..8, matching DSpark's kVerifyMax = 8).
constexpr int kCpuMoeCols = 8;

/// Fallback pool width when OS CPU topology is unavailable (auto-planned from P-core topology when nthreads <= 0).
constexpr int kDefaultThreads = 8;

/// The mapped doorbell and I/O block: ONE of these, shared by the GPU and the pool for the life of the model.
///
/// The two sequence numbers sit on cache lines of their own, so a poll of `done_seq` never invalidates the line the GPU
/// is about to write `req_seq` into.  `layer`, `m`, `ids`, `w` and `x` are written by the GPU each request; the CPU
/// writes `out` and then `done_seq`.  Every field is a plain `float` / `int32_t` so the layout is stable across MSVC and
/// nvcc, and the GPU's address for the block comes from `cudaHostGetDevicePointer`.
struct alignas(64) CpuMoeIo {
    /// GPU -> CPU: the request number (0 is "no request yet"), published after the payload and a system fence.
    uint32_t req_seq;
    uint32_t pad0[15];
    /// CPU -> GPU: the request the pool has finished, published after `out` with a release store.
    uint32_t done_seq;
    uint32_t pad1[15];
    int32_t layer;                      ///< the physical layer this request is for
    int32_t m;                          ///< tokens in the request (1..kCpuMoeCols)
    int32_t ids[kCpuMoeCols][TOPK];     ///< the router's picks, token-major: ids[t][r]
    float w[kCpuMoeCols][TOPK];         ///< the router's weights, the same layout
    float x[kCpuMoeCols][NE];           ///< the layer's normed FFN input, token-major
    float out[kCpuMoeCols][NE];         ///< the combined MoE output, token-major
};

/// One pinned layer as the pool sees it: the arena pointers, the geometry the CUDA kernels use, and host copies of its
/// per-expert scale vectors (512 B a layer - the device's copy is a `cudaMalloc` the CPU cannot dereference).  `ok` is
/// false when a quant type has no AVX2 body here or a shape is not a multiple of 32, and that layer keeps P3a's path.
struct CpuMoeLayer {
    const uint8_t* gu = nullptr;      ///< gate/up expert 0 of this layer, in the pinned arena
    const uint8_t* dn = nullptr;      ///< down expert 0 (gu + gu_bytes)
    size_t gu_expert_bytes = 0;       ///< bytes between two gate/up experts
    size_t dn_expert_bytes = 0;
    size_t gu_row = 0;                ///< bytes of one gate/up row (row_bytes(type, NE))
    size_t dn_row = 0;                ///< bytes of one down row (row_bytes(type, NFF))
    int gu_type = 0, dn_type = 0;
    int gu_rows = 0, dn_rows = 0;     ///< rows of ONE expert: 2 * NFF and NE
    std::vector<float> s_gu, s_dn;    ///< NEXP host floats; empty when the layer carries no scale tensor (L20..L23)
    bool ok = false;
};

/// True when this build has an AVX2 row kernel for `type` and `n_in` is a whole number of 32-value groups.
bool cpu_moe_type_ok(int type, int n_in);
/// True when this CPU can run the pool at all (AVX2 + FMA + F16C, and the OS saves YMM).
bool cpu_moe_have_avx2();

/// The persistent worker pool.  `open` starts the threads; `close` stops and joins them.  Neither touches the device:
/// the caller owns the mapped block and must guarantee no request is in flight when it closes (`cudaStreamSynchronize`
/// first).
class CpuMoe {
public:
    CpuMoe();
    ~CpuMoe();
    CpuMoe(const CpuMoe&) = delete;
    CpuMoe& operator=(const CpuMoe&) = delete;

    /// Start `nthreads` (<= 0: auto-plan from P-core topology via PoolAffinity::Auto; > 0: clamped to 2..32) workers
    /// over `layers` (indexed by physical layer).  `io` is the HOST mapping of the mapped block.
    bool open(CpuMoeIo* io, std::vector<CpuMoeLayer> layers, int nthreads, std::string& err);
    /// Stop the pool and join every thread.  Idempotent; safe from the destructor.
    void close();

    bool ok() const { return running_.load(std::memory_order_acquire); }
    int threads() const { return nthreads_; }
    /// Human-readable thread placement summary (e.g. "8 P-cores" on hybrid CPUs).
    const std::string& affinity_note() const { return affinity_note_; }
    /// How many of the layers this build and this CPU can compute.
    int supported_layers() const;
    /// The mean wall time of one request, in microseconds (0 before the first request).
    double mean_request_us() const;
    /// How many requests the pool has answered.
    uint64_t requests() const { return requests_.load(std::memory_order_relaxed); }

private:
    /// A sense-reversing barrier: the request's phases need no library facility and the hot path is a pause loop.
    class Barrier {
    public:
        explicit Barrier(int n = 1) : n_(n) {}
        void reset(int n) {
            n_ = n;
            count_.store(0, std::memory_order_relaxed);
            sense_.store(0, std::memory_order_relaxed);
        }
        void wait();

    private:
        int n_;
        std::atomic<int> count_{0};
        std::atomic<uint32_t> sense_{0};
    };

    void request_thread(int tid);
    void run_request(int tid, uint32_t seq);
    void compute(int tid);

    CpuMoeIo* io_ = nullptr;
    std::vector<CpuMoeLayer> layers_;
    int nthreads_ = 0;
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_{false};
    std::atomic<uint32_t> current_{0};   ///< the request number every thread takes its turn on
    std::atomic<int> napping_workers_{0};
    std::vector<int> core_for_;          ///< logical CPU ID pinned per thread (-1: unpinned)
    std::string affinity_note_;

    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<std::thread> threads_;

    std::unique_ptr<Barrier> phase_;   ///< between the three phases of a request
    std::unique_ptr<Barrier> done_;    ///< the request's end, after which `done_seq` is published

    std::atomic<uint64_t> requests_{0};
    std::atomic<uint64_t> micros_{0};
    // SLENDER_INK2_CPU_LOG=1: the request's phase split (a tuning diagnostic, leader-only timestamps)
    std::chrono::steady_clock::time_point ph_t0_{}, ph_t_{};
    uint64_t ph_us_[3] = {0, 0, 0};

    std::vector<float> parts_;   ///< [kCpuMoeCols * TOPK][NE] the down products, one row a (token, expert) job
    std::vector<float> g_;       ///< [kCpuMoeCols * TOPK][2 * NFF] the gate/up products
    std::vector<float> act_;     ///< [kCpuMoeCols * TOPK][NFF] the Situ output
};

}  // namespace slender::ink2gpu
