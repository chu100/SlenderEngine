// src/models/nemochonk/nc_cpu_expert.hpp - NC-4 CPU expert pool (lossless AVX-VNNI vpdpwssd) + router lookahead.
//
// Runs NemoChonk routed experts on pinned RAM with ONE SpinPool barrier across the whole layer:
//   W1 phase:  for every job, out = x_latent @ W1^T            (int16 activation x int8 code, int32 chunk dot)
//              relu2: clamped = bf16_round(16*tanh(v/16)), r = max(clamped, 0), h = r*r
//              each worker quantises its own 32-row-aligned W1 output rows into the per-job int16 activation
//   barrier:   one in-worker barrier (no second dispatch)
//   W2 phase:  for every job, out = h @ W2^T, scaled by route_weight, written to per-job scratch
//   after join: main thread sums the per-job weighted outputs in job order into out_sum (plain stores).
//
// Weights are lossless (E2M1 code table * 0.5 * E8M0); the only approximation is the per-32 symmetric int16
// activation quantisation (exact on an int16 grid: q*2^-10 with amax 32767 -> bit-identical to the FP32 chain).
// The AVX-VNNI path is selected by runtime CPUID (leaf 7 subleaf 1 EAX bit 4); CPUs without it run an AVX2
// exact fallback (madd_epi16 + add_epi32) with the identical per-chunk int32 sums and FP32 FMA order.
//
// 100% CUDA-free header.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "slender/kernels/int_groups.hpp"
#include "nc_ram_kv.hpp"

namespace slender::nemochonk {

/// One expert job: `rec` points at `[W1 col4 buffer][W2 col4 buffer]` in host RAM (W2 at rec + w1.total_bytes).
struct NcCpuExpertJob {
    const uint8_t* rec = nullptr;
    float route_weight = 1.0f;
};

/// Phase 3B.5c P9: cumulative per-pool timing counters (nanoseconds), only advanced when the pool was created with
/// profiling on.  All counters are zero when profiling is off.  `wake_ns` = sum over dispatches of max over active
/// workers of (worker enters the W1 loop - epoch bump); `pure_ns` = sum over dispatches of max over active workers
/// of (W1 loop + W2 loop, excluding the in-worker barrier); `barrier_ns` = main worker's barrier wait;
/// `join_ns` = main thread's final wait for worker completion; `quant_ns` = latent int16x2 quantization;
/// `sum_ns` = ordered job-order output sum; `pin_ns` = per-layer main-thread pin/restore cost; `waves` = dispatches.
struct NcCpuPoolProf {
    uint64_t wake_ns = 0;
    uint64_t pure_ns = 0;
    uint64_t barrier_ns = 0;
    uint64_t join_ns = 0;
    uint64_t quant_ns = 0;
    uint64_t sum_ns = 0;
    uint64_t pin_ns = 0;
    uint64_t waves = 0;
    int last_active = 0;   // active worker count of the most recent dispatch (small-batch policy diagnostics)
};

/// Phase 3B.5c P9 residual helper: phase - (wait_h + wake + pure + nvme + misc).  0 when the five buckets account
/// for the whole cpu_phase_wall (misc is the balancing bucket derived as phase - measured buckets); nonzero only if
/// a bucket over/under-counts.
inline double nc_p9_bucket_residual_us(double phase_us, double wait_h_us, double wake_us, double pure_us,
                                       double nvme_us, double misc_us) {
    return phase_us - (wait_h_us + wake_us + pure_us + nvme_us + misc_us);
}
inline double nc_p9_bucket_residual_pct(double phase_us, double wait_h_us, double wake_us, double pure_us,
                                        double nvme_us, double misc_us) {
    if (!(phase_us > 0.0)) return 0.0;
    return 100.0 * nc_p9_bucket_residual_us(phase_us, wait_h_us, wake_us, pure_us, nvme_us, misc_us) / phase_us;
}

/// Phase 3B.5c topology helpers (exposed for the unit tests): per-core logical CPU groups of the P-cores (hybrid:
/// the SMT=2 cores when SMT is on, else the highest efficiency class; uniform: every core), deterministic ascending.
std::vector<std::vector<int>> nc_cpu_detect_p_core_groups();
/// Orders logical CPUs primary-first: the first logical CPU of every core, then the second of every core, etc.
/// On an SMT=2 hybrid (cores {0,1},{2,3},...) this yields 0,2,4,...,1,3,5,... so an 8-thread pool takes one
/// logical CPU per physical core instead of 4 cores x HT.
std::vector<int> nc_cpu_order_primary_first(const std::vector<std::vector<int>>& groups);
/// CPU ids a pool with `num_threads` pins to: primary-first P-core order truncated to the requested count
/// (clamped to the available P-core logical CPUs); 0 = auto = one CPU per physical P-core (the primaries), e.g.
/// 8 on i7-14700KF; a positive count takes that many P-core logical CPUs (16 = all P-core logical CPUs).  Falls back
/// to 0..hardware_concurrency-1 when topology detection fails.
std::vector<int> nc_cpu_pool_cpus(int num_threads = 0);

/// Phase 3B.5c Task 3: logical CPUs of the E-cores on a hybrid CPU (i7-14700KF: 16..27), ascending.  Determination
/// uses the same Windows `GetLogicalProcessorInformationEx(RelationProcessorCore)` efficiency-class/SMT rule as the
/// P-core helper: a core is a P-core when it has SMT siblings (hybrid with SMT on) or the highest efficiency class
/// (SMT off / uniform); every other core is an E-core.  Empty when the CPU has no E-cores, is not hybrid, or the
/// topology cannot be read (non-Windows, detection failure).  The E-core gather pool below never touches the P-cores.
std::vector<int> nc_cpu_detect_e_cores();

/// Phase 3B.5c Task 3: persistent E-core gather pool for pinned-RAM FP8 KV staging.
///   - up to `num_threads` (default 8) persistent worker threads; each pinned to one E-core logical CPU when E-cores
///     are detected (first `n` E-cores, ascending).  With no E-cores the pool falls back to fewer/unpinned threads
///     (min(num_threads, hardware_concurrency), no affinity change).
///   - workers park on WaitOnAddress (Windows; condvar fallback) between layers, so they do no busy-spinning during
///     the long prefill; ~100 us bounded spin keeps the per-layer wake short during decode.
///   - gather() blocks until the selected rows are copied into the caller's 4-region staging buffer; the caller then
///     issues the single bulk H2D and launches the existing sparse-attention kernels on the scratch buffer.
class NcRamKvGatherPool {
public:
    struct Options {
        int num_threads = 8;  ///< 0 = auto (up to 8); clamped to the available E-cores when E-cores are detected
    };
    explicit NcRamKvGatherPool(const Options& opts = {});
    ~NcRamKvGatherPool();
    NcRamKvGatherPool(const NcRamKvGatherPool&) = delete;
    NcRamKvGatherPool& operator=(const NcRamKvGatherPool&) = delete;

    int num_threads() const;
    /// True when every worker is pinned to an E-core logical CPU (false on the no-E-core fallback).
    bool pinned() const;
    /// Logical CPUs the workers are pinned to (empty when unpinned / fallback).
    std::vector<int> cpus() const;

    /// Gathers selected rows `ids[0..n-1]` of one sparse layer from its pinned host KV arrays into `staging`
    /// (4-region layout from nc_ram_kv_geometry()).  `n` must be in [0, geo.dsa_topk]; rows are split across the
    /// workers in contiguous ranges and each worker copies the same bytes as nc_ram_kv_gather_rows_range().
    void gather(const uint8_t* k, const uint8_t* v, const float* ksc, const float* vsc, const int32_t* ids, int n,
                const NcRamKvGeometry& geo, uint8_t* staging);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class NcCpuExpertPool {
public:
    /// Phase 3B.5c pool configuration.  A field left at -1 falls back to its environment variable:
    ///   num_threads          SLENDER_NC_CPU_THREADS (default 0 = auto: one thread per physical P-core, primary-first:
    ///                        8 on i7-14700KF; an explicit N takes N P-core logical CPUs in primary-first order, e.g.
    ///                        16 = 8 cores x HT, 8 = 8 physical cores)
    ///   spin_us              SLENDER_NC_CPU_SPIN_US (default 3000; 0 = park immediately; clamp 0..1e6)
    ///   small_batch_threads  SLENDER_NC_CPU_SMALL_BATCH_THREADS (default 0 = off)
    ///   small_batch_max      SLENDER_NC_CPU_SMALL_BATCH_MAX (default 3; applies when small_batch_threads > 0)
    struct Options {
        int num_threads = 0;
        int spin_us = -1;
        int small_batch_threads = -1;
        int small_batch_max = -1;
        bool prof = false;
    };

    /// `num_threads == 0` auto-selects the P-core logical CPUs on a hybrid CPU primary-first, one per physical core
    /// (8 on i7-14700KF); a positive value is clamped to the P-core logical CPU set (16 = all P-core logical CPUs).
    /// Primary-first: an 8-thread pool takes one logical CPU per physical core rather than 4 cores x HT.
    /// `prof` enables the P9 per-dispatch timing counters (default off: no clock reads, zero overhead); the engine
    /// passes SLENDER_NC_CPU_PROF=1 || SLENDER_NC_DECODE_PROFILE=1.
    explicit NcCpuExpertPool(int num_threads = 0, bool prof = false);
    explicit NcCpuExpertPool(const Options& opts);
    ~NcCpuExpertPool();
    NcCpuExpertPool(const NcCpuExpertPool&) = delete;
    NcCpuExpertPool& operator=(const NcCpuExpertPool&) = delete;

    int num_threads() const;
    /// True when this CPU has AVX-VNNI (CPUID leaf 7 subleaf 1 EAX bit 4): the vpdpwssd kernel path is used.
    bool avx_vnni() const;
    /// P9 cumulative timers (all zero when the pool was created without profiling).
    NcCpuPoolProf prof() const;
    /// Phase 3B.5c: pin the calling (main) thread to the pool's first CPU once (idempotent; restored by unpin_main()
    /// or the pool destructor).  The engine calls this once at open so no per-layer SetThreadAffinityMask syscalls
    /// run in the decode hot path.  Never called automatically: unit tests and other callers keep OS default
    /// affinity unless they opt in.
    void pin_main();
    void unpin_main();
    bool main_pinned() const;

    /// Single-barrier layer dispatch over `num_jobs` experts (1..64):
    ///   out_sum[0..w2.rows-1] = sum_j route_weight_j * (relu2(x_latent @ W1_j^T) @ W2_j^T).
    /// `x_latent` has w1.cols floats; `out_sum` may live in pinned host memory (plain stores).
    void run_layer_col4_vpdpwssd(const NcCpuExpertJob* jobs, int num_jobs,
                                 const slender::kernels::StripLayout& w1_layout,
                                 const slender::kernels::StripLayout& w2_layout,
                                 const float* x_latent, bool bf16_clamp, float* out_sum);

    /// Phase 3B.5c wave API: runs ONLY the subset `job_idx[0..subset_n-1]` of `jobs[0..num_jobs-1]` and writes each
    /// job's weighted output into its own slot `out_jobs[job_idx[g] * w2.rows ..]` of the pool's scratch buffer
    /// (same per-job arithmetic and bits as run_layer_col4_vpdpwssd).  `quantize_latent=false` reuses the latent
    /// int16x2 quantisation from the previous call of the same layer (the second wave).  The active thread count
    /// follows the small-batch policy on the total `num_jobs`.  Finish with sum_jobs_col4().
    void run_jobs_col4_vpdpwssd(const NcCpuExpertJob* jobs, int num_jobs, const int* job_idx, int subset_n,
                                const slender::kernels::StripLayout& w1_layout,
                                const slender::kernels::StripLayout& w2_layout, const float* x_latent,
                                bool bf16_clamp, bool quantize_latent = true);
    /// Sums the per-job scratch in ascending job-slot order: out_sum[r] = sum_{j=0..num_jobs-1} out_jobs[j][r]
    /// (the same ordered float sum as run_layer_col4_vpdpwssd).  `ld` = per-job row count (w2.rows).
    void sum_jobs_col4(int num_jobs, int ld, float* out_sum);

    /// Convenience wrapper: one expert, route weight 1.0, out_latent[0..w2.rows-1] = relu2(x @ W1^T) @ W2^T.
    void run_expert_col4_vpdpwssd(const uint8_t* rec,
                                  const slender::kernels::StripLayout& w1_layout,
                                  const slender::kernels::StripLayout& w2_layout,
                                  const float* x_latent, bool bf16_clamp, float* out_latent);

    /// NC-4 lookahead on the same worker pool: computes scores[e] = sigmoid(dot(gate[e], h_sc)) + bias[e] across the
    /// P-core threads (the d=+1 next-router gate is 512x3072 BF16 = 3 MiB/layer; one thread reads it at ~5 GB/s)
    /// and returns the top-K expert ids in descending score order (lower id wins ties).  Same arithmetic and results as
    /// nc_lookahead_topk_bf16 below; K <= 64.
    void lookahead_topk_bf16(const uint16_t* gate_bf16, const float* bias, const float* h_sc, int num_experts,
                             int hidden, int K, int32_t* out_ids);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// NC-4 lookahead: scores[e] = sigmoid(dot(gate[e], h_sc)) + bias[e] (gate is BF16 [num_experts, hidden]); writes
/// the top-K expert ids in descending score order (lower id wins ties). AVX2/FMA fast path when available, scalar
/// fallback otherwise (runtime CPUID). K <= 64. out_ids must have room for K.
void nc_lookahead_topk_bf16(const uint16_t* gate_bf16, const float* bias, const float* h_sc, int num_experts,
                            int hidden, int K, int32_t* out_ids);

/// NC-4 test/bench hook: single-threaded GEMV y[0..layout.rows-1] = W @ x on ONE col4 MXFP4 matrix buffer
/// (`mat_buf`: codes at layout.low_codes_off, scales at layout.scales_off; for a bank record W2 is
/// rec + w1_layout.total_bytes).  Quantises x per-32 symmetric int16 exactly like the pool.  use_vnni=true runs
/// the vpdpwssd path (returns false and writes nothing if the CPU lacks AVX-VNNI); use_vnni=false runs the exact
/// AVX2 madd_epi16 fallback.  Used by the unit test to check W1 and W2 alone against an FP32 block-FMA reference
/// and to verify the VNNI and AVX2 paths are bit-identical.
bool nc_cpu_expert_gemv_col4(const uint8_t* mat_buf, const slender::kernels::StripLayout& layout, const float* x,
                             bool use_vnni, float* y);

}  // namespace slender::nemochonk
