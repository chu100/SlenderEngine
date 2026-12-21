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

#include "slender/kernels/int_groups.hpp"

namespace slender::nemochonk {

/// One expert job: `rec` points at `[W1 col4 buffer][W2 col4 buffer]` in host RAM (W2 at rec + w1.total_bytes).
struct NcCpuExpertJob {
    const uint8_t* rec = nullptr;
    float route_weight = 1.0f;
};

class NcCpuExpertPool {
public:
    /// `num_threads == 0` auto-selects the P-core logical CPUs on a hybrid CPU (16 on i7-14700KF) or all logical
    /// CPUs on a uniform CPU; an explicit positive value is clamped to that set.
    explicit NcCpuExpertPool(int num_threads = 0);
    ~NcCpuExpertPool();
    NcCpuExpertPool(const NcCpuExpertPool&) = delete;
    NcCpuExpertPool& operator=(const NcCpuExpertPool&) = delete;

    int num_threads() const;
    /// True when this CPU has AVX-VNNI (CPUID leaf 7 subleaf 1 EAX bit 4): the vpdpwssd kernel path is used.
    bool avx_vnni() const;

    /// Single-barrier layer dispatch over `num_jobs` experts (1..64):
    ///   out_sum[0..w2.rows-1] = sum_j route_weight_j * (relu2(x_latent @ W1_j^T) @ W2_j^T).
    /// `x_latent` has w1.cols floats; `out_sum` may live in pinned host memory (plain stores).
    void run_layer_col4_vpdpwssd(const NcCpuExpertJob* jobs, int num_jobs,
                                 const slender::kernels::StripLayout& w1_layout,
                                 const slender::kernels::StripLayout& w2_layout,
                                 const float* x_latent, bool bf16_clamp, float* out_sum);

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
