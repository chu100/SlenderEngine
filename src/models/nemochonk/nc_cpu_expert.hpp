// src/models/nemochonk/nc_cpu_expert.hpp - Fused single-barrier CPU W4A16 MXFP4 expert runner (NC-4).
//
// Runs one NemoChonk routed expert record (Col4Interleaved layout: W1 [EH, LH] + W2 [LH, EH]) on pinned RAM
// with a SINGLE SpinPool barrier across W1 -> clamped_relu2 -> W2 (eliminating the +25.7% double-barrier tax).
// 100% CUDA-free header.
#pragma once

#include <cstdint>
#include <memory>

#include "slender/kernels/int_groups.hpp"

namespace slender::nemochonk {

class NcCpuExpertPool {
public:
    explicit NcCpuExpertPool(int num_threads = 0);
    ~NcCpuExpertPool();
    NcCpuExpertPool(const NcCpuExpertPool&) = delete;
    NcCpuExpertPool& operator=(const NcCpuExpertPool&) = delete;

    /// Evaluates out[0..LH-1] = weight * (clamped_relu2(x[0..LH-1] @ W1^T) @ W2^T) using a single barrier.
    /// `rec` points to `[w1 col4 buffer][w2 col4 buffer]` in host RAM.
    void run_expert_col4_w4a16(const uint8_t* rec,
                               const slender::kernels::StripLayout& w1_layout,
                               const slender::kernels::StripLayout& w2_layout,
                               const float* x_latent,
                               float route_weight,
                               bool bf16_clamp,
                               float clamp_scale,
                               float* out_latent,
                               float* scratch_mid_eh);

    int num_threads() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace slender::nemochonk
