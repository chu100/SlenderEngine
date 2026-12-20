// src/models/gemma4/g4_cpu_experts.hpp - GPU-doorbell CPU ExpertPool server for Gemma 4 cold MoE experts.
//
// Zero host synchronization on the CUDA stream (100% CUDA-Graph capturable for both T=1 and T=2..8 verify):
//   1. `route_plan_and_ring` runs router first, splits picks into VRAM hits vs cold misses, copies normalized `he`
//      for tokens with cold misses + `ids` into mapped pinned RAM, and rings `bell->ring`.
//   2. GPU immediately executes Dense FFN + GPU-resident `experts_grouped(hits)` concurrently while the CPU pool
//      streams deduplicated cold experts from pinned DDR at full host memory bandwidth.
//   3. Host writes cold expert outputs directly to mapped `out_m` and release-stores `bell->done = ticket`.
//   4. `post_moe_combine_hybrid` spin-waits on `bell->done == ticket` (skipped in 0 PCIe reads when a layer had
//      zero cold picks) and combines GPU `ey` + mapped `out_dev` directly into the MoE weighted sum.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace slender::models::gemma4 {

class G4Tier;
struct G4ColdCand;

/// Cache-line-separated mapped doorbell between GPU stream and host CPU ExpertPool thread.
struct alignas(64) G4MoeBell {
    alignas(64) uint32_t ring;    // GPU release-stores: 1u | (layer << 8) | (T << 16); host clears to 0
    alignas(64) uint32_t ticket;  // GPU stores monotonic non-zero ticket before ring
    alignas(64) uint32_t done;    // host release-stores ticket when cold expert outputs are in out_m
    alignas(64) uint32_t abort;   // host release-stores 1 on teardown/error to release GPU spin
};

struct G4CpuExpertStats {
    long long rings = 0;
    long long unique_experts = 0;
    long long total_picks = 0;
    double cpu_ms = 0.0;
    int workers = 0;
};

class G4CpuExperts {
public:
    G4CpuExperts();
    ~G4CpuExperts();
    G4CpuExperts(const G4CpuExperts&) = delete;
    G4CpuExperts& operator=(const G4CpuExperts&) = delete;

    /// Initializes the CPU ExpertPool (with PoolAffinity::Auto for P-core affinity on hybrid CPUs), mapped buffers,
    /// per-layer GeGLU NativeFmt descriptors, and background doorbell server thread.
    /// Returns false (with `err` filled) if any layer's quant format is unsupported by CPU native experts.
    bool init(const G4Tier& tier, int n_layers, int n_expert, int top_k, int n_embd, int n_ff_exp, int max_t,
              const std::vector<int>& gu_type, const std::vector<int>& d_type, const std::vector<size_t>& gu_pad,
              const std::vector<size_t>& exp_bytes, std::string& err);

    /// Wakes the server thread if it napped after idle spin (call before launching a decode/verify graph).
    void wake();

    /// Signals abort on the doorbell (used before stream sync on shutdown/error).
    void signal_abort();

    G4MoeBell* bell_dev() const;
    float* x_dev() const;
    int32_t* ids_dev() const;
    float* out_dev() const;
    uint32_t* d_seq() const;
    uint32_t* d_layer_rang() const;
    int workers() const;
    std::string placement_line() const;
    G4CpuExpertStats stats() const;
    /// ADAPT_FETCH=2: Drains host-observed cold expert misses (`hits`, `max_nt`) since the last call
    /// and returns total cold picks observed in that window (zero D2H copy / zero GPU sync).
    long long drain_cold_cands(std::vector<G4ColdCand>& out);
    void reset_cold_cands();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace slender::models::gemma4
