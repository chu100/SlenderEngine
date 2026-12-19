// src/models/minicpm5/minicpm5_gpu.hpp - MiniCPM5-15B-A2.5B GPU forward & DSpark speculative decode contract.
#pragma once

#include <cstdint>
#include <memory>
#include <string>

namespace slender::mcpm5 {
struct Mcpm5Model;
}

namespace slender::mcpm5gpu {

struct GpuOptions {
    int max_context = 32768;
    int max_cols = 0;          // 0 = adaptive
    int spec_max = 1;          // 1 = off, 2..8 = DSpark
    double vram_budget_gib = 0.0;   // > 0 caps total VRAM budget (--vram-budget / SLENDER_MCPM5_VRAM_MIB)
    double expert_vram_gib = 0.0;   // > 0 caps expert VRAM budget (--expert-vram / SLENDER_MCPM5_EXPERT_VRAM_GIB)
    std::string dspark_path;   // optional override; auto-locates sibling/dspark dir if empty
};

class GpuModel {
public:
    ~GpuModel();
    GpuModel(const GpuModel&) = delete;
    GpuModel& operator=(const GpuModel&) = delete;

    static std::unique_ptr<GpuModel> open(const slender::mcpm5::Mcpm5Model& host, const GpuOptions& opt, std::string& err);
    void reset();
    void prefill(const int32_t* tokens, int n_tokens, float* logits_out);
    void step(int32_t tok, int pos, float* logits_out);
    // Returns number of committed tokens (1..spec_max) written to `out_tokens`, and if `logits_out != nullptr` copies last token logits.
    int spec_step(int32_t tok, int pos, int32_t* out_tokens, int max_out, float* logits_out);
    bool spec_active() const;
    int vocab_size() const;
    void print_stats() const;

private:
    struct Impl;
    explicit GpuModel(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace slender::mcpm5gpu
