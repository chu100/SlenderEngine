// src/split/src/split_lora.hpp - Zero-extra-comm TP-sharded GGUF LoRA adapter loader for slender-split.
//
// Loads and stacks M >= 1 canonical llama.cpp GGUF LoRA adapters (2D dense + 3D MoE) using fnx::Gguf
// (OpenMode::SingleFile) and slender::core::LoraTensor / LoraMoeTensor / LoraLayer POD views, sharding
// every layer across all NCARD GPUs to match each card's Model::cards[c] geometry (including asymmetric
// TP weights) into ONE contiguous device arena per card:
//   - Replicated:     token_embd (host F16 copy added in Engine::embed_token), router (ffn_gate_inp),
//                     shexp_gate_inp, idx_q, idx_k, ple_key, ple_value, hc_*
//   - Column-parallel (full A, sharded B_T along out_dim owned by card c):
//                     attn_qkv, attn_gate, ssm_alpha, ssm_beta, attn_q, attn_k, attn_v,
//                     ffn_gate_shexp, ffn_up_shexp, ffn_gate_exps, ffn_up_exps, output.weight
//   - Row-parallel    (sharded A along in_dim owned by card c, full replicated B_T -> ZERO extra comm
//                     because sum_c B(A_c x_c) = B(sum_c A_c x_c) inside existing ring_sum / pf_ring):
//                     attn_output, ssm_out (exact non-contiguous vheads order),
//                     ffn_down_shexp, 3D MoE ffn_down_exps
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <utility>
#include <vector>

#include "kernels.hpp"
#include "model.hpp"
#include "slender/core/lora.hpp"

#include "fnx_ns.hpp"
namespace FNX_NS {

struct CardLora {
    int dev = -1;
    void* d_arena = nullptr;
    size_t vram_bytes = 0;

    std::vector<slender::core::LoraLayer> layers;
    std::vector<uint8_t> layer_active;

    const slender::core::LoraTensor* output_weight = nullptr;
    const slender::core::LoraTensor* ple_key = nullptr;
    const slender::core::LoraTensor* ple_value = nullptr;

    // Stable storage for POD views pointed to by layers / output_weight / ple_*.
    std::deque<slender::core::LoraTensor> dense_storage;
    std::deque<slender::core::LoraMoeTensor> moe_storage;

    const slender::core::LoraLayer* layer(int l) const {
        if (l < 0 || static_cast<size_t>(l) >= layers.size() || !layer_active[static_cast<size_t>(l)])
            return nullptr;
        return &layers[static_cast<size_t>(l)];
    }
};

struct HostEmbdLora {
    int32_t vocab = 0;
    int32_t n_embd = 0;
    int32_t rank = 0;
    std::vector<uint16_t> a;     // F16 [vocab, rank] (rank contiguous per token)
    std::vector<uint16_t> b_t;   // F16 [rank, n_embd] (n_embd contiguous)
    std::vector<float> scales;   // FP32 [rank]

    bool valid() const {
        return rank > 0 && vocab > 0 && n_embd > 0 && !a.empty() && !b_t.empty() && !scales.empty();
    }
};

struct LoraGemmShape {
    int32_t rank = 0;
    int32_t in_dim = 0;
    int32_t out_dim = 0;
    bool operator<(const LoraGemmShape& o) const {
        if (rank != o.rank) return rank < o.rank;
        if (in_dim != o.in_dim) return in_dim < o.in_dim;
        return out_dim < o.out_dim;
    }
    bool operator==(const LoraGemmShape& o) const {
        return rank == o.rank && in_dim == o.in_dim && out_dim == o.out_dim;
    }
};

class SplitLoraSet {
public:
    SplitLoraSet() = default;
    ~SplitLoraSet();
    SplitLoraSet(const SplitLoraSet&) = delete;
    SplitLoraSet& operator=(const SplitLoraSet&) = delete;
    SplitLoraSet(SplitLoraSet&& o) noexcept;
    SplitLoraSet& operator=(SplitLoraSet&& o) noexcept;

    /// Load and shard M >= 0 `(path, scale)` GGUF LoRA adapters onto all `m.cards` devices.
    bool load(const Model& m, const std::vector<std::pair<std::string, float>>& specs, std::string& err);

    /// Release all per-card GPU arenas and clear loaded adapter state.
    void clear();

    /// FNV-1a 64-bit digest over file paths, sizes, mtimes, scales, and tensor dims (0 when empty).
    uint64_t digest() const { return digest_; }

    const CardLora& card(int c) const { return cards_[static_cast<size_t>(c)]; }

    bool empty() const { return n_dense_ == 0 && n_moe_ == 0 && !embd_.valid(); }
    bool has_token_embd() const { return embd_.valid(); }
    bool has_output() const { return has_output_; }
    bool has_any_moe() const { return n_moe_ > 0; }
    int32_t max_rank() const { return max_rank_; }
    size_t vram_bytes_per_card(int c) const {
        return (c >= 0 && static_cast<size_t>(c) < cards_.size()) ? cards_[static_cast<size_t>(c)].vram_bytes : 0;
    }
    size_t total_vram_bytes() const {
        size_t tot = 0;
        for (const auto& c : cards_) tot += c.vram_bytes;
        return tot;
    }
    std::string summary() const;

    /// Adds host-side `token_embd` LoRA delta into `out[0..n_embd-1]` for token `tok`.
    void add_token_embd(int tok, float* out, int n_embd) const;

    /// Unique dense `(rank, in_dim, out_dim)` shapes present on card `c` (for CUDA 13.x cuBLAS pre-warm).
    std::vector<LoraGemmShape> prefill_dense_shapes(int c) const;

private:
    std::vector<CardLora> cards_;
    HostEmbdLora embd_;
    int32_t max_rank_ = 0;
    uint64_t digest_ = 0;
    int n_files_ = 0;
    size_t n_dense_ = 0;
    size_t n_moe_ = 0;
    bool has_output_ = false;
};

/// Convenience overload forwarding `slender::core::LoraMoeTensor` fields into `fnx::lora_moe_jobs_add`.
template <typename JobT>
inline void lora_moe_jobs_add(const void* x, bool x_is_f16, bool apply_swiglu_from_gu,
                              const JobT* jobs, const int* njobs, int njobs_cap,
                              const slender::core::LoraMoeTensor& lt,
                              float* y, int ldx, int ldy, void* st) {
    lora_moe_jobs_add<JobT>(x, x_is_f16, apply_swiglu_from_gu,
                            jobs, njobs, njobs_cap,
                            lt.d_a, lt.d_b_t, lt.d_scales,
                            lt.in_dim, lt.out_dim, lt.rank, lt.n_expert,
                            y, ldx, ldy, st);
}

}  // namespace fnx
