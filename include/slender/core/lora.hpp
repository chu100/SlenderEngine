// include/slender/core/lora.hpp - canonical llama.cpp GGUF LoRA adapter loader (2D dense + 3D MoE).
//
// Supports loading and stacking M >= 1 GGUF LoRA adapter files (each with its own user scale) into ONE
// contiguous GPU arena (zero fragmentation), pre-transposing B from [out, r] -> [r, out] (and 3D
// [NE, out, r] -> [NE, r, out]) at load time so both A and B_T have contiguous innermost axes for
// coalesced GPU/CPU access.
//
// All POD view structs (`LoraTensor`, `LoraMoeTensor`, `SharedExpertLora`, `MoeExpertLora`, `LoraLayer`)
// and the atomic active-LoRA slot are pure C++ with no CUDA header dependency so CPU/Metal/SYCL targets
// include this header cleanly without linking `lora.cpp`.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace slender::core {

class WeightTable;

/// 2D linear LoRA adapter concatenated across M loaded `--lora` files.
/// Standard linear projections:
///   - `d_a`:      F16 [rank, in_dim]  (`in_dim` contiguous)
///   - `d_b_t`:    F16 [rank, out_dim] (`out_dim` contiguous, pre-transposed at load time)
///   - `d_scales`: FP32 [rank], `d_scales[k] = adapter_scale * (alpha != 0 ? alpha / r_m : 1.0f)`
/// Flipped `token_embd.weight` embedding lookup:
///   - `in_dim = n_vocab`, `out_dim = n_embd`
///   - `d_a`:      F16 [n_vocab, rank] (`rank` contiguous, row-indexed by token id)
///   - `d_b_t`:    F16 [rank, n_embd]  (`n_embd` contiguous)
struct LoraTensor {
    int32_t in_dim = 0;
    int32_t out_dim = 0;
    int32_t rank = 0;
    const void* d_a = nullptr;
    const void* d_b_t = nullptr;
    const float* d_scales = nullptr;
    float single_scale = 0.0f;
    bool uniform_scale = true;
};

/// 3D MoE LoRA adapter `[in_dim, out_dim, n_expert]` concatenated across M loaded `--lora` files.
/// Keeps host F16/FP32 copies (`h_a`, `h_b_t`, `h_scales`) alongside GPU pointers for CPU MoE miss workers.
struct LoraMoeTensor {
    int32_t in_dim = 0;
    int32_t out_dim = 0;
    int32_t rank = 0;
    int32_t n_expert = 0;
    const void* d_a = nullptr;         ///< Device F16 [n_expert, rank, in_dim]
    const void* d_b_t = nullptr;       ///< Device F16 [n_expert, rank, out_dim]
    const float* d_scales = nullptr;   ///< Device FP32 [rank]
    const uint16_t* h_a = nullptr;     ///< Host F16 [n_expert, rank, in_dim]
    const uint16_t* h_b_t = nullptr;   ///< Host F16 [n_expert, rank, out_dim]
    const float* h_scales = nullptr;   ///< Host FP32 [rank]
};

struct SharedExpertLora {
    const LoraTensor* gate = nullptr;
    const LoraTensor* up = nullptr;
    const LoraTensor* down = nullptr;
    bool any() const { return gate != nullptr || up != nullptr || down != nullptr; }
};

struct MoeExpertLora {
    const LoraMoeTensor* gate = nullptr;
    const LoraMoeTensor* up = nullptr;
    const LoraMoeTensor* down = nullptr;
    bool any() const { return gate != nullptr || up != nullptr || down != nullptr; }
};

/// F04: Scoped MoE prefill LoRA descriptor passed directly into fused 2-pass IMMA MoE kernels.
/// `expert_ids` maps local group index `g` -> global expert id (nullptr means identity `g`).
struct MoePrefillLora {
    const LoraMoeTensor* gate = nullptr;
    const LoraMoeTensor* up = nullptr;
    const LoraMoeTensor* down = nullptr;
    const int32_t* expert_ids = nullptr;
    bool has_gu() const { return gate != nullptr || up != nullptr; }
    bool has_down() const { return down != nullptr; }
    bool any() const { return gate != nullptr || up != nullptr || down != nullptr; }
};

struct LoraLayer {
    // GDN projections
    const LoraTensor* attn_qkv = nullptr;
    const LoraTensor* attn_gate = nullptr;
    const LoraTensor* ssm_alpha = nullptr;
    const LoraTensor* ssm_beta = nullptr;
    const LoraTensor* ssm_out = nullptr;
    // QSA / Full attention projections
    const LoraTensor* attn_q = nullptr;
    const LoraTensor* attn_k = nullptr;
    const LoraTensor* attn_v = nullptr;
    const LoraTensor* attn_output = nullptr;
    const LoraTensor* idx_k = nullptr;
    const LoraTensor* idx_q = nullptr;
    // Router & shared expert scalar gate
    const LoraTensor* router = nullptr;
    const LoraTensor* shexp_gate_inp = nullptr;
    // Hyper-connection projections
    const LoraTensor* hc_attn_down = nullptr;
    const LoraTensor* hc_attn_up = nullptr;
    const LoraTensor* hc_attn_inject = nullptr;
    const LoraTensor* hc_ffn_down = nullptr;
    const LoraTensor* hc_ffn_up = nullptr;
    const LoraTensor* hc_ffn_inject = nullptr;
    // Dense FFN (non-MoE layers, if present)
    const LoraTensor* ffn_gate = nullptr;
    const LoraTensor* ffn_up = nullptr;
    const LoraTensor* ffn_down = nullptr;
    // Shared expert & 3D routed MoE experts
    SharedExpertLora shexp;
    MoeExpertLora moe;

    bool has_moe() const { return moe.any(); }
    bool has_moe_gu() const { return moe.gate != nullptr || moe.up != nullptr; }
    bool has_shexp() const { return shexp.any(); }
    bool any() const {
        return attn_qkv || attn_gate || ssm_alpha || ssm_beta || ssm_out ||
               attn_q || attn_k || attn_v || attn_output || idx_k || idx_q ||
               router || shexp_gate_inp ||
               hc_attn_down || hc_attn_up || hc_attn_inject ||
               hc_ffn_down || hc_ffn_up || hc_ffn_inject ||
               ffn_gate || ffn_up || ffn_down ||
               shexp.any() || moe.any();
    }
};

class LoraSet {
public:
    LoraSet() = default;
    ~LoraSet();
    LoraSet(const LoraSet&) = delete;
    LoraSet& operator=(const LoraSet&) = delete;
    LoraSet(LoraSet&& o) noexcept;
    LoraSet& operator=(LoraSet&& o) noexcept;

    /// Load and stack M >= 0 `(path, scale)` GGUF LoRA adapters into one contiguous GPU arena.
    /// Validates `general.type == "adapter"`, `adapter.type == "lora"`, and `general.architecture`
    /// (when `expected_arch` is non-empty).
    bool load(const std::vector<std::pair<std::string, float>>& specs,
              const std::string& expected_arch, int n_layers, std::string& err);

    /// Release GPU arena and clear all loaded adapter state.
    void clear();

    /// FNV-1a digest over file paths, sizes, mtimes, and scales (0 when empty), for KV/session invalidation.
    uint64_t digest() const { return digest_; }

    const LoraTensor* find(const std::string& base_name) const;
    const LoraMoeTensor* find_moe(const std::string& base_name) const;
    /// Returns nullptr if layer `l` is out of range or has no attached adapters.
    const LoraLayer* layer(int l) const {
        if (l < 0 || static_cast<size_t>(l) >= layers_.size() || !layer_active_[static_cast<size_t>(l)])
            return nullptr;
        return &layers_[static_cast<size_t>(l)];
    }
    const LoraTensor* token_embd() const { return token_embd_; }
    const LoraTensor* output_weight() const { return output_weight_; }

    bool empty() const { return tensors_.empty() && moe_tensors_.empty(); }
    bool has_output() const { return output_weight_ != nullptr; }
    bool has_any_moe() const { return !moe_tensors_.empty(); }
    bool has_any_moe_gu() const {
        for (const auto& ly : layers_) {
            if (ly.has_moe_gu()) return true;
        }
        return false;
    }
    int32_t max_rank() const { return max_rank_; }
    size_t vram_bytes() const { return vram_bytes_; }
    std::string summary() const;

    /// Populates `WeightRef::lora` for every matching dense tensor in `w` (clears stale pointers first).
    void attach_to_weights(WeightTable& w) const;

private:
    void* d_arena_ = nullptr;
    int device_ = -1;
    size_t vram_bytes_ = 0;
    int32_t max_rank_ = 0;
    uint64_t digest_ = 0;
    int n_files_ = 0;

    std::map<std::string, LoraTensor> tensors_;
    std::map<std::string, LoraMoeTensor> moe_tensors_;
    // Stable host storage for 3D MoE adapters (for CPU miss workers in pool.cpp)
    std::deque<std::vector<uint16_t>> host_moe_f16_;
    std::deque<std::vector<float>> host_moe_scales_;

    std::vector<LoraLayer> layers_;
    std::vector<uint8_t> layer_active_;
    const LoraTensor* token_embd_ = nullptr;
    const LoraTensor* output_weight_ = nullptr;
};

/// Process-wide active LoRA set pointer read by CPU MoE miss dispatch (`expert_source.cpp`).
/// Defined inline in the header so Metal/SYCL/CPU-only builds have zero link dependency on `lora.cpp`.
inline std::atomic<const LoraSet*>& active_lora_slot() noexcept {
    static std::atomic<const LoraSet*> g_active_lora{nullptr};
    return g_active_lora;
}
inline void set_active_lora(const LoraSet* lora) noexcept {
    active_lora_slot().store(lora, std::memory_order_release);
}
inline const LoraSet* active_lora() noexcept {
    return active_lora_slot().load(std::memory_order_acquire);
}

}  // namespace slender::core
