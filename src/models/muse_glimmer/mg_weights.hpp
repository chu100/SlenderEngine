// src/models/muse_glimmer/mg_weights.hpp - Muse Glimmer 1.5 safetensors loader, CodeStrips packing & VRAM split.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "mg_config.hpp"
#include "slender/artifact/safetensors_reader.hpp"
#include "slender/kernels/int_groups.hpp"

namespace slender::muse_glimmer {

/// A single quantized linear projection converted losslessly into CodeStrips (Col4Interleaved, PreScaleF16 g256).
struct MgQuantWeight {
    slender::kernels::IntGroups desc;
    slender::kernels::StripLayout layout;
    std::vector<uint8_t> buf;
    int64_t rows = 0;
    int64_t cols = 0;

    size_t size_bytes() const { return buf.size(); }
    bool valid() const { return rows > 0 && cols > 0 && !buf.empty(); }
};

/// Quantized token embedding table stored in native row-major INT4 asym g256 layout for fast O(hidden) row gather.
/// Dequant formula matches checkpoint exactly: W[tok, c] = (q + offset_f16) * scale_f16, low_nibble_even_col.
struct MgEmbedTable {
    std::vector<uint8_t> packed;     // [vocab_size, hidden_size / 2]
    std::vector<uint16_t> scales;    // [vocab_size, hidden_size / 256] (F16 bits)
    std::vector<uint16_t> offsets;   // [vocab_size, hidden_size / 256] (F16 bits)
    int64_t vocab_size = 0;
    int64_t hidden_size = 0;

    size_t packed_bytes() const { return packed.size(); }
    size_t scales_bytes() const { return scales.size() * sizeof(uint16_t); }
    size_t offsets_bytes() const { return offsets.size() * sizeof(uint16_t); }
    size_t total_bytes() const { return packed_bytes() + scales_bytes() + offsets_bytes(); }
};

/// Unquantized BF16 RMSNorm weight vector.
struct MgNormWeight {
    std::vector<uint16_t> bf16;

    size_t size_bytes() const { return bf16.size() * sizeof(uint16_t); }
};

struct MgLayerWeights {
    int layer_idx = -1;
    bool is_sliding = true;

    MgQuantWeight q_proj;
    MgQuantWeight k_proj;
    MgQuantWeight v_proj;
    MgQuantWeight gate_proj;   // self_attn.gate_proj -> sigmoid(gate) * attn_out
    MgQuantWeight o_proj;

    MgQuantWeight mlp_gate_proj;
    MgQuantWeight mlp_up_proj;
    MgQuantWeight mlp_down_proj;

    MgNormWeight input_layernorm;
    MgNormWeight post_attention_layernorm;
    MgNormWeight pre_feedforward_layernorm;
    MgNormWeight post_feedforward_layernorm;

    size_t total_bytes() const {
        return q_proj.size_bytes() + k_proj.size_bytes() + v_proj.size_bytes() +
               gate_proj.size_bytes() + o_proj.size_bytes() +
               mlp_gate_proj.size_bytes() + mlp_up_proj.size_bytes() + mlp_down_proj.size_bytes() +
               input_layernorm.size_bytes() + post_attention_layernorm.size_bytes() +
               pre_feedforward_layernorm.size_bytes() + post_feedforward_layernorm.size_bytes();
    }
};

struct MgWeights {
    MgConfig cfg;
    MgEmbedTable embed_tokens;
    MgQuantWeight lm_head;
    MgNormWeight final_norm;
    std::vector<MgLayerWeights> layers;

    size_t total_layer_bytes() const {
        size_t total = 0;
        for (const MgLayerWeights& l : layers) total += l.total_bytes();
        return total;
    }

    size_t max_layer_bytes() const {
        size_t m = 0;
        for (const MgLayerWeights& l : layers) {
            if (l.total_bytes() > m) m = l.total_bytes();
        }
        return m;
    }

    size_t total_lm_bytes() const {
        return embed_tokens.total_bytes() + lm_head.size_bytes() + final_norm.size_bytes() + total_layer_bytes();
    }
};

/// Auto-computed VRAM/RAM placement plan across 12 GB, 16 GB, and 24 GB GPUs.
struct MgPlacementPlan {
    size_t free_vram_bytes = 0;
    size_t reserve_bytes = 0;
    size_t kv_swa_bytes = 0;
    size_t kv_full_bytes = 0;
    size_t usable_for_weights = 0;

    bool embed_on_gpu = true;
    bool lm_head_on_gpu = true;
    int gpu_layers = 0;        // Layers [0, gpu_layers) resident on GPU; [gpu_layers, N) streamed from host RAM.
    int host_layers = 0;
    size_t staging_layer_bytes = 0;   // One reusable GPU staging buffer when host_layers > 0.
    size_t estimated_gpu_bytes = 0;   // Weights + KV + staging (excluding reserve).
};

/// Returns true for vision tower / adapter / projection tensors skipped in Day-0 text-only mode.
bool is_mg_skipped_tensor(const std::string& name);

/// Computes an OOM-safe VRAM/RAM split plan.
/// `host_embed_mode`: -1 = auto, 0 = force GPU embed, 1 = force host embed.
MgPlacementPlan compute_mg_placement(const MgWeights& w, size_t free_vram_bytes, int max_context,
                                     size_t reserve_bytes, int host_embed_mode);

/// Dequantizes a single token embedding row into FP32 (`out_f32` has length `hidden_size`).
bool mg_dequant_embed_row_f32(const MgEmbedTable& embed, int32_t token_id, float* out_f32, std::string& err);

/// Loads Muse Glimmer 1.5 text-only LM weights from `<model_dir>` (`config.json` + `model.safetensors.index.json`).
/// Vision tower shard (shard 4) is skipped and not opened.
class MgCheckpoint {
public:
    bool open_dir(const std::string& model_dir, std::string& err);
    bool open_index(const std::string& index_path, std::string& err);

    const std::map<std::string, std::string>& weight_map() const { return weight_map_; }

    /// Reads raw tensor bytes + metadata from the mmapped shard containing `name`.
    const uint8_t* tensor_bytes(const std::string& name, const StTensor** out_tensor, std::string& err) const;

    /// Loads all LM weights into `out`, converting every quantized projection via cs_from_int4_asym_g256.
    bool load_lm_weights(const MgConfig& cfg, MgWeights& out, std::string& err) const;

private:
    std::map<std::string, std::string> weight_map_;
    std::map<std::string, std::unique_ptr<SafetensorsFile>> shards_;
};

}  // namespace slender::muse_glimmer
