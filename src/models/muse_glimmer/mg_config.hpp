// src/models/muse_glimmer/mg_config.hpp - Muse Glimmer 1.5 config.json geometry and layer schedule.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace slender::muse_glimmer {

enum class MgLayerKind : uint8_t {
    SlidingAttention = 0,
    FullAttention = 1,
};

struct MgConfig {
    // Verified defaults from Muse-Glimmer-1.5-30B-INT4 config.json (text_config).
    int num_hidden_layers = 52;
    int hidden_size = 6656;
    int intermediate_size = 19968;
    int num_attention_heads = 32;
    int num_key_value_heads = 2;
    int head_dim = 128;
    int sliding_window = 2048;
    int vocab_size = 202048;
    int max_position_embeddings = 1048576;

    float rms_norm_eps = 1e-5f;
    float post_norm_eps = 1e-8f;
    float qk_scale_factor = 3.87f;
    float output_multiplier = 0.19611613513818404f;  // 1 / sqrt(26)
    float final_logit_softcapping = 20.0f;
    float rope_theta = 500000.0f;

    int bos_token_id = 200000;
    int eos_token_id = 200001;
    int pad_token_id = 200018;
    bool tie_word_embeddings = false;
    bool attention_bias = false;

    // Per-layer attention schedule (3:1 sliding_attention / full_attention NoPE).
    // If config.json omits layer_types, populated with (i % 4 == 3) -> FullAttention.
    std::vector<MgLayerKind> layer_types;

    int q_dim() const { return num_attention_heads * head_dim; }
    int kv_dim() const { return num_key_value_heads * head_dim; }
    int gqa_ratio() const { return num_attention_heads / num_key_value_heads; }

    bool is_sliding_layer(int layer_idx) const {
        if (layer_idx >= 0 && static_cast<size_t>(layer_idx) < layer_types.size()) {
            return layer_types[static_cast<size_t>(layer_idx)] == MgLayerKind::SlidingAttention;
        }
        return (layer_idx % 4) != 3;
    }

    int num_sliding_layers() const {
        int n = 0;
        for (int i = 0; i < num_hidden_layers; ++i) {
            if (is_sliding_layer(i)) ++n;
        }
        return n;
    }

    int num_full_layers() const { return num_hidden_layers - num_sliding_layers(); }
};

/// Parses Muse Glimmer config.json text (reads `text_config` when present, else top-level).
bool parse_mg_config(const std::string& json_text, MgConfig& out, std::string& err);

/// Reads and parses a config.json file from disk.
bool load_mg_config(const std::string& path, MgConfig& out, std::string& err);

}  // namespace slender::muse_glimmer
