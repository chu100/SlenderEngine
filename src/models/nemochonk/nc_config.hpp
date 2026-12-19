// src/models/nemochonk/nc_config.hpp - NemoChonk/MistralLarge5 params.json geometry and layer pattern.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::nemochonk {

/// One decoder block: a mixer sublayer plus an optional FFN sublayer immediately after it.
enum class MixerKind : uint8_t { Gdp, SparseMqa };
enum class FfnKind : uint8_t { None, Dense, Moe };

struct BlockDesc {
    int index = -1;
    int mixer_sublayer = -1;
    int ffn_sublayer = -1;
    MixerKind mixer = MixerKind::Gdp;
    FfnKind ffn = FfnKind::None;
    bool has_indexer = false;

    bool is_moe() const { return ffn == FfnKind::Moe; }
    bool is_dense() const { return ffn == FfnKind::Dense; }
    bool is_mixer_only() const { return ffn == FfnKind::None; }
};

struct NemochonkConfig {
    static constexpr int kNumSublayers = 72;
    static constexpr int kNumBlocks = 40;

    // Verified geometry constants (validated against params.json when present).
    int hidden_size = 3072;
    int num_q_heads = 16;
    int num_kv_heads = 1;
    int head_dim = 256;
    int dense_ffn_dim = 12288;
    int num_experts = 512;
    int top_k = 10;
    int expert_hidden_dim = 4096;
    int expert_latent_dim = 768;
    float routed_scale = 3.16f;
    int num_residual_streams = 3;
    float max_forget = 0.1f;
    int gdp_heads = 24;
    int gdp_qk_head_dim = 128;
    int gdp_v_head_dim = 64;
    int gdp_conv_kernel = 4;
    int gdp_householder = 3;
    int dsa_topk = 2048;
    int dsa_indexer_heads = 4;
    int dsa_head_dim = 128;
    float dsa_norm_eps = 1e-6f;
    float clamp_scale = 16.0f;
    int vocab_size = 262144;
    int eos_id = 2;
    float norm_eps = 1e-5f;

    std::string pattern;
    std::vector<BlockDesc> blocks;
    std::array<int, kNumSublayers> sublayer_to_block{};
    int n_gdp_blocks = 0;
    int n_sparse_blocks = 0;
    int n_dense_blocks = 0;
    int n_moe_blocks = 0;
    int n_mixer_only = 0;
};

/// Parses a 72-character hybrid_layer_pattern into the 40 decoder blocks and the sublayer -> block map.
/// Validates the exact block counts and the verified sparse/dense/mixer-only block positions.
bool parse_nemochonk_pattern(const std::string& pattern, NemochonkConfig& out, std::string& err);

/// Parses params.json text. Requires `hybrid_layer_pattern` and `gdp`; validates every other checked field when it is
/// present, so a minimal embedded copy with just those two keys is accepted.
bool parse_nemochonk_params(const std::string& json_text, NemochonkConfig& out, std::string& err);

/// Reads a params.json file from disk and parses it.
bool load_nemochonk_params(const std::string& path, NemochonkConfig& out, std::string& err);

}  // namespace strata::nemochonk
