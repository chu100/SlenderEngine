// src/models/nemochonk/nc_config.cpp - params.json parsing and the 72-sublayer -> 40-block map.
#include "nc_config.hpp"

#include <cmath>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <utility>

#include "strata/artifact/json.hpp"

namespace strata::nemochonk {
namespace {

using strata::json::Value;

bool check_int(const Value& obj, const char* key, int64_t want, const std::string& where, std::string& err) {
    const Value* v = obj.get(key);
    if (v == nullptr) return true;
    int64_t got = 0;
    if (!v->integer(got) || got != want) {
        err = "params.json: " + where + "." + key + " is not the expected value";
        return false;
    }
    return true;
}

bool check_number(const Value& obj, const char* key, double want, const std::string& where, std::string& err) {
    const Value* v = obj.get(key);
    if (v == nullptr) return true;
    if (v->kind != strata::json::Kind::Number || std::fabs(v->number - want) > 1e-12 * std::fmax(1.0, std::fabs(want))) {
        err = "params.json: " + where + "." + key + " is not the expected value";
        return false;
    }
    return true;
}

bool check_bool(const Value& obj, const char* key, bool want, const std::string& where, std::string& err) {
    const Value* v = obj.get(key);
    if (v == nullptr) return true;
    if (v->kind != strata::json::Kind::Bool || v->boolean != want) {
        err = "params.json: " + where + "." + key + " is not the expected value";
        return false;
    }
    return true;
}

bool check_string(const Value& obj, const char* key, const char* want, const std::string& where, std::string& err) {
    const Value* v = obj.get(key);
    if (v == nullptr) return true;
    if (!v->is_str() || v->string != want) {
        err = "params.json: " + where + "." + key + " is not the expected value";
        return false;
    }
    return true;
}

bool child_object(const Value& root, const char* key, const Value*& out, std::string& err) {
    const Value* v = root.get(key);
    if (v == nullptr) {
        out = nullptr;
        return true;
    }
    if (!v->is_obj()) {
        err = std::string("params.json: ") + key + " is not an object";
        return false;
    }
    out = v;
    return true;
}

bool validate_geometry(const Value& root, const Value& gdp, const Value* dsa, const Value* moe, const Value* residual,
                       const Value* quantization, const Value* converted, std::string& err) {
    if (!check_int(root, "dim", 3072, "params", err)) return false;
    if (!check_int(root, "n_layers", 72, "params", err)) return false;
    if (!check_int(root, "head_dim", 256, "params", err)) return false;
    if (!check_int(root, "hidden_dim", 12288, "params", err)) return false;
    if (!check_int(root, "n_heads", 16, "params", err)) return false;
    if (!check_int(root, "n_kv_heads", 1, "params", err)) return false;
    if (!check_number(root, "norm_eps", 1e-5, "params", err)) return false;
    if (!check_int(root, "vocab_size", 262144, "params", err)) return false;
    if (!check_bool(root, "tied_embeddings", false, "params", err)) return false;
    if (!check_int(root, "max_position_embeddings", 1048576, "params", err)) return false;
    if (!check_string(root, "nope", "nope", "params", err)) return false;
    if (!check_string(root, "ffn_type", "squared_relu", "params", err)) return false;
    if (!check_number(root, "squared_relu_tanh_clamp_scale", 16.0, "params", err)) return false;
    if (!check_bool(root, "unemb_logits_in_fp32", true, "params", err)) return false;

    if (!check_int(gdp, "n_qk_heads", 24, "gdp", err)) return false;
    if (!check_int(gdp, "n_v_heads", 24, "gdp", err)) return false;
    if (!check_int(gdp, "qk_head_dim", 128, "gdp", err)) return false;
    if (!check_int(gdp, "v_head_dim", 64, "gdp", err)) return false;
    if (!check_int(gdp, "conv_kernel_size", 4, "gdp", err)) return false;
    if (!check_string(gdp, "output_gate", "mamba2", "gdp", err)) return false;
    if (!check_int(gdp, "num_householder", 3, "gdp", err)) return false;
    if (const Value* decay = gdp.get("decay")) {
        if (!decay->is_obj()) {
            err = "params.json: gdp.decay is not an object";
            return false;
        }
        if (!check_string(*decay, "activation", "softplus", "gdp.decay", err)) return false;
    }

    if (dsa != nullptr) {
        if (!check_int(*dsa, "topk", 2048, "dsa", err)) return false;
        if (!check_int(*dsa, "n_heads", 4, "dsa", err)) return false;
        if (!check_int(*dsa, "head_dim", 128, "dsa", err)) return false;
        if (!check_int(*dsa, "rope_head_dim", 0, "dsa", err)) return false;
        if (!check_number(*dsa, "norm_eps", 1e-6, "dsa", err)) return false;
        if (!check_bool(*dsa, "fp8_indexer", true, "dsa", err)) return false;
        if (!check_bool(*dsa, "fp8_kv_cache", true, "dsa", err)) return false;
    }

    if (moe != nullptr) {
        if (!check_int(*moe, "num_experts", 512, "moe", err)) return false;
        if (!check_int(*moe, "num_experts_per_tok", 10, "moe", err)) return false;
        if (!check_number(*moe, "routed_scale", 3.16, "moe", err)) return false;
        if (!check_int(*moe, "expert_hidden_dim", 4096, "moe", err)) return false;
        if (!check_int(*moe, "expert_latent_dim", 768, "moe", err)) return false;
        if (!check_int(*moe, "num_shared_experts", 1, "moe", err)) return false;
        if (!check_bool(*moe, "expert_latent_rms_norm", true, "moe", err)) return false;
        if (!check_bool(*moe, "shortcut_moe_pos1", true, "moe", err)) return false;
        if (!check_string(*moe, "experts_fake_quant", "mxfp4", "moe", err)) return false;
        if (!check_string(*moe, "renorm_strategy", "NORMALIZED_SIGMOID", "moe", err)) return false;
        if (!check_bool(*moe, "use_load_balancing_bias", true, "moe", err)) return false;
        if (!check_string(*moe, "router_bias_space", "score", "moe", err)) return false;
    }

    if (residual != nullptr) {
        const Value* wide = residual->get("wide_residual");
        if (wide != nullptr) {
            if (!wide->is_obj()) {
                err = "params.json: residual.wide_residual is not an object";
                return false;
            }
            if (!check_int(*wide, "num_residuals", 3, "residual.wide_residual", err)) return false;
            if (!check_bool(*wide, "wide_embedding", false, "residual.wide_residual", err)) return false;
            if (const Value* ret = wide->get("retention")) {
                if (!ret->is_obj()) {
                    err = "params.json: residual.wide_residual.retention is not an object";
                    return false;
                }
                if (!check_number(*ret, "max_forget", 0.1, "residual.wide_residual.retention", err)) return false;
            }
        }
    }

    if (quantization != nullptr) {
        if (!check_string(*quantization, "qscheme_act", "BLOCK", "quantization", err)) return false;
        if (!check_string(*quantization, "qformat_weight", "fp8_e4m3", "quantization", err)) return false;
        if (!check_bool(*quantization, "qdynamic_act", true, "quantization", err)) return false;
        if (!check_string(*quantization, "qscheme_weight", "BLOCK", "quantization", err)) return false;
        if (!check_bool(*quantization, "use_ue8m0_for_qscales", true, "quantization", err)) return false;
        if (!check_int(*quantization, "block_size_out", 1, "quantization", err)) return false;
        if (!check_int(*quantization, "block_size_in", 32, "quantization", err)) return false;
        if (!check_string(*quantization, "qformat_act", "fp8_e4m3", "quantization", err)) return false;
    }

    if (converted != nullptr) {
        if (!check_bool(*converted, "PackMxfp4RoutedExperts", true, "converted", err)) return false;
    }
    return true;
}

}  // namespace

bool parse_nemochonk_pattern(const std::string& pattern, NemochonkConfig& out, std::string& err) {
    if (pattern.size() != (size_t) NemochonkConfig::kNumSublayers) {
        err = "params.json: hybrid_layer_pattern must have 72 characters";
        return false;
    }
    out.pattern = pattern;
    out.blocks.clear();
    out.sublayer_to_block.fill(-1);
    out.n_gdp_blocks = out.n_sparse_blocks = out.n_dense_blocks = out.n_moe_blocks = out.n_mixer_only = 0;

    int block = -1;
    for (int i = 0; i < NemochonkConfig::kNumSublayers; ++i) {
        const char c = pattern[(size_t) i];
        if (c == 'M' || c == '*') {
            ++block;
            BlockDesc desc;
            desc.index = block;
            desc.mixer_sublayer = i;
            desc.mixer = (c == 'M') ? MixerKind::Gdp : MixerKind::SparseMqa;
            desc.has_indexer = (c == '*');
            out.blocks.push_back(desc);
        } else if (c == '-' || c == 'E') {
            if (block < 0 || !out.blocks.back().is_mixer_only()) {
                err = "params.json: hybrid_layer_pattern has a feed-forward not following a mixer";
                return false;
            }
            out.blocks.back().ffn_sublayer = i;
            out.blocks.back().ffn = (c == '-') ? FfnKind::Dense : FfnKind::Moe;
        } else {
            err = "params.json: hybrid_layer_pattern has an unknown character";
            return false;
        }
        out.sublayer_to_block[(size_t) i] = block;
    }

    if (out.blocks.size() != (size_t) NemochonkConfig::kNumBlocks) {
        err = "params.json: hybrid_layer_pattern must describe 40 blocks";
        return false;
    }

    static const int kSparseBlocks[] = {3, 7, 12, 17, 22, 27, 32, 36};
    static const int kDenseBlocks[] = {0, 1, 38, 39};
    static const int kMixerOnlyBlocks[] = {2, 6, 11, 16, 21, 26, 31, 35};
    int sparse_expected = 0, dense_expected = 0, mixer_only_expected = 0;
    for (const BlockDesc& b : out.blocks) {
        if (b.mixer == MixerKind::Gdp) ++out.n_gdp_blocks;
        else ++out.n_sparse_blocks;
        if (b.ffn == FfnKind::Dense) ++out.n_dense_blocks;
        else if (b.ffn == FfnKind::Moe) ++out.n_moe_blocks;
        else ++out.n_mixer_only;

        if (b.mixer == MixerKind::SparseMqa) {
            if (sparse_expected >= 8 || kSparseBlocks[sparse_expected] != b.index) {
                err = "params.json: hybrid_layer_pattern has unexpected sparse block positions";
                return false;
            }
            ++sparse_expected;
        }
        if (b.ffn == FfnKind::Dense) {
            if (dense_expected >= 4 || kDenseBlocks[dense_expected] != b.index) {
                err = "params.json: hybrid_layer_pattern has unexpected dense FFN block positions";
                return false;
            }
            ++dense_expected;
        }
        if (b.is_mixer_only()) {
            if (mixer_only_expected >= 8 || kMixerOnlyBlocks[mixer_only_expected] != b.index) {
                err = "params.json: hybrid_layer_pattern has unexpected mixer-only block positions";
                return false;
            }
            ++mixer_only_expected;
        }
    }
    if (out.n_gdp_blocks != 32 || out.n_sparse_blocks != 8 || out.n_dense_blocks != 4 || out.n_moe_blocks != 28 ||
        out.n_mixer_only != 8) {
        err = "params.json: hybrid_layer_pattern block counts are not 32 GDP / 8 sparse / 4 dense / 28 MoE / 8 mixer-only";
        return false;
    }
    return true;
}

bool parse_nemochonk_params(const std::string& json_text, NemochonkConfig& out, std::string& err) {
    try {
        const Value root = strata::json::parse(json_text.data(), json_text.size(), "params.json");
        if (!root.is_obj()) {
            err = "params.json: top level is not an object";
            return false;
        }
        const Value* pattern = root.get("hybrid_layer_pattern");
        if (pattern == nullptr || !pattern->is_str()) {
            err = "params.json: hybrid_layer_pattern is missing or not a string";
            return false;
        }
        const Value* gdp = root.get("gdp");
        if (gdp == nullptr || !gdp->is_obj()) {
            err = "params.json: gdp is missing or not an object";
            return false;
        }
        const Value* dsa = nullptr;
        const Value* moe = nullptr;
        const Value* residual = nullptr;
        const Value* quantization = nullptr;
        const Value* converted = nullptr;
        if (!child_object(root, "dsa", dsa, err)) return false;
        if (!child_object(root, "moe", moe, err)) return false;
        if (!child_object(root, "residual", residual, err)) return false;
        if (!child_object(root, "quantization", quantization, err)) return false;
        if (!child_object(root, "converted", converted, err)) return false;

        NemochonkConfig cfg;
        if (!parse_nemochonk_pattern(pattern->string, cfg, err)) return false;
        if (!validate_geometry(root, *gdp, dsa, moe, residual, quantization, converted, err)) return false;

        if (dsa != nullptr) {
            const Value* sharing = dsa->get("sharing");
            if (sharing != nullptr && sharing->is_str()) {
                std::vector<std::string> entries;
                const std::string& s = sharing->string;
                size_t start = 0;
                while (true) {
                    const size_t comma = s.find(',', start);
                    entries.push_back(s.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
                    if (comma == std::string::npos) break;
                    start = comma + 1;
                }
                if (entries.size() != (size_t) NemochonkConfig::kNumSublayers) {
                    err = "params.json: dsa.sharing must have 72 entries";
                    return false;
                }
                for (BlockDesc& b : cfg.blocks) {
                    if (b.mixer != MixerKind::SparseMqa) continue;
                    const std::string& mode = entries[(size_t) b.mixer_sublayer];
                    if (mode == "full") {
                        b.has_indexer = true;
                    } else if (mode == "shared" || mode == "off") {
                        b.has_indexer = false;
                    } else {
                        err = "params.json: dsa.sharing has an unknown mode";
                        return false;
                    }
                }
            }
        }
        out = std::move(cfg);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool load_nemochonk_params(const std::string& path, NemochonkConfig& out, std::string& err) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        err = "params.json: cannot open " + path;
        return false;
    }
    const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    return parse_nemochonk_params(text, out, err);
}

}  // namespace strata::nemochonk
