// src/models/muse_glimmer/mg_weights.cpp - Muse Glimmer 1.5 safetensors loader & CodeStrips converter.
#include "mg_weights.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <utility>

#include "slender/artifact/json.hpp"
#include "slender/kernels/code_strips.hpp"

namespace slender::muse_glimmer {
namespace {

bool starts_with(const std::string& s, const char* prefix) {
    const size_t n = std::strlen(prefix);
    return s.size() >= n && s.compare(0, n, prefix) == 0;
}

bool check_shape_2d(const StTensor& t, int64_t r, int64_t c, const char* label, std::string& err) {
    if (t.shape.size() != 2 || t.shape[0] != r || t.shape[1] != c) {
        err = std::string("muse_glimmer: unexpected shape for ") + label + " (" + t.name + ")";
        return false;
    }
    return true;
}

bool check_shape_1d(const StTensor& t, int64_t n, const char* label, std::string& err) {
    if (t.shape.size() != 1 || t.shape[0] != n) {
        err = std::string("muse_glimmer: unexpected 1D shape for ") + label + " (" + t.name + ")";
        return false;
    }
    return true;
}

bool load_quant_proj(const MgCheckpoint& ckpt, const std::string& prefix, int64_t rows, int64_t cols,
                     MgQuantWeight& out, std::string& err) {
    if ((cols % 256) != 0) {
        err = "muse_glimmer: projection cols must be a multiple of 256 for " + prefix;
        return false;
    }
    const std::string packed_name = prefix + ".weight_packed";
    const std::string scale_name = prefix + ".weight_scale";
    const std::string offset_name = prefix + ".weight_offset";

    const StTensor* t_packed = nullptr;
    const StTensor* t_scale = nullptr;
    const StTensor* t_offset = nullptr;
    const uint8_t* p_packed = ckpt.tensor_bytes(packed_name, &t_packed, err);
    if (!p_packed) return false;
    const uint8_t* p_scale = ckpt.tensor_bytes(scale_name, &t_scale, err);
    if (!p_scale) return false;
    const uint8_t* p_offset = ckpt.tensor_bytes(offset_name, &t_offset, err);
    if (!p_offset) return false;

    if (t_packed->dtype != StDtype::U8) {
        err = "muse_glimmer: expected U8 for " + packed_name;
        return false;
    }
    if (t_scale->dtype != StDtype::F16) {
        err = "muse_glimmer: expected F16 for " + scale_name;
        return false;
    }
    if (t_offset->dtype != StDtype::F16) {
        err = "muse_glimmer: expected F16 for " + offset_name;
        return false;
    }
    if (!check_shape_2d(*t_packed, rows, cols / 2, "weight_packed", err)) return false;
    if (!check_shape_2d(*t_scale, rows, cols / 256, "weight_scale", err)) return false;
    if (!check_shape_2d(*t_offset, rows, cols / 256, "weight_offset", err)) return false;

    out.rows = rows;
    out.cols = cols;
    return slender::kernels::cs_from_int4_asym_g256(
        p_packed,
        reinterpret_cast<const uint16_t*>(p_scale),
        reinterpret_cast<const uint16_t*>(p_offset),
        rows, cols, slender::kernels::CodeOrder::Col4Interleaved,
        out.desc, out.layout, out.buf, err);
}

bool load_embed_table(const MgCheckpoint& ckpt, const std::string& prefix, int64_t vocab, int64_t hidden,
                      MgEmbedTable& out, std::string& err) {
    if ((hidden % 256) != 0) {
        err = "muse_glimmer: embed_tokens hidden_size must be a multiple of 256";
        return false;
    }
    const std::string packed_name = prefix + ".weight_packed";
    const std::string scale_name = prefix + ".weight_scale";
    const std::string offset_name = prefix + ".weight_offset";

    const StTensor* t_packed = nullptr;
    const StTensor* t_scale = nullptr;
    const StTensor* t_offset = nullptr;
    const uint8_t* p_packed = ckpt.tensor_bytes(packed_name, &t_packed, err);
    if (!p_packed) return false;
    const uint8_t* p_scale = ckpt.tensor_bytes(scale_name, &t_scale, err);
    if (!p_scale) return false;
    const uint8_t* p_offset = ckpt.tensor_bytes(offset_name, &t_offset, err);
    if (!p_offset) return false;

    if (t_packed->dtype != StDtype::U8 || t_scale->dtype != StDtype::F16 || t_offset->dtype != StDtype::F16) {
        err = "muse_glimmer: embed_tokens dtype mismatch (expected U8/F16/F16)";
        return false;
    }
    if (!check_shape_2d(*t_packed, vocab, hidden / 2, "embed weight_packed", err)) return false;
    if (!check_shape_2d(*t_scale, vocab, hidden / 256, "embed weight_scale", err)) return false;
    if (!check_shape_2d(*t_offset, vocab, hidden / 256, "embed weight_offset", err)) return false;

    out.vocab_size = vocab;
    out.hidden_size = hidden;
    out.packed.assign(p_packed, p_packed + static_cast<size_t>(t_packed->bytes));
    const size_t n_meta = static_cast<size_t>(vocab * (hidden / 256));
    out.scales.resize(n_meta);
    out.offsets.resize(n_meta);
    std::memcpy(out.scales.data(), p_scale, n_meta * sizeof(uint16_t));
    std::memcpy(out.offsets.data(), p_offset, n_meta * sizeof(uint16_t));
    return true;
}

bool load_norm_bf16(const MgCheckpoint& ckpt, const std::string& name, int64_t n, MgNormWeight& out,
                    std::string& err) {
    const StTensor* t = nullptr;
    const uint8_t* p = ckpt.tensor_bytes(name, &t, err);
    if (!p) return false;
    if (t->dtype != StDtype::BF16) {
        err = "muse_glimmer: expected BF16 for " + name;
        return false;
    }
    if (!check_shape_1d(*t, n, "norm.weight", err)) return false;
    out.bf16.resize(static_cast<size_t>(n));
    std::memcpy(out.bf16.data(), p, static_cast<size_t>(n) * sizeof(uint16_t));
    return true;
}

}  // namespace

bool is_mg_skipped_tensor(const std::string& name) {
    if (starts_with(name, "model.vision_tower.")) return true;
    if (starts_with(name, "model.vision_adapter.")) return true;
    if (starts_with(name, "model.vision_projection.")) return true;
    return false;
}

MgPlacementPlan compute_mg_placement(const MgWeights& w, size_t free_vram_bytes, int max_context,
                                     size_t reserve_bytes, int host_embed_mode) {
    MgPlacementPlan plan;
    plan.free_vram_bytes = free_vram_bytes;
    plan.reserve_bytes = reserve_bytes;

    const int ctx = std::max(1, max_context);
    const int n_swa = w.cfg.num_sliding_layers();
    const int n_full = w.cfg.num_full_layers();
    const int swa_cap = std::min(ctx, w.cfg.sliding_window);
    const size_t kv_dim = static_cast<size_t>(w.cfg.kv_dim());

    // BF16 KV cache: 2 (K,V) * kv_dim * sizeof(uint16_t) per token per layer.
    plan.kv_swa_bytes = static_cast<size_t>(n_swa) * 2ull * kv_dim * static_cast<size_t>(swa_cap) * sizeof(uint16_t);
    plan.kv_full_bytes = static_cast<size_t>(n_full) * 2ull * kv_dim * static_cast<size_t>(ctx) * sizeof(uint16_t);

    const size_t fixed_overhead = reserve_bytes + plan.kv_swa_bytes + plan.kv_full_bytes;
    plan.usable_for_weights = (free_vram_bytes > fixed_overhead) ? (free_vram_bytes - fixed_overhead) : 0;

    const size_t embed_bytes = w.embed_tokens.total_bytes();
    const size_t lm_head_bytes = w.lm_head.size_bytes();
    const size_t final_norm_bytes = w.final_norm.size_bytes();
    const size_t all_layers_bytes = w.total_layer_bytes();
    const size_t max_layer_bytes = w.max_layer_bytes();

    // Decide embed_tokens placement.
    if (host_embed_mode == 1) {
        plan.embed_on_gpu = false;
    } else if (host_embed_mode == 0) {
        plan.embed_on_gpu = true;
    } else {
        // Auto: keep embed on GPU if the entire LM fits in usable VRAM.
        plan.embed_on_gpu = (embed_bytes + lm_head_bytes + final_norm_bytes + all_layers_bytes) <=
                            plan.usable_for_weights;
    }

    size_t budget = plan.usable_for_weights;
    size_t used = final_norm_bytes;
    if (used > budget) used = budget;

    if (plan.embed_on_gpu) {
        if (used + embed_bytes <= budget) {
            used += embed_bytes;
        } else if (host_embed_mode == 0) {
            // Explicit --no-host-embed: charge embed_bytes honestly so estimated_gpu_bytes reflects true VRAM demand
            // and never silently overcommits layers/lm_head on top of an unaccounted embedding table.
            used += embed_bytes;
        } else {
            plan.embed_on_gpu = false;
        }
    }

    // Reserve lm_head on GPU if it fits alongside norms.
    if (used + lm_head_bytes <= budget) {
        plan.lm_head_on_gpu = true;
        used += lm_head_bytes;
    } else {
        plan.lm_head_on_gpu = false;
    }

    // If all layers fit, keep all layers resident without a staging buffer.
    if (used + all_layers_bytes <= budget) {
        plan.gpu_layers = static_cast<int>(w.layers.size());
        plan.host_layers = 0;
        plan.staging_layer_bytes = 0;
        used += all_layers_bytes;
    } else {
        // Reserve one reusable GPU staging buffer for streamed host layers.
        const size_t stage = max_layer_bytes;
        const size_t layer_budget = (budget > used + stage) ? (budget - used - stage) : 0;
        size_t layers_used = 0;
        int n_gpu = 0;
        for (const MgLayerWeights& l : w.layers) {
            if (layers_used + l.total_bytes() <= layer_budget) {
                layers_used += l.total_bytes();
                ++n_gpu;
            } else {
                break;
            }
        }
        plan.gpu_layers = n_gpu;
        plan.host_layers = static_cast<int>(w.layers.size()) - n_gpu;
        plan.staging_layer_bytes = (plan.host_layers > 0) ? stage : 0;
        used += layers_used + plan.staging_layer_bytes;
    }

    plan.estimated_gpu_bytes = used + plan.kv_swa_bytes + plan.kv_full_bytes;
    return plan;
}

bool mg_dequant_embed_row_f32(const MgEmbedTable& embed, int32_t token_id, float* out_f32, std::string& err) {
    if (!out_f32) {
        err = "muse_glimmer: null out_f32 for embed lookup";
        return false;
    }
    if (token_id < 0 || static_cast<int64_t>(token_id) >= embed.vocab_size) {
        err = "muse_glimmer: token_id out of range for embed lookup";
        return false;
    }
    const int64_t hidden = embed.hidden_size;
    const int64_t groups = hidden / 256;
    const uint8_t* prow = embed.packed.data() + static_cast<size_t>(token_id) * static_cast<size_t>(hidden / 2);
    const uint16_t* srow = embed.scales.data() + static_cast<size_t>(token_id) * static_cast<size_t>(groups);
    const uint16_t* orow = embed.offsets.data() + static_cast<size_t>(token_id) * static_cast<size_t>(groups);

    for (int64_t g = 0; g < groups; ++g) {
        const float s = slender::kernels::cs_f16_to_f32(srow[g]);
        const float off = slender::kernels::cs_f16_to_f32(orow[g]);
        const int64_t base = g * 256;
        for (int64_t c = 0; c < 128; ++c) {
            const uint8_t b = prow[(base >> 1) + c];
            const float q0 = static_cast<float>(b & 0x0Fu);
            const float q1 = static_cast<float>((b >> 4) & 0x0Fu);
            out_f32[base + c * 2] = (q0 + off) * s;
            out_f32[base + c * 2 + 1] = (q1 + off) * s;
        }
    }
    return true;
}

bool MgCheckpoint::open_dir(const std::string& model_dir, std::string& err) {
    const std::filesystem::path index = std::filesystem::path(model_dir) / "model.safetensors.index.json";
    return open_index(index.string(), err);
}

bool MgCheckpoint::open_index(const std::string& index_path, std::string& err) {
    try {
        std::ifstream file(index_path, std::ios::binary);
        if (!file) {
            err = "muse_glimmer checkpoint: cannot open " + index_path;
            return false;
        }
        const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        const slender::json::Value root = slender::json::parse(text.data(), text.size(), "model.safetensors.index.json");
        const slender::json::Value* weight_map = root.get("weight_map");
        if (weight_map == nullptr || !weight_map->is_obj()) {
            err = "muse_glimmer checkpoint: index weight_map is missing or not an object";
            return false;
        }

        std::map<std::string, std::string> map;
        std::vector<std::string> shard_names;
        for (const slender::json::Member& member : weight_map->object) {
            if (is_mg_skipped_tensor(member.first)) continue;
            if (!member.second.is_str() || member.second.string.empty()) {
                err = "muse_glimmer checkpoint: invalid shard name for tensor " + member.first;
                return false;
            }
            map[member.first] = member.second.string;
            if (std::find(shard_names.begin(), shard_names.end(), member.second.string) == shard_names.end()) {
                shard_names.push_back(member.second.string);
            }
        }

        const std::filesystem::path dir = std::filesystem::path(index_path).parent_path();
        std::map<std::string, std::unique_ptr<SafetensorsFile>> shards;
        for (const std::string& shard_name : shard_names) {
            shards[shard_name] = std::make_unique<SafetensorsFile>((dir / shard_name).string());
        }
        weight_map_ = std::move(map);
        shards_ = std::move(shards);
        return true;
    } catch (const std::exception& e) {
        err = std::string("muse_glimmer checkpoint: ") + e.what();
        return false;
    }
}

const uint8_t* MgCheckpoint::tensor_bytes(const std::string& name, const StTensor** out_tensor,
                                          std::string& err) const {
    const auto map_it = weight_map_.find(name);
    if (map_it == weight_map_.end()) {
        err = "muse_glimmer checkpoint: tensor not found in index: " + name;
        return nullptr;
    }
    const auto shard_it = shards_.find(map_it->second);
    if (shard_it == shards_.end() || !shard_it->second) {
        err = "muse_glimmer checkpoint: shard not opened: " + map_it->second;
        return nullptr;
    }
    const StTensor* t = shard_it->second->find(name);
    if (!t) {
        err = "muse_glimmer checkpoint: tensor missing from shard header: " + name;
        return nullptr;
    }
    if (out_tensor) *out_tensor = t;
    return shard_it->second->data(*t);
}

bool MgCheckpoint::load_lm_weights(const MgConfig& cfg, MgWeights& out, std::string& err) const {
    MgWeights w;
    w.cfg = cfg;

    const int64_t H = cfg.hidden_size;
    const int64_t I = cfg.intermediate_size;
    const int64_t Q = cfg.q_dim();
    const int64_t KV = cfg.kv_dim();
    const int64_t V = cfg.vocab_size;

    if (!load_embed_table(*this, "model.language_model.embed_tokens", V, H, w.embed_tokens, err)) return false;
    if (!load_quant_proj(*this, "lm_head", V, H, w.lm_head, err)) return false;
    if (!load_norm_bf16(*this, "model.language_model.norm.weight", H, w.final_norm, err)) return false;

    w.layers.resize(static_cast<size_t>(cfg.num_hidden_layers));
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        MgLayerWeights& lw = w.layers[static_cast<size_t>(i)];
        lw.layer_idx = i;
        lw.is_sliding = cfg.is_sliding_layer(i);
        const std::string pfx = "model.language_model.layers." + std::to_string(i);

        if (!load_quant_proj(*this, pfx + ".self_attn.q_proj", Q, H, lw.q_proj, err)) return false;
        if (!load_quant_proj(*this, pfx + ".self_attn.k_proj", KV, H, lw.k_proj, err)) return false;
        if (!load_quant_proj(*this, pfx + ".self_attn.v_proj", KV, H, lw.v_proj, err)) return false;
        if (!load_quant_proj(*this, pfx + ".self_attn.gate_proj", Q, H, lw.gate_proj, err)) return false;
        if (!load_quant_proj(*this, pfx + ".self_attn.o_proj", H, Q, lw.o_proj, err)) return false;

        if (!load_quant_proj(*this, pfx + ".mlp.gate_proj", I, H, lw.mlp_gate_proj, err)) return false;
        if (!load_quant_proj(*this, pfx + ".mlp.up_proj", I, H, lw.mlp_up_proj, err)) return false;
        if (!load_quant_proj(*this, pfx + ".mlp.down_proj", H, I, lw.mlp_down_proj, err)) return false;

        if (!load_norm_bf16(*this, pfx + ".input_layernorm.weight", H, lw.input_layernorm, err)) return false;
        if (!load_norm_bf16(*this, pfx + ".post_attention_layernorm.weight", H, lw.post_attention_layernorm, err))
            return false;
        if (!load_norm_bf16(*this, pfx + ".pre_feedforward_layernorm.weight", H, lw.pre_feedforward_layernorm, err))
            return false;
        if (!load_norm_bf16(*this, pfx + ".post_feedforward_layernorm.weight", H, lw.post_feedforward_layernorm, err))
            return false;
    }

    out = std::move(w);
    return true;
}

}  // namespace slender::muse_glimmer
