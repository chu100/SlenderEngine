// src/artifact/native_ckpt.cpp - the native checkpoint: shards, metadata, and the engine's naming table over them.
//
// The naming rules are Inkling 2's (Thinking Machines' `Inkling2LoopForConditionalGeneration`, as Basalt's
// tools/convert/checkpoint_inkling2.py documents them), and they were verified tensor by tensor against the reference
// GGUF on 5060Ti-Linux-sm120 before this loader was written (mr0b-audit/p8/probe_map2.py: every mapped BF16/F32
// tensor against the GGUF's own bytes).  Three rules, and nothing else:
//
//   1. `model.llm.layers.N.<src>` -> `blk.N.<dst>`: the per-layer table below.  `Transpose` costs nothing (the engine's
//      ne0 is the checkpoint's last dimension, already contiguous); `Conv`/`ConvFlip` are the short convolutions.
//   2. a shared table: `model.llm.embed.weight` -> `token_embd.weight`, the head, the norms, the output query.
//   3. the block-residual queries are SHIFTED: `attn_res.attn_queries.i` feeds block i + 1 (block 0 has no attention
//      mix) and `attn_res.mlp_queries.i` feeds block i.  A [3, H] shape is a full-attention block's three-way mix and
//      is stored as [H, 3] (engine ne0 = H, rows = 3).
//
// A FULL attention block (0-based physical ids 5, 11, 17, 23) carries `static_w` + `weight_proj` instead of the
// windowed blocks' `[C, 1, K]` tap table, and has no `attn_norm`; a core block (6..17) carries the loop controllers.
// Those differences are the checkpoint's, not this file's: the table maps what each block has, and a name a block does
// not carry is simply absent (the loader's own `want()` check reports it).
#include "slender/artifact/native_ckpt.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <system_error>

#include "slender/artifact/json.hpp"
#include "slender/kernels/fp8_block_gemm.hpp"

namespace fs = std::filesystem;

namespace slender {
namespace {

std::string read_text(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + path);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

constexpr int kInkNPhys = kNativeInkPhys;
constexpr int64_t kInkNEmb = 2304;
constexpr int64_t kInkNVocab = 200058;   // `unpadded_vocab_size`; the checkpoint's 201024 rows pad past it
constexpr int64_t kInkNFF = 1152;
constexpr int64_t kInkExperts = 128;

struct LayerRule {
    const char* src;
    const char* dst;
    Tx tx;
};

const LayerRule kLayer[] = {
    {"attn.wq_du.weight", "attn_q.weight", Tx::Transpose},
    {"attn.wk_dv.weight", "attn_k.weight", Tx::Transpose},
    {"attn.wv_dv.weight", "attn_v.weight", Tx::Transpose},
    {"attn.wr_du.weight", "attn_rel.weight", Tx::Transpose},
    {"attn.gate_attn.weight", "attn_gate.weight", Tx::Transpose},
    {"attn.attn_sink_proj.weight", "attn_sink_proj.weight", Tx::Transpose},
    {"attn.wo_ud.weight", "attn_output.weight", Tx::Transpose},
    {"attn.q_l2_clip.scale", "attn_q_clip.weight", Tx::Direct},
    {"attn.rel_l2_clip.scale", "attn_rel_clip.weight", Tx::Direct},
    {"attn.rel_logits_proj.proj", "attn_rel_bias.weight", Tx::Direct},
    {"attn.k_sconv.weight", "attn_k_conv.weight", Tx::Conv},
    {"attn.v_sconv.weight", "attn_v_conv.weight", Tx::Conv},
    {"attn.k_sconv.static_w", "attn_k_conv.weight", Tx::ConvFlip},
    {"attn.v_sconv.static_w", "attn_v_conv.weight", Tx::ConvFlip},
    {"attn.k_sconv.weight_proj", "attn_k_conv_proj.weight", Tx::Transpose},
    {"attn.v_sconv.weight_proj", "attn_v_conv_proj.weight", Tx::Transpose},
    {"attn_norm.weight", "attn_norm.weight", Tx::Direct},
    {"q_input_norm.weight", "attn_q_inp_norm.weight", Tx::Direct},
    {"k_input_norm.weight", "attn_k_inp_norm.weight", Tx::Direct},
    {"v_input_norm.weight", "attn_v_inp_norm.weight", Tx::Direct},
    {"attn_sconv.weight", "attn_post_conv.weight", Tx::Conv},
    {"mlp_sconv.weight", "ffn_post_conv.weight", Tx::Conv},
    {"mlp_norm.weight", "ffn_norm.weight", Tx::Direct},
    {"mlp.gate.weight", "ffn_gate_inp.weight", Tx::Transpose},
    {"mlp.gate.bias", "exp_probs_b.bias", Tx::Direct},
    {"controllers.attn.down_weight", "loop_attn_down.weight", Tx::Direct},
    {"controllers.attn.gain_weight", "loop_attn_gain.weight", Tx::Direct},
    {"controllers.attn.forget_weight", "loop_attn_forget.weight", Tx::Direct},
    {"controllers.k.down_weight", "loop_k_down.weight", Tx::Direct},
    {"controllers.k.gain_weight", "loop_k_gain.weight", Tx::Direct},
    {"controllers.k.forget_weight", "loop_k_forget.weight", Tx::Direct},
    {"controllers.v.down_weight", "loop_v_down.weight", Tx::Direct},
    {"controllers.v.gain_weight", "loop_v_gain.weight", Tx::Direct},
    {"controllers.v.forget_weight", "loop_v_forget.weight", Tx::Direct},
    {"controllers.mlp.down_weight", "loop_mlp_down.weight", Tx::Direct},
    {"controllers.mlp.gain_weight", "loop_mlp_gain.weight", Tx::Direct},
    {"controllers.mlp.forget_weight", "loop_mlp_forget.weight", Tx::Direct},
};

const LayerRule kGlobal[] = {
    {"model.llm.embed.weight", "token_embd.weight", Tx::Direct},
    {"model.llm.embed_norm.weight", "token_embd_norm.weight", Tx::Direct},
    {"model.llm.norm.weight", "output_norm.weight", Tx::Direct},
    {"model.llm.unembed.weight", "output.weight", Tx::Direct},
    {"model.llm.attn_res.output_query", "output_res_query.weight", Tx::Direct},
};

// HuggingFace Qwen4-35B-A3B-FP8 / Qwen3.5/Qwen4 safetensors naming table (additive; checked after Inkling 2's).
const LayerRule kHfLayer[] = {
    {"self_attn.q_proj.weight", "attn_q.weight", Tx::Transpose},
    {"self_attn.k_proj.weight", "attn_k.weight", Tx::Transpose},
    {"self_attn.v_proj.weight", "attn_v.weight", Tx::Transpose},
    {"self_attn.o_proj.weight", "attn_output.weight", Tx::Transpose},
    {"self_attn.q_norm.weight", "attn_q_norm.weight", Tx::Direct},
    {"self_attn.k_norm.weight", "attn_k_norm.weight", Tx::Direct},
    {"linear_attn.in_proj_qkv.weight", "attn_qkv.weight", Tx::Transpose},
    {"linear_attn.in_proj_qkvz.weight", "attn_qkv.weight", Tx::Transpose},
    {"linear_attn.in_proj_z.weight", "attn_gate.weight", Tx::Transpose},
    {"linear_attn.out_proj.weight", "ssm_out.weight", Tx::Transpose},
    {"linear_attn.conv1d.weight", "ssm_conv1d.weight", Tx::Conv},
    {"linear_attn.A_log", "ssm_a", Tx::Direct},
    {"linear_attn.dt_bias", "ssm_dt.bias", Tx::Direct},
    {"linear_attn.norm.weight", "ssm_norm.weight", Tx::Direct},
    {"linear_attn.in_proj_a.weight", "ssm_alpha.weight", Tx::Transpose},
    {"linear_attn.in_proj_b.weight", "ssm_beta.weight", Tx::Transpose},
    {"input_layernorm.weight", "attn_norm.weight", Tx::Direct},
    {"post_attention_layernorm.weight", "post_attention_norm.weight", Tx::Direct},
    {"mlp.gate.weight", "ffn_gate_inp.weight", Tx::Transpose},
    {"mlp.shared_expert_gate.weight", "ffn_gate_inp_shexp.weight", Tx::Transpose},
    {"mlp.shared_expert.gate_proj.weight", "ffn_gate_shexp.weight", Tx::Transpose},
    {"mlp.shared_expert.up_proj.weight", "ffn_up_shexp.weight", Tx::Transpose},
    {"mlp.shared_expert.down_proj.weight", "ffn_down_shexp.weight", Tx::Transpose},
    {"mlp.gate_proj.weight", "ffn_gate.weight", Tx::Transpose},
    {"mlp.up_proj.weight", "ffn_up.weight", Tx::Transpose},
    {"mlp.down_proj.weight", "ffn_down.weight", Tx::Transpose},
};

const LayerRule kHfGlobal[] = {
    {"model.embed_tokens.weight", "token_embd.weight", Tx::Direct},
    {"model.language_model.embed_tokens.weight", "token_embd.weight", Tx::Direct},
    {"model.norm.weight", "output_norm.weight", Tx::Direct},
    {"model.language_model.norm.weight", "output_norm.weight", Tx::Direct},
    {"lm_head.weight", "output.weight", Tx::Direct},
};

constexpr int kMaxHfLayers = 256;
constexpr const char* kScaleInvSuffix = "_scale_inv";

bool ends_with(const std::string& s, const char* suf) {
    const size_t n = std::strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

bool iequals_fp8(const std::string& s) {
    return s == "fp8" || s == "FP8" || s == "fp8_block" || s == "FP8_BLOCK";
}

std::string layer_prefix(int phys) { return "model.llm.layers." + std::to_string(phys) + "."; }

/// The engine's name for a per-layer checkpoint suffix; "" when this table has no counterpart.
std::string layer_engine(int phys, const std::string& src, Tx* tx) {
    for (const LayerRule& r : kLayer)
        if (src == r.src) {
            *tx = r.tx;
            return "blk." + std::to_string(phys) + "." + r.dst;
        }
    return {};
}

std::string hf_layer_engine(int phys, const std::string& src, Tx* tx) {
    for (const LayerRule& r : kHfLayer)
        if (src == r.src) {
            *tx = r.tx;
            return "blk." + std::to_string(phys) + "." + r.dst;
        }
    return {};
}

/// Map a checkpoint tensor name (Inkling 2 or HuggingFace Qwen4/Qwen3.5) to an engine tensor name.
std::string map_ckpt_name(const std::string& ckname, Tx* tx) {
    *tx = Tx::Direct;
    if (ckname.rfind("model.llm.layers.", 0) == 0) {
        const size_t dot = ckname.find('.', 17);
        if (dot == std::string::npos) return {};
        const int phys = std::atoi(ckname.substr(17, dot - 17).c_str());
        if (phys < 0 || phys >= kInkNPhys) return {};
        return layer_engine(phys, ckname.substr(dot + 1), tx);
    }
    if (ckname.rfind("model.llm.attn_res.", 0) == 0) {
        const std::string rest = ckname.substr(19);
        int which = -1;
        int64_t idx = -1;
        if (rest.rfind("attn_queries.", 0) == 0) {
            which = 0;
            idx = std::atoll(rest.c_str() + 13);
        } else if (rest.rfind("mlp_queries.", 0) == 0) {
            which = 1;
            idx = std::atoll(rest.c_str() + 12);
        }
        const int64_t layer = which == 0 ? idx + 1 : idx;
        if (which >= 0 && layer >= 0 && layer < kInkNPhys)
            return "blk." + std::to_string(layer) +
                   (which == 0 ? ".attn_res_query.weight" : ".ffn_res_query.weight");
        return {};
    }
    for (const LayerRule& r : kGlobal)
        if (ckname == r.src) {
            *tx = r.tx;
            return r.dst;
        }
    // HuggingFace Qwen4-35B-A3B-FP8 / Qwen3.5/Qwen4 safetensors paths
    const char* hf_pfx = nullptr;
    if (ckname.rfind("model.layers.", 0) == 0) hf_pfx = "model.layers.";
    else if (ckname.rfind("model.language_model.layers.", 0) == 0) hf_pfx = "model.language_model.layers.";
    if (hf_pfx != nullptr) {
        const size_t pfx_len = std::strlen(hf_pfx);
        const size_t dot = ckname.find('.', pfx_len);
        if (dot == std::string::npos) return {};
        const int phys = std::atoi(ckname.substr(pfx_len, dot - pfx_len).c_str());
        if (phys < 0 || phys >= kMaxHfLayers) return {};
        return hf_layer_engine(phys, ckname.substr(dot + 1), tx);
    }
    for (const LayerRule& r : kHfGlobal)
        if (ckname == r.src) {
            *tx = r.tx;
            return r.dst;
        }
    return {};
}

const slender::json::Value* find_quant_config(const slender::json::Value& root, const slender::json::Value& tc) {
    if (const slender::json::Value* q = root.get("quantization_config"); q && q->is_obj()) return q;
    if (&tc != &root) {
        if (const slender::json::Value* q = tc.get("quantization_config"); q && q->is_obj()) return q;
    }
    return nullptr;
}

}  // namespace

// --------------------------------------------------------------------------------------- construction
NativeCheckpoint::NativeCheckpoint(const std::string& path) {
    std::error_code ec;
    if (fs::is_directory(path, ec)) {
        dir_ = fs::path(path).lexically_normal().string();
    } else if (fs::is_regular_file(path, ec)) {
        dir_ = fs::path(path).parent_path().lexically_normal().string();
    } else {
        throw std::runtime_error("native checkpoint: " + path + " is neither a checkpoint directory nor a file");
    }
    while (dir_.size() > 1 && (dir_.back() == '/' || dir_.back() == '\\')) dir_.pop_back();
    load_shards(path);
    load_config();
}

NativeCheckpoint::~NativeCheckpoint() = default;

bool NativeCheckpoint::looks_native(const std::string& path) {
    std::error_code ec;
    if (fs::is_directory(path, ec)) return true;
    if (!fs::is_regular_file(path, ec)) return false;
    const std::string ext = fs::path(path).extension().string();
    return ext == ".safetensors";
}

void NativeCheckpoint::load_shards(const std::string& path) {
    std::vector<std::string> files;
    std::error_code ec;
    if (fs::is_regular_file(path, ec)) {
        files.push_back(fs::path(path).lexically_normal().string());
    } else {
        // the model's shards only: a sidecar (mtp.safetensors) is P7b's and is not loaded here
        for (const auto& e : fs::directory_iterator(dir_, ec)) {
            const std::string n = e.path().filename().string();
            if (e.path().extension() == ".safetensors" && n.rfind("model", 0) == 0) files.push_back(e.path().string());
        }
        std::sort(files.begin(), files.end());
    }
    if (files.empty()) throw std::runtime_error("native checkpoint: no model-*.safetensors in " + dir_);
    for (const std::string& f : files) shards_.push_back(std::make_unique<SafetensorsFile>(f));

    for (size_t s = 0; s < shards_.size(); ++s) {
        for (const auto& [ckname, t] : shards_[s]->tensors()) {
            Tx tx = Tx::Direct;
            std::string engine = map_ckpt_name(ckname, &tx);
            if (engine.empty() && ends_with(ckname, kScaleInvSuffix)) {
                // Pair `<tensor>_scale_inv` (e.g. `weight_scale_inv`, including `model.embed_tokens.weight_scale_inv`)
                // with its base engine tensor name so Block-FP8 weights and scales resolve together.
                const std::string base = ckname.substr(0, ckname.size() - std::strlen(kScaleInvSuffix));
                Tx base_tx = Tx::Direct;
                const std::string base_eng = map_ckpt_name(base, &base_tx);
                if (!base_eng.empty()) {
                    engine = base_eng + kScaleInvSuffix;
                    tx = Tx::Direct;
                }
            }
            if (engine.empty()) continue;   // the vision tower, the padded rows' companions, the drafter: not read
            engine_of_ckpt_[ckname] = engine;
            if (by_engine_.count(engine))
                throw std::runtime_error("native checkpoint: two tensors map to " + engine);
            Slot sl;
            sl.shard = s;
            sl.t = &t;
            sl.tx = tx;
            sl.ne0 = t.shape.back();
            sl.rows = 1;
            for (size_t i = 0; i + 1 < t.shape.size(); ++i) sl.rows *= t.shape[i];
            by_engine_.emplace(engine, sl);
            engine_names_.push_back(engine);
        }
    }
}

void NativeCheckpoint::load_config() {
    const std::string cfg = dir_ + "/config.json";
    const std::string text = read_text(cfg);
    config_ = slender::json::parse(text.data(), text.size(), "config.json");
    if (!config_.is_obj()) throw std::runtime_error("config.json: not a JSON object");
    const slender::json::Value& tc = text_config();
    if (const slender::json::Value* q = find_quant_config(config_, tc)) {
        if (const slender::json::Value* algo = q->get("quant_algo"))
            if (algo->is_str()) quant_algo_ = algo->string;
        if (quant_algo_.empty()) {
            if (const slender::json::Value* method = q->get("quant_method"); method && method->is_str() && iequals_fp8(method->string)) {
                const slender::json::Value* wbs = q->get("weight_block_size");
                if (wbs && wbs->is_arr() && wbs->array.size() == 2) quant_algo_ = "FP8_BLOCK";
                else quant_algo_ = "FP8";
            }
        }
    }
    std::error_code ec;
    const std::string hq = dir_ + "/hf_quant_config.json";
    if (fs::is_regular_file(hq, ec)) {
        const std::string t = read_text(hq);
        hf_quant_ = slender::json::parse(t.data(), t.size(), "hf_quant_config.json");
        has_hf_quant_ = true;
    }
    int64_t cfg_layers = kInkNPhys;
    if (const slender::json::Value* nl = tc.get("num_hidden_layers"); nl && nl->integer(cfg_layers)) {
        if (cfg_layers < kInkNPhys) cfg_layers = kInkNPhys;
        if (cfg_layers > kMaxHfLayers) cfg_layers = kMaxHfLayers;
    }
    expert_kind_.assign((size_t) cfg_layers, "none");
    if (has_hf_quant_) {
        const slender::json::Value* model = hf_quant_.get("model");
        const slender::json::Value* groups = model ? model->get("parameter_groups") : nullptr;
        if (groups && groups->is_arr()) {
            for (const auto& g : groups->array) {
                const slender::json::Value* scheme = g.get("compute_dtype");
                const slender::json::Value* tens = g.get("tensors");
                if (!scheme || !scheme->is_str() || !tens || !tens->is_arr()) continue;
                std::string k = scheme->string;
                if (k == "float32" || k == "bfloat16" || k == "float16") k = "dense";
                else if (k != "nvfp4" && k != "mxfp8") continue;
                for (const auto& t : tens->array) {
                    if (!t.is_str() || t.string.find(".mlp.experts.") == std::string::npos) continue;
                    const size_t at = t.string.find(".layers.");
                    if (at == std::string::npos) continue;
                    const int phys = std::atoi(t.string.c_str() + at + 8);
                    if (phys < 0 || phys >= (int) expert_kind_.size()) continue;
                    // an nvfp4 / mxfp8 group wins over the dense one (a layer may appear in both, once per tensor)
                    if (k != "dense" || expert_kind_[(size_t) phys] == "none") expert_kind_[(size_t) phys] = k;
                }
            }
        }
    }
    // Block-FP8 checkpoints (e.g. Qwen4-35B-A3B-FP8): detect per-layer F8_E4M3 experts paired with *_scale_inv.
    if (quant_algo_ == "FP8_BLOCK" || quant_algo_ == "FP8") {
        for (size_t s = 0; s < shards_.size(); ++s) {
            for (const auto& [ckname, t] : shards_[s]->tensors()) {
                if (t.dtype != StDtype::F8_E4M3 || ckname.find(".mlp.experts.") == std::string::npos) continue;
                const size_t at = ckname.find(".layers.");
                if (at == std::string::npos) continue;
                const int phys = std::atoi(ckname.c_str() + at + 8);
                if (phys < 0 || phys >= (int) expert_kind_.size()) continue;
                CkTensor scale_t;
                if (find_ckpt(ckname + kScaleInvSuffix, scale_t) && scale_t.dtype == StDtype::F32) {
                    if (expert_kind_[(size_t) phys] == "none") expert_kind_[(size_t) phys] = "fp8_block";
                }
            }
        }
    }
}

const slender::json::Value& NativeCheckpoint::text_config() const {
    if (const slender::json::Value* t = config_.get("text_config"))
        if (t->is_obj()) return *t;
    return config_;
}

// --------------------------------------------------------------------------------------- the engine's view
bool NativeCheckpoint::find(const std::string& name, CkTensor& out) const {
    const auto it = by_engine_.find(name);
    if (it == by_engine_.end()) return false;
    const Slot& sl = it->second;
    out.data = shards_[sl.shard]->data(*sl.t);
    out.dtype = sl.t->dtype;
    out.tx = sl.tx;
    out.ne0 = sl.ne0;
    out.rows = sl.rows;
    out.ndim = (int) sl.t->shape.size();
    return true;
}

std::string NativeCheckpoint::ckpt_name(const std::string& engine) const {
    for (const auto& [ck, en] : engine_of_ckpt_)
        if (en == engine) return ck;
    return std::string();
}

void NativeCheckpoint::check_geometry(std::string& err) const {
    const slender::json::Value& tc = text_config();
    auto num = [&](const char* k, int64_t& out) {
        const slender::json::Value* v = tc.get(k);
        return v && v->integer(out);
    };
    auto num_any = [&](const char* k1, const char* k2, int64_t& out) { return num(k1, out) || num(k2, out); };
    int64_t h = 0, layers = 0, heads = 0, kv = 0, hd = 0, nff = 0, nexp = 0, topk = 0, vocab = 0;
    if (!num("hidden_size", h) || !num("num_hidden_layers", layers) || !num("num_attention_heads", heads) ||
        !num("num_key_value_heads", kv) || !num("head_dim", hd) ||
        !num_any("moe_intermediate_size", "intermediate_size", nff) ||
        !num_any("n_routed_experts", "num_experts", nexp) || !num("num_experts_per_tok", topk) ||
        !num_any("unpadded_vocab_size", "vocab_size", vocab)) {
        err = "config.json: the text geometry keys the engine reads are missing";
        return;
    }
    if (h == kInkNEmb && layers == kInkNPhys && heads == 24 && kv == 8 && hd == 128 && nff == kInkNFF &&
        nexp == kInkExperts && topk == 8 && vocab == kInkNVocab)
        return;
    // Qwen4-35B-A3B (`kQwen435BGeometry`: 40L, N=2048, 16Q/2KV x 256, 256 experts top-8 of 512)
    if (h == 2048 && layers == 40 && heads == 16 && kv == 2 && hd == 256 && nff == 512 && nexp == 256 && topk == 8)
        return;
    // Qwen3.8-Flash-Next (`kCompiledGeometry`: 48L, N=2560, 24Q/2KV x 256, 512 experts top-10 of 640)
    if (h == 2560 && layers == 48 && heads == 24 && kv == 2 && hd == 256 && nff == 640 && nexp == 512 && topk == 10)
        return;
    err = "config.json: a geometry this engine has no kernels for (hidden " + std::to_string(h) + ", layers " +
          std::to_string(layers) + ", experts " + std::to_string(nexp) + " top " + std::to_string(topk) + " of " +
          std::to_string(nff) + ", heads " + std::to_string(heads) + "/" + std::to_string(kv) + " x " +
          std::to_string(hd) + ", vocab " + std::to_string(vocab) + ")";
}

const std::string& NativeCheckpoint::expert_kind(int phys) const {
    static const std::string kNone = "none";
    if (phys < 0 || phys >= (int) expert_kind_.size()) return kNone;
    return expert_kind_[(size_t) phys];
}

bool NativeCheckpoint::expert_matrices(int phys, CkTensor& w13, CkTensor& w2, CkTensor& s13, CkTensor& s2,
                                       std::string& why) const {
    const std::string p = layer_prefix(phys) + "mlp.experts.";
    if (!find_ckpt(p + "w13_weight", w13) || !find_ckpt(p + "w2_weight", w2) ||
        !find_ckpt(p + "w13_weight_scale", s13) || !find_ckpt(p + "w2_weight_scale", s2)) {
        why = "layer " + std::to_string(phys) + ": the expert matrices are missing";
        return false;
    }
    if (w13.dtype != StDtype::U8 || w2.dtype != StDtype::U8 || s13.dtype != StDtype::F8_E4M3 ||
        s2.dtype != StDtype::F8_E4M3) {
        why = "layer " + std::to_string(phys) + ": the experts are " + st_dtype_name(w13.dtype) + " codes / " +
              st_dtype_name(s13.dtype) + " scales, not NVFP4's E2M1 pairs and UE4M3 blocks";
        return false;
    }
    // A U8 code tensor's contiguous dimension is HALF the values it holds (two nibbles a byte); a scale tensor's is one a
    // 16 values.  `rows` counts EVERY expert's rows (the [expert, out, in] outer dimensions), so w13 is
    // [128 * 2304, 1152] codes / [128 * 2304, 144] scales and w2 [128 * 2304, 576] / [128 * 2304, 72].
    if (w13.ndim != 3 || w2.ndim != 3 || s13.ndim != 3 || s2.ndim != 3 || w13.ne0 != kInkNEmb / 2 ||
        w2.ne0 != kInkNFF / 2 || s13.ne0 != kInkNEmb / 16 || s2.ne0 != kInkNFF / 16 ||
        w13.rows != kInkExperts * 2 * kInkNFF || w2.rows != kInkExperts * kInkNEmb) {
        why = "layer " + std::to_string(phys) + ": an expert matrix of the wrong shape (w13 row " + std::to_string(w13.ne0) +
              " codes / " + std::to_string(w13.rows) + " rows, w2 " + std::to_string(w2.ne0) + " / " +
              std::to_string(w2.rows) + ")";
        return false;
    }
    return true;
}

bool NativeCheckpoint::find_ckpt(const std::string& ckpt, CkTensor& out) const {
    const auto it = engine_of_ckpt_.find(ckpt);
    if (it != engine_of_ckpt_.end()) return find(it->second, out);
    // an expert matrix has no engine name: resolve it through the shards directly
    for (size_t s = 0; s < shards_.size(); ++s) {
        const StTensor* t = shards_[s]->find(ckpt);
        if (!t) continue;
        out.data = shards_[s]->data(*t);
        out.dtype = t->dtype;
        out.tx = Tx::Direct;
        out.ne0 = t->shape.back();
        out.rows = 1;
        for (size_t i = 0; i + 1 < t->shape.size(); ++i) out.rows *= t->shape[i];
        out.ndim = (int) t->shape.size();
        return true;
    }
    return false;
}

bool NativeCheckpoint::expert_scales(int phys, std::vector<float>& s_gu, std::vector<float>& s_dn,
                                     std::string& why) const {
    const std::string p = layer_prefix(phys) + "mlp.experts.";
    CkTensor a13, a2, d13, d2;
    if (!find_ckpt(p + "w13_weight_amax", a13) || !find_ckpt(p + "w2_weight_amax", a2) ||
        !find_ckpt(p + "w13_weight_outer_scale_denominator", d13) ||
        !find_ckpt(p + "w2_weight_outer_scale_denominator", d2)) {
        why = "layer " + std::to_string(phys) + ": an expert amax / outer scale is missing";
        return false;
    }
    const int64_t a13_n = a13.ne0 * a13.rows, a2_n = a2.ne0 * a2.rows;
    const int64_t d13_n = d13.ne0 * d13.rows, d2_n = d2.ne0 * d2.rows;
    if (a13.dtype != StDtype::F32 || a2.dtype != StDtype::F32 || d13.dtype != StDtype::F32 ||
        d2.dtype != StDtype::F32 || a13_n != kInkExperts || a2_n != kInkExperts || d13_n < 1 || d2_n < 1) {
        why = "layer " + std::to_string(phys) + ": the expert scales are not 128 F32 amaxes and one F32 denominator (" +
              st_dtype_name(a13.dtype) + " " + std::to_string(a13_n) + " + " + st_dtype_name(d13.dtype) + " " +
              std::to_string(d13_n) + ")";
        return false;
    }
    const float den13 = ((const float*) d13.data)[0], den2 = ((const float*) d2.data)[0];
    if (!(den13 > 0.f) || !(den2 > 0.f)) {
        why = "layer " + std::to_string(phys) + ": a non-positive outer scale denominator";
        return false;
    }
    s_gu.resize((size_t) kInkExperts);
    s_dn.resize((size_t) kInkExperts);
    for (int i = 0; i < (int) kInkExperts; ++i) {
        const float v13 = ((const float*) a13.data)[i], v2 = ((const float*) a2.data)[i];
        if (!(v13 > 0.f) || !(v2 > 0.f) || !std::isfinite(v13) || !std::isfinite(v2)) {
            why = "layer " + std::to_string(phys) + ": expert " + std::to_string(i) +
                  " has an amax that is not finite and positive";
            return false;
        }
        s_gu[(size_t) i] = v13 / den13;
        s_dn[(size_t) i] = v2 / den2;
    }
    return true;
}

std::string NativeCheckpoint::tokenizer_path() const { return dir_ + "/tokenizer.json"; }
std::string NativeCheckpoint::tokenizer_config_path() const { return dir_ + "/tokenizer_config.json"; }

// --------------------------------------------------------------------------------------- Block-FP8 helpers
NativeFp8BlockConfig native_ckpt_fp8_block_config(const NativeCheckpoint& ck) {
    NativeFp8BlockConfig cfg;
    const slender::json::Value* q = find_quant_config(ck.config(), ck.text_config());
    if (q != nullptr) {
        const slender::json::Value* method = q->get("quant_method");
        const slender::json::Value* algo = q->get("quant_algo");
        if ((method && method->is_str() && iequals_fp8(method->string)) ||
            (algo && algo->is_str() && iequals_fp8(algo->string))) {
            cfg.enabled = true;
        }
        if (const slender::json::Value* wbs = q->get("weight_block_size"); wbs && wbs->is_arr() && wbs->array.size() == 2) {
            int64_t bn = 0, bk = 0;
            if (wbs->array[0].integer(bn) && wbs->array[1].integer(bk) && bn > 0 && bk > 0) {
                cfg.block_n = (int) bn;
                cfg.block_k = (int) bk;
                if (cfg.enabled || ck.quant_algo() == "FP8_BLOCK") cfg.enabled = true;
            }
        }
        for (const char* key : {"modules_to_not_convert", "ignore"}) {
            if (const slender::json::Value* arr = q->get(key); arr && arr->is_arr()) {
                for (const auto& item : arr->array)
                    if (item.is_str()) cfg.ignored_modules.push_back(item.string);
            }
        }
    }
    if (ck.quant_algo() == "FP8_BLOCK") cfg.enabled = true;

    // Propagate quant_config to embed_tokens / model.embed_tokens.weight (per vLLM commit 33dce9b7):
    // recognize FP8-quantized embeddings paired with weight_scale_inv instead of crashing or forcing BF16.
    const char* embed_candidates[] = {
        "token_embd.weight",
        "model.embed_tokens.weight",
        "model.language_model.embed_tokens.weight",
        "model.llm.embed.weight",
    };
    for (const char* ename : embed_candidates) {
        CkTensor wt, st;
        const bool has_w = ck.find(ename, wt) || ck.find_ckpt(ename, wt);
        if (!has_w || wt.dtype != StDtype::F8_E4M3) continue;
        const std::string sname = std::string(ename) + kScaleInvSuffix;
        bool has_s = ck.find(sname, st) || ck.find_ckpt(sname, st);
        if (!has_s) {
            const std::string ck_base = ck.ckpt_name(ename);
            if (!ck_base.empty()) has_s = ck.find_ckpt(ck_base + kScaleInvSuffix, st);
        }
        if (has_s && st.dtype == StDtype::F32) {
            cfg.embed_tokens_fp8 = true;
            cfg.enabled = true;
            break;
        }
    }
    return cfg;
}

bool native_ckpt_find_fp8_block(const NativeCheckpoint& ck, const std::string& name, NativeFp8TensorPair& out,
                                std::string* err) {
    CkTensor wt;
    bool from_engine = ck.find(name, wt);
    if (!from_engine && !ck.find_ckpt(name, wt)) {
        if (err) *err = "native_ckpt_find_fp8_block: tensor '" + name + "' not found";
        return false;
    }
    if (wt.dtype != StDtype::F8_E4M3) {
        if (err) *err = "native_ckpt_find_fp8_block: tensor '" + name + "' is " + st_dtype_name(wt.dtype) + ", not F8_E4M3";
        return false;
    }
    CkTensor st;
    const std::string sname = name + kScaleInvSuffix;
    bool has_s = ck.find(sname, st) || ck.find_ckpt(sname, st);
    if (!has_s && from_engine) {
        const std::string ck_base = ck.ckpt_name(name);
        if (!ck_base.empty()) has_s = ck.find_ckpt(ck_base + kScaleInvSuffix, st);
    }
    if (!has_s) {
        if (err) *err = "native_ckpt_find_fp8_block: missing paired '" + sname + "' for F8_E4M3 tensor '" + name + "'";
        return false;
    }
    if (st.dtype != StDtype::F32) {
        if (err) *err = "native_ckpt_find_fp8_block: scale '" + sname + "' is " + st_dtype_name(st.dtype) + ", expected F32";
        return false;
    }
    const NativeFp8BlockConfig cfg = native_ckpt_fp8_block_config(ck);
    int bn = cfg.block_n > 0 ? cfg.block_n : 128;
    int bk = cfg.block_k > 0 ? cfg.block_k : 128;
    const int64_t exp_rows = (wt.rows + bn - 1) / bn;
    const int64_t exp_ne0 = (wt.ne0 + bk - 1) / bk;
    if (st.rows == 1 && st.ne0 == 1 && (exp_rows != 1 || exp_ne0 != 1)) {
        // Per-tensor scalar weight_scale_inv fallback
        bn = (int) wt.rows;
        bk = (int) wt.ne0;
    } else if (st.rows != exp_rows || st.ne0 != exp_ne0) {
        if (err) {
            *err = "native_ckpt_find_fp8_block: scale '" + sname + "' shape [" + std::to_string(st.rows) + ", " +
                   std::to_string(st.ne0) + "] does not match weight [" + std::to_string(wt.rows) + ", " +
                   std::to_string(wt.ne0) + "] with block [" + std::to_string(bn) + ", " + std::to_string(bk) + "]";
        }
        return false;
    }
    out.weight_data = wt.data;
    out.scale_inv_data = reinterpret_cast<const float*>(st.data);
    out.rows = wt.rows;
    out.ne0 = wt.ne0;
    out.scale_rows = st.rows;
    out.scale_ne0 = st.ne0;
    out.block_n = bn;
    out.block_k = bk;
    return true;
}

}  // namespace slender
