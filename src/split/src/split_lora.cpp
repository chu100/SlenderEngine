// src/split/src/split_lora.cpp - Zero-extra-comm TP-sharded GGUF LoRA adapter loader for slender-split.
#include "split_lora.hpp"

#include "env.hpp"
#include "tensor_convert.hpp"
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
#include "slender/kernels/split_cuda_peer.hpp"
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <sys/stat.h>
#include <sys/types.h>

#include "fnx_ns.hpp"
namespace FNX_NS {
namespace {

constexpr uint64_t kFnvOffset = 14695981039346656037ull;
constexpr uint64_t kFnvPrime = 1099511628211ull;

inline void fnv_mix_bytes(uint64_t& h, const void* data, size_t n) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= kFnvPrime;
    }
}

template <typename T>
inline void fnv_mix_pod(uint64_t& h, const T& v) noexcept {
    fnv_mix_bytes(h, &v, sizeof(T));
}

inline size_t align256(size_t n) noexcept {
    return (n + 255u) & ~static_cast<size_t>(255u);
}

bool ends_with(const std::string& s, const char* suffix) noexcept {
    const size_t slen = std::strlen(suffix);
    return s.size() >= slen && s.compare(s.size() - slen, slen, suffix) == 0;
}

std::string strip_weight_suffix(const std::string& s) {
    if (ends_with(s, ".weight")) return s.substr(0, s.size() - 7);
    return s;
}

bool is_token_embd_name(const std::string& base) noexcept {
    return base == "token_embd.weight" || base == "token_embd";
}

bool is_output_name(const std::string& base) noexcept {
    return base == "output.weight" || base == "output";
}

bool supported_lora_dtype(uint32_t t) noexcept {
    return t == T_F32 || t == T_F16 || t == T_BF16;
}

inline uint16_t read_elem_as_f16(const uint8_t* base, uint32_t dtype, size_t idx) noexcept {
    if (dtype == T_F16) {
        uint16_t v = 0;
        std::memcpy(&v, base + idx * 2u, 2u);
        return v;
    }
    if (dtype == T_BF16) {
        uint16_t v = 0;
        std::memcpy(&v, base + idx * 2u, 2u);
        return conv::f2h(conv::bf2f(v));
    }
    float f = 0.0f;
    std::memcpy(&f, base + idx * 4u, 4u);
    return conv::f2h(f);
}

inline float read_scalar_f32(const uint8_t* base, uint32_t dtype) noexcept {
    if (dtype == T_F32) {
        float f = 0.0f;
        std::memcpy(&f, base, 4u);
        return f;
    }
    if (dtype == T_F16) {
        uint16_t v = 0;
        std::memcpy(&v, base, 2u);
        return conv::h2f(v);
    }
    uint16_t v = 0;
    std::memcpy(&v, base, 2u);
    return conv::bf2f(v);
}

bool file_stat_sig(const std::string& path, uint64_t& fsize, int64_t& mtime) noexcept {
#if defined(_WIN32)
    struct __stat64 st{};
    if (_stat64(path.c_str(), &st) != 0) return false;
    fsize = static_cast<uint64_t>(st.st_size);
    mtime = static_cast<int64_t>(st.st_mtime);
    return true;
#else
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) return false;
    fsize = static_cast<uint64_t>(st.st_size);
    mtime = static_cast<int64_t>(st.st_mtime);
    return true;
#endif
}

bool parse_block_name(const std::string& base, int& layer_idx, std::string& suffix) {
    if (base.rfind("blk.", 0) != 0) return false;
    const size_t dot = base.find('.', 4);
    if (dot == std::string::npos || dot == 4) return false;
    int l = 0;
    for (size_t i = 4; i < dot; ++i) {
        const char c = base[i];
        if (c < '0' || c > '9') return false;
        l = l * 10 + (c - '0');
        if (l > 100000) return false;
    }
    layer_idx = l;
    suffix = base.substr(dot + 1);
    return true;
}

std::vector<int> range_vec(int a, int b) {
    std::vector<int> v;
    if (b > a) v.reserve(static_cast<size_t>(b - a));
    for (int i = a; i < b; ++i) v.push_back(i);
    return v;
}

struct CardIndexMap {
    std::vector<int> conv_rows;
    std::vector<int> zrows;
    std::vector<int> vheads;
    std::vector<int> ssm_out_cols;
    std::vector<int> qr;
    std::vector<int> kvr;
    std::vector<int> wo_cols;
    std::vector<int> ff_idx;
    std::vector<int> vocab_rows;
};

CardIndexMap build_card_indices(const CardW& cw) {
    CardIndexMap im;
    // GDN recurrent channels (matches model.cpp:976-1000)
    std::vector<int> qch, kch, vch;
    qch.reserve(static_cast<size_t>(cw.nk * HS));
    kch.reserve(static_cast<size_t>(cw.nk * HS));
    vch.reserve(static_cast<size_t>(cw.nv() * HS));
    for (int k = cw.k0; k < cw.k0 + cw.nk; ++k) {
        for (int i = 0; i < HS; ++i) {
            qch.push_back(k * HS + i);
            kch.push_back(NKH * HS + k * HS + i);
        }
    }
    im.vheads = cw.vheads;
    im.ssm_out_cols.reserve(static_cast<size_t>(cw.nv() * HS));
    for (int h : cw.vheads) {
        for (int i = 0; i < HS; ++i) {
            vch.push_back(2 * NKH * HS + h * HS + i);
            im.ssm_out_cols.push_back(h * HS + i);
        }
    }
    im.conv_rows = qch;
    im.conv_rows.insert(im.conv_rows.end(), kch.begin(), kch.end());
    im.conv_rows.insert(im.conv_rows.end(), vch.begin(), vch.end());
    im.zrows.reserve(vch.size());
    for (int ch : vch) im.zrows.push_back(ch - 2 * NKH * HS);

    // Attention Q/K/V/O channels (matches model.cpp:1001-1016, 1090-1091)
    if (qsa_hshard_eff()) {
        im.qr.reserve(static_cast<size_t>(cw.nq * 2 * HD));
        for (int h = cw.q0; h < cw.q0 + cw.nq; ++h)
            for (int i = 0; i < 2 * HD; ++i) im.qr.push_back(h * 2 * HD + i);
    } else {
        im.qr = range_vec(0, NQH * 2 * HD);
    }
    if (qsa_kv_hshard()) {
        im.kvr.reserve(static_cast<size_t>(cw.nkv * HD));
        for (int h = cw.kv0; h < cw.kv0 + cw.nkv; ++h)
            for (int i = 0; i < HD; ++i) im.kvr.push_back(h * HD + i);
    } else {
        im.kvr = range_vec(0, NKVH * HD);
    }
    im.wo_cols = range_vec(cw.q0 * HD, (cw.q0 + cw.nq) * HD);

    // FFN / MoE slice & LM head vocab slice (handles asymmetric TP weights automatically)
    im.ff_idx = range_vec(cw.ff0, cw.ff1);
    im.vocab_rows = range_vec(cw.v0, cw.v1);
    return im;
}

enum class ShardKind {
    Replicated,
    ColParallel,
    RowParallel,
};

struct ShardSpec {
    ShardKind kind = ShardKind::Replicated;
    const std::vector<int>* indices = nullptr;  // out_dim indices for ColParallel, in_dim indices for RowParallel
    bool recognized = false;
};

ShardSpec classify_2d(const std::string& base, const CardIndexMap& im, int& out_layer, std::string& out_key) {
    out_layer = -1;
    out_key.clear();
    if (is_output_name(base)) {
        out_key = "output";
        return {ShardKind::ColParallel, &im.vocab_rows, true};
    }
    int l = -1;
    std::string suf;
    if (!parse_block_name(base, l, suf)) return {};
    if (l < 0 || l >= NL) return {};
    out_layer = l;
    out_key = strip_weight_suffix(suf);

    // Replicated projections
    if (out_key == "ffn_gate_inp" || out_key == "ffn_gate_inp_shexp" ||
        out_key == "indexer.q_proj" || out_key == "indexer.k_proj" ||
        out_key == "ple_key" || out_key == "ple_value" ||
        out_key == "hc_attn_down" || out_key == "hc_attn_up" || out_key == "hc_attn_inject" ||
        out_key == "hc_ffn_down" || out_key == "hc_ffn_up" || out_key == "hc_ffn_inject") {
        return {ShardKind::Replicated, nullptr, true};
    }
    // Column-parallel projections (full A, sharded B_T along out_dim)
    if (!is_attn(l)) {
        if (out_key == "attn_qkv") return {ShardKind::ColParallel, &im.conv_rows, true};
        if (out_key == "attn_gate") return {ShardKind::ColParallel, &im.zrows, true};
        if (out_key == "ssm_alpha" || out_key == "ssm_beta") return {ShardKind::ColParallel, &im.vheads, true};
        if (out_key == "ssm_out") return {ShardKind::RowParallel, &im.ssm_out_cols, true};
    } else {
        if (out_key == "attn_q") return {ShardKind::ColParallel, &im.qr, true};
        if (out_key == "attn_k" || out_key == "attn_v") return {ShardKind::ColParallel, &im.kvr, true};
        if (out_key == "attn_output") return {ShardKind::RowParallel, &im.wo_cols, true};
    }
    // Shared expert
    if (out_key == "ffn_gate_shexp" || out_key == "ffn_up_shexp") {
        return {ShardKind::ColParallel, &im.ff_idx, true};
    }
    if (out_key == "ffn_down_shexp") {
        return {ShardKind::RowParallel, &im.ff_idx, true};
    }
    return {};
}

ShardSpec classify_moe(const std::string& base, const CardIndexMap& im, int& out_layer, std::string& out_key) {
    out_layer = -1;
    out_key.clear();
    int l = -1;
    std::string suf;
    if (!parse_block_name(base, l, suf)) return {};
    if (l < 0 || l >= NL) return {};
    out_layer = l;
    out_key = strip_weight_suffix(suf);
    if (out_key == "ffn_gate_exps" || out_key == "ffn_up_exps") {
        return {ShardKind::ColParallel, &im.ff_idx, true};
    }
    if (out_key == "ffn_down_exps") {
        return {ShardKind::RowParallel, &im.ff_idx, true};
    }
    return {};
}

void bind_card_2d(CardLora& cl, int l, const std::string& key, const slender::core::LoraTensor* ptr) {
    if (l < 0) {
        if (key == "output") cl.output_weight = ptr;
        return;
    }
    if (key == "ple_key" && l == PLE_LAYER) {
        cl.ple_key = ptr;
        return;
    }
    if (key == "ple_value" && l == PLE_LAYER) {
        cl.ple_value = ptr;
        return;
    }
    slender::core::LoraLayer& L = cl.layers[static_cast<size_t>(l)];
    if (key == "attn_qkv") L.attn_qkv = ptr;
    else if (key == "attn_gate") L.attn_gate = ptr;
    else if (key == "ssm_alpha") L.ssm_alpha = ptr;
    else if (key == "ssm_beta") L.ssm_beta = ptr;
    else if (key == "ssm_out") L.ssm_out = ptr;
    else if (key == "attn_q") L.attn_q = ptr;
    else if (key == "attn_k") L.attn_k = ptr;
    else if (key == "attn_v") L.attn_v = ptr;
    else if (key == "attn_output") L.attn_output = ptr;
    else if (key == "indexer.k_proj") L.idx_k = ptr;
    else if (key == "indexer.q_proj") L.idx_q = ptr;
    else if (key == "ffn_gate_inp") L.router = ptr;
    else if (key == "ffn_gate_inp_shexp") L.shexp_gate_inp = ptr;
    else if (key == "hc_attn_down") L.hc_attn_down = ptr;
    else if (key == "hc_attn_up") L.hc_attn_up = ptr;
    else if (key == "hc_attn_inject") L.hc_attn_inject = ptr;
    else if (key == "hc_ffn_down") L.hc_ffn_down = ptr;
    else if (key == "hc_ffn_up") L.hc_ffn_up = ptr;
    else if (key == "hc_ffn_inject") L.hc_ffn_inject = ptr;
    else if (key == "ffn_gate_shexp") L.shexp.gate = ptr;
    else if (key == "ffn_up_shexp") L.shexp.up = ptr;
    else if (key == "ffn_down_shexp") L.shexp.down = ptr;
    cl.layer_active[static_cast<size_t>(l)] = L.any() ? 1u : 0u;
}

void bind_card_moe(CardLora& cl, int l, const std::string& key, const slender::core::LoraMoeTensor* ptr) {
    if (l < 0 || l >= NL) return;
    slender::core::LoraLayer& L = cl.layers[static_cast<size_t>(l)];
    if (key == "ffn_gate_exps") L.moe.gate = ptr;
    else if (key == "ffn_up_exps") L.moe.up = ptr;
    else if (key == "ffn_down_exps") L.moe.down = ptr;
    cl.layer_active[static_cast<size_t>(l)] = L.any() ? 1u : 0u;
}

struct AdapterPair {
    const Tensor* a = nullptr;
    const Tensor* b = nullptr;
    float alpha = 0.0f;
    float user_scale = 1.0f;
};

struct LoadedFile {
    std::unique_ptr<Gguf> gguf;
    float alpha = 0.0f;
    float user_scale = 1.0f;
};

}  // namespace

SplitLoraSet::~SplitLoraSet() {
    clear();
}

SplitLoraSet::SplitLoraSet(SplitLoraSet&& o) noexcept
    : cards_(std::move(o.cards_)),
      embd_(std::move(o.embd_)),
      max_rank_(o.max_rank_),
      digest_(o.digest_),
      n_files_(o.n_files_),
      n_dense_(o.n_dense_),
      n_moe_(o.n_moe_),
      has_output_(o.has_output_) {
    o.cards_.clear();
    o.max_rank_ = 0;
    o.digest_ = 0;
    o.n_files_ = 0;
    o.n_dense_ = 0;
    o.n_moe_ = 0;
    o.has_output_ = false;
}

SplitLoraSet& SplitLoraSet::operator=(SplitLoraSet&& o) noexcept {
    if (this != &o) {
        clear();
        cards_ = std::move(o.cards_);
        embd_ = std::move(o.embd_);
        max_rank_ = o.max_rank_;
        digest_ = o.digest_;
        n_files_ = o.n_files_;
        n_dense_ = o.n_dense_;
        n_moe_ = o.n_moe_;
        has_output_ = o.has_output_;
        o.cards_.clear();
        o.max_rank_ = 0;
        o.digest_ = 0;
        o.n_files_ = 0;
        o.n_dense_ = 0;
        o.n_moe_ = 0;
        o.has_output_ = false;
    }
    return *this;
}

void SplitLoraSet::clear() {
    int prev_dev = -1;
    const bool had_dev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    for (auto& c : cards_) {
        if (c.d_arena != nullptr) {
            if (c.dev >= 0) (void) cudaSetDevice(c.dev);
            (void) cudaFree(c.d_arena);
            c.d_arena = nullptr;
        }
    }
    if (had_dev && prev_dev >= 0) (void) cudaSetDevice(prev_dev);
    cards_.clear();
    embd_ = HostEmbdLora{};
    max_rank_ = 0;
    digest_ = 0;
    n_files_ = 0;
    n_dense_ = 0;
    n_moe_ = 0;
    has_output_ = false;
}

std::string SplitLoraSet::summary() const {
    if (empty()) return "none";
    std::string per;
    for (size_t c = 0; c < cards_.size(); ++c) {
        char b[48];
        std::snprintf(b, sizeof b, "%s%.2f", c ? "/" : "",
                      static_cast<double>(cards_[c].vram_bytes) / (1024.0 * 1024.0));
        per += b;
    }
    char buf[320];
    std::snprintf(buf, sizeof buf,
                  "%d file(s), %zu dense + %zu MoE%s tensors, max_rank=%d, VRAM=%s MiB/card (total %.2f MiB), digest=%016llx",
                  n_files_, n_dense_, n_moe_, embd_.valid() ? " + token_embd" : "",
                  max_rank_, per.c_str(),
                  static_cast<double>(total_vram_bytes()) / (1024.0 * 1024.0),
                  static_cast<unsigned long long>(digest_));
    return buf;
}

void SplitLoraSet::add_token_embd(int tok, float* out, int n_embd) const {
    if (!embd_.valid() || tok < 0 || tok >= embd_.vocab || n_embd != embd_.n_embd) return;
    const int r = embd_.rank;
    const uint16_t* a_row = embd_.a.data() + static_cast<size_t>(tok) * static_cast<size_t>(r);
    for (int k = 0; k < r; ++k) {
        const float hk = conv::h2f(a_row[k]) * embd_.scales[static_cast<size_t>(k)];
        if (hk == 0.0f) continue;
        const uint16_t* bt_row = embd_.b_t.data() + static_cast<size_t>(k) * static_cast<size_t>(n_embd);
        for (int d = 0; d < n_embd; ++d) {
            out[d] += hk * conv::h2f(bt_row[d]);
        }
    }
}

std::vector<LoraGemmShape> SplitLoraSet::prefill_dense_shapes(int c) const {
    std::set<LoraGemmShape> uniq;
    if (c >= 0 && static_cast<size_t>(c) < cards_.size()) {
        for (const auto& lt : cards_[static_cast<size_t>(c)].dense_storage) {
            if (lt.rank > 0 && lt.in_dim > 0 && lt.out_dim > 0) {
                uniq.insert(LoraGemmShape{lt.rank, lt.in_dim, lt.out_dim});
            }
        }
    }
    return std::vector<LoraGemmShape>(uniq.begin(), uniq.end());
}

bool SplitLoraSet::load(const Model& m, const std::vector<std::pair<std::string, float>>& specs, std::string& err) {
    clear();
    err.clear();
    if (specs.empty()) return true;
    if (m.cards.size() != static_cast<size_t>(NCARD)) {
        err = "LoRA: model card count mismatch";
        return false;
    }

    const std::string expected_arch = m.g.has_key("general.architecture") ? m.g.s("general.architecture") : std::string();

    std::vector<LoadedFile> files;
    files.reserve(specs.size());
    uint64_t h = kFnvOffset;
    const uint64_t n_specs = static_cast<uint64_t>(specs.size());
    fnv_mix_pod(h, n_specs);

    // 1. Open and validate every GGUF adapter file, collecting per-base-name pairs.
    std::map<std::string, std::vector<AdapterPair>> grouped;
    for (const auto& spec : specs) {
        const std::string& path = spec.first;
        const float user_scale = spec.second;
        if (!std::isfinite(user_scale)) {
            err = "LoRA '" + path + "': non-finite scale";
            return false;
        }
        LoadedFile lf;
        lf.user_scale = user_scale;
        try {
            lf.gguf = std::make_unique<Gguf>(path, Gguf::OpenMode::SingleFile);
        } catch (const std::exception& e) {
            err = "LoRA '" + path + "': " + e.what();
            return false;
        }
        const Gguf& g = *lf.gguf;

        if (!g.has_key("general.type") || g.s("general.type") != "adapter") {
            err = "LoRA '" + path + "': general.type must be \"adapter\"";
            return false;
        }
        if (!g.has_key("adapter.type") || g.s("adapter.type") != "lora") {
            err = "LoRA '" + path + "': adapter.type must be \"lora\"";
            return false;
        }
        if (!expected_arch.empty()) {
            const std::string arch = g.has_key("general.architecture") ? g.s("general.architecture") : std::string("<missing>");
            if (arch != expected_arch) {
                err = "LoRA '" + path + "': architecture '" + arch + "' does not match model architecture '" + expected_arch + "'";
                return false;
            }
        }
        if (g.has("adapter.lora.alpha")) {
            lf.alpha = static_cast<float>(g.num("adapter.lora.alpha"));
        } else {
            lf.alpha = 0.0f;
        }

        // Mix file path, size, mtime, and user scale into digest.
        fnv_mix_bytes(h, path.data(), path.size());
        uint64_t fsize = g.shard_size(0);
        int64_t mtime = 0;
        (void) file_stat_sig(path, fsize, mtime);
        fnv_mix_pod(h, fsize);
        fnv_mix_pod(h, mtime);
        uint32_t scale_bits = 0;
        std::memcpy(&scale_bits, &user_scale, sizeof(scale_bits));
        fnv_mix_pod(h, scale_bits);

        std::map<std::string, const Tensor*> map_a, map_b, map_alpha;
        for (const auto& kv : g.tensors()) {
            const Tensor& t = kv.second;
            if (ends_with(t.name, ".lora_a")) {
                const std::string base = t.name.substr(0, t.name.size() - 7);
                if (!supported_lora_dtype(t.type)) {
                    err = "LoRA '" + path + "': tensor '" + t.name + "' has unsupported dtype " + std::to_string(t.type) +
                          " (supported: F16, BF16, F32)";
                    return false;
                }
                map_a[base] = &t;
            } else if (ends_with(t.name, ".lora_b")) {
                const std::string base = t.name.substr(0, t.name.size() - 7);
                if (!supported_lora_dtype(t.type)) {
                    err = "LoRA '" + path + "': tensor '" + t.name + "' has unsupported dtype " + std::to_string(t.type) +
                          " (supported: F16, BF16, F32)";
                    return false;
                }
                map_b[base] = &t;
            } else if (ends_with(t.name, ".alpha")) {
                const std::string base = t.name.substr(0, t.name.size() - 6);
                const int64_t ne_tot = t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];
                if (supported_lora_dtype(t.type) && ne_tot == 1) {
                    map_alpha[base] = &t;
                }
            }
        }

        for (const auto& kv : map_a) {
            if (map_b.find(kv.first) == map_b.end()) {
                err = "LoRA '" + path + "': unpaired '" + kv.first + ".lora_a' without matching .lora_b";
                return false;
            }
        }
        for (const auto& kv : map_b) {
            if (map_a.find(kv.first) == map_a.end()) {
                err = "LoRA '" + path + "': unpaired '" + kv.first + ".lora_b' without matching .lora_a";
                return false;
            }
        }

        const float file_alpha = lf.alpha;
        for (const auto& kv : map_a) {
            const std::string& base = kv.first;
            float tensor_alpha = file_alpha;
            const auto ait = map_alpha.find(base);
            if (ait != map_alpha.end()) {
                tensor_alpha = read_scalar_f32(ait->second->data, ait->second->type);
            }
            AdapterPair pair;
            pair.a = kv.second;
            pair.b = map_b[base];
            pair.alpha = tensor_alpha;
            pair.user_scale = user_scale;
            grouped[base].push_back(pair);
        }
        files.push_back(std::move(lf));
    }

    if (grouped.empty()) {
        err = "LoRA: adapter file(s) contain no .lora_a/.lora_b tensor pairs";
        return false;
    }

    // 2. Stack and pre-transpose full tensors on host (identical math to src/core/lora.cpp).
    struct Full2D {
        std::string name;
        int32_t in_dim = 0;
        int32_t out_dim = 0;
        int32_t rank = 0;
        std::vector<uint16_t> a;      // [rank, in_dim]
        std::vector<uint16_t> b_t;    // [rank, out_dim]
        std::vector<float> scales;    // [rank]
        float single_scale = 0.0f;
        bool uniform_scale = true;
    };
    struct FullMoe {
        std::string name;
        int32_t in_dim = 0;
        int32_t out_dim = 0;
        int32_t rank = 0;
        int32_t n_expert = 0;
        std::vector<uint16_t> a;      // [n_expert, rank, in_dim]
        std::vector<uint16_t> b_t;    // [n_expert, rank, out_dim]
        std::vector<float> scales;    // [rank]
    };

    std::vector<Full2D> full_2d;
    std::vector<FullMoe> full_moe;
    HostEmbdLora host_embd;
    int32_t max_r = 0;

    for (const auto& kv : grouped) {
        const std::string& base = kv.first;
        const auto& pairs = kv.second;
        const int nd = pairs[0].a->n_dims;
        if (nd != 2 && nd != 3) {
            err = "LoRA '" + base + "': expected 2D or 3D tensors, got " + std::to_string(nd) + "D";
            return false;
        }
        for (const auto& p : pairs) {
            if (p.a->n_dims != nd || p.b->n_dims != nd) {
                err = "LoRA '" + base + "': mismatched tensor dimensionality across adapters";
                return false;
            }
        }

        if (nd == 2) {
            const bool is_embd = is_token_embd_name(base);
            int64_t in_dim = 0, out_dim = 0, total_rank = 0;
            struct DimSpec {
                int64_t r = 0;
                bool a_is_vr = false;
                bool b_is_nr = false;
            };
            std::vector<DimSpec> dspecs;
            dspecs.reserve(pairs.size());

            for (size_t idx = 0; idx < pairs.size(); ++idx) {
                const auto& p = pairs[idx];
                const int64_t a0 = p.a->ne[0], a1 = p.a->ne[1];
                const int64_t b0 = p.b->ne[0], b1 = p.b->ne[1];
                DimSpec ds{};
                int64_t cur_in = 0, cur_out = 0;
                if (is_embd) {
                    const int64_t amin = (std::min)(a0, a1);
                    if (a0 == b0 && a0 == amin) {
                        ds.r = a0; cur_in = a1; cur_out = b1; ds.a_is_vr = true; ds.b_is_nr = true;
                    } else if (a0 == b1 && a0 == amin) {
                        ds.r = a0; cur_in = a1; cur_out = b0; ds.a_is_vr = true; ds.b_is_nr = false;
                    } else if (a1 == b0 && a1 == amin) {
                        ds.r = a1; cur_in = a0; cur_out = b1; ds.a_is_vr = false; ds.b_is_nr = true;
                    } else if (a1 == b1 && a1 == amin) {
                        ds.r = a1; cur_in = a0; cur_out = b0; ds.a_is_vr = false; ds.b_is_nr = false;
                    } else {
                        err = "LoRA '" + base + "': incompatible token_embd lora_a/lora_b shapes";
                        return false;
                    }
                } else {
                    if (a1 != b0 || a0 <= 0 || a1 <= 0 || b1 <= 0) {
                        err = "LoRA '" + base + "': rank mismatch lora_a=[" + std::to_string(a0) + "," +
                              std::to_string(a1) + "] lora_b=[" + std::to_string(b0) + "," + std::to_string(b1) + "]";
                        return false;
                    }
                    ds.r = a1;
                    cur_in = a0;
                    cur_out = b1;
                }
                if (ds.r <= 0 || cur_in <= 0 || cur_out <= 0) {
                    err = "LoRA '" + base + "': zero dimension";
                    return false;
                }
                if (idx == 0) {
                    in_dim = cur_in;
                    out_dim = cur_out;
                } else if (cur_in != in_dim || cur_out != out_dim) {
                    err = "LoRA '" + base + "': dimension mismatch across stacked adapters";
                    return false;
                }
                total_rank += ds.r;
                dspecs.push_back(ds);
            }

            if (total_rank > INT32_MAX || in_dim > INT32_MAX || out_dim > INT32_MAX) {
                err = "LoRA '" + base + "': dimensions exceed int32";
                return false;
            }

            // Fold tensor name + dims into digest.
            fnv_mix_bytes(h, base.data(), base.size());
            fnv_mix_pod(h, in_dim);
            fnv_mix_pod(h, out_dim);
            fnv_mix_pod(h, total_rank);

            if (is_embd) {
                if (in_dim != m.vocab || out_dim != N) {
                    err = "LoRA '" + base + "': token_embd dims [" + std::to_string(in_dim) + "," +
                          std::to_string(out_dim) + "] do not match model [" + std::to_string(m.vocab) + "," +
                          std::to_string(N) + "]";
                    return false;
                }
                host_embd.vocab = static_cast<int32_t>(in_dim);
                host_embd.n_embd = static_cast<int32_t>(out_dim);
                host_embd.rank = static_cast<int32_t>(total_rank);
                host_embd.a.resize(static_cast<size_t>(in_dim) * static_cast<size_t>(total_rank));
                host_embd.b_t.resize(static_cast<size_t>(total_rank) * static_cast<size_t>(out_dim));
                host_embd.scales.resize(static_cast<size_t>(total_rank));

                int64_t r_off = 0;
                for (size_t idx = 0; idx < pairs.size(); ++idx) {
                    const auto& p = pairs[idx];
                    const auto& ds = dspecs[idx];
                    const float eff_scale = p.user_scale * (p.alpha != 0.0f ? (p.alpha / static_cast<float>(ds.r)) : 1.0f);
                    for (int64_t k = 0; k < ds.r; ++k) host_embd.scales[static_cast<size_t>(r_off + k)] = eff_scale;
                    for (int64_t v = 0; v < in_dim; ++v) {
                        for (int64_t k = 0; k < ds.r; ++k) {
                            const size_t src_i = ds.a_is_vr
                                ? static_cast<size_t>(v * ds.r + k)
                                : static_cast<size_t>(k * in_dim + v);
                            host_embd.a[static_cast<size_t>(v * total_rank + r_off + k)] =
                                read_elem_as_f16(p.a->data, p.a->type, src_i);
                        }
                    }
                    for (int64_t k = 0; k < ds.r; ++k) {
                        for (int64_t o = 0; o < out_dim; ++o) {
                            const size_t src_i = ds.b_is_nr
                                ? static_cast<size_t>(o * ds.r + k)
                                : static_cast<size_t>(k * out_dim + o);
                            host_embd.b_t[static_cast<size_t>((r_off + k) * out_dim + o)] =
                                read_elem_as_f16(p.b->data, p.b->type, src_i);
                        }
                    }
                    r_off += ds.r;
                }
                max_r = (std::max)(max_r, host_embd.rank);
            } else {
                Full2D f2;
                f2.name = base;
                f2.in_dim = static_cast<int32_t>(in_dim);
                f2.out_dim = static_cast<int32_t>(out_dim);
                f2.rank = static_cast<int32_t>(total_rank);
                f2.a.resize(static_cast<size_t>(total_rank) * static_cast<size_t>(in_dim));
                f2.b_t.resize(static_cast<size_t>(total_rank) * static_cast<size_t>(out_dim));
                f2.scales.resize(static_cast<size_t>(total_rank));

                int64_t r_off = 0;
                for (size_t idx = 0; idx < pairs.size(); ++idx) {
                    const auto& p = pairs[idx];
                    const auto& ds = dspecs[idx];
                    const float eff_scale = p.user_scale * (p.alpha != 0.0f ? (p.alpha / static_cast<float>(ds.r)) : 1.0f);
                    for (int64_t k = 0; k < ds.r; ++k) f2.scales[static_cast<size_t>(r_off + k)] = eff_scale;
                    for (int64_t k = 0; k < ds.r; ++k) {
                        for (int64_t i = 0; i < in_dim; ++i) {
                            f2.a[static_cast<size_t>((r_off + k) * in_dim + i)] =
                                read_elem_as_f16(p.a->data, p.a->type, static_cast<size_t>(k * in_dim + i));
                        }
                    }
                    for (int64_t o = 0; o < out_dim; ++o) {
                        for (int64_t k = 0; k < ds.r; ++k) {
                            f2.b_t[static_cast<size_t>((r_off + k) * out_dim + o)] =
                                read_elem_as_f16(p.b->data, p.b->type, static_cast<size_t>(o * ds.r + k));
                        }
                    }
                    r_off += ds.r;
                }
                f2.single_scale = f2.scales[0];
                f2.uniform_scale = true;
                for (float sv : f2.scales) {
                    if (sv != f2.single_scale) {
                        f2.uniform_scale = false;
                        break;
                    }
                }
                max_r = (std::max)(max_r, f2.rank);
                full_2d.push_back(std::move(f2));
            }
        } else {
            // 3D MoE tensor: lora_a [in_dim, r, n_expert], lora_b [r, out_dim, n_expert].
            int64_t in_dim = 0, out_dim = 0, n_exp = 0, total_rank = 0;
            for (size_t idx = 0; idx < pairs.size(); ++idx) {
                const auto& p = pairs[idx];
                const int64_t a0 = p.a->ne[0], a1 = p.a->ne[1], a2 = p.a->ne[2];
                const int64_t b0 = p.b->ne[0], b1 = p.b->ne[1], b2 = p.b->ne[2];
                if (a1 != b0 || a2 != b2 || a0 <= 0 || a1 <= 0 || b1 <= 0 || a2 <= 0) {
                    err = "LoRA '" + base + "': 3D MoE shape mismatch lora_a=[" + std::to_string(a0) + "," +
                          std::to_string(a1) + "," + std::to_string(a2) + "] lora_b=[" + std::to_string(b0) + "," +
                          std::to_string(b1) + "," + std::to_string(b2) + "]";
                    return false;
                }
                if (idx == 0) {
                    in_dim = a0; out_dim = b1; n_exp = a2;
                } else if (a0 != in_dim || b1 != out_dim || a2 != n_exp) {
                    err = "LoRA '" + base + "': 3D MoE dimension mismatch across stacked adapters";
                    return false;
                }
                total_rank += a1;
            }
            if (n_exp != NEXP) {
                err = "LoRA '" + base + "': 3D MoE n_expert=" + std::to_string(n_exp) +
                      " does not match model NEXP=" + std::to_string(NEXP);
                return false;
            }
            if (total_rank > INT32_MAX || in_dim > INT32_MAX || out_dim > INT32_MAX || n_exp > INT32_MAX) {
                err = "LoRA '" + base + "': 3D MoE dimensions exceed int32";
                return false;
            }

            fnv_mix_bytes(h, base.data(), base.size());
            fnv_mix_pod(h, in_dim);
            fnv_mix_pod(h, out_dim);
            fnv_mix_pod(h, total_rank);
            fnv_mix_pod(h, n_exp);

            FullMoe fm;
            fm.name = base;
            fm.in_dim = static_cast<int32_t>(in_dim);
            fm.out_dim = static_cast<int32_t>(out_dim);
            fm.rank = static_cast<int32_t>(total_rank);
            fm.n_expert = static_cast<int32_t>(n_exp);
            fm.a.resize(static_cast<size_t>(n_exp) * static_cast<size_t>(total_rank) * static_cast<size_t>(in_dim));
            fm.b_t.resize(static_cast<size_t>(n_exp) * static_cast<size_t>(total_rank) * static_cast<size_t>(out_dim));
            fm.scales.resize(static_cast<size_t>(total_rank));

            int64_t r_off = 0;
            for (const auto& p : pairs) {
                const int64_t r_m = p.a->ne[1];
                const float eff_scale = p.user_scale * (p.alpha != 0.0f ? (p.alpha / static_cast<float>(r_m)) : 1.0f);
                for (int64_t k = 0; k < r_m; ++k) fm.scales[static_cast<size_t>(r_off + k)] = eff_scale;
                for (int64_t e = 0; e < n_exp; ++e) {
                    const size_t a_src_e = static_cast<size_t>(e) * static_cast<size_t>(r_m) * static_cast<size_t>(in_dim);
                    const size_t a_dst_e = static_cast<size_t>(e) * static_cast<size_t>(total_rank) * static_cast<size_t>(in_dim);
                    for (int64_t k = 0; k < r_m; ++k) {
                        for (int64_t i = 0; i < in_dim; ++i) {
                            fm.a[a_dst_e + static_cast<size_t>((r_off + k) * in_dim + i)] =
                                read_elem_as_f16(p.a->data, p.a->type, a_src_e + static_cast<size_t>(k * in_dim + i));
                        }
                    }
                    const size_t b_src_e = static_cast<size_t>(e) * static_cast<size_t>(out_dim) * static_cast<size_t>(r_m);
                    const size_t b_dst_e = static_cast<size_t>(e) * static_cast<size_t>(total_rank) * static_cast<size_t>(out_dim);
                    for (int64_t o = 0; o < out_dim; ++o) {
                        for (int64_t k = 0; k < r_m; ++k) {
                            fm.b_t[b_dst_e + static_cast<size_t>((r_off + k) * out_dim + o)] =
                                read_elem_as_f16(p.b->data, p.b->type, b_src_e + static_cast<size_t>(o * r_m + k));
                        }
                    }
                }
                r_off += r_m;
            }
            max_r = (std::max)(max_r, fm.rank);
            full_moe.push_back(std::move(fm));
        }
    }

    // 3. Shard per card c, pack into ONE contiguous device arena per card, and bind LoraLayer views.
    int prev_dev = -1;
    const bool had_dev = (cudaGetDevice(&prev_dev) == cudaSuccess);

    std::vector<CardLora> new_cards(static_cast<size_t>(NCARD));
    size_t bound_dense = 0;
    size_t bound_moe = 0;
    bool any_output = false;

    auto cleanup_new = [&] {
        for (auto& cl : new_cards) {
            if (cl.d_arena != nullptr) {
                if (cl.dev >= 0) (void) cudaSetDevice(cl.dev);
                (void) cudaFree(cl.d_arena);
                cl.d_arena = nullptr;
            }
        }
        if (had_dev && prev_dev >= 0) (void) cudaSetDevice(prev_dev);
    };

    // Check if PLX P2P broadcast is available for replicated LoRA slabs (cuts host->GPU LoRA upload 4x -> 1x).
    bool lora_p2p = false;
    bool lora_2x2_pix = false;
    int lora_pix[4] = {-1, -1, -1, -1};
    int lora_pxb[4] = {-1, -1, -1, -1};
#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
    if (NCARD >= 2 && env_int("FNX_P2P_LOAD", 1) != 0) {
        std::vector<int> devs;
        for (int c = 0; c < NCARD; ++c) devs.push_back(m.cards[static_cast<size_t>(c)].dev);
        std::string pwhy;
        if (slender::kernels::slender_cuda_peer_enable_and_probe(devs, pwhy)) {
            lora_p2p = true;
            if (NCARD == 4) {
                lora_2x2_pix = slender::kernels::slender_cuda_peer_detect_2x2_pix(devs, lora_pix, lora_pxb);
            }
        }
    }
#endif
    size_t shared_rep_bytes = 0;

    for (int c = 0; c < NCARD; ++c) {
        const CardW& cw = m.cards[static_cast<size_t>(c)];
        const CardIndexMap im = build_card_indices(cw);
        CardLora& cl = new_cards[static_cast<size_t>(c)];
        cl.dev = cw.dev;
        cl.layers.assign(static_cast<size_t>(NL), slender::core::LoraLayer{});
        cl.layer_active.assign(static_cast<size_t>(NL), 0u);

        struct Staged2D {
            int layer = -1;
            std::string key;
            ShardKind kind = ShardKind::Replicated;
            int32_t in_dim = 0;
            int32_t out_dim = 0;
            int32_t rank = 0;
            float single_scale = 0.0f;
            bool uniform_scale = true;
            std::vector<uint16_t> a;
            std::vector<uint16_t> b_t;
            std::vector<float> scales;
            size_t off_a = 0, off_bt = 0, off_s = 0;
        };
        struct StagedMoe {
            int layer = -1;
            std::string key;
            ShardKind kind = ShardKind::ColParallel;
            int32_t in_dim = 0;
            int32_t out_dim = 0;
            int32_t rank = 0;
            int32_t n_expert = 0;
            std::vector<uint16_t> a;
            std::vector<uint16_t> b_t;
            std::vector<float> scales;
            size_t off_a = 0, off_bt = 0, off_s = 0;
        };

        std::vector<Staged2D> s2d;
        std::vector<StagedMoe> smoe;

        for (const auto& f2 : full_2d) {
            int l = -1;
            std::string key;
            const ShardSpec sp = classify_2d(f2.name, im, l, key);
            if (!sp.recognized) {
                if (c == 0) {
                    std::fprintf(stderr, "slenderengine: LoRA: skipping unrecognized 2D tensor '%s'\n", f2.name.c_str());
                }
                continue;
            }
            Staged2D st;
            st.layer = l;
            st.key = key;
            st.kind = sp.kind;
            st.rank = f2.rank;
            st.single_scale = f2.single_scale;
            st.uniform_scale = f2.uniform_scale;
            st.scales = f2.scales;

            if (sp.kind == ShardKind::Replicated) {
                st.in_dim = f2.in_dim;
                st.out_dim = f2.out_dim;
                if (!lora_p2p || c == 0) {
                    st.a = f2.a;
                    st.b_t = f2.b_t;
                }
            } else if (sp.kind == ShardKind::ColParallel) {
                const std::vector<int>& rows = *sp.indices;
                for (int idx : rows) {
                    if (idx < 0 || idx >= f2.out_dim) {
                        cleanup_new();
                        err = "LoRA '" + f2.name + "': col-parallel row index " + std::to_string(idx) +
                              " out of range [0, " + std::to_string(f2.out_dim) + ")";
                        return false;
                    }
                }
                st.in_dim = f2.in_dim;
                st.out_dim = static_cast<int32_t>(rows.size());
                if (!lora_p2p || c == 0) st.a = f2.a;
                st.b_t.resize(static_cast<size_t>(st.rank) * static_cast<size_t>(st.out_dim));
                for (int k = 0; k < st.rank; ++k) {
                    const uint16_t* src_row = f2.b_t.data() + static_cast<size_t>(k) * static_cast<size_t>(f2.out_dim);
                    uint16_t* dst_row = st.b_t.data() + static_cast<size_t>(k) * static_cast<size_t>(st.out_dim);
                    for (size_t o = 0; o < rows.size(); ++o) {
                        dst_row[o] = src_row[static_cast<size_t>(rows[o])];
                    }
                }
            } else {
                // RowParallel: shard A along in_dim, replicate B_T in full.
                const std::vector<int>& cols = *sp.indices;
                for (int idx : cols) {
                    if (idx < 0 || idx >= f2.in_dim) {
                        cleanup_new();
                        err = "LoRA '" + f2.name + "': row-parallel col index " + std::to_string(idx) +
                              " out of range [0, " + std::to_string(f2.in_dim) + ")";
                        return false;
                    }
                }
                st.in_dim = static_cast<int32_t>(cols.size());
                st.out_dim = f2.out_dim;
                st.a.resize(static_cast<size_t>(st.rank) * static_cast<size_t>(st.in_dim));
                for (int k = 0; k < st.rank; ++k) {
                    const uint16_t* src_row = f2.a.data() + static_cast<size_t>(k) * static_cast<size_t>(f2.in_dim);
                    uint16_t* dst_row = st.a.data() + static_cast<size_t>(k) * static_cast<size_t>(st.in_dim);
                    for (size_t i = 0; i < cols.size(); ++i) {
                        dst_row[i] = src_row[static_cast<size_t>(cols[i])];
                    }
                }
                if (!lora_p2p || c == 0) st.b_t = f2.b_t;
            }
            if (l < 0 && key == "output") any_output = true;
            s2d.push_back(std::move(st));
        }

        for (const auto& fm : full_moe) {
            int l = -1;
            std::string key;
            const ShardSpec sp = classify_moe(fm.name, im, l, key);
            if (!sp.recognized) {
                if (c == 0) {
                    std::fprintf(stderr, "slenderengine: LoRA: skipping unrecognized 3D MoE tensor '%s'\n", fm.name.c_str());
                }
                continue;
            }
            StagedMoe st;
            st.layer = l;
            st.key = key;
            st.kind = sp.kind;
            st.rank = fm.rank;
            st.n_expert = fm.n_expert;
            st.scales = fm.scales;

            if (sp.kind == ShardKind::ColParallel) {
                const std::vector<int>& rows = *sp.indices;
                for (int idx : rows) {
                    if (idx < 0 || idx >= fm.out_dim) {
                        cleanup_new();
                        err = "LoRA '" + fm.name + "': 3D MoE col-parallel row index " + std::to_string(idx) +
                              " out of range [0, " + std::to_string(fm.out_dim) + ")";
                        return false;
                    }
                }
                st.in_dim = fm.in_dim;
                st.out_dim = static_cast<int32_t>(rows.size());
                if (!lora_p2p || c == 0) st.a = fm.a;
                st.b_t.resize(static_cast<size_t>(st.n_expert) * static_cast<size_t>(st.rank) * static_cast<size_t>(st.out_dim));
                for (int e = 0; e < st.n_expert; ++e) {
                    for (int k = 0; k < st.rank; ++k) {
                        const uint16_t* src = fm.b_t.data() +
                            (static_cast<size_t>(e) * static_cast<size_t>(st.rank) + static_cast<size_t>(k)) * static_cast<size_t>(fm.out_dim);
                        uint16_t* dst = st.b_t.data() +
                            (static_cast<size_t>(e) * static_cast<size_t>(st.rank) + static_cast<size_t>(k)) * static_cast<size_t>(st.out_dim);
                        for (size_t o = 0; o < rows.size(); ++o) {
                            dst[o] = src[static_cast<size_t>(rows[o])];
                        }
                    }
                }
            } else {
                // RowParallel (ffn_down_exps): shard A along in_dim [ff0, ff1), replicate B_T [NE, r, N].
                const std::vector<int>& cols = *sp.indices;
                for (int idx : cols) {
                    if (idx < 0 || idx >= fm.in_dim) {
                        cleanup_new();
                        err = "LoRA '" + fm.name + "': 3D MoE row-parallel col index " + std::to_string(idx) +
                              " out of range [0, " + std::to_string(fm.in_dim) + ")";
                        return false;
                    }
                }
                st.in_dim = static_cast<int32_t>(cols.size());
                st.out_dim = fm.out_dim;
                st.a.resize(static_cast<size_t>(st.n_expert) * static_cast<size_t>(st.rank) * static_cast<size_t>(st.in_dim));
                for (int e = 0; e < st.n_expert; ++e) {
                    for (int k = 0; k < st.rank; ++k) {
                        const uint16_t* src = fm.a.data() +
                            (static_cast<size_t>(e) * static_cast<size_t>(st.rank) + static_cast<size_t>(k)) * static_cast<size_t>(fm.in_dim);
                        uint16_t* dst = st.a.data() +
                            (static_cast<size_t>(e) * static_cast<size_t>(st.rank) + static_cast<size_t>(k)) * static_cast<size_t>(st.in_dim);
                        for (size_t i = 0; i < cols.size(); ++i) {
                            dst[i] = src[static_cast<size_t>(cols[i])];
                        }
                    }
                }
                if (!lora_p2p || c == 0) st.b_t = fm.b_t;
            }
            smoe.push_back(std::move(st));
        }

        if (c == 0) {
            bound_dense = s2d.size();
            bound_moe = smoe.size();
        }

        // Partition arena into [0, rep_bytes) identical replicated slabs across all cards,
        // followed by [rep_bytes, total_bytes) card-specific sharded slabs.
        size_t total_bytes = 0;
        for (auto& st : s2d) {
            if (st.kind == ShardKind::Replicated || st.kind == ShardKind::ColParallel) {
                st.off_a = total_bytes;
                total_bytes = align256(total_bytes + static_cast<size_t>(st.rank) * static_cast<size_t>(st.in_dim) * sizeof(uint16_t));
            }
            if (st.kind == ShardKind::Replicated || st.kind == ShardKind::RowParallel) {
                st.off_bt = total_bytes;
                total_bytes = align256(total_bytes + static_cast<size_t>(st.rank) * static_cast<size_t>(st.out_dim) * sizeof(uint16_t));
            }
            st.off_s = total_bytes;
            total_bytes = align256(total_bytes + st.scales.size() * sizeof(float));
        }
        for (auto& st : smoe) {
            if (st.kind == ShardKind::ColParallel) {
                st.off_a = total_bytes;
                total_bytes = align256(total_bytes + static_cast<size_t>(st.n_expert) * static_cast<size_t>(st.rank) * static_cast<size_t>(st.in_dim) * sizeof(uint16_t));
            } else {
                st.off_bt = total_bytes;
                total_bytes = align256(total_bytes + static_cast<size_t>(st.n_expert) * static_cast<size_t>(st.rank) * static_cast<size_t>(st.out_dim) * sizeof(uint16_t));
            }
            st.off_s = total_bytes;
            total_bytes = align256(total_bytes + st.scales.size() * sizeof(float));
        }
        const size_t rep_bytes = total_bytes;
        if (c == 0) shared_rep_bytes = rep_bytes;
        else if (rep_bytes != shared_rep_bytes) lora_p2p = false;

        for (auto& st : s2d) {
            if (st.kind == ShardKind::RowParallel) {
                st.off_a = total_bytes;
                total_bytes = align256(total_bytes + st.a.size() * sizeof(uint16_t));
            } else if (st.kind == ShardKind::ColParallel) {
                st.off_bt = total_bytes;
                total_bytes = align256(total_bytes + st.b_t.size() * sizeof(uint16_t));
            }
        }
        for (auto& st : smoe) {
            if (st.kind == ShardKind::RowParallel) {
                st.off_a = total_bytes;
                total_bytes = align256(total_bytes + st.a.size() * sizeof(uint16_t));
            } else {
                st.off_bt = total_bytes;
                total_bytes = align256(total_bytes + st.b_t.size() * sizeof(uint16_t));
            }
        }

        if (total_bytes > 0) {
            const cudaError_t e_dev = cudaSetDevice(cw.dev);
            if (e_dev != cudaSuccess) {
                cleanup_new();
                err = std::string("LoRA: cudaSetDevice(") + std::to_string(cw.dev) + ") failed: " + cudaGetErrorString(e_dev);
                return false;
            }
            void* arena = nullptr;
            const cudaError_t e_alloc = cudaMalloc(&arena, total_bytes);
            if (e_alloc != cudaSuccess) {
                cleanup_new();
                err = std::string("LoRA: card ") + std::to_string(c) + " cudaMalloc(" + std::to_string(total_bytes) +
                      " B) failed: " + cudaGetErrorString(e_alloc);
                return false;
            }
            const bool skip_rep_h2d = (lora_p2p && c > 0 && rep_bytes > 0);
            const size_t h2d_off = skip_rep_h2d ? rep_bytes : 0;
            const size_t h2d_bytes = total_bytes - h2d_off;
            if (h2d_bytes > 0) {
                std::vector<uint8_t> stage(h2d_bytes, 0u);
                auto put_piece = [&](size_t off, const void* src, size_t nbytes) {
                    if (nbytes == 0 || off < h2d_off) return;
                    std::memcpy(stage.data() + (off - h2d_off), src, nbytes);
                };
                for (const auto& st : s2d) {
                    if (!st.a.empty()) put_piece(st.off_a, st.a.data(), st.a.size() * sizeof(uint16_t));
                    if (!st.b_t.empty()) put_piece(st.off_bt, st.b_t.data(), st.b_t.size() * sizeof(uint16_t));
                    put_piece(st.off_s, st.scales.data(), st.scales.size() * sizeof(float));
                }
                for (const auto& st : smoe) {
                    if (!st.a.empty()) put_piece(st.off_a, st.a.data(), st.a.size() * sizeof(uint16_t));
                    if (!st.b_t.empty()) put_piece(st.off_bt, st.b_t.data(), st.b_t.size() * sizeof(uint16_t));
                    put_piece(st.off_s, st.scales.data(), st.scales.size() * sizeof(float));
                }
                const cudaError_t e_copy = cudaMemcpy(static_cast<uint8_t*>(arena) + h2d_off, stage.data(), h2d_bytes, cudaMemcpyHostToDevice);
                if (e_copy != cudaSuccess) {
                    (void) cudaFree(arena);
                    cleanup_new();
                    err = std::string("LoRA: card ") + std::to_string(c) + " cudaMemcpy failed: " + cudaGetErrorString(e_copy);
                    return false;
                }
            }
            cl.d_arena = arena;
            cl.vram_bytes = total_bytes;

            const auto* base_dev = static_cast<const uint8_t*>(cl.d_arena);
            for (const auto& st : s2d) {
                slender::core::LoraTensor lt;
                lt.in_dim = st.in_dim;
                lt.out_dim = st.out_dim;
                lt.rank = st.rank;
                lt.d_a = base_dev + st.off_a;
                lt.d_b_t = base_dev + st.off_bt;
                lt.d_scales = reinterpret_cast<const float*>(base_dev + st.off_s);
                lt.single_scale = st.single_scale;
                lt.uniform_scale = st.uniform_scale;
                cl.dense_storage.push_back(lt);
                bind_card_2d(cl, st.layer, st.key, &cl.dense_storage.back());
            }
            for (const auto& st : smoe) {
                slender::core::LoraMoeTensor mt;
                mt.in_dim = st.in_dim;
                mt.out_dim = st.out_dim;
                mt.rank = st.rank;
                mt.n_expert = st.n_expert;
                mt.d_a = base_dev + st.off_a;
                mt.d_b_t = base_dev + st.off_bt;
                mt.d_scales = reinterpret_cast<const float*>(base_dev + st.off_s);
                cl.moe_storage.push_back(mt);
                bind_card_moe(cl, st.layer, st.key, &cl.moe_storage.back());
            }
        }
    }

    // Broadcast replicated LoRA prefix [0, shared_rep_bytes) via PLX 2-hop P2P tree.
    if (lora_p2p && shared_rep_bytes > 0 && NCARD >= 2 && new_cards[0].d_arena != nullptr) {
        cudaError_t pe = cudaSuccess;
        if (NCARD == 4) {
            const int p1 = lora_2x2_pix ? lora_pix[0] : 1;
            const int q0 = lora_2x2_pix ? lora_pxb[0] : 2;
            const int q1 = lora_2x2_pix ? lora_pix[q0] : 3;
            cudaStream_t st0 = nullptr, stq0 = nullptr;
            cudaEvent_t ev02 = nullptr;
            (void) cudaSetDevice(new_cards[0].dev);
            pe = cudaStreamCreateWithFlags(&st0, cudaStreamNonBlocking);
            if (pe == cudaSuccess) pe = cudaEventCreateWithFlags(&ev02, cudaEventDisableTiming);
            if (pe == cudaSuccess) {
                (void) cudaSetDevice(new_cards[static_cast<size_t>(q0)].dev);
                pe = cudaStreamCreateWithFlags(&stq0, cudaStreamNonBlocking);
            }
            if (pe == cudaSuccess) {
                (void) cudaSetDevice(new_cards[0].dev);
                pe = cudaMemcpyPeerAsync(new_cards[static_cast<size_t>(q0)].d_arena, new_cards[static_cast<size_t>(q0)].dev,
                                         new_cards[0].d_arena, new_cards[0].dev, shared_rep_bytes, st0);
            }
            if (pe == cudaSuccess) pe = cudaEventRecord(ev02, st0);
            if (pe == cudaSuccess) {
                pe = cudaMemcpyPeerAsync(new_cards[static_cast<size_t>(p1)].d_arena, new_cards[static_cast<size_t>(p1)].dev,
                                         new_cards[0].d_arena, new_cards[0].dev, shared_rep_bytes, st0);
            }
            if (pe == cudaSuccess) {
                (void) cudaSetDevice(new_cards[static_cast<size_t>(q0)].dev);
                pe = cudaStreamWaitEvent(stq0, ev02, 0);
            }
            if (pe == cudaSuccess) {
                pe = cudaMemcpyPeerAsync(new_cards[static_cast<size_t>(q1)].d_arena, new_cards[static_cast<size_t>(q1)].dev,
                                         new_cards[static_cast<size_t>(q0)].d_arena, new_cards[static_cast<size_t>(q0)].dev,
                                         shared_rep_bytes, stq0);
            }
            if (pe == cudaSuccess) {
                (void) cudaSetDevice(new_cards[0].dev);
                pe = cudaStreamSynchronize(st0);
            }
            if (pe == cudaSuccess) {
                (void) cudaSetDevice(new_cards[static_cast<size_t>(q0)].dev);
                pe = cudaStreamSynchronize(stq0);
            }
            if (stq0) { (void) cudaSetDevice(new_cards[static_cast<size_t>(q0)].dev); (void) cudaStreamDestroy(stq0); }
            (void) cudaSetDevice(new_cards[0].dev);
            if (ev02) (void) cudaEventDestroy(ev02);
            if (st0) (void) cudaStreamDestroy(st0);
        } else {
            cudaStream_t st0 = nullptr;
            (void) cudaSetDevice(new_cards[0].dev);
            pe = cudaStreamCreateWithFlags(&st0, cudaStreamNonBlocking);
            for (int c = 1; c < NCARD && pe == cudaSuccess; ++c) {
                pe = cudaMemcpyPeerAsync(new_cards[static_cast<size_t>(c)].d_arena, new_cards[static_cast<size_t>(c)].dev,
                                         new_cards[0].d_arena, new_cards[0].dev, shared_rep_bytes, st0);
            }
            if (pe == cudaSuccess) pe = cudaStreamSynchronize(st0);
            if (st0) (void) cudaStreamDestroy(st0);
        }
        if (pe != cudaSuccess) {
            cleanup_new();
            err = std::string("LoRA: PLX P2P broadcast failed: ") + cudaGetErrorString(pe);
            return false;
        }
    }

    if (had_dev && prev_dev >= 0) (void) cudaSetDevice(prev_dev);

    cards_ = std::move(new_cards);
    embd_ = std::move(host_embd);
    max_rank_ = max_r;
    digest_ = h;
    n_files_ = static_cast<int>(specs.size());
    n_dense_ = bound_dense;
    n_moe_ = bound_moe;
    has_output_ = any_output;
    return true;
}

}  // namespace fnx
