// src/core/lora.cpp - canonical llama.cpp GGUF LoRA adapter loader (2D dense + 3D MoE).
#include "slender/core/lora.hpp"

#include "slender/artifact/gguf_reader.hpp"
#include "slender/core/weights.hpp"
#include "slender/kernels/bf16_bits.hpp"
#include "slender/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <sys/types.h>
#include <sys/stat.h>

namespace slender::core {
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

bool is_token_embd_name(const std::string& base) noexcept {
    return base == "token_embd.weight" || base == "token_embd";
}

bool is_output_name(const std::string& base) noexcept {
    return base == "output.weight" || base == "output";
}

bool supported_lora_dtype(uint32_t t) noexcept {
    return t == 0u || t == 1u || t == 30u;   // F32, F16, BF16
}

inline uint16_t read_elem_as_f16(const uint8_t* base, uint32_t dtype, size_t idx) noexcept {
    if (dtype == 1u) {
        uint16_t v = 0;
        std::memcpy(&v, base + idx * 2u, 2u);
        return v;
    }
    if (dtype == 30u) {
        uint16_t v = 0;
        std::memcpy(&v, base + idx * 2u, 2u);
        return slender::kernels::f16_from_f32(slender::kernels::f32_from_bf16(v));
    }
    float f = 0.0f;
    std::memcpy(&f, base + idx * 4u, 4u);
    return slender::kernels::f16_from_f32(f);
}

inline float read_scalar_f32(const uint8_t* base, uint32_t dtype) noexcept {
    if (dtype == 0u) {
        float f = 0.0f;
        std::memcpy(&f, base, 4u);
        return f;
    }
    if (dtype == 1u) {
        uint16_t v = 0;
        std::memcpy(&v, base, 2u);
        return slender::kernels::f32_from_f16(v);
    }
    uint16_t v = 0;
    std::memcpy(&v, base, 2u);
    return slender::kernels::f32_from_bf16(v);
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

struct AdapterPair {
    const slender::GgufFile* file = nullptr;
    const slender::TensorInfo* a = nullptr;
    const slender::TensorInfo* b = nullptr;
    float alpha = 0.0f;
    float user_scale = 1.0f;
};

struct LoadedFile {
    std::unique_ptr<slender::GgufFile> gguf;
    float alpha = 0.0f;
    float user_scale = 1.0f;
};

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

std::string strip_weight_suffix(const std::string& s) {
    if (ends_with(s, ".weight")) return s.substr(0, s.size() - 7);
    return s;
}

void bind_layer_2d(LoraLayer& L, const std::string& suffix, const LoraTensor* ptr) {
    const std::string k = strip_weight_suffix(suffix);
    if (k == "attn_qkv") L.attn_qkv = ptr;
    else if (k == "attn_gate") L.attn_gate = ptr;
    else if (k == "ssm_alpha") L.ssm_alpha = ptr;
    else if (k == "ssm_beta") L.ssm_beta = ptr;
    else if (k == "ssm_out") L.ssm_out = ptr;
    else if (k == "attn_q") L.attn_q = ptr;
    else if (k == "attn_k") L.attn_k = ptr;
    else if (k == "attn_v") L.attn_v = ptr;
    else if (k == "attn_output") L.attn_output = ptr;
    else if (k == "indexer.k_proj") L.idx_k = ptr;
    else if (k == "indexer.q_proj") L.idx_q = ptr;
    else if (k == "ffn_gate_inp") L.router = ptr;
    else if (k == "ffn_gate_inp_shexp") L.shexp_gate_inp = ptr;
    else if (k == "hc_attn_down") L.hc_attn_down = ptr;
    else if (k == "hc_attn_up") L.hc_attn_up = ptr;
    else if (k == "hc_attn_inject") L.hc_attn_inject = ptr;
    else if (k == "hc_ffn_down") L.hc_ffn_down = ptr;
    else if (k == "hc_ffn_up") L.hc_ffn_up = ptr;
    else if (k == "hc_ffn_inject") L.hc_ffn_inject = ptr;
    else if (k == "ffn_gate_shexp") L.shexp.gate = ptr;
    else if (k == "ffn_up_shexp") L.shexp.up = ptr;
    else if (k == "ffn_down_shexp") L.shexp.down = ptr;
    else if (k == "ffn_gate") L.ffn_gate = ptr;
    else if (k == "ffn_up") L.ffn_up = ptr;
    else if (k == "ffn_down") L.ffn_down = ptr;
}

void bind_layer_moe(LoraLayer& L, const std::string& suffix, const LoraMoeTensor* ptr) {
    const std::string k = strip_weight_suffix(suffix);
    if (k == "ffn_gate_exps") L.moe.gate = ptr;
    else if (k == "ffn_up_exps") L.moe.up = ptr;
    else if (k == "ffn_down_exps") L.moe.down = ptr;
}

}  // namespace

LoraSet::~LoraSet() {
    clear();
}

LoraSet::LoraSet(LoraSet&& o) noexcept
    : d_arena_(o.d_arena_),
      device_(o.device_),
      vram_bytes_(o.vram_bytes_),
      max_rank_(o.max_rank_),
      digest_(o.digest_),
      n_files_(o.n_files_),
      tensors_(std::move(o.tensors_)),
      moe_tensors_(std::move(o.moe_tensors_)),
      host_moe_f16_(std::move(o.host_moe_f16_)),
      host_moe_scales_(std::move(o.host_moe_scales_)),
      layers_(std::move(o.layers_)),
      layer_active_(std::move(o.layer_active_)),
      token_embd_(o.token_embd_),
      output_weight_(o.output_weight_) {
    o.d_arena_ = nullptr;
    o.device_ = -1;
    o.vram_bytes_ = 0;
    o.max_rank_ = 0;
    o.digest_ = 0;
    o.n_files_ = 0;
    o.token_embd_ = nullptr;
    o.output_weight_ = nullptr;
}

LoraSet& LoraSet::operator=(LoraSet&& o) noexcept {
    if (this != &o) {
        clear();
        d_arena_ = o.d_arena_;
        device_ = o.device_;
        vram_bytes_ = o.vram_bytes_;
        max_rank_ = o.max_rank_;
        digest_ = o.digest_;
        n_files_ = o.n_files_;
        tensors_ = std::move(o.tensors_);
        moe_tensors_ = std::move(o.moe_tensors_);
        host_moe_f16_ = std::move(o.host_moe_f16_);
        host_moe_scales_ = std::move(o.host_moe_scales_);
        layers_ = std::move(o.layers_);
        layer_active_ = std::move(o.layer_active_);
        token_embd_ = o.token_embd_;
        output_weight_ = o.output_weight_;
        o.d_arena_ = nullptr;
        o.device_ = -1;
        o.vram_bytes_ = 0;
        o.max_rank_ = 0;
        o.digest_ = 0;
        o.n_files_ = 0;
        o.token_embd_ = nullptr;
        o.output_weight_ = nullptr;
    }
    return *this;
}

void LoraSet::clear() {
    if (d_arena_ != nullptr) {
        int prev_dev = -1;
        const bool had_dev = (cudaGetDevice(&prev_dev) == cudaSuccess);
        if (device_ >= 0 && (!had_dev || prev_dev != device_)) {
            (void) cudaSetDevice(device_);
        }
        (void) cudaFree(d_arena_);
        if (had_dev && device_ >= 0 && prev_dev != device_) {
            (void) cudaSetDevice(prev_dev);
        }
        d_arena_ = nullptr;
    }
    device_ = -1;
    vram_bytes_ = 0;
    max_rank_ = 0;
    digest_ = 0;
    n_files_ = 0;
    tensors_.clear();
    moe_tensors_.clear();
    host_moe_f16_.clear();
    host_moe_scales_.clear();
    layers_.clear();
    layer_active_.clear();
    token_embd_ = nullptr;
    output_weight_ = nullptr;
}

const LoraTensor* LoraSet::find(const std::string& base_name) const {
    const auto it = tensors_.find(base_name);
    if (it != tensors_.end()) return &it->second;
    if (!ends_with(base_name, ".weight")) {
        const auto it2 = tensors_.find(base_name + ".weight");
        if (it2 != tensors_.end()) return &it2->second;
    }
    return nullptr;
}

const LoraMoeTensor* LoraSet::find_moe(const std::string& base_name) const {
    const auto it = moe_tensors_.find(base_name);
    if (it != moe_tensors_.end()) return &it->second;
    if (!ends_with(base_name, ".weight")) {
        const auto it2 = moe_tensors_.find(base_name + ".weight");
        if (it2 != moe_tensors_.end()) return &it2->second;
    }
    return nullptr;
}

void LoraSet::attach_to_weights(WeightTable& w) const {
    for (auto& kv : w.table_) {
        kv.second.lora = nullptr;
    }
    for (const auto& kv : tensors_) {
        auto it = w.table_.find(kv.first);
        if (it == w.table_.end() && !ends_with(kv.first, ".weight")) {
            it = w.table_.find(kv.first + ".weight");
        }
        if (it != w.table_.end()) {
            it->second.lora = &kv.second;
        }
    }
}

std::string LoraSet::summary() const {
    if (empty()) return "LoRA: none";
    char buf[256];
    std::snprintf(buf, sizeof buf,
                  "LoRA: %d file(s), %zu dense + %zu MoE tensors, max_rank=%d, VRAM=%.2f MiB, digest=%016llx",
                  n_files_, tensors_.size(), moe_tensors_.size(), max_rank_,
                  static_cast<double>(vram_bytes_) / (1024.0 * 1024.0),
                  static_cast<unsigned long long>(digest_));
    return buf;
}

bool LoraSet::load(const std::vector<std::pair<std::string, float>>& specs,
                   const std::string& expected_arch, int n_layers, std::string& err) {
    clear();
    err.clear();
    if (specs.empty()) return true;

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
            lf.gguf = std::make_unique<slender::GgufFile>(path);
        } catch (const std::exception& e) {
            err = "LoRA '" + path + "': " + e.what();
            return false;
        }
        const slender::GgufFile& g = *lf.gguf;

        const slender::MetaValue* gt = g.get("general.type");
        if (!gt || gt->type != slender::MetaType::STRING || gt->s != "adapter") {
            err = "LoRA '" + path + "': general.type must be \"adapter\"";
            return false;
        }
        const slender::MetaValue* at = g.get("adapter.type");
        if (!at || at->type != slender::MetaType::STRING || at->s != "lora") {
            err = "LoRA '" + path + "': adapter.type must be \"lora\"";
            return false;
        }
        if (!expected_arch.empty()) {
            const slender::MetaValue* arch = g.get("general.architecture");
            if (!arch || arch->type != slender::MetaType::STRING || arch->s != expected_arch) {
                err = "LoRA '" + path + "': architecture '" + (arch ? arch->s : std::string("<missing>")) +
                      "' does not match model architecture '" + expected_arch + "'";
                return false;
            }
        }
        const slender::MetaValue* alpha_mv = g.get("adapter.lora.alpha");
        if (alpha_mv && alpha_mv->is_num()) {
            lf.alpha = static_cast<float>(alpha_mv->num());
        } else {
            lf.alpha = 0.0f;
        }

        // Mix file path, size, mtime, and user scale into digest.
        fnv_mix_bytes(h, path.data(), path.size());
        uint64_t fsize = g.file_size();
        int64_t mtime = 0;
        (void) file_stat_sig(path, fsize, mtime);
        fnv_mix_pod(h, fsize);
        fnv_mix_pod(h, mtime);
        uint32_t scale_bits = 0;
        std::memcpy(&scale_bits, &user_scale, sizeof(scale_bits));
        fnv_mix_pod(h, scale_bits);

        const uint64_t payload = g.file_size() - g.data_start();
        std::map<std::string, const slender::TensorInfo*> map_a, map_b, map_alpha;
        for (const auto& t : g.tensors()) {
            if (ends_with(t.name, ".lora_a")) {
                const std::string base = t.name.substr(0, t.name.size() - 7);
                if (!supported_lora_dtype(t.type)) {
                    err = "LoRA '" + path + "': tensor '" + t.name + "' has unsupported dtype " + t.type_name() +
                          " (supported: F16, BF16, F32)";
                    return false;
                }
                const uint64_t bytes = slender::tensor_payload_bytes(t);
                if (bytes == 0 || t.offset > payload || bytes > payload - t.offset) {
                    err = "LoRA '" + path + "': tensor '" + t.name + "' payload out of bounds";
                    return false;
                }
                map_a[base] = &t;
            } else if (ends_with(t.name, ".lora_b")) {
                const std::string base = t.name.substr(0, t.name.size() - 7);
                if (!supported_lora_dtype(t.type)) {
                    err = "LoRA '" + path + "': tensor '" + t.name + "' has unsupported dtype " + t.type_name() +
                          " (supported: F16, BF16, F32)";
                    return false;
                }
                const uint64_t bytes = slender::tensor_payload_bytes(t);
                if (bytes == 0 || t.offset > payload || bytes > payload - t.offset) {
                    err = "LoRA '" + path + "': tensor '" + t.name + "' payload out of bounds";
                    return false;
                }
                map_b[base] = &t;
            } else if (ends_with(t.name, ".alpha")) {
                const std::string base = t.name.substr(0, t.name.size() - 6);
                if (supported_lora_dtype(t.type) && t.elements() == 1) {
                    const uint64_t bytes = slender::tensor_payload_bytes(t);
                    if (bytes != 0 && t.offset <= payload && bytes <= payload - t.offset) {
                        map_alpha[base] = &t;
                    }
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

        const slender::GgufFile* gptr = lf.gguf.get();
        const float file_alpha = lf.alpha;
        for (const auto& kv : map_a) {
            const std::string& base = kv.first;
            float tensor_alpha = file_alpha;
            const auto ait = map_alpha.find(base);
            if (ait != map_alpha.end()) {
                tensor_alpha = read_scalar_f32(gptr->tensor_data(*ait->second), ait->second->type);
            }
            AdapterPair pair;
            pair.file = gptr;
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

    // 2. Convert, pre-transpose B -> B_T, and concatenate across adapters into host staging buffers.
    struct Pending2D {
        std::string name;
        int32_t in_dim = 0;
        int32_t out_dim = 0;
        int32_t rank = 0;
        std::vector<uint16_t> a;
        std::vector<uint16_t> b_t;
        std::vector<float> scales;
        float single_scale = 0.0f;
        bool uniform_scale = true;
        size_t off_a = 0, off_bt = 0, off_s = 0;
    };
    struct PendingMoe {
        std::string name;
        int32_t in_dim = 0;
        int32_t out_dim = 0;
        int32_t rank = 0;
        int32_t n_expert = 0;
        std::vector<uint16_t> a;
        std::vector<uint16_t> b_t;
        std::vector<float> scales;
        size_t off_a = 0, off_bt = 0, off_s = 0;
    };

    std::vector<Pending2D> list_2d;
    std::vector<PendingMoe> list_moe;
    int32_t max_r = 0;

    for (const auto& kv : grouped) {
        const std::string& base = kv.first;
        const auto& pairs = kv.second;
        const size_t nd = pairs[0].a->shape.size();
        if (nd != 2 && nd != 3) {
            err = "LoRA '" + base + "': expected 2D or 3D tensors, got " + std::to_string(nd) + "D";
            return false;
        }
        for (const auto& p : pairs) {
            if (p.a->shape.size() != nd || p.b->shape.size() != nd) {
                err = "LoRA '" + base + "': mismatched tensor dimensionality across adapters";
                return false;
            }
        }

        if (nd == 2) {
            const bool is_embd = is_token_embd_name(base);
            int64_t in_dim = 0, out_dim = 0;
            int64_t total_rank = 0;
            struct DimSpec {
                int64_t r = 0;
                bool a_is_vr = false;   // true: memory [V][r] (GGUF ne0=r, ne1=V); false: memory [r][V]
                bool b_is_nr = false;   // true: memory [N][r] (GGUF ne0=r, ne1=N) -> transpose to [r][N]
            };
            std::vector<DimSpec> dspecs;
            dspecs.reserve(pairs.size());

            for (size_t idx = 0; idx < pairs.size(); ++idx) {
                const auto& p = pairs[idx];
                const uint64_t a0 = p.a->shape[0], a1 = p.a->shape[1];
                const uint64_t b0 = p.b->shape[0], b1 = p.b->shape[1];
                DimSpec ds{};
                int64_t cur_in = 0, cur_out = 0;
                if (is_embd) {
                    // Canonical llama.cpp token_embd: lora_a is [V, r] row-major (GGUF ne0=r, ne1=V) or
                    // flipped [r, V] (GGUF ne0=V, ne1=r); lora_b is [N, r] row-major (GGUF ne0=r, ne1=N) or
                    // [r, N] (GGUF ne0=N, ne1=r). Match shared rank dimension (preferring min dim).
                    const uint64_t amin = (std::min)(a0, a1);
                    if (a0 == b0 && a0 == amin) {
                        ds.r = static_cast<int64_t>(a0);
                        cur_in = static_cast<int64_t>(a1);
                        cur_out = static_cast<int64_t>(b1);
                        ds.a_is_vr = true;
                        ds.b_is_nr = true;
                    } else if (a0 == b1 && a0 == amin) {
                        ds.r = static_cast<int64_t>(a0);
                        cur_in = static_cast<int64_t>(a1);
                        cur_out = static_cast<int64_t>(b0);
                        ds.a_is_vr = true;
                        ds.b_is_nr = false;
                    } else if (a1 == b0 && a1 == amin) {
                        ds.r = static_cast<int64_t>(a1);
                        cur_in = static_cast<int64_t>(a0);
                        cur_out = static_cast<int64_t>(b1);
                        ds.a_is_vr = false;
                        ds.b_is_nr = true;
                    } else if (a1 == b1 && a1 == amin) {
                        ds.r = static_cast<int64_t>(a1);
                        cur_in = static_cast<int64_t>(a0);
                        cur_out = static_cast<int64_t>(b0);
                        ds.a_is_vr = false;
                        ds.b_is_nr = false;
                    } else {
                        err = "LoRA '" + base + "': incompatible token_embd lora_a/lora_b shapes";
                        return false;
                    }
                } else {
                    // Standard 2D linear: lora_a GGUF [in_dim, r] (memory [r][in_dim]),
                    // lora_b GGUF [r, out_dim] (memory [out_dim][r]).
                    if (a1 != b0 || a0 == 0 || a1 == 0 || b1 == 0) {
                        err = "LoRA '" + base + "': rank mismatch lora_a=[" + std::to_string(a0) + "," +
                              std::to_string(a1) + "] lora_b=[" + std::to_string(b0) + "," + std::to_string(b1) + "]";
                        return false;
                    }
                    ds.r = static_cast<int64_t>(a1);
                    cur_in = static_cast<int64_t>(a0);
                    cur_out = static_cast<int64_t>(b1);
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

            Pending2D p2;
            p2.name = base;
            p2.in_dim = static_cast<int32_t>(in_dim);
            p2.out_dim = static_cast<int32_t>(out_dim);
            p2.rank = static_cast<int32_t>(total_rank);
            p2.a.resize(static_cast<size_t>(total_rank) * static_cast<size_t>(in_dim));
            p2.b_t.resize(static_cast<size_t>(total_rank) * static_cast<size_t>(out_dim));
            p2.scales.resize(static_cast<size_t>(total_rank));

            int64_t r_off = 0;
            for (size_t idx = 0; idx < pairs.size(); ++idx) {
                const auto& p = pairs[idx];
                const auto& ds = dspecs[idx];
                const uint8_t* raw_a = p.file->tensor_data(*p.a);
                const uint8_t* raw_b = p.file->tensor_data(*p.b);
                const float eff_scale = p.user_scale * (p.alpha != 0.0f ? (p.alpha / static_cast<float>(ds.r)) : 1.0f);
                for (int64_t k = 0; k < ds.r; ++k) {
                    p2.scales[static_cast<size_t>(r_off + k)] = eff_scale;
                }
                if (is_embd) {
                    // Store A_cat as [V, total_rank] (`rank` contiguous per vocab token)
                    for (int64_t v = 0; v < in_dim; ++v) {
                        for (int64_t k = 0; k < ds.r; ++k) {
                            const size_t src_i = ds.a_is_vr
                                ? static_cast<size_t>(v * ds.r + k)
                                : static_cast<size_t>(k * in_dim + v);
                            p2.a[static_cast<size_t>(v * total_rank + r_off + k)] =
                                read_elem_as_f16(raw_a, p.a->type, src_i);
                        }
                    }
                    // Store B_T_cat as [total_rank, N] (`out_dim` contiguous)
                    for (int64_t k = 0; k < ds.r; ++k) {
                        for (int64_t o = 0; o < out_dim; ++o) {
                            const size_t src_i = ds.b_is_nr
                                ? static_cast<size_t>(o * ds.r + k)
                                : static_cast<size_t>(k * out_dim + o);
                            p2.b_t[static_cast<size_t>((r_off + k) * out_dim + o)] =
                                read_elem_as_f16(raw_b, p.b->type, src_i);
                        }
                    }
                } else {
                    // A: memory [r, in_dim] -> copy into A_cat[r_off..r_off+r, in_dim]
                    for (int64_t k = 0; k < ds.r; ++k) {
                        for (int64_t i = 0; i < in_dim; ++i) {
                            p2.a[static_cast<size_t>((r_off + k) * in_dim + i)] =
                                read_elem_as_f16(raw_a, p.a->type, static_cast<size_t>(k * in_dim + i));
                        }
                    }
                    // B: memory [out_dim, r] -> transpose into B_T_cat[r_off..r_off+r, out_dim]
                    for (int64_t o = 0; o < out_dim; ++o) {
                        for (int64_t k = 0; k < ds.r; ++k) {
                            p2.b_t[static_cast<size_t>((r_off + k) * out_dim + o)] =
                                read_elem_as_f16(raw_b, p.b->type, static_cast<size_t>(o * ds.r + k));
                        }
                    }
                }
                r_off += ds.r;
            }
            p2.single_scale = p2.scales[0];
            p2.uniform_scale = true;
            for (float sv : p2.scales) {
                if (sv != p2.single_scale) {
                    p2.uniform_scale = false;
                    break;
                }
            }
            max_r = (std::max)(max_r, p2.rank);
            list_2d.push_back(std::move(p2));
        } else {
            // 3D MoE tensor: lora_a GGUF [in_dim, r, n_expert], lora_b GGUF [r, out_dim, n_expert].
            int64_t in_dim = 0, out_dim = 0, n_exp = 0, total_rank = 0;
            for (size_t idx = 0; idx < pairs.size(); ++idx) {
                const auto& p = pairs[idx];
                const uint64_t a0 = p.a->shape[0], a1 = p.a->shape[1], a2 = p.a->shape[2];
                const uint64_t b0 = p.b->shape[0], b1 = p.b->shape[1], b2 = p.b->shape[2];
                if (a1 != b0 || a2 != b2 || a0 == 0 || a1 == 0 || b1 == 0 || a2 == 0) {
                    err = "LoRA '" + base + "': 3D MoE shape mismatch lora_a=[" + std::to_string(a0) + "," +
                          std::to_string(a1) + "," + std::to_string(a2) + "] lora_b=[" + std::to_string(b0) + "," +
                          std::to_string(b1) + "," + std::to_string(b2) + "]";
                    return false;
                }
                if (idx == 0) {
                    in_dim = static_cast<int64_t>(a0);
                    out_dim = static_cast<int64_t>(b1);
                    n_exp = static_cast<int64_t>(a2);
                } else if (static_cast<int64_t>(a0) != in_dim || static_cast<int64_t>(b1) != out_dim ||
                           static_cast<int64_t>(a2) != n_exp) {
                    err = "LoRA '" + base + "': 3D MoE dimension mismatch across stacked adapters";
                    return false;
                }
                total_rank += static_cast<int64_t>(a1);
            }
            if (total_rank > INT32_MAX || in_dim > INT32_MAX || out_dim > INT32_MAX || n_exp > INT32_MAX) {
                err = "LoRA '" + base + "': 3D MoE dimensions exceed int32";
                return false;
            }

            PendingMoe pm;
            pm.name = base;
            pm.in_dim = static_cast<int32_t>(in_dim);
            pm.out_dim = static_cast<int32_t>(out_dim);
            pm.rank = static_cast<int32_t>(total_rank);
            pm.n_expert = static_cast<int32_t>(n_exp);
            pm.a.resize(static_cast<size_t>(n_exp) * static_cast<size_t>(total_rank) * static_cast<size_t>(in_dim));
            pm.b_t.resize(static_cast<size_t>(n_exp) * static_cast<size_t>(total_rank) * static_cast<size_t>(out_dim));
            pm.scales.resize(static_cast<size_t>(total_rank));

            int64_t r_off = 0;
            for (const auto& p : pairs) {
                const int64_t r_m = static_cast<int64_t>(p.a->shape[1]);
                const uint8_t* raw_a = p.file->tensor_data(*p.a);
                const uint8_t* raw_b = p.file->tensor_data(*p.b);
                const float eff_scale = p.user_scale * (p.alpha != 0.0f ? (p.alpha / static_cast<float>(r_m)) : 1.0f);
                for (int64_t k = 0; k < r_m; ++k) {
                    pm.scales[static_cast<size_t>(r_off + k)] = eff_scale;
                }
                for (int64_t e = 0; e < n_exp; ++e) {
                    const size_t a_src_e = static_cast<size_t>(e) * static_cast<size_t>(r_m) * static_cast<size_t>(in_dim);
                    const size_t a_dst_e = static_cast<size_t>(e) * static_cast<size_t>(total_rank) * static_cast<size_t>(in_dim);
                    for (int64_t k = 0; k < r_m; ++k) {
                        for (int64_t i = 0; i < in_dim; ++i) {
                            pm.a[a_dst_e + static_cast<size_t>((r_off + k) * in_dim + i)] =
                                read_elem_as_f16(raw_a, p.a->type, a_src_e + static_cast<size_t>(k * in_dim + i));
                        }
                    }
                    const size_t b_src_e = static_cast<size_t>(e) * static_cast<size_t>(out_dim) * static_cast<size_t>(r_m);
                    const size_t b_dst_e = static_cast<size_t>(e) * static_cast<size_t>(total_rank) * static_cast<size_t>(out_dim);
                    for (int64_t o = 0; o < out_dim; ++o) {
                        for (int64_t k = 0; k < r_m; ++k) {
                            pm.b_t[b_dst_e + static_cast<size_t>((r_off + k) * out_dim + o)] =
                                read_elem_as_f16(raw_b, p.b->type, b_src_e + static_cast<size_t>(o * r_m + k));
                        }
                    }
                }
                r_off += r_m;
            }
            max_r = (std::max)(max_r, pm.rank);
            list_moe.push_back(std::move(pm));
        }
    }

    // 3. Plan offsets in ONE single contiguous GPU arena (256-byte aligned segments).
    size_t total_bytes = 0;
    for (auto& p : list_2d) {
        p.off_a = total_bytes;
        total_bytes = align256(total_bytes + p.a.size() * sizeof(uint16_t));
        p.off_bt = total_bytes;
        total_bytes = align256(total_bytes + p.b_t.size() * sizeof(uint16_t));
        p.off_s = total_bytes;
        total_bytes = align256(total_bytes + p.scales.size() * sizeof(float));
    }
    for (auto& p : list_moe) {
        p.off_a = total_bytes;
        total_bytes = align256(total_bytes + p.a.size() * sizeof(uint16_t));
        p.off_bt = total_bytes;
        total_bytes = align256(total_bytes + p.b_t.size() * sizeof(uint16_t));
        p.off_s = total_bytes;
        total_bytes = align256(total_bytes + p.scales.size() * sizeof(float));
    }

    // Stage into one contiguous host buffer and upload in a single cudaMalloc + cudaMemcpy.
    std::vector<uint8_t> stage(total_bytes, 0u);
    for (const auto& p : list_2d) {
        std::memcpy(stage.data() + p.off_a, p.a.data(), p.a.size() * sizeof(uint16_t));
        std::memcpy(stage.data() + p.off_bt, p.b_t.data(), p.b_t.size() * sizeof(uint16_t));
        std::memcpy(stage.data() + p.off_s, p.scales.data(), p.scales.size() * sizeof(float));
    }
    for (const auto& p : list_moe) {
        std::memcpy(stage.data() + p.off_a, p.a.data(), p.a.size() * sizeof(uint16_t));
        std::memcpy(stage.data() + p.off_bt, p.b_t.data(), p.b_t.size() * sizeof(uint16_t));
        std::memcpy(stage.data() + p.off_s, p.scales.data(), p.scales.size() * sizeof(float));
    }

    int cur_dev = 0;
    (void) cudaGetDevice(&cur_dev);
    void* arena = nullptr;
    const cudaError_t e_alloc = cudaMalloc(&arena, total_bytes);
    if (e_alloc != cudaSuccess) {
        err = std::string("LoRA: cudaMalloc(") + std::to_string(total_bytes) + " B) failed: " +
              cudaGetErrorString(e_alloc);
        return false;
    }
    const cudaError_t e_copy = cudaMemcpy(arena, stage.data(), total_bytes, cudaMemcpyHostToDevice);
    if (e_copy != cudaSuccess) {
        (void) cudaFree(arena);
        err = std::string("LoRA: cudaMemcpy failed: ") + cudaGetErrorString(e_copy);
        return false;
    }

    d_arena_ = arena;
    device_ = cur_dev;
    vram_bytes_ = total_bytes;
    max_rank_ = max_r;
    digest_ = h;
    n_files_ = static_cast<int>(specs.size());

    const auto* base_dev = static_cast<const uint8_t*>(d_arena_);
    int max_layer_seen = -1;
    for (const auto& p : list_2d) {
        LoraTensor lt;
        lt.in_dim = p.in_dim;
        lt.out_dim = p.out_dim;
        lt.rank = p.rank;
        lt.d_a = base_dev + p.off_a;
        lt.d_b_t = base_dev + p.off_bt;
        lt.d_scales = reinterpret_cast<const float*>(base_dev + p.off_s);
        lt.single_scale = p.single_scale;
        lt.uniform_scale = p.uniform_scale;
        tensors_.emplace(p.name, lt);

        int lidx = -1;
        std::string suf;
        if (parse_block_name(p.name, lidx, suf)) {
            max_layer_seen = (std::max)(max_layer_seen, lidx);
        }
    }
    for (auto& p : list_moe) {
        host_moe_f16_.push_back(std::move(p.a));
        const uint16_t* ha = host_moe_f16_.back().data();
        host_moe_f16_.push_back(std::move(p.b_t));
        const uint16_t* hbt = host_moe_f16_.back().data();
        host_moe_scales_.push_back(std::move(p.scales));
        const float* hs = host_moe_scales_.back().data();

        LoraMoeTensor lm;
        lm.in_dim = p.in_dim;
        lm.out_dim = p.out_dim;
        lm.rank = p.rank;
        lm.n_expert = p.n_expert;
        lm.d_a = base_dev + p.off_a;
        lm.d_b_t = base_dev + p.off_bt;
        lm.d_scales = reinterpret_cast<const float*>(base_dev + p.off_s);
        lm.h_a = ha;
        lm.h_b_t = hbt;
        lm.h_scales = hs;
        moe_tensors_.emplace(p.name, lm);

        int lidx = -1;
        std::string suf;
        if (parse_block_name(p.name, lidx, suf)) {
            max_layer_seen = (std::max)(max_layer_seen, lidx);
        }
    }

    // 4. Populate per-layer views and embedding/output pointers.
    const int layer_count = (std::max)(n_layers, max_layer_seen + 1);
    if (layer_count > 0) {
        layers_.assign(static_cast<size_t>(layer_count), LoraLayer{});
        layer_active_.assign(static_cast<size_t>(layer_count), 0u);
    }
    for (const auto& kv : tensors_) {
        if (is_token_embd_name(kv.first)) {
            token_embd_ = &kv.second;
        } else if (is_output_name(kv.first)) {
            output_weight_ = &kv.second;
        } else {
            int lidx = -1;
            std::string suf;
            if (parse_block_name(kv.first, lidx, suf) && lidx >= 0 && lidx < layer_count) {
                bind_layer_2d(layers_[static_cast<size_t>(lidx)], suf, &kv.second);
                if (layers_[static_cast<size_t>(lidx)].any()) {
                    layer_active_[static_cast<size_t>(lidx)] = 1u;
                }
            }
        }
    }
    for (const auto& kv : moe_tensors_) {
        int lidx = -1;
        std::string suf;
        if (parse_block_name(kv.first, lidx, suf) && lidx >= 0 && lidx < layer_count) {
            bind_layer_moe(layers_[static_cast<size_t>(lidx)], suf, &kv.second);
            if (layers_[static_cast<size_t>(lidx)].any()) {
                layer_active_[static_cast<size_t>(lidx)] = 1u;
            }
        }
    }

    return true;
}

}  // namespace slender::core
