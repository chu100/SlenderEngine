// src/artifact/native_ckpt.hpp - a native (safetensors) checkpoint of a language model, as the engine reads it.
//
// P8 loads `thinkingmachines/Inkling-2-Mini`'s NVFP4 checkpoint DIRECTLY: `--model <dir>` (or its single
// `model-00001-of-00001.safetensors`) instead of a GGUF.  Every tensor the engine reads is in this checkpoint under a
// different name and, for a projection, in the other orientation:
//
//   * `NativeCheckpoint` owns the mmapped shard(s), `config.json` and (when present) `hf_quant_config.json`, and
//     answers `find(name)` for the ENGINE's names (`blk.0.attn_q.weight`, `token_embd.weight`, ...), so the device
//     model and the residency planner need no second naming scheme;
//   * a tensor is reported in ENGINE order: `ne0` is the contiguous dimension (torch's last, a projection's n_in) and
//     `rows` the count of ne0-wide rows.  A projection therefore needs no transpose: [out, in] row-major and
//     [in, out] with ne0 = in contiguous are the same bytes.  Only the short convolutions are a real permutation,
//     and their `tx` says so (`Tx::ConvFlip`: each row's taps are reversed);
//   * the naming rules are Inkling 2's, verified tensor by tensor against the reference GGUF (`mr0b-audit/p8/
//     probe_map2.py`, corr 1.000000 on every BF16/F32 tensor before this reader existed).
//
// Tensors are NEVER copied here.  A dense one is dequantized straight from the mapping at upload; an expert one is
// repacked straight from the mapping into its native blob, which is why a 19.5 GiB checkpoint loads on a box with less
// free RAM than the checkpoint's size.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "json.hpp"
#include "slender/artifact/safetensors_reader.hpp"

namespace slender {

/// How a checkpoint tensor becomes the engine's payload.  `Transpose` is free (the engine's ne0 is the checkpoint's
/// last dimension, so the bytes are already contiguous in engine order); `ConvFlip` reverses each row's taps.
enum class Tx : uint8_t { Direct = 0, Transpose, Conv, ConvFlip };

/// The engine's view of one tensor of a native checkpoint.
struct CkTensor {
    const uint8_t* data = nullptr;   ///< the first byte of the payload, in checkpoint (torch) memory order
    StDtype dtype = StDtype::Unknown;
    Tx tx = Tx::Direct;
    int64_t ne0 = 0;                 ///< engine order: the contiguous dimension (checkpoint shape.back())
    int64_t rows = 0;                ///< ne0-wide rows the payload holds
    int ndim = 0;                    ///< the checkpoint's rank (1 = a vector, 2 = a matrix, 3 = a conv/additive pair)
    int64_t itemsize() const {
        switch (dtype) {
        case StDtype::F32: return 4;
        case StDtype::F16:
        case StDtype::BF16: return 2;
        case StDtype::I64:
        case StDtype::U64: return 8;
        default: return 1;
        }
    }
};

/// A native checkpoint: the shard(s), the metadata files, and the engine's naming table over them.
class NativeCheckpoint {
public:
    /// Open `path`: a checkpoint DIRECTORY (config.json + model-*.safetensors) or one `*.safetensors` file whose
    /// directory carries config.json.
    explicit NativeCheckpoint(const std::string& path);
    ~NativeCheckpoint();
    /// Whether `path` names a native checkpoint rather than a GGUF: a directory, or a `*.safetensors` file.  Reads no
    /// bytes (a GGUF path is a plain file, which this returns false for), so the factory can dispatch on it.
    static bool looks_native(const std::string& path);

    const std::string& dir() const { return dir_; }
    const slender::json::Value& config() const { return config_; }
    /// config.json's `text_config` (or the config itself when a file has no such section).
    const slender::json::Value& text_config() const;
    bool has_hf_quant() const { return has_hf_quant_; }
    const slender::json::Value& hf_quant_config() const { return hf_quant_; }
    /// config.json's `quantization_config.quant_algo` ("NVFP4"), or "" when the file carries none.
    const std::string& quant_algo() const { return quant_algo_; }

    /// The engine's tensor `name`, or false when the checkpoint has no counterpart.  `out` points into the mapping.
    bool find(const std::string& name, CkTensor& out) const;
    bool has(const std::string& name) const {
        CkTensor t;
        return find(name, t);
    }
    /// The checkpoint's OWN name for an engine name, or "" when there is none.
    std::string ckpt_name(const std::string& engine) const;
    /// Every engine name this checkpoint answers, in file order.
    const std::vector<std::string>& engine_names() const { return engine_names_; }
    size_t mapped_count() const { return engine_names_.size(); }
    /// Refuse a checkpoint whose geometry the engine has no kernels for, at open rather than at the first step.
    void check_geometry(std::string& err) const;

    /// A layer's expert scheme: "nvfp4", "mxfp8", "dense" (a group that is not expert-quantized) or "none".
    const std::string& expert_kind(int phys) const;
    /// The per-expert global scale vectors of layer `phys` (`amax / outer_scale_denominator`), 128 entries each.  These
    /// are the engine's blob tail's first two values (gate and up share one; down has its own).
    bool expert_scales(int phys, std::vector<float>& s_gu, std::vector<float>& s_dn, std::string& why) const;
    /// A checkpoint-name payload in the engine's view (an expert matrix is not under an engine name).
    bool find_ckpt(const std::string& ckpt, CkTensor& out) const;
    /// Layer `phys`'s fused gate|up matrix and its down matrix, as the checkpoint stores them:
    /// `w13` is [2 * n_ff, n_embd] with the EVEN rows the gate and the ODD rows the up (the converter's 0::2 / 1::2);
    /// the codes are U8 nibble pairs ([rows, ne0/2], so their ne0 is 2 * n_embd) and the scales F8_E4M3
    /// ([rows, ne0/16]).  false when the layer's experts are not that shape (an MXFP8 layer, or a missing tensor).
    bool expert_matrices(int phys, CkTensor& w13, CkTensor& w2, CkTensor& s13, CkTensor& s2, std::string& why) const;

    /// The tokenizer files the directory carries (empty when absent).
    std::string tokenizer_path() const;
    std::string tokenizer_config_path() const;

private:
    void load_shards(const std::string& path);
    void load_config();

    std::string dir_;
    std::vector<std::unique_ptr<SafetensorsFile>> shards_;
    slender::json::Value config_, hf_quant_;
    bool has_hf_quant_ = false;
    std::string quant_algo_;
    struct Slot {
        size_t shard = 0;
        const StTensor* t = nullptr;
        Tx tx = Tx::Direct;
        int64_t ne0 = 0, rows = 0;
    };
    std::map<std::string, Slot> by_engine_;
    std::map<std::string, std::string> engine_of_ckpt_;
    std::vector<std::string> engine_names_;
    std::vector<std::string> expert_kind_;
};

/// How many physical blocks this checkpoint's naming rules cover (Inkling 2 Mini: 24).
constexpr int kNativeInkPhys = 24;

}  // namespace slender
