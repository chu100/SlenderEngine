// include/slender/vision/mmproj.hpp - vision projector GGUF reader (architecture "clip"): hyper-parameters and tensors.
//
// Opens a standalone mmproj GGUF file (or a byte range inside a pack) read-only via OS file mapping, parses metadata
// and tensor directory, and supports Qwen3-VL / Qwen4 ("qwen3vl_merger") and Gemma 4 ("gemma4v") projectors in F32,
// F16, or BF16 formats. Call `release()` after staging weights into host RAM to drop the OS mapping.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace slender::vision {

enum class ProjectorKind {
    Unknown = 0,
    Qwen3VL,   ///< "qwen3vl_merger" (Qwen3-VL / Qwen4 27-layer ViT + 2x2 merger)
    Gemma4V,   ///< "gemma4v" (Gemma 4 27-layer pooled ViT + k x k spatial pool + projection)
};

struct TensorRef {
    std::string name;
    uint32_t type = 0;               ///< ggml type id: 0 = F32, 1 = F16, 30 = BF16
    std::vector<int64_t> ne;         ///< ggml order: ne[0] is the contiguous axis
    const void* data = nullptr;
    size_t bytes = 0;
    int64_t elems() const {
        int64_t n = 1;
        for (int64_t d : ne) n *= d;
        return n;
    }
};

struct Hparams {
    int image_size = 0;
    int patch = 0;
    int embd = 0;
    int ffn = 0;
    int layers = 0;
    int heads = 0;
    int merge = 0;        ///< spatial_merge_size (2 for Qwen4) or pooling kernel k (3 for Gemma 4)
    int proj = 0;         ///< text model projection width (2048 for Qwen4, 2816 for Gemma 4)
    int min_pixels = 0;   ///< smallest input area in pixels, when stated
    float eps = 1e-6f;
    float rope_theta = 0.f;   ///< clip.vision.rope.freq_base (defaults to 100.0 for gemma4v when omitted)
    float mean[3] = {0.f, 0.f, 0.f};
    float std[3] = {1.f, 1.f, 1.f};
};

class Mmproj {
public:
    Mmproj() = default;
    ~Mmproj();
    Mmproj(const Mmproj&) = delete;
    Mmproj& operator=(const Mmproj&) = delete;

    /// Opens a GGUF projector at `path` (or sub-range `[offset, offset + byte_len)` when `byte_len > 0`).
    /// When `expected_projector` is null or empty, auto-detects `"qwen3vl_merger"` or `"gemma4v"`.
    /// Returns false with `err` populated on any I/O, format, or projector mismatch error.
    bool open(const std::string& path, std::string& err, const char* expected_projector = nullptr,
              uint64_t offset = 0, uint64_t byte_len = 0);

    /// Drops the file mapping/buffer: tensor pointers become invalid, `hp()` and `kind()` stay valid.
    void release();

    const Hparams& hp() const { return hp_; }
    const std::string& projector() const { return projector_; }
    ProjectorKind kind() const { return kind_; }

    /// Finds a tensor by name, or nullptr if absent.
    const TensorRef* find(const std::string& name) const;
    /// Finds a required tensor matching exact `type` and `elems`, or sets `err` and returns nullptr.
    const TensorRef* need(const std::string& name, uint32_t type, int64_t elems, std::string& err) const;
    /// Finds a required floating-point tensor (F32=0, F16=1, or BF16=30) with exact `elems`.
    const TensorRef* need_float(const std::string& name, int64_t elems, std::string& err) const;

private:
    void* map_base_ = nullptr;   ///< page-aligned base pointer of OS mapping (or heap buffer)
    size_t map_len_ = 0;
    const uint8_t* view_ = nullptr;
    size_t size_ = 0;
    bool mapped_ = false;
#if defined(_WIN32)
    void* win_file_ = nullptr;
    void* win_mapping_ = nullptr;
#endif
    Hparams hp_;
    std::string projector_;
    ProjectorKind kind_ = ProjectorKind::Unknown;
    std::map<std::string, TensorRef> tensors_;
};

/// Resolves a vision projector (`*mmproj*.gguf`) path:
///   - If `explicit_path` is an existing regular file, returns it directly.
///   - If `explicit_path` is an existing directory, scans only that directory.
///   - Otherwise (empty or `"auto"`), scans `search_dirs` for any regular file whose lowercase filename contains
///     `"mmproj"` and ends with `".gguf"`.
/// Ranks candidates: preferred exact names (`mmproj-f16.gguf`, `mmproj-bf16.gguf`, `mmproj-model-f16.gguf`,
/// `mmproj.gguf`) first, then `f16` (non-`bf16`) > `bf16` > `q8_0` > lexicographical.
/// Validates each candidate cheaply via `Mmproj::open` (header mmap only, released immediately): checks
/// `expected_projector` (when != `ProjectorKind::Unknown`) and `expected_n_embd` (when > 0).
/// Returns the first matching path, or empty string if none matched (optionally writing a diagnostic to `diag_err`).
std::string resolve_mmproj_path(const std::string& explicit_path, const std::vector<std::string>& search_dirs,
                                ProjectorKind expected_projector, int expected_n_embd,
                                std::string* diag_err = nullptr);

}  // namespace slender::vision
