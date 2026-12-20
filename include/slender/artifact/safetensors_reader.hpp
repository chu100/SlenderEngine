// src/artifact/safetensors_reader.hpp - a safetensors checkpoint, read without Hugging Face.
//
// P8's native NVFP4 Inkling-2-Mini checkpoint is one `model-00001-of-00001.safetensors` file: a JSON header whose
// entries give each tensor's dtype, shape and byte range inside the file, then the tensors' bytes.  The engine could
// read it with torch/safetensors in a converter, but P8 loads the checkpoint DIRECTLY (`--model <dir>`), so the reader
// lives here, in the artifact layer, beside the GGUF one:
//
//   * the file is mmapped read-only and never copied: `data()` is a pointer into the mapping, so a packed expert blob
//     is written once, straight from the checkpoint's bytes;
//   * the header is parsed by a small, strict JSON reader (`json.hpp`) - no third-party parser, no exceptions from a
//     library the engine does not otherwise link;
//   * shapes are STORED in torch order (`[out, in]` for a projection), and `ne0()`/`rows()` expose the two views the
//     engine reads: ne0 (contiguous, the last torch dimension) and the row count;
//   * a dtype the engine has no reader for is refused by name at open, not at the first read.
//
// The reader is model-agnostic on purpose: `SafetensorsFile` knows safetensors and nothing about Inkling 2, so a
// second native checkpoint (Qwen, Gemma) needs no new parser.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace slender {

/// The dtypes a safetensors header can name.  `F8_E4M3` is a bare code byte, `U8` raw unsigned bytes (an NVFP4
/// checkpoint stores its E2M1 codes as U8 pairs).
enum class StDtype : uint8_t { Unknown = 0, F32, F16, BF16, F8_E4M3, F8_E5M2, I8, U8, I16, U16, I32, U32, I64, U64 };

const char* st_dtype_name(StDtype d);

/// One tensor: where it is in the file, how it is shaped, and the bytes per value `itemsize()`.
struct StTensor {
    std::string name;
    StDtype dtype = StDtype::Unknown;
    std::vector<int64_t> shape;   ///< TORCH order: shape[0] is the outermost, shape.back() the contiguous one
    uint64_t begin = 0;           ///< byte offset of the payload from the file's start
    uint64_t bytes = 0;           ///< payload length

    /// The contiguous dimension (torch's last): a projection's n_in (1 for a 0-D scalar).
    int64_t ne0() const { return shape.empty() ? 1 : shape.back(); }
    /// True when the tensor is a 0-D scalar (empty shape, e.g. EXL3 `*.mul1` / `*.mcg` markers).
    bool is_scalar() const { return shape.empty(); }
    /// The number of ne0-wide rows the payload holds (all outer dimensions multiplied).
    int64_t rows() const {
        int64_t r = 1;
        for (size_t i = 0; i + 1 < shape.size(); ++i) r *= shape[i];
        return r;
    }
    int64_t elements() const {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }
    int64_t nbytes() const { return elements() * itemsize(); }
    int64_t itemsize() const;
};

/// A parsed safetensors header plus the mmapped file.  Movable, not copyable.  Throws `std::runtime_error` with a
/// sentence when the file is not safetensors, when the header is malformed, or when a tensor's range leaves the file.
class SafetensorsFile {
public:
    /// `path` is one `*.safetensors` file (a checkpoint directory is opened by `SafetensorsDir` below).
    explicit SafetensorsFile(const std::string& path);
    ~SafetensorsFile();
    SafetensorsFile(const SafetensorsFile&) = delete;
    SafetensorsFile& operator=(const SafetensorsFile&) = delete;

    const std::string& path() const { return path_; }
    const std::map<std::string, StTensor>& tensors() const { return tensors_; }
    const StTensor* find(const std::string& name) const {
        const auto it = tensors_.find(name);
        return it == tensors_.end() ? nullptr : &it->second;
    }
    /// The tensor's payload in the mapping (never null for a valid index).
    const uint8_t* data(const StTensor& t) const { return base_ + t.begin; }
    /// The bytes of the mapping, and where the data section starts.
    const uint8_t* base() const { return base_; }
    uint64_t data_start() const { return data_start_; }
    /// The checkpoint's `__metadata__` strings (a ModelOpt checkpoint records its quant scheme there).
    const std::map<std::string, std::string>& metadata() const { return meta_; }

private:
    void open();
    void parse(const uint8_t* header, size_t n);

    std::string path_;
    const uint8_t* base_ = nullptr;
    uint64_t size_ = 0;
    uint64_t data_start_ = 0;
    std::map<std::string, StTensor> tensors_;
    std::map<std::string, std::string> meta_;
#ifdef _WIN32
    void* file_ = nullptr;
    void* map_ = nullptr;
#else
    int fd_ = -1;
#endif
};

}  // namespace slender
