// src/models/inkling2/ink2_native_load_api.hpp - the native checkpoint loader the engine calls (P8's Step 1).
//
// A declared-here/documented-there split, from the same "declare where both sides see it" rule the rest of the tree
// follows: the engine's factory and the diagnostic tools include THIS header, and the implementation lives in
// ink2_native_load.cpp.  The GPU build links it through slender_inkling2; the CPU-only tools link it directly with no
// CUDA, because the loader reads files and repacks bytes and touches no device.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "slender/artifact/gguf_reader.hpp"

namespace slender::inkling2native {

/// Convert the native (safetensors NVFP4) checkpoint at `dir` into the tensors a GGUF pack carries, in the engine's
/// types, assembled as one in-memory model.  `dense_bf16` keeps the trunk BF16 (the parity oracle) instead of the
/// default Q8_0.  nullptr with `err` on any failure; every refusal names the tensor and the reason.
std::shared_ptr<const slender::GgufModel> open(const std::string& dir, bool dense_bf16, std::string& err);

/// Read EOS / end-of-turn token IDs for a native Inkling-2 checkpoint (`dir` or shard path inside it) from
/// `config.json` (`eos_token_id` scalar or array), `generation_config.json`, `tokenizer_config.json`, or
/// `tokenizer.json` (`<|content_model_end_sampling|>` / `<|end_of_text|>`), with safe fallback `{200006}`.
std::vector<int32_t> read_native_eos_ids(const std::string& path, int64_t vocab);

/// Streaming, zero-duplication native checkpoint source for the GPU path.
///
/// Unlike `open()` above — which materializes all 742 converted tensors (~15.25 GiB) into heap vectors at once before
/// `GpuModel::open()` uploads or pins them — `NativeSource` keeps ONLY the metadata + read-only safetensors mapping
/// (< 2 MiB host RAM) and converts each dense tensor / expert layer directly into its final destination (VRAM staging
/// buffer or pinned host expert arena), dropping consumed file pages as it goes.
class NativeSource {
public:
    static std::unique_ptr<NativeSource> open(const std::string& dir, bool dense_bf16, std::string& err);
    ~NativeSource();
    NativeSource(const NativeSource&) = delete;
    NativeSource& operator=(const NativeSource&) = delete;

    const std::string& dir() const;
    bool dense_bf16() const;
    const std::string& mx_layers() const;

    const slender::MetaValue* get_meta(const std::string& key) const;
    const std::vector<slender::TensorInfo>& tensors() const;
    const slender::TensorInfo* find(const std::string& name) const;

    /// Exact byte size of tensor `name` in the converted engine format (0 if not found).
    size_t tensor_bytes(const std::string& name) const;

    /// Convert tensor `name` directly into caller-owned `[dst, dst + dst_bytes)`.
    /// Works for all non-expert tensors (embeddings, LM head, dense projections, norms, convs, scales).
    bool read_tensor_into(const std::string& name, void* dst, size_t dst_bytes,
                          slender::TensorInfo* out_info, std::string& err) const;

    /// Convenience wrapper that resizes `dst` and converts tensor `name` into it.
    bool read_tensor(const std::string& name, std::vector<uint8_t>& dst,
                     slender::TensorInfo* out_info, std::string& err) const;

    /// Pack or requantize physical layer `phys`'s gate|up expert matrix directly into `[dst, dst + dst_bytes)`.
    bool pack_layer_experts_gu(int phys, uint8_t* dst, size_t dst_bytes, std::string& err) const;

    /// Pack or requantize physical layer `phys`'s down expert matrix directly into `[dst, dst + dst_bytes)`.
    bool pack_layer_experts_dn(int phys, uint8_t* dst, size_t dst_bytes, std::string& err) const;

    /// Pack or requantize both halves of physical layer `phys` directly into `dst_gu` and `dst_dn`.
    bool pack_layer_experts(int phys, uint8_t* dst_gu, size_t gu_bytes,
                            uint8_t* dst_dn, size_t dn_bytes, std::string& err) const;

    /// Hint the OS that clean read-only file-mapped pages in `[ptr, ptr + bytes)` are no longer needed in RSS.
    static void drop_pages(const void* ptr, size_t bytes);

private:
    struct Impl;
    explicit NativeSource(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace slender::inkling2native
