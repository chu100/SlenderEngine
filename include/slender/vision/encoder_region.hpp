// include/slender/vision/encoder_region.hpp - adaptive device memory manager for a staged CudaEncoder.
//
// Supports two zero-rest-VRAM attachment paths:
//   1. `open_borrowed(...)`: attaches directly inside an already-allocated borrowed VRAM slab (e.g. ExpertCache tail
//      loan on Qwen4 or G4PrefillWorkspace transient reserve on Gemma 4) with ZERO `cudaMalloc` calls.
//   2. `open(...)`: allocates a transient region via `cudaMalloc` (optionally after requesting room from a
//      `RegionLender`), selecting Streaming2Slot, FullResidentBorrowed, or ResidentAbundant automatically.
// `release()` drops the region and returns room to the lender (or keeps it resident when ResidentAbundant is active
// and `force_drop` is false). `drop()` unconditionally releases 100% of VRAM immediately.
#pragma once

#include "slender/vision/encoder_cuda.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace slender::vision {

/// Callback pair for requesting transient VRAM room from a host model (e.g. ExpertCache eviction/reclaim).
struct RegionLender {
    std::function<bool(uint64_t, std::string&)> room;
    std::function<void()> give_back;
};

class EncoderRegion {
public:
    EncoderRegion() = default;
    ~EncoderRegion() { drop(); }
    EncoderRegion(const EncoderRegion&) = delete;
    EncoderRegion& operator=(const EncoderRegion&) = delete;

    void set_lender(RegionLender lender) { lender_ = std::move(lender); }

    /// Zero-cudaMalloc attach inside a caller-owned borrowed device slab (`borrowed_ptr`, `borrowed_bytes`).
    /// Automatically selects FullResidentBorrowed if `batch_images >= 3` and `borrowed_bytes` fits full weights,
    /// otherwise Streaming2Slot.
    bool open_borrowed(CudaEncoder& enc, void* borrowed_ptr, size_t borrowed_bytes, int tokens, int batch_images,
                       std::string& err, ExecMode requested = ExecMode::Auto);

    /// Allocates a device region via `cudaMalloc` (asking `lender_` for room if configured) and attaches `enc`.
    /// When `requested == ExecMode::Auto`, queries free VRAM on the current device and picks ResidentAbundant (when
    /// free VRAM exceeds full_bytes + `abundant_headroom`), FullResidentBorrowed (when `batch_images >= 3` and room
    /// allows), or Streaming2Slot.
    bool open(CudaEncoder& enc, int tokens, std::string& err, int batch_images = 1,
              ExecMode requested = ExecMode::Auto, size_t abundant_headroom = (2ull << 30));

    /// Detaches the encoder and frees any region owned by this `EncoderRegion` (leaves borrowed slabs untouched).
    void drop();

    /// Drops the region and calls `lender_.give_back()`. When `force_drop` is false and the active mode is
    /// `ResidentAbundant`, keeps weights resident across turns for instant reuse.
    void release(bool force_drop = false);

    int tokens() const { return tokens_; }
    ExecMode mode() const { return mode_; }
    bool is_open() const { return enc_ != nullptr && tokens_ > 0; }
    bool owns_allocation() const { return owned_region_ != nullptr; }

private:
    CudaEncoder* enc_ = nullptr;
    RegionLender lender_;
    void* owned_region_ = nullptr;
    int tokens_ = 0;
    ExecMode mode_ = ExecMode::Streaming2Slot;
    bool lent_ = false;
};

}  // namespace slender::vision
