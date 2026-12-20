// src/vision/encoder_region.cpp - see include/slender/vision/encoder_region.hpp.
#include "slender/vision/encoder_region.hpp"

#include <cuda_runtime.h>

namespace slender::vision {

bool EncoderRegion::open_borrowed(CudaEncoder& enc, void* borrowed_ptr, size_t borrowed_bytes, int tokens,
                                  int batch_images, std::string& err, ExecMode requested) {
    drop();
    if (!borrowed_ptr || borrowed_bytes == 0) {
        err = "borrowed VRAM region is null or empty";
        return false;
    }
    // Never pick ResidentAbundant on a borrowed transient slab: cap at FullResidentBorrowed vs Streaming2Slot.
    ExecMode req = (requested == ExecMode::ResidentAbundant) ? ExecMode::FullResidentBorrowed : requested;
    const EncoderPlan plan = enc.select_plan(tokens, borrowed_bytes, batch_images, req, 0, 0);
    if (plan.vram_bytes == 0 || borrowed_bytes < plan.vram_bytes) {
        err = "borrowed VRAM region (" + std::to_string((unsigned long long) (borrowed_bytes >> 20)) +
              " MiB) is smaller than required (" + std::to_string((unsigned long long) (plan.vram_bytes >> 20)) +
              " MiB for " + exec_mode_name(plan.mode) + ")";
        return false;
    }
    if (!enc.attach(borrowed_ptr, borrowed_bytes, tokens, err, plan.mode)) return false;
    enc_ = &enc;
    owned_region_ = nullptr;
    tokens_ = tokens;
    mode_ = plan.mode;
    lent_ = false;
    return true;
}

bool EncoderRegion::open(CudaEncoder& enc, int tokens, std::string& err, int batch_images, ExecMode requested,
                         size_t abundant_headroom) {
    // Reuse an already-open ResidentAbundant region when it already covers `tokens`.
    if (enc_ == &enc && owned_region_ != nullptr && mode_ == ExecMode::ResidentAbundant && tokens_ >= tokens) {
        return true;
    }
    drop();
    enc_ = &enc;

    size_t free_vram = 0, total_vram = 0;
    if (cudaMemGetInfo(&free_vram, &total_vram) != cudaSuccess) {
        (void) cudaGetLastError();
        free_vram = 0;
        total_vram = 0;
    }
    // ResidentAbundant is intended for abundant-VRAM GPUs (e.g. >= 24 GB) or when free VRAM comfortably covers full
    // weights + headroom. If a lender is installed, only consider ResidentAbundant when free VRAM already suffices
    // without borrowing from the lender.
    const size_t abundant_avail = (total_vram >= (22ull << 30)) ? free_vram : 0;
    const size_t avail_for_plan = lender_.room ? enc.arena_bytes(tokens, ExecMode::FullResidentBorrowed) : free_vram;
    const EncoderPlan plan =
        enc.select_plan(tokens, avail_for_plan, batch_images, requested, abundant_avail, abundant_headroom);
    const size_t bytes = plan.vram_bytes;
    if (bytes == 0) {
        enc_ = nullptr;
        err = "invalid vision encoder token capacity";
        return false;
    }

    if (lender_.room && plan.mode != ExecMode::ResidentAbundant) {
        lent_ = true;
        if (!lender_.room((uint64_t) bytes, err)) {
            lent_ = false;
            enc_ = nullptr;
            return false;
        }
    }
    if (cudaMalloc(&owned_region_, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        owned_region_ = nullptr;
        if (lent_) {
            lent_ = false;
            if (lender_.give_back) lender_.give_back();
        }
        enc_ = nullptr;
        err = "no device memory for the vision encoder (" + std::to_string((unsigned long long) (bytes >> 20)) +
              " MiB, mode " + exec_mode_name(plan.mode) + ")";
        return false;
    }
    if (!enc.attach(owned_region_, bytes, tokens, err, plan.mode)) {
        drop();
        if (lent_) {
            lent_ = false;
            if (lender_.give_back) lender_.give_back();
        }
        return false;
    }
    tokens_ = tokens;
    mode_ = plan.mode;
    return true;
}

void EncoderRegion::drop() {
    if (enc_) {
        enc_->detach();
    }
    if (owned_region_) {
        cudaFree(owned_region_);
        owned_region_ = nullptr;
    }
    enc_ = nullptr;
    tokens_ = 0;
    mode_ = ExecMode::Streaming2Slot;
}

void EncoderRegion::release(bool force_drop) {
    if (!force_drop && owned_region_ != nullptr && mode_ == ExecMode::ResidentAbundant) {
        return;
    }
    drop();
    if (!lent_) return;
    lent_ = false;
    if (lender_.give_back) lender_.give_back();
}

}  // namespace slender::vision
