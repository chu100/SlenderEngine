// include/slender/vision/encoder_cuda.hpp - adaptive on-demand CUDA vision encoder for Qwen4 and Gemma 4.
//
// Design highlights:
//   - 0 MiB VRAM at rest: `stage()` packs the mmproj GGUF once into pinned host RAM (`cudaHostAlloc`, with automatic
//     pageable fallback if RAM/pinned quota is constrained).
//   - Three adaptive execution modes selected automatically from borrowed/free VRAM and batch count K:
//       (a) Streaming2Slot      : 2-slot double-buffered layer streaming (~180-350 MiB VRAM) overlapping async H2D of
//                                 layer l+1 on copy_stream with compute of layer l on compute stream — works for BOTH
//                                 Qwen4 and Gemma 4 inside ExpertCache tail loan or G4PrefillWorkspace!
//       (b) FullResidentBorrowed: when K >= 3 images and borrowed region fits full weights (~1.05-1.31 GiB), uploads
//                                 once and encodes images 2..K at pure GPU compute speed.
//       (c) ResidentAbundant    : optional attach-and-keep mode for >=24 GB cards with spare free VRAM, with instant
//                                 `detach()` releasing 100% of VRAM back to 0 MiB.
//   - Zero extra cuBLAS context: `create()` accepts an optional caller-owned `cublasHandle_t` (opaque void*) so callers
//     reuse Prefill's existing cuBLAS handle (~130 MiB VRAM saved).
//   - Direct GPU output (`encode_rgb_to_device`, `encode_patches_to_device`): writes [out_rows][proj] fp32 embeddings
//     straight into caller device memory with zero D2H / disk / H2D roundtrip.
//   - GPU 2-pass separable bicubic resize + GPU RGB-u8 -> normalized BF16 patchify + fused residual+norm epilogues.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "slender/vision/mmproj.hpp"
#include "slender/vision/preprocess.hpp"

namespace slender::vision {

/// Optional debug/parity tap callback receiving intermediate activations on host.
using TapFn = std::function<void(const std::string& name, const float* data, size_t n)>;

/// Adaptive GPU memory execution mode for `CudaEncoder`.
enum class ExecMode {
    Auto = 0,               ///< Select automatically from available VRAM, batch count K, and free VRAM headroom.
    Streaming2Slot,         ///< Head weights + 2 layer slots + work buffers (~180-350 MiB); streams layers async.
    FullResidentBorrowed,   ///< All weights + work buffers (~1.05-1.31 GiB) in a temporary borrowed region.
    ResidentAbundant,       ///< All weights + work buffers kept resident across turns on abundant-VRAM GPUs.
};

/// Human-readable name for logging/diagnostics.
const char* exec_mode_name(ExecMode mode);

/// Result of `CudaEncoder::select_plan()`.
struct EncoderPlan {
    ExecMode mode = ExecMode::Streaming2Slot;
    size_t vram_bytes = 0;
    size_t weights_vram_bytes = 0;
    size_t work_vram_bytes = 0;
};

class CudaEncoder {
public:
    CudaEncoder();
    ~CudaEncoder();
    CudaEncoder(const CudaEncoder&) = delete;
    CudaEncoder& operator=(const CudaEncoder&) = delete;

    /// Stages `mp` once into host memory (pinned via `cudaHostAlloc` when `prefer_pinned` is true, falling back
    /// automatically to pageable RAM if pinning fails). Occupies 0 bytes of VRAM.
    bool stage(const Mmproj& mp, bool prefer_pinned, std::string& err);

    /// Fast metadata-only preparation (~1 ms): validates the mmproj GGUF header, projector kind, embedding width
    /// (`expected_n_embd > 0`), and required tensor directory without allocating or packing host weights yet.
    /// Call `start_stage_async()` (e.g. right after READY) and/or `ensure_staged(err)` before first encode.
    bool prepare_lazy(const std::string& path, const char* expected_projector, int expected_n_embd,
                      bool prefer_pinned, int device, std::string& err);

    /// Starts staging a lazily prepared mmproj on a background thread into page-aligned pageable host RAM
    /// (zero CUDA calls on the background thread; idempotent, non-blocking). Cleanly cancelled and joined in `~CudaEncoder()`.
    void start_stage_async();

    /// Ensures host weights are staged (waits for background staging if running, or stages synchronously if not
    /// started yet). Returns true iff weights are ready in host RAM.
    bool ensure_staged(std::string& err);

    /// Creates CUDA stream(s), events, and (unless `external_cublas_handle` is provided) a cuBLAS handle on the
    /// current CUDA device. Pass `cublasHandle_t` as `void*` to reuse an existing handle (~130 MiB VRAM saved).
    /// Pass `cudaStream_t` as `void*` for `external_stream` to run compute on an existing stream (optional).
    bool create(std::string& err, void* external_cublas_handle = nullptr, void* external_stream = nullptr);

    /// Standalone convenience initializer: `stage` + `create` + allocates own device arena + `attach`.
    bool init(const Mmproj& mp, int max_tokens, std::string& err, ExecMode mode = ExecMode::Streaming2Slot,
              void* external_cublas_handle = nullptr);

    // ---- Queries & Memory Planning ----
    bool staged() const;
    /// True if weights are already staged OR validly prepared for lazy/background staging.
    bool available() const;
    bool attached() const;
    bool is_pinned() const;
    ProjectorKind kind() const;
    const Hparams& hp() const;
    ExecMode attached_mode() const;

    size_t weights_bytes() const;            ///< Full packed weight image bytes (host RAM; also FullResident VRAM).
    size_t streaming_weights_bytes() const;  ///< Device weight bytes for Streaming2Slot (static head + 2 layer slots).
    size_t layer_bytes() const;              ///< Byte size of one transformer block in the packed image.
    size_t work_bytes(int max_tokens) const; ///< Device scratch/activation bytes for `max_tokens` merged/pooled tokens.
    size_t arena_bytes(int max_tokens, ExecMode mode = ExecMode::Streaming2Slot) const;
    size_t device_bytes() const;             ///< Currently attached arena bytes (0 when detached).
    int max_tokens() const;                  ///< Currently attached max_tokens capacity (0 when detached).

    /// Selects the optimal execution mode given `available_vram` (borrowed or allocatable), `batch_images` (K),
    /// optional `requested` override, and `abundant_free_vram` (total free VRAM on card; 0 disables ResidentAbundant).
    EncoderPlan select_plan(int max_tokens, size_t available_vram, int batch_images = 1,
                            ExecMode requested = ExecMode::Auto, size_t abundant_free_vram = 0,
                            size_t abundant_headroom = (2ull << 30)) const;

    // ---- Attach / Detach (On-Demand VRAM Lifecycle) ----
    /// Attaches to caller-provided device memory `[arena, arena + bytes)` (at least `arena_bytes(max_tokens, mode)`).
    /// Uploads static weights (Streaming2Slot) or all weights (FullResidentBorrowed / ResidentAbundant).
    bool attach(void* arena, size_t bytes, int max_tokens, std::string& err,
                ExecMode mode = ExecMode::Streaming2Slot);

    /// Synchronizes streams, restores external cuBLAS workspace/stream if shared, and releases all pointers into
    /// `arena`. Immediately leaves 0 MiB VRAM referenced by the encoder.
    void detach();

    // ---- Direct Device-Output Encoding (Zero D2H/H2D Roundtrip) ----
    /// Encodes a host RGB-u8 image (`src_w` x `src_h`, interleaved) directly to GPU memory `d_out` (`[out_rows][proj]`
    /// fp32). When `(src_w, src_h) != (target.w, target.h)`, runs 2-pass separable bicubic resize on GPU (<0.4 ms).
    /// Uses GPU RGB-u8 -> normalized BF16 patchify for both Qwen4 and Gemma 4.
    /// If `out_stream` (a `cudaStream_t`) is non-null, records a completion event and makes `out_stream` wait on it
    /// asynchronously without stalling the host; if `out_stream` is null, synchronizes the encoder's stream.
    bool encode_rgb_to_device(const uint8_t* h_rgb, int src_w, int src_h, Size target, float* d_out, int& out_rows,
                              void* out_stream = nullptr, const TapFn& tap = {});

    /// Encodes pre-patchified Qwen4 float32 patches (`[n][768]` still or `[n][1536]` video group) directly to GPU
    /// memory `d_out` (`[out_rows][proj]` fp32).
    bool encode_patches_to_device(const std::vector<float>& patches, Size canvas, float* d_out, int& out_rows,
                                  void* out_stream = nullptr, const TapFn& tap = {});

    // ---- Host-Output Encoding (Parity & Convenience) ----
    /// Encodes host RGB-u8 (`src_w` x `src_h`) with GPU resize to `target` + GPU patchify -> host fp32 vector.
    bool encode_rgb(const uint8_t* h_rgb, int src_w, int src_h, Size target, std::vector<float>& out, int& out_rows,
                    const TapFn& tap = {});

    /// Legacy/basalt-compatible Qwen4 path taking pre-patchified float32 rows (`[n][768]` or `[n][1536]`).
    bool encode(const std::vector<float>& patches, Size canvas, std::vector<float>& out, const TapFn& tap = {});

    /// Legacy/basalt-compatible Gemma 4 path taking an already-sized whole-cell RGB Image.
    bool encode_padded(const Image& img, std::vector<float>& out, const TapFn& tap = {});

    /// End-to-end helper: plans target canvas (`fit_size` for Qwen4 or `plan_gemma4_image` for Gemma 4), composites
    /// alpha over white if present, GPU-resizes, and encodes into host `out`.
    bool encode_image(const Image& img, const std::vector<uint8_t>& alpha, int max_tokens_budget,
                      std::vector<float>& out, Size& encoded_canvas, int& out_rows, const TapFn& tap = {});

    /// Standalone GPU 2-pass separable bicubic resize (Pillow-exact 22-bit fixed-point taps) on host RGB buffers.
    bool resize_rgb_gpu(const uint8_t* h_src_rgb, int sw, int sh, uint8_t* h_dst_rgb, int dw, int dh,
                        std::string& err);

    /// Toggle fused residual+norm epilogue kernels (default true; disable for A/B parity verification).
    void set_fused_epilogue(bool enable);
    bool fused_epilogue() const;

    std::string last_error() const;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

/// Returns true when lazy/background mmproj staging is enabled (SLENDER_LAZY_VISION, default 1; 0 opts out).
bool lazy_vision_enabled();

/// Launches one empty kernel on the current device to verify binary compute capability compatibility.
bool probe_device(std::string& err);

/// Returns the current CUDA driver context (`CUcontext`) via runtime entry point, or nullptr if unavailable.
void* current_context();

}  // namespace slender::vision
