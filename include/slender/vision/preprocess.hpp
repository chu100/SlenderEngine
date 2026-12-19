// include/slender/vision/preprocess.hpp - image decode, canvas sizing, alpha compositing, bicubic resize, and patchify.
//
// Supports both Qwen3-VL / Qwen4 (`fit_size`, `to_canvas`, `normalize_planar`, `patchify`) and Gemma 4
// (`plan_gemma4_image`, `composite_alpha_white`). Every step is deterministic integer or IEEE float math.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace slender::vision {

struct Image {
    int w = 0, h = 0;
    std::vector<uint8_t> rgb;   ///< interleaved RGB, w * h * 3 bytes
};

struct Geometry {
    int patch = 16;          ///< pixels per patch side
    int merge = 2;           ///< patches per merged token side
    int min_tokens = 64;     ///< merged tokens (Qwen3-VL/Qwen4 shortest_edge, 65,536 pixels)
    int max_tokens = 4096;
};

struct Size {
    int w = 0, h = 0;
    bool operator==(const Size& o) const { return w == o.w && h == o.h; }
    bool operator!=(const Size& o) const { return !(*this == o); }
};

/// Gemma 4 aspect-ratio-preserving image plan (whole cells of k x k patches of `patch` pixels).
struct Gemma4ImagePlan {
    int w = 0, h = 0;         ///< target canvas dimensions (multiples of patch * k)
    int cols = 0, rows = 0;   ///< cells across and down
    bool resized = false;     ///< true when (w, h) differs from source
    int cells() const { return cols * rows; }
};

/// Decode guard: 64 megapixels maximum before pixel allocation.
inline constexpr int64_t kMaxImagePixels = 64ll << 20;

/// OpenAI CLIP normalisation constants (0-1 scale).
inline constexpr float kClipMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
inline constexpr float kClipStd[3] = {0.26862954f, 0.2613026f, 0.2757771f};

/// Decodes JPEG, PNG, BMP, or GIF (first frame) from memory into 3-channel RGB.
/// When `alpha` is non-null and the image has an alpha channel, stores `w * h` alpha bytes (else clears it).
bool decode_image(const uint8_t* data, size_t len, Image& out, std::string& err,
                  int64_t max_pixels = kMaxImagePixels, std::vector<uint8_t>* alpha = nullptr);

/// Composites `src` over opaque white using `alpha` (`w * h` bytes), matching PIL RGB conversion.
/// Returns a copy of `src` unchanged if `alpha` is empty.
Image composite_alpha_white(const Image& src, const std::vector<uint8_t>& alpha);

/// CPU reference Pillow-style separable bicubic resample (a = -0.5, 22-bit fixed-point taps).
Image resize_bicubic_to(const Image& src, int w, int h);

/// Qwen3-VL / Qwen4 smart_resize: canvas dimensions multiple of patch * merge within [min_tokens, max_tokens].
Size fit_size(int w, int h, const Geometry& g);

/// Gemma 4 get_aspect_ratio_preserving_size: largest whole-cell size fitting `max_cells` cells (k x k patches each).
bool plan_gemma4_image(int w, int h, int patch, int k, int max_cells, Gemma4ImagePlan& plan, std::string& err);

/// Resizes `src` to `target` canvas using CPU bicubic.
Image to_canvas(const Image& src, Size target);

/// Planar float [3][h][w] with (v - 127.5f) / 127.5f.
void normalize_planar(const Image& canvas, std::vector<float>& out);

/// Patch rows [n_patches][3 * patch * patch] (channel, row, col) in 2x2 merge order.
void patchify(const std::vector<float>& planar, Size canvas, const Geometry& g, std::vector<float>& out);

/// Canvas of whole merge groups (patch * merge pixels a side) holding a w x h image at top-left.
Size padded_canvas(int w, int h, const Geometry& g);

/// Patch rows for a padded canvas with double-BF16 CLIP normalisation (reference helper).
void patchify_padded(const Image& img, const Geometry& g, const float mean[3], const float std[3],
                     std::vector<float>& out);

}  // namespace slender::vision
