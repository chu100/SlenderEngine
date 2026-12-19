// include/slender/vision/mrope_positions.hpp - 3D M-RoPE rotary positions for prompts with images/video (Qwen3-VL / Qwen4).
//
// Text tokens take the running position on all three axes (t, h, w). Each contiguous run of pad tokens takes the next
// grid of merged tokens: row y, column x at t = p, h = p + y, w = p + x, and text following it continues at
// p + max(nx, ny).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace slender::vision {

struct MediaGrid {
    int64_t rows = 0, nx = 0, ny = 0;   ///< merged tokens, rows == nx * ny
};

/// Fills `pos` (`cells` x 3: t, h, w) for the first `n` tokens of `ids` and the `cells - n` positions after them, and
/// `runs` with each grid's starting token index. Returns "" on success or an error description on mismatch.
std::string mrope_positions(const int64_t* ids, int64_t n, const std::vector<int64_t>& pads,
                            const std::vector<MediaGrid>& grids, int64_t cells, int32_t* pos,
                            std::vector<int64_t>& runs);

}  // namespace slender::vision
