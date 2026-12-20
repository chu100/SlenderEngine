// src/models/muse_glimmer/mg_wdown_split.hpp - MG-2: 1-col-contiguous W_down + exact INT8a zero-skip + B4 split.
//
// Implements the RT-2 battle-hardened Muse Glimmer 1.5 W_down offload format:
//   - 1-column-contiguous INT4 asym g256 (PreScaleF16): W[r, c] = (q + off_f16) * scale_f16.
//   - Skipping exact `q_act[c] == 0` skips the ENTIRE column contiguously (~35% measured on Muse Glimmer 1.5).
//   - B4 Row-Split default: 22.8% rows (1,516) on GPU || 77.2% rows (5,140) on CPU (NO dual-bus H2D; RT-2 verified).
//   - 100% CUDA-free header.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "slender/kernels/int_groups.hpp"

namespace slender::muse_glimmer {

/// 1-column-contiguous representation of rows `[row_begin, row_begin + num_rows)` of `W_down` [R, C].
/// Each column `c` stores `ceil(num_rows / 2)` packed INT4 bytes contiguously (low nibble = even local row,
/// high nibble = odd local row), matching PreScaleF16 g256 scales/offsets stored `[num_rows, C / 256]`.
struct MgWDown1Col {
    int rows = 0;
    int cols = 0;
    int row_begin = 0;
    int groups = 0;                      // cols / 256
    int col_stride_bytes = 0;            // (rows + 1) / 2
    std::vector<uint8_t> col_packed;     // [cols, col_stride_bytes]
    std::vector<float> scales;           // [rows, groups] widened to FP32 for fast CPU FMA
    std::vector<float> offsets;          // [rows, groups]

    bool valid() const { return rows > 0 && cols > 0 && !col_packed.empty(); }
};

/// Repacks rows `[row_begin, row_begin + num_rows)` from a CodeStrips `INT4 asym g256 PreScaleF16` buffer
/// into 1-column-contiguous layout for exact-zero-skipping CPU GEMV.
bool pack_wdown_1col(const slender::kernels::IntGroups& desc,
                     const slender::kernels::StripLayout& layout,
                     const uint8_t* src_buf,
                     int row_begin,
                     int num_rows,
                     MgWDown1Col& out,
                     std::string& err);

/// Dynamic per-token symmetric INT8 quantization (RTNE) per Muse Glimmer 1.5 `qat_quantization_spec.json`.
/// Returns the float scale `s` such that `x[i] ≈ q[i] * s`, and exact zero fraction in `[0, 1]`.
float quantize_int8a_rtne(const float* x, int n, int8_t* q_out, float* out_zero_frac = nullptr);

/// Single-barrier multi-threaded CPU sparse GEMV over `MgWDown1Col` skipping exact `q_act[c] == 0` columns.
class MgWDownCpuPool {
public:
    explicit MgWDownCpuPool(int num_threads = 0);
    ~MgWDownCpuPool();
    MgWDownCpuPool(const MgWDownCpuPool&) = delete;
    MgWDownCpuPool& operator=(const MgWDownCpuPool&) = delete;

    /// Computes `y_out[0..w.rows-1]` from INT8-quantized `q_act[0..w.cols-1]` with scale `act_scale`.
    /// Exact `q_act[c] == 0` columns are skipped completely without touching `col_packed[c]`.
    void gemv_sparse_int8a(const MgWDown1Col& w,
                           const int8_t* q_act,
                           float act_scale,
                           float* y_out);

    int num_threads() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// Recommended B4 Row-Split geometry (22.8% GPU rows || 77.2% CPU rows, rounded to 16-row strip boundary).
inline int mg_b4_gpu_rows(int total_rows) {
    const int approx = static_cast<int>(total_rows * 0.228);
    return (approx / 16) * 16;  // 6656 -> 1504 (or 1520), aligned to CodeStrips 16-row strips
}

}  // namespace slender::muse_glimmer
