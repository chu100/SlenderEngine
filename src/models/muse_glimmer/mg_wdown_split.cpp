// src/models/muse_glimmer/mg_wdown_split.cpp - MG-2: 1-col-contiguous W_down + exact INT8a zero-skip CPU GEMV.
#include "mg_wdown_split.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace slender::muse_glimmer {
namespace {

// Exact IEEE-754 half-precision (binary16) to float32 conversion (CPU-only, zero CUDA header needed).
inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// Reads one 4-bit code from a CodeStrips Col4Interleaved buffer at (row, col).
inline uint8_t read_col4_nibble(const uint8_t* low_codes, int64_t chunks, int64_t row, int64_t col) {
    const int64_t s = row >> 4;
    const int64_t ri = row & 15;
    const int64_t ch = col >> 5;
    const int64_t lc = col & 31;
    const int64_t tile = lc >> 2;
    const int64_t sub = lc & 3;
    const uint8_t* ptr = low_codes + (s * chunks + ch) * 256 + tile * 32 + ri * 2;
    uint16_t packed = 0;
    std::memcpy(&packed, ptr, 2);
    return static_cast<uint8_t>((packed >> (sub * 4)) & 0x0Fu);
}

struct MgWDownJob {
    const MgWDown1Col* w = nullptr;
    const int8_t* q_act = nullptr;
    float act_scale = 1.0f;
    float* y_out = nullptr;
};

}  // namespace

bool pack_wdown_1col(const slender::kernels::IntGroups& desc,
                     const slender::kernels::StripLayout& layout,
                     const uint8_t* src_buf,
                     int row_begin,
                     int num_rows,
                     MgWDown1Col& out,
                     std::string& err) {
    if (src_buf == nullptr || layout.rows <= 0 || layout.cols <= 0 || (layout.cols % 256) != 0) {
        err = "muse_glimmer pack_wdown_1col: invalid source layout (cols must be multiple of 256)";
        return false;
    }
    if (desc.bits != 4 || desc.order != slender::kernels::CodeOrder::Col4Interleaved) {
        err = "muse_glimmer pack_wdown_1col: expected 4-bit Col4Interleaved source";
        return false;
    }
    if (row_begin < 0 || num_rows <= 0 || row_begin + num_rows > layout.rows) {
        err = "muse_glimmer pack_wdown_1col: row slice out of bounds";
        return false;
    }
    const uint8_t* low_codes = src_buf + layout.low_codes_off;
    const uint16_t* scales_f16 = reinterpret_cast<const uint16_t*>(src_buf + layout.scales_off);
    const uint16_t* offsets_f16 = reinterpret_cast<const uint16_t*>(src_buf + layout.offsets_off);

    out.rows = num_rows;
    out.cols = static_cast<int>(layout.cols);
    out.row_begin = row_begin;
    out.groups = static_cast<int>(layout.groups);
    out.col_stride_bytes = (num_rows + 1) / 2;
    out.col_packed.assign(static_cast<size_t>(out.cols) * static_cast<size_t>(out.col_stride_bytes), 0u);
    out.scales.resize(static_cast<size_t>(num_rows) * static_cast<size_t>(out.groups));
    out.offsets.resize(static_cast<size_t>(num_rows) * static_cast<size_t>(out.groups));

    // Unpack scales & offsets (stored strip-major [s, g, ri] in CodeStrips).
    for (int lr = 0; lr < num_rows; ++lr) {
        const int64_t r = row_begin + lr;
        const int64_t s = r >> 4;
        const int64_t ri = r & 15;
        for (int g = 0; g < out.groups; ++g) {
            const size_t src_idx = static_cast<size_t>(s * layout.groups + g) * 16u + static_cast<size_t>(ri);
            const size_t dst_idx = static_cast<size_t>(lr) * static_cast<size_t>(out.groups) + static_cast<size_t>(g);
            out.scales[dst_idx] = f16_to_f32(scales_f16[src_idx]);
            out.offsets[dst_idx] = f16_to_f32(offsets_f16[src_idx]);
        }
    }

    // Transpose 4-bit codes into 1-col-contiguous layout.
    for (int c = 0; c < out.cols; ++c) {
        uint8_t* dst_col = out.col_packed.data() + static_cast<size_t>(c) * static_cast<size_t>(out.col_stride_bytes);
        for (int lr = 0; lr < num_rows; ++lr) {
            const uint8_t q = read_col4_nibble(low_codes, layout.chunks, row_begin + lr, c);
            if ((lr & 1) == 0) {
                dst_col[lr >> 1] = q;
            } else {
                dst_col[lr >> 1] |= static_cast<uint8_t>(q << 4);
            }
        }
    }
    return true;
}

float quantize_int8a_rtne(const float* x, int n, int8_t* q_out, float* out_zero_frac) {
    float amax = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float a = std::fabs(x[i]);
        if (a > amax) amax = a;
    }
    const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int zeros = 0;
    for (int i = 0; i < n; ++i) {
        float v = std::nearbyintf(x[i] * inv_scale);
        if (v > 127.0f) v = 127.0f;
        if (v < -127.0f) v = -127.0f;
        const int8_t q = static_cast<int8_t>(v);
        q_out[i] = q;
        if (q == 0) ++zeros;
    }
    if (out_zero_frac) {
        *out_zero_frac = (n > 0) ? (static_cast<float>(zeros) / static_cast<float>(n)) : 0.0f;
    }
    return scale;
}

struct MgWDownCpuPool::Impl {
    int nt = 1;
    std::atomic<uint64_t> epoch{0};
    std::atomic<int> done{0};
    std::atomic<bool> stop{false};
    MgWDownJob job{};
    std::vector<std::thread> workers;

    explicit Impl(int n) : nt(std::max(1, n)) {
        if (nt > 1) {
            workers.reserve(static_cast<size_t>(nt - 1));
            for (int tid = 1; tid < nt; ++tid) {
                workers.emplace_back([this, tid]() { worker_loop(tid); });
            }
        }
    }

    ~Impl() {
        stop.store(true, std::memory_order_release);
        epoch.fetch_add(1, std::memory_order_release);
        for (auto& t : workers) {
            if (t.joinable()) t.join();
        }
    }

    void run_slice(int tid) {
        const MgWDownJob& j = job;
        const MgWDown1Col& w = *j.w;
        // Partition rows evenly (byte-aligned to 2 rows) across threads -> zero reduction / atomic needed!
        const int r_pairs = (w.rows + 1) / 2;
        const int p0 = static_cast<int>((static_cast<int64_t>(tid) * r_pairs) / nt);
        const int p1 = static_cast<int>((static_cast<int64_t>(tid + 1) * r_pairs) / nt);
        const int r0 = p0 * 2;
        const int r1 = std::min(p1 * 2, w.rows);
        if (r0 >= r1) return;

        const int slice_len = r1 - r0;
        std::vector<float> acc(static_cast<size_t>(slice_len), 0.0f);
        std::vector<int32_t> grp_qsum(static_cast<size_t>(slice_len), 0);

        for (int g = 0; g < w.groups; ++g) {
            std::fill(grp_qsum.begin(), grp_qsum.end(), 0);
            int32_t grp_act_sum = 0;
            const int c0 = g * 256;
            const int c1 = c0 + 256;
            for (int c = c0; c < c1; ++c) {
                const int8_t qa = j.q_act[c];
                if (qa == 0) continue;  // Exact INT8a zero-skip: skips ENTIRE column contiguously!
                const int32_t a_i32 = static_cast<int32_t>(qa);
                grp_act_sum += a_i32;
                const uint8_t* col_ptr = w.col_packed.data() +
                                         static_cast<size_t>(c) * static_cast<size_t>(w.col_stride_bytes) +
                                         static_cast<size_t>(p0);
                for (int lr = r0; lr < r1; lr += 2) {
                    const uint8_t byte = col_ptr[(lr - r0) >> 1];
                    grp_qsum[static_cast<size_t>(lr - r0)] += a_i32 * static_cast<int32_t>(byte & 0x0Fu);
                    if (lr + 1 < r1) {
                        grp_qsum[static_cast<size_t>(lr - r0 + 1)] +=
                            a_i32 * static_cast<int32_t>((byte >> 4) & 0x0Fu);
                    }
                }
            }
            if (grp_act_sum == 0) {
                // Even if non-zero acts canceled out, check if any non-zero q_act existed via loop result.
            }
            const float fas = static_cast<float>(grp_act_sum);
            for (int i = 0; i < slice_len; ++i) {
                const size_t idx = static_cast<size_t>(r0 + i) * static_cast<size_t>(w.groups) +
                                   static_cast<size_t>(g);
                const float sc = w.scales[idx];
                const float off = w.offsets[idx];
                acc[static_cast<size_t>(i)] += (static_cast<float>(grp_qsum[static_cast<size_t>(i)]) + off * fas) * sc;
            }
        }

        for (int i = 0; i < slice_len; ++i) {
            j.y_out[r0 + i] = acc[static_cast<size_t>(i)] * j.act_scale;
        }
    }

    void worker_loop(int tid) {
        uint64_t seen = 0;
        while (true) {
            uint64_t cur = epoch.load(std::memory_order_acquire);
            while (cur == seen) {
#if defined(_MSC_VER)
                _mm_pause();
#elif defined(__x86_64__)
                __builtin_ia32_pause();
#endif
                cur = epoch.load(std::memory_order_acquire);
            }
            if (stop.load(std::memory_order_acquire)) break;
            seen = cur;
            run_slice(tid);
            done.fetch_add(1, std::memory_order_release);
        }
    }
};

MgWDownCpuPool::MgWDownCpuPool(int num_threads) {
    int nt = num_threads;
    if (nt <= 0) {
        const unsigned hc = std::thread::hardware_concurrency();
        nt = (hc > 0) ? static_cast<int>(std::min<unsigned>(hc, 16u)) : 1;
    }
    impl_ = std::make_unique<Impl>(nt);
}

MgWDownCpuPool::~MgWDownCpuPool() = default;

int MgWDownCpuPool::num_threads() const { return impl_ ? impl_->nt : 0; }

void MgWDownCpuPool::gemv_sparse_int8a(const MgWDown1Col& w,
                                       const int8_t* q_act,
                                       float act_scale,
                                       float* y_out) {
    if (!impl_ || !w.valid() || q_act == nullptr || y_out == nullptr) return;
    Impl& m = *impl_;
    m.job.w = &w;
    m.job.q_act = q_act;
    m.job.act_scale = act_scale;
    m.job.y_out = y_out;
    m.done.store(0, std::memory_order_relaxed);
    if (m.nt > 1) m.epoch.fetch_add(1, std::memory_order_release);
    m.run_slice(0);
    while (m.done.load(std::memory_order_acquire) < m.nt - 1) {
#if defined(_MSC_VER)
        _mm_pause();
#elif defined(__x86_64__)
        __builtin_ia32_pause();
#endif
    }
}

}  // namespace slender::muse_glimmer
