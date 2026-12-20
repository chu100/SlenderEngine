// src/models/nemochonk/nc_cpu_expert.cpp - Fused single-barrier CPU W4A16 MXFP4 expert runner (NC-4).
#include "nc_cpu_expert.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace slender::nemochonk {
namespace {

constexpr int8_t kFp4E2M1x2[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

inline float e8m0_to_f32(uint8_t b) {
    const uint32_t bits = (b == 0) ? 0x00400000u : (static_cast<uint32_t>(b) << 23);
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline float clamped_relu2_scalar(float v, bool bf16_clamp, float clamp_scale) {
    if (v <= 0.0f) return 0.0f;
    float s = v * v;
    if (bf16_clamp) {
        const float hi = clamp_scale;
        if (s > hi) s = hi;
        uint32_t u = 0;
        std::memcpy(&u, &s, 4);
        u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
        std::memcpy(&s, &u, 4);
    }
    return s;
}

// Evaluates rows [r_begin, r_end) of a Col4Interleaved MXFP4 matrix (`strip_rows` = 16, `chunk_cols` = 32).
void col4_mxfp4_gemv_rows(const uint8_t* buf, const slender::kernels::StripLayout& L,
                          const float* x, int row_begin, int row_end,
                          float alpha, bool apply_relu2, bool bf16_clamp, float clamp_scale, float* y) {
    const int strips = (int) L.strips;
    const int chunks = (int) L.chunks;
    const uint8_t* codes_base = buf + L.low_codes_off;
    const uint8_t* scales_base = buf + L.scales_off;
    const int strip_rows = 16;
    for (int s = 0; s < strips; ++s) {
        const int r0 = s * strip_rows;
        const int r1 = std::min(r0 + strip_rows, (int) L.rows);
        if (r1 <= row_begin || r0 >= row_end) continue;
        const int lo = std::max(r0, row_begin);
        const int hi = std::min(r1, row_end);
        float acc[16] = {};
        for (int c = 0; c < chunks; ++c) {
            const uint8_t* cb = codes_base + ((size_t) s * (size_t) chunks + (size_t) c) * 256u;
            const uint8_t* sb = scales_base + ((size_t) s * (size_t) L.groups + (size_t) c) * 16u;
            const float* xc = x + (size_t) c * 32u;
            for (int tile = 0; tile < 8; ++tile) {
                const float* xt = xc + (size_t) tile * 4u;
                const uint8_t* tile_ptr = cb + (size_t) tile * 32u;  // 16 rows * uint16_t (2 B)
                for (int r = lo; r < hi; ++r) {
                    const int lr = r - r0;
                    uint16_t packed = 0;
                    std::memcpy(&packed, tile_ptr + (size_t) lr * 2u, 2);
                    const float w0 = 0.5f * (float) kFp4E2M1x2[packed & 0x0Fu];
                    const float w1 = 0.5f * (float) kFp4E2M1x2[(packed >> 4) & 0x0Fu];
                    const float w2 = 0.5f * (float) kFp4E2M1x2[(packed >> 8) & 0x0Fu];
                    const float w3 = 0.5f * (float) kFp4E2M1x2[(packed >> 12) & 0x0Fu];
                    const float sc = e8m0_to_f32(sb[lr]);
                    acc[lr] += (w0 * xt[0] + w1 * xt[1] + w2 * xt[2] + w3 * xt[3]) * sc;
                }
            }
        }
        for (int r = lo; r < hi; ++r) {
            const int lr = r - r0;
            float v = acc[lr] * alpha;
            if (apply_relu2) v = clamped_relu2_scalar(v, bf16_clamp, clamp_scale);
            y[r] = v;
        }
    }
}

struct SpinBarrier {
    std::atomic<int> arrived{0};
    std::atomic<int> sense{0};
    int target = 1;

    explicit SpinBarrier(int n) : target(n) {}

    void wait(int& local_sense) {
        const int my_sense = local_sense ^ 1;
        local_sense = my_sense;
        if (arrived.fetch_add(1, std::memory_order_acq_rel) == target - 1) {
            arrived.store(0, std::memory_order_relaxed);
            sense.store(my_sense, std::memory_order_release);
        } else {
            while (sense.load(std::memory_order_acquire) != my_sense) {
#if defined(_MSC_VER)
                _mm_pause();
#elif defined(__x86_64__)
                __builtin_ia32_pause();
#endif
            }
        }
    }
};

struct Job {
    const uint8_t* w1_buf = nullptr;
    const uint8_t* w2_buf = nullptr;
    const slender::kernels::StripLayout* w1_layout = nullptr;
    const slender::kernels::StripLayout* w2_layout = nullptr;
    const float* x_latent = nullptr;
    float route_weight = 1.0f;
    bool bf16_clamp = false;
    float clamp_scale = 16.0f;
    float* out_latent = nullptr;
    float* mid_eh = nullptr;
    SpinBarrier* mid_barrier = nullptr;
};

}  // namespace

struct NcCpuExpertPool::Impl {
    int nt = 1;
    int main_sense = 0;
    std::atomic<uint64_t> epoch{0};
    std::atomic<int> done{0};
    std::atomic<bool> stop{false};
    Job job{};
    SpinBarrier mid_bar{1};
    std::vector<std::thread> workers;

    explicit Impl(int n) : nt(std::max(1, n)), mid_bar(std::max(1, n)) {
        if (nt > 1) {
            workers.reserve((size_t) (nt - 1));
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

    void run_slice(int tid, int& local_sense) {
        const Job& j = job;
        // Phase 1: W1 + fused clamped_relu2 into mid_eh[r0..r1).
        const int eh = (int) j.w1_layout->rows;
        const int w1_r0 = (int) (((int64_t) tid * eh) / nt);
        const int w1_r1 = (int) (((int64_t) (tid + 1) * eh) / nt);
        col4_mxfp4_gemv_rows(j.w1_buf, *j.w1_layout, j.x_latent, w1_r0, w1_r1,
                             1.0f, true, j.bf16_clamp, j.clamp_scale, j.mid_eh);
        // Single in-worker spin barrier between W1 and W2 (no second pool dispatch!).
        if (nt > 1) j.mid_barrier->wait(local_sense);
        // Phase 2: W2 * route_weight into out_latent[r0..r1).
        const int lh = (int) j.w2_layout->rows;
        const int w2_r0 = (int) (((int64_t) tid * lh) / nt);
        const int w2_r1 = (int) (((int64_t) (tid + 1) * lh) / nt);
        col4_mxfp4_gemv_rows(j.w2_buf, *j.w2_layout, j.mid_eh, w2_r0, w2_r1,
                             j.route_weight, false, false, 0.0f, j.out_latent);
    }

    void worker_loop(int tid) {
        uint64_t seen = 0;
        int local_sense = 0;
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
            run_slice(tid, local_sense);
            done.fetch_add(1, std::memory_order_release);
        }
    }
};

NcCpuExpertPool::NcCpuExpertPool(int num_threads) {
    int nt = num_threads;
    if (nt <= 0) {
        const unsigned hc = std::thread::hardware_concurrency();
        nt = (hc > 0) ? (int) std::min<unsigned>(hc, 16u) : 1;
    }
    impl_ = std::make_unique<Impl>(nt);
}

NcCpuExpertPool::~NcCpuExpertPool() = default;

int NcCpuExpertPool::num_threads() const { return impl_ ? impl_->nt : 0; }

void NcCpuExpertPool::run_expert_col4_w4a16(const uint8_t* rec,
                                            const slender::kernels::StripLayout& w1_layout,
                                            const slender::kernels::StripLayout& w2_layout,
                                            const float* x_latent,
                                            float route_weight,
                                            bool bf16_clamp,
                                            float clamp_scale,
                                            float* out_latent,
                                            float* scratch_mid_eh) {
    if (!impl_ || rec == nullptr || x_latent == nullptr || out_latent == nullptr || scratch_mid_eh == nullptr) return;
    Impl& m = *impl_;
    m.job.w1_buf = rec;
    m.job.w2_buf = rec + w1_layout.total_bytes;
    m.job.w1_layout = &w1_layout;
    m.job.w2_layout = &w2_layout;
    m.job.x_latent = x_latent;
    m.job.route_weight = route_weight;
    m.job.bf16_clamp = bf16_clamp;
    m.job.clamp_scale = clamp_scale;
    m.job.out_latent = out_latent;
    m.job.mid_eh = scratch_mid_eh;
    m.job.mid_barrier = &m.mid_bar;
    m.done.store(0, std::memory_order_relaxed);
    if (m.nt > 1) m.epoch.fetch_add(1, std::memory_order_release);
    m.run_slice(0, m.main_sense);
    while (m.done.load(std::memory_order_acquire) < m.nt - 1) {
#if defined(_MSC_VER)
        _mm_pause();
#elif defined(__x86_64__)
        __builtin_ia32_pause();
#endif
    }
}

}  // namespace slender::nemochonk
