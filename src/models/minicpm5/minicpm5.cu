// src/models/minicpm5/minicpm5.cu - MiniCPM5-15B-A2.5B GGUF loader, CPU FP32 oracle & runtime backend.
//
// Architecture: `general.architecture == "minicpm5_moe"`
//   * 28 layers: layer 0 dense SwiGLU (ff=8192), layers 1..27 MoE (160 experts, top-16, ff=512) + 1 shared expert
//   * GQA 32 query heads / 2 KV heads, head_dim=128, NeoX RoPE (theta=5e6), NO QK-norm, NO sink, NO relbias
//   * Gated attention: attn_out = attn_out * sigmoid(attn_gate @ attn_norm(x)) BEFORE attn_output projection
//   * Router: sigmoid(gate_inp @ h_ffn) -> top-16 on (probs + exp_probs_b) -> gather UNBIASED probs ->
//     normalize by max(sum, 6.103515625e-5f) -> multiply by expert_weights_scale (3.66f)
//   * GPU forward (`slender::mcpm5gpu::GpuModel`) is default; `SLENDER_MCPM5_HOST=1` selects the CPU FP32 reference oracle.
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "../../../third_party/ggml/ggml-common.h"

#include "slender/artifact/dequant.hpp"
#include "slender/artifact/gguf_reader.hpp"
#include "slender/core/ctx_bound.hpp"
#include "slender/models/minicpm5.hpp"
#include "slender/runtime/backend.hpp"
#include "slender/runtime/cli.hpp"
#include "slender/runtime/driver.hpp"
#include "models/minicpm5/minicpm5.hpp"
#include "models/minicpm5/minicpm5_gpu.hpp"

namespace slender::mcpm5 {
namespace {

// ---- lightweight lazy thread pool for the CPU FP32 oracle (never spawned on the GPU path) ------------------
class HostPool {
public:
    static HostPool& instance() {
        static HostPool pool;
        return pool;
    }

    // num_threads() omitted (unused)

    void parallel_for(int count, const std::function<void(int, int)>& fn) {
        if (count <= 0) return;
        if (n_workers_ <= 1 || count < 64) {
            fn(0, count);
            return;
        }
        std::unique_lock<std::mutex> lk(mu_);
        cur_fn_ = &fn;
        cur_count_ = count;
        pending_ = n_workers_;
        ++gen_;
        cv_work_.notify_all();
        cv_done_.wait(lk, [&] { return pending_ == 0; });
        cur_fn_ = nullptr;
    }

private:
    HostPool() {
        unsigned hw = std::thread::hardware_concurrency();
        if (hw == 0) hw = 4;
        if (const char* env = std::getenv("SLENDER_MCPM5_HOST_THREADS")) {
            const int v = std::atoi(env);
            if (v > 0) hw = (unsigned) v;
        }
        n_workers_ = (int) (std::min)(hw, 32u);
        if (n_workers_ <= 1) return;
        workers_.reserve((size_t) n_workers_);
        for (int tid = 0; tid < n_workers_; ++tid) {
            workers_.emplace_back([this, tid]() {
                uint64_t my_gen = 0;
                for (;;) {
                    const std::function<void(int, int)>* fn = nullptr;
                    int count = 0;
                    {
                        std::unique_lock<std::mutex> lk(mu_);
                        cv_work_.wait(lk, [&] { return stop_ || gen_ != my_gen; });
                        if (stop_) return;
                        my_gen = gen_;
                        fn = cur_fn_;
                        count = cur_count_;
                    }
                    const int begin = (int) (((int64_t) count * tid) / n_workers_);
                    const int end = (int) (((int64_t) count * (tid + 1)) / n_workers_);
                    if (begin < end && fn != nullptr) (*fn)(begin, end);
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                        if (--pending_ == 0) cv_done_.notify_one();
                    }
                }
            });
        }
    }

    ~HostPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            cv_work_.notify_all();
        }
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    int n_workers_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    bool stop_ = false;
    uint64_t gen_ = 0;
    int pending_ = 0;
    int cur_count_ = 0;
    const std::function<void(int, int)>* cur_fn_ = nullptr;
};

// ---- scalar dequantization & dot products ------------------------------------------------------------------
inline float e8m0_to_fp32_half_host(uint8_t x) {
    const uint32_t bits = (x < 2) ? (0x00200000u << x) : (static_cast<uint32_t>(x - 1) << 23);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline float ue4m3_to_fp32_half_host(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    const int exp = (x >> 3) & 0xF;
    const int man = x & 0x7;
    const float raw = (exp == 0) ? std::ldexp((float) man, -9)
                                 : std::ldexp(1.0f + (float) man / 8.0f, exp - 7);
    return raw * 0.5f;
}

inline void dequantize_q4_1_host(const uint8_t* block, float* out) {
    const float d = slender::fp16_to_fp32(slender::read_u16(block));
    const float m = slender::fp16_to_fp32(slender::read_u16(block + 2));
    const uint8_t* qs = block + 4;
    for (int j = 0; j < 16; ++j) {
        out[j + 0]  = (float) (qs[j] & 0x0F) * d + m;
        out[j + 16] = (float) (qs[j] >> 4)   * d + m;
    }
}

inline void dequantize_q2_K_host(const uint8_t* block, float* out) {
    const uint8_t* scales = block;
    const uint8_t* q = block + 16;
    const float d = slender::fp16_to_fp32(slender::read_u16(block + 80));
    const float mn = slender::fp16_to_fp32(slender::read_u16(block + 82));
    float* y = out;
    int is = 0;
    for (int n = 0; n < 256; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc = scales[is++];
            float dl = d * (float) (sc & 0x0F), ml = mn * (float) (sc >> 4);
            for (int l = 0; l < 16; ++l) *y++ = dl * (float) ((int8_t) ((q[l] >> shift) & 3)) - ml;
            sc = scales[is++];
            dl = d * (float) (sc & 0x0F);
            ml = mn * (float) (sc >> 4);
            for (int l = 0; l < 16; ++l) *y++ = dl * (float) ((int8_t) ((q[l + 16] >> shift) & 3)) - ml;
            shift += 2;
        }
        q += 32;
    }
}

inline void dequantize_iq2_xxs_host(const uint8_t* block, float* out) {
    const float d = slender::fp16_to_fp32(slender::read_u16(block));
    const uint8_t* qs = block + 2;
    uint32_t aux32[2];
    const uint8_t* aux8 = reinterpret_cast<const uint8_t*>(aux32);
    float* y = out;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        std::memcpy(aux32, qs + 8 * ib32, 8);
        const float db = d * (0.5f + (float) (aux32[1] >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t* grid = reinterpret_cast<const uint8_t*>(iq2xxs_grid + aux8[l]);
            const uint8_t signs = ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127u];
            for (int j = 0; j < 8; ++j) {
                y[j] = db * (float) grid[j] * ((signs & kmask_iq2xs[j]) ? -1.0f : 1.0f);
            }
            y += 8;
        }
    }
}

inline void dequantize_iq2_xs_host(const uint8_t* block, float* out) {
    const float d = slender::fp16_to_fp32(slender::read_u16(block));
    const uint8_t* qs_raw = block + 2;
    const uint8_t* scales = block + 66;
    float* y = out;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const float db[2] = {
            d * (0.5f + (float) (scales[ib32] & 0x0F)) * 0.25f,
            d * (0.5f + (float) (scales[ib32] >> 4)) * 0.25f,
        };
        for (int l = 0; l < 4; ++l) {
            const uint16_t q = slender::read_u16(qs_raw + 2 * (4 * ib32 + l));
            const uint8_t* grid = reinterpret_cast<const uint8_t*>(iq2xs_grid + (q & 511u));
            const uint8_t signs = ksigns_iq2xs[q >> 9];
            const float dl = db[l / 2];
            for (int j = 0; j < 8; ++j) {
                y[j] = dl * (float) grid[j] * ((signs & kmask_iq2xs[j]) ? -1.0f : 1.0f);
            }
            y += 8;
        }
    }
}

inline void dequantize_iq2_s_host(const uint8_t* block, float* out) {
    const float d = slender::fp16_to_fp32(slender::read_u16(block));
    const uint8_t* qs = block + 2;
    const uint8_t* signs = qs + 32;
    const uint8_t* qh = block + 66;
    const uint8_t* scales = block + 74;
    float* y = out;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const float db[2] = {
            d * (0.5f + (float) (scales[ib32] & 0x0F)) * 0.25f,
            d * (0.5f + (float) (scales[ib32] >> 4)) * 0.25f,
        };
        for (int l = 0; l < 4; ++l) {
            const float dl = db[l / 2];
            const uint32_t idx = (uint32_t) qs[l] | (((uint32_t) qh[ib32] << (8 - 2 * l)) & 0x300u);
            const uint8_t* grid = reinterpret_cast<const uint8_t*>(iq2s_grid + idx);
            for (int j = 0; j < 8; ++j) {
                y[j] = dl * (float) grid[j] * ((signs[l] & kmask_iq2xs[j]) ? -1.0f : 1.0f);
            }
            y += 8;
        }
        qs += 4;
        signs += 4;
    }
}

inline void dequantize_iq3_xxs_host(const uint8_t* block, float* out) {
    const float d = slender::fp16_to_fp32(slender::read_u16(block));
    const uint8_t* qs = block + 2;
    const uint8_t* scales_and_signs = qs + 64;
    float* y = out;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        uint32_t aux32 = 0;
        std::memcpy(&aux32, scales_and_signs + 4 * ib32, 4);
        const float db = d * (0.5f + (float) (aux32 >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
            const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(iq3xxs_grid + qs[2 * l + 0]);
            const uint8_t* grid2 = reinterpret_cast<const uint8_t*>(iq3xxs_grid + qs[2 * l + 1]);
            for (int j = 0; j < 4; ++j) {
                y[j + 0] = db * (float) grid1[j] * ((signs & kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                y[j + 4] = db * (float) grid2[j] * ((signs & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
            }
            y += 8;
        }
        qs += 8;
    }
}

inline void dequantize_iq3_s_host(const uint8_t* block, float* out) {
    const float d = slender::fp16_to_fp32(slender::read_u16(block));
    const uint8_t* qs = block + 2;
    const uint8_t* qh = block + 66;
    const uint8_t* signs = block + 74;
    const uint8_t* scales = block + 106;
    float* y = out;
    for (int ib32 = 0; ib32 < 8; ib32 += 2) {
        const float db1 = d * (float) (1 + 2 * (scales[ib32 / 2] & 0x0F));
        const float db2 = d * (float) (1 + 2 * (scales[ib32 / 2] >> 4));
        for (int l = 0; l < 4; ++l) {
            const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(iq3s_grid + (qs[2 * l + 0] | (((uint32_t) qh[0] << (8 - 2 * l)) & 256u)));
            const uint8_t* grid2 = reinterpret_cast<const uint8_t*>(iq3s_grid + (qs[2 * l + 1] | (((uint32_t) qh[0] << (7 - 2 * l)) & 256u)));
            for (int j = 0; j < 4; ++j) {
                y[j + 0] = db1 * (float) grid1[j] * ((signs[l] & kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                y[j + 4] = db1 * (float) grid2[j] * ((signs[l] & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
            }
            y += 8;
        }
        qs += 8;
        signs += 4;
        for (int l = 0; l < 4; ++l) {
            const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(iq3s_grid + (qs[2 * l + 0] | (((uint32_t) qh[1] << (8 - 2 * l)) & 256u)));
            const uint8_t* grid2 = reinterpret_cast<const uint8_t*>(iq3s_grid + (qs[2 * l + 1] | (((uint32_t) qh[1] << (7 - 2 * l)) & 256u)));
            for (int j = 0; j < 4; ++j) {
                y[j + 0] = db2 * (float) grid1[j] * ((signs[l] & kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                y[j + 4] = db2 * (float) grid2[j] * ((signs[l] & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
            }
            y += 8;
        }
        qh += 2;
        qs += 8;
        signs += 4;
    }
}

inline void dequantize_iq1_s_host(const uint8_t* block, float* out) {
    const float d = slender::fp16_to_fp32(slender::read_u16(block));
    const uint8_t* qs = block + 2;
    const uint8_t* qh_raw = block + 34;
    float* y = out;
    for (int ib = 0; ib < 8; ++ib) {
        const uint16_t qhi = slender::read_u16(qh_raw + 2 * ib);
        const float dl = d * (float) (2 * ((qhi >> 12) & 7u) + 1);
        const float delta = (qhi & 0x8000u) ? -IQ1S_DELTA : IQ1S_DELTA;
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = (uint32_t) qs[l] | ((((uint32_t) qhi >> (3 * l)) & 7u) << 8);
            const int8_t* grid = reinterpret_cast<const int8_t*>(iq1s_grid + idx);
            for (int j = 0; j < 8; ++j) y[j] = dl * ((float) grid[j] + delta);
            y += 8;
        }
        qs += 4;
    }
}

inline void dequantize_iq1_m_host(const uint8_t* block, float* out) {
    const uint8_t* qs = block;
    const uint8_t* qh = block + 32;
    const uint8_t* sc_raw = block + 48;
    const uint16_t sc[4] = {
        slender::read_u16(sc_raw + 0), slender::read_u16(sc_raw + 2),
        slender::read_u16(sc_raw + 4), slender::read_u16(sc_raw + 6),
    };
    const uint16_t d_u16 = (uint16_t) ((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) |
                                       ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
    const float d = slender::fp16_to_fp32(d_u16);
    float* y = out;
    for (int ib = 0; ib < 8; ++ib) {
        const float dl1 = d * (float) (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 7u) + 1);
        const float dl2 = d * (float) (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7u) + 1);
        const uint16_t idx[4] = {
            (uint16_t) (qs[0] | (((uint32_t) qh[0] << 8) & 0x700u)),
            (uint16_t) (qs[1] | (((uint32_t) qh[0] << 4) & 0x700u)),
            (uint16_t) (qs[2] | (((uint32_t) qh[1] << 8) & 0x700u)),
            (uint16_t) (qs[3] | (((uint32_t) qh[1] << 4) & 0x700u)),
        };
        const float delta[4] = {
            (qh[0] & 0x08u) ? -IQ1M_DELTA : IQ1M_DELTA,
            (qh[0] & 0x80u) ? -IQ1M_DELTA : IQ1M_DELTA,
            (qh[1] & 0x08u) ? -IQ1M_DELTA : IQ1M_DELTA,
            (qh[1] & 0x80u) ? -IQ1M_DELTA : IQ1M_DELTA,
        };
        for (int l = 0; l < 2; ++l) {
            const int8_t* grid = reinterpret_cast<const int8_t*>(iq1s_grid + idx[l]);
            for (int j = 0; j < 8; ++j) y[j] = dl1 * ((float) grid[j] + delta[l]);
            y += 8;
        }
        for (int l = 2; l < 4; ++l) {
            const int8_t* grid = reinterpret_cast<const int8_t*>(iq1s_grid + idx[l]);
            for (int j = 0; j < 8; ++j) y[j] = dl2 * ((float) grid[j] + delta[l]);
            y += 8;
        }
        qs += 4;
        qh += 2;
    }
}

inline void dequantize_mxfp4_host(const uint8_t* block, float* out) {
    const float d = e8m0_to_fp32_half_host(block[0]);
    const uint8_t* qs = block + 1;
    for (int j = 0; j < 16; ++j) {
        out[j + 0]  = (float) kvalues_mxfp4[qs[j] & 0x0F] * d;
        out[j + 16] = (float) kvalues_mxfp4[qs[j] >> 4]   * d;
    }
}

inline void dequantize_nvfp4_host(const uint8_t* block, float* out) {
    const uint8_t* d4 = block;
    const uint8_t* qs = block + 4;
    for (int s = 0; s < 4; ++s) {
        const float d = ue4m3_to_fp32_half_host(d4[s]);
        float* yb = out + s * 16;
        const uint8_t* qb = qs + s * 8;
        for (int j = 0; j < 8; ++j) {
            yb[j + 0] = (float) kvalues_fp4[qb[j] & 0x0F] * d;
            yb[j + 8] = (float) kvalues_fp4[qb[j] >> 4]   * d;
        }
    }
}

inline bool dequantize_row(uint32_t type, const uint8_t* src, float* out, int n) {
    return dequantize_row_host(type, src, out, n);
}

inline float dot_row(uint32_t type, const uint8_t* row, const float* x, int n, float* scratch, bool& ok) {
    if (type == 8) {  // Q8_0 fast path (32 elems, 34 bytes: fp16 d + int8 qs[32])
        double acc = 0.0;
        const int nb = n / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t) b * 34;
            const float d = slender::fp16_to_fp32(slender::read_u16(blk));
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
            const float* xb = x + (size_t) b * 32;
            float s = 0.0f;
            for (int j = 0; j < 32; ++j) s += (float) qs[j] * xb[j];
            acc += (double) d * (double) s;
        }
        return (float) acc;
    }
    if (type == 0) {  // F32 fast path
        const float* w = reinterpret_cast<const float*>(row);
        double acc = 0.0;
        for (int i = 0; i < n; ++i) acc += (double) w[i] * (double) x[i];
        return (float) acc;
    }
    if (type == 1) {  // F16 fast path
        double acc = 0.0;
        for (int i = 0; i < n; ++i) acc += (double) slender::fp16_to_fp32(slender::read_u16(row + (size_t) i * 2)) * (double) x[i];
        return (float) acc;
    }
    if (type == 30) {  // BF16 fast path
        double acc = 0.0;
        for (int i = 0; i < n; ++i) acc += (double) slender::bf16_to_fp32(slender::read_u16(row + (size_t) i * 2)) * (double) x[i];
        return (float) acc;
    }
    // Generic K-quant / I-quant / FP4 fallback
    if (!dequantize_row(type, row, scratch, n)) {
        ok = false;
        return 0.0f;
    }
    double acc = 0.0;
    for (int i = 0; i < n; ++i) acc += (double) scratch[i] * (double) x[i];
    return (float) acc;
}

/// Computes `y[0..out_dim-1] = W @ x[0..in_dim-1]` where W is stored row-major [out_dim][in_dim] (GGUF [in_dim, out_dim]).
bool matvec_raw(const uint8_t* w_data, uint32_t type, uint64_t row_bytes, int in_dim, int out_dim,
                const float* x, float* y) {
    std::atomic<bool> all_ok{true};
    if (out_dim >= 256) {
        HostPool::instance().parallel_for(out_dim, [&](int r0, int r1) {
            std::vector<float> scratch;
            if (type != 8 && type != 0 && type != 1 && type != 30) scratch.resize((size_t) in_dim);
            bool local_ok = true;
            for (int r = r0; r < r1; ++r) {
                y[r] = dot_row(type, w_data + (uint64_t) r * row_bytes, x, in_dim, scratch.data(), local_ok);
            }
            if (!local_ok) all_ok.store(false, std::memory_order_relaxed);
        });
    } else {
        std::vector<float> scratch;
        if (type != 8 && type != 0 && type != 1 && type != 30) scratch.resize((size_t) in_dim);
        bool local_ok = true;
        for (int r = 0; r < out_dim; ++r) {
            y[r] = dot_row(type, w_data + (uint64_t) r * row_bytes, x, in_dim, scratch.data(), local_ok);
        }
        if (!local_ok) all_ok.store(false, std::memory_order_relaxed);
    }
    if (!all_ok.load(std::memory_order_relaxed)) {
        std::fprintf(stderr, "minicpm5 host: unsupported quant type %u (in_dim=%d)\n", type, in_dim);
        return false;
    }
    return true;
}

bool matvec(const Mcpm5Tensor& w, const float* x, float* y) {
    return matvec_raw(w.data, w.type, w.row_bytes, (int) w.ne[0], (int) w.ne[1], x, y);
}

bool matvec_expert(const Mcpm5Tensor& w3d, int expert_id, const float* x, float* y) {
    return matvec_raw(w3d.expert_data(expert_id), w3d.type, w3d.row_bytes, (int) w3d.ne[0], (int) w3d.ne[1], x, y);
}

bool read_f32_vec(const Mcpm5Tensor& t, std::vector<float>& out) {
    const int n = (int) t.ne[0];
    out.resize((size_t) n);
    if (!dequantize_row(t.type, t.data, out.data(), n)) {
        std::fprintf(stderr, "minicpm5 host: failed to dequantize 1D tensor type %u (n=%d)\n", t.type, n);
        return false;
    }
    return true;
}

void rmsnorm(const float* x, const float* w, float* out, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += (double) x[i] * (double) x[i];
    const float inv = (float) (1.0 / std::sqrt(ss / (double) n + (double) eps));
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
}

inline float sigmoidf(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float siluf(float x) {
    return x / (1.0f + std::exp(-x));
}

/// NeoX RoPE (`LLAMA_ROPE_TYPE_NEOX`): rotates pairs `(d, d + n_rot / 2)` for each head.
void apply_rope_neox(float* vec, int n_heads, int head_dim, int n_rot, int pos, float theta) {
    const int half = n_rot / 2;
    for (int h = 0; h < n_heads; ++h) {
        float* vh = vec + (size_t) h * (size_t) head_dim;
        for (int j = 0; j < half; ++j) {
            const double freq = std::pow((double) theta, -2.0 * (double) j / (double) n_rot);
            const double angle = (double) pos * freq;
            const float c = (float) std::cos(angle);
            const float s = (float) std::sin(angle);
            const float x0 = vh[j];
            const float x1 = vh[j + half];
            vh[j] = x0 * c - x1 * s;
            vh[j + half] = x0 * s + x1 * c;
        }
    }
}

}  // namespace

// ---- Public host quant helpers -----------------------------------------------------------------------------

bool quant_type_supported(uint32_t type) noexcept {
    switch (type) {
    case 0: case 1: case 2: case 3: case 6: case 7: case 8:
    case 10: case 11: case 12: case 13: case 14:
    case 16: case 17: case 18: case 19: case 20: case 21: case 22: case 23: case 29:
    case 30: case 39: case 40: case 42:
        return true;
    default:
        return false;
    }
}

bool block_geometry_host(uint32_t type, int& elems, int& bytes) noexcept {
    if (type == 19u) {  // GGML_TYPE_IQ1_S (block_iq1_s: 2 + 32 + 16 = 50 B, 256 elems)
        elems = 256;
        bytes = 50;
        return true;
    }
    return slender::block_geometry(type, elems, bytes);
}

bool dequantize_row_host(uint32_t type, const uint8_t* src, float* out, int n) {
    if (src == nullptr || out == nullptr || n < 0) return false;
    if (n == 0) return true;
    int el = 0, by = 0;
    if (!block_geometry_host(type, el, by) || (n % el) != 0) return false;
    switch (type) {
    case 0:  slender::dequantize_f32(src, out, n); return true;
    case 1:  slender::dequantize_f16(src, out, n); return true;
    case 30: slender::dequantize_bf16(src, out, n); return true;
    default: break;
    }
    const int nb = n / el;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = src + (size_t) b * (size_t) by;
        float* y = out + (size_t) b * (size_t) el;
        switch (type) {
        case 2:  slender::dequantize_q4_0(p, y); break;
        case 3:  dequantize_q4_1_host(p, y); break;
        case 6:  slender::dequantize_q5_0(p, y); break;
        case 7:  slender::dequantize_q5_1(p, y); break;
        case 8:  slender::dequantize_q8_0(p, y); break;
        case 10: dequantize_q2_K_host(p, y); break;
        case 11: slender::dequantize_q3_K(p, y); break;
        case 12: slender::dequantize_q4_K(p, y); break;
        case 13: slender::dequantize_q5_K(p, y); break;
        case 14: slender::dequantize_q6_K(p, y); break;
        case 16: dequantize_iq2_xxs_host(p, y); break;
        case 17: dequantize_iq2_xs_host(p, y); break;
        case 18: dequantize_iq3_xxs_host(p, y); break;
        case 19: dequantize_iq1_s_host(p, y); break;
        case 20: slender::dequantize_iq4_nl(p, y); break;
        case 21: dequantize_iq3_s_host(p, y); break;
        case 22: dequantize_iq2_s_host(p, y); break;
        case 23: slender::dequantize_iq4_xs(p, y); break;
        case 29: dequantize_iq1_m_host(p, y); break;
        case 39: dequantize_mxfp4_host(p, y); break;
        case 40: dequantize_nvfp4_host(p, y); break;
        case 42: slender::dequantize_q2_0(p, y); break;
        default: return false;
        }
    }
    return true;
}

// ---- Mcpm5HostState ----------------------------------------------------------------------------------------

void Mcpm5HostState::init(const Mcpm5Hparams& hp, int max_context) {
    n_layer = hp.n_layer;
    kv_dim = hp.kv_dim();
    max_ctx = (std::max)(1, max_context);
    pos = 0;
    k_cache.assign((size_t) n_layer, std::vector<float>());
    v_cache.assign((size_t) n_layer, std::vector<float>());
}

void Mcpm5HostState::reset() {
    pos = 0;
}

// ---- GGUF loader -------------------------------------------------------------------------------------------

bool load_model(std::shared_ptr<const slender::GgufModel> gm, const std::string& path,
                Mcpm5Model& out, std::string& err) {
    if (!gm) {
        err = "minicpm5_moe: null GgufModel";
        return false;
    }
    const slender::GgufFile& meta = gm->meta();
    const slender::MetaValue* arch = meta.get("general.architecture");
    if (!arch || arch->s != "minicpm5_moe") {
        err = "not a minicpm5_moe file";
        return false;
    }

    const std::string p = "minicpm5_moe.";
    auto read_num = [&](const char* key, double dflt) -> double {
        const slender::MetaValue* v = meta.get(p + key);
        if (!v) return dflt;
        if (v->is_num()) return v->num();
        if (v->type == slender::MetaType::ARRAY && !v->items.empty() && v->items[0].is_num()) {
            return v->items[0].num();
        }
        return dflt;
    };
    auto read_bool = [&](const char* key, bool dflt) -> bool {
        const slender::MetaValue* v = meta.get(p + key);
        if (!v || !v->is_num()) return dflt;
        return v->u != 0;
    };

    out = Mcpm5Model{};
    out.gm = std::move(gm);
    out.model_path = path;

    Mcpm5Hparams& hp = out.hp;
    hp.n_layer              = (int) read_num("block_count", 28);
    hp.n_layer_dense_lead   = (int) read_num("leading_dense_block_count", 1);
    hp.n_embd               = (int) read_num("embedding_length", 2048);
    hp.n_head               = (int) read_num("attention.head_count", 32);
    hp.n_head_kv            = (int) read_num("attention.head_count_kv", 2);
    hp.head_dim             = (int) read_num("attention.key_length", 128);
    const int val_dim       = (int) read_num("attention.value_length", hp.head_dim);
    hp.n_rot                = (int) read_num("rope.dimension_count", hp.head_dim);
    hp.n_ff_dense           = (int) read_num("feed_forward_length", 8192);
    hp.n_ff_exp             = (int) read_num("expert_feed_forward_length", 512);
    hp.n_exp                = (int) read_num("expert_count", 160);
    hp.n_exp_used           = (int) read_num("expert_used_count", 16);
    hp.n_exp_shared         = (int) read_num("expert_shared_count", 1);
    hp.expert_weights_scale = (float) read_num("expert_weights_scale", 3.66);
    hp.expert_weights_norm  = read_bool("expert_weights_norm", true);
    hp.rms_eps              = (float) read_num("attention.layer_norm_rms_epsilon", 1e-6);
    hp.rope_theta           = (float) read_num("rope.freq_base", 5000000.0);
    hp.vocab_size           = 130560;
    if (const slender::MetaValue* tok = meta.get("tokenizer.ggml.tokens")) {
        if (tok->type == slender::MetaType::ARRAY && tok->count > 0) {
            hp.vocab_size = (int) tok->count;
        }
    }

    if (val_dim != hp.head_dim) {
        err = "minicpm5_moe: key_length (" + std::to_string(hp.head_dim) + ") != value_length (" +
              std::to_string(val_dim) + ")";
        return false;
    }
    if (hp.n_layer <= 0 || hp.n_layer_dense_lead < 0 || hp.n_layer_dense_lead > hp.n_layer ||
        hp.n_embd <= 0 || hp.n_head <= 0 || hp.n_head_kv <= 0 || (hp.n_head % hp.n_head_kv) != 0 ||
        hp.head_dim <= 0 || hp.n_rot <= 0 || hp.n_rot > hp.head_dim || (hp.n_rot % 2) != 0 ||
        hp.n_exp < 0 || hp.n_exp_used < 0 || hp.n_exp_used > hp.n_exp || hp.n_exp_shared < 0) {
        err = "minicpm5_moe: invalid hyperparameters";
        return false;
    }

    size_t bound_count = 0;
    auto bind = [&](const std::string& name, Mcpm5Tensor& dst, int want_dims,
                    uint64_t e0, uint64_t e1, uint64_t e2, bool required) -> bool {
        size_t sh = 0;
        const slender::TensorInfo* ti = out.gm->find(name, &sh);
        if (!ti) {
            if (!required) return true;
            err = "minicpm5_moe: missing tensor '" + name + "'";
            return false;
        }
        if (!out.gm->in_bounds(*ti, sh)) {
            err = "minicpm5_moe: tensor '" + name + "' is out of bounds or unsupported type " +
                  std::to_string(ti->type);
            return false;
        }
        int be = 0, bb = 0;
        if (!quant_type_supported(ti->type) || !block_geometry_host(ti->type, be, bb) || (ti->shape[0] % (uint64_t) be) != 0) {
            err = "minicpm5_moe: tensor '" + name + "' has unsupported quant type " + std::to_string(ti->type);
            return false;
        }
        if ((int) ti->shape.size() != want_dims) {
            err = "minicpm5_moe: tensor '" + name + "' has " + std::to_string(ti->shape.size()) +
                  " dims, expected " + std::to_string(want_dims);
            return false;
        }
        if ((e0 && ti->shape[0] != e0) ||
            (want_dims >= 2 && e1 && ti->shape[1] != e1) ||
            (want_dims >= 3 && e2 && ti->shape[2] != e2)) {
            err = "minicpm5_moe: tensor '" + name + "' shape mismatch";
            return false;
        }
        dst.data = out.gm->shard(sh).tensor_data(*ti);
        dst.type = ti->type;
        dst.bytes = slender::tensor_payload_bytes(*ti);
        dst.n_dims = want_dims;
        for (int d = 0; d < 4; ++d) dst.ne[d] = (d < want_dims) ? ti->shape[(size_t) d] : 1;
        dst.row_bytes = (dst.ne[0] / (uint64_t) be) * (uint64_t) bb;
        dst.slice_bytes = dst.row_bytes * (want_dims >= 2 ? dst.ne[1] : 1);
        ++bound_count;
        return true;
    };

    // Global tensors (reconcile vocab_size with token_embd.weight rows)
    if (!bind("token_embd.weight", out.token_embd, 2, (uint64_t) hp.n_embd, 0, 0, true)) return false;
    hp.vocab_size = (int) out.token_embd.ne[1];
    if (hp.vocab_size <= 0) {
        err = "minicpm5_moe: invalid vocab_size";
        return false;
    }
    if (!bind("output_norm.weight", out.output_norm, 1, (uint64_t) hp.n_embd, 0, 0, true)) return false;
    if (!bind("output.weight", out.output, 2, (uint64_t) hp.n_embd, (uint64_t) hp.vocab_size, 0, false)) return false;
    if (!out.output.valid()) {
        out.output = out.token_embd;  // tied embeddings fallback (matches llama.cpp)
    }

    const uint64_t ne = (uint64_t) hp.n_embd;
    const uint64_t qd = (uint64_t) hp.q_dim();
    const uint64_t kvd = (uint64_t) hp.kv_dim();
    const uint64_t ffd = (uint64_t) hp.n_ff_dense;
    const uint64_t ffe = (uint64_t) hp.n_ff_exp;
    const uint64_t ffsh = (uint64_t) hp.n_ff_shexp();
    const uint64_t nexp = (uint64_t) hp.n_exp;

    out.layers.resize((size_t) hp.n_layer);
    for (int i = 0; i < hp.n_layer; ++i) {
        Mcpm5Layer& l = out.layers[(size_t) i];
        l.is_moe = hp.is_moe(i);
        const std::string b = "blk." + std::to_string(i) + ".";

        if (!bind(b + "attn_norm.weight", l.attn_norm, 1, ne, 0, 0, true)) return false;
        if (!bind(b + "attn_q.weight", l.attn_q, 2, ne, qd, 0, true)) return false;
        if (!bind(b + "attn_k.weight", l.attn_k, 2, ne, kvd, 0, true)) return false;
        if (!bind(b + "attn_v.weight", l.attn_v, 2, ne, kvd, 0, true)) return false;
        if (!bind(b + "attn_gate.weight", l.attn_gate, 2, ne, qd, 0, true)) return false;
        if (!bind(b + "attn_output.weight", l.attn_output, 2, qd, ne, 0, true)) return false;
        if (!bind(b + "ffn_norm.weight", l.ffn_norm, 1, ne, 0, 0, true)) return false;

        if (!l.is_moe) {
            if (!bind(b + "ffn_gate.weight", l.ffn_gate, 2, ne, ffd, 0, true)) return false;
            if (!bind(b + "ffn_up.weight", l.ffn_up, 2, ne, ffd, 0, true)) return false;
            if (!bind(b + "ffn_down.weight", l.ffn_down, 2, ffd, ne, 0, true)) return false;
        } else {
            if (!bind(b + "ffn_gate_inp.weight", l.ffn_gate_inp, 2, ne, nexp, 0, true)) return false;
            if (!bind(b + "exp_probs_b.bias", l.exp_probs_b, 1, nexp, 0, 0, true)) return false;
            if (!bind(b + "ffn_gate_exps.weight", l.ffn_gate_exps, 3, ne, ffe, nexp, true)) return false;
            if (!bind(b + "ffn_up_exps.weight", l.ffn_up_exps, 3, ne, ffe, nexp, true)) return false;
            if (!bind(b + "ffn_down_exps.weight", l.ffn_down_exps, 3, ffe, ne, nexp, true)) return false;
            if (hp.n_exp_shared > 0) {
                if (!bind(b + "ffn_gate_shexp.weight", l.ffn_gate_shexp, 2, ne, ffsh, 0, true)) return false;
                if (!bind(b + "ffn_up_shexp.weight", l.ffn_up_shexp, 2, ne, ffsh, 0, true)) return false;
                if (!bind(b + "ffn_down_shexp.weight", l.ffn_down_shexp, 2, ffsh, ne, 0, true)) return false;
            }
        }
    }

    std::fprintf(stderr,
                 "slenderengine: minicpm5_moe loaded: %d layers (%d dense + %d MoE), n_embd=%d, "
                 "heads=%d/%d x %d, experts=%d top-%d (shared=%d, ff_exp=%d, scale=%.4g, norm=%d), "
                 "vocab=%d, rope_theta=%.0f, %zu tensors (%s)\n",
                 hp.n_layer, hp.n_layer_dense_lead, hp.n_layer - hp.n_layer_dense_lead, hp.n_embd,
                 hp.n_head, hp.n_head_kv, hp.head_dim, hp.n_exp, hp.n_exp_used, hp.n_exp_shared,
                 hp.n_ff_exp, (double) hp.expert_weights_scale, hp.expert_weights_norm ? 1 : 0,
                 hp.vocab_size, (double) hp.rope_theta, bound_count,
                 slender::ggml_type_name(out.layers[0].attn_q.type));
    return true;
}

// ---- CPU FP32 reference oracle -----------------------------------------------------------------------------

bool host_forward_token(const Mcpm5Model& model, Mcpm5HostState& st, int32_t tok, int pos, float* logits_out) {
    const Mcpm5Hparams& hp = model.hp;
    if (pos < 0 || pos >= st.max_ctx) return false;
    if (tok < 0 || tok >= hp.vocab_size) {
        int32_t r = tok % hp.vocab_size;
        tok = r < 0 ? r + hp.vocab_size : r;
    }

    const int n_embd = hp.n_embd;
    const int q_dim = hp.q_dim();
    const int kv_dim = hp.kv_dim();
    const int gqa_ratio = hp.n_head / hp.n_head_kv;
    const float kq_scale = 1.0f / std::sqrt((float) hp.head_dim);

    // Ensure per-layer KV cache has capacity for `pos + 1` (grow lazily so short oracle runs stay light).
    const size_t need_floats = (size_t) (pos + 1) * (size_t) kv_dim;
    if ((int) st.k_cache.size() != hp.n_layer) st.init(hp, st.max_ctx);
    if (st.k_cache[0].size() < need_floats) {
        int new_cap = (std::max)(64, (int) (st.k_cache[0].size() / (size_t) kv_dim));
        while (new_cap <= pos) new_cap = (std::min)(st.max_ctx, new_cap * 2);
        const size_t sz = (size_t) new_cap * (size_t) kv_dim;
        for (int l = 0; l < hp.n_layer; ++l) {
            st.k_cache[(size_t) l].resize(sz, 0.0f);
            st.v_cache[(size_t) l].resize(sz, 0.0f);
        }
    }

    // 1. Token embedding lookup
    std::vector<float> x((size_t) n_embd, 0.0f);
    if (!dequantize_row(model.token_embd.type, model.token_embd.row_data(tok), x.data(), n_embd)) {
        return false;
    }

    // Reusable per-token scratch buffers
    std::vector<float> norm_w((size_t) n_embd);
    std::vector<float> h_norm((size_t) n_embd);
    std::vector<float> q((size_t) q_dim);
    std::vector<float> k((size_t) kv_dim);
    std::vector<float> v((size_t) kv_dim);
    std::vector<float> gate((size_t) q_dim);
    std::vector<float> attn_out((size_t) q_dim);
    std::vector<float> proj_out((size_t) n_embd);
    std::vector<float> attn_scores((size_t) (pos + 1));

    const int max_ff = (std::max)(hp.n_ff_dense, (std::max)(hp.n_ff_exp, hp.n_ff_shexp()));
    std::vector<float> ff_gate((size_t) max_ff);
    std::vector<float> ff_up((size_t) max_ff);
    std::vector<float> ff_act((size_t) max_ff);
    std::vector<float> ff_tmp((size_t) n_embd);
    std::vector<float> moe_acc((size_t) n_embd);
    std::vector<float> router_logits((size_t) hp.n_exp);
    std::vector<float> router_probs((size_t) hp.n_exp);
    std::vector<float> router_sel((size_t) hp.n_exp);
    std::vector<float> exp_bias((size_t) hp.n_exp);
    std::vector<int> exp_order((size_t) hp.n_exp);
    std::vector<float> exp_weights((size_t) hp.n_exp_used);

    // 2. Transformer layers 0 .. n_layer - 1
    for (int il = 0; il < hp.n_layer; ++il) {
        const Mcpm5Layer& layer = model.layers[(size_t) il];

        // Attention pre-norm
        if (!read_f32_vec(layer.attn_norm, norm_w)) return false;
        rmsnorm(x.data(), norm_w.data(), h_norm.data(), n_embd, hp.rms_eps);

        // Q, K, V, Gate projections
        if (!matvec(layer.attn_q, h_norm.data(), q.data())) return false;
        if (!matvec(layer.attn_k, h_norm.data(), k.data())) return false;
        if (!matvec(layer.attn_v, h_norm.data(), v.data())) return false;
        if (!matvec(layer.attn_gate, h_norm.data(), gate.data())) return false;

        // NeoX RoPE on Q and K (no QK-norm)
        apply_rope_neox(q.data(), hp.n_head, hp.head_dim, hp.n_rot, pos, hp.rope_theta);
        apply_rope_neox(k.data(), hp.n_head_kv, hp.head_dim, hp.n_rot, pos, hp.rope_theta);

        // Append K, V to KV cache at `pos`
        float* kc = st.k_cache[(size_t) il].data();
        float* vc = st.v_cache[(size_t) il].data();
        std::memcpy(kc + (size_t) pos * (size_t) kv_dim, k.data(), (size_t) kv_dim * sizeof(float));
        std::memcpy(vc + (size_t) pos * (size_t) kv_dim, v.data(), (size_t) kv_dim * sizeof(float));

        // Causal GQA 16:1 attention
        for (int h = 0; h < hp.n_head; ++h) {
            const int kv_h = h / gqa_ratio;
            const float* qh = q.data() + (size_t) h * (size_t) hp.head_dim;
            float max_s = -1e30f;
            for (int t = 0; t <= pos; ++t) {
                const float* kh = kc + (size_t) t * (size_t) kv_dim + (size_t) kv_h * (size_t) hp.head_dim;
                double dot = 0.0;
                for (int d = 0; d < hp.head_dim; ++d) dot += (double) qh[d] * (double) kh[d];
                const float s = (float) dot * kq_scale;
                attn_scores[(size_t) t] = s;
                if (s > max_s) max_s = s;
            }
            double sum_w = 0.0;
            for (int t = 0; t <= pos; ++t) {
                const float w = std::exp(attn_scores[(size_t) t] - max_s);
                attn_scores[(size_t) t] = w;
                sum_w += (double) w;
            }
            const float inv_sum = (float) (1.0 / sum_w);
            float* oh = attn_out.data() + (size_t) h * (size_t) hp.head_dim;
            std::fill(oh, oh + hp.head_dim, 0.0f);
            for (int t = 0; t <= pos; ++t) {
                const float w = attn_scores[(size_t) t] * inv_sum;
                const float* vh = vc + (size_t) t * (size_t) kv_dim + (size_t) kv_h * (size_t) hp.head_dim;
                for (int d = 0; d < hp.head_dim; ++d) oh[d] += w * vh[d];
            }
        }

        // Gated attention BEFORE output projection: attn_out *= sigmoid(gate)
        for (int i = 0; i < q_dim; ++i) {
            attn_out[(size_t) i] *= sigmoidf(gate[(size_t) i]);
        }

        // Output projection + residual
        if (!matvec(layer.attn_output, attn_out.data(), proj_out.data())) return false;
        for (int i = 0; i < n_embd; ++i) x[(size_t) i] += proj_out[(size_t) i];

        // FFN pre-norm
        if (!read_f32_vec(layer.ffn_norm, norm_w)) return false;
        rmsnorm(x.data(), norm_w.data(), h_norm.data(), n_embd, hp.rms_eps);

        if (!layer.is_moe) {
            // Dense SwiGLU layer (layer 0)
            const int nf = hp.n_ff_dense;
            if (!matvec(layer.ffn_gate, h_norm.data(), ff_gate.data())) return false;
            if (!matvec(layer.ffn_up, h_norm.data(), ff_up.data())) return false;
            for (int j = 0; j < nf; ++j) ff_act[(size_t) j] = siluf(ff_gate[(size_t) j]) * ff_up[(size_t) j];
            if (!matvec(layer.ffn_down, ff_act.data(), proj_out.data())) return false;
            for (int i = 0; i < n_embd; ++i) x[(size_t) i] += proj_out[(size_t) i];
        } else {
            // MoE layer: router + top-k routed experts + shared expert
            std::fill(moe_acc.begin(), moe_acc.end(), 0.0f);

            // Router: logits -> sigmoid -> add exp_probs_b for selection -> gather unbiased probs
            if (!matvec(layer.ffn_gate_inp, h_norm.data(), router_logits.data())) return false;
            if (!read_f32_vec(layer.exp_probs_b, exp_bias)) return false;
            for (int e = 0; e < hp.n_exp; ++e) {
                const float pr = sigmoidf(router_logits[(size_t) e]);
                router_probs[(size_t) e] = pr;
                router_sel[(size_t) e] = pr + exp_bias[(size_t) e];
                exp_order[(size_t) e] = e;
            }
            const int topk = hp.n_exp_used;
            std::partial_sort(exp_order.begin(), exp_order.begin() + topk, exp_order.end(),
                              [&](int a, int b) {
                                  const float sa = router_sel[(size_t) a];
                                  const float sb = router_sel[(size_t) b];
                                  return sa > sb || (sa == sb && a < b);
                              });

            double w_sum = 0.0;
            for (int r = 0; r < topk; ++r) {
                const float w = router_probs[(size_t) exp_order[(size_t) r]];  // UNBIASED
                exp_weights[(size_t) r] = w;
                w_sum += (double) w;
            }
            if (hp.expert_weights_norm) {
                const float denom = (std::max)((float) w_sum, 6.103515625e-5f);
                for (int r = 0; r < topk; ++r) exp_weights[(size_t) r] /= denom;
            }
            for (int r = 0; r < topk; ++r) exp_weights[(size_t) r] *= hp.expert_weights_scale;

            // Routed experts sum
            const int nfe = hp.n_ff_exp;
            for (int r = 0; r < topk; ++r) {
                const int e = exp_order[(size_t) r];
                const float w = exp_weights[(size_t) r];
                if (!matvec_expert(layer.ffn_gate_exps, e, h_norm.data(), ff_gate.data())) return false;
                if (!matvec_expert(layer.ffn_up_exps, e, h_norm.data(), ff_up.data())) return false;
                for (int j = 0; j < nfe; ++j) ff_act[(size_t) j] = siluf(ff_gate[(size_t) j]) * ff_up[(size_t) j];
                if (!matvec_expert(layer.ffn_down_exps, e, ff_act.data(), ff_tmp.data())) return false;
                for (int i = 0; i < n_embd; ++i) moe_acc[(size_t) i] += w * ff_tmp[(size_t) i];
            }

            // Shared expert
            if (hp.n_exp_shared > 0 && layer.ffn_gate_shexp.valid()) {
                const int nfsh = hp.n_ff_shexp();
                if (!matvec(layer.ffn_gate_shexp, h_norm.data(), ff_gate.data())) return false;
                if (!matvec(layer.ffn_up_shexp, h_norm.data(), ff_up.data())) return false;
                for (int j = 0; j < nfsh; ++j) ff_act[(size_t) j] = siluf(ff_gate[(size_t) j]) * ff_up[(size_t) j];
                if (!matvec(layer.ffn_down_shexp, ff_act.data(), ff_tmp.data())) return false;
                for (int i = 0; i < n_embd; ++i) moe_acc[(size_t) i] += ff_tmp[(size_t) i];
            }

            for (int i = 0; i < n_embd; ++i) x[(size_t) i] += moe_acc[(size_t) i];
        }
    }

    st.pos = pos + 1;

    // 3. Final RMSNorm + lm_head (only when logits are requested)
    if (logits_out != nullptr) {
        if (!read_f32_vec(model.output_norm, norm_w)) return false;
        rmsnorm(x.data(), norm_w.data(), h_norm.data(), n_embd, hp.rms_eps);
        if (!matvec(model.output, h_norm.data(), logits_out)) return false;
    }
    return true;
}

bool host_prefill(const Mcpm5Model& model, Mcpm5HostState& st, const int32_t* tokens, int n_tokens, float* logits_out) {
    if (n_tokens <= 0) return true;
    const int pos0 = st.pos;
    for (int i = 0; i < n_tokens; ++i) {
        float* out = (i + 1 == n_tokens) ? logits_out : nullptr;
        if (!host_forward_token(model, st, tokens[i], pos0 + i, out)) return false;
    }
    return true;
}

}  // namespace slender::mcpm5

// ====================================================================================================
// Runtime Backend (`Mcpm5Session` / `Mcpm5Backend` / `minicpm5_open`)
// ====================================================================================================
namespace slender::models {
namespace {

constexpr int64_t kMcpm5DefaultContext = 32768;

class Mcpm5Session final : public slender::runtime::Session {
public:
    Mcpm5Session(const slender::mcpm5::Mcpm5Model& model, bool force_host, int64_t ctx,
                 const slender::mcpm5gpu::GpuOptions& gpu_opt)
        : model_(model), host_only_(force_host), ctx_(ctx > 0 ? ctx : kMcpm5DefaultContext), gpu_opt_(gpu_opt) {
        logits_.assign((size_t) model_.hp.vocab_size, 0.0f);
        gpu_opt_.max_context = (int) ctx_;
        if (!host_only_) {
            open_gpu();
        } else {
            std::fprintf(stderr, "slenderengine: minicpm5_moe: using CPU FP32 reference oracle (SLENDER_MCPM5_HOST=1)\n");
            host_st_.init(model_.hp, (int) ctx_);
        }
    }

    int slot() const override { return 0; }
    int64_t position() const override { return (int64_t) ids_.size(); }
    std::vector<int32_t>& held() override { return held_; }
    std::vector<slender::runtime::PictureRef>& held_pictures() override { return imgs_; }
    int64_t capacity() const override { return ctx_; }
    bool busy() const override { return false; }
    uint64_t stamp() const override { return ++stamp_; }

    bool prefill(const int32_t* ids, int64_t n, slender::runtime::ChunkSink& sink) override {
        if (n < 0 || !slender::core::ctx_fits(ctx_, (int64_t) ids_.size(), n)) return false;
        if (n == 0) return sink.on_chunk(0);

        const int64_t pos0 = (int64_t) ids_.size();
        const int vocab = model_.hp.vocab_size;

        // Guard against out-of-range synthetic tokens (e.g. driver.cpp --bench-pp uses rng() % 200000).
        bool need_clamp = false;
        for (int64_t i = 0; i < n; ++i) {
            if (ids[i] < 0 || ids[i] >= vocab) {
                need_clamp = true;
                break;
            }
        }
        std::vector<int32_t> clamped;
        const int32_t* safe_ids = ids;
        if (need_clamp) {
            clamped.resize((size_t) n);
            for (int64_t i = 0; i < n; ++i) {
                int32_t r = ids[i] % vocab;
                clamped[(size_t) i] = r < 0 ? r + vocab : r;
            }
            safe_ids = clamped.data();
        }

        ids_.reserve(ids_.size() + (size_t) n);
        for (int64_t i = 0; i < n; ++i) ids_.push_back(safe_ids[i]);

        clear_spec_buf();

        if (gpu_) {
            if (pos0 == 0) {
                gpu_->prefill(safe_ids, (int) n, logits_.data());
            } else {
                for (int64_t i = 0; i < n; ++i) {
                    gpu_->step(safe_ids[i], (int) (pos0 + i), logits_.data());
                }
            }
            return sink.on_chunk(n);
        }

        host_st_.pos = (int) pos0;
        if (!slender::mcpm5::host_prefill(model_, host_st_, safe_ids, (int) n, logits_.data())) return false;
        return sink.on_chunk(n);
    }

    bool step(const slender::runtime::Row* rows, int n_rows) override {
        if (n_rows != 1 || rows[0].n < 1) return false;
        const int64_t pos0 = (int64_t) ids_.size();
        if (!slender::core::ctx_fits(ctx_, pos0, rows[0].n)) return false;

        const int vocab = model_.hp.vocab_size;
        auto clamp_tok = [vocab](int32_t t) -> int32_t {
            if (t >= 0 && t < vocab) return t;
            int32_t r = t % vocab;
            return r < 0 ? r + vocab : r;
        };

        for (int k = 0; k < rows[0].n; ++k) ids_.push_back(clamp_tok(rows[0].tok[k]));

        if (gpu_) {
            if (gpu_->spec_active() && rows[0].n == 1) {
                const int32_t tok = clamp_tok(rows[0].tok[0]);
                if (spec_idx_ + 1 < spec_buf_.size() && tok == spec_buf_[spec_idx_]) {
                    ++spec_idx_;
                    spec_pick_ = spec_buf_[spec_idx_];
                    return true;
                }
                clear_spec_buf();
                const int room = (int) (std::min)(int64_t(16), (std::max)(int64_t(1), ctx_ - pos0));
                const int max_out = (std::min)((std::max)(1, gpu_opt_.spec_max), room);
                int32_t out_toks[16] = {};
                const int n_commit = gpu_->spec_step(tok, (int) pos0, out_toks, max_out, logits_.data());
                if (n_commit < 1) return false;
                spec_buf_.assign(out_toks, out_toks + n_commit);
                spec_idx_ = 0;
                spec_pick_ = spec_buf_[0];
                return true;
            }
            clear_spec_buf();
            for (int k = 0; k < rows[0].n; ++k) {
                gpu_->step(clamp_tok(rows[0].tok[k]), (int) (pos0 + k), logits_.data());
            }
            return true;
        }

        for (int k = 0; k < rows[0].n; ++k) {
            if (!slender::mcpm5::host_forward_token(model_, host_st_, clamp_tok(rows[0].tok[k]),
                                                   (int) (pos0 + k), logits_.data())) {
                return false;
            }
        }
        return true;
    }

    int32_t pick(int) const override {
        if (spec_pick_ >= 0) return spec_pick_;
        int best = 0;
        for (int i = 1; i < (int) logits_.size(); ++i) {
            if (logits_[(size_t) i] > logits_[(size_t) best]) best = i;
        }
        return best;
    }

    bool logits(int, float* dst, int64_t n) const override {
        const int64_t m = (std::min)(n, (int64_t) logits_.size());
        std::memcpy(dst, logits_.data(), (size_t) m * sizeof(float));
        return m == n;
    }

    void reset() override {
        ids_.clear();
        held_.clear();
        imgs_.clear();
        clear_spec_buf();
        if (gpu_) gpu_->reset();
        if (host_only_) host_st_.reset();
    }

    slender::mcpm5gpu::GpuModel* gpu_model() const { return gpu_.get(); }

private:
    void clear_spec_buf() {
        spec_buf_.clear();
        spec_idx_ = 0;
        spec_pick_ = -1;
    }

    void open_gpu() {
        std::string err;
        gpu_ = slender::mcpm5gpu::GpuModel::open(model_, gpu_opt_, err);
        if (!gpu_) {
            std::fprintf(stderr,
                         "slenderengine: minicpm5_moe: GPU path unavailable (%s); falling back to host FP32 oracle\n",
                         err.c_str());
            host_only_ = true;
            host_st_.init(model_.hp, (int) ctx_);
        }
    }

    const slender::mcpm5::Mcpm5Model& model_;
    bool host_only_ = false;
    int64_t ctx_ = kMcpm5DefaultContext;
    slender::mcpm5gpu::GpuOptions gpu_opt_;
    std::unique_ptr<slender::mcpm5gpu::GpuModel> gpu_;
    slender::mcpm5::Mcpm5HostState host_st_;

    std::vector<int32_t> ids_;
    std::vector<float> logits_;
    std::vector<int32_t> spec_buf_;
    size_t spec_idx_ = 0;
    int32_t spec_pick_ = -1;
    std::vector<int32_t> held_;
    std::vector<slender::runtime::PictureRef> imgs_;
    mutable uint64_t stamp_ = 0;
};

class Mcpm5Backend final : public slender::runtime::ModelBackend {
public:
    Mcpm5Backend(slender::mcpm5::Mcpm5Model model, bool force_host, int64_t ctx,
                 const slender::mcpm5gpu::GpuOptions& gpu_opt)
        : model_(std::move(model)), force_host_(force_host), ctx_(ctx), gpu_opt_(gpu_opt) {}

    const slender::runtime::BackendInfo& info() const override {
        static const slender::runtime::BackendInfo kInfo{"minicpm5_moe", "MiniCPM5-15B-A2.5B"};
        return kInfo;
    }
    slender::runtime::BackendCaps caps() const override { return slender::runtime::BackendCaps{}; }
    int64_t vocab() const override { return (int64_t) model_.hp.vocab_size; }
    int slots() const override { return 1; }

    slender::runtime::Session* session(int slot) override {
        if (slot != 0) return nullptr;
        if (!session_) {
            session_ = std::make_unique<Mcpm5Session>(model_, force_host_, ctx_, gpu_opt_);
        }
        return session_.get();
    }

    void reset_all() override {
        if (session_) session_->reset();
    }

    void sync() override {
        if (session_ && session_->gpu_model() != nullptr) {
            cudaDeviceSynchronize();
        }
    }

    void print_profile() override {
        if (session_ && session_->gpu_model() != nullptr) {
            session_->gpu_model()->print_stats();
        }
    }

private:
    slender::mcpm5::Mcpm5Model model_;
    bool force_host_ = false;
    int64_t ctx_ = kMcpm5DefaultContext;
    slender::mcpm5gpu::GpuOptions gpu_opt_;
    std::unique_ptr<Mcpm5Session> session_;
};

}  // namespace

std::unique_ptr<slender::runtime::ModelBackend> minicpm5_open(const slender::runtime::OpenRequest& req,
                                                             std::string& err) {
    const std::string path = slender::runtime::model_path(req.argc, req.argv);
    if (path.empty()) {
        err = "bad arguments";
        return nullptr;
    }
    try {
        auto gm = std::make_shared<slender::GgufModel>(slender::GgufModel::open(path));
        slender::mcpm5::Mcpm5Model model;
        if (!slender::mcpm5::load_model(gm, path, model, err)) {
            return nullptr;
        }

        auto arg_of = [&](const char* name) -> std::string {
            // Last-wins so CLI overrides --config (merged before CLI flags by merge_config_argv).
            return slender::runtime::flag_value(req.argc, req.argv, name);
        };

        const char* host_env = std::getenv("SLENDER_MCPM5_HOST");
        const bool force_host = slender::runtime::has_flag(req.argc, req.argv, "--minicpm5-cpu") ||
                                slender::runtime::has_flag(req.argc, req.argv, "--mcpm5-host") ||
                                (host_env != nullptr && *host_env && std::strcmp(host_env, "0") != 0);

        const int64_t ctx = slender::runtime::context_from_args(req.argc, req.argv, kMcpm5DefaultContext);

        slender::mcpm5gpu::GpuOptions gpu_opt;
        gpu_opt.max_context = (int) ctx;

        const std::string mc = arg_of("--max-cols");
        if (!mc.empty()) {
            gpu_opt.max_cols = std::atoi(mc.c_str());
        } else if (const char* mce = std::getenv("SLENDER_MCPM5_MAX_COLS")) {
            if (*mce) gpu_opt.max_cols = std::atoi(mce);
        }

        const std::string vb = arg_of("--vram-budget");
        if (!vb.empty() && vb != "auto") {
            gpu_opt.vram_budget_gib = std::strtod(vb.c_str(), nullptr);
        } else if (const char* vmib = std::getenv("SLENDER_MCPM5_VRAM_MIB")) {
            if (*vmib) gpu_opt.vram_budget_gib = std::strtod(vmib, nullptr) / 1024.0;
        }
        const std::string ev = arg_of("--expert-vram");
        if (!ev.empty() && ev != "auto") {
            gpu_opt.expert_vram_gib = std::strtod(ev.c_str(), nullptr);
        } else if (const char* egib = std::getenv("SLENDER_MCPM5_EXPERT_VRAM_GIB")) {
            if (*egib) gpu_opt.expert_vram_gib = std::strtod(egib, nullptr);
        }

        // Speculative drafting (`--spec N`, `SLENDER_MCPM5_SPEC=N`, or `--mtp N` / `--mtp <dspark_path>`).
        // U1: `--drafter auto|none|mtp|dspark|<path>` is the model-agnostic spelling of the same request, read only
        // when the family-specific flags named nothing (so an existing command line keeps its exact meaning).  `auto`
        // and `dspark` ask for the family's default window (8, the measured one) and set no path; a bare path is the
        // DSpark pack, and asks for the same window.
        const std::string sp = arg_of("--spec");
        const char* spe = std::getenv("SLENDER_MCPM5_SPEC");
        std::string mtp = arg_of("--mtp");
        const std::string dsp = arg_of("--dspark");
        const char* dspe = std::getenv("SLENDER_MCPM5_DSPARK");
        const std::string drafter = arg_of("--drafter");
        std::string drafter_path;   // a --drafter path: the DSpark pack, never the literal word "auto"
        int drafter_spec = 0;       // a --drafter window: 0 = the family's default
        const bool drafter_named = sp.empty() && spe == nullptr && mtp.empty() && dsp.empty() && !drafter.empty();
        if (drafter_named) {
            if (drafter == "auto" || drafter == "dspark") {
                drafter_spec = 8;
            } else if (drafter != "none" && drafter != "off" && drafter != "mtp") {
                drafter_path = drafter;
                drafter_spec = 8;
            }
        }

        int sm = 1;
        if (!sp.empty()) {
            sm = std::atoi(sp.c_str());
        } else if (spe != nullptr && *spe) {
            sm = std::atoi(spe);
        } else if (!mtp.empty() && std::all_of(mtp.begin(), mtp.end(), [](unsigned char c) { return std::isdigit(c); })) {
            const int drafts = std::atoi(mtp.c_str());
            if (drafts >= 1) sm = drafts + 1;
        }
        if (sm >= 2) {
            gpu_opt.spec_max = (std::min)(8, sm);
        } else {
            gpu_opt.spec_max = 1;
        }
        if (drafter_named && drafter_spec > 0) {
            gpu_opt.spec_max = (std::min)(8, (std::max)(gpu_opt.spec_max, drafter_spec));
        }

        if (!dsp.empty()) {
            gpu_opt.dspark_path = dsp;
        } else if (!mtp.empty() && !std::all_of(mtp.begin(), mtp.end(), [](unsigned char c) { return std::isdigit(c); })) {
            gpu_opt.dspark_path = mtp;
        } else if (dspe != nullptr && *dspe) {
            gpu_opt.dspark_path = dspe;
        } else if (!drafter_path.empty()) {
            gpu_opt.dspark_path = drafter_path;
        }

        return std::make_unique<Mcpm5Backend>(std::move(model), force_host, ctx, gpu_opt);
    } catch (const std::exception& e) {
        err = e.what();
        return nullptr;
    }
}

}  // namespace slender::models
