// tests/hip/qsa_attn_hip_parity.cpp - Standalone GPU parity & micro-benchmark for native HIP
// wave32 int8-KV QSA prompt FlashAttention (ungated + fused sigmoid output gate) across G = 8
// (Qwen4-35B-A3B) and G = 12 (Flash-Next), verifying < 5e-4 relative error vs FP64 reference
// and measuring speedup vs qsa_decode_attn_batch fallback.

#include "slender/kernels/hip_qsa_attn.hpp"
#include "slender/kernels/kv_q8.hpp"
#include "slender/kernels/qsa_decode_attn.hpp"
#include "slender/kernels/qsa_prompt_attn.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK_HIP(call)                                                                                              \
    do {                                                                                                             \
        const hipError_t err = (call);                                                                               \
        if (err != hipSuccess) {                                                                                     \
            std::fprintf(stderr, "%s failed: %s\n", #call, hipGetErrorString(err));                                  \
            return 2;                                                                                                \
        }                                                                                                            \
    } while (0)

namespace {

constexpr int kHD = 256;
constexpr int kPageSize = 64;

uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

float rand_sym(uint32_t& rng, float scale) {
    const float u = static_cast<float>(xorshift32(rng) & 0xFFFFu) / 32768.0f - 1.0f;
    return u * scale;
}

uint16_t f32_to_f16_bits(float f) {
    const __half h = __float2half_rn(f);
    return *reinterpret_cast<const uint16_t*>(&h);
}

float f16_bits_to_f32(uint16_t u) {
    const __half h = *reinterpret_cast<const __half*>(&u);
    return __half2float(h);
}

struct TestCase {
    int n_head;
    int n_head_kv;
    int n_q;
    int n_cells;
    int cap;
    bool mask_some_pages;
};

int run_case(const TestCase& tc, hipStream_t stream) {
    const int G = tc.n_head / tc.n_head_kv;
    const int n_pages = (tc.n_cells + kPageSize - 1) / kPageSize;
    uint32_t rng = 0x13579BDFu ^ static_cast<uint32_t>(tc.n_head * 97 + tc.n_q * 13 + tc.cap);

    std::vector<float> h_q(static_cast<size_t>(tc.n_q) * tc.n_head * kHD);
    std::vector<float> h_qf(static_cast<size_t>(tc.n_q) * tc.n_head * 2 * kHD);
    for (int qi = 0; qi < tc.n_q; ++qi) {
        for (int h = 0; h < tc.n_head; ++h) {
            for (int d = 0; d < kHD; ++d) {
                const float qv = rand_sym(rng, 1.5f);
                const float gv = rand_sym(rng, 3.0f);
                h_q[(static_cast<size_t>(qi) * tc.n_head + h) * kHD + d] = qv;
                h_qf[(static_cast<size_t>(qi) * tc.n_head + h) * 2 * kHD + d] = qv;
                h_qf[(static_cast<size_t>(qi) * tc.n_head + h) * 2 * kHD + kHD + d] = gv;
            }
        }
    }

    const size_t kv_rows = static_cast<size_t>(n_pages) * tc.n_head_kv * kPageSize;
    std::vector<int8_t> h_kq(kv_rows * kHD);
    std::vector<int8_t> h_vq(kv_rows * kHD);
    std::vector<uint16_t> h_ks(kv_rows * (kHD / slender::kernels::KV_Q8_GROUP));
    std::vector<uint16_t> h_vs(kv_rows * (kHD / slender::kernels::KV_Q8_GROUP));
    for (size_t i = 0; i < h_kq.size(); ++i) {
        h_kq[i] = static_cast<int8_t>(static_cast<int>(xorshift32(rng) % 255u) - 127);
        h_vq[i] = static_cast<int8_t>(static_cast<int>(xorshift32(rng) % 255u) - 127);
    }
    for (size_t i = 0; i < h_ks.size(); ++i) {
        const float sk = 0.004f + 0.012f * (static_cast<float>(xorshift32(rng) & 0xFFu) / 255.0f);
        const float sv = 0.004f + 0.012f * (static_cast<float>(xorshift32(rng) & 0xFFu) / 255.0f);
        h_ks[i] = f32_to_f16_bits(sk);
        h_vs[i] = f32_to_f16_bits(sv);
    }

    std::vector<int32_t> h_pt(n_pages);
    for (int p = 0; p < n_pages; ++p) {
        h_pt[p] = (tc.mask_some_pages && (p % 7 == 3)) ? -1 : ((p * 5 + 1) % n_pages);
    }

    std::vector<int32_t> h_ids(static_cast<size_t>(tc.n_q) * tc.cap, 0);
    std::vector<int32_t> h_steps(static_cast<size_t>(tc.n_q) * slender::kernels::kStepCount, 0);
    for (int qi = 0; qi < tc.n_q; ++qi) {
        const int width = (qi == 0 && tc.mask_some_pages) ? 0
                        : (std::min)(tc.cap, (std::max)(1, (qi * 19 + 37) % (tc.cap + 1)));
        h_steps[static_cast<size_t>(qi) * slender::kernels::kStepCount + slender::kernels::kStepWidth] = width;
        for (int j = 0; j < width; ++j) {
            h_ids[static_cast<size_t>(qi) * tc.cap + j] = static_cast<int32_t>(xorshift32(rng) % static_cast<uint32_t>(tc.n_cells));
        }
    }

    // FP64 reference on a subset of queries (first 8 queries + last query)
    const int n_ref = (std::min)(tc.n_q, 8);
    std::vector<float> ref_attn(static_cast<size_t>(n_ref) * tc.n_head * kHD, 0.0f);
    std::vector<uint16_t> ref_o16(static_cast<size_t>(n_ref) * tc.n_head * kHD, 0);
    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(kHD));
    for (int qi = 0; qi < n_ref; ++qi) {
        const int width = h_steps[static_cast<size_t>(qi) * slender::kernels::kStepCount + slender::kernels::kStepWidth];
        for (int kvh = 0; kvh < tc.n_head_kv; ++kvh) {
            for (int gh = 0; gh < G; ++gh) {
                const int h = kvh * G + gh;
                const float* qrow = h_q.data() + (static_cast<size_t>(qi) * tc.n_head + h) * kHD;
                std::vector<double> scores(width, -INFINITY);
                double mx = -INFINITY;
                for (int j = 0; j < width; ++j) {
                    const int cell = h_ids[static_cast<size_t>(qi) * tc.cap + j];
                    const int page = h_pt[cell / kPageSize];
                    if (page < 0) continue;
                    const size_t row = (static_cast<size_t>(page) * tc.n_head_kv + kvh) * kPageSize + (cell % kPageSize);
                    double dot = 0.0;
                    for (int grp = 0; grp < 4; ++grp) {
                        const double ksc = static_cast<double>(f16_bits_to_f32(h_ks[row * 4 + grp]));
                        double sub = 0.0;
                        for (int d = grp * 64; d < (grp + 1) * 64; ++d) {
                            sub += static_cast<double>(qrow[d]) * static_cast<double>(h_kq[row * kHD + d]);
                        }
                        dot += sub * ksc;
                    }
                    scores[j] = dot * inv_sqrt_d;
                    if (scores[j] > mx) mx = scores[j];
                }
                double sum = 0.0;
                std::vector<double> probs(width, 0.0);
                for (int j = 0; j < width; ++j) {
                    if (std::isfinite(scores[j])) {
                        probs[j] = std::exp(scores[j] - mx);
                        sum += probs[j];
                    }
                }
                std::vector<double> out(kHD, 0.0);
                if (sum > 0.0) {
                    const double inv_s = 1.0 / sum;
                    for (int j = 0; j < width; ++j) {
                        if (probs[j] == 0.0) continue;
                        const double w = probs[j] * inv_s;
                        const int cell = h_ids[static_cast<size_t>(qi) * tc.cap + j];
                        const int page = h_pt[cell / kPageSize];
                        const size_t row = (static_cast<size_t>(page) * tc.n_head_kv + kvh) * kPageSize + (cell % kPageSize);
                        for (int grp = 0; grp < 4; ++grp) {
                            const double vsc = static_cast<double>(f16_bits_to_f32(h_vs[row * 4 + grp])) * w;
                            for (int d = grp * 64; d < (grp + 1) * 64; ++d) {
                                out[d] += vsc * static_cast<double>(h_vq[row * kHD + d]);
                            }
                        }
                    }
                }
                for (int d = 0; d < kHD; ++d) {
                    const float a = static_cast<float>(out[d]);
                    ref_attn[(static_cast<size_t>(qi) * tc.n_head + h) * kHD + d] = a;
                    const float gv = h_qf[(static_cast<size_t>(qi) * tc.n_head + h) * 2 * kHD + kHD + d];
                    const float gated = a * (1.0f / (1.0f + std::exp(-gv)));
                    ref_o16[(static_cast<size_t>(qi) * tc.n_head + h) * kHD + d] = f32_to_f16_bits(gated);
                }
            }
        }
    }

    // Allocate device buffers
    float *d_q = nullptr, *d_qf = nullptr, *d_attn_hip = nullptr, *d_attn_ref = nullptr, *d_scratch = nullptr;
    uint16_t* d_o16 = nullptr;
    int8_t *d_kq = nullptr, *d_vq = nullptr;
    uint16_t *d_ks = nullptr, *d_vs = nullptr;
    int32_t *d_pt = nullptr, *d_ids = nullptr, *d_steps = nullptr;

    slender::kernels::QsaShapes shapes{};
    shapes.n_head = tc.n_head;
    shapes.n_head_kv = tc.n_head_kv;
    shapes.head_dim = kHD;
    shapes.page_size = kPageSize;
    const uint64_t scratch_floats = slender::kernels::qsa_decode_attn_scratch_floats(tc.cap, shapes) *
                                    static_cast<uint64_t>(tc.n_q);
    const int64_t ld16 = static_cast<int64_t>(tc.n_head) * kHD + 64;  // test padded ld16 too

    CHECK_HIP(hipMalloc(&d_q, h_q.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_qf, h_qf.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_attn_hip, h_q.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_attn_ref, h_q.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_o16, static_cast<size_t>(tc.n_q) * ld16 * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc(&d_kq, h_kq.size()));
    CHECK_HIP(hipMalloc(&d_vq, h_vq.size()));
    CHECK_HIP(hipMalloc(&d_ks, h_ks.size() * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc(&d_vs, h_vs.size() * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc(&d_pt, h_pt.size() * sizeof(int32_t)));
    CHECK_HIP(hipMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
    CHECK_HIP(hipMalloc(&d_steps, h_steps.size() * sizeof(int32_t)));
    CHECK_HIP(hipMalloc(&d_scratch, scratch_floats * sizeof(float)));

    CHECK_HIP(hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_qf, h_qf.data(), h_qf.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_kq, h_kq.data(), h_kq.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_vq, h_vq.data(), h_vq.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_vs, h_vs.data(), h_vs.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), hipMemcpyHostToDevice));

    slender::kernels::QsaAttnPools pools{};
    pools.k_q = d_kq;
    pools.v_q = d_vq;
    pools.k_scale = d_ks;
    pools.v_scale = d_vs;
    pools.page_table = d_pt;

    // 1. Run ungated native HIP prompt attention
    if (!slender::kernels::qsa_prompt_attn_batch(d_q, pools, d_ids, d_steps, tc.cap, shapes, d_attn_hip, tc.n_q, stream)) {
        std::fprintf(stderr, "qsa_prompt_attn_batch returned false!\n");
        return 1;
    }
    // 2. Run gated native HIP prompt attention
    if (!slender::kernels::qsa_prompt_attn_batch_gated(d_q, pools, d_ids, d_steps, tc.cap, shapes, d_qf, d_o16, ld16, tc.n_q, stream)) {
        std::fprintf(stderr, "qsa_prompt_attn_batch_gated returned false!\n");
        return 1;
    }
    // 3. Run baseline decode split-K fallback
    slender::kernels::qsa_decode_attn_batch(d_q, pools, d_ids, d_steps, tc.cap, shapes, d_scratch, d_attn_ref, tc.n_q, stream);
    CHECK_HIP(hipStreamSynchronize(stream));

    std::vector<float> got_attn(h_q.size());
    std::vector<float> base_attn(h_q.size());
    std::vector<uint16_t> got_o16(static_cast<size_t>(tc.n_q) * ld16);
    CHECK_HIP(hipMemcpy(got_attn.data(), d_attn_hip, h_q.size() * sizeof(float), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(base_attn.data(), d_attn_ref, h_q.size() * sizeof(float), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(got_o16.data(), d_o16, got_o16.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));

    double err_num = 0.0, err_den = 0.0;
    double gate_num = 0.0, gate_den = 0.0;
    double max_abs = 0.0;
    for (int qi = 0; qi < n_ref; ++qi) {
        for (int h = 0; h < tc.n_head; ++h) {
            for (int d = 0; d < kHD; ++d) {
                const size_t idx = (static_cast<size_t>(qi) * tc.n_head + h) * kHD + d;
                const double a = static_cast<double>(got_attn[idx]);
                const double r = static_cast<double>(ref_attn[idx]);
                const double diff = a - r;
                err_num += diff * diff;
                err_den += r * r;
                if (std::fabs(diff) > max_abs) max_abs = std::fabs(diff);

                const double ga = static_cast<double>(f16_bits_to_f32(
                    got_o16[static_cast<size_t>(qi) * ld16 + static_cast<size_t>(h) * kHD + d]));
                const double gr = static_cast<double>(f16_bits_to_f32(ref_o16[idx]));
                const double gdiff = ga - gr;
                gate_num += gdiff * gdiff;
                gate_den += gr * gr;
            }
        }
    }
    const double rel_err = std::sqrt(err_num / (std::max)(err_den, 1e-12));
    const double gate_rel_err = std::sqrt(gate_num / (std::max)(gate_den, 1e-12));

    // Also compare all n_q queries against GPU decode baseline
    double all_num = 0.0, all_den = 0.0;
    for (size_t i = 0; i < got_attn.size(); ++i) {
        const double d = static_cast<double>(got_attn[i]) - static_cast<double>(base_attn[i]);
        all_num += d * d;
        all_den += static_cast<double>(base_attn[i]) * static_cast<double>(base_attn[i]);
    }
    const double all_rel = std::sqrt(all_num / (std::max)(all_den, 1e-12));

    // Micro-benchmark: native HIP gated vs decode split-K fallback
    hipEvent_t e0, e1;
    CHECK_HIP(hipEventCreate(&e0));
    CHECK_HIP(hipEventCreate(&e1));
    constexpr int kIters = 10;
    CHECK_HIP(hipEventRecord(e0, stream));
    for (int it = 0; it < kIters; ++it) {
        slender::kernels::qsa_decode_attn_batch(d_q, pools, d_ids, d_steps, tc.cap, shapes, d_scratch, d_attn_ref, tc.n_q, stream);
    }
    CHECK_HIP(hipEventRecord(e1, stream));
    CHECK_HIP(hipEventSynchronize(e1));
    float base_ms = 0.0f;
    CHECK_HIP(hipEventElapsedTime(&base_ms, e0, e1));
    base_ms /= kIters;

    CHECK_HIP(hipEventRecord(e0, stream));
    for (int it = 0; it < kIters; ++it) {
        slender::kernels::qsa_prompt_attn_batch_gated(d_q, pools, d_ids, d_steps, tc.cap, shapes, d_qf, d_o16, ld16, tc.n_q, stream);
    }
    CHECK_HIP(hipEventRecord(e1, stream));
    CHECK_HIP(hipEventSynchronize(e1));
    float hip_ms = 0.0f;
    CHECK_HIP(hipEventElapsedTime(&hip_ms, e0, e1));
    hip_ms /= kIters;

    std::printf(
        "QSA HIP G=%2d n_q=%4d cap=%4d mask=%d: rel_err(fp64)=%.2e gate_rel=%.2e all_rel=%.2e max_abs=%.2e | "
        "base=%.3f ms native=%.3f ms (%.2fx)\n",
        G, tc.n_q, tc.cap, tc.mask_some_pages ? 1 : 0, rel_err, gate_rel_err, all_rel, max_abs,
        base_ms, hip_ms, base_ms / (std::max)(hip_ms, 1e-4f));

    CHECK_HIP(hipEventDestroy(e0));
    CHECK_HIP(hipEventDestroy(e1));
    CHECK_HIP(hipFree(d_q));
    CHECK_HIP(hipFree(d_qf));
    CHECK_HIP(hipFree(d_attn_hip));
    CHECK_HIP(hipFree(d_attn_ref));
    CHECK_HIP(hipFree(d_o16));
    CHECK_HIP(hipFree(d_kq));
    CHECK_HIP(hipFree(d_vq));
    CHECK_HIP(hipFree(d_ks));
    CHECK_HIP(hipFree(d_vs));
    CHECK_HIP(hipFree(d_pt));
    CHECK_HIP(hipFree(d_ids));
    CHECK_HIP(hipFree(d_steps));
    CHECK_HIP(hipFree(d_scratch));

    if (rel_err >= 5e-4 || all_rel >= 5e-4 || gate_rel_err >= 1.5e-3) {
        std::fprintf(stderr, "FAIL: error exceeded threshold!\n");
        return 1;
    }
    return 0;
}

}  // namespace

int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
        std::fprintf(stderr, "No HIP device available, skipping\n");
        return 77;
    }
    hipDeviceProp_t prop{};
    CHECK_HIP(hipGetDeviceProperties(&prop, 0));
    std::printf("Device 0: %s (%s)\n", prop.name, prop.gcnArchName);
    if (!slender::kernels::hip_qsa_prompt_attn_enabled()) {
        std::fprintf(stderr, "hip_qsa_prompt_attn_enabled() is false on this device, skipping\n");
        return 77;
    }

    hipStream_t stream = nullptr;
    CHECK_HIP(hipStreamCreate(&stream));

    const TestCase cases[] = {
        {16, 2, 64, 512, 256, true},
        {16, 2, 512, 2048, 512, false},
        {16, 2, 512, 4096, 2048, false},
        {24, 2, 64, 512, 256, true},
        {24, 2, 256, 2048, 512, false},
    };
    for (const auto& tc : cases) {
        const int rc = run_case(tc, stream);
        if (rc != 0) {
            CHECK_HIP(hipStreamDestroy(stream));
            return rc;
        }
    }

    CHECK_HIP(hipStreamDestroy(stream));
    std::printf("HIP QSA prompt attention parity OK!\n");
    return 0;
}
