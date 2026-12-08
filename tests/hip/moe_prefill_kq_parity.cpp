// tests/hip/moe_prefill_kq_parity.cpp - Standalone GPU parity & micro-benchmark for native HIP
// wave32 fused grouped prefill MoE kernels (SLENDER_HIP_NATIVE_PREFILL_MOE=1 vs MMQ baseline =0)
// across IQ4_XS+Q5_K, Q4_K+Q5_K, Q5_K+Q6_K, and Q8_0+Q8_0 at M = 16, 64, 256, 512 (2048x512 Qwen4).

#include "strata/kernels/hip_moe_prefill.hpp"
#include "strata/prefill/moe_fused.hpp"
#include "strata/prefill/moe_fused_iq.hpp"
#include "strata/prefill/moe_mmq.hpp"

#include "ggml.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

namespace fused = strata::prefill::fused;
namespace mmq = strata::prefill::mmq;

constexpr int kN = 2048;
constexpr int kFF = 512;
constexpr int kExperts = 8;

uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

uint16_t make_scale_f16(ggml_type ty, uint32_t& rng) {
    // Realistic per-format block scales matching prefill_fused_iq_test.cpp so gate/up/H stay O(1..10)
    // and never overflow FP16 ds in MMQ's block_q8_1.
    const float lo = (ty == GGML_TYPE_Q6_K) ? 0.00003f
                   : (ty == GGML_TYPE_Q4_K || ty == GGML_TYPE_Q5_K) ? 0.00004f
                   : (ty == GGML_TYPE_IQ4_XS) ? 0.00005f
                   : 0.0001f;  // Q8_0
    const float u = static_cast<float>(xorshift32(rng) & 0xFFFFu) / 65535.0f;
    return static_cast<uint16_t>(ggml_fp32_to_fp16(lo * (1.0f + 5.0f * u)));
}

void fill_quant_matrix(ggml_type ty, uint8_t* dst, int64_t n_rows, int64_t n_cols, uint32_t& rng) {
    const size_t row_bytes = ggml_row_size(ty, n_cols);
    const size_t blk_bytes = ggml_type_size(ty);
    const int64_t blks_per_row = n_cols / ggml_blck_size(ty);
    for (int64_t r = 0; r < n_rows; ++r) {
        uint8_t* row = dst + static_cast<size_t>(r) * row_bytes;
        for (size_t i = 0; i < row_bytes; ++i) {
            row[i] = static_cast<uint8_t>(xorshift32(rng) & 0xffu);
        }
        for (int64_t b = 0; b < blks_per_row; ++b) {
            uint8_t* bp = row + static_cast<size_t>(b) * blk_bytes;
            const uint16_t d = make_scale_f16(ty, rng);
            if (ty == GGML_TYPE_Q6_K) {
                std::memcpy(bp + 208, &d, 2);
            } else if (ty == GGML_TYPE_Q4_K || ty == GGML_TYPE_Q5_K) {
                const uint16_t m = make_scale_f16(ty, rng);
                std::memcpy(bp + 0, &d, 2);
                std::memcpy(bp + 2, &m, 2);
            } else {
                std::memcpy(bp + 0, &d, 2);
            }
        }
    }
}

const char* type_name(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q8_0: return "Q8_0";
        case GGML_TYPE_Q4_K: return "Q4_K";
        case GGML_TYPE_Q5_K: return "Q5_K";
        case GGML_TYPE_Q6_K: return "Q6_K";
        case GGML_TYPE_IQ4_XS: return "IQ4_XS";
        default: return "?";
    }
}

struct CaseResult {
    bool ok = false;
    double rel_qref = 0.0;
    double rel_mmq = 0.0;
    double rel_fp64_hip = 0.0;
    double rel_fp64_mmq = 0.0;
    double max_abs = 0.0;
    float ms_mmq = 0.0f;
    float ms_hip = 0.0f;
};

int run_case(ggml_type gu_ty, ggml_type d_ty, int M_per_expert, CaseResult& res, mmq::Context& mmq_ctx) {
    const size_t gu_row = ggml_row_size(gu_ty, kN);
    const size_t d_row = ggml_row_size(d_ty, kFF);
    const size_t gu_half = gu_row * kFF;
    const size_t up_off = gu_half;
    const size_t down_off = 2u * gu_half;
    const size_t d_bytes = d_row * kN;
    const size_t blob_bytes = down_off + d_bytes;
    // Align each expert blob to 256 bytes (real cache/ring slots are 256-byte aligned).
    const size_t blob_stride = (blob_bytes + 255u) & ~size_t{255u};

    fused::NativeGeom geom{};
    geom.gu_type = static_cast<int>(gu_ty);
    geom.d_type = static_cast<int>(d_ty);
    geom.gu_row = gu_row;
    geom.d_row = d_row;
    geom.up_off = up_off;
    geom.down_off = down_off;
    geom.n_embd = kN;
    geom.n_ff = kFF;

    uint32_t rng = static_cast<uint32_t>(0x9e3779b9u ^ (static_cast<uint32_t>(gu_ty) * 733u) ^
                                         (static_cast<uint32_t>(d_ty) * 197u) ^ (static_cast<uint32_t>(M_per_expert) * 17u));

    std::vector<uint8_t> h_blobs(static_cast<size_t>(kExperts) * blob_stride, 0);
    for (int e = 0; e < kExperts; ++e) {
        uint8_t* b = h_blobs.data() + static_cast<size_t>(e) * blob_stride;
        fill_quant_matrix(gu_ty, b, kFF, kN, rng);
        fill_quant_matrix(gu_ty, b + up_off, kFF, kN, rng);
        fill_quant_matrix(d_ty, b + down_off, kN, kFF, rng);
    }

    // Build M_per_expert rows per expert -> total routed rows = kExperts * M_per_expert.
    // Unique tokens = M_per_expert (each token routes to all kExperts experts, or skewed via bounds).
    const int total_rows = kExperts * M_per_expert;
    const int n_tokens = M_per_expert;
    std::vector<float> h_x(static_cast<size_t>(n_tokens) * kN);
    for (float& v : h_x) {
        v = static_cast<float>(static_cast<int32_t>(xorshift32(rng) % 2001u) - 1000) * 0.002f;
    }

    std::vector<int32_t> h_bounds(kExperts + 1);
    std::vector<int32_t> h_src(total_rows);
    for (int e = 0; e < kExperts; ++e) {
        h_bounds[e] = e * M_per_expert;
        for (int r = 0; r < M_per_expert; ++r) {
            h_src[e * M_per_expert + r] = (r + e * 7) % n_tokens;
        }
    }
    h_bounds[kExperts] = total_rows;

    uint8_t* d_blobs = nullptr;
    float* d_x = nullptr;
    int32_t *d_bounds = nullptr, *d_src = nullptr, *d_iota = nullptr;
    void *d_scratch = nullptr, *d_xa = nullptr, *d_ha = nullptr;
    float *d_dm_hip = nullptr, *d_dm_mmq = nullptr;

    CHECK_HIP(hipMalloc(&d_blobs, h_blobs.size()));
    CHECK_HIP(hipMemcpy(d_blobs, h_blobs.data(), h_blobs.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMalloc(&d_x, h_x.size() * sizeof(float)));
    CHECK_HIP(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMalloc(&d_bounds, h_bounds.size() * sizeof(int32_t)));
    CHECK_HIP(hipMemcpy(d_bounds, h_bounds.data(), h_bounds.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMalloc(&d_src, h_src.size() * sizeof(int32_t)));
    CHECK_HIP(hipMemcpy(d_src, h_src.data(), h_src.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMalloc(&d_iota, static_cast<size_t>(total_rows) * sizeof(int32_t)));
    mmq::iota(d_iota, total_rows, nullptr);

    const size_t out_bytes = static_cast<size_t>(total_rows) * kN * sizeof(float);
    CHECK_HIP(hipMalloc(&d_scratch, fused::group_bytes(total_rows, kExperts)));
    CHECK_HIP(hipMalloc(&d_xa, fused::act_bytes(n_tokens, kN)));
    CHECK_HIP(hipMalloc(&d_ha, fused::act_bytes(total_rows, kFF)));
    CHECK_HIP(hipMalloc(&d_dm_hip, out_bytes));
    CHECK_HIP(hipMalloc(&d_dm_mmq, out_bytes));

    fused::Batch batch{};
    batch.e0 = 0;
    batch.e1 = kExperts;
    for (int e = 0; e < kExperts; ++e) {
        batch.blob[e] = d_blobs + static_cast<size_t>(e) * blob_stride;
    }

    // ---- 1. Native HIP Fused Prefill MoE (SLENDER_HIP_NATIVE_PREFILL_MOE=1) ----
    strata::kernels::hip_native_prefill_moe_set_enabled(1);
    if (!fused::native_supported(geom.gu_type, geom.d_type, kN, kFF)) {
        std::fprintf(stderr, "native_supported returned false for %s/%s with override=1\n",
                     type_name(gu_ty), type_name(d_ty));
        return 1;
    }
    CHECK_HIP(hipMemset(d_dm_hip, 0, out_bytes));
    fused::group_bounds(d_bounds, kExperts, d_scratch, nullptr);
    fused::quantize_act_native(d_x, n_tokens, kN, d_xa, nullptr);
    fused::experts_native(batch, geom, kExperts, total_rows, d_scratch, d_xa, d_src, d_ha, d_dm_hip, nullptr);
    CHECK_HIP(hipDeviceSynchronize());

    // ---- 2. MMQ Baseline (SLENDER_HIP_NATIVE_PREFILL_MOE=0 path) ----
    strata::kernels::hip_native_prefill_moe_set_enabled(0);
    if (fused::native_supported(geom.gu_type, geom.d_type, kN, kFF)) {
        std::fprintf(stderr, "native_supported returned true for %s/%s with override=0\n",
                     type_name(gu_ty), type_name(d_ty));
        return 1;
    }

    const size_t mmq_gu_stride = mmq::matrix_bytes(geom.gu_type, 2 * kFF, kN);
    const size_t mmq_d_stride = mmq::matrix_bytes(geom.d_type, kN, kFF);
    const size_t mmq_pad = 4096u;
    uint8_t *d_gu_grp = nullptr, *d_d_grp = nullptr;
    void *d_xq_mmq = nullptr, *d_hq_mmq = nullptr;
    float *d_gu_out = nullptr, *d_h_fp32 = nullptr;

    CHECK_HIP(hipMalloc(&d_gu_grp, static_cast<size_t>(kExperts) * mmq_gu_stride + mmq_pad));
    CHECK_HIP(hipMalloc(&d_d_grp, static_cast<size_t>(kExperts) * mmq_d_stride + mmq_pad));
    CHECK_HIP(hipMalloc(&d_xq_mmq, mmq::q8_bytes(total_rows, kN)));
    CHECK_HIP(hipMalloc(&d_hq_mmq, mmq::q8_bytes(total_rows, kFF)));
    CHECK_HIP(hipMalloc(&d_gu_out, static_cast<size_t>(total_rows) * 2 * kFF * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_h_fp32, static_cast<size_t>(total_rows) * kFF * sizeof(float)));
    CHECK_HIP(hipMemset(d_dm_mmq, 0, out_bytes));

    auto run_mmq = [&]() {
        for (int e = 0; e < kExperts; ++e) {
            const uint8_t* b = batch.blob[e];
            mmq::gather_native(b, b + up_off, gu_half, b + down_off, d_bytes,
                               d_gu_grp + static_cast<size_t>(e) * mmq_gu_stride,
                               d_d_grp + static_cast<size_t>(e) * mmq_d_stride, nullptr, nullptr, nullptr,
                               (e == kExperts - 1) ? mmq_pad : 0u);
        }
        mmq::quantize(d_x, d_src, d_xq_mmq, geom.gu_type, kN, kN, total_rows, nullptr);
        mmq::Product p_gu{};
        p_gu.w = d_gu_grp;
        p_gu.type = geom.gu_type;
        p_gu.w_rows = 2 * kFF;
        p_gu.w_cols = kN;
        p_gu.expert_bytes = mmq_gu_stride;
        p_gu.n = kExperts;
        p_gu.xq = d_xq_mmq;
        p_gu.bounds = d_bounds;
        p_gu.ids = d_iota;
        p_gu.total_rows = total_rows;
        p_gu.max_rows = M_per_expert;
        p_gu.dst = d_gu_out;
        p_gu.ld_dst = 2 * kFF;
        mmq_ctx.run(p_gu, nullptr);

        mmq::swiglu(d_gu_out, d_h_fp32, total_rows, kFF, /*interleaved=*/false, nullptr);
        mmq::quantize(d_h_fp32, nullptr, d_hq_mmq, geom.d_type, kFF, kFF, total_rows, nullptr);

        mmq::Product p_d{};
        p_d.w = d_d_grp;
        p_d.type = geom.d_type;
        p_d.w_rows = kN;
        p_d.w_cols = kFF;
        p_d.expert_bytes = mmq_d_stride;
        p_d.n = kExperts;
        p_d.xq = d_hq_mmq;
        p_d.bounds = d_bounds;
        p_d.ids = d_iota;
        p_d.total_rows = total_rows;
        p_d.max_rows = M_per_expert;
        p_d.dst = d_dm_mmq;
        p_d.ld_dst = kN;
        mmq_ctx.run(p_d, nullptr);
    };

    run_mmq();
    CHECK_HIP(hipDeviceSynchronize());

    // ---- 3. Parity comparison ----
    std::vector<float> h_hip(static_cast<size_t>(total_rows) * kN);
    std::vector<float> h_mmq(h_hip.size());
    CHECK_HIP(hipMemcpy(h_hip.data(), d_dm_hip, out_bytes, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_mmq.data(), d_dm_mmq, out_bytes, hipMemcpyDeviceToHost));

    double diff_sq = 0.0, ref_sq = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < h_mmq.size(); ++i) {
        const float a = h_mmq[i], b = h_hip[i];
        if (!std::isfinite(a) || !std::isfinite(b)) {
            std::fprintf(stderr, "Non-finite output at idx %zu (mmq=%f hip=%f)\n", i, a, b);
            res.ok = false;
            return 1;
        }
        const double d = std::fabs(static_cast<double>(a) - static_cast<double>(b));
        if (d > max_abs) max_abs = d;
        diff_sq += d * d;
        ref_sq += static_cast<double>(a) * static_cast<double>(a);
    }
    res.rel_mmq = (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
    res.max_abs = max_abs;

    // Exact FP64 dequant reference on expert 0's first 8 rows (verifies both exact quantized-act math and unquantized FP64 error vs MMQ).
    {
        const int n_chk = (M_per_expert < 8) ? M_per_expert : 8;
        const uint8_t* b0 = h_blobs.data();
        std::vector<float> wg(static_cast<size_t>(kFF) * kN), wu(static_cast<size_t>(kFF) * kN),
            wd(static_cast<size_t>(kN) * kFF);
        ggml_get_type_traits(gu_ty)->to_float(b0, wg.data(), kFF * kN);
        ggml_get_type_traits(gu_ty)->to_float(b0 + up_off, wu.data(), kFF * kN);
        ggml_get_type_traits(d_ty)->to_float(b0 + down_off, wd.data(), kN * kFF);

        double q_dsq = 0.0, q_rsq = 0.0;
        double f_h_dsq = 0.0, f_m_dsq = 0.0, f_rsq = 0.0;
        std::vector<float> xq_row(kN), hq_row(kFF);
        std::vector<double> h_fp64(kFF), h_qact(kFF);
        for (int r = 0; r < n_chk; ++r) {
            const int tok = h_src[r];
            const float* xr = h_x.data() + static_cast<size_t>(tok) * kN;
            for (int blk = 0; blk < kN / 32; ++blk) {
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) amax = (std::max)(amax, std::fabs(xr[blk * 32 + i]));
                const float d = amax / 127.0f;
                for (int i = 0; i < 32; ++i) {
                    const int c = (amax > 0.0f) ? (std::max)(-127, (std::min)(127, static_cast<int>(std::lrintf(xr[blk * 32 + i] * (127.0f / amax))))) : 0;
                    xq_row[blk * 32 + i] = d * static_cast<float>(c);
                }
            }
            for (int f = 0; f < kFF; ++f) {
                double g1 = 0.0, u1 = 0.0, g2 = 0.0, u2 = 0.0;
                const float* wgr = wg.data() + static_cast<size_t>(f) * kN;
                const float* wur = wu.data() + static_cast<size_t>(f) * kN;
                for (int k = 0; k < kN; ++k) {
                    g1 += static_cast<double>(wgr[k]) * xr[k];
                    u1 += static_cast<double>(wur[k]) * xr[k];
                    g2 += static_cast<double>(wgr[k]) * xq_row[k];
                    u2 += static_cast<double>(wur[k]) * xq_row[k];
                }
                h_fp64[f] = (g1 / (1.0 + std::exp(-g1))) * u1;
                h_qact[f] = (g2 / (1.0 + std::exp(-g2))) * u2;
            }
            for (int blk = 0; blk < kFF / 32; ++blk) {
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) amax = (std::max)(amax, std::fabs(static_cast<float>(h_qact[blk * 32 + i])));
                const float d = amax / 127.0f;
                for (int i = 0; i < 32; ++i) {
                    const int c = (amax > 0.0f) ? (std::max)(-127, (std::min)(127, static_cast<int>(std::lrintf(static_cast<float>(h_qact[blk * 32 + i]) * (127.0f / amax))))) : 0;
                    hq_row[blk * 32 + i] = d * static_cast<float>(c);
                }
            }
            for (int c = 0; c < kN; ++c) {
                double s1 = 0.0, s2 = 0.0;
                const float* wdr = wd.data() + static_cast<size_t>(c) * kFF;
                for (int f = 0; f < kFF; ++f) {
                    s1 += static_cast<double>(wdr[f]) * h_fp64[f];
                    s2 += static_cast<double>(wdr[f]) * hq_row[f];
                }
                const double vh = h_hip[static_cast<size_t>(r) * kN + c];
                const double vm = h_mmq[static_cast<size_t>(r) * kN + c];
                q_dsq += (vh - s2) * (vh - s2);
                q_rsq += s2 * s2;
                f_h_dsq += (vh - s1) * (vh - s1);
                f_m_dsq += (vm - s1) * (vm - s1);
                f_rsq += s1 * s1;
            }
        }
        res.rel_qref = (q_rsq > 0.0) ? std::sqrt(q_dsq / q_rsq) : std::sqrt(q_dsq);
        res.rel_fp64_hip = (f_rsq > 0.0) ? std::sqrt(f_h_dsq / f_rsq) : std::sqrt(f_h_dsq);
        res.rel_fp64_mmq = (f_rsq > 0.0) ? std::sqrt(f_m_dsq / f_rsq) : std::sqrt(f_m_dsq);
    }
    res.ok = (res.rel_qref < 5e-4) && (res.rel_fp64_hip <= 1.25 * res.rel_fp64_mmq + 1e-4) && (ref_sq > 0.0);

    // ---- 4. GPU Micro-benchmark ----
    hipEvent_t ev0, ev1;
    CHECK_HIP(hipEventCreate(&ev0));
    CHECK_HIP(hipEventCreate(&ev1));
    const int iters = (M_per_expert >= 256) ? 10 : 20;

    for (int i = 0; i < 3; ++i) run_mmq();
    CHECK_HIP(hipEventRecord(ev0));
    for (int i = 0; i < iters; ++i) run_mmq();
    CHECK_HIP(hipEventRecord(ev1));
    CHECK_HIP(hipEventSynchronize(ev1));
    CHECK_HIP(hipEventElapsedTime(&res.ms_mmq, ev0, ev1));
    res.ms_mmq /= iters;

    strata::kernels::hip_native_prefill_moe_set_enabled(1);
    auto run_hip = [&]() {
        fused::group_bounds(d_bounds, kExperts, d_scratch, nullptr);
        fused::quantize_act_native(d_x, n_tokens, kN, d_xa, nullptr);
        fused::experts_native(batch, geom, kExperts, total_rows, d_scratch, d_xa, d_src, d_ha, d_dm_hip, nullptr);
    };
    for (int i = 0; i < 3; ++i) run_hip();
    CHECK_HIP(hipEventRecord(ev0));
    for (int i = 0; i < iters; ++i) run_hip();
    CHECK_HIP(hipEventRecord(ev1));
    CHECK_HIP(hipEventSynchronize(ev1));
    CHECK_HIP(hipEventElapsedTime(&res.ms_hip, ev0, ev1));
    res.ms_hip /= iters;

    CHECK_HIP(hipEventDestroy(ev0));
    CHECK_HIP(hipEventDestroy(ev1));
    CHECK_HIP(hipFree(d_h_fp32));
    CHECK_HIP(hipFree(d_gu_out));
    CHECK_HIP(hipFree(d_hq_mmq));
    CHECK_HIP(hipFree(d_xq_mmq));
    CHECK_HIP(hipFree(d_d_grp));
    CHECK_HIP(hipFree(d_gu_grp));
    CHECK_HIP(hipFree(d_dm_mmq));
    CHECK_HIP(hipFree(d_dm_hip));
    CHECK_HIP(hipFree(d_ha));
    CHECK_HIP(hipFree(d_xa));
    CHECK_HIP(hipFree(d_scratch));
    CHECK_HIP(hipFree(d_iota));
    CHECK_HIP(hipFree(d_src));
    CHECK_HIP(hipFree(d_bounds));
    CHECK_HIP(hipFree(d_x));
    CHECK_HIP(hipFree(d_blobs));
    return 0;
}

}  // namespace

int main() {
    int dev = 0;
    CHECK_HIP(hipGetDevice(&dev));
    hipDeviceProp_t prop{};
    CHECK_HIP(hipGetDeviceProperties(&prop, dev));
    std::printf("hip_moe_prefill_kq_parity on %s (%s, wave%d, %d CUs)\n",
                prop.name, prop.gcnArchName, prop.warpSize, prop.multiProcessorCount);

    struct Pair { ggml_type gu; ggml_type d; };
    const Pair pairs[] = {
        {GGML_TYPE_IQ4_XS, GGML_TYPE_Q5_K},  // Qwen4 layers 0..7
        {GGML_TYPE_Q4_K,   GGML_TYPE_Q5_K},  // Qwen4 layers 8..31
        {GGML_TYPE_Q5_K,   GGML_TYPE_Q6_K},  // Qwen4 layers 32..39
        {GGML_TYPE_Q8_0,   GGML_TYPE_Q8_0},  // Qwen4 Q8_0
    };
    const int ms[] = {16, 64, 256, 512};

    mmq::Context mmq_ctx;
    int fails = 0;
    for (const Pair& p : pairs) {
        for (int M : ms) {
            CaseResult r{};
            const int rc = run_case(p.gu, p.d, M, r, mmq_ctx);
            if (rc != 0 || !r.ok) ++fails;
            std::printf("  gu=%-6s down=%-4s 2048x512 E=%d M=%3d (rows=%4d): rel_qref=%.3e rel_mmq=%.3e fp64(hip=%.3e mmq=%.3e) | mmq=%.3fms hip=%.3fms (%.2fx) [%s]\n",
                        type_name(p.gu), type_name(p.d), kExperts, M, kExperts * M,
                        r.rel_qref, r.rel_mmq, r.rel_fp64_hip, r.rel_fp64_mmq, r.ms_mmq, r.ms_hip,
                        (r.ms_hip > 0.0f ? r.ms_mmq / r.ms_hip : 0.0f),
                        (rc == 0 && r.ok) ? "PASS" : "FAIL");
        }
    }
    strata::kernels::hip_native_prefill_moe_set_enabled(-1);
    if (fails != 0) {
        std::fprintf(stderr, "hip_moe_prefill_kq_parity: %d FAILED\n", fails);
        return 1;
    }
    std::puts("hip_moe_prefill_kq_parity: ALL 16 CASES PASSED");
    return 0;
}
