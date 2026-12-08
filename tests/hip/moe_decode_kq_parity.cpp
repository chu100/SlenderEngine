// tests/hip/moe_decode_kq_parity.cpp - Standalone GPU parity & micro-benchmark for native HIP
// wave32 grouped decode MoE kernels (SLENDER_HIP_NATIVE_MOE=1 vs SLENDER_HIP_NATIVE_MOE=0)
// across Q4_K (12), Q5_K (13), Q6_K (14), Q8_0 (8), and IQ4_XS (23) at T = 1, 4, 5, 8.
#include "strata/kernels/hip_moe_decode.hpp"
#include "strata/kernels/iq_kernels.hpp"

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

uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

uint16_t make_small_f16(uint32_t& rng) {
    // Positive finite fp16 in [0.0078, 0.0625] (exponent 8..10, random mantissa) to stay well-scaled.
    const uint16_t exp = static_cast<uint16_t>(8 + (xorshift32(rng) % 3));
    const uint16_t mant = static_cast<uint16_t>(xorshift32(rng) & 0x3ffu);
    return static_cast<uint16_t>((exp << 10) | mant);
}

// Fill a quantized matrix buffer with realistic, NaN-free GGUF blocks for Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14).
void fill_quant_matrix(int ggml_type, uint8_t* dst, int64_t n_rows, int64_t n_cols, uint32_t& rng) {
    const size_t row_bytes = strata::kernels::iq_row_bytes(ggml_type, n_cols);
    for (int64_t r = 0; r < n_rows; ++r) {
        uint8_t* row = dst + static_cast<size_t>(r) * row_bytes;
        for (size_t i = 0; i < row_bytes; ++i) {
            row[i] = static_cast<uint8_t>(xorshift32(rng) & 0xffu);
        }
        if (ggml_type == 8) {
            // block_q8_0: 34 bytes = [fp16 d (2B), int8 qs[32]]
            const int64_t nb = n_cols / 32;
            for (int64_t b = 0; b < nb; ++b) {
                const uint16_t d = make_small_f16(rng);
                std::memcpy(row + b * 34, &d, 2);
            }
        } else if (ggml_type == 12) {
            // block_q4_K: 144 bytes = [half2 dm (4B), scales[12], qs[128]]
            const int64_t nb = n_cols / 256;
            for (int64_t b = 0; b < nb; ++b) {
                const uint16_t d = make_small_f16(rng);
                const uint16_t m = make_small_f16(rng);
                std::memcpy(row + b * 144 + 0, &d, 2);
                std::memcpy(row + b * 144 + 2, &m, 2);
            }
        } else if (ggml_type == 13) {
            // block_q5_K: 176 bytes = [half2 dm (4B), scales[12], qh[32], qs[128]]
            const int64_t nb = n_cols / 256;
            for (int64_t b = 0; b < nb; ++b) {
                const uint16_t d = make_small_f16(rng);
                const uint16_t m = make_small_f16(rng);
                std::memcpy(row + b * 176 + 0, &d, 2);
                std::memcpy(row + b * 176 + 2, &m, 2);
            }
        } else if (ggml_type == 14) {
            // block_q6_K: 210 bytes = [ql[128], qh[64], scales[16], fp16 d (2B)]
            const int64_t nb = n_cols / 256;
            for (int64_t b = 0; b < nb; ++b) {
                const uint16_t d = make_small_f16(rng);
                std::memcpy(row + b * 210 + 208, &d, 2);
            }
        } else if (ggml_type == 23) {
            // block_iq4_xs: 136 bytes = [fp16 d (2B), uint16 scales_h (2B), scales_l[4], qs[128]]
            const int64_t nb = n_cols / 256;
            for (int64_t b = 0; b < nb; ++b) {
                const uint16_t d = make_small_f16(rng);
                std::memcpy(row + b * 136 + 0, &d, 2);
            }
        }
    }
}

const char* type_name(int t) {
    switch (t) {
        case 8: return "Q8_0";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 23: return "IQ4_XS";
        default: return "?";
    }
}

struct CaseResult {
    bool ok = false;
    double rel_err = 0.0;
    double max_abs = 0.0;
    int ulp_diffs = 0;
    float ms_ref = 0.0f;
    float ms_hip = 0.0f;
};

int run_case(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, int T, int n_groups, CaseResult& res) {
    using namespace strata::kernels;
    const NativeExpertLayout L = native_expert_layout(gu_type, d_type, n_embd, n_ff);
    uint32_t rng = static_cast<uint32_t>(0x12345678u ^ (gu_type * 997) ^ (d_type * 131) ^ (T * 37));

    // Allocate n_groups expert blobs on GPU
    std::vector<uint8_t> h_blobs(static_cast<size_t>(n_groups) * L.bytes);
    for (int g = 0; g < n_groups; ++g) {
        uint8_t* b = h_blobs.data() + static_cast<size_t>(g) * L.bytes;
        fill_quant_matrix(gu_type, b, n_ff, n_embd, rng);
        fill_quant_matrix(gu_type, b + L.up_off, n_ff, n_embd, rng);
        fill_quant_matrix(d_type, b + L.down_off, n_embd, n_ff, rng);
    }

    uint8_t* d_blobs = nullptr;
    CHECK_HIP(hipMalloc(&d_blobs, h_blobs.size()));
    CHECK_HIP(hipMemcpy(d_blobs, h_blobs.data(), h_blobs.size(), hipMemcpyHostToDevice));

    // Each group receives T entries (testing exact T = 1, 4, 5, 8 per group!)
    const int cap_groups = n_groups;
    const int cap_entries = n_groups * T;
    std::vector<unsigned long long> h_grp_ptr(cap_groups);
    std::vector<int32_t> h_grp_start(cap_groups + 1);
    std::vector<int32_t> h_ent_tok(cap_entries);
    std::vector<int32_t> h_ent_dst(cap_entries);
    for (int g = 0; g < n_groups; ++g) {
        h_grp_ptr[g] = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(d_blobs + static_cast<size_t>(g) * L.bytes));
        h_grp_start[g] = g * T;
        for (int t = 0; t < T; ++t) {
            h_ent_tok[g * T + t] = t;
            h_ent_dst[g * T + t] = g * T + t;
        }
    }
    h_grp_start[n_groups] = cap_entries;

    // Input activations: T rows of n_embd floats -> quantized to q8_1
    std::vector<float> h_x(static_cast<size_t>(T) * static_cast<size_t>(n_embd));
    for (float& v : h_x) {
        v = (static_cast<float>(static_cast<int32_t>(xorshift32(rng) % 2001u) - 1000)) * 0.002f;
    }
    float* d_x = nullptr;
    void* d_xq = nullptr;
    const size_t xq_bytes = static_cast<size_t>(T) * static_cast<size_t>(n_embd / 32) * 36u;
    CHECK_HIP(hipMalloc(&d_x, h_x.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_xq, xq_bytes));
    CHECK_HIP(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice));
    quantize_q8_1_rows(d_x, T, n_embd, d_xq, nullptr);

    unsigned long long* d_grp_ptr = nullptr;
    int32_t *d_grp_start = nullptr, *d_n_groups = nullptr, *d_ent_tok = nullptr, *d_ent_dst = nullptr;
    void* d_scratch = nullptr;
    float *d_out_ref = nullptr, *d_out_hip = nullptr;
    const size_t out_bytes = static_cast<size_t>(cap_entries) * static_cast<size_t>(n_embd) * sizeof(float);
    const size_t scratch_bytes = native_expert_scratch_bytes(cap_entries, n_ff);

    CHECK_HIP(hipMalloc(&d_grp_ptr, static_cast<size_t>(cap_groups) * sizeof(unsigned long long)));
    CHECK_HIP(hipMalloc(&d_grp_start, static_cast<size_t>(cap_groups + 1) * sizeof(int32_t)));
    CHECK_HIP(hipMalloc(&d_n_groups, sizeof(int32_t)));
    CHECK_HIP(hipMalloc(&d_ent_tok, static_cast<size_t>(cap_entries) * sizeof(int32_t)));
    CHECK_HIP(hipMalloc(&d_ent_dst, static_cast<size_t>(cap_entries) * sizeof(int32_t)));
    CHECK_HIP(hipMalloc(&d_scratch, scratch_bytes));
    CHECK_HIP(hipMalloc(&d_out_ref, out_bytes));
    CHECK_HIP(hipMalloc(&d_out_hip, out_bytes));

    CHECK_HIP(hipMemcpy(d_grp_ptr, h_grp_ptr.data(), static_cast<size_t>(cap_groups) * sizeof(unsigned long long), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_grp_start, h_grp_start.data(), static_cast<size_t>(cap_groups + 1) * sizeof(int32_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_n_groups, &n_groups, sizeof(int32_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_ent_tok, h_ent_tok.data(), static_cast<size_t>(cap_entries) * sizeof(int32_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_ent_dst, h_ent_dst.data(), static_cast<size_t>(cap_entries) * sizeof(int32_t), hipMemcpyHostToDevice));

    // Reference run: SLENDER_HIP_NATIVE_MOE=0
    CHECK_HIP(hipMemset(d_out_ref, 0, out_bytes));
    hip_native_moe_set_enabled(0);
    native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                          cap_groups, cap_entries, d_xq, d_scratch, d_out_ref, nullptr);
    CHECK_HIP(hipDeviceSynchronize());

    // Native HIP run: SLENDER_HIP_NATIVE_MOE=1
    CHECK_HIP(hipMemset(d_out_hip, 0, out_bytes));
    hip_native_moe_set_enabled(1);
    native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                          cap_groups, cap_entries, d_xq, d_scratch, d_out_hip, nullptr);
    CHECK_HIP(hipDeviceSynchronize());

    std::vector<float> h_ref(static_cast<size_t>(cap_entries) * static_cast<size_t>(n_embd));
    std::vector<float> h_hip(h_ref.size());
    CHECK_HIP(hipMemcpy(h_ref.data(), d_out_ref, out_bytes, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_hip.data(), d_out_hip, out_bytes, hipMemcpyDeviceToHost));

    double diff_sq = 0.0, ref_sq = 0.0, max_abs = 0.0;
    int ulp_diffs = 0;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        const float a = h_ref[i], b = h_hip[i];
        if (!std::isfinite(a) || !std::isfinite(b)) {
            std::fprintf(stderr, "Non-finite output at idx %zu (ref=%f hip=%f)\n", i, a, b);
            res.ok = false;
            return 1;
        }
        const double d = std::fabs(static_cast<double>(a) - static_cast<double>(b));
        if (d > max_abs) max_abs = d;
        diff_sq += d * d;
        ref_sq += static_cast<double>(a) * static_cast<double>(a);
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a, 4);
        std::memcpy(&ub, &b, 4);
        if (ua != ub) ++ulp_diffs;
    }
    res.rel_err = (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
    res.max_abs = max_abs;
    res.ulp_diffs = ulp_diffs;
    res.ok = (res.rel_err < 1e-4) && (ref_sq > 0.0);

    // Quick GPU timing (warmup + 30 iters)
    hipEvent_t ev0, ev1;
    CHECK_HIP(hipEventCreate(&ev0));
    CHECK_HIP(hipEventCreate(&ev1));
    constexpr int kIters = 30;

    hip_native_moe_set_enabled(0);
    for (int i = 0; i < 5; ++i)
        native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                              cap_groups, cap_entries, d_xq, d_scratch, d_out_ref, nullptr);
    CHECK_HIP(hipEventRecord(ev0));
    for (int i = 0; i < kIters; ++i)
        native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                              cap_groups, cap_entries, d_xq, d_scratch, d_out_ref, nullptr);
    CHECK_HIP(hipEventRecord(ev1));
    CHECK_HIP(hipEventSynchronize(ev1));
    CHECK_HIP(hipEventElapsedTime(&res.ms_ref, ev0, ev1));
    res.ms_ref /= kIters;

    hip_native_moe_set_enabled(1);
    for (int i = 0; i < 5; ++i)
        native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                              cap_groups, cap_entries, d_xq, d_scratch, d_out_hip, nullptr);
    CHECK_HIP(hipEventRecord(ev0));
    for (int i = 0; i < kIters; ++i)
        native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                              cap_groups, cap_entries, d_xq, d_scratch, d_out_hip, nullptr);
    CHECK_HIP(hipEventRecord(ev1));
    CHECK_HIP(hipEventSynchronize(ev1));
    CHECK_HIP(hipEventElapsedTime(&res.ms_hip, ev0, ev1));
    res.ms_hip /= kIters;

    CHECK_HIP(hipEventDestroy(ev0));
    CHECK_HIP(hipEventDestroy(ev1));
    CHECK_HIP(hipFree(d_out_hip));
    CHECK_HIP(hipFree(d_out_ref));
    CHECK_HIP(hipFree(d_scratch));
    CHECK_HIP(hipFree(d_ent_dst));
    CHECK_HIP(hipFree(d_ent_tok));
    CHECK_HIP(hipFree(d_n_groups));
    CHECK_HIP(hipFree(d_grp_start));
    CHECK_HIP(hipFree(d_grp_ptr));
    CHECK_HIP(hipFree(d_xq));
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
    std::printf("hip_moe_decode_kq_parity on %s (%s, wave%d)\n", prop.name, prop.gcnArchName, prop.warpSize);

    struct Pair { int gu; int down; };
    const Pair pairs[] = {
        {23, 13},  // IQ4_XS + Q5_K (Qwen4 layers 0..7)
        {12, 13},  // Q4_K + Q5_K (Qwen4 layers 8..31)
        {13, 14},  // Q5_K + Q6_K (Qwen4 layers 32..39)
        {14, 12},  // Q6_K + Q4_K
        {8, 8},    // Q8_0 + Q8_0
    };
    const int ts[] = {1, 4, 5, 8};

    int fails = 0;
    for (const Pair& p : pairs) {
        for (int T : ts) {
            CaseResult r{};
            const int rc = run_case(p.gu, p.down, 2048, 512, T, 8, r);
            if (rc != 0 || !r.ok) ++fails;
            std::printf("  gu=%-6s down=%-4s 2048x512 G=8 T=%d : rel=%.3e max_abs=%.3e ulp_diffs=%d | ref=%.3fms hip=%.3fms (%.2fx) [%s]\n",
                        type_name(p.gu), type_name(p.down), T, r.rel_err, r.max_abs, r.ulp_diffs,
                        r.ms_ref, r.ms_hip, (r.ms_hip > 0.0f ? r.ms_ref / r.ms_hip : 0.0f),
                        (rc == 0 && r.ok) ? "PASS" : "FAIL");
        }
    }
    strata::kernels::hip_native_moe_set_enabled(-1);
    if (fails != 0) {
        std::fprintf(stderr, "hip_moe_decode_kq_parity: %d FAILED\n", fails);
        return 1;
    }
    std::puts("hip_moe_decode_kq_parity: ALL 20 CASES PASSED");
    return 0;
}
