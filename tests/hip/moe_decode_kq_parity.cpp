// tests/hip/moe_decode_kq_parity.cpp - Pillar A06: Standalone GPU parity & micro-benchmark for native HIP
// wave32 grouped decode MoE kernels (SLENDER_HIP_NATIVE_MOE=1 vs SLENDER_HIP_NATIVE_MOE=0)
// across ALL 21 UD/GGUF quant types (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K,
// IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, IQ1_M, MXFP4, NVFP4) + mixed_gu at T = 1, 4, 8.
#include "slender/kernels/hip_moe_decode.hpp"
#include "slender/kernels/iq_kernels.hpp"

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

// Fill a quantized matrix buffer with realistic, NaN-free GGUF blocks for all 21 UD/GGUF types.
void fill_quant_matrix(int ggml_type, uint8_t* dst, int64_t n_rows, int64_t n_cols, uint32_t& rng) {
    const size_t row_bytes = (ggml_type == 39)
                                 ? static_cast<size_t>(n_cols / 32) * 17u
                                 : slender::kernels::iq_row_bytes(ggml_type, n_cols);
    for (int64_t r = 0; r < n_rows; ++r) {
        uint8_t* row = dst + static_cast<size_t>(r) * row_bytes;
        for (size_t i = 0; i < row_bytes; ++i) {
            row[i] = static_cast<uint8_t>(xorshift32(rng) & 0xffu);
        }
        auto set_f16 = [&](size_t off) {
            const uint16_t d = make_small_f16(rng);
            std::memcpy(row + off, &d, 2);
        };
        switch (ggml_type) {
            case 2: {  // Q4_0: 18 B = [d(2), qs(16)]
                const int64_t nb = n_cols / 32;
                for (int64_t b = 0; b < nb; ++b) set_f16(static_cast<size_t>(b) * 18u + 0u);
                break;
            }
            case 3: {  // Q4_1: 20 B = [d(2), m(2), qs(16)]
                const int64_t nb = n_cols / 32;
                for (int64_t b = 0; b < nb; ++b) { set_f16(static_cast<size_t>(b) * 20u + 0u); set_f16(static_cast<size_t>(b) * 20u + 2u); }
                break;
            }
            case 6: {  // Q5_0: 22 B = [d(2), qh(4), qs(16)]
                const int64_t nb = n_cols / 32;
                for (int64_t b = 0; b < nb; ++b) set_f16(static_cast<size_t>(b) * 22u + 0u);
                break;
            }
            case 7: {  // Q5_1: 24 B = [d(2), m(2), qh(4), qs(16)]
                const int64_t nb = n_cols / 32;
                for (int64_t b = 0; b < nb; ++b) { set_f16(static_cast<size_t>(b) * 24u + 0u); set_f16(static_cast<size_t>(b) * 24u + 2u); }
                break;
            }
            case 8: {  // Q8_0: 34 B = [d(2), qs(32)]
                const int64_t nb = n_cols / 32;
                for (int64_t b = 0; b < nb; ++b) set_f16(static_cast<size_t>(b) * 34u + 0u);
                break;
            }
            case 10: {  // Q2_K: 84 B = [scales(16), qs(64), d(2), dmin(2)]
                const int64_t nb = n_cols / 256;
                for (int64_t b = 0; b < nb; ++b) { set_f16(static_cast<size_t>(b) * 84u + 80u); set_f16(static_cast<size_t>(b) * 84u + 82u); }
                break;
            }
            case 11: {  // Q3_K: 110 B = [hmask(32), qs(64), scales(12), d(2)]
                const int64_t nb = n_cols / 256;
                for (int64_t b = 0; b < nb; ++b) set_f16(static_cast<size_t>(b) * 110u + 108u);
                break;
            }
            case 12: {  // Q4_K: 144 B = [d(2), dmin(2), scales(12), qs(128)]
                const int64_t nb = n_cols / 256;
                for (int64_t b = 0; b < nb; ++b) { set_f16(static_cast<size_t>(b) * 144u + 0u); set_f16(static_cast<size_t>(b) * 144u + 2u); }
                break;
            }
            case 13: {  // Q5_K: 176 B = [d(2), dmin(2), scales(12), qh(32), qs(128)]
                const int64_t nb = n_cols / 256;
                for (int64_t b = 0; b < nb; ++b) { set_f16(static_cast<size_t>(b) * 176u + 0u); set_f16(static_cast<size_t>(b) * 176u + 2u); }
                break;
            }
            case 14: {  // Q6_K: 210 B = [ql(128), qh(64), scales(16), d(2)]
                const int64_t nb = n_cols / 256;
                for (int64_t b = 0; b < nb; ++b) set_f16(static_cast<size_t>(b) * 210u + 208u);
                break;
            }
            case 16: {  // IQ2_XXS: 66 B = [d(2), qs(64)]
                const int64_t nb = n_cols / 256;
                for (int64_t b = 0; b < nb; ++b) set_f16(static_cast<size_t>(b) * 66u + 0u);
                break;
            }
            case 17: {  // IQ2_XS: 74 B = [d(2), qs(64), scales(8)]
                const int64_t nb = n_cols / 256;
                for (int64_t b = 0; b < nb; ++b) set_f16(static_cast<size_t>(b) * 74u + 0u);
                break;
            }
            case 18: {  // IQ3_XXS: 98 B = [d(2), qs(96)]
                const int64_t nb = n_cols / 256;
                for (int64_t b = 0; b < nb; ++b) set_f16(static_cast<size_t>(b) * 98u + 0u);
                break;
            }
            case 19: {  // IQ1_S: 50 B = [d(2), qs(32), qh(16)]
                const int64_t nb = n_cols / 256;
                for (int64_t b = 0; b < nb; ++b) set_f16(static_cast<size_t>(b) * 50u + 0u);
                break;
            }
            case 20: {  // IQ4_NL: 18 B = [d(2), qs(16)]
                const int64_t nb = n_cols / 32;
                for (int64_t b = 0; b < nb; ++b) set_f16(static_cast<size_t>(b) * 18u + 0u);
                break;
            }
            case 21: {  // IQ3_S: 110 B = [d(2), qs(64), qh(8), signs(32), scales(4)]
                const int64_t nb = n_cols / 256;
                for (int64_t b = 0; b < nb; ++b) set_f16(static_cast<size_t>(b) * 110u + 0u);
                break;
            }
            case 22: {  // IQ2_S: 82 B = [d(2), qs(64), qh(8), scales(8)]
                const int64_t nb = n_cols / 256;
                for (int64_t b = 0; b < nb; ++b) set_f16(static_cast<size_t>(b) * 82u + 0u);
                break;
            }
            case 23: {  // IQ4_XS: 136 B = [d(2), scales_h(2), scales_l(4), qs(128)]
                const int64_t nb = n_cols / 256;
                for (int64_t b = 0; b < nb; ++b) set_f16(static_cast<size_t>(b) * 136u + 0u);
                break;
            }
            case 29: {  // IQ1_M: 56 B = [qs(32), qh(16), scales(8)]
                const int64_t nb = n_cols / 256;
                for (int64_t b = 0; b < nb; ++b) {
                    const uint16_t d = make_small_f16(rng);
                    uint16_t sc[4];
                    std::memcpy(sc, row + static_cast<size_t>(b) * 56u + 48u, 8);
                    sc[0] = static_cast<uint16_t>((sc[0] & 0x0FFFu) | ((d & 0x000Fu) << 12));
                    sc[1] = static_cast<uint16_t>((sc[1] & 0x0FFFu) | ((d & 0x00F0u) << 8));
                    sc[2] = static_cast<uint16_t>((sc[2] & 0x0FFFu) | ((d & 0x0F00u) << 4));
                    sc[3] = static_cast<uint16_t>((sc[3] & 0x0FFFu) | (d & 0xF000u));
                    std::memcpy(row + static_cast<size_t>(b) * 56u + 48u, sc, 8);
                }
                break;
            }
            case 39: {  // MXFP4: 17 B = [e(1), qs(16)]
                const int64_t nb = n_cols / 32;
                for (int64_t b = 0; b < nb; ++b) {
                    row[static_cast<size_t>(b) * 17u] = static_cast<uint8_t>(118 + (xorshift32(rng) % 6));
                }
                break;
            }
            case 40: {  // NVFP4: 36 B = [d[4], qs[32]]
                const int64_t nb = n_cols / 64;
                for (int64_t b = 0; b < nb; ++b) {
                    for (int k = 0; k < 4; ++k) {
                        row[static_cast<size_t>(b) * 36u + static_cast<size_t>(k)] =
                            static_cast<uint8_t>(0x20 + (xorshift32(rng) % 0x18));
                    }
                }
                break;
            }
            default:
                break;
        }
    }
}

const char* type_name(int t) {
    switch (t) {
        case 2: return "Q4_0";
        case 3: return "Q4_1";
        case 6: return "Q5_0";
        case 7: return "Q5_1";
        case 8: return "Q8_0";
        case 10: return "Q2_K";
        case 11: return "Q3_K";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS";
        case 19: return "IQ1_S";
        case 20: return "IQ4_NL";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 23: return "IQ4_XS";
        case 29: return "IQ1_M";
        case 39: return "MXFP4";
        case 40: return "NVFP4";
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

int run_case(int gate_type, int up_type, int d_type, int64_t n_embd, int64_t n_ff, int T, int n_groups, CaseResult& res) {
    using namespace slender::kernels;
    const NativeExpertLayout L = (gate_type == up_type)
                                     ? native_expert_layout(gate_type, d_type, n_embd, n_ff)
                                     : native_expert_layout(gate_type, up_type, d_type, n_embd, n_ff);
    uint32_t rng = static_cast<uint32_t>(0x12345678u ^ (gate_type * 997) ^ (up_type * 521) ^ (d_type * 131) ^ (T * 37));

    std::vector<uint8_t> h_blobs(static_cast<size_t>(n_groups) * L.bytes, 0);
    for (int g = 0; g < n_groups; ++g) {
        uint8_t* b = h_blobs.data() + static_cast<size_t>(g) * L.bytes;
        fill_quant_matrix(gate_type, b, n_ff, n_embd, rng);
        fill_quant_matrix(up_type, b + L.up_off, n_ff, n_embd, rng);
        fill_quant_matrix(d_type, b + L.down_off, n_embd, n_ff, rng);
        if (L.tail_off != 0) {
            const float tail[4] = {0.15f, 0.12f, 0.18f, 0.0f};
            std::memcpy(b + L.tail_off, tail, sizeof(tail));
        }
    }

    uint8_t* d_blobs = nullptr;
    CHECK_HIP(hipMalloc(&d_blobs, h_blobs.size()));
    CHECK_HIP(hipMemcpy(d_blobs, h_blobs.data(), h_blobs.size(), hipMemcpyHostToDevice));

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
    const size_t hq_off = 3u * (((static_cast<size_t>(cap_entries) * static_cast<size_t>(n_ff) * sizeof(float)) + 255u) & ~size_t(255u));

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

    // Reference run: SLENDER_HIP_NATIVE_MOE=0 (iq_kernels.cu)
    CHECK_HIP(hipMemset(d_out_ref, 0, out_bytes));
    hip_native_moe_set_enabled(0);
    native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                          cap_groups, cap_entries, d_xq, d_scratch, d_out_ref, nullptr);
    CHECK_HIP(hipDeviceSynchronize());

    // Native HIP run: for uniform gu use native_expert_grouped(enabled=1); for mixed_gu call hip_moe_* directly too!
    auto run_hip = [&]() -> bool {
        if (L.mixed_gu()) {
            void* d_hq = static_cast<uint8_t*>(d_scratch) + hq_off;
            if (!hip_moe_gu_swiglu_kq(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_tok,
                                      cap_groups, cap_entries, cap_groups, d_xq, d_hq, nullptr)) return false;
            if (!hip_moe_down_kq(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst,
                                 cap_groups, cap_entries, cap_groups, d_hq, d_out_hip, nullptr)) return false;
            return true;
        }
        hip_native_moe_set_enabled(1);
        native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                              cap_groups, cap_entries, d_xq, d_scratch, d_out_hip, nullptr);
        return true;
    };

    CHECK_HIP(hipMemset(d_out_hip, 0, out_bytes));
    if (!run_hip()) {
        std::fprintf(stderr, "hip_moe_* returned false for (%s,%s,%s)\n", type_name(gate_type), type_name(up_type), type_name(d_type));
        res.ok = false;
        return 1;
    }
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

    hipEvent_t ev0, ev1;
    CHECK_HIP(hipEventCreate(&ev0));
    CHECK_HIP(hipEventCreate(&ev1));
    constexpr int kIters = 15;

    hip_native_moe_set_enabled(0);
    for (int i = 0; i < 3; ++i)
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

    for (int i = 0; i < 3; ++i) run_hip();
    CHECK_HIP(hipEventRecord(ev0));
    for (int i = 0; i < kIters; ++i) run_hip();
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

    struct Triple { int g; int u; int d; };
    const Triple cases[] = {
        // Core Qwen4 UD-Q4_K_M + K-quant / Q8_0 / legacy UD
        {23, 23, 13},  // IQ4_XS + Q5_K (Qwen4 layers 0..7)
        {12, 12, 13},  // Q4_K + Q5_K (Qwen4 layers 8..31)
        {13, 13, 14},  // Q5_K + Q6_K (Qwen4 layers 32..39)
        {14, 14, 12},  // Q6_K + Q4_K
        {8,  8,  8},   // Q8_0 + Q8_0
        {10, 10, 10},  // Q2_K + Q2_K
        {11, 11, 11},  // Q3_K + Q3_K
        {2,  2,  2},   // Q4_0 + Q4_0
        {3,  3,  3},   // Q4_1 + Q4_1
        {6,  6,  6},   // Q5_0 + Q5_0
        {7,  7,  7},   // Q5_1 + Q5_1
        // All IQ1/IQ2/IQ3/IQ4 + MXFP4 + NVFP4 (also tests sub-16 down on n_ff=512!)
        {20, 20, 20},  // IQ4_NL + IQ4_NL
        {23, 23, 23},  // IQ4_XS + IQ4_XS (sub-16 down)
        {21, 21, 21},  // IQ3_S + IQ3_S (sub-16 down)
        {18, 18, 18},  // IQ3_XXS + IQ3_XXS (sub-16 down)
        {22, 22, 22},  // IQ2_S + IQ2_S (sub-16 down)
        {17, 17, 17},  // IQ2_XS + IQ2_XS (sub-16 down)
        {16, 16, 16},  // IQ2_XXS + IQ2_XXS (sub-16 down)
        {19, 19, 19},  // IQ1_S + IQ1_S (sub-16 down)
        {29, 29, 29},  // IQ1_M + IQ1_M (sub-16 down)
        {39, 39, 39},  // MXFP4 + MXFP4 (sub-16 down)
        {40, 40, 40},  // NVFP4 + NVFP4 (sub-16 down + tail scales)
        // Mixed gate/up tiers (gate_type != up_type)
        {12, 13, 13},  // mixed Q4_K/Q5_K -> Q5_K
        {23, 12, 14},  // mixed IQ4_XS/Q4_K -> Q6_K
        {21, 20, 23},  // mixed IQ3_S/IQ4_NL -> IQ4_XS
        {11, 39, 10},  // mixed Q3_K/MXFP4 -> Q2_K
    };
    const int ts[] = {1, 4, 8};

    int total = 0;
    int fails = 0;
    for (const Triple& c : cases) {
        for (int T : ts) {
            ++total;
            CaseResult r{};
            const int rc = run_case(c.g, c.u, c.d, 2048, 512, T, 8, r);
            if (rc != 0 || !r.ok) ++fails;
            std::printf("  g=%-7s u=%-7s d=%-7s 2048x512 G=8 T=%d : rel=%.3e max_abs=%.3e ulp=%d | ref=%.3fms hip=%.3fms (%.2fx) [%s]\n",
                        type_name(c.g), type_name(c.u), type_name(c.d), T, r.rel_err, r.max_abs, r.ulp_diffs,
                        r.ms_ref, r.ms_hip, (r.ms_hip > 0.0f ? r.ms_ref / r.ms_hip : 0.0f),
                        (rc == 0 && r.ok) ? "PASS" : "FAIL");
        }
    }
    slender::kernels::hip_native_moe_set_enabled(-1);
    if (fails != 0) {
        std::fprintf(stderr, "hip_moe_decode_kq_parity: %d / %d FAILED\n", fails, total);
        return 1;
    }
    std::printf("hip_moe_decode_kq_parity: ALL %d CASES PASSED\n", total);
    return 0;
}
