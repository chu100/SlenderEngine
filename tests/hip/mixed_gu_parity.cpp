// tests/hip/mixed_gu_parity.cpp - End-to-end FP64 parity test for mixed gate_type != up_type routed experts across:
//   1. GPU decode (`native_expert_grouped` with mixed gate/up layouts on HIP/RX 6600)
//   2. GPU prefill dequant (`iq_dequant_gu_f16(gate_type, up_type, ...)`)
//   3. CPU miss path (`native_quant_act` + `native_gu_rows` + `native_quant_h` + `native_down_rows`, including dual-act)
//   4. Multi-GPU Split load-time upcast (`fnx::conv::pack_mixed_expert_rows2_q8_0`, incl. bit-exact Q8_0 half copy)
#include "slender/kernels/cpu/native_expert.hpp"
#include "slender/kernels/iq_kernels.hpp"
#include "tensor_convert.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

// Provide the two tiny host-only helpers declared in src/split/src/gguf.hpp (implemented in gguf.cpp).
namespace fnx {
TypeInfo type_info(uint32_t t) {
    switch (t) {
        case T_Q8_0: return {32, 34};
        case T_Q4_K: return {256, 144};
        case T_Q5_K: return {256, 176};
        case T_Q6_K: return {256, 210};
        case T_IQ3_S: return {256, 110};
        case T_IQ4_XS: return {256, 136};
        case T_Q5_1: return {32, 24};
        case T_Q5_0: return {32, 22};
        case T_Q4_1: return {32, 20};
        case T_Q4_0: return {32, 18};
        default: throw std::runtime_error("unexpected test type");
    }
}
size_t Tensor::row_bytes() const {
    const TypeInfo ti = type_info(type);
    return (size_t) (ne[0] / ti.block) * (size_t) ti.bytes;
}
}  // namespace fnx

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

uint16_t make_f16_exp(uint32_t& rng, int exp_min, int exp_span) {
    const uint16_t exp = static_cast<uint16_t>(exp_min + (xorshift32(rng) % static_cast<uint32_t>(exp_span)));
    const uint16_t mant = static_cast<uint16_t>(xorshift32(rng) & 0x3ffu);
    return static_cast<uint16_t>((exp << 10) | mant);
}

void fill_quant_matrix(int ggml_type, uint8_t* dst, int64_t n_rows, int64_t n_cols, uint32_t& rng) {
    const size_t row_bytes = slender::kernels::iq_row_bytes(ggml_type, n_cols);
    for (int64_t r = 0; r < n_rows; ++r) {
        uint8_t* row = dst + static_cast<size_t>(r) * row_bytes;
        for (size_t i = 0; i < row_bytes; ++i) row[i] = static_cast<uint8_t>(xorshift32(rng) & 0xffu);
        if (ggml_type == 8) {
            // Q8_0: q in [-127, 127], exp 3..5 -> d in [2^-12, 2^-10] -> weights ~O(0.05)
            for (int64_t b = 0; b < n_cols / 32; ++b) {
                const uint16_t d = make_f16_exp(rng, 3, 3);
                std::memcpy(row + b * 34, &d, 2);
            }
        } else if (ggml_type == 12) {
            // Q4_K: s*q up to 63*15=945, exp 1..3 -> d in [2^-14, 2^-12] -> weights ~O(0.05)
            for (int64_t b = 0; b < n_cols / 256; ++b) {
                const uint16_t d = make_f16_exp(rng, 1, 3);
                const uint16_t m = make_f16_exp(rng, 4, 3);
                std::memcpy(row + b * 144 + 0, &d, 2);
                std::memcpy(row + b * 144 + 2, &m, 2);
            }
        } else if (ggml_type == 13) {
            // Q5_K: s*q up to 63*31=1953
            for (int64_t b = 0; b < n_cols / 256; ++b) {
                const uint16_t d = make_f16_exp(rng, 1, 2);
                const uint16_t m = make_f16_exp(rng, 4, 2);
                std::memcpy(row + b * 176 + 0, &d, 2);
                std::memcpy(row + b * 176 + 2, &m, 2);
            }
        } else if (ggml_type == 14) {
            // Q6_K: sc*q up to 127*32=4064 -> keep sc small (signed in [-16, 15]) and d ~2^-11 -> weights ~O(0.05)
            for (int64_t b = 0; b < n_cols / 256; ++b) {
                uint8_t* blk = row + b * 210;
                for (int s = 0; s < 16; ++s) {
                    const int8_t sv = static_cast<int8_t>(static_cast<int>(xorshift32(rng) % 31u) - 15);
                    blk[192 + s] = static_cast<uint8_t>(sv);
                }
                const uint16_t d = make_f16_exp(rng, 3, 3);
                std::memcpy(blk + 208, &d, 2);
            }
        } else if (ggml_type == 21) {
            // IQ3_S: (1+2*sc)*grid up to 31*15=465, exp 2..4 -> d in [2^-13, 2^-11] -> weights ~O(0.05)
            for (int64_t b = 0; b < n_cols / 256; ++b) {
                const uint16_t d = make_f16_exp(rng, 2, 3);
                std::memcpy(row + b * 110 + 0, &d, 2);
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
        case 21: return "IQ3_S";
        default: return "?";
    }
}

double rel_l2(const std::vector<float>& got, const std::vector<double>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) return 1e9;
        const double d = static_cast<double>(got[i]) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

// Quantize floats to Q8_1 (block 32: d = amax/127 as f16, q = round(x/d)) and return dequantized values in FP64.
void quant_dequant_q8_1_fp64(const float* x, int64_t n, std::vector<double>& out) {
    out.resize(static_cast<size_t>(n));
    for (int64_t b = 0; b < n / 32; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = (std::max)(amax, std::fabs(x[b * 32 + j]));
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        const double d_f16 = static_cast<double>(fnx::conv::h2f(fnx::conv::f2h(d)));
        for (int j = 0; j < 32; ++j) {
            const int q = static_cast<int>(std::lrintf(x[b * 32 + j] * id));
            const int qc = (std::max)(-127, (std::min)(127, q));
            out[static_cast<size_t>(b * 32 + j)] = d_f16 * static_cast<double>(qc);
        }
    }
}

// Compute FP64 reference (both unquantized `out_ref` and Q8_1-activation `out_qref`) for one expert blob.
void fp64_expert_ref(int gate_t, int up_t, int down_t, const uint8_t* blob, size_t up_off, size_t down_off,
                     int64_t n_embd, int64_t n_ff, const std::vector<float>& x, int T,
                     std::vector<double>& out_ref, std::vector<double>& out_qref) {
    std::vector<float> wg(static_cast<size_t>(n_ff * n_embd));
    std::vector<float> wu(static_cast<size_t>(n_ff * n_embd));
    std::vector<float> wd(static_cast<size_t>(n_embd * n_ff));
    fnx::conv::dequantize(static_cast<uint32_t>(gate_t), blob, wg.size(), wg.data());
    fnx::conv::dequantize(static_cast<uint32_t>(up_t), blob + up_off, wu.size(), wu.data());
    fnx::conv::dequantize(static_cast<uint32_t>(down_t), blob + down_off, wd.size(), wd.data());

    out_ref.assign(static_cast<size_t>(T * n_embd), 0.0);
    out_qref.assign(static_cast<size_t>(T * n_embd), 0.0);
    std::vector<double> h(static_cast<size_t>(n_ff), 0.0), xq, hq;
    std::vector<float> hf(static_cast<size_t>(n_ff), 0.0f);
    for (int t = 0; t < T; ++t) {
        const float* xt = x.data() + static_cast<size_t>(t * n_embd);
        quant_dequant_q8_1_fp64(xt, n_embd, xq);
        for (int64_t r = 0; r < n_ff; ++r) {
            double g = 0.0, u = 0.0, gq = 0.0, uq = 0.0;
            const float* gr = wg.data() + static_cast<size_t>(r * n_embd);
            const float* ur = wu.data() + static_cast<size_t>(r * n_embd);
            for (int64_t c = 0; c < n_embd; ++c) {
                g += static_cast<double>(gr[c]) * static_cast<double>(xt[c]);
                u += static_cast<double>(ur[c]) * static_cast<double>(xt[c]);
                gq += static_cast<double>(gr[c]) * xq[static_cast<size_t>(c)];
                uq += static_cast<double>(ur[c]) * xq[static_cast<size_t>(c)];
            }
            h[static_cast<size_t>(r)] = (g / (1.0 + std::exp(-g))) * u;
            hf[static_cast<size_t>(r)] = static_cast<float>((gq / (1.0 + std::exp(-gq))) * uq);
        }
        quant_dequant_q8_1_fp64(hf.data(), n_ff, hq);
        double* ot = out_ref.data() + static_cast<size_t>(t * n_embd);
        double* oqt = out_qref.data() + static_cast<size_t>(t * n_embd);
        for (int64_t r = 0; r < n_embd; ++r) {
            double s = 0.0, sq = 0.0;
            const float* dr = wd.data() + static_cast<size_t>(r * n_ff);
            for (int64_t c = 0; c < n_ff; ++c) {
                s += static_cast<double>(dr[c]) * h[static_cast<size_t>(c)];
                sq += static_cast<double>(dr[c]) * hq[static_cast<size_t>(c)];
            }
            ot[r] = s;
            oqt[r] = sq;
        }
    }
}

int test_gpu_and_cpu_case(int gate_t, int up_t, int down_t, int64_t n_embd, int64_t n_ff, int T, int& fails) {
    using namespace slender::kernels;
    if (!native_expert_supported(gate_t, up_t, down_t, n_embd, n_ff)) {
        std::fprintf(stderr, "FAIL: native_expert_supported(%s,%s,%s) returned false\n",
                     type_name(gate_t), type_name(up_t), type_name(down_t));
        ++fails;
        return 0;
    }
    const NativeExpertLayout L = native_expert_layout(gate_t, up_t, down_t, n_embd, n_ff);
    uint32_t rng = static_cast<uint32_t>(0x9e3779b9u ^ (gate_t * 31) ^ (up_t * 97) ^ (down_t * 193) ^ (T * 17) ^ n_embd);

    const int n_groups = 2;
    std::vector<uint8_t> h_blobs(static_cast<size_t>(n_groups) * L.bytes);
    for (int g = 0; g < n_groups; ++g) {
        uint8_t* b = h_blobs.data() + static_cast<size_t>(g) * L.bytes;
        fill_quant_matrix(gate_t, b, n_ff, n_embd, rng);
        fill_quant_matrix(up_t, b + L.up_off, n_ff, n_embd, rng);
        fill_quant_matrix(down_t, b + L.down_off, n_embd, n_ff, rng);
    }

    std::vector<float> h_x(static_cast<size_t>(T * n_embd));
    for (float& v : h_x) v = static_cast<float>(static_cast<int32_t>(xorshift32(rng) % 2001u) - 1000) * 0.002f;

    // 1. GPU decode (`native_expert_grouped`)
    uint8_t* d_blobs = nullptr;
    float* d_x = nullptr;
    void* d_xq = nullptr;
    unsigned long long* d_grp_ptr = nullptr;
    int32_t *d_grp_start = nullptr, *d_n_groups = nullptr, *d_ent_tok = nullptr, *d_ent_dst = nullptr;
    void* d_scratch = nullptr;
    float* d_out = nullptr;
    uint16_t* d_gu_f16 = nullptr;

    const int cap_entries = n_groups * T;
    const size_t xq_bytes = static_cast<size_t>(T) * static_cast<size_t>(n_embd / 32) * 36u;
    const size_t out_bytes = static_cast<size_t>(cap_entries) * static_cast<size_t>(n_embd) * sizeof(float);
    const size_t scratch_bytes = native_expert_scratch_bytes(cap_entries, n_ff);
    const size_t gu_f16_elems = static_cast<size_t>(2 * n_ff * n_embd);

    CHECK_HIP(hipMalloc(&d_blobs, h_blobs.size()));
    CHECK_HIP(hipMalloc(&d_x, h_x.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_xq, xq_bytes));
    CHECK_HIP(hipMalloc(&d_grp_ptr, static_cast<size_t>(n_groups) * sizeof(unsigned long long)));
    CHECK_HIP(hipMalloc(&d_grp_start, static_cast<size_t>(n_groups + 1) * sizeof(int32_t)));
    CHECK_HIP(hipMalloc(&d_n_groups, sizeof(int32_t)));
    CHECK_HIP(hipMalloc(&d_ent_tok, static_cast<size_t>(cap_entries) * sizeof(int32_t)));
    CHECK_HIP(hipMalloc(&d_ent_dst, static_cast<size_t>(cap_entries) * sizeof(int32_t)));
    CHECK_HIP(hipMalloc(&d_scratch, scratch_bytes));
    CHECK_HIP(hipMalloc(&d_out, out_bytes));
    CHECK_HIP(hipMalloc(&d_gu_f16, gu_f16_elems * sizeof(uint16_t)));

    std::vector<unsigned long long> h_grp_ptr(n_groups);
    std::vector<int32_t> h_grp_start(n_groups + 1), h_ent_tok(cap_entries), h_ent_dst(cap_entries);
    for (int g = 0; g < n_groups; ++g) {
        h_grp_ptr[g] = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(d_blobs + static_cast<size_t>(g) * L.bytes));
        h_grp_start[g] = g * T;
        for (int t = 0; t < T; ++t) {
            h_ent_tok[g * T + t] = t;
            h_ent_dst[g * T + t] = g * T + t;
        }
    }
    h_grp_start[n_groups] = cap_entries;

    CHECK_HIP(hipMemcpy(d_blobs, h_blobs.data(), h_blobs.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_grp_ptr, h_grp_ptr.data(), static_cast<size_t>(n_groups) * sizeof(unsigned long long), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_grp_start, h_grp_start.data(), static_cast<size_t>(n_groups + 1) * sizeof(int32_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_n_groups, &n_groups, sizeof(int32_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_ent_tok, h_ent_tok.data(), static_cast<size_t>(cap_entries) * sizeof(int32_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_ent_dst, h_ent_dst.data(), static_cast<size_t>(cap_entries) * sizeof(int32_t), hipMemcpyHostToDevice));

    quantize_q8_1_rows(d_x, T, n_embd, d_xq, nullptr);
    native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                          n_groups, cap_entries, d_xq, d_scratch, d_out, nullptr);

    // 2. GPU prefill dequant (`iq_dequant_gu_f16(gate_t, up_t, ...)`) on blob 0
    iq_dequant_gu_f16(gate_t, up_t, d_blobs, d_blobs + L.up_off, n_ff, n_embd, d_gu_f16, nullptr);
    CHECK_HIP(hipDeviceSynchronize());

    std::vector<float> h_out_gpu(static_cast<size_t>(cap_entries) * static_cast<size_t>(n_embd));
    std::vector<uint16_t> h_gu_f16(gu_f16_elems);
    CHECK_HIP(hipMemcpy(h_out_gpu.data(), d_out, out_bytes, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_gu_f16.data(), d_gu_f16, gu_f16_elems * sizeof(uint16_t), hipMemcpyDeviceToHost));

    // Check GPU prefill dequant against FP64 dequant reference
    std::vector<float> ref_g(static_cast<size_t>(n_ff * n_embd)), ref_u(static_cast<size_t>(n_ff * n_embd));
    fnx::conv::dequantize(static_cast<uint32_t>(gate_t), h_blobs.data(), ref_g.size(), ref_g.data());
    fnx::conv::dequantize(static_cast<uint32_t>(up_t), h_blobs.data() + L.up_off, ref_u.size(), ref_u.data());
    double dq_num = 0.0, dq_den = 0.0;
    for (int64_t r = 0; r < n_ff; ++r) {
        for (int64_t c = 0; c < n_embd; ++c) {
            const double gv = static_cast<double>(fnx::conv::h2f(h_gu_f16[static_cast<size_t>((2 * r) * n_embd + c)]));
            const double uv = static_cast<double>(fnx::conv::h2f(h_gu_f16[static_cast<size_t>((2 * r + 1) * n_embd + c)]));
            const double rg = static_cast<double>(ref_g[static_cast<size_t>(r * n_embd + c)]);
            const double ru = static_cast<double>(ref_u[static_cast<size_t>(r * n_embd + c)]);
            dq_num += (gv - rg) * (gv - rg) + (uv - ru) * (uv - ru);
            dq_den += rg * rg + ru * ru;
        }
    }
    const double dq_rel = dq_den > 0.0 ? std::sqrt(dq_num / dq_den) : 0.0;

    // 3. CPU miss path (`native_quant_act` + `native_gu_rows` + `native_quant_h` + `native_down_rows`)
    cpu::NativeFmt cf;
    std::string cerr;
    if (!cpu::native_fmt(gate_t, up_t, down_t, n_embd, n_ff, cf, cerr)) {
        std::fprintf(stderr, "FAIL: cpu::native_fmt(%s,%s,%s): %s\n",
                     type_name(gate_t), type_name(up_t), type_name(down_t), cerr.c_str());
        ++fails;
        return 0;
    }
    std::vector<std::vector<uint8_t>> c_act(static_cast<size_t>(T), std::vector<uint8_t>(cpu::kNativeActBytes));
    std::vector<const void*> c_act_p(static_cast<size_t>(T));
    for (int t = 0; t < T; ++t) {
        cpu::native_quant_act(cf, h_x.data() + static_cast<size_t>(t * n_embd), c_act[static_cast<size_t>(t)].data());
        c_act_p[static_cast<size_t>(t)] = c_act[static_cast<size_t>(t)].data();
    }

    double max_gpu_rel = 0.0, max_gpu_qref = 0.0, max_cpu_rel = 0.0;
    for (int g = 0; g < n_groups; ++g) {
        const uint8_t* blob = h_blobs.data() + static_cast<size_t>(g) * L.bytes;
        std::vector<double> ref_out, qref_out;
        fp64_expert_ref(gate_t, up_t, down_t, blob, L.up_off, L.down_off, n_embd, n_ff, h_x, T, ref_out, qref_out);

        std::vector<float> gpu_slice(h_out_gpu.begin() + static_cast<size_t>(g * T * n_embd),
                                     h_out_gpu.begin() + static_cast<size_t>((g + 1) * T * n_embd));
        max_gpu_rel = (std::max)(max_gpu_rel, rel_l2(gpu_slice, ref_out));
        max_gpu_qref = (std::max)(max_gpu_qref, rel_l2(gpu_slice, qref_out));

        std::vector<std::vector<float>> c_ff(static_cast<size_t>(T), std::vector<float>(static_cast<size_t>(n_ff)));
        std::vector<float*> c_ff_p(static_cast<size_t>(T));
        std::vector<std::vector<uint8_t>> c_hq(static_cast<size_t>(T), std::vector<uint8_t>(cpu::kNativeHBytes));
        std::vector<const void*> c_hq_p(static_cast<size_t>(T));
        std::vector<float> c_out(static_cast<size_t>(T * n_embd));
        std::vector<float*> c_out_p(static_cast<size_t>(T));
        for (int t = 0; t < T; ++t) {
            c_ff_p[static_cast<size_t>(t)] = c_ff[static_cast<size_t>(t)].data();
            c_hq_p[static_cast<size_t>(t)] = c_hq[static_cast<size_t>(t)].data();
            c_out_p[static_cast<size_t>(t)] = c_out.data() + static_cast<size_t>(t * n_embd);
        }
        cpu::native_gu_rows(cf, blob, c_act_p.data(), T, c_ff_p.data(), 0, static_cast<int>(n_ff));
        for (int t = 0; t < T; ++t)
            cpu::native_quant_h(cf, c_ff[static_cast<size_t>(t)].data(), c_hq[static_cast<size_t>(t)].data());
        cpu::native_down_rows(cf, blob, c_hq_p.data(), T, c_out_p.data(), 0, static_cast<int>(n_embd));
        max_cpu_rel = (std::max)(max_cpu_rel, rel_l2(c_out, ref_out));
    }

    const bool ok = (max_gpu_qref < 5e-3) && (max_gpu_rel < 3e-2) && (max_cpu_rel < 4e-2) && (dq_rel < 1e-3);
    std::printf("  [%s] %5s/%-5s/%-5s (%lldx%lld T=%d)  gpu_qref=%.3e  gpu_fp64=%.3e  cpu_fp64=%.3e  dq_f16=%.3e\n",
                ok ? "PASS" : "FAIL", type_name(gate_t), type_name(up_t), type_name(down_t),
                (long long) n_embd, (long long) n_ff, T, max_gpu_qref, max_gpu_rel, max_cpu_rel, dq_rel);
    if (!ok) ++fails;

    CHECK_HIP(hipFree(d_blobs));
    CHECK_HIP(hipFree(d_x));
    CHECK_HIP(hipFree(d_xq));
    CHECK_HIP(hipFree(d_grp_ptr));
    CHECK_HIP(hipFree(d_grp_start));
    CHECK_HIP(hipFree(d_n_groups));
    CHECK_HIP(hipFree(d_ent_tok));
    CHECK_HIP(hipFree(d_ent_dst));
    CHECK_HIP(hipFree(d_scratch));
    CHECK_HIP(hipFree(d_out));
    CHECK_HIP(hipFree(d_gu_f16));
    return 0;
}

void test_split_upcast(int& fails) {
    struct Pair { int t1, t2; };
    const Pair pairs[] = {
        {12, 8},   // Q4_K + Q8_0 (Q4_K_M L0-9 after Q6_K -> Q8_0)
        {13, 8},   // Q5_K + Q8_0 (Q5_K_M L0-9)
        {12, 14},  // Q4_K + Q6_K (direct)
        {21, 13},  // IQ3_S + Q5_K (IQ3_M L0-9)
        {21, 12},  // IQ3_S + Q4_K (IQ3_M L30-38)
    };
    const int64_t n_in = 512, n_ff = 64, n_exp = 3;
    const int r0 = 16, r1 = 48;  // TP2-style row slice
    uint32_t rng = 0x51a7c0deu;

    for (const Pair& p : pairs) {
        const size_t rb1 = slender::kernels::iq_row_bytes(p.t1, n_in);
        const size_t rb2 = slender::kernels::iq_row_bytes(p.t2, n_in);
        std::vector<uint8_t> b1(static_cast<size_t>(n_exp * n_ff) * rb1);
        std::vector<uint8_t> b2(static_cast<size_t>(n_exp * n_ff) * rb2);
        fill_quant_matrix(p.t1, b1.data(), n_exp * n_ff, n_in, rng);
        fill_quant_matrix(p.t2, b2.data(), n_exp * n_ff, n_in, rng);

        fnx::Tensor t1{}, t2{};
        t1.name = "gate"; t1.type = static_cast<uint32_t>(p.t1); t1.ne[0] = n_in; t1.ne[1] = n_ff; t1.ne[2] = n_exp; t1.data = b1.data();
        t2.name = "up";   t2.type = static_cast<uint32_t>(p.t2); t2.ne[0] = n_in; t2.ne[1] = n_ff; t2.ne[2] = n_exp; t2.data = b2.data();

        const size_t q8_rb = static_cast<size_t>(n_in / 32) * 34u;
        const size_t half = static_cast<size_t>(r1 - r0) * q8_rb;
        const size_t stride = 2 * half;
        std::vector<uint8_t> packed(static_cast<size_t>(n_exp) * stride);
        size_t out_rb = 0, out_st = 0;
        fnx::conv::pack_mixed_expert_rows2_q8_0(t1, t2, r0, r1, packed.data(), out_rb, out_st);

        bool q8_exact = (out_rb == q8_rb && out_st == stride);
        double num = 0.0, den = 0.0;
        std::vector<float> got_row(static_cast<size_t>(n_in)), ref_row(static_cast<size_t>(n_in));
        for (int64_t e = 0; e < n_exp; ++e) {
            const uint8_t* ep = packed.data() + static_cast<size_t>(e) * stride;
            if (p.t2 == 8) {
                const uint8_t* src2 = b2.data() + (static_cast<size_t>(e * n_ff) + static_cast<size_t>(r0)) * rb2;
                if (std::memcmp(ep + half, src2, half) != 0) q8_exact = false;
            }
            for (int r = r0; r < r1; ++r) {
                // Gate half
                fnx::conv::dequantize(fnx::T_Q8_0, ep + static_cast<size_t>(r - r0) * q8_rb, static_cast<size_t>(n_in), got_row.data());
                fnx::conv::dequantize(static_cast<uint32_t>(p.t1), b1.data() + (static_cast<size_t>(e * n_ff + r)) * rb1, static_cast<size_t>(n_in), ref_row.data());
                for (int64_t c = 0; c < n_in; ++c) {
                    const double d = static_cast<double>(got_row[c]) - static_cast<double>(ref_row[c]);
                    num += d * d;
                    den += static_cast<double>(ref_row[c]) * static_cast<double>(ref_row[c]);
                }
                // Up half
                fnx::conv::dequantize(fnx::T_Q8_0, ep + half + static_cast<size_t>(r - r0) * q8_rb, static_cast<size_t>(n_in), got_row.data());
                fnx::conv::dequantize(static_cast<uint32_t>(p.t2), b2.data() + (static_cast<size_t>(e * n_ff + r)) * rb2, static_cast<size_t>(n_in), ref_row.data());
                for (int64_t c = 0; c < n_in; ++c) {
                    const double d = static_cast<double>(got_row[c]) - static_cast<double>(ref_row[c]);
                    num += d * d;
                    den += static_cast<double>(ref_row[c]) * static_cast<double>(ref_row[c]);
                }
            }
        }
        const double rel = den > 0.0 ? std::sqrt(num / den) : 0.0;
        const bool ok = q8_exact && rel < 1.5e-2;
        std::printf("  [%s] split pack_mixed_expert_rows2_q8_0 (%5s + %-5s -> Q8_0)  rel=%.4e  q8_exact=%d\n",
                    ok ? "PASS" : "FAIL", type_name(p.t1), type_name(p.t2), rel, q8_exact ? 1 : 0);
        if (!ok) ++fails;
    }
}

}  // namespace

int main() {
    hipDeviceProp_t prop{};
    CHECK_HIP(hipGetDeviceProperties(&prop, 0));
    std::printf("hip_mixed_gu_parity on %s (%s)\n", prop.name, prop.gcnArchName);

    int fails = 0;
    struct Case { int gt, ut, dt; int64_t n, ff; int T; };
    const Case cases[] = {
        {12, 14, 12, 2048, 512, 1},  // Q4_K_M L0-9 (Qwen4)
        {12, 14, 12, 2048, 512, 4},
        {14,  8,  8, 2048, 512, 1},  // Q4_K_M L39 / Q6_K L0-9 (dual CPU act Q8_K + Q8_0)
        {14,  8,  8, 2048, 512, 4},
        {13,  8, 13, 2048, 512, 1},  // Q5_K_M L0-9 (dual CPU act Q8_K + Q8_0)
        {13,  8, 13, 2048, 512, 4},
        {21, 13, 12, 2048, 512, 1},  // IQ3_M L0-9
        {21, 12, 12, 2048, 512, 4},  // IQ3_M L30-38
        {12, 14,  8, 2560, 640, 4},  // Qwen3.5 geometry
        {13,  8,  8, 2560, 640, 1},  // Qwen3.5 geometry (dual CPU act)
    };
    for (const Case& c : cases) {
        const int rc = test_gpu_and_cpu_case(c.gt, c.ut, c.dt, c.n, c.ff, c.T, fails);
        if (rc != 0) return rc;
    }
    test_split_upcast(fails);

    std::printf("hip_mixed_gu_parity: %s (%d failures)\n", fails == 0 ? "ALL PASSED" : "FAILED", fails);
    return fails == 0 ? 0 : 1;
}
