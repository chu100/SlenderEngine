// tests/hip/dense_gemv_hip_parity.cpp - GPU parity & bandwidth benchmark for native RDNA HIP decode GEMVs.
//
// Verifies Q8_0 (single, same-pair, split-dual), BF16 (single, aux-fused), and FP16 decode GEMVs across
// T = 1..8 against exact baseline / CPU FP64 references on real Qwen4-35B-A3B & Flash-Next decode shapes.
#include "slender/kernels/bf16_gemv.hpp"
#include "slender/kernels/dequant_bf16.hpp"
#include "slender/kernels/hip_dense_gemv.hpp"
#include "slender/kernels/native_mmvq.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val);
#else
    setenv(name, val, 1);
#endif
}

void ck(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "FAIL %s: %s\n", what, hipGetErrorString(e));
        std::exit(1);
    }
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_f16(float f) {
    const __half h = __float2half(f);
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

float f16_to_f32(uint16_t b) {
    __half h;
    std::memcpy(&h, &b, 2);
    return __half2float(h);
}

uint32_t lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

float rand_f(uint32_t& s) {
    const float u = static_cast<float>(lcg(s) >> 8) * (1.0f / 16777216.0f);
    return (u * 2.0f - 1.0f) * 0.5f;
}

void fill_q8_0(std::vector<uint8_t>& buf, int n_in, int n_out, uint32_t seed) {
    const int bpr = n_in / 32;
    buf.resize(static_cast<size_t>(n_out) * bpr * 34u);
    for (int r = 0; r < n_out; ++r) {
        for (int b = 0; b < bpr; ++b) {
            uint8_t* p = buf.data() + (static_cast<size_t>(r) * bpr + b) * 34u;
            const float d = 0.002f + 0.01f * std::fabs(rand_f(seed));
            const uint16_t dh = f32_to_f16(d);
            std::memcpy(p, &dh, 2);
            for (int j = 0; j < 32; ++j) {
                const int q = static_cast<int>(lcg(seed) % 251u) - 125;
                p[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(q));
            }
        }
    }
}

struct ErrStats {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
};

ErrStats compare_vecs(const std::vector<float>& ref, const std::vector<float>& got) {
    double num = 0.0, den = 0.0, ma = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        ma = (std::max)(ma, std::fabs(d));
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return {ma, std::sqrt(num / (std::max)(den, 1e-12))};
}

bool test_q8_0(hipStream_t st) {
    struct Case {
        const char* name;
        int n_in;
        int n_out;
        int T;
    };
    const Case cases[] = {
        {"shared_down_512x2048_T1", 512, 2048, 1},
        {"shared_down_512x2048_T4", 512, 2048, 4},
        {"shared_down_640x2560_T3", 640, 2560, 3},
        {"qsa_kv_2048x512_T4", 2048, 512, 4},
        {"gdn_z_2048x4096_T1", 2048, 4096, 1},
        {"gdn_z_2048x4096_T4", 2048, 4096, 4},
        {"gdn_qkv_2048x8192_T4", 2048, 8192, 4},
        {"gdn_out_4096x2048_T4", 4096, 2048, 4},
        {"q8_tail_2048x257_T6", 2048, 257, 6},
        {"q8_wide_2048x1024_T8", 2048, 1024, 8},
        {"q8_tiny_2048x32_T2", 2048, 32, 2},
        {"q8_odd_bpr6_192x128_T4", 192, 128, 4},
    };

    for (const auto& tc : cases) {
        uint32_t seed = 1337u + static_cast<uint32_t>(tc.n_in * 7 + tc.n_out * 13 + tc.T);
        std::vector<uint8_t> h_w;
        fill_q8_0(h_w, tc.n_in, tc.n_out, seed);
        std::vector<float> h_x(static_cast<size_t>(tc.T) * tc.n_in);
        for (float& v : h_x) v = rand_f(seed);

        void *d_w = nullptr, *d_xq = nullptr;
        float *d_x = nullptr, *d_ref = nullptr, *d_got = nullptr;
        const size_t xq_bytes = slender::kernels::native_q8_1_bytes(tc.n_in, tc.T);
        const size_t y_elems = static_cast<size_t>(tc.T) * tc.n_out;
        ck(hipMalloc(&d_w, h_w.size()), "malloc w");
        ck(hipMalloc(&d_x, h_x.size() * sizeof(float)), "malloc x");
        ck(hipMalloc(&d_xq, xq_bytes), "malloc xq");
        ck(hipMalloc(&d_ref, y_elems * sizeof(float)), "malloc ref");
        ck(hipMalloc(&d_got, y_elems * sizeof(float)), "malloc got");
        ck(hipMemcpy(d_w, h_w.data(), h_w.size(), hipMemcpyHostToDevice), "cpy w");
        ck(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice), "cpy x");
        slender::kernels::native_quantize_q8_1(d_x, d_xq, tc.n_in, tc.T, st);

        set_env_var("SLENDER_HIP_NATIVE_GEMV", "0");
        slender::kernels::native_q8_0_mmvq(d_w, d_xq, d_ref, tc.n_in, tc.n_out, tc.T, st);
        set_env_var("SLENDER_HIP_NATIVE_GEMV", "1");
        const bool ok = slender::kernels::hip_dense_gemv_q8_0(d_w, d_xq, d_got, tc.n_in, tc.n_out, tc.T, st);
        ck(hipStreamSynchronize(st), "sync q8");
        if (!ok) {
            std::fprintf(stderr, "FAIL %s: hip_dense_gemv_q8_0 returned false\n", tc.name);
            return false;
        }

        std::vector<float> h_ref(y_elems), h_got(y_elems);
        ck(hipMemcpy(h_ref.data(), d_ref, y_elems * sizeof(float), hipMemcpyDeviceToHost), "cpy ref");
        ck(hipMemcpy(h_got.data(), d_got, y_elems * sizeof(float), hipMemcpyDeviceToHost), "cpy got");
        const ErrStats e = compare_vecs(h_ref, h_got);
        std::printf("  Q8_0 %-26s max_abs=%.3e rel_l2=%.3e\n", tc.name, e.max_abs, e.rel_l2);
        if (e.rel_l2 > 1e-5 || e.max_abs > 1e-3) {
            std::fprintf(stderr, "FAIL %s: tolerance exceeded\n", tc.name);
            return false;
        }
        ck(hipFree(d_w), "free w");
        ck(hipFree(d_x), "free x");
        ck(hipFree(d_xq), "free xq");
        ck(hipFree(d_ref), "free ref");
        ck(hipFree(d_got), "free got");
    }

    // Dual tests: same-size pair (shared_gate + shared_up) and split-size dual (gdn_qkv + gdn_z)
    struct DualCase {
        const char* name;
        int n_in;
        int n_out1;
        int n_out2;
        int T;
    };
    const DualCase dcases[] = {
        {"pair_shared_gu_T1", 2048, 512, 512, 1},
        {"pair_shared_gu_T4", 2048, 512, 512, 4},
        {"dual_gdn_qkv_z_T1", 2048, 8192, 4096, 1},
        {"dual_gdn_qkv_z_T4", 2048, 8192, 4096, 4},
        {"dual_gdn_qkv_z_T6", 2048, 8192, 4096, 6},
    };
    for (const auto& tc : dcases) {
        uint32_t seed = 4242u + static_cast<uint32_t>(tc.n_out1 + tc.T * 31);
        std::vector<uint8_t> h_w1, h_w2;
        fill_q8_0(h_w1, tc.n_in, tc.n_out1, seed);
        fill_q8_0(h_w2, tc.n_in, tc.n_out2, seed + 99u);
        std::vector<float> h_x(static_cast<size_t>(tc.T) * tc.n_in);
        for (float& v : h_x) v = rand_f(seed);

        void *d_w1 = nullptr, *d_w2 = nullptr, *d_xq = nullptr;
        float *d_x = nullptr, *d_r1 = nullptr, *d_r2 = nullptr, *d_g1 = nullptr, *d_g2 = nullptr;
        const size_t y1_n = static_cast<size_t>(tc.T) * tc.n_out1;
        const size_t y2_n = static_cast<size_t>(tc.T) * tc.n_out2;
        ck(hipMalloc(&d_w1, h_w1.size()), "malloc w1");
        ck(hipMalloc(&d_w2, h_w2.size()), "malloc w2");
        ck(hipMalloc(&d_x, h_x.size() * sizeof(float)), "malloc x");
        ck(hipMalloc(&d_xq, slender::kernels::native_q8_1_bytes(tc.n_in, tc.T)), "malloc xq");
        ck(hipMalloc(&d_r1, y1_n * sizeof(float)), "malloc r1");
        ck(hipMalloc(&d_r2, y2_n * sizeof(float)), "malloc r2");
        ck(hipMalloc(&d_g1, y1_n * sizeof(float)), "malloc g1");
        ck(hipMalloc(&d_g2, y2_n * sizeof(float)), "malloc g2");
        ck(hipMemcpy(d_w1, h_w1.data(), h_w1.size(), hipMemcpyHostToDevice), "cpy w1");
        ck(hipMemcpy(d_w2, h_w2.data(), h_w2.size(), hipMemcpyHostToDevice), "cpy w2");
        ck(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice), "cpy x");
        slender::kernels::native_quantize_q8_1(d_x, d_xq, tc.n_in, tc.T, st);

        set_env_var("SLENDER_HIP_NATIVE_GEMV", "0");
        slender::kernels::native_q8_0_mmvq(d_w1, d_xq, d_r1, tc.n_in, tc.n_out1, tc.T, st);
        slender::kernels::native_q8_0_mmvq(d_w2, d_xq, d_r2, tc.n_in, tc.n_out2, tc.T, st);
        set_env_var("SLENDER_HIP_NATIVE_GEMV", "1");
        const bool ok = slender::kernels::hip_dense_gemv_q8_0_dual(d_w1, d_w2, d_xq, d_g1, d_g2,
                                                                  tc.n_in, tc.n_out1, tc.n_out2, tc.T, st);
        ck(hipStreamSynchronize(st), "sync dual");
        if (!ok) {
            std::fprintf(stderr, "FAIL %s: hip_dense_gemv_q8_0_dual returned false\n", tc.name);
            return false;
        }
        std::vector<float> hr1(y1_n), hg1(y1_n), hr2(y2_n), hg2(y2_n);
        ck(hipMemcpy(hr1.data(), d_r1, y1_n * sizeof(float), hipMemcpyDeviceToHost), "cpy r1");
        ck(hipMemcpy(hg1.data(), d_g1, y1_n * sizeof(float), hipMemcpyDeviceToHost), "cpy g1");
        ck(hipMemcpy(hr2.data(), d_r2, y2_n * sizeof(float), hipMemcpyDeviceToHost), "cpy r2");
        ck(hipMemcpy(hg2.data(), d_g2, y2_n * sizeof(float), hipMemcpyDeviceToHost), "cpy g2");
        const ErrStats e1 = compare_vecs(hr1, hg1);
        const ErrStats e2 = compare_vecs(hr2, hg2);
        std::printf("  Q8_0 %-26s y1_rel=%.3e y2_rel=%.3e\n", tc.name, e1.rel_l2, e2.rel_l2);
        if (e1.rel_l2 > 1e-5 || e2.rel_l2 > 1e-5) {
            std::fprintf(stderr, "FAIL %s: tolerance exceeded\n", tc.name);
            return false;
        }
        ck(hipFree(d_w1), "free w1");
        ck(hipFree(d_w2), "free w2");
        ck(hipFree(d_x), "free x");
        ck(hipFree(d_xq), "free xq");
        ck(hipFree(d_r1), "free r1");
        ck(hipFree(d_r2), "free r2");
        ck(hipFree(d_g1), "free g1");
        ck(hipFree(d_g2), "free g2");
    }

    // Pillar A04: In-place SoA Q8S single, dual (GDN qkv+z), tri-segment (QSA Q+K+V), wide T=12/16, and dequant parity
    {
        struct SoaCase {
            const char* name;
            int n_in;
            int n_out;
            int T;
        };
        const SoaCase scases[] = {
            {"q8s_gdn_out_4096x2048_T1", 4096, 2048, 1},
            {"q8s_gdn_out_4096x2048_T4", 4096, 2048, 4},
            {"q8s_gdn_qkv_2048x8192_T1", 2048, 8192, 1},
            {"q8s_gdn_qkv_2048x8192_T4", 2048, 8192, 4},
            {"q8s_gdn_z_2048x4096_T6", 2048, 4096, 6},
            {"q8s_qsa_kv_2048x512_T8", 2048, 512, 8},
            {"q8s_tail_2048x257_T4", 2048, 257, 4},
            {"q8s_odd_bpr6_192x128_T4", 192, 128, 4},
            {"q8s_wide_2048x512_T12", 2048, 512, 12},
            {"q8s_wide_2048x512_T16", 2048, 512, 16},
        };
        for (const auto& tc : scases) {
            uint32_t seed = 7331u + static_cast<uint32_t>(tc.n_in * 5 + tc.n_out * 11 + tc.T * 19);
            std::vector<uint8_t> h_w;
            fill_q8_0(h_w, tc.n_in, tc.n_out, seed);
            std::vector<float> h_x(static_cast<size_t>(tc.T) * tc.n_in);
            for (float& v : h_x) v = rand_f(seed);

            void *d_w = nullptr, *d_tmp = nullptr, *d_xq = nullptr;
            float *d_x = nullptr, *d_ref = nullptr, *d_got = nullptr;
            uint16_t *d_dq_ref = nullptr, *d_dq_got = nullptr;
            const size_t y_elems = static_cast<size_t>(tc.T) * tc.n_out;
            const size_t w_elems = static_cast<size_t>(tc.n_in) * tc.n_out;
            ck(hipMalloc(&d_w, h_w.size()), "soa malloc w");
            ck(hipMalloc(&d_tmp, h_w.size()), "soa malloc tmp");
            ck(hipMalloc(&d_x, h_x.size() * sizeof(float)), "soa malloc x");
            ck(hipMalloc(&d_xq, slender::kernels::native_q8_1_bytes(tc.n_in, tc.T)), "soa malloc xq");
            ck(hipMalloc(&d_ref, y_elems * sizeof(float)), "soa malloc ref");
            ck(hipMalloc(&d_got, y_elems * sizeof(float)), "soa malloc got");
            ck(hipMemcpy(d_w, h_w.data(), h_w.size(), hipMemcpyHostToDevice), "soa cpy w");
            ck(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice), "soa cpy x");
            slender::kernels::native_quantize_q8_1(d_x, d_xq, tc.n_in, tc.T, st);

            // Reference on AoS before in-place repack
            set_env_var("SLENDER_HIP_NATIVE_GEMV", "0");
            slender::kernels::native_q8_0_mmvq(d_w, d_xq, d_ref, tc.n_in, tc.n_out, tc.T, st);
            const bool check_dq = (tc.n_out <= 512);
            if (check_dq) {
                ck(hipMalloc(&d_dq_ref, w_elems * 2), "dq ref");
                ck(hipMalloc(&d_dq_got, w_elems * 2), "dq got");
                slender::kernels::dequant_f16(8, d_w, 0, tc.n_out, tc.n_in, d_dq_ref, st);
            }
            ck(hipStreamSynchronize(st), "soa ref sync");

            // In-place GPU repack AOS -> SoA Q8S
            set_env_var("SLENDER_HIP_NATIVE_GEMV", "1");
            if (!slender::kernels::native_q8_0_soa_pack_in_place_gpu(d_w, tc.n_in, tc.n_out, d_tmp, h_w.size(), st)) {
                std::fprintf(stderr, "FAIL %s: native_q8_0_soa_pack_in_place_gpu returned false\n", tc.name);
                return false;
            }
            const bool ok = slender::kernels::hip_dense_gemv_q8_0(d_w, d_xq, d_got, tc.n_in, tc.n_out, tc.T, st);
            if (check_dq) {
                slender::kernels::dequant_f16(8, d_w, 0, tc.n_out, tc.n_in, d_dq_got, st);
            }
            ck(hipStreamSynchronize(st), "soa got sync");
            slender::kernels::native_q8_0_packed_unregister(d_w);
            if (!ok) {
                std::fprintf(stderr, "FAIL %s: hip_dense_gemv_q8_0 (SoA) returned false\n", tc.name);
                return false;
            }
            std::vector<float> h_ref(y_elems), h_got(y_elems);
            ck(hipMemcpy(h_ref.data(), d_ref, y_elems * sizeof(float), hipMemcpyDeviceToHost), "soa cpy ref");
            ck(hipMemcpy(h_got.data(), d_got, y_elems * sizeof(float), hipMemcpyDeviceToHost), "soa cpy got");
            const ErrStats e = compare_vecs(h_ref, h_got);
            std::printf("  Q8S  %-26s max_abs=%.3e rel_l2=%.3e\n", tc.name, e.max_abs, e.rel_l2);
            if (e.rel_l2 > 1e-5 || e.max_abs > 1e-3) {
                std::fprintf(stderr, "FAIL %s: SoA Q8S tolerance exceeded\n", tc.name);
                return false;
            }
            if (check_dq) {
                std::vector<uint16_t> hdr(w_elems), hdg(w_elems);
                ck(hipMemcpy(hdr.data(), d_dq_ref, w_elems * 2, hipMemcpyDeviceToHost), "dq cpy ref");
                ck(hipMemcpy(hdg.data(), d_dq_got, w_elems * 2, hipMemcpyDeviceToHost), "dq cpy got");
                if (std::memcmp(hdr.data(), hdg.data(), w_elems * 2) != 0) {
                    std::fprintf(stderr, "FAIL %s: dequant_f16 Q8S != AoS bit-for-bit!\n", tc.name);
                    return false;
                }
                ck(hipFree(d_dq_ref), "f dqr");
                ck(hipFree(d_dq_got), "f dqg");
            }
            ck(hipFree(d_w), "f w"); ck(hipFree(d_tmp), "f tmp");
            ck(hipFree(d_x), "f x"); ck(hipFree(d_xq), "f xq");
            ck(hipFree(d_ref), "f ref"); ck(hipFree(d_got), "f got");
        }

        // Tri-segment fused QSA Q+K+V (8192 + 512 + 512) & dual GDN qkv+z (8192 + 4096) in SoA Q8S
        for (int T : {1, 4, 8}) {
            const int n_in = 2048;
            const int outs[3] = {8192, 512, 512};
            uint32_t seed = 8888u + static_cast<uint32_t>(T * 41);
            std::vector<uint8_t> hw[3];
            void* dw[3] = {};
            float *dref[3] = {}, *dgot[3] = {};
            size_t max_wb = 0;
            for (int s = 0; s < 3; ++s) {
                fill_q8_0(hw[s], n_in, outs[s], seed + static_cast<uint32_t>(s * 77));
                max_wb = (std::max)(max_wb, hw[s].size());
                ck(hipMalloc(&dw[s], hw[s].size()), "tri w");
                ck(hipMemcpy(dw[s], hw[s].data(), hw[s].size(), hipMemcpyHostToDevice), "tri cpy w");
                ck(hipMalloc(&dref[s], static_cast<size_t>(T) * outs[s] * 4), "tri ref");
                ck(hipMalloc(&dgot[s], static_cast<size_t>(T) * outs[s] * 4), "tri got");
            }
            std::vector<float> hx(static_cast<size_t>(T) * n_in);
            for (float& v : hx) v = rand_f(seed);
            float* dx = nullptr;
            void *dxq = nullptr, *dtmp = nullptr;
            ck(hipMalloc(&dx, hx.size() * 4), "tri x");
            ck(hipMalloc(&dxq, slender::kernels::native_q8_1_bytes(n_in, T)), "tri xq");
            ck(hipMalloc(&dtmp, max_wb), "tri tmp");
            ck(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice), "tri cpy x");
            slender::kernels::native_quantize_q8_1(dx, dxq, n_in, T, st);

            set_env_var("SLENDER_HIP_NATIVE_GEMV", "0");
            for (int s = 0; s < 3; ++s) {
                slender::kernels::native_q8_0_mmvq(dw[s], dxq, dref[s], n_in, outs[s], T, st);
            }
            ck(hipStreamSynchronize(st), "tri ref sync");

            set_env_var("SLENDER_HIP_NATIVE_GEMV", "1");
            for (int s = 0; s < 3; ++s) {
                if (!slender::kernels::native_q8_0_soa_pack_in_place_gpu(dw[s], n_in, outs[s], dtmp, max_wb, st)) {
                    std::fprintf(stderr, "FAIL qsa_qkv_T%d: repack seg %d failed\n", T, s);
                    return false;
                }
            }
            const slender::kernels::Q8SegDesc segs[3] = {
                {dw[0], dgot[0], outs[0]},
                {dw[1], dgot[1], outs[1]},
                {dw[2], dgot[2], outs[2]},
            };
            const bool ok = slender::kernels::native_mmvq_q8s_segs(segs, 3, dxq, n_in, T, st);
            ck(hipStreamSynchronize(st), "tri got sync");
            for (int s = 0; s < 3; ++s) slender::kernels::native_q8_0_packed_unregister(dw[s]);
            if (!ok) {
                std::fprintf(stderr, "FAIL qsa_qkv_T%d: native_mmvq_q8s_segs returned false\n", T);
                return false;
            }
            double max_rel = 0.0;
            for (int s = 0; s < 3; ++s) {
                std::vector<float> hr(static_cast<size_t>(T) * outs[s]), hg(static_cast<size_t>(T) * outs[s]);
                ck(hipMemcpy(hr.data(), dref[s], hr.size() * 4, hipMemcpyDeviceToHost), "tri cr");
                ck(hipMemcpy(hg.data(), dgot[s], hg.size() * 4, hipMemcpyDeviceToHost), "tri cg");
                max_rel = (std::max)(max_rel, compare_vecs(hr, hg).rel_l2);
            }
            std::printf("  Q8S  qsa_fused_QKV_T%-10d max_rel_l2=%.3e\n", T, max_rel);
            if (max_rel > 1e-5) {
                std::fprintf(stderr, "FAIL qsa_qkv_T%d: tolerance exceeded\n", T);
                return false;
            }
            for (int s = 0; s < 3; ++s) {
                ck(hipFree(dw[s]), "f"); ck(hipFree(dref[s]), "f"); ck(hipFree(dgot[s]), "f");
            }
            ck(hipFree(dx), "f"); ck(hipFree(dxq), "f"); ck(hipFree(dtmp), "f");
        }
    }
    return true;
}

bool test_bf16_and_f16(hipStream_t st) {
    struct Case {
        const char* name;
        int n_in;
        int n_out;
        int T;
        bool with_aux;
    };
    const Case cases[] = {
        {"ab_2048x32_T1", 2048, 32, 1, false},
        {"ab_2048x32_T4", 2048, 32, 4, false},
        {"router_2048x256_T1", 2048, 256, 1, false},
        {"router_aux_2048x256_T4", 2048, 256, 4, true},
        {"router_aux_2560x512_T4", 2560, 512, 4, true},
        {"qidx_2048x512_T4", 2048, 512, 4, false},
        {"kidx_2048x128_T8", 2048, 128, 8, false},
    };

    for (const auto& tc : cases) {
        uint32_t seed = 9001u + static_cast<uint32_t>(tc.n_out * 17 + tc.T);
        std::vector<float> h_x(static_cast<size_t>(tc.T) * tc.n_in);
        for (float& v : h_x) v = rand_f(seed);
        std::vector<uint16_t> h_w(static_cast<size_t>(tc.n_out) * tc.n_in);
        std::vector<uint16_t> h_w_f16(static_cast<size_t>(tc.n_out) * tc.n_in);
        for (size_t i = 0; i < h_w.size(); ++i) {
            const float v = rand_f(seed);
            h_w[i] = f32_to_bf16(v);
            h_w_f16[i] = f32_to_f16(v);
        }
        std::vector<uint16_t> h_aux(tc.with_aux ? static_cast<size_t>(tc.n_in) : 0u);
        for (uint16_t& v : h_aux) v = f32_to_bf16(rand_f(seed));

        const size_t y_n = static_cast<size_t>(tc.T) * tc.n_out;
        float *d_x = nullptr, *d_ref = nullptr, *d_got = nullptr, *d_aux_ref = nullptr, *d_aux_got = nullptr;
        uint16_t *d_w = nullptr, *d_wf16 = nullptr, *d_aux = nullptr;
        ck(hipMalloc(&d_x, h_x.size() * sizeof(float)), "malloc x");
        ck(hipMalloc(&d_w, h_w.size() * sizeof(uint16_t)), "malloc w");
        ck(hipMalloc(&d_wf16, h_w_f16.size() * sizeof(uint16_t)), "malloc wf16");
        ck(hipMalloc(&d_ref, y_n * sizeof(float)), "malloc ref");
        ck(hipMalloc(&d_got, y_n * sizeof(float)), "malloc got");
        ck(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice), "cpy x");
        ck(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(uint16_t), hipMemcpyHostToDevice), "cpy w");
        ck(hipMemcpy(d_wf16, h_w_f16.data(), h_w_f16.size() * sizeof(uint16_t), hipMemcpyHostToDevice), "cpy wf16");
        if (tc.with_aux) {
            ck(hipMalloc(&d_aux, h_aux.size() * sizeof(uint16_t)), "malloc aux");
            ck(hipMalloc(&d_aux_ref, static_cast<size_t>(tc.T) * sizeof(float)), "malloc aux ref");
            ck(hipMalloc(&d_aux_got, static_cast<size_t>(tc.T) * sizeof(float)), "malloc aux got");
            ck(hipMemcpy(d_aux, h_aux.data(), h_aux.size() * sizeof(uint16_t), hipMemcpyHostToDevice), "cpy aux");
        }

        // BF16 parity vs baseline native_bf16
        set_env_var("SLENDER_HIP_NATIVE_GEMV", "0");
        if (tc.with_aux) {
            slender::kernels::bf16_gemv_fp32_mmvf_multi(d_x, tc.n_in, d_w, d_ref, tc.n_out, tc.n_in, tc.n_out, tc.T, st);
            slender::kernels::bf16_gemv_fp32_mmvf_multi(d_x, tc.n_in, d_aux, d_aux_ref, 1, tc.n_in, 1, tc.T, st);
        } else {
            slender::kernels::bf16_gemv_fp32_mmvf_multi(d_x, tc.n_in, d_w, d_ref, tc.n_out, tc.n_in, tc.n_out, tc.T, st);
        }
        set_env_var("SLENDER_HIP_NATIVE_GEMV", "1");
        const bool ok_bf = slender::kernels::hip_dense_gemv_bf16(
            d_x, tc.n_in, d_w, d_got, tc.n_out, tc.n_in, tc.n_out, tc.T, st,
            tc.with_aux ? d_aux : nullptr, tc.with_aux ? d_aux_got : nullptr, tc.with_aux ? 1 : 0);
        ck(hipStreamSynchronize(st), "sync bf16");
        if (!ok_bf) {
            std::fprintf(stderr, "FAIL %s: hip_dense_gemv_bf16 returned false\n", tc.name);
            return false;
        }
        std::vector<float> h_ref(y_n), h_got(y_n);
        ck(hipMemcpy(h_ref.data(), d_ref, y_n * sizeof(float), hipMemcpyDeviceToHost), "cpy ref");
        ck(hipMemcpy(h_got.data(), d_got, y_n * sizeof(float), hipMemcpyDeviceToHost), "cpy got");
        const ErrStats eb = compare_vecs(h_ref, h_got);
        double aux_rel = 0.0;
        if (tc.with_aux) {
            std::vector<float> har(tc.T), hag(tc.T);
            ck(hipMemcpy(har.data(), d_aux_ref, tc.T * sizeof(float), hipMemcpyDeviceToHost), "cpy ar");
            ck(hipMemcpy(hag.data(), d_aux_got, tc.T * sizeof(float), hipMemcpyDeviceToHost), "cpy ag");
            aux_rel = compare_vecs(har, hag).rel_l2;
        }
        std::printf("  BF16 %-26s max_abs=%.3e rel_l2=%.3e aux_rel=%.3e\n", tc.name, eb.max_abs, eb.rel_l2, aux_rel);
        if (eb.rel_l2 > 1e-5 || aux_rel > 1e-5) {
            std::fprintf(stderr, "FAIL %s: BF16 tolerance exceeded\n", tc.name);
            return false;
        }

        // FP16 parity vs CPU FP64 reference (f16 input rounding)
        if (!tc.with_aux && tc.n_out <= 512) {
            const bool ok_f16 = slender::kernels::hip_dense_gemv_f16(
                d_x, tc.n_in, d_wf16, d_got, tc.n_out, tc.n_in, tc.n_out, tc.T, st);
            ck(hipStreamSynchronize(st), "sync f16");
            if (!ok_f16) {
                std::fprintf(stderr, "FAIL %s: hip_dense_gemv_f16 returned false\n", tc.name);
                return false;
            }
            ck(hipMemcpy(h_got.data(), d_got, y_n * sizeof(float), hipMemcpyDeviceToHost), "cpy f16 got");
            std::vector<float> h_cpu(y_n, 0.0f);
            for (int t = 0; t < tc.T; ++t) {
                for (int o = 0; o < tc.n_out; ++o) {
                    double s = 0.0;
                    for (int k = 0; k < tc.n_in; ++k) {
                        const float xh = f16_to_f32(f32_to_f16(h_x[static_cast<size_t>(t) * tc.n_in + k]));
                        const float wh = f16_to_f32(h_w_f16[static_cast<size_t>(o) * tc.n_in + k]);
                        s += static_cast<double>(xh) * static_cast<double>(wh);
                    }
                    h_cpu[static_cast<size_t>(t) * tc.n_out + o] = static_cast<float>(s);
                }
            }
            const ErrStats ef = compare_vecs(h_cpu, h_got);
            std::printf("  FP16 %-26s max_abs=%.3e rel_l2=%.3e\n", tc.name, ef.max_abs, ef.rel_l2);
            if (ef.rel_l2 > 2e-3) {
                std::fprintf(stderr, "FAIL %s: FP16 tolerance exceeded\n", tc.name);
                return false;
            }
        }

        ck(hipFree(d_x), "free x");
        ck(hipFree(d_w), "free w");
        ck(hipFree(d_wf16), "free wf16");
        ck(hipFree(d_ref), "free ref");
        ck(hipFree(d_got), "free got");
        if (tc.with_aux) {
            ck(hipFree(d_aux), "free aux");
            ck(hipFree(d_aux_ref), "free aux ref");
            ck(hipFree(d_aux_got), "free aux got");
        }
    }
    return true;
}

void bench_shapes(hipStream_t st) {
    std::printf("\n--- Microbenchmark (A/B: generic baseline vs native RDNA HIP GEMV, T=4) ---\n");
    hipEvent_t e0 = nullptr, e1 = nullptr;
    ck(hipEventCreate(&e0), "ev0");
    ck(hipEventCreate(&e1), "ev1");

    auto bench_q8 = [&](const char* label, int n_in, int n_out, int T, int iters) {
        std::vector<uint8_t> h_w;
        fill_q8_0(h_w, n_in, n_out, 777u);
        std::vector<float> h_x(static_cast<size_t>(T) * n_in, 0.25f);
        void *d_w = nullptr, *d_xq = nullptr;
        float *d_x = nullptr, *d_y = nullptr;
        ck(hipMalloc(&d_w, h_w.size()), "bm w");
        ck(hipMalloc(&d_x, h_x.size() * sizeof(float)), "bm x");
        ck(hipMalloc(&d_xq, slender::kernels::native_q8_1_bytes(n_in, T)), "bm xq");
        ck(hipMalloc(&d_y, static_cast<size_t>(T) * n_out * sizeof(float)), "bm y");
        ck(hipMemcpy(d_w, h_w.data(), h_w.size(), hipMemcpyHostToDevice), "bm cpy w");
        ck(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice), "bm cpy x");
        slender::kernels::native_quantize_q8_1(d_x, d_xq, n_in, T, st);
        ck(hipStreamSynchronize(st), "bm sync");

        const double bytes = static_cast<double>(h_w.size());
        set_env_var("SLENDER_HIP_NATIVE_GEMV", "0");
        for (int i = 0; i < 5; ++i) slender::kernels::native_q8_0_mmvq(d_w, d_xq, d_y, n_in, n_out, T, st);
        ck(hipEventRecord(e0, st), "e0");
        for (int i = 0; i < iters; ++i) slender::kernels::native_q8_0_mmvq(d_w, d_xq, d_y, n_in, n_out, T, st);
        ck(hipEventRecord(e1, st), "e1");
        ck(hipEventSynchronize(e1), "es1");
        float base_ms = 0.0f;
        ck(hipEventElapsedTime(&base_ms, e0, e1), "el1");
        base_ms /= static_cast<float>(iters);

        set_env_var("SLENDER_HIP_NATIVE_GEMV", "1");
        for (int i = 0; i < 5; ++i) slender::kernels::hip_dense_gemv_q8_0(d_w, d_xq, d_y, n_in, n_out, T, st);
        ck(hipEventRecord(e0, st), "e0b");
        for (int i = 0; i < iters; ++i) slender::kernels::hip_dense_gemv_q8_0(d_w, d_xq, d_y, n_in, n_out, T, st);
        ck(hipEventRecord(e1, st), "e1b");
        ck(hipEventSynchronize(e1), "es2");
        float hip_ms = 0.0f;
        ck(hipEventElapsedTime(&hip_ms, e0, e1), "el2");
        hip_ms /= static_cast<float>(iters);

        std::printf("  %-24s base=%.3f ms (%5.1f GB/s) | hip=%.3f ms (%5.1f GB/s) | %.2fx\n",
                    label, base_ms, bytes / (base_ms * 1e6), hip_ms, bytes / (hip_ms * 1e6),
                    base_ms / (std::max)(hip_ms, 1e-4f));
        ck(hipFree(d_w), "f"); ck(hipFree(d_x), "f"); ck(hipFree(d_xq), "f"); ck(hipFree(d_y), "f");
    };

    auto bench_bf16 = [&](const char* label, int n_in, int n_out, int T, int iters) {
        std::vector<uint16_t> h_w(static_cast<size_t>(n_out) * n_in, f32_to_bf16(0.125f));
        std::vector<float> h_x(static_cast<size_t>(T) * n_in, 0.25f);
        uint16_t* d_w = nullptr;
        float *d_x = nullptr, *d_y = nullptr;
        ck(hipMalloc(&d_w, h_w.size() * sizeof(uint16_t)), "bm bw");
        ck(hipMalloc(&d_x, h_x.size() * sizeof(float)), "bm bx");
        ck(hipMalloc(&d_y, static_cast<size_t>(T) * n_out * sizeof(float)), "bm by");
        ck(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(uint16_t), hipMemcpyHostToDevice), "bm bcw");
        ck(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice), "bm bcx");
        const double bytes = static_cast<double>(h_w.size() * sizeof(uint16_t));

        set_env_var("SLENDER_HIP_NATIVE_GEMV", "0");
        for (int i = 0; i < 5; ++i) slender::kernels::bf16_gemv_fp32_mmvf_multi(d_x, n_in, d_w, d_y, n_out, n_in, n_out, T, st);
        ck(hipEventRecord(e0, st), "e0");
        for (int i = 0; i < iters; ++i) slender::kernels::bf16_gemv_fp32_mmvf_multi(d_x, n_in, d_w, d_y, n_out, n_in, n_out, T, st);
        ck(hipEventRecord(e1, st), "e1");
        ck(hipEventSynchronize(e1), "es1");
        float base_ms = 0.0f;
        ck(hipEventElapsedTime(&base_ms, e0, e1), "el1");
        base_ms /= static_cast<float>(iters);

        set_env_var("SLENDER_HIP_NATIVE_GEMV", "1");
        for (int i = 0; i < 5; ++i) slender::kernels::hip_dense_gemv_bf16(d_x, n_in, d_w, d_y, n_out, n_in, n_out, T, st);
        ck(hipEventRecord(e0, st), "e0b");
        for (int i = 0; i < iters; ++i) slender::kernels::hip_dense_gemv_bf16(d_x, n_in, d_w, d_y, n_out, n_in, n_out, T, st);
        ck(hipEventRecord(e1, st), "e1b");
        ck(hipEventSynchronize(e1), "es2");
        float hip_ms = 0.0f;
        ck(hipEventElapsedTime(&hip_ms, e0, e1), "el2");
        hip_ms /= static_cast<float>(iters);

        std::printf("  %-24s base=%.3f ms (%5.1f GB/s) | hip=%.3f ms (%5.1f GB/s) | %.2fx\n",
                    label, base_ms, bytes / (base_ms * 1e6), hip_ms, bytes / (hip_ms * 1e6),
                    base_ms / (std::max)(hip_ms, 1e-4f));
        ck(hipFree(d_w), "f"); ck(hipFree(d_x), "f"); ck(hipFree(d_y), "f");
    };

    bench_q8("Q8_0 gdn_qkv 2048x8192", 2048, 8192, 4, 40);
    bench_q8("Q8_0 gdn_out 4096x2048", 4096, 2048, 4, 40);
    bench_q8("Q8_0 sh_down 512x2048", 512, 2048, 4, 80);
    bench_q8("Q8_0 lm_head 2048x248320", 2048, 248320, 4, 5);
    bench_bf16("BF16 router 2048x256", 2048, 256, 4, 100);
    bench_bf16("BF16 ab 2048x32", 2048, 32, 4, 100);
    bench_bf16("BF16 q_idx 2048x512", 2048, 512, 4, 100);

    // Cold-GDDR6 (>96 MiB rotating ring, clock-stabilized) AoS Q8_0 vs SoA Q8S bandwidth A/B!
    std::printf("\n--- Cold-GDDR6 Microbenchmark (AoS Q8_0 vs In-Place SoA Q8S, >96 MiB ring) ---\n");
    auto bench_q8s_cold = [&](const char* label, int n_in, int n_out, int T) {
        const size_t mat_bytes = static_cast<size_t>(n_in / 32) * static_cast<size_t>(n_out) * 34u;
        const int n_ring = (std::max)(6, static_cast<int>((96ull << 20) / mat_bytes + 1));
        std::vector<uint8_t> h_w;
        fill_q8_0(h_w, n_in, n_out, 555u);
        std::vector<float> h_x(static_cast<size_t>(T) * n_in, 0.25f);
        std::vector<void*> dw(n_ring, nullptr);
        void *d_tmp = nullptr, *d_xq = nullptr;
        float *d_x = nullptr, *d_y = nullptr;
        ck(hipMalloc(&d_tmp, mat_bytes), "cold tmp");
        ck(hipMalloc(&d_x, h_x.size() * 4), "cold x");
        ck(hipMalloc(&d_xq, slender::kernels::native_q8_1_bytes(n_in, T)), "cold xq");
        ck(hipMalloc(&d_y, static_cast<size_t>(T) * n_out * 4), "cold y");
        ck(hipMemcpy(d_x, h_x.data(), h_x.size() * 4, hipMemcpyHostToDevice), "cold cx");
        slender::kernels::native_quantize_q8_1(d_x, d_xq, n_in, T, st);
        for (int i = 0; i < n_ring; ++i) {
            ck(hipMalloc(&dw[i], mat_bytes), "cold w");
            ck(hipMemcpy(dw[i], h_w.data(), mat_bytes, hipMemcpyHostToDevice), "cold cw");
        }
        ck(hipStreamSynchronize(st), "cold sync");

        const int warm = n_ring * 8;
        const int iters = n_ring * 12;
        set_env_var("SLENDER_HIP_NATIVE_GEMV", "1");
        for (int i = 0; i < warm; ++i) slender::kernels::hip_dense_gemv_q8_0(dw[i % n_ring], d_xq, d_y, n_in, n_out, T, st);
        ck(hipEventRecord(e0, st), "c e0");
        for (int i = 0; i < iters; ++i) slender::kernels::hip_dense_gemv_q8_0(dw[i % n_ring], d_xq, d_y, n_in, n_out, T, st);
        ck(hipEventRecord(e1, st), "c e1");
        ck(hipEventSynchronize(e1), "c es1");
        float aos_ms = 0.0f;
        ck(hipEventElapsedTime(&aos_ms, e0, e1), "c el1");
        aos_ms /= static_cast<float>(iters);

        for (int i = 0; i < n_ring; ++i) {
            slender::kernels::native_q8_0_soa_pack_in_place_gpu(dw[i], n_in, n_out, d_tmp, mat_bytes, st);
        }
        ck(hipStreamSynchronize(st), "cold pack sync");

        for (int i = 0; i < warm; ++i) slender::kernels::hip_dense_gemv_q8_0(dw[i % n_ring], d_xq, d_y, n_in, n_out, T, st);
        ck(hipEventRecord(e0, st), "c e0b");
        for (int i = 0; i < iters; ++i) slender::kernels::hip_dense_gemv_q8_0(dw[i % n_ring], d_xq, d_y, n_in, n_out, T, st);
        ck(hipEventRecord(e1, st), "c e1b");
        ck(hipEventSynchronize(e1), "c es2");
        float soa_ms = 0.0f;
        ck(hipEventElapsedTime(&soa_ms, e0, e1), "c el2");
        soa_ms /= static_cast<float>(iters);

        const double bytes = static_cast<double>(mat_bytes);
        std::printf("  %-26s AoS=%.3f ms (%5.1f GB/s) | Q8S=%.3f ms (%5.1f GB/s) | %.2fx\n",
                    label, aos_ms, bytes / (aos_ms * 1e6), soa_ms, bytes / (soa_ms * 1e6),
                    aos_ms / (std::max)(soa_ms, 1e-4f));

        for (int i = 0; i < n_ring; ++i) {
            slender::kernels::native_q8_0_packed_unregister(dw[i]);
            ck(hipFree(dw[i]), "cold fw");
        }
        ck(hipFree(d_tmp), "f"); ck(hipFree(d_x), "f"); ck(hipFree(d_xq), "f"); ck(hipFree(d_y), "f");
    };
    bench_q8s_cold("gdn_qkv 2048x8192 T=1", 2048, 8192, 1);
    bench_q8s_cold("gdn_qkv 2048x8192 T=4", 2048, 8192, 4);
    bench_q8s_cold("gdn_qkvz 2048x12288 T=1", 2048, 12288, 1);
    bench_q8s_cold("gdn_out 4096x2048 T=1", 4096, 2048, 1);
    bench_q8s_cold("gdn_out 4096x2048 T=4", 4096, 2048, 4);
    bench_q8s_cold("gdn_z   2048x4096 T=1", 2048, 4096, 1);
    bench_q8s_cold("qsa_kv  2048x512  T=1", 2048, 512, 1);

    ck(hipEventDestroy(e0), "d0");
    ck(hipEventDestroy(e1), "d1");
}

}  // namespace

int main() {
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev <= 0) {
        std::printf("SKIP: no HIP device\n");
        return 77;
    }
    hipDeviceProp_t prop{};
    ck(hipGetDeviceProperties(&prop, 0), "props");
    std::printf("hip_dense_gemv_parity: %s (%s)\n", prop.name, prop.gcnArchName);
    if (!slender::kernels::hip_dense_gemv_enabled()) {
        std::printf("SKIP: hip_dense_gemv_enabled() is false on this device\n");
        return 77;
    }

    hipStream_t st = nullptr;
    ck(hipStreamCreate(&st), "stream");

    if (!test_q8_0(st)) return 1;
    if (!test_bf16_and_f16(st)) return 1;
    bench_shapes(st);

    ck(hipStreamDestroy(st), "destroy stream");
    std::printf("PASS: hip_dense_gemv_parity\n");
    return 0;
}
