// tests/hip/hc_q8_hip_parity.cpp - Standalone GPU parity & micro-benchmark for native HIP
// wave32 Q8_0 Hyper-Connections read (coalesced Q8_0 + sdot4/sudot4 + DPP + zero-atomic q8_1)
// vs fused_gr.cu launch_q8 baseline across Qwen4 (2048/256) and Flash-Next (2560/320).

#include "slender/kernels/fused_gr.hpp"
#include "slender/kernels/hip_hc_q8.hpp"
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

#define CHECK_HIP(call)                                                                                              \
    do {                                                                                                             \
        const hipError_t err = (call);                                                                               \
        if (err != hipSuccess) {                                                                                     \
            std::fprintf(stderr, "%s failed: %s\n", #call, hipGetErrorString(err));                                  \
            return 2;                                                                                                \
        }                                                                                                            \
    } while (0)

namespace {

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val);
#else
    setenv(name, val, 1);
#endif
}

constexpr int kHC = 4;

uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

float rand_sym(uint32_t& rng, float scale) {
    return (static_cast<float>(xorshift32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * scale;
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

void fill_q8_0(std::vector<uint8_t>& buf, int n_blocks, float scale, uint32_t& rng) {
    buf.resize(static_cast<size_t>(n_blocks) * 34u);
    for (int b = 0; b < n_blocks; ++b) {
        uint8_t* p = buf.data() + static_cast<size_t>(b) * 34u;
        const float d = scale * (0.5f + static_cast<float>(xorshift32(rng) & 0xFFu) / 255.0f);
        const __half h = __float2half_rn(d);
        uint16_t hb = 0;
        std::memcpy(&hb, &h, 2);
        p[0] = static_cast<uint8_t>(hb & 0xFFu);
        p[1] = static_cast<uint8_t>(hb >> 8);
        for (int i = 0; i < 32; ++i) {
            p[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(xorshift32(rng) % 255u) - 127));
        }
    }
}

double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        num += d * d;
        den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return std::sqrt(num / (std::max)(den, 1e-12));
}

int run_case(int N, int LR, int T, bool apply, hipStream_t stream) {
    const int D = N * kHC;
    uint32_t rng = 0x55AA1234u ^ static_cast<uint32_t>(N * 11 + LR * 7 + T * 31 + (apply ? 1 : 0));

    std::vector<float> hR(static_cast<size_t>(T) * D);
    std::vector<float> hBo(static_cast<size_t>(T) * N);
    std::vector<float> hInjPrev(static_cast<size_t>(T) * kHC);
    std::vector<float> hNorm(D);
    std::vector<uint16_t> hWinj(static_cast<size_t>(kHC) * D);
    for (auto& x : hR) x = rand_sym(rng, 1.5f);
    for (auto& x : hBo) x = rand_sym(rng, 0.5f);
    for (auto& x : hInjPrev) x = rand_sym(rng, 2.0f);
    for (auto& x : hNorm) x = 1.0f + rand_sym(rng, 0.15f);
    for (auto& x : hWinj) x = f32_to_bf16(rand_sym(rng, 0.03f));

    std::vector<uint8_t> hQ8Down, hQ8Up;
    fill_q8_0(hQ8Down, (D / 32) * LR, 0.0005f, rng);
    fill_q8_0(hQ8Up, (LR / 32) * D, 0.002f, rng);

    float *dR = nullptr, *dBo = nullptr, *dInjPrev = nullptr, *dNorm = nullptr, *dScratch = nullptr;
    uint16_t* dWinj = nullptr;
    uint8_t *dQ8Down = nullptr, *dQ8Up = nullptr;
    unsigned* dQ8Cnt = nullptr;

    struct OutBufs {
        float *Rout = nullptr, *lo = nullptr, *rs = nullptr, *inj = nullptr, *mixed = nullptr;
        uint8_t* q8_mixed = nullptr;
    } ref{}, hip{};

    const size_t q8_mixed_bytes = static_cast<size_t>(T) * (N / 32) * 36u;
    CHECK_HIP(hipMalloc(&dR, hR.size() * 4));
    CHECK_HIP(hipMalloc(&dBo, hBo.size() * 4));
    CHECK_HIP(hipMalloc(&dInjPrev, hInjPrev.size() * 4));
    CHECK_HIP(hipMalloc(&dNorm, hNorm.size() * 4));
    CHECK_HIP(hipMalloc(&dWinj, hWinj.size() * 2));
    CHECK_HIP(hipMalloc(&dQ8Down, hQ8Down.size()));
    CHECK_HIP(hipMalloc(&dQ8Up, hQ8Up.size()));
    CHECK_HIP(hipMalloc(&dScratch, static_cast<size_t>(T) * D * 4));
    CHECK_HIP(hipMalloc(&dQ8Cnt, static_cast<size_t>(N / 32) * sizeof(unsigned)));

    auto alloc_out = [&](OutBufs& o) -> hipError_t {
        hipError_t e;
        if ((e = hipMalloc(&o.Rout, static_cast<size_t>(T) * D * 4)) != hipSuccess) return e;
        if ((e = hipMalloc(&o.lo, static_cast<size_t>(T) * LR * 4)) != hipSuccess) return e;
        if ((e = hipMalloc(&o.rs, static_cast<size_t>(T) * kHC * 4)) != hipSuccess) return e;
        if ((e = hipMalloc(&o.inj, static_cast<size_t>(T) * kHC * 4)) != hipSuccess) return e;
        if ((e = hipMalloc(&o.mixed, static_cast<size_t>(T) * N * 4)) != hipSuccess) return e;
        if ((e = hipMalloc(&o.q8_mixed, q8_mixed_bytes)) != hipSuccess) return e;
        return hipSuccess;
    };
    CHECK_HIP(alloc_out(ref));
    CHECK_HIP(alloc_out(hip));

    CHECK_HIP(hipMemcpy(dR, hR.data(), hR.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dBo, hBo.data(), hBo.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dInjPrev, hInjPrev.data(), hInjPrev.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dNorm, hNorm.data(), hNorm.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dWinj, hWinj.data(), hWinj.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dQ8Down, hQ8Down.data(), hQ8Down.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dQ8Up, hQ8Up.data(), hQ8Up.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemset(dQ8Cnt, 0, static_cast<size_t>(N / 32) * sizeof(unsigned)));

    auto make_args = [&](OutBufs& o) {
        std::vector<slender::kernels::FusedGrArgs> a(T);
        for (int k = 0; k < T; ++k) {
            a[k].R = dR + static_cast<size_t>(k) * D;
            a[k].R_out = o.Rout + static_cast<size_t>(k) * D;
            a[k].apply = apply;
            a[k].bo_prev = dBo + static_cast<size_t>(k) * N;
            a[k].inj_prev = dInjPrev + static_cast<size_t>(k) * kHC;
            a[k].w_norm = dNorm;
            a[k].w_inject = dWinj;
            a[k].q8_down = dQ8Down;
            a[k].q8_up = dQ8Up;
            a[k].eps = 1e-6f;
            a[k].lo = o.lo + static_cast<size_t>(k) * LR;
            a[k].rs = o.rs + static_cast<size_t>(k) * kHC;
            a[k].inject_out = o.inj + static_cast<size_t>(k) * kHC;
            a[k].mixed = o.mixed + static_cast<size_t>(k) * N;
            a[k].q8_mixed = o.q8_mixed + static_cast<size_t>(k) * (N / 32) * 36u;
            a[k].q8_cnt = (k == 0) ? dQ8Cnt : nullptr;
            a[k].n_embd = N;
            a[k].hc_lr = LR;
        }
        return a;
    };

    auto a_ref = make_args(ref);
    auto a_hip = make_args(hip);

    // 1. Run baseline fused_gr.cu launch_q8 (with SLENDER_HIP_NATIVE_HC=0)
    set_env_var("SLENDER_HIP_NATIVE_HC", "0");
    const bool ref_q8 = slender::kernels::fused_gr_read_multi(a_ref.data(), T, dScratch, stream);
    CHECK_HIP(hipStreamSynchronize(stream));

    // 2. Run native HIP Q8_0 HC kernel (with SLENDER_HIP_NATIVE_HC=1)
    set_env_var("SLENDER_HIP_NATIVE_HC", "1");
    const bool hip_q8 = slender::kernels::fused_gr_read_multi(a_hip.data(), T, dScratch, stream);
    CHECK_HIP(hipStreamSynchronize(stream));

    if (!hip_q8) {
        std::fprintf(stderr, "FAIL: native HIP HC did not write fused q8_mixed!\n");
        return 1;
    }

    auto dl = [&](const float* p, size_t n) {
        std::vector<float> v(n);
        (void) hipMemcpy(v.data(), p, n * 4, hipMemcpyDeviceToHost);
        return v;
    };
    const auto r_rs = dl(ref.rs, static_cast<size_t>(T) * kHC);
    const auto h_rs = dl(hip.rs, static_cast<size_t>(T) * kHC);
    const auto r_inj = dl(ref.inj, static_cast<size_t>(T) * kHC);
    const auto h_inj = dl(hip.inj, static_cast<size_t>(T) * kHC);
    const auto r_mix = dl(ref.mixed, static_cast<size_t>(T) * N);
    const auto h_mix = dl(hip.mixed, static_cast<size_t>(T) * N);
    const auto r_R = dl(ref.Rout, static_cast<size_t>(T) * D);
    const auto h_R = dl(hip.Rout, static_cast<size_t>(T) * D);

    const double err_rs = rel_l2(h_rs, r_rs);
    const double err_inj = rel_l2(h_inj, r_inj);
    const double err_mix = rel_l2(h_mix, r_mix);
    const double err_R = apply ? rel_l2(h_R, r_R) : 0.0;

    // Dequantize q8_mixed and verify it matches mixed
    std::vector<uint8_t> hq8(q8_mixed_bytes);
    CHECK_HIP(hipMemcpy(hq8.data(), hip.q8_mixed, q8_mixed_bytes, hipMemcpyDeviceToHost));
    std::vector<float> q8_deq(static_cast<size_t>(T) * N);
    for (int k = 0; k < T; ++k) {
        for (int b = 0; b < N / 32; ++b) {
            const uint8_t* bp = hq8.data() + (static_cast<size_t>(k) * (N / 32) + b) * 36u;
            uint16_t d_bits = 0;
            std::memcpy(&d_bits, bp, 2);
            const __half dh = *reinterpret_cast<const __half*>(&d_bits);
            const float d = __half2float(dh);
            const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 4);
            for (int i = 0; i < 32; ++i) {
                q8_deq[static_cast<size_t>(k) * N + b * 32 + i] = d * static_cast<float>(qs[i]);
            }
        }
    }
    const double err_q8 = rel_l2(q8_deq, h_mix);

    // Benchmark 80 HC reads (1 full 40-layer verify window!) with GPU clock warmup
    for (int w = 0; w < 8; ++w) {
        slender::kernels::fused_gr_read_multi(a_hip.data(), T, dScratch, stream);
    }
    CHECK_HIP(hipStreamSynchronize(stream));
    hipEvent_t e0, e1;
    CHECK_HIP(hipEventCreate(&e0));
    CHECK_HIP(hipEventCreate(&e1));
    constexpr int kReads = 80;

    set_env_var("SLENDER_HIP_NATIVE_HC", "0");
    CHECK_HIP(hipEventRecord(e0, stream));
    for (int i = 0; i < kReads; ++i) {
        slender::kernels::fused_gr_read_multi(a_ref.data(), T, dScratch, stream);
    }
    CHECK_HIP(hipEventRecord(e1, stream));
    CHECK_HIP(hipEventSynchronize(e1));
    float base_ms = 0.0f;
    CHECK_HIP(hipEventElapsedTime(&base_ms, e0, e1));

    set_env_var("SLENDER_HIP_NATIVE_HC", "1");
    set_env_var("SLENDER_HIP_HC_V2", "0");
    CHECK_HIP(hipEventRecord(e0, stream));
    for (int i = 0; i < kReads; ++i) {
        slender::kernels::fused_gr_read_multi(a_hip.data(), T, dScratch, stream);
    }
    CHECK_HIP(hipEventRecord(e1, stream));
    CHECK_HIP(hipEventSynchronize(e1));
    float aos_ms = 0.0f;
    CHECK_HIP(hipEventElapsedTime(&aos_ms, e0, e1));

    // Pillar A04: Repack HC weights in-place to SoA Q8S and verify hc_q8_hip v2 (<1e-5 exact FP32 parity!)
    const size_t tmp_bytes = (std::max)(hQ8Down.size(), hQ8Up.size());
    void* dTmp = nullptr;
    CHECK_HIP(hipMalloc(&dTmp, tmp_bytes));
    if (!slender::kernels::native_q8_0_soa_pack_in_place_gpu(dQ8Down, D, LR, dTmp, tmp_bytes, stream) ||
        !slender::kernels::native_q8_0_soa_pack_in_place_gpu(dQ8Up, LR, D, dTmp, tmp_bytes, stream)) {
        std::fprintf(stderr, "FAIL: HC Q8S in-place repack failed!\n");
        return 1;
    }
    CHECK_HIP(hipStreamSynchronize(stream));
    CHECK_HIP(hipFree(dTmp));

    set_env_var("SLENDER_HIP_NATIVE_HC", "1");
    set_env_var("SLENDER_HIP_HC_V2", "1");
    CHECK_HIP(hipMemset(dQ8Cnt, 0, static_cast<size_t>(N / 32) * sizeof(unsigned)));
    const bool v2_q8 = slender::kernels::fused_gr_read_multi(a_hip.data(), T, dScratch, stream);
    CHECK_HIP(hipStreamSynchronize(stream));
    if (!v2_q8) {
        std::fprintf(stderr, "FAIL: hc_q8_hip v2 did not write fused q8_mixed!\n");
        return 1;
    }
    const auto v2_rs = dl(hip.rs, static_cast<size_t>(T) * kHC);
    const auto v2_inj = dl(hip.inj, static_cast<size_t>(T) * kHC);
    const auto v2_mix = dl(hip.mixed, static_cast<size_t>(T) * N);
    const auto v2_R = dl(hip.Rout, static_cast<size_t>(T) * D);
    const double v2_err_rs = rel_l2(v2_rs, r_rs);
    const double v2_err_inj = rel_l2(v2_inj, r_inj);
    const double v2_err_mix = rel_l2(v2_mix, r_mix);
    const double v2_err_R = apply ? rel_l2(v2_R, r_R) : 0.0;

    CHECK_HIP(hipMemcpy(hq8.data(), hip.q8_mixed, q8_mixed_bytes, hipMemcpyDeviceToHost));
    for (int k = 0; k < T; ++k) {
        for (int b = 0; b < N / 32; ++b) {
            const uint8_t* bp = hq8.data() + (static_cast<size_t>(k) * (N / 32) + b) * 36u;
            uint16_t d_bits = 0;
            std::memcpy(&d_bits, bp, 2);
            const __half dh = *reinterpret_cast<const __half*>(&d_bits);
            const float d = __half2float(dh);
            const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 4);
            for (int i = 0; i < 32; ++i) {
                q8_deq[static_cast<size_t>(k) * N + b * 32 + i] = d * static_cast<float>(qs[i]);
            }
        }
    }
    const double v2_err_q8 = rel_l2(q8_deq, v2_mix);

    for (int w = 0; w < 8; ++w) {
        slender::kernels::fused_gr_read_multi(a_hip.data(), T, dScratch, stream);
    }
    CHECK_HIP(hipEventRecord(e0, stream));
    for (int i = 0; i < kReads; ++i) {
        slender::kernels::fused_gr_read_multi(a_hip.data(), T, dScratch, stream);
    }
    CHECK_HIP(hipEventRecord(e1, stream));
    CHECK_HIP(hipEventSynchronize(e1));
    float v2_ms = 0.0f;
    CHECK_HIP(hipEventElapsedTime(&v2_ms, e0, e1));

    slender::kernels::native_q8_0_packed_unregister(dQ8Down);
    slender::kernels::native_q8_0_packed_unregister(dQ8Up);

    const double bytes_80 = static_cast<double>(kReads) * static_cast<double>(hQ8Down.size() + hQ8Up.size());
    const double base_gbps = bytes_80 / (base_ms * 1e6);
    const double aos_gbps = bytes_80 / (aos_ms * 1e6);
    const double v2_gbps = bytes_80 / (v2_ms * 1e6);

    std::printf(
        "HC Q8  %4d/%3d T=%d apply=%d AoS: mix=%.2e | v2(Q8S): rs=%.1e inj=%.1e R=%.1e mix=%.2e q8=%.2e | "
        "80x: base %.2f ms (%.0f) vs aos %.2f ms (%.0f) vs v2 %.2f ms (%.0f GB/s) -> %.2fx vs base / %.2fx vs aos\n",
        N, LR, T, apply ? 1 : 0, err_mix, v2_err_rs, v2_err_inj, v2_err_R, v2_err_mix, v2_err_q8,
        base_ms, base_gbps, aos_ms, aos_gbps, v2_ms, v2_gbps,
        base_ms / (std::max)(v2_ms, 1e-4f), aos_ms / (std::max)(v2_ms, 1e-4f));

    auto free_out = [](OutBufs& o) {
        (void) hipFree(o.Rout); (void) hipFree(o.lo); (void) hipFree(o.rs);
        (void) hipFree(o.inj); (void) hipFree(o.mixed); (void) hipFree(o.q8_mixed);
    };
    free_out(ref);
    free_out(hip);
    CHECK_HIP(hipEventDestroy(e0));
    CHECK_HIP(hipEventDestroy(e1));
    CHECK_HIP(hipFree(dR));
    CHECK_HIP(hipFree(dBo));
    CHECK_HIP(hipFree(dInjPrev));
    CHECK_HIP(hipFree(dNorm));
    CHECK_HIP(hipFree(dWinj));
    CHECK_HIP(hipFree(dQ8Down));
    CHECK_HIP(hipFree(dQ8Up));
    CHECK_HIP(hipFree(dScratch));
    CHECK_HIP(hipFree(dQ8Cnt));

    if (err_rs > 1e-5 || err_inj > 1e-5 || err_R > 1e-6 || err_mix > 5e-3 || err_q8 > 1e-2 ||
        v2_err_rs > 1e-5 || v2_err_inj > 1e-5 || v2_err_R > 1e-6 || v2_err_mix > 1e-5 || v2_err_q8 > 1e-2) {
        std::fprintf(stderr, "FAIL: HC Q8 / v2 error exceeded threshold! (v2_err_mix=%.3e)\n", v2_err_mix);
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
    if (!slender::kernels::hip_hc_q8_enabled()) {
        std::fprintf(stderr, "hip_hc_q8_enabled() is false on this device, skipping\n");
        return 77;
    }

    hipStream_t stream = nullptr;
    CHECK_HIP(hipStreamCreate(&stream));

    const int geoms[][2] = {{2048, 256}, {2560, 320}};
    const int ts[] = {1, 2, 4, 6};
    for (const auto& g : geoms) {
        for (int T : ts) {
            for (bool apply : {false, true}) {
                const int rc = run_case(g[0], g[1], T, apply, stream);
                if (rc != 0) {
                    (void) hipStreamDestroy(stream);
                    return rc;
                }
            }
        }
    }

    CHECK_HIP(hipStreamDestroy(stream));
    std::printf("HIP Q8_0 Hyper-Connections parity OK!\n");
    return 0;
}
