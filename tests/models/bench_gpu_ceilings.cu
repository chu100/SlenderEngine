// tests/models/bench_gpu_ceilings.cu - Phase 3A.6 self-contained GPU decode ceiling microbenchmark.
// Measures solo cold-DRAM/HBM2e GB/s (and equivalent ms/tok) across every NemoChonk M=1 decode kernel family:
//   PEAK_READ_BW, LMHEAD_BF16, PAL12_v4, GDP_BF16, MXFP8_sm8_trick, MXFP8_native, MXFP4_Col4_grouped, E4M3_attn_kv_scan.
// Safe to run on both RTX 4070 Ti (sm_89) and A100-SXM4-80GB (sm_80) / G4 Blackwell.
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "models/nemochonk/nc_kernels.hpp"
#include "slender/kernels/code_strips.hpp"
#include "slender/kernels/int_groups.hpp"

using namespace slender::nemochonk;

namespace {

#define CK(expr) do {                                                                 \
    const cudaError_t _e = (expr);                                                    \
    if (_e != cudaSuccess) {                                                          \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        return 1;                                                                     \
    }                                                                                 \
} while (0)

__global__ void k_peak_read(const uint4* __restrict__ src, size_t n, uint32_t* __restrict__ sink) {
    const size_t tid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    uint32_t acc = 0u;
    for (size_t i = tid; i < n; i += stride) {
        uint4 v;
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src + i));
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (tid == 0 && acc == 0xDEADBEEFu) *sink = acc;
}

template <typename Fn>
double bench_ms(Fn&& fn, int warmup, int iters, cudaStream_t s) {
    for (int i = 0; i < warmup; ++i) fn();
    cudaStreamSynchronize(s);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0, s);
    for (int i = 0; i < iters; ++i) fn();
    cudaEventRecord(e1, s);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return (double) ms / (double) iters;
}

void print_row(const char* name, double bytes, double ms, double peak_gbs, const char* note) {
    const double gbs = (bytes / (ms * 1e-3)) / 1e9;
    const double pct = peak_gbs > 0.0 ? (100.0 * gbs / peak_gbs) : 0.0;
    std::printf("%-22s  %9.3f MB   %7.4f ms   %8.2f GB/s  (%5.1f%%)  %s\n",
                name, bytes / 1e6, ms, gbs, pct, note);
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("bench_gpu_ceilings: %s  sm=%d%d  SMs=%d  L2=%.1f MiB  VRAM=%.1f GiB\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                (double) prop.l2CacheSize / (1024.0 * 1024.0),
                (double) prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    std::printf("=========================================================================================\n");

    cudaStream_t s = nullptr;
    CK(cudaStreamCreate(&s));
    std::string err;

    // Verify sm_80 E4M3 trick before benchmarking.
    int e4_tested = 0, e4_mm = 0;
    if (!nc_test_e4m3_sm8_trick(e4_tested, e4_mm, err) || e4_tested != 254 || e4_mm != 0) {
        std::fprintf(stderr, "E4M3 sm8 trick check failed: tested=%d mm=%d err=%s\n", e4_tested, e4_mm, err.c_str());
        return 1;
    }
    std::printf("e4m3x4_to_half2_sm8: %d/254 finite codes EXACT (0 mismatches)\n", e4_tested);

    // Phase 3A.7: toggle state + normal-range E2M1 -> FP16 unpack check.  Every MXFP4/MXFP8 row below is measured
    // twice where both paths exist: forced legacy (mode 0) and forced normal-range FP16 __hfma2 block-dot (mode 1),
    // so both rows are directly comparable on sm_89 even though the sm_80 production default is FP16-only.
    std::printf("SLENDER_NC_SM80_FP16 auto: %s\n",
                nc_sm80_fp16_dot_enabled() ? "FP16 __hfma2 block-dot (sm_80 default / =1 force / =0 legacy)"
                                           : "legacy FP32 / native (sm_89 default; =1 forces FP16 block-dot)");
    {
        int e2_tested = 0, e2_mm = 0;
        if (!nc_test_mxfp4_fp16_unpack(e2_tested, e2_mm, err) || e2_tested != 16 || e2_mm != 0) {
            std::fprintf(stderr, "MXFP4 FP16 unpack check failed: tested=%d mm=%d err=%s\n", e2_tested, e2_mm,
                         err.c_str());
            return 1;
        }
        std::printf("e2m1x2_to_half2_norm: %d/16 E2M1 codes EXACT (%d mismatches)\n", e2_tested, e2_mm);
    }

    // 1. PEAK_READ_BW (256 MiB rotating read buffer -> cold DRAM/HBM)
    const size_t peak_bytes = 256ull * 1024 * 1024;
    void* d_peak = nullptr;
    uint32_t* d_sink = nullptr;
    CK(cudaMalloc(&d_peak, peak_bytes));
    CK(cudaMalloc(&d_sink, sizeof(uint32_t)));
    CK(cudaMemset(d_peak, 0x3C, peak_bytes));
    const int pgrid = prop.multiProcessorCount * 8;
    const double peak_ms = bench_ms([&]() {
        k_peak_read<<<pgrid, 256, 0, s>>>(static_cast<const uint4*>(d_peak), peak_bytes / 16, d_sink);
    }, 3, 15, s);
    const double peak_gbs = ((double) peak_bytes / (peak_ms * 1e-3)) / 1e9;
    print_row("PEAK_READ_BW", (double) peak_bytes, peak_ms, peak_gbs, "uint4 cs read");
    cudaFree(d_peak);
    cudaFree(d_sink);

    // 2. LMHEAD_BF16 [262144 x 3072] (1.611 GB)
    const int lm_in = 3072, lm_out = 262144;
    const size_t lm_bytes = (size_t) lm_in * lm_out * sizeof(uint16_t);
    uint16_t* d_lm = nullptr;
    float* d_x = nullptr;
    float* d_y = nullptr;
    CK(cudaMalloc(&d_lm, lm_bytes));
    CK(cudaMalloc(&d_x, (size_t) 16384 * sizeof(float)));
    CK(cudaMalloc(&d_y, (size_t) lm_out * sizeof(float)));
    CK(cudaMemset(d_lm, 0x3C, lm_bytes));
    CK(cudaMemset(d_x, 0x3C, (size_t) 16384 * sizeof(float)));
    const double lm_ms = bench_ms([&]() {
        nc_linear(d_x, d_lm, lm_in, lm_out, d_y, err, s);
    }, 2, 10, s);
    print_row("LMHEAD_BF16", (double) lm_bytes, lm_ms, peak_gbs, "262144x3072");
    cudaFree(d_lm);

    // 3. GDP_BF16 [9216 x 3072] rotating bank (4 copies = 226 MB cold)
    const int g_in = 3072, g_out = 9216;
    const size_t g_mat_bytes = (size_t) g_in * g_out * sizeof(uint16_t);
    const int g_copies = 4;
    std::vector<uint16_t*> d_g(g_copies, nullptr);
    for (int i = 0; i < g_copies; ++i) {
        CK(cudaMalloc(&d_g[i], g_mat_bytes));
        CK(cudaMemset(d_g[i], 0x3C, g_mat_bytes));
    }
    int gi = 0;
    const double g_ms = bench_ms([&]() {
        nc_linear(d_x, d_g[gi & 3], g_in, g_out, d_y, err, s);
        ++gi;
    }, 4, 24, s);
    print_row("GDP_BF16", (double) g_mat_bytes, g_ms, peak_gbs, "9216x3072 rot4");
    for (int i = 0; i < g_copies; ++i) cudaFree(d_g[i]);

    // 4. PAL12_v4 [9216 x 3072] rotating bank (6 copies = ~255 MB cold)
    {
        std::vector<uint16_t> h_bf16((size_t) g_in * g_out, 0x3C00u);
        for (size_t i = 0; i < h_bf16.size(); ++i) h_bf16[i] = (uint16_t) (0x3C00u + (i & 0x7Fu));
        NcPal12Host hp;
        if (!nc_pal12_pack(h_bf16.data(), g_in, g_out, hp, err)) {
            std::fprintf(stderr, "pal12 pack failed: %s\n", err.c_str());
            return 1;
        }
        const int p_copies = 6;
        std::vector<NcPal12Dev> dp(p_copies);
        const size_t p_bytes = hp.sm.size() + hp.e4.size() + sizeof(hp.pal32) +
                               hp.esc_off.size() * sizeof(uint32_t) +
                               hp.esc_col.size() * sizeof(uint32_t) + hp.esc_exp.size();
        for (int i = 0; i < p_copies; ++i) {
            dp[i].in = g_in;
            dp[i].out = g_out;
            CK(cudaMalloc(&dp[i].sm, hp.sm.size()));
            CK(cudaMemcpy(dp[i].sm, hp.sm.data(), hp.sm.size(), cudaMemcpyHostToDevice));
            CK(cudaMalloc(&dp[i].e4, hp.e4.size()));
            CK(cudaMemcpy(dp[i].e4, hp.e4.data(), hp.e4.size(), cudaMemcpyHostToDevice));
            CK(cudaMalloc(&dp[i].pal32, sizeof(hp.pal32)));
            CK(cudaMemcpy(dp[i].pal32, hp.pal32, sizeof(hp.pal32), cudaMemcpyHostToDevice));
            CK(cudaMalloc(&dp[i].esc_off, hp.esc_off.size() * sizeof(uint32_t)));
            CK(cudaMemcpy(dp[i].esc_off, hp.esc_off.data(), hp.esc_off.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            if (!hp.esc_col.empty()) {
                CK(cudaMalloc(&dp[i].esc_col, hp.esc_col.size() * sizeof(uint32_t)));
                CK(cudaMemcpy(dp[i].esc_col, hp.esc_col.data(), hp.esc_col.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
                CK(cudaMalloc(&dp[i].esc_exp, hp.esc_exp.size()));
                CK(cudaMemcpy(dp[i].esc_exp, hp.esc_exp.data(), hp.esc_exp.size(), cudaMemcpyHostToDevice));
            }
        }
        int pi = 0;
        const double p_ms = bench_ms([&]() {
            nc_linear_pal12(d_x, dp[pi % p_copies], d_y, err, s);
            ++pi;
        }, 6, 36, s);
        char note[64];
        std::snprintf(note, sizeof(note), "eq_bf16 %.1f GB/s", ((double) g_mat_bytes / (p_ms * 1e-3)) / 1e9);
        print_row("PAL12_v4", (double) p_bytes, p_ms, peak_gbs, note);
        for (int i = 0; i < p_copies; ++i) {
            cudaFree(dp[i].sm);
            cudaFree(dp[i].e4);
            cudaFree(dp[i].pal32);
            cudaFree(dp[i].esc_off);
            if (dp[i].esc_col) cudaFree(dp[i].esc_col);
            if (dp[i].esc_exp) cudaFree(dp[i].esc_exp);
        }
    }

    // 5. MXFP8_native vs MXFP8_sm8_trick [4096 x 3072] rotating bank (16 copies = 207 MB cold)
    {
        const int m_in = 3072, m_out = 4096;
        const size_t wq_b = (size_t) m_in * m_out;
        const size_t ws_b = wq_b / 32;
        const int copies = 16;
        std::vector<uint8_t*> d_wq(copies), d_ws(copies);
        uint8_t* d_xq = nullptr;
        uint8_t* d_xs = nullptr;
        CK(cudaMalloc(&d_xq, m_in));
        CK(cudaMalloc(&d_xs, m_in / 32));
        CK(cudaMemset(d_xq, 0x38, m_in));
        CK(cudaMemset(d_xs, 127, m_in / 32));
        for (int i = 0; i < copies; ++i) {
            CK(cudaMalloc(&d_wq[i], wq_b));
            CK(cudaMalloc(&d_ws[i], ws_b));
            CK(cudaMemset(d_wq[i], 0x38, wq_b));
            CK(cudaMemset(d_ws[i], 127, ws_b));
        }
        // Phase 3A.7: measure the legacy path and the normal-range FP16 __hfma2 block-dot path back to back.
        nc_sm80_fp16_dot_set(0);
        int mi = 0;
        const double ms_nat = bench_ms([&]() {
            nc_linear_mxfp8(d_xq, d_xs, d_wq[mi & 15], d_ws[mi & 15], m_in, m_out, d_y, err, s);
            ++mi;
        }, 8, 48, s);
        nc_sm80_fp16_dot_set(1);
        mi = 0;
        const double ms_tr = bench_ms([&]() {
            nc_linear_mxfp8_sm8_trick(d_xq, d_xs, d_wq[mi & 15], d_ws[mi & 15], m_in, m_out, d_y, err, s);
            ++mi;
        }, 8, 48, s);
        nc_sm80_fp16_dot_set(-1);  // back to env/arch auto
        print_row("MXFP8_native", (double) (wq_b + ws_b), ms_nat, peak_gbs, "4096x3072 rot16 legacy");
        print_row("MXFP8_sm8_trick", (double) (wq_b + ws_b), ms_tr, peak_gbs, "4096x3072 rot16 FP16 hfma2 dot");
        for (int i = 0; i < copies; ++i) { cudaFree(d_wq[i]); cudaFree(d_ws[i]); }
        cudaFree(d_xq);
        cudaFree(d_xs);
    }

    // 6. MXFP4_Col4_grouped (95B expert shape: 768 x 3072 w1 + 3072 x 768 w2, 280 experts = 935 MB/tok)
    {
        const int lh = 768, eh = 3072, top_k = 10;
        std::vector<uint8_t> w1_codes((size_t) eh * lh / 2, 0x22);
        std::vector<uint8_t> w1_sc((size_t) eh * lh / 32, 127);
        std::vector<uint8_t> w2_codes((size_t) lh * eh / 2, 0x22);
        std::vector<uint8_t> w2_sc((size_t) lh * eh / 32, 127);
        slender::kernels::IntGroups d1, d2;
        slender::kernels::StripLayout l1, l2;
        std::vector<uint8_t> buf1, buf2;
        if (!nc_mxfp4_pack_codestrips(w1_codes.data(), w1_sc.data(), eh, lh, d1, l1, buf1, err) ||
            !nc_mxfp4_pack_codestrips(w2_codes.data(), w2_sc.data(), lh, eh, d2, l2, buf2, err)) {
            std::fprintf(stderr, "codestrips pack failed: %s\n", err.c_str());
            return 1;
        }
        const size_t rec_b = buf1.size() + buf2.size();
        const int n_exp = 80;  // ~267 MiB cold rotating bank
        uint8_t* d_bank = nullptr;
        CK(cudaMalloc(&d_bank, rec_b * (size_t) n_exp));
        for (int i = 0; i < n_exp; ++i) {
            CK(cudaMemcpy(d_bank + (size_t) i * rec_b, buf1.data(), buf1.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_bank + (size_t) i * rec_b + buf1.size(), buf2.data(), buf2.size(), cudaMemcpyHostToDevice));
        }
        int32_t* d_ids = nullptr;
        float* d_wts = nullptr;
        float* d_eact = nullptr;
        float* d_eout = nullptr;
        int32_t* d_done = nullptr;
        float* d_rsum = nullptr;
        CK(cudaMalloc(&d_ids, top_k * sizeof(int32_t)));
        CK(cudaMalloc(&d_wts, top_k * sizeof(float)));
        CK(cudaMalloc(&d_eact, (size_t) top_k * eh * sizeof(float)));
        CK(cudaMalloc(&d_eout, (size_t) top_k * lh * sizeof(float)));
        CK(cudaMalloc(&d_done, (size_t) l2.strips * sizeof(int32_t)));
        CK(cudaMalloc(&d_rsum, (size_t) lh * sizeof(float)));
        std::vector<int32_t> h_ids(top_k);
        std::vector<float> h_wts(top_k, 0.1f);
        for (int k = 0; k < top_k; ++k) h_ids[k] = k;
        CK(cudaMemcpy(d_ids, h_ids.data(), top_k * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_wts, h_wts.data(), top_k * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemset(d_done, 0, (size_t) l2.strips * sizeof(int32_t)));
        // Phase 3A.7: legacy FP32 path vs normal-range FP16 __hfma2 block-dot path, back to back on the same bank.
        int mb = 0;
        auto run_moe = [&]() {
            nc_moe_grouped_m1_indexed(d_bank, (int64_t) rec_b, (mb & 7), top_k,
                                      d_ids, d_wts, top_k, lh, eh,
                                      l1.low_codes_off, l1.scales_off, l1.chunks, l1.groups, l1.strips,
                                      (int64_t) buf1.size(), l2.low_codes_off, l2.scales_off, l2.chunks, l2.groups, l2.strips,
                                      d_x, d_eact, d_eout, d_done, d_rsum, err, s);
            ++mb;
        };
        nc_sm80_fp16_dot_set(0);
        const double moe_ms = bench_ms(run_moe, 4, 24, s);
        nc_sm80_fp16_dot_set(1);
        mb = 0;
        const double moe_ms_fp16 = bench_ms(run_moe, 4, 24, s);
        nc_sm80_fp16_dot_set(-1);  // back to env/arch auto
        char note[64];
        std::snprintf(note, sizeof(note), "28L=%.3f ms/tok legacy FP32", moe_ms * 28.0);
        print_row("MXFP4_Col4_grouped", (double) rec_b * top_k, moe_ms, peak_gbs, note);
        std::snprintf(note, sizeof(note), "28L=%.3f ms/tok FP16 block-dot", moe_ms_fp16 * 28.0);
        print_row("MXFP4_Col4_fp16", (double) rec_b * top_k, moe_ms_fp16, peak_gbs, note);
        cudaFree(d_bank);
        cudaFree(d_ids);
        cudaFree(d_wts);
        cudaFree(d_eact);
        cudaFree(d_eout);
        cudaFree(d_done);
        cudaFree(d_rsum);
    }

    // 7. E4M3_attn_kv_scan (32K KV, 2048 selected, MQA 16x256, 1 layer)
    {
        const int ctx = 32768, sel = 2048, nh = 16, hd = 256, kvb = 32;
        const int nblk = hd / kvb;
        // Phase 3A.7: same active-key split formula as forward_body (sel == active keys here):
        // clamp(ceil(sel/32), 1, 64) -> 64 splits at 2048 selected, on any SM count.
        const int sp_k = nc_m1_sp_split_k(sel);
        uint8_t* d_kc = nullptr;
        uint8_t* d_vc = nullptr;
        float* d_ks = nullptr;
        float* d_vs = nullptr;
        int32_t* d_sel = nullptr;
        float* d_q = nullptr;
        float* d_out = nullptr;
        float* d_sp = nullptr;
        CK(cudaMalloc(&d_kc, (size_t) ctx * hd));
        CK(cudaMalloc(&d_vc, (size_t) ctx * hd));
        CK(cudaMalloc(&d_ks, (size_t) ctx * nblk * sizeof(float)));
        CK(cudaMalloc(&d_vs, (size_t) ctx * nblk * sizeof(float)));
        CK(cudaMalloc(&d_sel, (size_t) sel * sizeof(int32_t)));
        CK(cudaMalloc(&d_q, (size_t) nh * hd * sizeof(float)));
        CK(cudaMalloc(&d_out, (size_t) nh * hd * sizeof(float)));
        CK(cudaMalloc(&d_sp, (size_t) nh * sp_k * 260 * sizeof(float)));
        CK(cudaMemset(d_kc, 0x38, (size_t) ctx * hd));
        CK(cudaMemset(d_vc, 0x38, (size_t) ctx * hd));
        std::vector<float> h_sc((size_t) ctx * nblk, 1.0f);
        CK(cudaMemcpy(d_ks, h_sc.data(), h_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_vs, h_sc.data(), h_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
        std::vector<int32_t> h_sel(sel);
        for (int i = 0; i < sel; ++i) h_sel[i] = (i * 15) % ctx;
        CK(cudaMemcpy(d_sel, h_sel.data(), sel * sizeof(int32_t), cudaMemcpyHostToDevice));
        const double kv_bytes = (double) sel * hd * 2.0 + (double) sel * nblk * 2.0 * sizeof(float);
        const double sp_ms = bench_ms([&]() {
            nc_sparse_attn(d_q, d_kc, d_ks, d_vc, d_vs, d_sel, sel, nh, hd, kvb, 0.0625f, d_out, err, s, d_sp, sp_k);
        }, 5, 40, s);
        char note[64];
        // Real NemoChonk-95B pattern has 8 sparse-attention blocks (8x '*'); keep 11L for comparison with
        // the Phase 3A.6 baseline note.
        std::snprintf(note, sizeof(note), "split_k=%d 8L=%.3f ms (11L=%.3f)", sp_k, sp_ms * 8.0, sp_ms * 11.0);
        print_row("E4M3_attn_kv_scan", kv_bytes, sp_ms, peak_gbs, note);
        cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_ks); cudaFree(d_vs);
        cudaFree(d_sel); cudaFree(d_q); cudaFree(d_out); cudaFree(d_sp);
    }

    cudaFree(d_x);
    cudaFree(d_y);
    cudaStreamDestroy(s);
    return 0;
}
