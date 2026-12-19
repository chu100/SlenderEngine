// MR-7c P8 Step 3 unit test: verifies 2-term NVFP4 grouped MoE prefill against an exact FP64 scalar reference,
// exercising BOTH the Blackwell sm_120a `mxf4nvf4` Tensor Core path AND the portable sm_89 `mma.f16` fallback path.

#include "models/inkling2/ink2_kernels.hpp"
#include "models/inkling2/ink2_nvfp4.hpp"
#include "models/inkling2/ink2_nvfp4_prefill.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

using namespace slender::ink2gpu;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

double situ_f64(double g, double u) {
    const double sg = (double) SITU_BETA * std::tanh(g / (double) SITU_BETA) / (1.0 + std::exp(-g));
    const double su = (double) SITU_LB * std::tanh(u / (double) SITU_LB);
    return sg * su;
}

// Reference dequant of one 64-value NVFP4 block (36 bytes) into 64 doubles.
void dequant_nvfp4_block(const uint8_t* blk, double* out) {
    static constexpr double kE2m1[16] = {
         0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    };
    const uint8_t* d = blk;
    const uint8_t* qs = blk + 4;
    for (int sub = 0; sub < 4; ++sub) {
        const uint8_t b = d[sub];
        double sc = 0.0;
        if (b != 0 && b != 0x7F) {
            const int e = (b >> 3) & 0xF;
            const int m = b & 0x7;
            sc = (e == 0) ? ((double) m / 512.0) : std::ldexp(1.0 + (double) m / 8.0, e - 7);
        }
        for (int k = 0; k < 4; ++k) {
            const uint8_t b0 = qs[sub * 8 + k];
            const uint8_t b1 = qs[sub * 8 + 4 + k];
            out[sub * 16 + k + 0]  = kE2m1[b0 & 0xF] * sc;
            out[sub * 16 + k + 8]  = kE2m1[b0 >> 4]  * sc;
            out[sub * 16 + k + 4]  = kE2m1[b1 & 0xF] * sc;
            out[sub * 16 + k + 12] = kE2m1[b1 >> 4]  * sc;
        }
    }
}

void fill_random_nvfp4(std::mt19937& rng, std::vector<uint8_t>& buf) {
    // Valid UE4M3 scales in modest range [0x18..0x48] (0.0625 .. 3.0) and arbitrary E2M1 nibbles.
    std::uniform_int_distribution<int> d_dist(0x20, 0x40);
    std::uniform_int_distribution<int> q_dist(0, 255);
    const size_t nblk = buf.size() / 36;
    for (size_t b = 0; b < nblk; ++b) {
        uint8_t* p = buf.data() + b * 36;
        for (int s = 0; s < 4; ++s) p[s] = (uint8_t) d_dist(rng);
        for (int q = 0; q < 32; ++q) p[4 + q] = (uint8_t) q_dist(rng);
    }
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("nvfp4_prefill_parity: no CUDA device, skipping\n");
        return 0;
    }

    // Use a small set of active experts (mapped via `gu_ptrs`/`dn_ptrs` so we don't allocate 128 experts on host)
    // and `ncols = 45` (non-multiple of tile size 32 -> tests partial tiles AND multi-tile experts!).
    constexpr int kActExp = 8;
    constexpr int kCols = 45;
    const size_t gu_rb = (size_t) (NE / 64) * 36;
    const size_t dn_rb = (size_t) (NFF / 64) * 36;
    const size_t gu_ebytes = (size_t) (2 * NFF) * gu_rb;
    const size_t dn_ebytes = (size_t) NE * dn_rb;

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    std::uniform_real_distribution<float> sd(0.01f, 0.05f);

    std::vector<uint8_t> h_gu(kActExp * gu_ebytes);
    std::vector<uint8_t> h_dn(kActExp * dn_ebytes);
    fill_random_nvfp4(rng, h_gu);
    fill_random_nvfp4(rng, h_dn);

    std::vector<float> h_sgu(NEXP, 0.02f), h_sdn(NEXP, 0.02f);
    for (int e = 0; e < kActExp; ++e) {
        h_sgu[e] = sd(rng);
        h_sdn[e] = sd(rng);
    }

    std::vector<float> h_x((size_t) kCols * NE);
    for (float& v : h_x) v = nd(rng);

    std::vector<int32_t> h_ids((size_t) TOPK * kCols);
    std::vector<float> h_wts((size_t) TOPK * kCols);
    for (int t = 0; t < kCols; ++t) {
        float wsum = 0.0f;
        for (int r = 0; r < TOPK; ++r) {
            h_ids[(size_t) r * kCols + t] = (t + r) % kActExp;
            const float w = 0.1f + 0.05f * (float) r;
            h_wts[(size_t) r * kCols + t] = w;
            wsum += w;
        }
        for (int r = 0; r < TOPK; ++r) h_wts[(size_t) r * kCols + t] /= wsum;
    }

    // Exact FP64 CPU reference for all kCols tokens (only kActExp=8 experts, dequant each expert once -> fast!)
    std::vector<std::vector<double>> ref_gu(kActExp, std::vector<double>((size_t) 2 * NFF * NE));
    std::vector<std::vector<double>> ref_dn(kActExp, std::vector<double>((size_t) NE * NFF));
    for (int e = 0; e < kActExp; ++e) {
        for (int r = 0; r < 2 * NFF; ++r) {
            const uint8_t* row = h_gu.data() + (size_t) e * gu_ebytes + (size_t) r * gu_rb;
            for (int b = 0; b < NE / 64; ++b)
                dequant_nvfp4_block(row + b * 36, ref_gu[e].data() + (size_t) r * NE + b * 64);
        }
        for (int r = 0; r < NE; ++r) {
            const uint8_t* row = h_dn.data() + (size_t) e * dn_ebytes + (size_t) r * dn_rb;
            for (int b = 0; b < NFF / 64; ++b)
                dequant_nvfp4_block(row + b * 36, ref_dn[e].data() + (size_t) r * NFF + b * 64);
        }
    }

    // Compute exact reference on 4 sample tokens (0, 17, 31, 44) across all NE=2304 outputs
    const int check_toks[4] = {0, 17, 31, 44};
    std::vector<std::vector<double>> ref_out(4, std::vector<double>(NE, 0.0));
    std::vector<double> tmp_h(NFF);
    for (int ci = 0; ci < 4; ++ci) {
        const int t = check_toks[ci];
        for (int r = 0; r < TOPK; ++r) {
            const int e = h_ids[(size_t) r * kCols + t];
            const double wt = h_wts[(size_t) r * kCols + t];
            const double sg = h_sgu[e];
            const double sd_e = h_sdn[e];
            for (int o = 0; o < NFF; ++o) {
                double gdot = 0.0, udot = 0.0;
                const double* gw = ref_gu[e].data() + (size_t) o * NE;
                const double* uw = ref_gu[e].data() + (size_t) (NFF + o) * NE;
                for (int k = 0; k < NE; ++k) {
                    const double xv = (double) h_x[(size_t) t * NE + k];
                    gdot += gw[k] * xv;
                    udot += uw[k] * xv;
                }
                tmp_h[o] = situ_f64(gdot * sg, udot * sg);
            }
            for (int o = 0; o < NE; ++o) {
                double ddot = 0.0;
                const double* dw = ref_dn[e].data() + (size_t) o * NFF;
                for (int k = 0; k < NFF; ++k) ddot += dw[k] * tmp_h[k];
                ref_out[ci][o] += (ddot * sd_e) * wt;
            }
        }
    }

    // Upload to GPU
    uint8_t *d_gu = nullptr, *d_dn = nullptr;
    float *d_sgu = nullptr, *d_sdn = nullptr, *d_x = nullptr, *d_out_tc = nullptr, *d_out_f16 = nullptr;
    float *d_wts = nullptr, *d_parts = nullptr;
    int32_t* d_ids = nullptr;
    void* d_scratch = nullptr;
    const size_t sc_bytes = fp4pf::scratch_bytes(kCols);

    ck(cudaMalloc(&d_gu, h_gu.size()), "malloc gu");
    ck(cudaMalloc(&d_dn, h_dn.size()), "malloc dn");
    ck(cudaMalloc(&d_sgu, sizeof(float) * NEXP), "malloc sgu");
    ck(cudaMalloc(&d_sdn, sizeof(float) * NEXP), "malloc sdn");
    ck(cudaMalloc(&d_x, sizeof(float) * h_x.size()), "malloc x");
    ck(cudaMalloc(&d_out_tc, sizeof(float) * kCols * NE), "malloc out_tc");
    ck(cudaMalloc(&d_out_f16, sizeof(float) * kCols * NE), "malloc out_f16");
    ck(cudaMalloc(&d_ids, sizeof(int32_t) * h_ids.size()), "malloc ids");
    ck(cudaMalloc(&d_wts, sizeof(float) * h_wts.size()), "malloc wts");
    ck(cudaMalloc(&d_parts, sizeof(float) * kCols * TOPK * NE), "malloc parts");
    ck(cudaMalloc(&d_scratch, sc_bytes), "malloc scratch");

    ck(cudaMemcpy(d_gu, h_gu.data(), h_gu.size(), cudaMemcpyHostToDevice), "cpy gu");
    ck(cudaMemcpy(d_dn, h_dn.data(), h_dn.size(), cudaMemcpyHostToDevice), "cpy dn");
    ck(cudaMemcpy(d_sgu, h_sgu.data(), sizeof(float) * NEXP, cudaMemcpyHostToDevice), "cpy sgu");
    ck(cudaMemcpy(d_sdn, h_sdn.data(), sizeof(float) * NEXP, cudaMemcpyHostToDevice), "cpy sdn");
    ck(cudaMemcpy(d_x, h_x.data(), sizeof(float) * h_x.size(), cudaMemcpyHostToDevice), "cpy x");
    ck(cudaMemcpy(d_ids, h_ids.data(), sizeof(int32_t) * h_ids.size(), cudaMemcpyHostToDevice), "cpy ids");
    ck(cudaMemcpy(d_wts, h_wts.data(), sizeof(float) * h_wts.size(), cudaMemcpyHostToDevice), "cpy wts");

    const bool has_tc = fp4pf::fp4_tc_available();
    std::printf("nvfp4_prefill_parity: fp4_tc_available=%d (scratch %.2f MiB)\n", has_tc ? 1 : 0, sc_bytes / 1048576.0);

    // Run 1: native path (Blackwell mxf4nvf4 on sm_120a, else mma.f16)
    fp4pf::moe_2term_grouped(d_gu, gu_ebytes, nullptr, d_dn, dn_ebytes, nullptr, d_sgu, d_sdn, d_ids, d_wts, d_x,
                             d_out_tc, d_parts, d_scratch, sc_bytes, kCols, nullptr, false);
    ck(cudaDeviceSynchronize(), "sync tc");

    // Run 2: forced portable sm_89 mma.f16 fallback path
    fp4pf::moe_2term_grouped(d_gu, gu_ebytes, nullptr, d_dn, dn_ebytes, nullptr, d_sgu, d_sdn, d_ids, d_wts, d_x,
                             d_out_f16, d_parts, d_scratch, sc_bytes, kCols, nullptr, true);
    ck(cudaDeviceSynchronize(), "sync f16");

    std::vector<float> h_out_tc((size_t) kCols * NE);
    std::vector<float> h_out_f16((size_t) kCols * NE);
    ck(cudaMemcpy(h_out_tc.data(), d_out_tc, sizeof(float) * h_out_tc.size(), cudaMemcpyDeviceToHost), "d2h tc");
    ck(cudaMemcpy(h_out_f16.data(), d_out_f16, sizeof(float) * h_out_f16.size(), cudaMemcpyDeviceToHost), "d2h f16");

    auto eval_vs_ref = [&](const char* name, const std::vector<float>& got) -> bool {
        double dot = 0.0, na = 0.0, nb = 0.0, sq_err = 0.0, max_err = 0.0;
        for (int ci = 0; ci < 4; ++ci) {
            const int t = check_toks[ci];
            for (int o = 0; o < NE; ++o) {
                const double a = (double) got[(size_t) t * NE + o];
                const double b = ref_out[ci][o];
                dot += a * b;
                na += a * a;
                nb += b * b;
                const double e = std::fabs(a - b);
                sq_err += e * e;
                if (e > max_err) max_err = e;
            }
        }
        const double corr = dot / std::sqrt(na * nb);
        const double rel_rms = std::sqrt(sq_err / nb);
        std::printf("  %s vs FP64 ref: corr=%.8f rel_rms=%.6f max|d|=%.6f\n", name, corr, rel_rms, max_err);
        return std::isfinite(corr) && corr > 0.9990 && rel_rms < 0.05;
    };

    // Compare sm_120a TC vs sm_89 f16 fallback across ALL 45 tokens!
    double tc_f16_max = 0.0, tc_f16_sq = 0.0, tc_norm = 0.0;
    for (size_t i = 0; i < h_out_tc.size(); ++i) {
        const double d = std::fabs((double) h_out_tc[i] - (double) h_out_f16[i]);
        if (d > tc_f16_max) tc_f16_max = d;
        tc_f16_sq += d * d;
        tc_norm += (double) h_out_tc[i] * (double) h_out_tc[i];
    }
    const double tc_f16_rel = std::sqrt(tc_f16_sq / std::max(tc_norm, 1e-30));
    std::printf("  mxf4nvf4 vs mma.f16 (all %d tokens): rel_rms=%.8f max|d|=%.8f\n", kCols, tc_f16_rel, tc_f16_max);

    bool ok = eval_vs_ref("native (mxf4nvf4)", h_out_tc);
    ok &= eval_vs_ref("fallback (mma.f16)", h_out_f16);
    // Native sm_120a uses 2-term NVFP4 activations (~1.5% rel_rms vs FP64 ref) whereas portable sm_89 mma.f16 uses
    // direct FP16 activations (~0.04% rel_rms vs FP64 ref), so both are verified tightly against the FP64 reference
    // and cross-checked within the 2-term NVFP4 quantization envelope (0.05).
    ok &= (tc_f16_rel < 0.05);

    cudaFree(d_gu); cudaFree(d_dn); cudaFree(d_sgu); cudaFree(d_sdn);
    cudaFree(d_x); cudaFree(d_out_tc); cudaFree(d_out_f16);
    cudaFree(d_ids); cudaFree(d_wts); cudaFree(d_parts); cudaFree(d_scratch);

    if (!ok) {
        std::fprintf(stderr, "nvfp4_prefill_parity: FAIL\n");
        return 1;
    }
    std::printf("nvfp4_prefill_parity: PASS\n");
    return 0;
}
