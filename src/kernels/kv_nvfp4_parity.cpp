// src/kernels/kv_nvfp4_parity.cpp - End-to-end parity test for native `--kv nvfp4` (Phase 1).
// Validates CPU reference vs GPU for:
//   1. kv_append_nvfp4_step / _steps / batch (+ host + stage) / verify kv_append_nvfp4_batch (bitwise, incl. edge cases)
//   2. kv_gather_nvfp4_step (bitwise FP16)
//   3. kv_stream_resolve (streamed NVFP4 pool with misses + CLOCK eviction)
//   4. qsa_decode_attn_step / _batch / _slots / _batch_rows (G=8 Qwen4 & G=12 Flash-Next vs FP64 ref)
//   5. qsa_decode_attn_batch_shared (speculative chain vs qsa_decode_attn_batch & FP64 ref)
//   6. qsa_prompt_attn_batch (ungated) & qsa_prompt_attn_batch_gated (fused sigmoid gate -> FP16)
//   7. conversation_snapshot save / restore / copy (resident & streamed NVFP4, idx_fp16 off & on)

#include "slender/core/conversation_snapshot.hpp"
#include "slender/core/layer.hpp"
#include "slender/kernels/f16_bits.hpp"
#include "slender/kernels/kv_nvfp4.hpp"
#include "slender/kernels/kv_stream.hpp"
#include "slender/kernels/qsa.hpp"
#include "slender/kernels/qsa_decode_attn.hpp"
#include "slender/kernels/qsa_prompt_attn.hpp"
#include "slender/kernels/qsa_prompt_attn_nvfp4.hpp"
#include "slender/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = slender::kernels;
namespace c = slender::core;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "cudaMalloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "cudaMemset");
    return p;
}

template <typename T>
T* halloc_mapped(size_t n, void** raw_out) {
    void* raw = nullptr;
    ck(cudaHostAlloc(&raw, n * sizeof(T) + 64, cudaHostAllocMapped), "cudaHostAlloc");
    std::memset(raw, 0, n * sizeof(T) + 64);
    void* dev = nullptr;
    ck(cudaHostGetDevicePointer(&dev, raw, 0), "cudaHostGetDevicePointer");
    *raw_out = raw;
    return static_cast<T*>(dev);
}

// Independent CPU reference for quantizing one 256-dim head row into Nvfp4KvRow.
void quantize_nvfp4_row_host(const float* x, k::Nvfp4KvRow& row) {
    for (int b = 0; b < 16; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const float a = std::fabs(x[b * 16 + j]);
            if (a > amax) amax = a;
        }
        const uint8_t sb = k::nvfp4_f32_to_ue4m3_sw(amax * (1.0f / 6.0f));
        row.d[b] = sb;
        const float sc = k::nvfp4_ue4m3_to_f32(sb);
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        for (int pair = 0; pair < 8; ++pair) {
            const uint32_t lo = k::nvfp4_f32_to_e2m1_scalar(x[b * 16 + 2 * pair] * inv);
            const uint32_t hi = k::nvfp4_f32_to_e2m1_scalar(x[b * 16 + 2 * pair + 1] * inv);
            row.qs[b * 8 + pair] = (uint8_t) (lo | (hi << 4));
        }
    }
}

void dequant_nvfp4_row_host(const k::Nvfp4KvRow& row, float* out) {
    for (int b = 0; b < 16; ++b) {
        const float sc = 0.5f * k::nvfp4_ue4m3_to_f32(row.d[b]);
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = row.qs[b * 8 + (j >> 1)];
            const uint32_t nib = (j & 1) ? (uint32_t) (byte >> 4) : (uint32_t) (byte & 0x0Fu);
            out[b * 16 + j] = (float) k::nvfp4_e2m1_x2_i8(nib) * sc;
        }
    }
}

// Exact FP64 CPU attention reference for one query over selected cells in an NVFP4 pool.
void cpu_attn_ref(const float* q, const std::vector<k::Nvfp4KvRow>& k_rows, const std::vector<k::Nvfp4KvRow>& v_rows,
                  const std::vector<int32_t>& page_table, const int32_t* ids, int width, const k::QsaShapes& s,
                  float* out) {
    const int H = (int) s.n_head, HKV = (int) s.n_head_kv, D = (int) s.head_dim, P = (int) s.page_size;
    const int G = H / HKV;
    const double scale = 1.0 / std::sqrt((double) D);
    std::vector<float> kd(D), vd(D);
    std::vector<double> scores((size_t) width);
    for (int kvh = 0; kvh < HKV; ++kvh) {
        for (int hl = 0; hl < G; ++hl) {
            const int h = kvh * G + hl;
            double m = -1e300;
            for (int c = 0; c < width; ++c) {
                const int cell = ids[c];
                const int page = page_table[(size_t) (cell / P)];
                const size_t row = (size_t) ((page * HKV + kvh) * P + (cell % P));
                dequant_nvfp4_row_host(k_rows[row], kd.data());
                double dot = 0.0;
                for (int d = 0; d < D; ++d) dot += (double) q[(size_t) h * D + d] * (double) kd[d];
                scores[(size_t) c] = dot * scale;
                if (scores[(size_t) c] > m) m = scores[(size_t) c];
            }
            double l = 0.0;
            std::vector<double> acc((size_t) D, 0.0);
            for (int c = 0; c < width; ++c) {
                const double w = std::exp(scores[(size_t) c] - m);
                l += w;
                const int cell = ids[c];
                const int page = page_table[(size_t) (cell / P)];
                const size_t row = (size_t) ((page * HKV + kvh) * P + (cell % P));
                dequant_nvfp4_row_host(v_rows[row], vd.data());
                for (int d = 0; d < D; ++d) acc[(size_t) d] += w * (double) vd[d];
            }
            for (int d = 0; d < D; ++d) out[(size_t) h * D + d] = (float) (l > 0.0 ? acc[(size_t) d] / l : 0.0);
        }
    }
}

// The NVFP4 prompt-attention kernels this build can run on the card, and how the test picks one.
struct PathSpec { int id; const char* name; int min_cc; };
#if defined(SLENDER_USE_HIP) || defined(SLENDER_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__)
// hip_qsa_prompt_attn_nvfp4_launch reads SLENDER_QSA_NVFP4_WMMA on every call: empty = the WMMA kernel on gfx11 / gfx12
// (the wheel elsewhere), 0 = the wheel kernel everywhere.
const PathSpec kPromptPaths[] = {{1, "wheel", 0}, {0, "auto", 0}};
int prompt_cc() { return 0; }
void set_prompt_path(int id) {
#if defined(_WIN32)
    _putenv_s("SLENDER_QSA_NVFP4_WMMA", id == 1 ? "0" : "");
#else
    setenv("SLENDER_QSA_NVFP4_WMMA", id == 1 ? "0" : "", 1);
#endif
}
#else
const PathSpec kPromptPaths[] = {
    {1, "fp4", 120},
    {3, "fp8", 89},
    {2, "imma", 80},
    {0, "auto", 80},
};
int prompt_cc() {
    int dev_id = 0;
    cudaDeviceProp prop{};
    ck(cudaGetDevice(&dev_id), "cudaGetDevice");
    ck(cudaGetDeviceProperties(&prop, dev_id), "cudaGetDeviceProperties");
    return prop.major * 10 + prop.minor;
}
void set_prompt_path(int id) { k::qsa_prompt_attn_nvfp4_set_path(id); }
#endif

void run_attn_suite(const k::QsaShapes& s, const char* label, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int H = (int) s.n_head, HKV = (int) s.n_head_kv, D = (int) s.head_dim, P = (int) s.page_size;
    const int n_cells = 160;
    const int n_pages = (n_cells + P - 1) / P;
    const size_t n_rows = (size_t) n_pages * HKV * P;
    const size_t pool_bytes = n_rows * sizeof(k::Nvfp4KvRow);

    std::vector<int32_t> h_pt((size_t) n_pages);
    for (int i = 0; i < n_pages; ++i) h_pt[(size_t) i] = n_pages - 1 - i;  // reversed page map

    std::vector<float> h_K((size_t) n_cells * HKV * D), h_V((size_t) n_cells * HKV * D);
    for (size_t i = 0; i < h_K.size(); ++i) {
        h_K[i] = nd(rng) * 1.5f;
        h_V[i] = nd(rng) * 1.2f;
    }

    uint8_t* d_k = dalloc<uint8_t>(pool_bytes);
    uint8_t* d_v = dalloc<uint8_t>(pool_bytes);
    int32_t* d_pt = dalloc<int32_t>(n_pages);
    float* d_K = dalloc<float>(h_K.size());
    float* d_V = dalloc<float>(h_V.size());
    ck(cudaMemcpy(d_pt, h_pt.data(), (size_t) n_pages * 4, cudaMemcpyHostToDevice), "pt h2d");
    ck(cudaMemcpy(d_K, h_K.data(), h_K.size() * 4, cudaMemcpyHostToDevice), "K h2d");
    ck(cudaMemcpy(d_V, h_V.data(), h_V.size() * 4, cudaMemcpyHostToDevice), "V h2d");

    k::kv_append_nvfp4(d_k, d_v, d_pt, 0, n_cells, d_K, d_V, s, nullptr);
    ck(cudaDeviceSynchronize(), "kv_append_nvfp4");

    std::vector<k::Nvfp4KvRow> ref_k(n_rows), ref_v(n_rows);
    ck(cudaMemcpy(ref_k.data(), d_k, pool_bytes, cudaMemcpyDeviceToHost), "k d2h");
    ck(cudaMemcpy(ref_v.data(), d_v, pool_bytes, cudaMemcpyDeviceToHost), "v d2h");

    // 4 queries: contiguous chain pos0 = 120..123 so shared-KV also exercises both short/long shapes!
    const int nq = 4;
    const int cap = 128;
    std::vector<float> h_q((size_t) nq * H * D), h_qf((size_t) nq * H * 2 * D);
    for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = nd(rng);
    for (int qi = 0; qi < nq; ++qi) {
        for (int h = 0; h < H; ++h) {
            for (int d = 0; d < D; ++d) {
                h_qf[((size_t) qi * H + h) * 2 * D + d] = h_q[((size_t) qi * H + h) * D + d];
                h_qf[((size_t) qi * H + h) * 2 * D + D + d] = nd(rng);
            }
        }
    }

    // Build exact qsa_share_selection_tail shape: pos0 = 120, w0 = 100 (long-context regime: n_kv > w),
    // sink = 64, drop = qi, append tail pos0 + 1 .. pos0 + qi.
    const int pos0 = 120;
    const int w0 = 100;
    std::vector<int32_t> h_ids((size_t) nq * cap, 0);
    std::vector<int32_t> h_steps((size_t) nq * k::kStepCount, 0);
    // Row 0: 0..63 (sink), then 64, 66, 68, ... up to 120 (total 100 ascending ids <= 120)
    std::vector<int32_t> base_ids;
    for (int i = 0; i < 64; ++i) base_ids.push_back(i);
    for (int i = 0; i < w0 - 64; ++i) base_ids.push_back(64 + i + (i >= 16 ? 20 : 0));
    for (int qi = 0; qi < nq; ++qi) {
        int32_t* st = &h_steps[(size_t) qi * k::kStepCount];
        st[k::kStepPos] = pos0 + qi;
        st[k::kStepNKv] = pos0 + qi + 1;
        st[k::kStepNBid] = (pos0 + qi + 1) / P;
        st[k::kStepWidth] = w0;
        int32_t* dst = &h_ids[(size_t) qi * cap];
        int out_i = 0;
        for (int j = 0; j < 64; ++j) dst[out_i++] = base_ids[(size_t) j];
        for (int j = 64 + qi; j < w0; ++j) dst[out_i++] = base_ids[(size_t) j];
        for (int t = 1; t <= qi; ++t) dst[out_i++] = pos0 + t;
    }

    float* d_q = dalloc<float>(h_q.size());
    float* d_qf = dalloc<float>(h_qf.size());
    int32_t* d_ids = dalloc<int32_t>(h_ids.size());
    int32_t* d_steps = dalloc<int32_t>(h_steps.size());
    const uint64_t scr_stride = k::qsa_decode_attn_scratch_floats(cap, s);
    float* d_scr = dalloc<float>(scr_stride * nq);
    float* d_out = dalloc<float>((size_t) nq * H * D);
    uint16_t* d_o16 = dalloc<uint16_t>((size_t) nq * H * D);
    ck(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice), "q h2d");
    ck(cudaMemcpy(d_qf, h_qf.data(), h_qf.size() * 4, cudaMemcpyHostToDevice), "qf h2d");
    ck(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice), "ids h2d");
    ck(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice), "steps h2d");

    k::QsaAttnPools pools{};
    pools.k_nvfp4 = d_k;
    pools.v_nvfp4 = d_v;
    pools.page_table = d_pt;

    // CPU reference
    std::vector<float> ref_out((size_t) nq * H * D);
    for (int qi = 0; qi < nq; ++qi)
        cpu_attn_ref(&h_q[(size_t) qi * H * D], ref_k, ref_v, h_pt, &h_ids[(size_t) qi * cap], w0, s,
                     &ref_out[(size_t) qi * H * D]);

    auto max_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
        float mx = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) mx = (std::max)(mx, std::fabs(a[i] - b[i]));
        return mx;
    };

    // 4a. qsa_decode_attn_step (query 0)
    std::vector<float> got_step((size_t) H * D);
    k::qsa_decode_attn_step(d_q, pools, d_ids, d_steps, cap, s, d_scr, d_out, nullptr);
    ck(cudaDeviceSynchronize(), "qsa_decode_attn_step");
    ck(cudaMemcpy(got_step.data(), d_out, got_step.size() * 4, cudaMemcpyDeviceToHost), "step d2h");
    float d_step = 0.0f;
    for (size_t i = 0; i < got_step.size(); ++i) d_step = (std::max)(d_step, std::fabs(got_step[i] - ref_out[i]));
    if (d_step > 1e-4f) {
        std::fprintf(stderr, "FAIL [%s]: qsa_decode_attn_step max_diff=%g\n", label, d_step);
        ++g_fail;
    }

    // 4b. qsa_decode_attn_batch (4 queries)
    std::vector<float> got_batch((size_t) nq * H * D);
    ck(cudaMemset(d_out, 0, got_batch.size() * 4), "zero out");
    k::qsa_decode_attn_batch(d_q, pools, d_ids, d_steps, cap, s, d_scr, d_out, nq, nullptr);
    ck(cudaDeviceSynchronize(), "qsa_decode_attn_batch");
    ck(cudaMemcpy(got_batch.data(), d_out, got_batch.size() * 4, cudaMemcpyDeviceToHost), "batch d2h");
    const float d_batch = max_diff(got_batch, ref_out);
    if (d_batch > 1e-4f) {
        std::fprintf(stderr, "FAIL [%s]: qsa_decode_attn_batch max_diff=%g\n", label, d_batch);
        ++g_fail;
    }

    // 4c. qsa_decode_attn_batch_rows (4 queries)
    std::vector<float> got_rows((size_t) nq * H * D);
    k::QsaAttnPoolsRows rows{};
    rows.n = nq;
    for (int qi = 0; qi < nq; ++qi) rows.p[qi] = pools;
    ck(cudaMemset(d_out, 0, got_rows.size() * 4), "zero out");
    k::qsa_decode_attn_batch_rows(d_q, rows, d_ids, d_steps, cap, s, d_scr, d_out, nq, nullptr);
    ck(cudaDeviceSynchronize(), "qsa_decode_attn_batch_rows");
    ck(cudaMemcpy(got_rows.data(), d_out, got_rows.size() * 4, cudaMemcpyDeviceToHost), "rows d2h");
    const float d_rows = max_diff(got_rows, ref_out);
    if (d_rows > 1e-4f) {
        std::fprintf(stderr, "FAIL [%s]: qsa_decode_attn_batch_rows max_diff=%g\n", label, d_rows);
        ++g_fail;
    }

    // 5. qsa_decode_attn_batch_shared
    std::vector<float> got_shared((size_t) nq * H * D);
    ck(cudaMemset(d_out, 0, got_shared.size() * 4), "zero out");
    const bool sh_ok = k::qsa_decode_attn_batch_shared(d_q, pools, d_ids, d_steps, cap, s, d_scr, scr_stride, d_out,
                                                       nq, nullptr);
    ck(cudaDeviceSynchronize(), "qsa_decode_attn_batch_shared");
    float d_shared = 0.0f;
    if (sh_ok) {
        ck(cudaMemcpy(got_shared.data(), d_out, got_shared.size() * 4, cudaMemcpyDeviceToHost), "shared d2h");
        d_shared = max_diff(got_shared, ref_out);
        if (d_shared > 1e-4f) {
            std::fprintf(stderr, "FAIL [%s]: qsa_decode_attn_batch_shared max_diff=%g\n", label, d_shared);
            ++g_fail;
        }
    } else {
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
        std::fprintf(stderr, "FAIL [%s]: qsa_decode_attn_batch_shared returned false on CUDA\n", label);
        ++g_fail;
#endif
    }

    // 6. qsa_prompt_attn_batch (ungated) & qsa_prompt_attn_batch_gated across the fast paths (CUDA sm_80+, HIP wave32).
    // HIP has had its own kernels since 2026-12-11; this test still expected it to refuse, so nothing checked them.
    float d_pa = 0.0f, d_pag = 0.0f;
#if defined(SLENDER_HIP_GFX906)
    {
        const bool pa_ok = k::qsa_prompt_attn_batch(d_q, pools, d_ids, d_steps, cap, s, d_out, nq, nullptr);
        const bool pag_ok = k::qsa_prompt_attn_batch_gated(d_q, pools, d_ids, d_steps, cap, s, d_qf, d_o16,
                                                           (int64_t) H * D, nq, nullptr);
        if (pa_ok || pag_ok) {
            std::fprintf(stderr, "FAIL [%s]: expected prompt_attn_batch(_gated) to refuse NVFP4 on gfx906\n", label);
            ++g_fail;
        }
    }
#else
    const int cc = prompt_cc();
    for (const auto& ps : kPromptPaths) {
        if (cc < ps.min_cc) continue;
        set_prompt_path(ps.id);
        // Test nq=4 (exercises 8q union kernel on G=8, 1q on G=12) AND nq=1 (exercises 1q kernel on G=8 too)
        const int test_nqs[2] = {nq, 1};
        for (int ti = 0; ti < 2; ++ti) {
            const int cur_nq = test_nqs[ti];
            std::vector<float> got_pa((size_t) cur_nq * H * D);
            ck(cudaMemset(d_out, 0, got_pa.size() * 4), "zero out");
            const bool pa_ok = k::qsa_prompt_attn_batch(d_q, pools, d_ids, d_steps, cap, s, d_out, cur_nq, nullptr);
            ck(cudaDeviceSynchronize(), "qsa_prompt_attn_batch");
            float cur_pa = 0.0f;
            if (pa_ok) {
                ck(cudaMemcpy(got_pa.data(), d_out, got_pa.size() * 4, cudaMemcpyDeviceToHost), "pa d2h");
                for (size_t i = 0; i < got_pa.size(); ++i)
                    cur_pa = (std::max)(cur_pa, std::fabs(got_pa[i] - ref_out[i]));
                if (cur_pa > 1e-3f) {
                    std::fprintf(stderr, "FAIL [%s path=%s nq=%d]: qsa_prompt_attn_batch max_diff=%g\n",
                                 label, ps.name, cur_nq, cur_pa);
                    ++g_fail;
                }
            } else {
                std::fprintf(stderr, "FAIL [%s path=%s nq=%d]: qsa_prompt_attn_batch returned false\n",
                             label, ps.name, cur_nq);
                ++g_fail;
            }

            ck(cudaMemset(d_o16, 0, (size_t) cur_nq * H * D * 2), "zero o16");
            const bool pag_ok = k::qsa_prompt_attn_batch_gated(d_q, pools, d_ids, d_steps, cap, s, d_qf, d_o16,
                                                               (int64_t) H * D, cur_nq, nullptr);
            ck(cudaDeviceSynchronize(), "qsa_prompt_attn_batch_gated");
            float cur_pag = 0.0f;
            if (pag_ok) {
                std::vector<uint16_t> got_o16((size_t) cur_nq * H * D);
                ck(cudaMemcpy(got_o16.data(), d_o16, got_o16.size() * 2, cudaMemcpyDeviceToHost), "o16 d2h");
                for (int qi = 0; qi < cur_nq; ++qi) {
                    for (int h = 0; h < H; ++h) {
                        for (int d = 0; d < D; ++d) {
                            const float a = ref_out[((size_t) qi * H + h) * D + d];
                            const float gv = h_qf[((size_t) qi * H + h) * 2 * D + D + d];
                            const float ref_g = k::f32_from_f16(k::f16_from_f32(a * (1.0f / (1.0f + std::exp(-gv)))));
                            const float got_g = k::f32_from_f16(got_o16[((size_t) qi * H + h) * D + d]);
                            cur_pag = (std::max)(cur_pag, std::fabs(got_g - ref_g));
                        }
                    }
                }
                if (cur_pag > 2e-3f) {
                    std::fprintf(stderr, "FAIL [%s path=%s nq=%d]: qsa_prompt_attn_batch_gated max_diff=%g\n",
                                 label, ps.name, cur_nq, cur_pag);
                    ++g_fail;
                }
            } else {
                std::fprintf(stderr, "FAIL [%s path=%s nq=%d]: qsa_prompt_attn_batch_gated returned false\n",
                             label, ps.name, cur_nq);
                ++g_fail;
            }
            if (ti == 0) {
                std::printf("    path=%-4s (nq=%d): prompt=%g prompt_gated=%g\n", ps.name, cur_nq, cur_pa, cur_pag);
                if (ps.id == 0) { d_pa = cur_pa; d_pag = cur_pag; }
            }
        }
    }
    set_prompt_path(0);
#endif

    std::printf("  [%s] step=%g batch=%g rows=%g shared=%g prompt(auto)=%g prompt_gated(auto)=%g\n",
                label, d_step, d_batch, d_rows, d_shared, d_pa, d_pag);

    cudaFree(d_k); cudaFree(d_v); cudaFree(d_pt); cudaFree(d_K); cudaFree(d_V);
    cudaFree(d_q); cudaFree(d_qf); cudaFree(d_ids); cudaFree(d_steps);
    cudaFree(d_scr); cudaFree(d_out); cudaFree(d_o16);
}

// The prompt attention at the width the engine really runs: a 2,048-cell selection plus the open block's cells (65
// chunks), scattered over a reversed page map, one row narrower than the rest.  Ungated and gated, vs the FP64 reference.
void run_prompt_wide(const k::QsaShapes& s, const char* label, std::mt19937& rng) {
#if !defined(SLENDER_HIP_GFX906)
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int H = (int) s.n_head, HKV = (int) s.n_head_kv, D = (int) s.head_dim, P = (int) s.page_size;
    const int n_cells = 6000, cap = 2051, nq = 5;
    const int n_pages = (n_cells + P - 1) / P;
    const size_t n_rows = (size_t) n_pages * HKV * P, n_out = (size_t) nq * H * D;
    std::vector<int32_t> h_pt((size_t) n_pages);
    for (int i = 0; i < n_pages; ++i) h_pt[(size_t) i] = n_pages - 1 - i;
    std::vector<float> h_K((size_t) n_cells * HKV * D), h_V(h_K.size());
    for (size_t i = 0; i < h_K.size(); ++i) { h_K[i] = nd(rng); h_V[i] = nd(rng) * 0.7f; }
    std::vector<float> h_q(n_out), h_qf(2 * n_out);
    for (float& x : h_q) x = nd(rng);
    for (float& x : h_qf) x = nd(rng);
    std::vector<int32_t> h_ids((size_t) nq * cap, 0), h_steps((size_t) nq * k::kStepCount, 0), all((size_t) n_cells);
    for (int i = 0; i < n_cells; ++i) all[(size_t) i] = i;
    for (int qi = 0; qi < nq; ++qi) {
        const int w = qi == 1 ? cap - 13 : cap;
        std::shuffle(all.begin(), all.end(), rng);
        std::copy(all.begin(), all.begin() + w, h_ids.begin() + (size_t) qi * cap);
        std::sort(h_ids.begin() + (size_t) qi * cap, h_ids.begin() + (size_t) qi * cap + w);
        int32_t* st = &h_steps[(size_t) qi * k::kStepCount];
        st[k::kStepPos] = n_cells - 1;
        st[k::kStepNKv] = n_cells;
        st[k::kStepNBid] = n_cells / P;
        st[k::kStepWidth] = w;
    }
    uint8_t* d_k = dalloc<uint8_t>(n_rows * sizeof(k::Nvfp4KvRow));
    uint8_t* d_v = dalloc<uint8_t>(n_rows * sizeof(k::Nvfp4KvRow));
    int32_t* d_pt = dalloc<int32_t>(h_pt.size());
    float *d_K = dalloc<float>(h_K.size()), *d_V = dalloc<float>(h_V.size());
    float *d_q = dalloc<float>(h_q.size()), *d_qf = dalloc<float>(h_qf.size()), *d_out = dalloc<float>(n_out);
    int32_t *d_ids = dalloc<int32_t>(h_ids.size()), *d_steps = dalloc<int32_t>(h_steps.size());
    uint16_t* d_o16 = dalloc<uint16_t>(n_out);
    ck(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * 4, cudaMemcpyHostToDevice), "wide pt");
    ck(cudaMemcpy(d_K, h_K.data(), h_K.size() * 4, cudaMemcpyHostToDevice), "wide K");
    ck(cudaMemcpy(d_V, h_V.data(), h_V.size() * 4, cudaMemcpyHostToDevice), "wide V");
    ck(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice), "wide q");
    ck(cudaMemcpy(d_qf, h_qf.data(), h_qf.size() * 4, cudaMemcpyHostToDevice), "wide qf");
    ck(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice), "wide ids");
    ck(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice), "wide steps");
    k::kv_append_nvfp4(d_k, d_v, d_pt, 0, n_cells, d_K, d_V, s, nullptr);
    ck(cudaDeviceSynchronize(), "wide append");
    std::vector<k::Nvfp4KvRow> ref_k(n_rows), ref_v(n_rows);
    ck(cudaMemcpy(ref_k.data(), d_k, n_rows * sizeof(k::Nvfp4KvRow), cudaMemcpyDeviceToHost), "wide k d2h");
    ck(cudaMemcpy(ref_v.data(), d_v, n_rows * sizeof(k::Nvfp4KvRow), cudaMemcpyDeviceToHost), "wide v d2h");
    std::vector<float> ref(n_out);
    for (int qi = 0; qi < nq; ++qi)
        cpu_attn_ref(&h_q[(size_t) qi * H * D], ref_k, ref_v, h_pt, &h_ids[(size_t) qi * cap],
                     h_steps[(size_t) qi * k::kStepCount + k::kStepWidth], s, &ref[(size_t) qi * H * D]);
    k::QsaAttnPools pools{};
    pools.k_nvfp4 = d_k; pools.v_nvfp4 = d_v; pools.page_table = d_pt;
    const int cc = prompt_cc();
    for (const auto& ps : kPromptPaths) {
        if (cc < ps.min_cc) continue;
        set_prompt_path(ps.id);
        std::vector<float> got(n_out, NAN);
        std::vector<uint16_t> got16(n_out);
        ck(cudaMemset(d_out, 0xFF, n_out * 4), "wide out");   // NaN: an output the kernel skips is a failure
        ck(cudaMemset(d_o16, 0xFF, n_out * 2), "wide o16");
        const bool ok = k::qsa_prompt_attn_batch(d_q, pools, d_ids, d_steps, cap, s, d_out, nq, nullptr);
        const bool ok16 = k::qsa_prompt_attn_batch_gated(d_q, pools, d_ids, d_steps, cap, s, d_qf, d_o16, (int64_t) H * D, nq,
                                                         nullptr);
        ck(cudaDeviceSynchronize(), "wide attention");
        ck(cudaMemcpy(got.data(), d_out, n_out * 4, cudaMemcpyDeviceToHost), "wide out d2h");
        ck(cudaMemcpy(got16.data(), d_o16, n_out * 2, cudaMemcpyDeviceToHost), "wide o16 d2h");
        float e32 = 0.0f, e16 = 0.0f;
        size_t bad = 0;
        for (size_t i = 0; i < n_out; ++i) {
            const size_t row = i / (size_t) D, d = i % (size_t) D;
            const float gate = h_qf[row * 2 * D + D + d];
            const float want16 = k::f32_from_f16(k::f16_from_f32(ref[i] * (1.0f / (1.0f + std::exp(-gate)))));
            const float g16 = k::f32_from_f16(got16[i]);
            if (!std::isfinite(got[i]) || !std::isfinite(g16)) { ++bad; continue; }
            e32 = (std::max)(e32, std::fabs(got[i] - ref[i]));
            e16 = (std::max)(e16, std::fabs(g16 - want16));
        }
        std::printf("  [%s] width=%d path=%-5s prompt=%g prompt_gated=%g\n", label, cap, ps.name, e32, e16);
        if (!ok || !ok16 || bad != 0 || e32 > 1e-3f || e16 > 2e-3f) {
            std::fprintf(stderr, "FAIL [%s width=%d path=%s]: ran=%d/%d not_finite=%zu max_diff=%g gated=%g\n", label, cap,
                         ps.name, (int) ok, (int) ok16, bad, e32, e16);
            ++g_fail;
        }
    }
    set_prompt_path(0);
    cudaFree(d_k); cudaFree(d_v); cudaFree(d_pt); cudaFree(d_K); cudaFree(d_V); cudaFree(d_q); cudaFree(d_qf);
    cudaFree(d_out); cudaFree(d_ids); cudaFree(d_steps); cudaFree(d_o16);
#else
    (void) s; (void) label; (void) rng;
#endif
}

void test_snapshot(bool streamed, bool idx_fp16, std::mt19937& rng) {
    c::ModelGeometry g = c::kQwen435BGeometry;
    const k::QsaShapes s = c::qsa_shapes(g);
    const int64_t max_cells = 128;
    const int64_t n_pages = max_cells / s.page_size;
    const int64_t n_slots = streamed ? 8 : n_pages;
    const size_t row_b = (size_t) k::kv_nvfp4_bytes_per_head((int) s.head_dim);
    const size_t host_rows = (size_t) n_pages * s.n_head_kv * s.page_size;
    const size_t slot_rows = (size_t) n_slots * s.n_head_kv * s.page_size;
    const int64_t pooled_rows = max_cells / s.idx_block + 2;
    const size_t pooled_bytes = (size_t) pooled_rows * s.idx_dim * (idx_fp16 ? 2u : 4u);

    auto make_state = [&](c::QsaState& st, std::vector<void*>& devs, std::vector<void*>& hosts) {
        st = c::QsaState{};
        st.kv_nvfp4 = true;
        st.kv_rot = false;
        st.kv_mode = streamed ? 1 : 0;
        st.n_pages = n_pages;
        st.n_slots = n_slots;
        st.max_cells = max_cells;
        st.idx_pooled_rows = pooled_rows;
        st.idx_fp16 = idx_fp16;

        auto da = [&](auto*& ptr, size_t bytes) {
            void* raw = nullptr;
            ck(cudaMalloc(&raw, bytes + 64), "snap malloc");
            ck(cudaMemset(raw, 0, bytes + 64), "snap memset");
            devs.push_back(raw);
            ptr = static_cast<std::remove_reference_t<decltype(ptr)>>(raw);
        };
        da(st.k_nvfp4, slot_rows * row_b);
        da(st.v_nvfp4, slot_rows * row_b);
        da(st.idx_pooled, pooled_bytes);
        da(st.page_table, (size_t) n_pages * 4);
        if (streamed) {
            void *rk = nullptr, *rv = nullptr;
            st.host.k_nvfp4 = halloc_mapped<uint8_t>(host_rows * row_b, &rk);
            st.host.v_nvfp4 = halloc_mapped<uint8_t>(host_rows * row_b, &rv);
            hosts.push_back(rk); hosts.push_back(rv);
            st.map.page_table = st.page_table;
            st.map.n_blocks = n_pages;
            st.map.n_slots = n_slots;
            da(st.map.slot_block, (size_t) n_slots * 4);
            da(st.map.slot_stamp, (size_t) n_slots * 4);
            da(st.map.slot_ref, (size_t) n_slots * 4);
            da(st.map.miss_block, (size_t) n_slots * 4);
            da(st.map.miss_slot, (size_t) n_slots * 4);
            da(st.map.ctl, (size_t) k::kKvCtlInts * 4);
            k::kv_stream_reset(st.map, nullptr);
        } else {
            std::vector<int32_t> id((size_t) n_pages);
            for (int64_t i = 0; i < n_pages; ++i) id[(size_t) i] = (int32_t) i;
            ck(cudaMemcpy(st.page_table, id.data(), (size_t) n_pages * 4, cudaMemcpyHostToDevice), "pt");
        }
    };

    c::QsaState src, dst, copy_dst;
    std::vector<void*> d1, d2, d3, h1, h2, h3;
    make_state(src, d1, h1);
    make_state(dst, d2, h2);
    make_state(copy_dst, d3, h3);

    const int64_t upto = 73;
    const int64_t aligned_cells = ((upto + s.page_size - 1) / s.page_size) * s.page_size;
    const size_t data_bytes = (size_t) aligned_cells * s.n_head_kv * row_b;
    const size_t used_pooled = (size_t) (upto / s.idx_block + 1) * s.idx_dim * (idx_fp16 ? 2u : 4u);

    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::vector<uint8_t> rk(data_bytes), rv(data_bytes), rp(used_pooled);
    for (auto& b : rk) b = (uint8_t) byte_dist(rng);
    for (auto& b : rv) b = (uint8_t) byte_dist(rng);
    for (auto& b : rp) b = (uint8_t) byte_dist(rng);

    ck(cudaMemcpy(streamed ? src.host.k_nvfp4 : src.k_nvfp4, rk.data(), data_bytes, cudaMemcpyDefault), "fill k");
    ck(cudaMemcpy(streamed ? src.host.v_nvfp4 : src.v_nvfp4, rv.data(), data_bytes, cudaMemcpyDefault), "fill v");
    ck(cudaMemcpy(src.idx_pooled, rp.data(), used_pooled, cudaMemcpyHostToDevice), "fill pooled");
    ck(cudaDeviceSynchronize(), "fill sync");

    c::ConversationKv snap;
    std::string err;
    if (!c::conversation_kv_save(snap, src, g, upto, true, err)) {
        std::fprintf(stderr, "FAIL snapshot save (streamed=%d idx_fp16=%d): %s\n", streamed, idx_fp16, err.c_str());
        ++g_fail;
    } else {
        const int expect_fmt = k::kKvNvfp4 + (idx_fp16 ? 32 : 0);
        if (snap.format != expect_fmt || snap.k.size() != data_bytes || snap.v.size() != data_bytes ||
            !snap.k_scale.empty() || !snap.v_scale.empty() || snap.pooled.size() != used_pooled) {
            std::fprintf(stderr, "FAIL snapshot layout: fmt=%d (want %d) k=%zu v=%zu ks=%zu vs=%zu p=%zu\n",
                         snap.format, expect_fmt, snap.k.size(), snap.v.size(), snap.k_scale.size(),
                         snap.v_scale.size(), snap.pooled.size());
            ++g_fail;
        }
        if (!c::conversation_kv_restore(snap, dst, g, upto, true, err)) {
            std::fprintf(stderr, "FAIL snapshot restore: %s\n", err.c_str());
            ++g_fail;
        } else {
            ck(cudaDeviceSynchronize(), "restore sync");
            std::vector<uint8_t> gk(data_bytes), gv(data_bytes), gp(used_pooled);
            ck(cudaMemcpy(gk.data(), streamed ? dst.host.k_nvfp4 : dst.k_nvfp4, data_bytes, cudaMemcpyDefault), "rd k");
            ck(cudaMemcpy(gv.data(), streamed ? dst.host.v_nvfp4 : dst.v_nvfp4, data_bytes, cudaMemcpyDefault), "rd v");
            ck(cudaMemcpy(gp.data(), dst.idx_pooled, used_pooled, cudaMemcpyDeviceToHost), "rd p");
            if (gk != rk || gv != rv || gp != rp) {
                std::fprintf(stderr, "FAIL snapshot restore bytes mismatch (streamed=%d idx_fp16=%d)\n", streamed, idx_fp16);
                ++g_fail;
            }
        }
    }
    if (!c::conversation_kv_copy(src, copy_dst, g, upto, true, err)) {
        std::fprintf(stderr, "FAIL conversation_kv_copy: %s\n", err.c_str());
        ++g_fail;
    } else {
        ck(cudaDeviceSynchronize(), "copy sync");
        std::vector<uint8_t> gk(data_bytes), gv(data_bytes), gp(used_pooled);
        ck(cudaMemcpy(gk.data(), streamed ? copy_dst.host.k_nvfp4 : copy_dst.k_nvfp4, data_bytes, cudaMemcpyDefault), "cp k");
        ck(cudaMemcpy(gv.data(), streamed ? copy_dst.host.v_nvfp4 : copy_dst.v_nvfp4, data_bytes, cudaMemcpyDefault), "cp v");
        ck(cudaMemcpy(gp.data(), copy_dst.idx_pooled, used_pooled, cudaMemcpyDeviceToHost), "cp p");
        if (gk != rk || gv != rv || gp != rp) {
            std::fprintf(stderr, "FAIL conversation_kv_copy bytes mismatch (streamed=%d idx_fp16=%d)\n", streamed, idx_fp16);
            ++g_fail;
        }
    }

    for (void* p : d1) cudaFree(p);
    for (void* p : d2) cudaFree(p);
    for (void* p : d3) cudaFree(p);
    for (void* p : h1) cudaFreeHost(p);
    for (void* p : h2) cudaFreeHost(p);
    for (void* p : h3) cudaFreeHost(p);
}

void run_bench(std::mt19937& rng) {
    std::printf("\n=== NVFP4 vs INT8 Kernel Microbenchmark (Qwen4-35B-A3B G=8) ===\n");
    const k::QsaShapes s = c::qsa_shapes(c::kQwen435BGeometry);
    const int H = (int) s.n_head, HKV = (int) s.n_head_kv, D = (int) s.head_dim, P = (int) s.page_size;
    const int n_cells = 8192, n_pages = n_cells / P, n_rows = n_pages * HKV * P;
    std::vector<int32_t> h_pt(n_pages);
    for (int i = 0; i < n_pages; ++i) h_pt[(size_t) i] = i;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_K((size_t) n_cells * HKV * D), h_V((size_t) n_cells * HKV * D);
    for (size_t i = 0; i < h_K.size(); ++i) { h_K[i] = nd(rng); h_V[i] = nd(rng); }

    int32_t* d_pt = dalloc<int32_t>(n_pages);
    float* d_K = dalloc<float>(h_K.size());
    float* d_V = dalloc<float>(h_V.size());
    ck(cudaMemcpy(d_pt, h_pt.data(), (size_t) n_pages * 4, cudaMemcpyHostToDevice), "pt");
    ck(cudaMemcpy(d_K, h_K.data(), h_K.size() * 4, cudaMemcpyHostToDevice), "K");
    ck(cudaMemcpy(d_V, h_V.data(), h_V.size() * 4, cudaMemcpyHostToDevice), "V");

    int8_t* dk8 = dalloc<int8_t>((size_t) n_rows * D);
    int8_t* dv8 = dalloc<int8_t>((size_t) n_rows * D);
    uint16_t* dks8 = dalloc<uint16_t>((size_t) n_rows * (D / 64));
    uint16_t* dvs8 = dalloc<uint16_t>((size_t) n_rows * (D / 64));
    ck(cudaMemset(dk8, 17, (size_t) n_rows * D), "dk8");
    ck(cudaMemset(dv8, 19, (size_t) n_rows * D), "dv8");
    ck(cudaMemset(dks8, 0x3C, (size_t) n_rows * (D / 64) * 2), "dks8");
    ck(cudaMemset(dvs8, 0x3C, (size_t) n_rows * (D / 64) * 2), "dvs8");

    uint8_t* dk4 = dalloc<uint8_t>((size_t) n_rows * sizeof(k::Nvfp4KvRow));
    uint8_t* dv4 = dalloc<uint8_t>((size_t) n_rows * sizeof(k::Nvfp4KvRow));
    k::kv_append_nvfp4(dk4, dv4, d_pt, 0, n_cells, d_K, d_V, s, nullptr);
    ck(cudaDeviceSynchronize(), "append");

    k::QsaAttnPools p8{}, p4{};
    p8.k_q = dk8; p8.k_scale = dks8; p8.v_q = dv8; p8.v_scale = dvs8; p8.page_table = d_pt;
    p4.k_nvfp4 = dk4; p4.v_nvfp4 = dv4; p4.page_table = d_pt;

    auto bench_ms = [](auto&& fn, int warmup, int iters) {
        for (int i = 0; i < warmup; ++i) fn();
        ck(cudaDeviceSynchronize(), "warmup");
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventRecord(e0);
        for (int i = 0; i < iters; ++i) fn();
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        return ms / (float) iters;
    };

    // Decode microbench
    const int cap_d = 8192;
    const uint64_t scr_st = k::qsa_decode_attn_scratch_floats(cap_d, s);
    float* d_q = dalloc<float>((size_t) 5 * H * D);
    float* d_out = dalloc<float>((size_t) 5 * H * D);
    float* d_scr = dalloc<float>(scr_st * 5);
    int32_t* d_ids = dalloc<int32_t>((size_t) 5 * cap_d);
    int32_t* d_st = dalloc<int32_t>(5 * k::kStepCount);
    for (int w : {2048, 4096, 8192}) {
        std::vector<int32_t> h_ids((size_t) 5 * cap_d, 0), h_st(5 * k::kStepCount, 0);
        for (int qi = 0; qi < 5; ++qi) {
            h_st[(size_t) qi * k::kStepCount + k::kStepPos] = w - 5 + qi;
            h_st[(size_t) qi * k::kStepCount + k::kStepNKv] = w - 4 + qi;
            h_st[(size_t) qi * k::kStepCount + k::kStepNBid] = (w - 4 + qi) / P;
            h_st[(size_t) qi * k::kStepCount + k::kStepWidth] = w - 4;
            for (int j = 0; j < w - 4; ++j) h_ids[(size_t) qi * cap_d + j] = j;
        }
        ck(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(d_st, h_st.data(), h_st.size() * 4, cudaMemcpyHostToDevice), "st");
        const float t8_1 = bench_ms([&]() { k::qsa_decode_attn_step(d_q, p8, d_ids, d_st, cap_d, s, d_scr, d_out, nullptr); }, 10, 50);
        const float t4_1 = bench_ms([&]() { k::qsa_decode_attn_step(d_q, p4, d_ids, d_st, cap_d, s, d_scr, d_out, nullptr); }, 10, 50);
        const float t8_5 = bench_ms([&]() { k::qsa_decode_attn_batch_shared(d_q, p8, d_ids, d_st, cap_d, s, d_scr, scr_st, d_out, 5, nullptr); }, 10, 50);
        const float t4_5 = bench_ms([&]() { k::qsa_decode_attn_batch_shared(d_q, p4, d_ids, d_st, cap_d, s, d_scr, scr_st, d_out, 5, nullptr); }, 10, 50);
        std::printf("  DECODE w=%4d | step: int8=%.3fms nvfp4=%.3fms (%.2fx) | sh5: int8=%.3fms nvfp4=%.3fms (%.2fx)\n",
                    w, t8_1, t4_1, t8_1 / t4_1, t8_5, t4_5, t8_5 / t4_5);
    }

    // Prefill microbench (nq=2048, w=2048, dense & sparse)
    const int nq_p = 2048, w_p = 2048;
    float* d_qp = dalloc<float>((size_t) nq_p * H * D);
    float* d_qf = dalloc<float>((size_t) nq_p * H * 2 * D);
    uint16_t* d_o16 = dalloc<uint16_t>((size_t) nq_p * H * D);
    int32_t* d_idp = dalloc<int32_t>((size_t) nq_p * w_p);
    int32_t* d_stp = dalloc<int32_t>((size_t) nq_p * k::kStepCount);
    for (int sparse = 0; sparse <= 1; ++sparse) {
        std::vector<int32_t> h_id((size_t) nq_p * w_p, 0), h_stp((size_t) nq_p * k::kStepCount, 0);
        for (int qi = 0; qi < nq_p; ++qi) {
            h_stp[(size_t) qi * k::kStepCount + k::kStepWidth] = w_p;
            for (int j = 0; j < w_p; ++j) h_id[(size_t) qi * w_p + j] = sparse ? ((j * 3) % n_cells) : j;
        }
        ck(cudaMemcpy(d_idp, h_id.data(), h_id.size() * 4, cudaMemcpyHostToDevice), "idp");
        ck(cudaMemcpy(d_stp, h_stp.data(), h_stp.size() * 4, cudaMemcpyHostToDevice), "stp");
        const float t8 = bench_ms([&]() {
            k::qsa_prompt_attn_batch_gated(d_qp, p8, d_idp, d_stp, w_p, s, d_qf, d_o16, (int64_t) H * D, nq_p, nullptr);
        }, 3, 10);
        std::printf("  PREFILL (%s, nq=%d, w=%d): int8=%.3fms", sparse ? "sparse" : "dense ", nq_p, w_p, t8);
        for (const auto& ps : kPromptPaths) {
            if (prompt_cc() < ps.min_cc) continue;
            set_prompt_path(ps.id);
            const float tp = bench_ms([&]() {
                k::qsa_prompt_attn_batch_gated(d_qp, p4, d_idp, d_stp, w_p, s, d_qf, d_o16, (int64_t) H * D, nq_p, nullptr);
            }, 3, 10);
            std::printf(" | %s=%.3fms (%.2fx)", ps.name, tp, t8 / tp);
        }
        set_prompt_path(0);
        std::printf("\n");
    }

    cudaFree(d_pt); cudaFree(d_K); cudaFree(d_V);
    cudaFree(dk8); cudaFree(dv8); cudaFree(dks8); cudaFree(dvs8);
    cudaFree(dk4); cudaFree(dv4);
    cudaFree(d_q); cudaFree(d_out); cudaFree(d_scr); cudaFree(d_ids); cudaFree(d_st);
    cudaFree(d_qp); cudaFree(d_qf); cudaFree(d_o16); cudaFree(d_idp); cudaFree(d_stp);
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }
    std::printf("=== Running kv_nvfp4_parity test ===\n");
    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // -------------------------------------------------------------------------
    // [1/7] Append kernels (step, steps, batch + host + stage, verify multi-slot) + edge cases
    // -------------------------------------------------------------------------
    std::printf("[1/7] Verifying kv_append_nvfp4* + edge cases bitwise vs CPU reference...\n");
    {
        k::QsaShapes s = k::qsa_real_shapes();  // n_head=24, n_head_kv=2, head_dim=256, page_size=4
        const int H = (int) s.n_head_kv, D = (int) s.head_dim, P = (int) s.page_size;
        const int T = 20;
        const int n_pages = (T + P - 1) / P;
        const size_t pool_rows = (size_t) n_pages * H * P;
        const size_t pool_bytes = pool_rows * sizeof(k::Nvfp4KvRow);

        std::vector<int32_t> h_pt((size_t) n_pages);
        for (int i = 0; i < n_pages; ++i) h_pt[(size_t) i] = n_pages - 1 - i;

        std::vector<float> h_K((size_t) T * H * D), h_V((size_t) T * H * D);
        for (size_t i = 0; i < h_K.size(); ++i) {
            h_K[i] = nd(rng) * 2.0f;
            h_V[i] = nd(rng) * 0.5f;
        }
        // Inject edge cases into cell 0, head 0:
        //  block 0: all zeros
        for (int j = 0; j < 16; ++j) h_K[j] = 0.0f;
        //  block 1: subnormal UE4M3 scale (amax ~ 0.015 -> amax/6 ~ 0.0025 = 1.28 * 2^-9)
        for (int j = 0; j < 16; ++j) h_K[16 + j] = (j - 8) * 0.002f;
        //  block 2: huge overflow (amax = 9999.0 -> must clamp to 0x7E, never 0x7F NaN)
        for (int j = 0; j < 16; ++j) h_K[32 + j] = (j % 2 ? 1.f : -1.f) * 9999.0f;
        //  block 3: exact E2M1 tie midpoints with scale 1.0 (amax = 6.0 -> sb = 0x38 = 1.0)
        const float mid[16] = {6.0f, -6.0f, 0.25f, -0.25f, 0.75f, -0.75f, 1.25f, -1.25f,
                               1.75f, -1.75f, 2.5f, -2.5f, 3.5f, -3.5f, 5.0f, -5.0f};
        for (int j = 0; j < 16; ++j) h_K[48 + j] = mid[j];
        //  block 4: -0.0f and tiny values below underflow
        for (int j = 0; j < 16; ++j) h_K[64 + j] = (j == 0) ? -0.0f : 1e-6f;

        uint8_t *d_k1 = dalloc<uint8_t>(pool_bytes), *d_v1 = dalloc<uint8_t>(pool_bytes);
        uint8_t *d_k2 = dalloc<uint8_t>(pool_bytes), *d_v2 = dalloc<uint8_t>(pool_bytes);
        uint8_t *d_ks = dalloc<uint8_t>(pool_bytes), *d_vs = dalloc<uint8_t>(pool_bytes);
        void *hk_raw = nullptr, *hv_raw = nullptr;
        uint8_t* h_km = halloc_mapped<uint8_t>(pool_bytes, &hk_raw);
        uint8_t* h_vm = halloc_mapped<uint8_t>(pool_bytes, &hv_raw);
        int32_t* d_pt = dalloc<int32_t>(n_pages);
        float* d_K = dalloc<float>(h_K.size());
        float* d_V = dalloc<float>(h_V.size());
        int32_t* d_steps = dalloc<int32_t>(T * k::kStepCount);

        ck(cudaMemcpy(d_pt, h_pt.data(), (size_t) n_pages * 4, cudaMemcpyHostToDevice), "pt");
        ck(cudaMemcpy(d_K, h_K.data(), h_K.size() * 4, cudaMemcpyHostToDevice), "K");
        ck(cudaMemcpy(d_V, h_V.data(), h_V.size() * 4, cudaMemcpyHostToDevice), "V");
        std::vector<int32_t> h_steps((size_t) T * k::kStepCount, 0);
        for (int t = 0; t < T; ++t) k::qsa_step_fill(&h_steps[(size_t) t * k::kStepCount], t, s);
        ck(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice), "steps");

        k::KvHostPools host{}, stage{};
        host.k_nvfp4 = h_km; host.v_nvfp4 = h_vm;
        stage.k_nvfp4 = d_ks; stage.v_nvfp4 = d_vs;

        // 1a. kv_append_nvfp4 (batch + host + stage)
        k::kv_append_nvfp4(d_k1, d_v1, d_pt, 0, T, d_K, d_V, s, nullptr, &host, &stage);
        // 1b. kv_append_nvfp4_steps
        k::kv_append_nvfp4_steps(d_k2, d_v2, d_pt, d_steps, k::kStepCount, T, d_K, d_V, s, nullptr);
        ck(cudaDeviceSynchronize(), "append sync");

        std::vector<k::Nvfp4KvRow> g_k1(pool_rows), g_v1(pool_rows), g_k2(pool_rows), g_v2(pool_rows);
        std::vector<k::Nvfp4KvRow> g_ks(pool_rows), g_vs(pool_rows), g_kh(pool_rows), g_vh(pool_rows);
        ck(cudaMemcpy(g_k1.data(), d_k1, pool_bytes, cudaMemcpyDeviceToHost), "d2h k1");
        ck(cudaMemcpy(g_v1.data(), d_v1, pool_bytes, cudaMemcpyDeviceToHost), "d2h v1");
        ck(cudaMemcpy(g_k2.data(), d_k2, pool_bytes, cudaMemcpyDeviceToHost), "d2h k2");
        ck(cudaMemcpy(g_v2.data(), d_v2, pool_bytes, cudaMemcpyDeviceToHost), "d2h v2");
        ck(cudaMemcpy(g_ks.data(), d_ks, pool_bytes, cudaMemcpyDeviceToHost), "d2h ks");
        ck(cudaMemcpy(g_vs.data(), d_vs, pool_bytes, cudaMemcpyDeviceToHost), "d2h vs");
        std::memcpy(g_kh.data(), hk_raw, pool_bytes);
        std::memcpy(g_vh.data(), hv_raw, pool_bytes);

        int mismatches = 0, nan_scales = 0;
        for (int t = 0; t < T; ++t) {
            const int pg = h_pt[(size_t) (t / P)];
            for (int h = 0; h < H; ++h) {
                const size_t row_v = (size_t) ((pg * H + h) * P + (t % P));
                const size_t row_id = (size_t) (((t / P) * H + h) * P + (t % P));
                k::Nvfp4KvRow rk, rv;
                quantize_nvfp4_row_host(&h_K[((size_t) t * H + h) * D], rk);
                quantize_nvfp4_row_host(&h_V[((size_t) t * H + h) * D], rv);
                for (int b = 0; b < 16; ++b) {
                    if (g_k1[row_v].d[b] == 0x7Fu || g_v1[row_v].d[b] == 0x7Fu) ++nan_scales;
                }
                if (std::memcmp(&rk, &g_k1[row_v], sizeof(rk)) != 0 ||
                    std::memcmp(&rv, &g_v1[row_v], sizeof(rv)) != 0 ||
                    std::memcmp(&rk, &g_k2[row_v], sizeof(rk)) != 0 ||
                    std::memcmp(&rv, &g_v2[row_v], sizeof(rv)) != 0 ||
                    std::memcmp(&rk, &g_ks[row_id], sizeof(rk)) != 0 ||
                    std::memcmp(&rv, &g_vs[row_id], sizeof(rv)) != 0 ||
                    std::memcmp(&rk, &g_kh[row_id], sizeof(rk)) != 0 ||
                    std::memcmp(&rv, &g_vh[row_id], sizeof(rv)) != 0) {
                    ++mismatches;
                }
            }
        }
        // 1c. kv_append_nvfp4_batch (verify multi-slot batch)
        uint8_t *d_kb = dalloc<uint8_t>(pool_bytes), *d_vb = dalloc<uint8_t>(pool_bytes);
        k::KvAppendNvfp4BatchArgs ba{};
        ba.n = 4;
        for (int i = 0; i < 4; ++i) {
            ba.k_nvfp4[i] = d_kb; ba.v_nvfp4[i] = d_vb;
            ba.page_table[i] = d_pt;
        }
        k::kv_append_nvfp4_batch(ba, d_steps, k::kStepCount, d_K, d_V, s, 2, nullptr);
        ck(cudaDeviceSynchronize(), "kv_append_nvfp4_batch");
        std::vector<k::Nvfp4KvRow> g_kb(pool_rows), g_vb(pool_rows);
        ck(cudaMemcpy(g_kb.data(), d_kb, pool_bytes, cudaMemcpyDeviceToHost), "d2h kb");
        ck(cudaMemcpy(g_vb.data(), d_vb, pool_bytes, cudaMemcpyDeviceToHost), "d2h vb");
        for (int t = 0; t < 4; ++t) {
            const int pg = h_pt[(size_t) (t / P)];
            for (int h = 0; h < H; ++h) {
                const size_t row_v = (size_t) ((pg * H + h) * P + (t % P));
                if (std::memcmp(&g_k1[row_v], &g_kb[row_v], sizeof(k::Nvfp4KvRow)) != 0 ||
                    std::memcmp(&g_v1[row_v], &g_vb[row_v], sizeof(k::Nvfp4KvRow)) != 0)
                    ++mismatches;
            }
        }
        if (mismatches != 0 || nan_scales != 0) {
            std::fprintf(stderr, "FAIL [1/7]: mismatches=%d nan_scales=%d\n", mismatches, nan_scales);
            ++g_fail;
        } else {
            std::printf("  PASS (0 bitwise mismatches, 0 NaN scales across %d cells + edge cases)\n", T);
        }

        // ---------------------------------------------------------------------
        // [2/7] kv_gather_nvfp4_step (0-ULP bit-exact FP16)
        // ---------------------------------------------------------------------
        std::printf("[2/7] Verifying kv_gather_nvfp4_step bitwise FP16 vs CPU reference...\n");
        const int n_sel = 10;
        std::vector<int32_t> h_ids = {0, 1, 3, 5, 7, 10, 12, 15, 18, 19};
        int32_t h_st[k::kStepCount] = {19, 20, 5, n_sel};
        int32_t* d_ids = dalloc<int32_t>(n_sel);
        int32_t* d_st = dalloc<int32_t>(k::kStepCount);
        uint16_t* d_kscr = dalloc<uint16_t>((size_t) n_sel * H * D);
        uint16_t* d_vscr = dalloc<uint16_t>((size_t) n_sel * H * D);
        ck(cudaMemcpy(d_ids, h_ids.data(), (size_t) n_sel * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(d_st, h_st, sizeof(h_st), cudaMemcpyHostToDevice), "st");
        k::kv_gather_nvfp4_step(d_k1, d_v1, d_pt, d_ids, d_st, n_sel, s, d_kscr, d_vscr, nullptr);
        ck(cudaDeviceSynchronize(), "gather");
        std::vector<uint16_t> g_kscr((size_t) n_sel * H * D), g_vscr((size_t) n_sel * H * D);
        ck(cudaMemcpy(g_kscr.data(), d_kscr, g_kscr.size() * 2, cudaMemcpyDeviceToHost), "kscr");
        ck(cudaMemcpy(g_vscr.data(), d_vscr, g_vscr.size() * 2, cudaMemcpyDeviceToHost), "vscr");
        int gather_mis = 0;
        std::vector<float> kd(D), vd(D);
        for (int i = 0; i < n_sel; ++i) {
            const int cell = h_ids[(size_t) i];
            const int pg = h_pt[(size_t) (cell / P)];
            for (int h = 0; h < H; ++h) {
                const size_t row_v = (size_t) ((pg * H + h) * P + (cell % P));
                dequant_nvfp4_row_host(g_k1[row_v], kd.data());
                dequant_nvfp4_row_host(g_v1[row_v], vd.data());
                for (int d = 0; d < D; ++d) {
                    const size_t idx = ((size_t) i * H + h) * D + d;
                    if (g_kscr[idx] != k::f16_from_f32(kd[(size_t) d]) ||
                        g_vscr[idx] != k::f16_from_f32(vd[(size_t) d]))
                        ++gather_mis;
                }
            }
        }
        if (gather_mis != 0) {
            std::fprintf(stderr, "FAIL [2/7]: gather mismatches=%d\n", gather_mis);
            ++g_fail;
        } else {
            std::printf("  PASS (0-ULP bit-exact across %d gathered cells)\n", n_sel);
        }

        cudaFree(d_k1); cudaFree(d_v1); cudaFree(d_k2); cudaFree(d_v2);
        cudaFree(d_ks); cudaFree(d_vs); cudaFree(d_kb); cudaFree(d_vb);
        cudaFreeHost(hk_raw); cudaFreeHost(hv_raw);
        cudaFree(d_pt); cudaFree(d_K); cudaFree(d_V); cudaFree(d_steps);
        cudaFree(d_ids); cudaFree(d_st); cudaFree(d_kscr); cudaFree(d_vscr);
    }

    // -------------------------------------------------------------------------
    // [3/7] kv_stream_resolve with NVFP4 (1024 resident slots, 1400 logical blocks -> eviction!)
    // -------------------------------------------------------------------------
    std::printf("[3/7] Verifying kv_stream_resolve for kKvNvfp4 (1024 slots, 1400 blocks, CLOCK eviction)...\n");
    {
        k::QsaShapes s = k::qsa_real_shapes();
        const int H = (int) s.n_head_kv, P = (int) s.page_size;
        const int n_blocks = 1400, n_slots = 1024;
        const size_t blk_bytes_one = (size_t) H * P * sizeof(k::Nvfp4KvRow);  // 1,152 B
        if (k::kv_block_bytes(s, k::kKvNvfp4) != 2 * blk_bytes_one) {
            std::fprintf(stderr, "FAIL [3/7]: kv_block_bytes=%llu want %zu\n",
                         (unsigned long long) k::kv_block_bytes(s, k::kKvNvfp4), 2 * blk_bytes_one);
            ++g_fail;
        }
        void *hk_raw = nullptr, *hv_raw = nullptr;
        uint8_t* hk_dev = halloc_mapped<uint8_t>((size_t) n_blocks * blk_bytes_one, &hk_raw);
        uint8_t* hv_dev = halloc_mapped<uint8_t>((size_t) n_blocks * blk_bytes_one, &hv_raw);
        // Fill host blocks with deterministic pattern (tagged by block id)
        auto* hk_u8 = static_cast<uint8_t*>(hk_raw);
        auto* hv_u8 = static_cast<uint8_t*>(hv_raw);
        for (int b = 0; b < n_blocks; ++b) {
            for (size_t j = 0; j < blk_bytes_one; ++j) {
                hk_u8[(size_t) b * blk_bytes_one + j] = (uint8_t) ((b * 37 + j * 13) & 0x7Eu);
                hv_u8[(size_t) b * blk_bytes_one + j] = (uint8_t) ((b * 53 + j * 7 + 1) & 0x7Eu);
            }
        }
        uint8_t* dk_slot = dalloc<uint8_t>((size_t) n_slots * blk_bytes_one);
        uint8_t* dv_slot = dalloc<uint8_t>((size_t) n_slots * blk_bytes_one);

        k::KvStreamMap m{};
        m.n_blocks = n_blocks; m.n_slots = n_slots;
        m.page_table = dalloc<int32_t>(n_blocks);
        m.slot_block = dalloc<int32_t>(n_slots);
        m.slot_stamp = dalloc<int32_t>(n_slots);
        m.slot_ref = dalloc<int32_t>(n_slots);
        m.miss_block = dalloc<int32_t>(n_slots);
        m.miss_slot = dalloc<int32_t>(n_slots);
        m.ctl = dalloc<int32_t>(k::kKvCtlInts);
        k::kv_stream_reset(m, nullptr);

        k::QsaAttnPools slots{};
        slots.k_nvfp4 = dk_slot; slots.v_nvfp4 = dv_slot; slots.page_table = m.page_table;
        k::KvHostPools host{};
        host.k_nvfp4 = hk_dev; host.v_nvfp4 = hv_dev;

        // Round 1: touch blocks 0..799 (800 misses), Round 2: touch blocks 600..1399 (600 misses -> triggers CLOCK eviction!)
        const int cap = 800;
        int32_t* d_ids = dalloc<int32_t>(cap);
        int32_t* d_st = dalloc<int32_t>(k::kStepCount);
        std::vector<int32_t> ids(cap);
        int32_t st[k::kStepCount] = {n_blocks * P - 1, n_blocks * P, n_blocks, cap};
        ck(cudaMemcpy(d_st, st, sizeof(st), cudaMemcpyHostToDevice), "st");

        for (int round = 0; round < 2; ++round) {
            const int b0 = round == 0 ? 0 : 600;
            for (int i = 0; i < cap; ++i) ids[(size_t) i] = (b0 + i) * P;
            ck(cudaMemcpy(d_ids, ids.data(), (size_t) cap * 4, cudaMemcpyHostToDevice), "ids");
            k::kv_stream_resolve(m, slots, host, k::kKvNvfp4, d_ids, d_st, 1, cap, s, nullptr);
        }
        ck(cudaDeviceSynchronize(), "resolve sync");
        const k::KvStreamCounters cnt = k::kv_stream_counters(m);
        std::vector<int32_t> h_pt(n_blocks);
        std::vector<uint8_t> gk((size_t) n_slots * blk_bytes_one), gv((size_t) n_slots * blk_bytes_one);
        ck(cudaMemcpy(h_pt.data(), m.page_table, (size_t) n_blocks * 4, cudaMemcpyDeviceToHost), "pt");
        ck(cudaMemcpy(gk.data(), dk_slot, gk.size(), cudaMemcpyDeviceToHost), "gk");
        ck(cudaMemcpy(gv.data(), dv_slot, gv.size(), cudaMemcpyDeviceToHost), "gv");

        int stream_mis = 0;
        for (int b = 600; b < 1400; ++b) {
            const int sl = h_pt[(size_t) b];
            if (sl < 0 || sl >= n_slots) { ++stream_mis; continue; }
            if (std::memcmp(&gk[(size_t) sl * blk_bytes_one], &hk_u8[(size_t) b * blk_bytes_one], blk_bytes_one) != 0 ||
                std::memcmp(&gv[(size_t) sl * blk_bytes_one], &hv_u8[(size_t) b * blk_bytes_one], blk_bytes_one) != 0)
                ++stream_mis;
        }
        if (cnt.overflow || cnt.misses != 1400 || stream_mis != 0) {
            std::fprintf(stderr, "FAIL [3/7]: overflow=%d misses=%llu stream_mis=%d\n",
                         cnt.overflow, (unsigned long long) cnt.misses, stream_mis);
            ++g_fail;
        } else {
            std::printf("  PASS (misses=%llu lookups=%llu calls=%llu, 0 byte mismatches after CLOCK eviction)\n",
                        (unsigned long long) cnt.misses, (unsigned long long) cnt.lookups,
                        (unsigned long long) cnt.calls);
        }

        cudaFreeHost(hk_raw); cudaFreeHost(hv_raw);
        cudaFree(dk_slot); cudaFree(dv_slot);
        cudaFree(m.page_table); cudaFree(m.slot_block); cudaFree(m.slot_stamp);
        cudaFree(m.slot_ref); cudaFree(m.miss_block); cudaFree(m.miss_slot); cudaFree(m.ctl);
        cudaFree(d_ids); cudaFree(d_st);
    }

    // -------------------------------------------------------------------------
    // [4-6/7] Decode attention (step, batch, rows, shared) + Prompt attention (ungated + gated)
    // -------------------------------------------------------------------------
    std::printf("[4-6/7] Verifying decode + shared + prompt (ungated & gated) attention (G=8 & G=12)...\n");
    run_attn_suite(c::qsa_shapes(c::kQwen435BGeometry), "G=8 Qwen4-35B-A3B", rng);
    run_attn_suite(c::qsa_shapes(c::kCompiledGeometry), "G=12 Flash-Next", rng);
    run_prompt_wide(c::qsa_shapes(c::kQwen435BGeometry), "G=8 Qwen4-35B-A3B", rng);
    run_prompt_wide(c::qsa_shapes(c::kCompiledGeometry), "G=12 Flash-Next", rng);

    // -------------------------------------------------------------------------
    // [7/7] conversation_snapshot save/restore/copy (resident & streamed, idx_fp16 off & on)
    // -------------------------------------------------------------------------
    std::printf("[7/7] Verifying conversation_snapshot save/restore/copy for NVFP4...\n");
    test_snapshot(false, false, rng);
    test_snapshot(false, true, rng);
    test_snapshot(true, false, rng);
    test_snapshot(true, true, rng);
    if (g_fail == 0) std::printf("  PASS (resident & streamed, idx_fp16=0/1 save/restore/copy exact)\n");

    if (g_fail == 0) {
        std::printf("=== kv_nvfp4_parity: ALL TESTS PASSED! ===\n");
        if (do_bench) run_bench(rng);
        return 0;
    }
    std::fprintf(stderr, "=== kv_nvfp4_parity: FAILED (%d failures) ===\n", g_fail);
    return 1;
}
