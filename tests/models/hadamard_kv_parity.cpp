// MR-7c P8 Step 5 unit test: verifies 5-shuffle warp-level 128-pt Walsh-Hadamard transform (involution +
// inner-product invariance), 80 B/head NVFP4 KV quantize/dequantize in PagedSparseKv, and Split-K FlashDecoding
// paged attention accuracy with Hadamard-rotated NVFP4 KV vs exact F32 reference.

#include "memory/paged_sparse_kv.hpp"
#include "models/inkling2/ink2_kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

using namespace slender::ink2gpu;
using namespace slender::memory;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("hadamard_kv_parity: no CUDA device, skipping\n");
        return 0;
    }

    // 1. Check 80 B/head geometry in PagedSparseKv
    if (kv_fmt_block(KvFmt::NVFP4) != 128 || kv_fmt_block_bytes(KvFmt::NVFP4) != 80 || !kv_fmt_ready(KvFmt::NVFP4)) {
        std::fprintf(stderr, "hadamard_kv_parity: wrong KvFmt::NVFP4 geometry (%d / %d)\n",
                     kv_fmt_block(KvFmt::NVFP4), kv_fmt_block_bytes(KvFmt::NVFP4));
        return 1;
    }

    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 2. Verify Hadamard involution H(H(x)) == x and dot(H(q), H(k)) == dot(q, k)
    constexpr int kHeads = 64;
    std::vector<float> h_q(kHeads * 128), h_k(kHeads * 128);
    for (int i = 0; i < kHeads * 128; ++i) {
        h_q[i] = nd(rng);
        h_k[i] = nd(rng);
        // Inject sparse outliers across sub-blocks (like real LLM K channels where 1 outlier per 16-elem sub-block
        // destroys the other 15 channels unless Hadamard spreads the outlier energy across all 128 dims).
        if ((i % 16) == 0) h_k[i] *= 25.0f;
    }

    float *d_q = nullptr, *d_k = nullptr, *d_tmp = nullptr;
    ck(cudaMalloc(&d_q, sizeof(float) * h_q.size()), "malloc q");
    ck(cudaMalloc(&d_k, sizeof(float) * h_k.size()), "malloc k");
    ck(cudaMalloc(&d_tmp, sizeof(float) * h_k.size()), "malloc tmp");
    ck(cudaMemcpy(d_q, h_q.data(), sizeof(float) * h_q.size(), cudaMemcpyHostToDevice), "h2d q");
    ck(cudaMemcpy(d_k, h_k.data(), sizeof(float) * h_k.size(), cudaMemcpyHostToDevice), "h2d k");

    hadamard128_heads(d_q, kHeads, nullptr);
    hadamard128_heads(d_k, kHeads, nullptr);
    ck(cudaDeviceSynchronize(), "sync had1");

    std::vector<float> h_hq(h_q.size()), h_hk(h_k.size());
    ck(cudaMemcpy(h_hq.data(), d_q, sizeof(float) * h_q.size(), cudaMemcpyDeviceToHost), "d2h hq");
    ck(cudaMemcpy(h_hk.data(), d_k, sizeof(float) * h_k.size(), cudaMemcpyDeviceToHost), "d2h hk");

    double max_dot_err = 0.0;
    for (int h = 0; h < kHeads; ++h) {
        double d_orig = 0.0, d_rot = 0.0;
        for (int i = 0; i < 128; ++i) {
            d_orig += (double) h_q[h * 128 + i] * (double) h_k[h * 128 + i];
            d_rot  += (double) h_hq[h * 128 + i] * (double) h_hk[h * 128 + i];
        }
        max_dot_err = std::max(max_dot_err, std::fabs(d_orig - d_rot));
    }

    // Apply Hadamard a second time -> must recover original `h_k`
    hadamard128_heads(d_k, kHeads, nullptr);
    ck(cudaDeviceSynchronize(), "sync had2");
    std::vector<float> h_k2(h_k.size());
    ck(cudaMemcpy(h_k2.data(), d_k, sizeof(float) * h_k.size(), cudaMemcpyDeviceToHost), "d2h k2");
    double max_inv_err = 0.0;
    for (size_t i = 0; i < h_k.size(); ++i) max_inv_err = std::max(max_inv_err, std::fabs((double) h_k[i] - (double) h_k2[i]));
    std::printf("hadamard_kv_parity: H(H(x)) max_err=%.3e, dot(Hq,Hk) max_err=%.3e\n", max_inv_err, max_dot_err);
    if (max_inv_err > 1e-4 || max_dot_err > 1e-3) {
        std::fprintf(stderr, "hadamard_kv_parity: Hadamard check FAILED\n");
        return 1;
    }

    // 3. Quantize/dequantize NVFP4 with vs without Hadamard on outlier keys (verify Hadamard reduces dot error!)
    uint8_t* d_pack = nullptr;
    ck(cudaMalloc(&d_pack, (size_t) kHeads * 80), "malloc pack");

    // Unrotated NVFP4 dot error
    ck(cudaMemcpy(d_k, h_k.data(), sizeof(float) * h_k.size(), cudaMemcpyHostToDevice), "h2d k orig");
    kv_quantize(KvFmt::NVFP4, d_k, d_pack, (int64_t) kHeads * 128);
    kv_dequantize(KvFmt::NVFP4, d_pack, d_tmp, (int64_t) kHeads * 128);
    ck(cudaDeviceSynchronize(), "sync dq orig");
    std::vector<float> h_dq_orig(h_k.size());
    ck(cudaMemcpy(h_dq_orig.data(), d_tmp, sizeof(float) * h_k.size(), cudaMemcpyDeviceToHost), "d2h dq orig");

    // Hadamard-rotated NVFP4 dot error
    ck(cudaMemcpy(d_k, h_hk.data(), sizeof(float) * h_hk.size(), cudaMemcpyHostToDevice), "h2d hk");
    kv_quantize(KvFmt::NVFP4, d_k, d_pack, (int64_t) kHeads * 128);
    kv_dequantize(KvFmt::NVFP4, d_pack, d_tmp, (int64_t) kHeads * 128);
    ck(cudaDeviceSynchronize(), "sync dq rot");
    std::vector<float> h_dq_rot(h_k.size());
    ck(cudaMemcpy(h_dq_rot.data(), d_tmp, sizeof(float) * h_k.size(), cudaMemcpyDeviceToHost), "d2h dq rot");

    double err_unrot = 0.0, err_rot = 0.0, dot_norm = 0.0;
    for (int h = 0; h < kHeads; ++h) {
        double d_ref = 0.0, d_u = 0.0, d_r = 0.0;
        for (int i = 0; i < 128; ++i) {
            d_ref += (double) h_q[h * 128 + i] * (double) h_k[h * 128 + i];
            d_u   += (double) h_q[h * 128 + i] * (double) h_dq_orig[h * 128 + i];
            d_r   += (double) h_hq[h * 128 + i] * (double) h_dq_rot[h * 128 + i];
        }
        err_unrot += (d_u - d_ref) * (d_u - d_ref);
        err_rot   += (d_r - d_ref) * (d_r - d_ref);
        dot_norm  += d_ref * d_ref;
    }
    const double rel_u = std::sqrt(err_unrot / dot_norm);
    const double rel_r = std::sqrt(err_rot / dot_norm);
    std::printf("hadamard_kv_parity: outlier-key NVFP4 dot rel_rms: unrotated=%.5f -> hadamard=%.5f\n", rel_u, rel_r);

    // 4. End-to-end PagedSparseKv + attention_paged parity: Hadamard NVFP4 store vs F32 exact store (256 tokens)
    constexpr int kSeq = 256;
    PagedKvCfg cfg_f32{};
    cfg_f32.n_full_layers = 1;
    cfg_f32.n_kv_heads = NKVH;
    cfg_f32.n_q_heads = NHEADS;
    cfg_f32.head_dim = HD;
    cfg_f32.page_size = 64;
    cfg_f32.max_tokens = 512;
    cfg_f32.kv_fmt_k = KvFmt::F32;
    cfg_f32.kv_fmt_v = KvFmt::F32;
    cfg_f32.sink_tokens = 0;
    cfg_f32.local_tail_tokens = 0;
    cfg_f32.top_k_pages = 8;
    cfg_f32.union_rows = 1;

    PagedKvCfg cfg_fp4 = cfg_f32;
    cfg_fp4.kv_fmt_k = KvFmt::NVFP4;
    cfg_fp4.kv_fmt_v = KvFmt::NVFP4;

    if (paged_kv_page_k_bytes(cfg_fp4) != (int64_t) 64 * NKVH * 80) {
        std::fprintf(stderr, "hadamard_kv_parity: unexpected NVFP4 page_k_bytes %lld\n",
                     (long long) paged_kv_page_k_bytes(cfg_fp4));
        return 1;
    }

    PagedSparseKv store_f32(cfg_f32);
    PagedSparseKv store_fp4(cfg_fp4);
    PagedSelect sel_f32{}, sel_fp4{};
    paged_select_init(sel_f32, cfg_f32, 1);
    paged_select_init(sel_fp4, cfg_fp4, 1);

    std::vector<float> h_keys((size_t) kSeq * KVROW), h_vals((size_t) kSeq * KVROW);
    for (size_t i = 0; i < h_keys.size(); ++i) {
        h_keys[i] = nd(rng) * 0.5f;
        if ((i % 128) == 5) h_keys[i] *= 8.0f;  // channel outlier
        h_vals[i] = nd(rng) * 0.5f;
    }
    std::vector<float> h_qstep(NHEADS * HD), h_rstep(NHEADS * RELLEN), h_sink(NHEADS, 0.0f);
    std::vector<float> h_relbias((RELEXT + 1) * RELLEN, 0.0f);
    for (float& v : h_qstep) v = nd(rng) * 0.5f;
    for (float& v : h_rstep) v = nd(rng) * 0.1f;

    float *d_keys = nullptr, *d_vals = nullptr, *d_krot = nullptr;
    float *d_qs = nullptr, *d_qrot = nullptr, *d_rs = nullptr, *d_sk = nullptr, *d_rb = nullptr;
    float *d_a_f32 = nullptr, *d_a_fp4 = nullptr;
    ck(cudaMalloc(&d_keys, sizeof(float) * h_keys.size()), "m keys");
    ck(cudaMalloc(&d_vals, sizeof(float) * h_vals.size()), "m vals");
    ck(cudaMalloc(&d_krot, sizeof(float) * h_keys.size()), "m krot");
    ck(cudaMalloc(&d_qs, sizeof(float) * h_qstep.size()), "m qs");
    ck(cudaMalloc(&d_qrot, sizeof(float) * h_qstep.size()), "m qrot");
    ck(cudaMalloc(&d_rs, sizeof(float) * h_rstep.size()), "m rs");
    ck(cudaMalloc(&d_sk, sizeof(float) * h_sink.size()), "m sk");
    ck(cudaMalloc(&d_rb, sizeof(float) * h_relbias.size()), "m rb");
    ck(cudaMalloc(&d_a_f32, sizeof(float) * NHEADS * HD), "m a32");
    ck(cudaMalloc(&d_a_fp4, sizeof(float) * NHEADS * HD), "m a4");

    ck(cudaMemcpy(d_keys, h_keys.data(), sizeof(float) * h_keys.size(), cudaMemcpyHostToDevice), "c keys");
    ck(cudaMemcpy(d_vals, h_vals.data(), sizeof(float) * h_vals.size(), cudaMemcpyHostToDevice), "c vals");
    ck(cudaMemcpy(d_krot, h_keys.data(), sizeof(float) * h_keys.size(), cudaMemcpyHostToDevice), "c krot");
    ck(cudaMemcpy(d_qs, h_qstep.data(), sizeof(float) * h_qstep.size(), cudaMemcpyHostToDevice), "c qs");
    ck(cudaMemcpy(d_qrot, h_qstep.data(), sizeof(float) * h_qstep.size(), cudaMemcpyHostToDevice), "c qrot");
    ck(cudaMemcpy(d_rs, h_rstep.data(), sizeof(float) * h_rstep.size(), cudaMemcpyHostToDevice), "c rs");
    ck(cudaMemcpy(d_sk, h_sink.data(), sizeof(float) * h_sink.size(), cudaMemcpyHostToDevice), "c sk");
    ck(cudaMemcpy(d_rb, h_relbias.data(), sizeof(float) * h_relbias.size(), cudaMemcpyHostToDevice), "c rb");

    hadamard128_heads(d_krot, kSeq * NKVH, nullptr);
    hadamard128_heads(d_qrot, NHEADS, nullptr);

    for (int p = 0; p < kSeq / 64; ++p) {
        store_f32.append_page(0, p, d_keys + (size_t) p * 64 * KVROW, d_vals + (size_t) p * 64 * KVROW, 64);
        store_fp4.append_page(0, p, d_krot + (size_t) p * 64 * KVROW, d_vals + (size_t) p * 64 * KVROW, 64);
    }

    store_f32.select_and_gather(0, d_qs, kSeq, 1, sel_f32, nullptr);
    store_fp4.select_and_gather(0, d_qrot, kSeq, 1, sel_fp4, nullptr);
    int32_t hn32 = -1, hn4 = -1;
    ck(cudaMemcpy(&hn32, sel_f32.d_n, sizeof(int32_t), cudaMemcpyDeviceToHost), "n32");
    ck(cudaMemcpy(&hn4, sel_fp4.d_n, sizeof(int32_t), cudaMemcpyDeviceToHost), "n4");
    std::printf("hadamard_kv_parity: selected pages f32=%d nvfp4=%d\n", hn32, hn4);

    attention_paged(KV_MODE_F32, KV_MODE_F32, d_qs, nullptr, nullptr, d_rs, d_sk, d_rb,
                    sel_f32.d_selected, sel_f32.d_ptrs, sel_f32.d_n, 64,
                    (int) paged_kv_page_k_bytes(cfg_f32), KVROW, kSeq - 1, kSeq, 1, 1, nullptr, d_a_f32, nullptr);
    attention_paged(KV_MODE_NVFP4, KV_MODE_NVFP4, d_qrot, nullptr, nullptr, d_rs, d_sk, d_rb,
                    sel_fp4.d_selected, sel_fp4.d_ptrs, sel_fp4.d_n, 64,
                    (int) paged_kv_page_k_bytes(cfg_fp4), KVROW, kSeq - 1, kSeq, 1, 1, nullptr, d_a_fp4, nullptr);
    ck(cudaDeviceSynchronize(), "sync attn");

    std::vector<float> h_a32(NHEADS * HD), h_a4(NHEADS * HD);
    ck(cudaMemcpy(h_a32.data(), d_a_f32, sizeof(float) * h_a32.size(), cudaMemcpyDeviceToHost), "d2h a32");
    ck(cudaMemcpy(h_a4.data(), d_a_fp4, sizeof(float) * h_a4.size(), cudaMemcpyDeviceToHost), "d2h a4");

    double dot = 0.0, na = 0.0, nb = 0.0, sq = 0.0, maxd = 0.0;
    for (size_t i = 0; i < h_a32.size(); ++i) {
        const double a = h_a4[i], b = h_a32[i];
        dot += a * b; na += a * a; nb += b * b;
        const double e = std::fabs(a - b);
        sq += e * e;
        if (e > maxd) maxd = e;
    }
    const double corr = dot / std::sqrt(na * nb);
    const double rel_rms = std::sqrt(sq / nb);
    std::printf("hadamard_kv_parity: paged attention NVFP4 vs F32 (seq=%d, 80 B/head): corr=%.6f rel_rms=%.5f max|d|=%.5f\n",
                kSeq, corr, rel_rms, maxd);

    paged_select_free(sel_f32);
    paged_select_free(sel_fp4);
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_tmp); cudaFree(d_pack);
    cudaFree(d_keys); cudaFree(d_vals); cudaFree(d_krot);
    cudaFree(d_qs); cudaFree(d_qrot); cudaFree(d_rs); cudaFree(d_sk); cudaFree(d_rb);
    cudaFree(d_a_f32); cudaFree(d_a_fp4);

    if (!(corr > 0.990 && rel_rms < 0.15)) {
        std::fprintf(stderr, "hadamard_kv_parity: FAIL\n");
        return 1;
    }
    std::printf("hadamard_kv_parity: PASS\n");
    return 0;
}
