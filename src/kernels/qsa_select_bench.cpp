#include <cstring>
// src/kernels/qsa_select_bench.cpp - the prompt path's QSA selection (qsa_select.hpp) timed per stage, block scores
// (the warp kernel and the fast one: tensor cores, or the FP32 tiled kernel on CUDA below sm_80) and top-k, for a batch of consecutive queries at a given context, and
// the two scorers compared: score difference and how many selections differ (GPU, synthetic, no model).
// Usage: qsa_select_bench [context=131072] [queries=256] [reps=10] [capacity_cells]
// capacity_cells (the engine's --max-context): the score buffers and the top-k dispatch follow the CAPACITY
// (max_blocks = capacity / 4 + 2), the work follows the context. Default: capacity = context (max_blocks = ctx / 4 + 1).
#include "slender/kernels/bf16_bits.hpp"
#include "slender/kernels/bf16_gemv.hpp"
#include "slender/kernels/native_qsa_indexer.hpp"
#include "slender/kernels/native_rope.hpp"
#include "slender/kernels/qsa.hpp"
#include "slender/kernels/qsa_select.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = slender::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T) + 64), "malloc");
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}
}  // namespace

int main(int argc, char** argv) {
    const int64_t ctx = argc > 1 ? std::atoll(argv[1]) : 131072;
    const int64_t nq = argc > 2 ? std::atoll(argv[2]) : 256;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 10;
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t capacity = argc > 4 ? std::atoll(argv[4]) : 0;
    const int64_t max_blocks = capacity > 0 ? capacity / 4 + 2 : ctx / 4 + 1, cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    // keys with a shared direction plus noise, so the scores have a spread like a real indexer's
    std::vector<float> dir(128), pooled((size_t) (max_blocks * 128)), dead(128), q((size_t) (nq * 512));
    for (auto& x : dir) x = nd(rng);
    for (int64_t b = 0; b < max_blocks; ++b) {
        const float a = nd(rng);
        for (int d = 0; d < 128; ++d) pooled[(size_t) (b * 128 + d)] = 0.5f * a * dir[d] + nd(rng);
    }
    for (auto& x : dead) x = nd(rng);
    for (int64_t i = 0; i < nq; ++i)
        for (int d = 0; d < 512; ++d) q[(size_t) (i * 512 + d)] = 0.2f * dir[d % 128] + 0.1f * nd(rng);
    std::vector<int32_t> steps((size_t) (nq * k::kStepCount));
    for (int64_t i = 0; i < nq; ++i) {   // qsa_step_fill's arithmetic (kept here so the bench links only qsa_select)
        int32_t* st = steps.data() + i * k::kStepCount;
        const int64_t pos = ctx - nq + i;
        st[k::kStepPos] = (int32_t) pos;
        st[k::kStepNKv] = (int32_t) (pos + 1);
        st[k::kStepNBid] = (int32_t) ((pos + 1) / s.idx_block);
        st[k::kStepWidth] = (int32_t) k::qsa_selection_width(pos + 1, s);
    }
    const float* d_pooled = up(pooled);
    const float* d_dead = up(dead);
    const float* d_q = up(q);
    const int32_t* d_steps = up(steps);
    float *sc_old = nullptr, *sc_new = nullptr;
    int32_t *ids_old = nullptr, *ids_new = nullptr;
    ck(cudaMalloc(&sc_old, (size_t) (nq * max_blocks) * 4), "malloc");
    ck(cudaMalloc(&sc_new, (size_t) (nq * max_blocks) * 4), "malloc");
    ck(cudaMalloc(&ids_old, (size_t) (nq * cap) * 4), "malloc");
    ck(cudaMalloc(&ids_new, (size_t) (nq * cap) * 4), "malloc");
    const int64_t active = steps[(size_t) ((nq - 1) * k::kStepCount + k::kStepNBid)] + 1;
    if (std::getenv("QSA_BENCH_PROLOGUE")) {
        // Pillar L02: 0-ULP parity + timing of fused 2-launch indexer prologue vs 4-launch baseline.
        const int64_t N = 2048, ID = 128, IQ = 4, R = 4, max_cells = std::max<int64_t>(ctx + 16, 4096);
        const int n_tok = (int) std::max<int64_t>(1, std::min<int64_t>(nq, 8));
        const bool mtp_share = std::getenv("QSA_BENCH_MTP_SHARE") != nullptr;
        const int n_q = mtp_share ? 1 : n_tok;
        std::vector<float> hx((size_t) (n_tok * N)), hgn_q(ID), hgn_k(ID);
        std::vector<uint16_t> hwiq((size_t) (IQ * ID * N)), hwik((size_t) (ID * N));
        for (auto& v : hx) v = nd(rng);
        for (auto& v : hgn_q) v = 1.0f + 0.1f * nd(rng);
        for (auto& v : hgn_k) v = 1.0f + 0.1f * nd(rng);
        for (auto& v : hwiq) v = k::bf16_from_f32(0.05f * nd(rng));
        for (auto& v : hwik) v = k::bf16_from_f32(0.05f * nd(rng));
        std::vector<int32_t> hqpos((size_t) (n_q * IQ)), hkpos((size_t) (n_tok * k::kStepCount), 0);
        const int32_t base_pos = (int32_t) std::max<int64_t>(0, ctx - n_tok);
        for (int t = 0; t < n_q; ++t)
            for (int h = 0; h < IQ; ++h) hqpos[(size_t) (t * IQ + h)] = base_pos + t;
        for (int t = 0; t < n_tok; ++t) hkpos[(size_t) (t * k::kStepCount + k::kStepPos)] = base_pos + t;

        float *dx = up(hx), *dgn_q = up(hgn_q), *dgn_k = up(hgn_k);
        uint16_t *dwiq = up(hwiq), *dwik = up(hwik);
        int32_t *dqpos = up(hqpos), *dkpos = up(hkpos);
        float *dq_ref = nullptr, *dk_ref = nullptr, *dq_fus = nullptr, *dk_fus = nullptr;
        ck(cudaMalloc(&dq_ref, (size_t) (n_q * IQ * ID) * 4), "malloc");
        ck(cudaMalloc(&dk_ref, (size_t) (n_tok * ID) * 4), "malloc");
        ck(cudaMalloc(&dq_fus, (size_t) (n_q * IQ * ID) * 4), "malloc");
        ck(cudaMalloc(&dk_fus, (size_t) (n_tok * ID) * 4), "malloc");

        const size_t tail_n = (size_t) ((R - 1) * ID), pool_n = (size_t) ((max_cells / R + 2) * ID);
        std::vector<float> htail(tail_n), hdead(ID);
        for (auto& v : htail) v = 0.5f * nd(rng);
        for (auto& v : hdead) v = 0.5f * nd(rng);
        auto make_state = [&]() {
            k::QsaIndexerBuffers b{};
            b.tail = up(htail);
            b.dead = up(hdead);
            ck(cudaMalloc(&b.pooled, pool_n * 4), "malloc pooled");
            ck(cudaMemset(b.pooled, 0, pool_n * 4), "zero pooled");
            ck(cudaMalloc(&b.block_pos, 16), "malloc bp");
            ck(cudaMemset(b.block_pos, 0, 16), "zero bp");
            b.pooled_fp16 = false;
            return b;
        };
        k::QsaIndexerBuffers br = make_state(), bf = make_state();
        float* dsnap_ref = nullptr;
        float* dsnap_fus = nullptr;
        ck(cudaMalloc(&dsnap_ref, tail_n * 4), "malloc snap");
        ck(cudaMalloc(&dsnap_fus, tail_n * 4), "malloc snap");
        cudaStream_t st = nullptr;
        ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
        k::RopeScaling rs{};
        rs.freq_base = k::qsa_freq_base();
        const float eps = k::qsa_rms_eps();

        // Baseline 4 launches (+ tail snap copy)
        if (n_tok == 1) k::bf16_gemv_fp32_mmvf(dx, dwik, dk_ref, N, ID, st);
        else k::bf16_gemv_fp32_mmvf_multi(dx, N, dwik, dk_ref, ID, N, ID, n_tok, st);
        ck(cudaMemcpyAsync(dsnap_ref, br.tail, tail_n * 4, cudaMemcpyDeviceToDevice, st), "snap");
        k::native_qsa_indexer_append_steps(dk_ref, dkpos + k::kStepPos, k::kStepCount, n_tok, 0, dgn_k, eps, br, s, max_cells, rs, st);
        if (n_q == 1) k::bf16_gemv_fp32_mmvf(dx, dwiq, dq_ref, N, IQ * ID, st);
        else k::bf16_gemv_fp32_mmvf_multi(dx, N, dwiq, dq_ref, IQ * ID, N, IQ * ID, n_q, st);
        k::native_qsa_rms_norm_rope(dq_ref, (int) ID, dgn_q, dq_ref, n_q * (int) IQ, (int) ID, (int) s.n_rot, eps, rs, dqpos, st);

        // Fused 2 launches
        if (!k::qsa_idx_qk_proj_bf16(dx, N, dwiq, dwik, dq_fus, dk_fus, N, n_q, n_tok, st) ||
            !k::qsa_idx_prep_append(dq_fus, dgn_q, dqpos, n_q, dk_fus, dkpos + k::kStepPos, k::kStepCount, n_tok, 0,
                                    dgn_k, eps, bf, dsnap_fus, s, max_cells, rs, st)) {
            std::fprintf(stderr, "FAIL: fused prologue declined\n");
            return 2;
        }
        ck(cudaStreamSynchronize(st), "sync prologue");

        auto eq_buf = [](const void* a, const void* b, size_t bytes) {
            std::vector<uint8_t> ha(bytes), hb(bytes);
            ck(cudaMemcpy(ha.data(), a, bytes, cudaMemcpyDeviceToHost), "d2h a");
            ck(cudaMemcpy(hb.data(), b, bytes, cudaMemcpyDeviceToHost), "d2h b");
            return std::memcmp(ha.data(), hb.data(), bytes) == 0;
        };
        const bool ok_q = eq_buf(dq_ref, dq_fus, (size_t) (n_q * IQ * ID) * 4);
        const bool ok_k = eq_buf(dk_ref, dk_fus, (size_t) (n_tok * ID) * 4);
        const bool ok_t = eq_buf(br.tail, bf.tail, tail_n * 4);
        const bool ok_d = eq_buf(br.dead, bf.dead, (size_t) ID * 4);
        const bool ok_p = eq_buf(br.pooled, bf.pooled, pool_n * 4);
        const bool ok_s = eq_buf(dsnap_ref, dsnap_fus, tail_n * 4);
        const bool ok_bp = eq_buf(br.block_pos, bf.block_pos, 4);
        const bool ok = ok_q && ok_k && ok_t && ok_d && ok_p && ok_s && ok_bp;

        cudaEvent_t a0, a1;
        cudaEventCreate(&a0); cudaEventCreate(&a1);
        auto timed_p = [&](auto f) {
            cudaEventRecord(a0, st);
            for (int r = 0; r < reps; ++r) f();
            cudaEventRecord(a1, st);
            ck(cudaEventSynchronize(a1), "sync");
            float ms = 0; cudaEventElapsedTime(&ms, a0, a1);
            return ms / (float) reps;
        };
        const float t_ref = timed_p([&] {
            if (n_tok == 1) k::bf16_gemv_fp32_mmvf(dx, dwik, dk_ref, N, ID, st);
            else k::bf16_gemv_fp32_mmvf_multi(dx, N, dwik, dk_ref, ID, N, ID, n_tok, st);
            k::native_qsa_indexer_append_steps(dk_ref, dkpos + k::kStepPos, k::kStepCount, n_tok, 0, dgn_k, eps, br, s, max_cells, rs, st);
            if (n_q == 1) k::bf16_gemv_fp32_mmvf(dx, dwiq, dq_ref, N, IQ * ID, st);
            else k::bf16_gemv_fp32_mmvf_multi(dx, N, dwiq, dq_ref, IQ * ID, N, IQ * ID, n_q, st);
            k::native_qsa_rms_norm_rope(dq_ref, (int) ID, dgn_q, dq_ref, n_q * (int) IQ, (int) ID, (int) s.n_rot, eps, rs, dqpos, st);
        });
        const float t_fus = timed_p([&] {
            k::qsa_idx_qk_proj_bf16(dx, N, dwiq, dwik, dq_fus, dk_fus, N, n_q, n_tok, st);
            k::qsa_idx_prep_append(dq_fus, dgn_q, dqpos, n_q, dk_fus, dkpos + k::kStepPos, k::kStepCount, n_tok, 0,
                                   dgn_k, eps, bf, nullptr, s, max_cells, rs, st);
        });
        std::printf("%s fused prologue (n_q=%d n_k=%d pos=%d): 4-launch %.3f us -> 2-launch %.3f us (%.2fx) "
                    "[q=%d k=%d tail=%d dead=%d pooled=%d snap=%d bp=%d]\n",
                    ok ? "PASS" : "FAIL", n_q, n_tok, base_pos, t_ref * 1e3f, t_fus * 1e3f, t_ref / t_fus,
                    (int) ok_q, (int) ok_k, (int) ok_t, (int) ok_d, (int) ok_p, (int) ok_s, (int) ok_bp);
        return ok ? 0 : 1;
    }
    if (std::getenv("QSA_BENCH_DECODE_2LAUNCH")) {
        // Pillar L02: 0-ULP memcmp == 0 parity + CUDA Graph capture/replay + A/B timing at L=50K/150K.
        cudaStream_t st = nullptr;
        ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
        k::qsa_block_scores(d_pooled, d_dead, d_q, d_steps, nq, max_blocks, s, sc_old, st, -1);
        k::qsa_block_topk_ref(sc_old, d_steps, nq, max_blocks, cap, s, ids_old, st);
        ck(cudaMemsetAsync(ids_new, 0xff, (size_t) (nq * cap) * 4, st), "memset ids_new");
        if (!k::qsa_select_decode_2launch(d_pooled, d_dead, d_q, d_steps, nq, max_blocks, cap, s, sc_new, ids_new, st, false)) {
            std::fprintf(stderr, "FAIL: qsa_select_decode_2launch declined\n");
            return 2;
        }
        ck(cudaStreamSynchronize(st), "sync 2launch");
        std::vector<int32_t> ha((size_t) (nq * cap)), hb(ha.size());
        ck(cudaMemcpy(ha.data(), ids_old, ha.size() * 4, cudaMemcpyDeviceToHost), "down old");
        ck(cudaMemcpy(hb.data(), ids_new, hb.size() * 4, cudaMemcpyDeviceToHost), "down 2launch");
        int64_t exact = 0;
        for (int64_t i = 0; i < nq; ++i) {
            const int64_t w = steps[(size_t) (i * k::kStepCount + k::kStepWidth)];
            exact += (std::memcmp(ha.data() + i * cap, hb.data() + i * cap, (size_t) w * 4) == 0);
        }

        // Verify CUDA Graph capture + 5 replays (proves zero cudaMemsetAsync + clean d_hist reset!).
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin capture");
        k::qsa_select_decode_2launch(d_pooled, d_dead, d_q, d_steps, nq, max_blocks, cap, s, sc_new, ids_new, st, false);
        ck(cudaStreamEndCapture(st, &graph), "end capture");
        size_t num_nodes = 0;
        ck(cudaGraphGetNodes(graph, nullptr, &num_nodes), "get nodes");
        ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");
        int64_t graph_exact = 0;
        for (int rep = 0; rep < 5; ++rep) {
            ck(cudaMemsetAsync(ids_new, 0xee, (size_t) (nq * cap) * 4, st), "poison ids_new");
            ck(cudaGraphLaunch(exec, st), "graph launch");
        }
        ck(cudaStreamSynchronize(st), "sync graph");
        ck(cudaMemcpy(hb.data(), ids_new, hb.size() * 4, cudaMemcpyDeviceToHost), "down graph");
        for (int64_t i = 0; i < nq; ++i) {
            const int64_t w = steps[(size_t) (i * k::kStepCount + k::kStepWidth)];
            graph_exact += (std::memcmp(ha.data() + i * cap, hb.data() + i * cap, (size_t) w * 4) == 0);
        }

        cudaEvent_t a0, a1;
        cudaEventCreate(&a0); cudaEventCreate(&a1);
        auto timed_s = [&](auto f) {
            cudaEventRecord(a0, st);
            for (int r = 0; r < reps; ++r) f();
            cudaEventRecord(a1, st);
            ck(cudaEventSynchronize(a1), "sync");
            float ms = 0; cudaEventElapsedTime(&ms, a0, a1);
            return ms / (float) reps;
        };
        const float t_base = timed_s([&] {
            k::qsa_block_scores(d_pooled, d_dead, d_q, d_steps, nq, max_blocks, s, sc_old, st, -1);
            k::qsa_block_topk(sc_old, d_steps, nq, max_blocks, cap, s, ids_old, st);
        });
        const float t_2l = timed_s([&] {
            k::qsa_select_decode_2launch(d_pooled, d_dead, d_q, d_steps, nq, max_blocks, cap, s, sc_new, ids_new, st, false);
        });
        const float t_2l_g = timed_s([&] { ck(cudaGraphLaunch(exec, st), "graph launch"); });
        const bool ok = (exact == nq) && (graph_exact == nq) && (num_nodes == 2);
        std::printf("%s decode 2-launch ctx %lld, %lld queries: scores+topk %.3f ms -> 2-launch %.3f ms (graph %.3f ms, %.2fx, %zu nodes), "
                    "0-ULP memcmp identical %lld/%lld (graph %lld/%lld)\n",
                    ok ? "PASS" : "FAIL", (long long) ctx, (long long) nq, t_base, t_2l, t_2l_g, t_base / t_2l,
                    num_nodes, (long long) exact, (long long) nq, (long long) graph_exact, (long long) nq);
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        cudaStreamDestroy(st);
        return ok ? 0 : 1;
    }
    if (std::getenv("QSA_BENCH_DECODE_SPLIT")) {
        uint16_t* d_split = nullptr;
        float* d_eps = nullptr;
        ck(cudaMalloc(&d_split, (size_t) (max_blocks * 256) * sizeof(uint16_t)), "malloc split");
        ck(cudaMalloc(&d_eps, (size_t) (nq * max_blocks) * sizeof(float)), "malloc eps");
        k::qsa_pooled_pack_bitplane(d_pooled, d_split, max_blocks, s, nullptr);
        k::qsa_block_scores(d_pooled, d_dead, d_q, d_steps, nq, max_blocks, s, sc_old, nullptr, -1);
        k::qsa_block_topk(sc_old, d_steps, nq, max_blocks, cap, s, ids_old, nullptr);
        ck(cudaMemset(ids_new, 0xff, (size_t) (nq * cap) * 4), "memset ids_new");
        if (!k::qsa_select_decode_bitplane(d_split, d_dead, d_q, d_steps, nq, max_blocks, cap, s, sc_new, d_eps,
                                           ids_new, nullptr)) {
            std::fprintf(stderr, "qsa_select_decode_bitplane declined\n");
            return 2;
        }
        ck(cudaDeviceSynchronize(), "sync decode split");
        std::vector<int32_t> ha((size_t) (nq * cap)), hb(ha.size());
        ck(cudaMemcpy(ha.data(), ids_old, ha.size() * 4, cudaMemcpyDeviceToHost), "down old");
        ck(cudaMemcpy(hb.data(), ids_new, hb.size() * 4, cudaMemcpyDeviceToHost), "down split");
        int64_t exact = 0;
        for (int64_t i = 0; i < nq; ++i) {
            const int64_t w = steps[(size_t) (i * k::kStepCount + k::kStepWidth)];
            exact += (std::memcmp(ha.data() + i * cap, hb.data() + i * cap, (size_t) w * 4) == 0);
        }
        cudaEvent_t a0, a1;
        cudaEventCreate(&a0); cudaEventCreate(&a1);
        auto timed_d = [&](auto f) {
            cudaEventRecord(a0);
            for (int r = 0; r < reps; ++r) f();
            cudaEventRecord(a1); cudaEventSynchronize(a1);
            float ms = 0; cudaEventElapsedTime(&ms, a0, a1);
            return ms / (float) reps;
        };
        const float t_ref = timed_d([&] {
            k::qsa_block_scores(d_pooled, d_dead, d_q, d_steps, nq, max_blocks, s, sc_old, nullptr, -1);
            k::qsa_block_topk(sc_old, d_steps, nq, max_blocks, cap, s, ids_old, nullptr);
        });
        const float t_bp = timed_d([&] {
            k::qsa_select_decode_bitplane(d_split, d_dead, d_q, d_steps, nq, max_blocks, cap, s, sc_new, d_eps,
                                          ids_new, nullptr);
        });
        std::printf("%s decode bitplane ctx %lld, %lld queries: scores+topk %.3f -> %.3f ms (%.2fx), "
                    "0-ULP memcmp identical %lld/%lld\n",
                    exact == nq ? "PASS" : "FAIL", (long long) ctx, (long long) nq, t_ref, t_bp, t_ref / t_bp,
                    (long long) exact, (long long) nq);
        cudaFree(d_split); cudaFree(d_eps);
        return exact == nq ? 0 : 1;
    }
    if (std::getenv("QSA_BENCH_DECODE")) {   // a decode window's call: no block count (block_scores_multi_kernel)
        auto run_dec = [&] { k::qsa_block_scores(d_pooled, d_dead, d_q, d_steps, nq, max_blocks, s, sc_old, nullptr, -1); };
        run_dec();
        ck(cudaDeviceSynchronize(), "sync");
        cudaEvent_t a0, a1;
        cudaEventCreate(&a0); cudaEventCreate(&a1);
        cudaEventRecord(a0);
        for (int r = 0; r < reps; ++r) run_dec();
        cudaEventRecord(a1); cudaEventSynchronize(a1);
        float ms = 0; cudaEventElapsedTime(&ms, a0, a1);
        std::vector<float> h((size_t) (nq * max_blocks));
        ck(cudaMemcpy(h.data(), sc_old, h.size() * 4, cudaMemcpyDeviceToHost), "down");
        unsigned long long x = 1469598103934665603ull;
        for (int64_t i = 0; i < nq; ++i) {
            const int64_t nbid = steps[(size_t) (i * k::kStepCount + k::kStepNBid)];
            for (int64_t j = 0; j <= nbid; ++j) { uint32_t u; std::memcpy(&u, &h[(size_t) (i * max_blocks + j)], 4); x = (x ^ u) * 1099511628211ull; }
        }
        const double gb = (double) active * 512.0 / 1e9;
        std::printf("decode scores ctx %lld, %lld queries: %.1f us (%.0f GB/s of pooled keys), hash %016llx\n", (long long) ctx,
                    (long long) nq, 1e3 * ms / reps, gb / (ms / reps / 1e3), x);
        return 0;
    }
    auto run_old = [&] { k::qsa_block_scores(d_pooled, d_dead, d_q, d_steps, nq, max_blocks, s, sc_old, nullptr, active); };
    // a device without the tensor-core scorer (HIP other than gfx12): time the warp scorer and the top-k only
    const bool have_tc = k::qsa_block_scores_tc(d_pooled, d_dead, d_q, d_steps, 1, max_blocks, s, sc_new, nullptr, active);
    auto run_new = [&] {
        if (!k::qsa_block_scores_tc(d_pooled, d_dead, d_q, d_steps, nq, max_blocks, s, sc_new, nullptr, active)) {
            std::fprintf(stderr, "tc scorer refused\n");
            std::exit(2);
        }
    };
    run_old();
    if (have_tc) run_new();
    else ck(cudaMemcpy(sc_new, sc_old, (size_t) (nq * max_blocks) * 4, cudaMemcpyDeviceToDevice), "copy");
    k::qsa_block_topk_ref(sc_old, d_steps, nq, max_blocks, cap, s, ids_old, nullptr);
    k::qsa_block_topk(sc_new, d_steps, nq, max_blocks, cap, s, ids_new, nullptr, active);
    int32_t* ids_reg = nullptr;   // the register top-k on the OLD scores: must equal the reference exactly
    ck(cudaMalloc(&ids_reg, (size_t) (nq * cap) * 4), "malloc");
    k::qsa_block_topk(sc_old, d_steps, nq, max_blocks, cap, s, ids_reg, nullptr, active);
    ck(cudaDeviceSynchronize(), "warm");
    // compare
    std::vector<float> a((size_t) (nq * max_blocks)), b(a.size());
    std::vector<int32_t> ia((size_t) (nq * cap)), ib(ia.size());
    ck(cudaMemcpy(a.data(), sc_old, a.size() * 4, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(b.data(), sc_new, b.size() * 4, cudaMemcpyDeviceToHost), "down");
    if (std::getenv("QSA_BENCH_HASH")) {   // the fast scorer's bytes (compare SLENDER_SELECT_SIMT=1 and =2)
        unsigned long long h = 1469598103934665603ull;
        for (int64_t i = 0; i < nq; ++i) {
            const int64_t nbid = steps[(size_t) (i * k::kStepCount + k::kStepNBid)];
            for (int64_t j = 0; j < nbid; ++j) {
                uint32_t u;
                std::memcpy(&u, &b[(size_t) (i * max_blocks + j)], 4);
                h = (h ^ u) * 1099511628211ull;
            }
        }
        std::printf("fast scores hash %016llx\n", h);
    }
    ck(cudaMemcpy(ia.data(), ids_old, ia.size() * 4, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(ib.data(), ids_new, ib.size() * 4, cudaMemcpyDeviceToHost), "down");
    std::vector<int32_t> ir(ia.size());
    ck(cudaMemcpy(ir.data(), ids_reg, ir.size() * 4, cudaMemcpyDeviceToHost), "down");
    int64_t reg_same = 0;
    for (int64_t i = 0; i < nq; ++i) {
        const int64_t w = steps[(size_t) (i * k::kStepCount + k::kStepWidth)];
        reg_same += std::equal(ia.begin() + i * cap, ia.begin() + i * cap + w, ir.begin() + i * cap);
    }
    double max_rel = 0, sum_rel = 0, n_rel = 0;
    int64_t same_sel = 0, cells_diff = 0, cells_all = 0;
    for (int64_t i = 0; i < nq; ++i) {
        const int32_t* st = steps.data() + i * k::kStepCount;
        for (int64_t j = 0; j <= st[k::kStepNBid]; ++j) {
            const double x = a[(size_t) (i * max_blocks + j)], y = b[(size_t) (i * max_blocks + j)];
            const double r = std::fabs(x - y) / std::max(1e-6, std::fabs(x));
            max_rel = std::max(max_rel, r);
            sum_rel += r;
            n_rel += 1;
        }
        const int64_t w = st[k::kStepWidth];
        std::vector<int32_t> x(ia.begin() + i * cap, ia.begin() + i * cap + w), y(ib.begin() + i * cap, ib.begin() + i * cap + w);
        same_sel += x == y;
        std::vector<int32_t> d;
        std::set_symmetric_difference(x.begin(), x.end(), y.begin(), y.end(), std::back_inserter(d));
        cells_diff += (int64_t) d.size() / 2;
        cells_all += w;
    }
    // accuracy against an FP64 host reference on a sample (blocks below n_bid; the tail block is the warp kernel's own
    // arithmetic in both scorers). Gate, as the prompt-attention harness's: the scorer under test is no worse than 4x
    // the warp kernel's error, floored at 1e-5 of the score scale.  The floor is the fast scorer's own: measured against the FP64
    // reference it sits at 1.0e-6 of the scale (RTX 5070 sm_120, ctx 32K: 0.99e-6, which a 1e-6 floor failed by rounding; 131K: 0.97e-6)
    // against the warp kernel's 7e-8, i.e. FP32-accumulated TF32-split products; 1e-5 keeps ten times that margin and is still
    // two orders below a plain single-TF32 product (~1e-3), which is the error this gate exists to catch.
    double err_old = 0, err_new = 0, scale = 0;
    {
        std::mt19937 srng(11);
        const int64_t nqs = std::min<int64_t>(nq, 32);
        for (int64_t qs = 0; qs < nqs; ++qs) {
            const int64_t i = qs * nq / nqs;
            const int64_t nbid = steps[(size_t) (i * k::kStepCount + k::kStepNBid)];
            if (nbid <= 0) continue;
            for (int sidx = 0; sidx < 1024; ++sidx) {
                const int64_t j = sidx < 64 ? std::min<int64_t>(nbid - 1, sidx) : (int64_t) (srng() % (uint64_t) nbid);
                double ref = 0;
                for (int h = 0; h < 4; ++h) {
                    double d = 0;
                    for (int c = 0; c < 128; ++c) d += (double) q[(size_t) (i * 512 + h * 128 + c)] * (double) pooled[(size_t) (j * 128 + c)];
                    ref += d > 0 ? d : 0;
                }
                scale = std::max(scale, std::fabs(ref));
                err_old = std::max(err_old, std::fabs(ref - (double) a[(size_t) (i * max_blocks + j)]));
                err_new = std::max(err_new, std::fabs(ref - (double) b[(size_t) (i * max_blocks + j)]));
            }
        }
    }
    const bool acc_ok = !have_tc || err_new <= std::max(4.0 * err_old, 1e-5 * scale);
    // time
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    auto timed = [&](auto f) {
        cudaEventRecord(e0);
        for (int r = 0; r < reps; ++r) f();
        cudaEventRecord(e1);
        ck(cudaEventSynchronize(e1), "time");
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        return ms / reps;
    };
    const float t_old = timed(run_old), t_new = have_tc ? timed(run_new) : t_old;
    const float t_tk = timed([&] { k::qsa_block_topk_ref(sc_old, d_steps, nq, max_blocks, cap, s, ids_old, nullptr); });
    const float t_tk2 = timed([&] { k::qsa_block_topk(sc_old, d_steps, nq, max_blocks, cap, s, ids_reg, nullptr, active); });
    std::printf("top-k %.3f -> %.3f ms (%.1fx), register top-k identical to the reference %lld/%lld\n", t_tk, t_tk2,
                t_tk / t_tk2, (long long) reg_same, (long long) nq);
    std::printf("%s accuracy vs FP64 (score scale %.3g): warp kernel max err %.3g, fast scorer max err %.3g (%.2g of scale)\n",
                !have_tc ? "SKIP" : acc_ok ? "PASS" : "FAIL", scale, err_old, err_new, scale > 0 ? err_new / scale : 0.0);
    if (!have_tc) std::printf("fast scorer not available on this device: warp scorer %.3f ms, top-k %.3f ms (%.0f%% of the two)\n", t_old, t_tk2, 100.0 * t_tk2 / (t_old + t_tk2));
    std::printf("ctx %lld, %lld queries x %lld blocks: scores %.3f -> %.3f ms (%.1fx), top-k %.3f ms; score rel diff "
                "mean %.2g max %.2g; selections identical %lld/%lld, cells differing %.4f%%\n", (long long) ctx,
                (long long) nq, (long long) active, t_old, t_new, t_old / t_new, t_tk, sum_rel / std::max(1.0, n_rel),
                max_rel, (long long) same_sel, (long long) nq, cells_all ? 100.0 * (double) cells_diff / (double) cells_all : 0.0);
    std::fflush(stdout);

    bool p1_ok = true;
    if (k::qsa_select_1pass_on()) {
        const uint64_t kbytes = k::qsa_select_1pass_key_bytes(active);
        const uint64_t bbytes = k::qsa_select_1pass_batch_bytes(nq);
        void *d_kscr = nullptr, *d_bscr = nullptr;
        int32_t* ids_p1 = nullptr;
        ck(cudaMalloc(&d_kscr, kbytes + 256), "malloc kscr");
        ck(cudaMalloc(&d_bscr, bbytes + 256), "malloc bscr");
        ck(cudaMalloc(&ids_p1, (size_t) (nq * cap) * 4), "malloc ids_p1");
        ck(cudaMemset(ids_p1, 0xff, (size_t) (nq * cap) * 4), "memset ids_p1");
        if (!k::qsa_select_1pass_pack_keys(d_pooled, active, d_kscr, kbytes, nullptr, false) ||
            !k::qsa_select_1pass(d_pooled, d_dead, d_q, d_steps, nq, active, cap, s, ids_p1, d_kscr, kbytes, d_bscr,
                                 bbytes, nullptr, active, false)) {
            std::fprintf(stderr, "FAIL: qsa_select_1pass declined\n");
            p1_ok = false;
        } else {
            ck(cudaDeviceSynchronize(), "sync p1");
            std::vector<int32_t> ip1((size_t) (nq * cap));
            ck(cudaMemcpy(ip1.data(), ids_p1, ip1.size() * 4, cudaMemcpyDeviceToHost), "down p1");
            int64_t p1_exact = 0;
            for (int64_t i = 0; i < nq; ++i) {
                const int64_t w = steps[(size_t) (i * k::kStepCount + k::kStepWidth)];
                p1_exact += (std::memcmp(ia.data() + i * cap, ip1.data() + i * cap, (size_t) w * 4) == 0);
            }
            p1_ok = (p1_exact == nq);
            const float t_p1 = timed([&] {
                k::qsa_select_1pass(d_pooled, d_dead, d_q, d_steps, nq, active, cap, s, ids_p1, d_kscr, kbytes, d_bscr,
                                    bbytes, nullptr, active, false);
            });
            const float t_pack = timed([&] {
                k::qsa_select_1pass_pack_keys(d_pooled, active, d_kscr, kbytes, nullptr, false);
            });
            std::printf("%s 1-pass fused vs exact FP32 (scores+topk %.3f ms -> fused %.3f ms, %.2fx; pack_keys %.3f ms): "
                        "0-ULP memcmp identical %lld/%lld\n",
                        p1_ok ? "PASS" : "FAIL", t_new + t_tk2, t_p1, (t_new + t_tk2) / t_p1, t_pack,
                        (long long) p1_exact, (long long) nq);
        }
        cudaFree(d_kscr); cudaFree(d_bscr); cudaFree(ids_p1);
    }
    return acc_ok && reg_same == nq && p1_ok ? 0 : 1;
}
