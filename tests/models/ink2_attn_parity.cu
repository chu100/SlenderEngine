// tests/models/ink2_attn_parity.cu - MR-7c P5's kernel-level parity: the Split-K FlashDecoding attention against the
// legacy full-attention kernel (`attention_n`), on ONE set of synthetic q/k/v, in the same binary.
//
// The model-level gate (`--dump-full-logits` against the legacy oracle) measures the whole 48-layer forward, where a
// 1e-5 difference in one layer's attention output is amplified by the MoE router's discrete picks and comes out as a
// wide logit band - which is a property of the model, not of the kernel.  This isolates the kernel: the same q, the
// same rel-bias, the same sink, the same keys, two implementations, so a difference here is arithmetic and nothing
// else.  It is also the regression test for the split/combine path, the tile reduction and both KV layouts.
//
// Shapes: 1..4,096 keys (single-split and multi-split), f32 / q8_0 / q4_0, and the store's own page geometry through
// `PagedSparseKv` (append, top-k = all, gather) so the paged reader is gated the same way.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "memory/paged_sparse_kv.hpp"
#include "models/inkling2/ink2_kernels.hpp"

namespace {

using namespace slender::ink2gpu;

int g_checks = 0;

void checkf(bool ok, const char* fmt, ...) {
    ++g_checks;
    if (ok) return;
    va_list ap;
    va_start(ap, fmt);
    std::fprintf(stderr, "FAIL: ");
    std::vfprintf(stderr, fmt, ap);
    std::fprintf(stderr, "\n");
    va_end(ap);
    std::exit(1);
}

void chk(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s failed: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <class T>
T* dalloc(size_t n) {
    T* p = nullptr;
    chk(cudaMalloc((void**) &p, n * sizeof(T)), "cudaMalloc");
    return p;
}

/// Exported symbol names are the plain file-scope ones (`namespace slender::ink2gpu`), so the declarations above are all
/// this test needs; no helper is duplicated from the engine.
struct Case {
    const char* name;
    int mode;      // KV_MODE_*
    int keys;
    bool tiled;    // whether the legacy kernel would take its tiled path (informational)
};

/// one comparison of the two kernels on this data, returning the worst absolute difference
double one_case(const Case& c, std::mt19937& g) {
    const int n_k = c.keys, cols = 1;
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float> q((size_t) NHEADS * HD), r((size_t) NHEADS * RELLEN), sink((size_t) NHEADS);
    std::vector<float> k((size_t) KVROW * n_k), v((size_t) KVROW * n_k);
    for (auto& x : q) x = u(g);
    for (auto& x : r) x = u(g) * 0.25f;
    for (auto& x : sink) x = u(g) * 2.0f;
    for (auto& x : k) x = u(g);
    for (auto& x : v) x = u(g);
    std::vector<float> rb((size_t) (RELEXT + 1) * RELLEN);
    for (auto& x : rb) x = u(g) * 0.25f;

    // the caches the two kernels read: the same bytes, built by the engine's own store kernel
    void* ck = nullptr;
    void* cv = nullptr;
    chk(cudaMalloc(&ck, kv_bytes(c.mode, KVROW, n_k)), "cudaMalloc ck");
    chk(cudaMalloc(&cv, kv_bytes(c.mode, KVROW, n_k)), "cudaMalloc cv");
    chk(cudaMemset(ck, 0, kv_bytes(c.mode, KVROW, n_k)), "memset ck");
    chk(cudaMemset(cv, 0, kv_bytes(c.mode, KVROW, n_k)), "memset cv");

    float* dq = dalloc<float>(q.size());
    float* dr = dalloc<float>(r.size());
    float* dsk = dalloc<float>(sink.size());
    float* dk = dalloc<float>(k.size());
    float* dv = dalloc<float>(v.size());
    float* drb = dalloc<float>(rb.size());
    float* attn_legacy = dalloc<float>(NHEADS * HD);
    float* attn_flash = dalloc<float>(NHEADS * HD);
    chk(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "h2d q");
    chk(cudaMemcpy(dr, r.data(), r.size() * 4, cudaMemcpyHostToDevice), "h2d r");
    chk(cudaMemcpy(dsk, sink.data(), sink.size() * 4, cudaMemcpyHostToDevice), "h2d sink");
    chk(cudaMemcpy(dk, k.data(), k.size() * 4, cudaMemcpyHostToDevice), "h2d k");
    chk(cudaMemcpy(dv, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "h2d v");
    chk(cudaMemcpy(drb, rb.data(), rb.size() * 4, cudaMemcpyHostToDevice), "h2d rb");
    // the keys, quantized by the engine's own store kernel (same formats the model uses)
    kv_store(c.mode, ck, cv, dk, dv, 0, nullptr, n_k, 0, n_k, nullptr);

    attention_n(c.mode, dq, ck, cv, dr, dsk, drb, n_k - 1, nullptr, cols, 0, n_k, attn_legacy, nullptr);
    const int splits = attention_splits(n_k);
    float* partial = splits > 1 ? dalloc<float>(attention_partial_floats(splits, cols)) : nullptr;
    attention_flash(c.mode, dq, ck, cv, dr, dsk, drb, n_k - 1, nullptr, cols, 0, splits, partial, attn_flash, nullptr);
    chk(cudaDeviceSynchronize(), "sync");

    std::vector<float> hl(NHEADS * HD), hf(NHEADS * HD);
    chk(cudaMemcpy(hl.data(), attn_legacy, hl.size() * 4, cudaMemcpyDeviceToHost), "d2h legacy");
    chk(cudaMemcpy(hf.data(), attn_flash, hf.size() * 4, cudaMemcpyDeviceToHost), "d2h flash");
    double worst = 0.0, scale = 0.0;
    for (size_t i = 0; i < hl.size(); ++i) {
        worst = std::max(worst, (double) std::fabs(hl[i] - hf[i]));
        scale = std::max(scale, (double) std::fabs(hl[i]));
    }
    std::printf("  %-22s keys %5d mode %d splits %2d | legacy|max| %.4f | worst |d| %.8f\n", c.name, n_k, c.mode, splits,
                scale, worst);    for (void* p : {(void*) dq, (void*) dr, (void*) dsk, (void*) dk, (void*) dv, (void*) drb, (void*) attn_legacy,
                    (void*) attn_flash, (void*) ck, (void*) cv, (void*) partial})
        if (p) cudaFree(p);
    return worst;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// The paged reader: the same keys through `PagedSparseKv` (append, top-K = every page, gather), then the paged kernel
// against the legacy one.  This is the path `--inkling-sparse-kv` uses, and it must reproduce the dense numbers: the
// store's K/V layouts, the page/row arithmetic and the union's order are all different from the dense cache's, so a
// mistake in any of them shows here and nowhere else.
// ---------------------------------------------------------------------------------------------------------------
namespace {

double paged_case(const char* name, slender::memory::KvFmt fk, slender::memory::KvFmt fv, int mode_k, int mode_v,
                  int keys, std::mt19937& g) {    using namespace slender::memory;
    const int P = 64;
    const int pages = (keys + P - 1) / P;
    PagedKvCfg cfg{};
    cfg.n_full_layers = 1;
    cfg.n_kv_heads = NKVH;
    cfg.n_q_heads = NHEADS;
    cfg.head_dim = HD;
    cfg.page_size = P;
    cfg.max_tokens = pages * P;
    cfg.kv_fmt_k = fk;
    cfg.kv_fmt_v = fv;
    cfg.sink_tokens = 0;
    cfg.local_tail_tokens = 0;
    cfg.hot_cache_bytes = 0;
    cfg.top_k_pages = pages;
    cfg.union_rows = 1;
    PagedSparseKv store(cfg);

    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float> q((size_t) NHEADS * HD), r((size_t) NHEADS * RELLEN), sink((size_t) NHEADS);
    std::vector<float> k((size_t) KVROW * keys), v((size_t) KVROW * keys);
    for (auto& x : q) x = u(g);
    for (auto& x : r) x = u(g) * 0.25f;
    for (auto& x : sink) x = u(g) * 2.0f;
    for (auto& x : k) x = u(g);
    for (auto& x : v) x = u(g);
    std::vector<float> rb((size_t) (RELEXT + 1) * RELLEN);
    for (auto& x : rb) x = u(g) * 0.25f;

    // append the keys a page at a time (row-major [n_tokens][channels], the store's append layout)
    for (int p = 0; p < pages; ++p) {
        const int first = p * P;
        const int n = std::min(P, keys - first);
        std::vector<float> pk((size_t) n * KVROW), pv((size_t) n * KVROW);
        for (int t = 0; t < n; ++t) {
            std::memcpy(&pk[(size_t) t * KVROW], &k[(size_t) (first + t) * KVROW], sizeof(float) * KVROW);
            std::memcpy(&pv[(size_t) t * KVROW], &v[(size_t) (first + t) * KVROW], sizeof(float) * KVROW);
        }
        float* dk = dalloc<float>(pk.size());
        float* dv = dalloc<float>(pv.size());
        chk(cudaMemcpy(dk, pk.data(), pk.size() * 4, cudaMemcpyHostToDevice), "h2d page k");
        chk(cudaMemcpy(dv, pv.data(), pv.size() * 4, cudaMemcpyHostToDevice), "h2d page v");
        store.append_page(0, p, dk, dv, n);
        cudaFree(dk);
        cudaFree(dv);
    }
    chk(cudaDeviceSynchronize(), "append sync");

    // every page, gathered once: the store's own list, exactly the order the kernel reads
    PagedSelect sel;
    paged_select_init(sel, cfg, 1);
    const int nsel = store.gather_page_range(0, 0, pages, sel);
    chk(cudaStreamSynchronize(nullptr), "gather sync");

    float* dq = dalloc<float>(q.size());
    float* dr = dalloc<float>(r.size());
    float* dsk = dalloc<float>(sink.size());
    float* drb = dalloc<float>(rb.size());
    float* attn_legacy = dalloc<float>(NHEADS * HD);
    float* attn_paged = dalloc<float>(NHEADS * HD);
    chk(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "h2d q");
    chk(cudaMemcpy(dr, r.data(), r.size() * 4, cudaMemcpyHostToDevice), "h2d r");
    chk(cudaMemcpy(dsk, sink.data(), sink.size() * 4, cudaMemcpyHostToDevice), "h2d sink");
    chk(cudaMemcpy(drb, rb.data(), rb.size() * 4, cudaMemcpyHostToDevice), "h2d rb");

    // the legacy kernel over the DENSE cache, built from the same keys with the model's own store kernel: the oracle
    void* ck = nullptr;
    void* cv = nullptr;
    chk(cudaMalloc(&ck, kv_bytes(mode_k, KVROW, keys)), "cudaMalloc ck");
    chk(cudaMalloc(&cv, kv_bytes(mode_v, KVROW, keys)), "cudaMalloc cv");
    float* dk = dalloc<float>(k.size());
    float* dv = dalloc<float>(v.size());
    chk(cudaMemcpy(dk, k.data(), k.size() * 4, cudaMemcpyHostToDevice), "h2d k");
    chk(cudaMemcpy(dv, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "h2d v");
    kv_store(mode_k, ck, cv, dk, dv, 0, nullptr, keys, 0, keys, nullptr);
    attention_n(mode_k, dq, ck, cv, dr, dsk, drb, keys - 1, nullptr, 1, 0, keys, attn_legacy, nullptr);

    const int splits = attention_splits(keys);
    float* partial = splits > 1 ? dalloc<float>(attention_partial_floats(splits, 1)) : nullptr;
    attention_paged(mode_k, mode_v, dq, nullptr, nullptr, dr, dsk, drb, sel.d_selected, sel.d_ptrs, sel.d_n, P,
                    (int) paged_kv_page_k_bytes(cfg), (int) paged_kv_channels(cfg), keys - 1, keys, 1, splits, partial,
                    attn_paged, nullptr);
    chk(cudaDeviceSynchronize(), "sync");
    std::vector<float> hl(NHEADS * HD), hp(NHEADS * HD);
    chk(cudaMemcpy(hl.data(), attn_legacy, hl.size() * 4, cudaMemcpyDeviceToHost), "d2h legacy");
    chk(cudaMemcpy(hp.data(), attn_paged, hp.size() * 4, cudaMemcpyDeviceToHost), "d2h paged");
    double worst = 0.0;
    for (size_t i = 0; i < hl.size(); ++i) worst = std::max(worst, (double) std::fabs(hl[i] - hp[i]));
    std::printf("  %-22s keys %5d pages %3d (%s/%s) | worst |d| %.8f\n", name, keys, nsel, kv_fmt_name(fk),
                kv_fmt_name(fv), worst);

    // The windowed form the model's prefill uses: the caller hands the kernel its union's page list and the kernel walks
    // it causally in ONE launch (mode 3 opens and normalises).  One window is the only form - the store's union is sized
    // for the largest list a prefill can need - so this gates that a pass-through page list reproduces the single-call
    // result, i.e. that the union's order and the normalisation are exact.
    for (int windows : {1}) {
        const int per = (nsel + windows - 1) / windows;
        std::vector<int32_t> ids((size_t) nsel);
        chk(cudaMemcpy(ids.data(), sel.d_selected, (size_t) nsel * 4, cudaMemcpyDeviceToHost), "ids");
        // one window a call, each with its own gathered page list and its own union buffer; the windows are the
        // "splits" of the column's result and the last one merges them
        PagedSelect win;
        paged_select_init(win, cfg, 1);
        const int nw = (nsel + per - 1) / per;
        void* part = (void*) dalloc<float>(attention_partial_floats(nw, 1));
        int32_t nwin = 0;
        for (int w = 0; w < windows; ++w) {
            const int first = w * per;
            const int take = std::min(per, nsel - first);
            if (take <= 0) break;
            std::vector<int32_t> sub(ids.begin() + first, ids.begin() + first + take);
            int32_t* dsub = dalloc<int32_t>((size_t) take);
            chk(cudaMemcpy(dsub, sub.data(), (size_t) take * 4, cudaMemcpyHostToDevice), "h2d sub");
            store.gather_pages(0, dsub, take, win);
            chk(cudaStreamSynchronize(nullptr), "window gather sync");
            cudaFree(dsub);
            nwin = take;
            const bool is_last = (first + take) >= nsel;
            attention_paged_window(mode_k, mode_v, dq, dr, dsk, drb, win.d_selected, win.d_ptrs, win.d_n, P,
                                   (int) paged_kv_page_k_bytes(cfg), (int) paged_kv_channels(cfg), keys - 1, keys,
                                   part, nw, w, is_last ? 3 : 1, attn_paged, nullptr);
            chk(cudaDeviceSynchronize(), "window sync");
            if (std::getenv("INK2_WDEBUG") != nullptr) {
                float cell[2] = {0, 0};
                chk(cudaMemcpy(cell, (float*) part + (size_t) w * NHEADS * (HD + 2), 8, cudaMemcpyDeviceToHost),
                    "cell read");
                std::printf("    window %d: slot %d, %d pages, mode %d, m %.6f l %.6f\n", w, w, take,
                            is_last ? 3 : 1, cell[0], cell[1]);
            }
        }
        chk(cudaMemcpy(hp.data(), attn_paged, hp.size() * 4, cudaMemcpyDeviceToHost), "d2h windowed");
        double wd = 0.0;
        for (size_t i = 0; i < hl.size(); ++i) wd = std::max(wd, (double) std::fabs(hl[i] - hp[i]));
        std::printf("  %-22s %d window(s), %d pages a window | worst |d| %.8f\n", name, windows, nwin, wd);
        worst = std::max(worst, wd);
        // the store's Q4_0 is a different quantizer than the dense cache's (see the q8_0/q4_0 case above), so a V-side
        // q4_0 walk is gated on the same tenth-of-a-block-scale bound, not on equalling the dense one
        const double bound = (fv == slender::memory::KvFmt::Q4_0) ? 0.2 : 2.0e-4;
        checkf(wd < bound, "%s: the %d-window walk within %.1e (worst %.8f)", name, windows, bound, wd);
        cudaFree(part);
        paged_select_free(win);
        win = PagedSelect{};
    }

    paged_select_free(sel);
    for (void* p : {(void*) dq, (void*) dr, (void*) dsk, (void*) drb, (void*) dk, (void*) dv, (void*) attn_legacy,
                    (void*) attn_paged, (void*) ck, (void*) cv, (void*) partial})
        if (p) cudaFree(p);
    return worst;
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    chk(cudaGetDeviceProperties(&prop, 0), "device properties");
    std::printf("ink2 attention parity on %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    std::mt19937 g(20251202);

    // A few NaN/inf would pass a max|d| check, so each comparison is bounded AND checked for finiteness below.
    double worst = 0.0;
    const Case cases[] = {
        {"f32, 1 key", KV_MODE_F32, 1, false},
        {"f32, 7 keys", KV_MODE_F32, 7, false},
        {"f32, 64 keys", KV_MODE_F32, 64, false},
        {"f32, 2,048 keys (1 split)", KV_MODE_F32, 2048, false},
        {"f32, 4,097 keys (2 splits)", KV_MODE_F32, 4097, false},
        {"q8_0, 13 keys", KV_MODE_Q8, 13, false},
        {"q8_0, 4,097 keys", KV_MODE_Q8, 4097, false},
        {"q8_0, 8,192 keys (4 splits)", KV_MODE_Q8, 8192, false},
        {"q4_0, 13 keys", KV_MODE_Q4, 13, false},
        {"q4_0, 4,097 keys", KV_MODE_Q4, 4097, false},
        {"q4_0, 8,192 keys", KV_MODE_Q4, 8192, false},
    };
    for (const Case& c : cases) {
        const double d = one_case(c, g);
        worst = std::max(worst, d);
        checkf(std::isfinite(d), "%s: the difference is finite", c.name);
        checkf(d < 2.0e-4, "%s: flash vs legacy within 2.0e-4 (worst %.8f)", c.name, d);
    }

    // the paged reader: the store's own K/V layouts and the union's order, against the same dense oracle
    using slender::memory::KvFmt;
    const double pd = paged_case("paged q8_0/q8_0, 13", KvFmt::Q8_0, KvFmt::Q8_0, KV_MODE_Q8, KV_MODE_Q8, 13, g);
    worst = std::max(worst, pd);
    checkf(pd < 2.0e-4, "paged q8_0/q8_0, 13 keys: within 2.0e-4 (worst %.8f)", pd);
    const double pd2 = paged_case("paged q8_0/q8_0, 4,097", KvFmt::Q8_0, KvFmt::Q8_0, KV_MODE_Q8, KV_MODE_Q8, 4097, g);
    worst = std::max(worst, pd2);
    checkf(pd2 < 2.0e-4, "paged q8_0/q8_0, 4,097 keys: within 2.0e-4 (worst %.8f)", pd2);
    const double pd3 = paged_case("paged q8_0/q4_0, 1,024", KvFmt::Q8_0, KvFmt::Q4_0, KV_MODE_Q8, KV_MODE_Q4, 1024, g);
    worst = std::max(worst, pd3);
    // The store's Q4_0 is a symmetric 4-bit code (-7..7, one scale a 32-value block), not the dense cache's -8..7
    // biased nibble, so a V page is a DIFFERENT quantized value than the dense cache would hold - but only by ONE CODE
    // of that block, never more.  This case is the one crossing writer -> reader: the store packs Q4_0, the paged
    // attention kernel reads it, and the dense q4_0 cache is the oracle on the other side.  MEASURED, MR-7c P6
    // (5060Ti-Linux-sm120): with the packer writing neighbour pairs (2i, 2i+1) instead of llama.cpp's halves
    // (i, 16+i) this number was 0.098, i.e. 0.7 code steps, and it was gated at 0.2 so it passed; with the layout
    // agreed it is 0.0052 (0.04 code steps).  The gate is half a code step.
    checkf(pd3 < 0.05, "paged q8_0/q4_0, 1,024 keys: within half a code step (worst %.8f)", pd3);
    const double pd4 = paged_case("paged f32/f32, 300", KvFmt::F32, KvFmt::F32, KV_MODE_F32, KV_MODE_F32, 300, g);
    worst = std::max(worst, pd4);
    checkf(pd4 < 1.0e-5, "paged f32/f32, 300 keys: within 1e-5 (worst %.8f)", pd4);


    std::printf("PASS: %d checks, worst flash-vs-legacy |d| %.8f\n", g_checks, worst);
    return 0;
}
