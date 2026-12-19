// tests/memory/paged_sparse_kv_test.cu - MR-7c P4 (C1): the standalone gate for src/memory/paged_sparse_kv.{hpp,cu}.
//
// Exit 0 pass, 1 fail, 77 no usable device (ctest SKIP_RETURN_CODE: 77 = this device cannot map host memory, which the
// cold-gather path requires; a machine with no device at all fails rather than skipping, as the engine's other GPU
// tests do).  Every case names what it proves, and every number the run prints is measured on this device.
//
//   (a) page append, ring wrap and sink + tail residency
//   (b) hot-cache hits, misses, LRU/eviction order and thinking-page priority
//   (c) exact recall at top_k = all pages over F32/F32, Q8_0/Q8_0, Q8_0/Q4_0 and Q4_0/Q4_0, with format tolerances
//   (d) the M = 1..8 union gather and its per-row mask against M = 1
//   (e) the Quest INT8 top-K scorer and the block prefill hook on planted needle pages (100% recall)
//   (f) two geometries: Inkling 2 (8 x 8 x 128, P=64) and a synthetic Qwen-27B shape (16 x 4 x 256, P=128)
#include "memory/paged_sparse_kv.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace slender::memory;

namespace {

int g_fail = 0;
int g_checks = 0;
std::string g_case;

void say(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(stdout, fmt, ap);
    va_end(ap);
    std::fflush(stdout);
}

void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        std::printf("  FAIL [%s] %s\n", g_case.c_str(), what);
        std::fflush(stdout);
    }
}

void checkf(bool ok, const char* fmt, ...) {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        std::printf("  FAIL [%s] ", g_case.c_str());
        va_list ap;
        va_start(ap, fmt);
        std::vfprintf(stdout, fmt, ap);
        va_end(ap);
        std::printf("\n");
        std::fflush(stdout);
    }
}

template <class T>
T* dev_alloc(size_t n) {
    T* p = nullptr;
    if (cudaMalloc((void**) &p, n * sizeof(T)) != cudaSuccess) {
        std::printf("  FAIL [%s] cudaMalloc(%zu)\n", g_case.c_str(), n * sizeof(T));
        ++g_fail;
        return nullptr;
    }
    return p;
}
void dev_free(void* p) {
    if (p) cudaFree(p);
}

void up(const void* src, void* dst, size_t bytes) {
    const cudaError_t e = cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
    checkf(e == cudaSuccess, "H2D copy: %s", cudaGetErrorString(e));
}
void down(const void* src, void* dst, size_t bytes) {
    const cudaError_t e = cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost);
    checkf(e == cudaSuccess, "D2H copy: %s", cudaGetErrorString(e));
}

// a deterministic gaussian page: [tokens][channels] row-major, the store's channel order
void fill_page(std::vector<float>& out, int tokens, int channels, std::mt19937& g, float sigma = 1.0f,
               float mean = 0.0f) {
    std::normal_distribution<float> d(mean, sigma);
    out.resize((size_t) tokens * channels);
    for (auto& v : out) v = d(g);
}

// upload a page and append it in one call (the store fills from a device f32 buffer)
void append(PagedSparseKv& kv, int layer, int page, const std::vector<float>& k, const std::vector<float>& v,
            int tokens) {
    float* dk = dev_alloc<float>(k.size());
    float* dv = dev_alloc<float>(v.size());
    if (!dk || !dv) {
        dev_free(dk);
        dev_free(dv);
        return;
    }
    up(k.data(), dk, k.size() * 4);
    up(v.data(), dv, v.size() * 4);
    kv.append_page(layer, page, dk, dv, tokens);
    checkf(cudaDeviceSynchronize() == cudaSuccess, "append_page sync: %s", cudaGetErrorString(cudaGetLastError()));
    dev_free(dk);
    dev_free(dv);
}

// the page's stored K/V dequantized back to f32 through the gather path.  The page pointer already carries the layer
// (a gather wrote it), so no layer argument is needed - and taking one would invite a caller to read the wrong page.
bool read_gathered(PagedSparseKv& kv, PagedSelect& sel, int idx, int channels, int page_tokens, std::vector<float>& k,
                   std::vector<float>& v) {
    uint64_t ptr = 0;
    down(sel.d_ptrs + idx, &ptr, 8);
    const int64_t n = (int64_t) channels * page_tokens;
    float* dk = dev_alloc<float>((size_t) n);
    float* dv = dev_alloc<float>((size_t) n);
    if (!dk || !dv) {
        dev_free(dk);
        dev_free(dv);
        return false;
    }
    kv.dequant_page(ptr, dk, dv, n);
    checkf(cudaDeviceSynchronize() == cudaSuccess, "dequant_page sync: %s", cudaGetErrorString(cudaGetLastError()));
    k.resize((size_t) n);
    v.resize((size_t) n);
    down(dk, k.data(), (size_t) n * 4);
    down(dv, v.data(), (size_t) n * 4);
    dev_free(dk);
    dev_free(dv);
    return true;
}

struct SelHost {
    int n = 0;
    std::vector<int32_t> ids;
    std::vector<uint8_t> mask;  // [max_rows][max_selected]
    std::vector<uint64_t> ptrs;
};

void read_sel(PagedSelect& s, SelHost& h) {
    down(s.d_n, &h.n, 4);
    h.ids.assign((size_t) s.max_selected, -1);
    h.ptrs.assign((size_t) s.max_selected, 0);
    h.mask.assign((size_t) s.max_rows * s.max_selected, 0);
    if (h.n > 0) {
        down(s.d_selected, h.ids.data(), (size_t) std::min(h.n, s.max_selected) * 4);
        down(s.d_ptrs, h.ptrs.data(), (size_t) std::min(h.n, s.max_selected) * 8);
    }
    down(s.d_mask, h.mask.data(), h.mask.size());
}

// one page per call tuned to the format's expected error: |d| is a block scale, so the relative tolerance is a code
double fmt_tol(KvFmt f) {
    switch (f) {
        case KvFmt::F32: return 0.0;
        case KvFmt::Q8_0: return 1.0 / 127.0 * 1.01;  // half a code of round-to-nearest, one code of slack
        case KvFmt::Q4_0: return 1.0 / 7.0 * 1.01;
        default: return -1.0;
    }
}

PagedKvCfg make_cfg(int layers, int kv_heads, int q_heads, int head_dim, int page_size, int pages,
                    KvFmt k, KvFmt v, int sink_pages, int tail_pages, int hot_pages) {
    PagedKvCfg c{};
    c.n_full_layers = layers;
    c.n_kv_heads = kv_heads;
    c.n_q_heads = q_heads;
    c.head_dim = head_dim;
    c.page_size = page_size;
    c.max_tokens = page_size * pages;
    c.kv_fmt_k = k;
    c.kv_fmt_v = v;
    c.sink_tokens = sink_pages * page_size;
    c.local_tail_tokens = tail_pages * page_size;
    c.hot_cache_bytes = (size_t) hot_pages * (size_t) paged_kv_page_bytes(c);
    c.top_k_pages = 4;
    return c;
}

// ------------------------------------------------------------------------------------------------ (a) append + tiers
void case_append_and_tiers() {
    g_case = "a: append, wrap, sink+tail residency";
    const int P = 64, ch = 4 * 128, pages = 24, sink_p = 2, tail_p = 3, hot_p = 4;
    PagedKvCfg cfg = make_cfg(2, 4, 4, 128, P, pages, KvFmt::F32, KvFmt::F32, sink_p, tail_p, hot_p);
    PagedSparseKv kv(cfg);
    check(kv.pages_per_layer() == pages, "page count");
    check(kv.sink_pages() == sink_p, "sink page count");
    check(kv.tail_pages() == tail_p, "tail page count");
    check(kv.hot_slots() == hot_p, "hot slot count");
    check(kv.scratch_slots() == paged_kv_max_union(cfg), "scratch slot count");
    check(kv.max_union() == paged_kv_max_union(cfg), "union capacity");

    std::mt19937 g(1234);
    std::vector<float> k, v;
    // One partial page (17 of 64 tokens), then the rest of it: the fill mirror, the token counter and the page's slot
    // must all follow a page that is filled in two appends.
    fill_page(k, 17, ch, g);
    fill_page(v, 17, ch, g);
    append(kv, 0, 0, k, v, 17);
    check(kv.page_filled(0, 0) == 17, "partial page fill count");
    check(kv.tokens_written() == 17, "token counter after a partial page");
    std::vector<float> k2, v2;
    fill_page(k2, P - 17, ch, g);
    fill_page(v2, P - 17, ch, g);
    append(kv, 0, 0, k2, v2, P - 17);
    check(kv.page_filled(0, 0) == P, "the page is full after its second append");
    check(kv.tokens_written() == P, "token counter after the page filled");
    // the sink pages are resident from their first append and kept exact
    check(kv.resident(0, 0), "sink page resident while partial");
    check(kv.stats().gathers == 0, "no gather has run yet");
    // The quantizer writes into the pinned page through its UVA device alias, so a host read must be ordered after it.
    checkf(cudaDeviceSynchronize() == cudaSuccess, "append sync: %s", cudaGetErrorString(cudaGetLastError()));
    {
        std::vector<float> gk, gv;
        PagedSelect sel;
        paged_select_init(sel, cfg, 1);
        std::vector<float> q((size_t) ch);
        fill_page(q, 1, ch, g);
        float* dq = dev_alloc<float>(q.size());
        up(q.data(), dq, q.size() * 4);
        kv.select_and_gather(0, dq, P, 1, sel);
        SelHost h;
        read_sel(sel, h);
        int at = -1;
        for (int i = 0; i < h.n; ++i)
            if (h.ids[(size_t) i] == 0) at = i;
        check(at >= 0, "page 0 selected with top_k covering every page");
        // the appended bytes, reassembled from the two calls
        std::vector<float> want_k((size_t) P * ch), want_v((size_t) P * ch);
        std::copy(k.begin(), k.end(), want_k.begin());
        std::copy(k2.begin(), k2.end(), want_k.begin() + 17 * ch);
        std::copy(v.begin(), v.end(), want_v.begin());
        std::copy(v2.begin(), v2.end(), want_v.begin() + 17 * ch);
        const uint8_t* hp = kv.host_page(0, 0);
        // The page is written by kernels through its UVA alias and read here by the cpu: the stream sync in append()
        // orders the device work, and cudaMemcpy-style visibility to the host needs the device to be idle (it is).
        const float* hk = (const float*) hp;
        const float* hv = (const float*) (hp + paged_kv_page_k_bytes(cfg));
        double host_worst = 0.0;
        for (size_t i = 0; i < want_k.size(); ++i) {
            host_worst = std::max(host_worst, (double) std::fabs(hk[i] - want_k[i]));
            host_worst = std::max(host_worst, (double) std::fabs(hv[i] - want_v[i]));
        }
        checkf(host_worst == 0.0, "the pinned page holds every appended f32 byte (worst |d| = %g)", host_worst);
        if (at >= 0 && read_gathered(kv, sel, at, ch, P, gk, gv)) {
            double worst = 0.0;
            for (size_t i = 0; i < want_k.size(); ++i) {
                worst = std::max(worst, (double) std::fabs(gk[i] - want_k[i]));
                worst = std::max(worst, (double) std::fabs(gv[i] - want_v[i]));
            }
            checkf(worst == 0.0, "the gathered f32 sink page is bit-exact (worst |d| = %g)", worst);
        }
        dev_free(dq);
        paged_select_free(sel);
    }

    // fill pages 1..9 so the tail window covers the last three; the sink stays pages 0..1
    for (int p = 1; p < 10; ++p) {
        fill_page(k, P, ch, g);
        fill_page(v, P, ch, g);
        append(kv, 0, p, k, v, P);
    }
    check(kv.tokens_written() == 10 * P, "token counter after ten full pages");
    for (int p = 0; p < sink_p; ++p) checkf(kv.resident(0, p), "sink page %d resident", p);
    for (int p = 0; p < pages; ++p) {
        const bool want = (p < sink_p) || (p >= 7 && p <= 9);
        checkf(kv.resident(0, p) == want, "page %d residency (sink or tail window) is %d", p, (int) want);
    }
    // a tail slot that moves on drops its old owner's residency
    const int before = kv.resident_ptr(0, 7) != 0;
    check(before == 1, "page 7 resident before the tail moves on");
    fill_page(k, P, ch, g);
    fill_page(v, P, ch, g);
    append(kv, 0, 10, k, v, P);
    check(kv.resident(0, 7) == false, "page 7 demoted once the window moved past it");
    check(kv.resident(0, 8) && kv.resident(0, 9) && kv.resident(0, 10), "the window now holds 8..10");
    check(kv.stats().tail_wraps > 0, "a tail slot was reused (tail_wraps > 0)");

    // ring wrap: an id past the capacity starts a new lap and clears the previous one's state
    PagedSparseKv::Stats before_wrap = kv.stats();
    fill_page(k, 5, ch, g);
    fill_page(v, 5, ch, g);
    append(kv, 0, pages + 3, k, v, 5);  // wraps to page 3
    check(kv.page_filled(0, 3) == 5, "wrapped page id taken modulo the page count");
    check(kv.page_filled(0, 0) == 0, "the previous lap's fills are cleared");
    check(kv.resident(0, 0) == false, "the previous lap's residency is cleared");
    check(kv.stats().laps == before_wrap.laps + 1, "lap counter");
    say("  (a) append/tiers: %d checks, laps %lld, tail_wraps %lld\n", g_checks, (long long) kv.stats().laps,
        (long long) kv.stats().tail_wraps);
}

// ------------------------------------------------------------------------------------------------ (b) hot cache
void case_hot_cache() {
    g_case = "b: hot cache LRU + thinking priority";
    const int P = 32, ch = 2 * 64, pages = 32, sink_p = 0, tail_p = 0, hot_p = 3;
    PagedKvCfg cfg = make_cfg(1, 2, 2, 64, P, pages, KvFmt::F32, KvFmt::F32, sink_p, tail_p, hot_p);
    cfg.top_k_pages = 1;
    PagedSparseKv kv(cfg);
    std::mt19937 g(99);
    std::vector<float> k, v;
    for (int p = 0; p < 8; ++p) {
        fill_page(k, P, ch, g);
        fill_page(v, P, ch, g);
        append(kv, 0, p, k, v, P);
    }
    check(kv.hot_slots() == hot_p, "three hot slots");
    check(kv.stats().misses == 0, "nothing gathered yet");

    // fill the cache: pages 0, 1, 2
    kv.touch_page(0, 0);
    kv.touch_page(0, 1);
    kv.touch_page(0, 2);
    PagedSparseKv::Stats s = kv.stats();
    check(s.misses == 3, "three cold prefetches are three misses");
    check(s.hot_claims == 3, "all three landed in hot slots");
    check(s.evictions == 0, "no eviction while slots are free");
    for (int i = 0; i < 3; ++i) checkf(kv.hot_owner(0, i) == i, "slot %d holds page %d", i, i);

    // a hit: touching a resident page is a hit and moves it later in the LRU
    const int64_t clock_before = kv.tick();
    kv.touch_page(0, 0);
    s = kv.stats();
    check(s.hits == 1 && s.misses == 3, "touching a resident page is a hit");
    check(kv.hot_slot_tick(0, 0) > kv.hot_slot_tick(0, 1), "the hit refreshed page 0's LRU tick");
    checkf(kv.tick() > clock_before, "the access clock advanced (%lld -> %lld)", (long long) clock_before,
           (long long) kv.tick());

    // a miss with every slot taken evicts the least recently used (page 1 after page 0 was refreshed)
    kv.touch_page(0, 5);
    s = kv.stats();
    checkf(s.misses == 4 && s.evictions == 1, "the fourth cold page evicted one slot (misses %lld evictions %lld)",
           (long long) s.misses, (long long) s.evictions);
    check(kv.resident(0, 1) == false, "page 1 (the LRU page) was the victim");
    check(kv.resident(0, 5), "page 5 took its slot");
    check(s.thinking_evictions == 0, "an eviction outside thinking did not count as a thinking eviction");

    // Thinking priority.  The cache holds pages 0, 2 and 5, all protected, and page 2 is the LRU one.  The first
    // thinking prefetch must still land (an explicit prefetch is what the caller asked for), and the only legal
    // victims are protected ones, so it takes the LRU page 2 - recorded as a protected eviction, not a thinking one.
    kv.set_thinking(true);
    const int64_t e0 = s.evictions;
    const int64_t t0 = s.thinking_evictions;
    kv.touch_page(0, 6);
    s = kv.stats();
    checkf(s.evictions == e0 + 1, "a thinking prefetch admitted its page (%lld -> %lld)", (long long) e0,
           (long long) s.evictions);
    checkf(s.thinking_evictions == t0, "with no thinking page resident, the victim was a protected one (%lld)",
           (long long) s.thinking_evictions);
    check(kv.resident(0, 6) && kv.page_thinking(0, 6), "the thinking page is resident and marked");
    check(!kv.resident(0, 2), "the protected LRU page 2 gave up its slot");
    check(kv.resident(0, 0) && kv.resident(0, 5), "the other two protected pages kept theirs");

    // Now a thinking page is resident, so every later thinking prefetch must spend it and never a protected page.
    const int64_t e1 = s.evictions;
    const int64_t t1 = s.thinking_evictions;
    kv.touch_page(0, 7);
    kv.touch_page(0, 8);
    s = kv.stats();
    checkf(s.evictions == e1 + 2, "two thinking prefetches evicted twice (%lld -> %lld)", (long long) e1,
           (long long) s.evictions);
    checkf(s.thinking_evictions == t1 + 2, "both victims were thinking-loop pages (%lld -> %lld)",
           (long long) t1, (long long) s.thinking_evictions);
    check(kv.resident(0, 0) && kv.resident(0, 5), "the protected pages kept their slots through the thinking pass");
    check(kv.resident(0, 8), "the last thinking page landed");
    check(!kv.resident(0, 6), "the first thinking page was spent as a victim");
    check(kv.resident(0, 7) || kv.resident(0, 8), "the thinking pages cycle among themselves");
    kv.set_thinking(false);
    // leaving thinking demotes the page's class, which is what lets a later LRU pass reclaim it
    kv.touch_page(0, 8);
    check(kv.page_thinking(0, 8) == false, "a touch outside thinking demotes the page's class");

    // gather-driven reporting: the selection path counts the same hits/misses (deltas: reset() clears the index and the
    // counters together, so a gather after it would have nothing to select)
    PagedSparseKv::Stats base = kv.stats();
    PagedSelect sel;
    paged_select_init(sel, cfg, 1);
    std::vector<float> q((size_t) ch);
    fill_page(q, 1, ch, g);
    float* dq = dev_alloc<float>(q.size());
    up(q.data(), dq, q.size() * 4);
    kv.select_and_gather(0, dq, 8 * P, 1, sel);
    PagedSparseKv::Stats g1 = kv.stats();
    checkf(g1.gathers == base.gathers + 1, "one gather was recorded");
    // The selected page may already be resident from the prefetch sequence above (the cache is warm), so the claim is
    // about the *accounting*: exactly one of {hit, miss} moved by one for the single selected page.
    const int64_t dhit = g1.hits - base.hits, dmiss = g1.misses - base.misses;
    checkf(dhit + dmiss == 1, "one selected page is accounted once (%lld hits, %lld misses)", (long long) dhit,
           (long long) dmiss);
    kv.select_and_gather(0, dq, 8 * P, 1, sel);
    PagedSparseKv::Stats g2 = kv.stats();
    checkf(g2.hits == g1.hits + 1, "the second gather of the same page is a hot hit");
    check(g2.misses == g1.misses, "the second gather copied nothing");
    const int64_t mass = kv.page_mass(0, 0);
    checkf(mass > 0, "page 0's access mass is tracked (%lld)", (long long) mass);
    dev_free(dq);
    paged_select_free(sel);
    say("  (b) hot cache: %d checks, hits %lld misses %lld evictions %lld think-evict %lld\n", g_checks,
        (long long) g2.hits, (long long) g2.misses, (long long) g2.evictions, (long long) g2.thinking_evictions);
}

// ------------------------------------------------------------------------------------------------ (c) exact recall
struct RecallCase {
    KvFmt k, v;
    const char* name;
};

void case_exact_recall() {
    g_case = "c: exact recall at top_k = all pages";
    const RecallCase cases[] = {{KvFmt::F32, KvFmt::F32, "f32/f32"},
                                {KvFmt::Q8_0, KvFmt::Q8_0, "q8_0/q8_0"},
                                {KvFmt::Q8_0, KvFmt::Q4_0, "q8_0/q4_0"},
                                {KvFmt::Q4_0, KvFmt::Q4_0, "q4_0/q4_0"}};
    const int P = 64, ch = 2 * 128, pages = 16, rows = 4;
    for (const RecallCase& rc : cases) {
        g_case = std::string("c: exact recall ") + rc.name;
        PagedKvCfg cfg = make_cfg(1, 2, 2, 128, P, pages, rc.k, rc.v, 0, 0, 2);
        cfg.top_k_pages = pages;  // every page selected: the gather is a full read-back
        PagedSparseKv kv(cfg);
        std::mt19937 g(7);
        std::vector<std::vector<float>> ks((size_t) pages), vs((size_t) pages);
        for (int p = 0; p < pages; ++p) {
            fill_page(ks[(size_t) p], P, ch, g);
            fill_page(vs[(size_t) p], P, ch, g);
            append(kv, 0, p, ks[(size_t) p], vs[(size_t) p], P);
        }
        // seeded queries: row r points along a gaussian direction, so scores differ per row
        std::vector<float> q((size_t) rows * ch);
        for (int r = 0; r < rows; ++r) {
            std::normal_distribution<float> d(0.0f, 1.0f);
            for (int c = 0; c < ch; ++c) q[(size_t) r * ch + c] = d(g);
        }
        float* dq = dev_alloc<float>(q.size());
        up(q.data(), dq, q.size() * 4);
        PagedSelect sel;
        paged_select_init(sel, cfg, rows);
        kv.select_and_gather(0, dq, pages * P, rows, sel);
        SelHost h;
        read_sel(sel, h);
        checkf(h.n == pages, "%s: the union is every page (%d of %d)", rc.name, h.n, pages);
        // every page is selected, ascending
        for (int i = 0; i < h.n; ++i) checkf(h.ids[(size_t) i] == i, "%s: page id %d in ascending order", rc.name, i);
        // the dequantized page is within the format's tolerance of the source, K and V.  The tolerance is a property of
        // the store's block: one FP16 scale a 32-value block, so |d| is at most half a code of that block's step.
        const double tk = fmt_tol(rc.k), tv = fmt_tol(rc.v);
        double worst_k = 0.0, worst_v = 0.0;
        for (int i = 0; i < h.n; ++i) {
            std::vector<float> gk, gv;
            if (!read_gathered(kv, sel, i, ch, P, gk, gv)) continue;
            const int p = (int) h.ids[(size_t) i];
            if (p < 0) continue;
            for (int b = 0; b + 32 <= ch * P; b += 32) {
                double sk = 0.0, sv = 0.0;
                for (int j = b; j < b + 32; ++j) {
                    sk = std::max(sk, (double) std::fabs(ks[(size_t) p][(size_t) j]));
                    sv = std::max(sv, (double) std::fabs(vs[(size_t) p][(size_t) j]));
                }
                for (int j = b; j < b + 32; ++j) {
                    const double dk = std::fabs((double) gk[(size_t) j] - (double) ks[(size_t) p][(size_t) j]);
                    const double dv = std::fabs((double) gv[(size_t) j] - (double) vs[(size_t) p][(size_t) j]);
                    worst_k = std::max(worst_k, dk / (sk > 0 ? sk : 1.0));
                    worst_v = std::max(worst_v, dv / (sv > 0 ? sv : 1.0));
                }
            }
        }
        checkf(worst_k <= tk, "%s: K within the format tolerance (worst %.4f of scale, allowed %.4f)", rc.name, worst_k,
               tk);
        checkf(worst_v <= tv, "%s: V within the format tolerance (worst %.4f of scale, allowed %.4f)", rc.name, worst_v,
               tv);
        say("  (c) %-11s K %.5f (tol %.5f)  V %.5f (tol %.5f)\n", rc.name, worst_k, tk, worst_v, tv);
        dev_free(dq);
        paged_select_free(sel);
    }
    // the format dispatch table is what the store is keyed on
    check(kv_fmt_ready(KvFmt::F32) && kv_fmt_ready(KvFmt::Q8_0) && kv_fmt_ready(KvFmt::Q4_0), "three ready formats");
    check(!kv_fmt_ready(KvFmt::KVARN6), "kvarn6 is reserved and not ready");
    check(std::string(kv_fmt_name(KvFmt::Q8_0)) == "q8_0", "the table names the format");
    check(kv_fmt_block(KvFmt::Q4_0) == 32 && kv_fmt_block_bytes(KvFmt::Q4_0) == 18, "q4_0 block geometry");
    bool threw = false;
    try {
        PagedKvCfg bad = make_cfg(1, 2, 2, 128, P, pages, KvFmt::KVARN6, KvFmt::F32, 0, 0, 0);
        PagedSparseKv unused(bad);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "a kvarn6 request is refused at construction");
}

// ------------------------------------------------------------------------------------------------ (d) M = 1..8
void case_multirow_union() {
    g_case = "d: M=1..8 union + per-row mask equivalence";
    const int P = 64, ch = 2 * 128, pages = 16;
    const int rows_max = PAGED_KV_MAX_ROWS;
    PagedKvCfg cfg = make_cfg(1, 2, 2, 128, P, pages, KvFmt::F32, KvFmt::F32, 0, 0, 0);
    cfg.top_k_pages = 3;
    PagedSparseKv kv(cfg);
    std::mt19937 g(4242);
    std::vector<float> k, v;
    std::vector<float> all_ones((size_t) P * ch, 1.0f), all_neg((size_t) P * ch, -1.0f), vzero((size_t) P * ch, 0.0f);
    for (int p = 0; p < pages; ++p) {
        if (p == 0) {  // page 0: the all-ones key direction
            append(kv, 0, p, all_ones, vzero, P);
        } else if (p == 1) {  // page 1: its opposite, so no single page dominates every row
            append(kv, 0, p, all_neg, vzero, P);
        } else {
            fill_page(k, P, ch, g);
            fill_page(v, P, ch, g);
            append(kv, 0, p, k, v, P);
        }
    }
    // Distinct directions per row: the rows' top-K must genuinely differ, or "the union" would be one page set and the
    // per-row mask could not be told apart from a shared one.
    std::vector<float> q((size_t) rows_max * ch);
    for (int r = 0; r < rows_max; ++r) {
        std::normal_distribution<float> d(0.0f, 1.0f);
        for (int c = 0; c < ch; ++c) q[(size_t) r * ch + c] = d(g);
        q[(size_t) r * ch + (size_t) r] += 8.0f;  // row r is dominated by its own channel
    }
    float* dq = dev_alloc<float>(q.size());
    up(q.data(), dq, q.size() * 4);

    // M = 1 for each row: the reference each row must reproduce inside the multi-row call
    std::vector<std::vector<int32_t>> single((size_t) rows_max);
    PagedSelect sel1;
    paged_select_init(sel1, cfg, 1);
    for (int r = 0; r < rows_max; ++r) {
        kv.select_and_gather(0, dq + (size_t) r * ch, pages * P, 1, sel1);
        SelHost h;
        read_sel(sel1, h);
        single[(size_t) r].assign(h.ids.begin(), h.ids.begin() + h.n);
        // each row's single-row set has exactly top_k pages
        checkf((int) single[(size_t) r].size() == cfg.top_k_pages, "row %d alone selected top_k = %d pages", r,
               cfg.top_k_pages);
    }

    // the single-row sets must differ from each other, otherwise "the union" below proves nothing
    {
        bool differ = false;
        for (int r = 1; r < rows_max; ++r) differ = differ || (single[(size_t) r] != single[0]);
        check(differ, "the M=1 sets of different rows are different (the union is a real union)");
    }

    PagedSelect selm;
    paged_select_init(selm, cfg, rows_max);
    for (int M = 1; M <= rows_max; ++M) {
        kv.select_and_gather(0, dq, pages * P, M, selm);
        SelHost h;
        read_sel(selm, h);
        // the union is exactly the union of the M single-row sets
        std::vector<int32_t> want;
        for (int r = 0; r < M; ++r) want.insert(want.end(), single[(size_t) r].begin(), single[(size_t) r].end());
        std::sort(want.begin(), want.end());
        want.erase(std::unique(want.begin(), want.end()), want.end());
        std::vector<int32_t> got(h.ids.begin(), h.ids.begin() + h.n);
        checkf(got == want, "M=%d: the gathered union is the union of the M single-row selections (%d vs %d pages)", M,
               h.n, (int) want.size());
        // every row's mask over the union is exactly its own single-row set - the equivalence the spec demands
        for (int r = 0; r < M; ++r) {
            std::vector<int32_t> from_mask;
            for (int j = 0; j < h.n; ++j) {
                if (h.mask[(size_t) r * selm.max_selected + (size_t) j]) from_mask.push_back(h.ids[(size_t) j]);
            }
            checkf(from_mask == single[(size_t) r], "M=%d row %d: per_row_mask is the M=1 set (%d pages)", M, r,
                   (int) from_mask.size());
        }
        // the rows past M see nothing
        for (int r = M; r < rows_max; ++r) {
            bool any = false;
            for (int j = 0; j < h.n; ++j) any = any || h.mask[(size_t) r * selm.max_selected + (size_t) j] != 0;
            checkf(!any, "M=%d row %d (inactive) has an empty mask", M, r);
        }
        // every selected pointer is non-zero and distinct within the union
        bool ptrs_ok = true;
        for (int j = 0; j < h.n; ++j) {
            if (!h.ptrs[(size_t) j]) ptrs_ok = false;
            for (int t = j + 1; t < h.n; ++t)
                if (h.ptrs[(size_t) j] == h.ptrs[(size_t) t]) ptrs_ok = false;
        }
        checkf(ptrs_ok, "M=%d: every selected page has its own gathered destination", M);
    }
    // the union is gathered once: with no hot cache a union of U pages is U misses, not U * M
    kv.stats();
    PagedSparseKv::Stats s0 = kv.stats();
    kv.select_and_gather(0, dq, pages * P, rows_max, selm);
    PagedSparseKv::Stats s1 = kv.stats();
    SelHost h;
    read_sel(selm, h);
    checkf(s1.misses - s0.misses <= (int64_t) h.n, "a union of %d pages costs at most %d misses (not %d)", h.n, h.n,
           h.n * rows_max);
    say("  (d) M=1..8: %d checks, the last M=%d union is %d pages\n", g_checks, rows_max, h.n);    dev_free(dq);
    paged_select_free(sel1);
    paged_select_free(selm);
}

// ------------------------------------------------------------------------------------------------ (e) Quest + block hook
void case_quest_and_block() {
    g_case = "e: Quest INT8 scorer + block prefill hook";
    const int P = 64, ch = 1 * 128, pages = 32, needles = 4;
    // Two layers: layer 0 carries the needles and the background, layer 1 carries the partial-append/scale-growth
    // page.  The scale-growth page deliberately holds far-out values, so it must not share a layer with a recall
    // claim - a big box is a big upper bound, and a decoy like that would outrank a real needle by construction.
    PagedKvCfg cfg = make_cfg(2, 1, 1, 128, P, pages, KvFmt::F32, KvFmt::F32, 0, 0, 0);
    cfg.top_k_pages = needles;
    PagedSparseKv kv(cfg);
    std::mt19937 g(2024);
    std::vector<std::vector<float>> ks((size_t) pages), vs((size_t) pages);
    for (int p = 0; p < pages; ++p) {
        fill_page(ks[(size_t) p], P, ch, g, 0.05f);  // background: small keys, so the box is tight
        fill_page(vs[(size_t) p], P, ch, g, 0.05f);
    }
    // plant the needles: a direction aligned with the query, a magnitude well past the background
    std::vector<float> q((size_t) ch);
    std::normal_distribution<float> d(0.0f, 1.0f);
    for (auto& x : q) x = d(g);
    double nrm = 0.0;
    for (float x : q) nrm += (double) x * x;
    nrm = std::sqrt(nrm);
    for (auto& x : q) x = (float) (x / nrm);
    // Plant the needles: their keys lie on the query's own direction, so the page/query dot is large and the INT8 box
    // is tight around that direction.  The background is isotropic and small (sigma 0.05), so the needles are the
    // exact-dot top-K by a wide margin - which the test then verifies rather than assumes.
    const int planted[needles] = {3, 11, 19, 27};
    for (int i = 0; i < needles; ++i) {
        const int p = planted[i];
        for (int t = 0; t < P; ++t) {
            const float mag = 0.8f + 0.1f * (float) i + 0.05f * (float) t / (float) (P - 1);
            for (int c = 0; c < ch; ++c) ks[(size_t) p][(size_t) t * ch + c] = mag * q[(size_t) c];
        }
    }
    const int partial = pages - 1;  // a dedicated page for the partial-append checks, never a planted needle
    for (int p = 0; p < pages; ++p) {
        if (p == partial) continue;
        append(kv, 0, p, ks[(size_t) p], vs[(size_t) p], P);
    }

    // the box of a needle page: a true bound of its keys at its scale
    {
        std::vector<int8_t> lo((size_t) ch), hi((size_t) ch);
        float scale = 0.0f;
        kv.index_codes(0, planted[0], lo.data(), hi.data(), &scale, ch);
        checkf(scale > 0.0f, "the planted page's index scale is positive (%g)", scale);
        bool bound = true;
        for (int c = 0; c < ch; ++c) {
            float mn = std::numeric_limits<float>::max(), mx = std::numeric_limits<float>::lowest();
            for (int t = 0; t < P; ++t) {
                const float x = ks[(size_t) planted[0]][(size_t) t * ch + c];
                mn = std::min(mn, x);
                mx = std::max(mx, x);
            }
            const double bmin = (double) lo[(size_t) c] * scale, bmax = (double) hi[(size_t) c] * scale;
            if (bmin > mn + 1e-6 || bmax < mx - 1e-6) bound = false;
        }
        check(bound, "the INT8 box bounds every key of the page at its scale");
    }
    // A partial page's box covers what it holds so far and only grows when a later chunk is further out.  Layer 1, so
    // this page's deliberately far-out values cannot inflate a recall claim on layer 0 (a wider box is a wider bound).
    {
        std::vector<float> first, rest;
        fill_page(first, 20, ch, g, 0.02f);  // small: this sets the first scale
        fill_page(rest, 8, ch, g, 1.0f);     // far out: the scale must grow and the box follow
        {
            float* df = dev_alloc<float>(first.size());
            up(first.data(), df, first.size() * 4);
            kv.append_page(1, partial, df, df, 20);
            dev_free(df);
        }
        checkf(cudaDeviceSynchronize() == cudaSuccess, "partial append: %s", cudaGetErrorString(cudaGetLastError()));
        checkf(kv.page_filled(1, partial) == 20, "the partial page holds 20 of %d tokens (%d)", P,
               kv.page_filled(1, partial));
        std::vector<int8_t> lo1((size_t) ch), hi1((size_t) ch);
        float scale1 = 0.0f;
        kv.index_codes(1, partial, lo1.data(), hi1.data(), &scale1, ch);
        {
            float* dr = dev_alloc<float>(rest.size());
            up(rest.data(), dr, rest.size() * 4);
            kv.append_page(1, partial, dr, dr, 8);
            dev_free(dr);
        }
        checkf(cudaDeviceSynchronize() == cudaSuccess, "second partial append: %s",
               cudaGetErrorString(cudaGetLastError()));
        checkf(kv.page_filled(1, partial) == 28, "the page accumulated both appends (%d)", kv.page_filled(1, partial));
        std::vector<int8_t> lo2((size_t) ch), hi2((size_t) ch);
        float scale2 = 0.0f;
        kv.index_codes(1, partial, lo2.data(), hi2.data(), &scale2, ch);
        checkf(scale2 > scale1, "a further-out chunk grew the page's scale (%g -> %g)", scale1, scale2);
        bool bound2 = true;
        for (int c = 0; c < ch; ++c) {
            float mn = std::numeric_limits<float>::max(), mx = std::numeric_limits<float>::lowest();
            for (int t = 0; t < 20; ++t) {
                const float x = first[(size_t) t * ch + c];
                mn = std::min(mn, x);
                mx = std::max(mx, x);
            }
            for (int t = 0; t < 8; ++t) {
                const float x = rest[(size_t) t * ch + c];
                mn = std::min(mn, x);
                mx = std::max(mx, x);
            }
            if ((double) lo2[(size_t) c] * scale2 > mn + 1e-5 ||
                (double) hi2[(size_t) c] * scale2 < mx - 1e-5)
                bound2 = false;
        }
        check(bound2, "the rescaled box still bounds the whole (grown) page");
        // the first box (at the smaller scale) was a bound of the first chunk only
        bool bound1 = true;
        for (int c = 0; c < ch; ++c) {
            float mn = std::numeric_limits<float>::max(), mx = std::numeric_limits<float>::lowest();
            for (int t = 0; t < 20; ++t) {
                const float x = first[(size_t) t * ch + c];
                mn = std::min(mn, x);
                mx = std::max(mx, x);
            }
            if ((double) lo1[(size_t) c] * scale1 > mn + 1e-6 ||
                (double) hi1[(size_t) c] * scale1 < mx - 1e-6)
                bound1 = false;
        }
        check(bound1, "the box after the first chunk bounded that chunk");
    }

    // top-K over the whole sequence: every needle is selected, and the recall is 100%
    float* dq = dev_alloc<float>(q.size());
    up(q.data(), dq, q.size() * 4);
    PagedSelect sel;
    paged_select_init(sel, cfg, 1);
    kv.select_and_gather(0, dq, pages * P, 1, sel);
    SelHost h;
    read_sel(sel, h);
    int found = 0;
    for (int i = 0; i < h.n; ++i)
        for (int j = 0; j < needles; ++j)
            if (h.ids[(size_t) i] == planted[j]) ++found;
    checkf(found == needles, "the INT8 scorer selected all %d planted needles (found %d of %d)", needles, found, needles);
    // the planted pages really do have the highest exact dots (the needle is planted, not assumed)
    std::vector<std::pair<double, int>> exact;
    for (int p = 0; p < pages; ++p) {
        double dot = 0.0;
        for (int t = 0; t < P; ++t)
            for (int c = 0; c < ch; ++c) dot += (double) q[(size_t) c] * ks[(size_t) p][(size_t) t * ch + c];
        exact.push_back({dot, p});
    }
    std::sort(exact.begin(), exact.end(), [](auto& a, auto& b) { return a.first > b.first; });
    {  // print the real margin: the premise of the case is a measurement, not an assumption
        std::string s = "    exact-dot ranking:";
        for (int i = 0; i < 8 && i < (int) exact.size(); ++i) s += " " + std::to_string(exact[(size_t) i].second);
        s += " | INT8-scored:";
        for (int i = 0; i < h.n && i < 8; ++i) s += " " + std::to_string(h.ids[(size_t) i]);
        say("%s\n", s.c_str());
        say("    needle dots:");
        for (int j = 0; j < needles; ++j) {
            double dv = 0.0;
            for (auto& e : exact)
                if (e.second == planted[j]) dv = e.first;
            say(" p%d=%.2f", planted[j], dv);
        }
        say(" | best non-needles:");
        int shown = 0;
        for (auto& e : exact) {
            bool is_needle = false;
            for (int j = 0; j < needles; ++j) is_needle = is_needle || (e.second == planted[j]);
            if (!is_needle && shown < 4) {
                say(" p%d=%.2f", e.second, e.first);
                ++shown;
            }
        }
        say("\n");
    }
    bool needles_are_top = true;
    for (int i = 0; i < needles; ++i) {
        bool is_needle = false;
        for (int j = 0; j < needles; ++j) is_needle = is_needle || (exact[(size_t) i].second == planted[j]);
        if (!is_needle) needles_are_top = false;
    }
    check(needles_are_top, "the planted pages are the exact-dot top-K (the test's premise holds)");

    // the block hook: 8 rows around the query direction, the union's top-k must be the needles too
    const int B = 8;
    std::vector<float> qb((size_t) B * ch);
    for (int r = 0; r < B; ++r) {
        std::normal_distribution<float> jitter(0.0f, 0.05f);
        double nn = 0.0;
        for (int c = 0; c < ch; ++c) {
            qb[(size_t) r * ch + c] = q[(size_t) c] + jitter(g);
            nn += (double) qb[(size_t) r * ch + c] * qb[(size_t) r * ch + c];
        }
        nn = std::sqrt(nn);
        for (int c = 0; c < ch; ++c) qb[(size_t) r * ch + c] = (float) (qb[(size_t) r * ch + c] / nn);
    }
    float* dqb = dev_alloc<float>(qb.size());
    up(qb.data(), dqb, qb.size() * 4);
    int32_t* d_ids = dev_alloc<int32_t>((size_t) needles);
    const int n = kv.select_pages_for_block(0, dqb, B, pages * P, needles, d_ids);
    checkf(n == needles, "the block hook returns top_k page ids (%d)", n);
    std::vector<int32_t> got((size_t) std::max(n, 0));
    if (n > 0) down(d_ids, got.data(), (size_t) n * 4);
    int bfound = 0;
    for (int32_t p : got)
        for (int j = 0; j < needles; ++j)
            if (p == planted[j]) ++bfound;
    checkf(bfound == needles, "the block hook selected all %d needles (found %d)", needles, bfound);
    // deterministic: the same block twice is the same ids
    std::vector<int32_t> got2((size_t) std::max(n, 0));
    kv.select_pages_for_block(0, dqb, B, pages * P, needles, d_ids);
    if (n > 0) down(d_ids, got2.data(), (size_t) n * 4);
    check(got2 == got, "the block hook is deterministic");
    say("  (e) Quest: %d checks, needles %d/%d by score, %d/%d by block\n", g_checks, found, needles, bfound, needles);
    dev_free(dq);
    dev_free(dqb);
    dev_free(d_ids);
    paged_select_free(sel);
}

// ------------------------------------------------------------------------------------------------ (f) two geometries
void geometry_case(const char* name, int layers, int kv_heads, int q_heads, int head_dim, int P, int pages,
                   int sink_p, int tail_p, int hot_p, KvFmt fmt_k, KvFmt fmt_v) {
    g_case = std::string("f: geometry ") + name;
    PagedKvCfg cfg = make_cfg(layers, kv_heads, q_heads, head_dim, P, pages, fmt_k, fmt_v, sink_p, tail_p, hot_p);
    cfg.top_k_pages = 4;
    checkf(paged_kv_channels(cfg) == (int64_t) kv_heads * head_dim, "channel count");
    checkf(paged_kv_pages(cfg) == pages, "page count from max_tokens / page_size");
    checkf(paged_kv_host_pool_bytes(cfg) == (int64_t) layers * pages * paged_kv_page_bytes(cfg),
           "host pool price");
    checkf(paged_kv_vram_bytes(cfg) > 0, "the VRAM price is positive");

    PagedSparseKv store(cfg);
    std::mt19937 g(11);
    const int ch = kv_heads * head_dim;
    std::vector<float> k, vv;
    for (int p = 0; p < pages; ++p) {
        fill_page(k, P, ch, g);
        fill_page(vv, P, ch, g);
        append(store, layers - 1, p, k, vv, P);  // the last layer: the layer offsets must not be assumed zero
    }
    checkf(store.page_filled(layers - 1, pages - 1) == P, "the last layer's last page holds a full page");
    checkf(store.resident(layers - 1, 0) == (sink_p > 0), "the last layer's sink residency follows the config");
    // a selection on the last layer at M = 8: the mask and the pointers are the right sizes for this geometry
    std::vector<float> q((size_t) PAGED_KV_MAX_ROWS * q_heads * head_dim);
    std::normal_distribution<float> d(0.0f, 1.0f);
    for (auto& x : q) x = d(g);
    float* dq = dev_alloc<float>(q.size());
    up(q.data(), dq, q.size() * 4);
    PagedSelect sel;
    paged_select_init(sel, cfg, PAGED_KV_MAX_ROWS);
    store.select_and_gather(layers - 1, dq, pages * P, PAGED_KV_MAX_ROWS, sel);
    SelHost h;
    read_sel(sel, h);
    checkf(h.n > 0 && h.n <= sel.max_selected, "the union fits the output (%d of %d)", h.n, sel.max_selected);
    bool ptrs = true;
    for (int i = 0; i < h.n; ++i) ptrs = ptrs && h.ptrs[(size_t) i] != 0;
    check(ptrs, "every selected page has a destination");
    // one row's mask over the union is top_k
    int masksum = 0;
    for (int j = 0; j < h.n; ++j) masksum += h.mask[(size_t) j] ? 1 : 0;
    checkf(masksum == cfg.top_k_pages, "row 0's mask has top_k = %d entries (got %d)", cfg.top_k_pages, masksum);
    say("  (f) %-10s layers %d, %dx%d, P=%d, pages %d, page %lld B, host pool %.2f MiB, vram %.2f MiB\n", name, layers,
        kv_heads, head_dim, P, pages, (long long) paged_kv_page_bytes(cfg),
        (double) paged_kv_host_pool_bytes(cfg) / (1024.0 * 1024.0),
        (double) paged_kv_vram_bytes(cfg) / (1024.0 * 1024.0));
    dev_free(dq);
    paged_select_free(sel);
}
}  // namespace

// ------------------------------------------------------------------------------------------------ (g) graph shape
// select_and_gather_dev is the graph-safe form: its args live in device memory and every launch has a fixed shape.  The
// case is the claim itself: warm the layout, capture the call, and check that a replay with new device-side args picks
// the new row's pages and that nothing on the captured path needs the host.
void case_graph_safe() {
    g_case = "g: select_and_gather_dev is CUDA-graph capturable";
    const int P = 64, ch = 2 * 128, pages = 16;
    PagedKvCfg cfg = make_cfg(1, 2, 2, 128, P, pages, KvFmt::F32, KvFmt::F32, 0, 0, 0);
    cfg.top_k_pages = 3;
    PagedSparseKv kv(cfg);
    std::mt19937 g(777);
    std::vector<float> k, v;
    for (int p = 0; p < pages; ++p) {
        fill_page(k, P, ch, g);
        fill_page(v, P, ch, g);
        append(kv, 0, p, k, v, P);
    }
    // two rows in one [PAGED_KV_MAX_ROWS][n_q_heads][head_dim] buffer: the args point at it, the row count picks one
    std::vector<float> q((size_t) PAGED_KV_MAX_ROWS * ch);
    std::normal_distribution<float> d(0.0f, 1.0f);
    for (auto& x : q) x = d(g);
    float* dq = dev_alloc<float>(q.size());
    up(q.data(), dq, q.size() * 4);
    PagedSelectArgs* d_args = dev_alloc<PagedSelectArgs>(1);
    PagedSelectArgs a{q.data() ? dq : nullptr, pages * P, 1, cfg.top_k_pages};
    up(&a, d_args, sizeof(a));
    PagedSelect sel;
    paged_select_init(sel, cfg, PAGED_KV_MAX_ROWS);
    // the binder is a host-side copy of the layout; do it outside the capture
    kv.select_and_gather_dev(0, d_args, sel);
    SelHost warm;
    read_sel(sel, warm);
    checkf(warm.n > 0, "the warm-up call outside the capture selected pages (%d)", warm.n);

    cudaStream_t cs = nullptr;
    checkf(cudaStreamCreate(&cs) == cudaSuccess, "capture stream: %s", cudaGetErrorString(cudaGetLastError()));
    cudaGraph_t graph = nullptr;
    cudaError_t begin = cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal);
    checkf(begin == cudaSuccess, "begin capture: %s", cudaGetErrorString(begin));
    kv.select_and_gather_dev(0, d_args, sel, cs);
    cudaError_t end = cudaStreamEndCapture(cs, &graph);
    checkf(end == cudaSuccess, "the selection path captured without a host read: %s", cudaGetErrorString(end));
    checkf(graph != nullptr, "a graph was produced");
    if (graph) {
        cudaGraphExec_t exec = nullptr;
        cudaError_t inst = cudaGraphInstantiate(&exec, graph, 0);
        checkf(inst == cudaSuccess, "instantiate: %s", cudaGetErrorString(inst));
        if (inst == cudaSuccess) {
            // rewrite the device-side args (a different row count, starting three rows further in) and replay: the
            // graph must see the new args, so its union is rows 3..5's own selections, not row 0's.
            PagedSelectArgs b{dq + (size_t) 3 * ch, pages * P, 3, cfg.top_k_pages};
            up(&b, d_args, sizeof(b));
            cudaError_t lp = cudaGraphLaunch(exec, cs);
            checkf(lp == cudaSuccess, "graph launch: %s", cudaGetErrorString(lp));
            cudaStreamSynchronize(cs);
            SelHost got;
            read_sel(sel, got);
            checkf(got.n > 0, "the replay produced a union (%d pages)", got.n);
            checkf(got.ptrs[0] != 0, "the replay gathered a page");
            // the replay's union must be the union of rows 3, 4 and 5's own single-row selections
            PagedSelect one;
            paged_select_init(one, cfg, 1);
            std::vector<int32_t> want3;
            for (int r = 3; r < 6; ++r) {
                kv.select_and_gather(0, dq + (size_t) r * ch, pages * P, 1, one);
                SelHost h1;
                read_sel(one, h1);
                want3.insert(want3.end(), h1.ids.begin(), h1.ids.begin() + h1.n);
            }
            std::sort(want3.begin(), want3.end());
            want3.erase(std::unique(want3.begin(), want3.end()), want3.end());
            std::vector<int32_t> sorted(got.ids.begin(), got.ids.begin() + got.n);
            std::sort(sorted.begin(), sorted.end());
            checkf(sorted == want3, "the replayed graph's union matches the rows' own selections (%d vs %d pages)",
                   (int) sorted.size(), (int) want3.size());
            cudaGraphExecDestroy(exec);
        }
        cudaGraphDestroy(graph);
    }
    cudaStreamDestroy(cs);
    dev_free(d_args);
    dev_free(dq);
    paged_select_free(sel);
    say("  (g) graph: %d checks\n", g_checks);
}

int main() {
    int devs = 0;
    if (cudaGetDeviceCount(&devs) != cudaSuccess || devs <= 0) {
        std::printf("FAIL: no CUDA device (the paged-sparse store needs one)\n");
        return 1;
    }
    int can_map = 0;
    if (cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, 0) != cudaSuccess || !can_map) {
        std::printf("SKIP: device 0 cannot map host memory (no UVA cold gather)\n");
        return 77;
    }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("paged_sparse_kv_test on %s (sm_%d%d, %d MiB)\n", prop.name, prop.major, prop.minor,
                (int) (prop.totalGlobalMem / (1024 * 1024)));

    try {
        case_append_and_tiers();
        case_hot_cache();
        case_exact_recall();
        case_multirow_union();
        case_quest_and_block();
        geometry_case("inkling2", 8, 8, 8, 128, 64, 64, 2, 4, 8, KvFmt::Q8_0, KvFmt::Q8_0);
        geometry_case("qwen27b", 16, 4, 8, 256, 128, 32, 2, 2, 8, KvFmt::Q8_0, KvFmt::Q4_0);
        case_graph_safe();
    } catch (const std::exception& e) {
        std::printf("FAIL: exception: %s\n", e.what());
        return 1;
    }
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        std::printf("FAIL: device error at the end: %s\n", cudaGetErrorString(e));
        ++g_fail;
    }
    std::printf("%s: %d checks, %d failed\n", g_fail == 0 ? "PASS" : "FAIL", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
