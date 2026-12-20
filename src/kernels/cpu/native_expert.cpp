// Native (GGUF-form) experts: ggml activation quantizers and format-specific CPU row kernels.
// Default keeps the existing dispatch. WindowInvariant preserves that dispatch's single-token arithmetic
// while retaining shared weight decoding where the grouped kernel gives the same result.
#include "slender/kernels/cpu/native_expert.hpp"
#include "slender/kernels/cpu/expert.hpp"
#include "slender/kernels/cpu/iq_avx512.hpp"
#include "slender/kernels/cpu/iq_avx2.hpp"
#include "slender/kernels/cpu/iq_avx1.hpp"
#include "slender/kernels/cpu/kq_avx2.hpp"
#include "slender/kernels/cpu/kq_avx512.hpp"
#include "slender/kernels/cpu/nvfp4_avx2.hpp"
#include "slender/kernels/cpu/nvfp4_avx512.hpp"
#include "slender/kernels/cpu/expert_layout.hpp"
#include "slender/kernels/cpu/hadamard.hpp"
#include "slender/kernels/cpu/tq_cpu.hpp"
#include "slender/kernels/cpu/exl3_cpu.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace slender::kernels::cpu {
namespace {

const ggml_type_traits_cpu* traits(int type) { return ggml_get_type_traits_cpu((ggml_type) type); }

// WP1, SLENDER_KQ_PREFETCH=<rows ahead> (default 1, opt-out 0 = off): the ggml vec_dot row loops below (gate/up and down)
// prefetch up to `max_lines` 64-byte lines of the row K ahead, inside the caller's row range [r0, r1).  Only prefetch
// hints are added: the same vec_dot calls in the same order, so the output bits do not change.  Capped to avoid
// overflowing L1 fill buffers (10-12 LFBs on Zen 3, 16 on Raptor Cove) instead of bursting 36+ prefetches per row.
int kq_prefetch_rows() {
    static const int k = [] {
        const char* v = std::getenv("SLENDER_KQ_PREFETCH");
        const int x = (v != nullptr && v[0] != '\0') ? std::atoi(v) : 1;
        return x > 0 ? x : 0;
    }();
    return k;
}

inline void prefetch_row(const uint8_t* p, size_t bytes, size_t max_lines = 8) {
#if defined(__x86_64__) || defined(_M_X64)
    if (bytes == 0 || max_lines == 0) return;
    const uintptr_t first = (uintptr_t) p & ~(uintptr_t) 63;
    const uintptr_t last = ((uintptr_t) p + bytes - 1) & ~(uintptr_t) 63;
    size_t lines = 0;
    for (uintptr_t a = first; a <= last && lines < max_lines; a += 64, ++lines)
        _mm_prefetch((const char*) a, _MM_HINT_T0);
#else
    (void) p;
    (void) bytes;
    (void) max_lines;
#endif
}

// Do the trellis rows take Slender's own kernels (tq_cpu.hpp)?  Always, unless SLENDER_NO_TQ_KERNELS=1 asks for ggml-cpu's
// vec_dot AND this ggml has the type (the agentionai fork; an upstream ggml does not, and must never be asked about it).
bool tq_rows_own(int type) {
    if (!tq_supported(type)) return false;
    if (tq_kernels_enabled()) return true;
    return type >= (int) GGML_TYPE_COUNT || traits(type) == nullptr || traits(type)->vec_dot == nullptr;
}

// Window-invariant arithmetic (NativeArithmetic::WindowInvariant): the reference rows below reproduce ggml-cpu's one-token dot bit for bit
// only if that ggml was built to sum the same way (contraction of the scalar tail into an FMA, for one, depends on the build). So each
// reference is checked once against the linked ggml on synthetic blocks, odd block counts included, and a mismatch sends the invariant
// path to ggml's own one-token dot per token (slower, never different).
bool iq4nl_reference_ok() {
    static const bool ok = [] {
        const ggml_type_traits_cpu* tr = traits(GGML_TYPE_IQ4_NL);
        const ggml_type_traits_cpu* t8 = traits(GGML_TYPE_Q8_0);
        if (tr == nullptr || tr->vec_dot == nullptr || t8 == nullptr || t8->from_float == nullptr) return false;
        uint32_t seed = 4242u;
        auto rnd = [&seed] { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
        for (const int n : {64, 96, 160, 640}) {   // even and odd numbers of blocks: the odd one ends in the scalar tail
            constexpr int rows = 16;
            const size_t rb = ggml_row_size(GGML_TYPE_IQ4_NL, (int64_t) n), nb = (size_t) n / 32, bb = rb / nb;
            std::vector<uint8_t> w((size_t) rows * rb), act(ggml_row_size(GGML_TYPE_Q8_0, (int64_t) n));
            for (auto& b : w) b = (uint8_t) rnd();
            for (int r = 0; r < rows; ++r)
                for (size_t k = 0; k < nb; ++k) { uint8_t* d = &w[(size_t) r * rb + k * bb]; d[0] = 0x66; d[1] = 0x2e; }
            std::vector<float> x((size_t) n);
            for (auto& v : x) v = ((float) (rnd() % 2001) - 1000.f) * 0.001f;
            t8->from_float(x.data(), act.data(), n);
            std::vector<float> got((size_t) rows), want((size_t) rows);
            const void* hp[1] = {act.data()};
            float* op[1] = {got.data()};
            iq4nl_reference_rows(w.data(), rb, n, hp, 1, op, 0, rows);
            for (int r = 0; r < rows; ++r) tr->vec_dot(n, &want[(size_t) r], 0, w.data() + (size_t) r * rb, 0, act.data(), 0, 1);
            if (std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) != 0) {
                std::fprintf(stderr, "slenderengine: the window-invariant IQ4_NL rows differ from this ggml-cpu's dot (n=%d): its dot runs per token instead\n", n);
                return false;
            }
        }
        return true;
    }();
    return ok;
}

// The same check for the AVX-512 accumulation of IQ3_XXS / IQ3_S / IQ2_S gate/up rows (types 18, 21, 22), SwiGLU included.
bool iq512_reference_ok(int type) {
    static std::mutex mu;
    static std::map<int, bool> memo;
    std::lock_guard<std::mutex> lk(mu);
    if (const auto it = memo.find(type); it != memo.end()) return it->second;
    bool ok = false;
    const ggml_type_traits_cpu* tr = traits(type);
    const ggml_type_traits_cpu* t8 = traits(GGML_TYPE_Q8_K);
    if (tr != nullptr && tr->vec_dot != nullptr && t8 != nullptr && t8->from_float != nullptr) {
        constexpr int n = 2560, rows = 24;
        const size_t rb = ggml_row_size((ggml_type) type, n), nb = (size_t) n / 256, bb = rb / nb;
        std::vector<uint8_t> w((size_t) 2 * rows * rb), act(ggml_row_size(GGML_TYPE_Q8_K, n));
        uint32_t seed = 777u;
        auto rnd = [&seed] { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
        for (auto& b : w) b = (uint8_t) rnd();
        for (int r = 0; r < 2 * rows; ++r)
            for (size_t k = 0; k < nb; ++k) { uint8_t* d = &w[(size_t) r * rb + k * bb]; d[0] = 0x66; d[1] = 0x2e; }
        std::vector<float> x(n);
        for (auto& v : x) v = ((float) (rnd() % 2001) - 1000.f) * 0.001f;
        t8->from_float(x.data(), act.data(), n);
        std::vector<float> got((size_t) rows), want((size_t) rows);
        const void* ap[1] = {act.data()};
        float* fp[1] = {got.data()};
        iq512_reference_gu_rows(type, w.data(), rb, (size_t) rows * rb, n, ap, 1, fp, 0, rows);
        for (int r = 0; r < rows; ++r) {
            float g = 0.f, u = 0.f;
            tr->vec_dot(n, &g, 0, w.data() + (size_t) r * rb, 0, act.data(), 0, 1);
            tr->vec_dot(n, &u, 0, w.data() + (size_t) rows * rb + (size_t) r * rb, 0, act.data(), 0, 1);
            want[(size_t) r] = (g / (1.f + std::exp(-g))) * u;
        }
        ok = std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) == 0;
        if (!ok) std::fprintf(stderr, "slenderengine: the window-invariant 512-bit rows of type %d differ from this ggml-cpu's dot: its dot runs per token instead\n", type);
    }
    memo[type] = ok;
    return ok;
}

// 0.2.5: the 512-bit exact rows (iq512x_rows) take one token of an IQ3_XXS / IQ3_S expert only if this build's ggml-cpu dot gives
// the same bits on synthetic blocks of that type (a ggml built for AVX-512 may carry another summation order): checked once a type.
bool x512_one_ok(int type) {
    static std::mutex mu;
    static std::map<int, bool> memo;
    std::lock_guard<std::mutex> lk(mu);
    if (const auto it = memo.find(type); it != memo.end()) return it->second;
    bool ok = false;
    const ggml_type_traits_cpu* tr = traits(type);
    const ggml_type_traits_cpu* t8 = traits(GGML_TYPE_Q8_K);
    if (tr != nullptr && tr->vec_dot != nullptr && t8 != nullptr && t8->from_float != nullptr && iq512x_supported(type)) {
        constexpr int n = 2560, rows = 24;
        const size_t rb = ggml_row_size((ggml_type) type, n), nb = (size_t) n / 256, bb = rb / nb;
        std::vector<uint8_t> w((size_t) rows * rb), act(ggml_row_size(GGML_TYPE_Q8_K, n));
        uint32_t seed = 12345u;
        auto rnd = [&seed] { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
        for (auto& b : w) b = (uint8_t) rnd();
        for (int r = 0; r < rows; ++r)
            for (size_t k = 0; k < nb; ++k) { uint8_t* d = &w[(size_t) r * rb + k * bb]; d[0] = 0x66; d[1] = 0x2e; }   // d = ~0.1 (f16)
        std::vector<float> x(n);
        for (auto& v : x) v = ((float) (rnd() % 2001) - 1000.f) * 0.001f;
        t8->from_float(x.data(), act.data(), n);
        std::vector<float> got((size_t) rows), want((size_t) rows);
        const void* ap[1] = {act.data()};
        float* op[1] = {got.data()};
        iq512x_rows(type, w.data(), rb, n, ap, 1, op, 0, rows);
        for (int r = 0; r < rows; ++r) tr->vec_dot(n, &want[(size_t) r], 0, w.data() + (size_t) r * rb, 0, act.data(), 0, 1);
        ok = std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) == 0;
        if (!ok) std::fprintf(stderr, "slenderengine: the 512-bit exact one-token rows of type %d differ from this ggml-cpu's dot: not used\n", type);
    }
    memo[type] = ok;
    return ok;
}

void init_once() {
    static std::once_flag once;
    std::call_once(once, [] { ggml_cpu_init(); });
}

bool no_kq512() {
    static const bool off = [] {
        const char* v = std::getenv("SLENDER_NO_KQ512");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return off;
}

// SLENDER_KQ256_T1 (default 1 = ON, 0 = revert nt == 1 Q4_K/Q5_K/Q6_K to ggml-cpu for A/B testing):
// routes single-token Q4_K (12), Q5_K (13), Q6_K (14) through kq256's <1> path (intra-row prefetch +
// runtime AVX-VNNI vpdpwssd), 0-ULP bit-exact against ggml-cpu's AVX2 vec_dot.
bool kq256_t1_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_KQ256_T1");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
}

inline bool kq256_t1_type(int type) noexcept {
    return type == 12 || type == 13 || type == 14;
}

// SLENDER_IQ4XS_T1 (default 1 = ON, 0 = revert nt == 1 IQ4_XS on AVX2 to ggml-cpu for A/B testing):
// routes single-token IQ4_XS (23) on non-AVX-512 AVX2 CPUs through iq256's 2-subblock 32B decode +
// vectorized 8-scale + AVX-VNNI vpdpwssd kernel, 0-ULP bit-exact against ggml-cpu's AVX2 vec_dot.
bool iq4xs_t1_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_IQ4XS_T1");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
}

}  // namespace

bool native_experts_available() noexcept { return true; }

// The "is this format handled by that kernel" questions, answered here and not next to the kernels: iq_avx512.cpp is
// compiled for AVX-512 and iq_avx2.cpp / kq_avx2.cpp for AVX2, and native_gu_rows asks these on every CPU before it
// has checked what the CPU can run.  A function in a wide-ISA file may use that ISA anywhere in its body, so an
// answer that is only a comparison must not come from one (#795).
bool iq512_supported(int type) noexcept {
    return type == 16 || type == 17 || type == 18 || type == 20 || type == 21 || type == 22 || type == 23 || type == 29;
}

bool iq256_supported(int type) noexcept {
    return type == 16 || type == 17 || type == 18 || type == 20 || type == 21 || type == 22 || type == 23 || type == 29;
}

bool kq512_supported(int type) noexcept {
    return type == 2 || type == 3 || type == 6 || type == 7 || type == 8 ||
           type == 10 || type == 11 || type == 12 || type == 13 || type == 14;
}

bool kq256_supported(int type) noexcept {
    return type == 2 || type == 3 || type == 6 || type == 7 || type == 8 ||
           type == 10 || type == 11 || type == 12 || type == 13 || type == 14;
}

bool native_fmt(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, NativeFmt& f, std::string& err) {
    return native_fmt(gu_type, gu_type, d_type, n_embd, n_ff, f, err);
}

bool native_fmt(int gate_type, int up_type, int d_type, int64_t n_embd, int64_t n_ff, NativeFmt& f, std::string& err) {
    // Native EXL3 trellis experts (self-contained Exl3ExpertHeader + FP16 suh/svh + trellises, raw FP32 activations).
    const bool exl3_g = slender::kernels::is_exl3_type(gate_type);
    const bool exl3_u = slender::kernels::is_exl3_type(up_type);
    const bool exl3_d = slender::kernels::is_exl3_type(d_type);
    if (exl3_g || exl3_u || exl3_d) {
        if (!(exl3_g && exl3_u && exl3_d)) {
            err = "native experts: EXL3 expert cannot mix EXL3 and non-EXL3 projections";
            return false;
        }
        const int bg = slender::kernels::exl3_bpw_x2(gate_type);
        const int bu = slender::kernels::exl3_bpw_x2(up_type);
        const int bd = slender::kernels::exl3_bpw_x2(d_type);
        const size_t total = slender::kernels::exl3_expert_blob_bytes(n_embd, n_ff, bg, bu, bd);
        if (total == 0) {
            err = "native experts: invalid EXL3 expert geometry";
            return false;
        }
        const size_t act_bytes = static_cast<size_t>(n_embd) * sizeof(float);
        const size_t h_bytes = static_cast<size_t>(n_ff) * sizeof(float);
        if (act_bytes > kNativeActBytes || h_bytes > kNativeHBytes || n_ff > kNativeFFMax) {
            err = "native experts: EXL3 activation or intermediate width larger than the pool's buffers";
            return false;
        }
        const slender::kernels::Exl3BlobOffsets lay =
            slender::kernels::exl3_expert_blob_offsets(n_embd, n_ff, bg, bu, bd);
        f = NativeFmt{};
        f.gu_type = gate_type;
        f.up_type = up_type;
        f.d_type = d_type;
        f.gu_act = (int) GGML_TYPE_F32;
        f.up_act = (int) GGML_TYPE_F32;
        f.d_act = (int) GGML_TYPE_F32;
        f.n_embd = n_embd;
        f.n_ff = n_ff;
        f.up_off = lay.up_off;
        f.down_off = lay.down_off;
        f.bytes = lay.total_bytes;
        f.act_bytes = act_bytes;
        f.up_act_bytes = act_bytes;
        f.up_act_off = 0;
        f.h_bytes = h_bytes;
        return true;
    }
    init_once();
    // The trellis types (Gyro, ggml types 144-146) are not in a ggml built from upstream (and an upstream ggml indexes its
    // type table by the id, so asking it about 144 reads past the table): their geometry and activation format (Q8_0)
    // are known here, and their rows run on tq_cpu.hpp.
    const bool tq_g = tq_supported(gate_type), tq_u = tq_supported(up_type), tq_d = tq_supported(d_type);
    const ggml_type_traits_cpu* tg = tq_g ? nullptr : traits(gate_type);
    const ggml_type_traits_cpu* tu = tq_u ? nullptr : traits(up_type);
    const ggml_type_traits_cpu* td = tq_d ? nullptr : traits(d_type);
    if ((!tq_g && (tg == nullptr || tg->vec_dot == nullptr)) ||
        (!tq_u && (tu == nullptr || tu->vec_dot == nullptr)) ||
        (!tq_d && (td == nullptr || td->vec_dot == nullptr))) {
        const int bad = (!tq_g && !(tg && tg->vec_dot)) ? gate_type
                        : ((!tq_u && !(tu && tu->vec_dot)) ? up_type : d_type);
        err = "native experts: ggml-cpu has no dot product for type " + std::to_string(bad);
        return false;
    }
    const ggml_type vdt_g = tq_g ? GGML_TYPE_Q8_0 : tg->vec_dot_type;
    const ggml_type vdt_u = tq_u ? GGML_TYPE_Q8_0 : tu->vec_dot_type;
    const ggml_type vdt_d = tq_d ? GGML_TYPE_Q8_0 : td->vec_dot_type;
    const ggml_type_traits_cpu* ag = traits(vdt_g);
    const ggml_type_traits_cpu* au = traits(vdt_u);
    const ggml_type_traits_cpu* ad = traits(vdt_d);
    if (ag == nullptr || ag->from_float == nullptr || au == nullptr || au->from_float == nullptr ||
        ad == nullptr || ad->from_float == nullptr) {
        err = "native experts: ggml-cpu cannot quantize an activation for this layer";
        return false;
    }
    if ((tq_g ? n_embd % kTqBlock : n_embd % ggml_blck_size((ggml_type) gate_type)) ||
        (tq_u ? n_embd % kTqBlock : n_embd % ggml_blck_size((ggml_type) up_type)) ||
        (tq_d ? n_ff % kTqBlock : n_ff % ggml_blck_size((ggml_type) d_type)) ||
        n_embd % ggml_blck_size(vdt_g) || n_embd % ggml_blck_size(vdt_u) || n_ff % ggml_blck_size(vdt_d)) {
        err = "native experts: expert geometry is not whole blocks";
        return false;
    }
    f.gu_type = gate_type;
    f.up_type = up_type;
    f.d_type = d_type;
    f.gu_act = (int) vdt_g;
    f.up_act = (int) vdt_u;
    f.d_act = (int) vdt_d;
    f.n_embd = n_embd;
    f.n_ff = n_ff;
    f.gu_row = tq_g ? (size_t) (n_embd / kTqBlock) * tq_block_bytes(gate_type) : ggml_row_size((ggml_type) gate_type, n_embd);
    f.up_row = tq_u ? (size_t) (n_embd / kTqBlock) * tq_block_bytes(up_type) : ggml_row_size((ggml_type) up_type, n_embd);
    f.d_row = tq_d ? (size_t) (n_ff / kTqBlock) * tq_block_bytes(d_type) : ggml_row_size((ggml_type) d_type, n_ff);
    f.up_off = f.gu_row * (size_t) n_ff;
    f.down_off = f.up_off + f.up_row * (size_t) n_ff;
    f.bytes = f.down_off + f.d_row * (size_t) n_embd;
    f.tail_off = 0;
    // NVFP4 in any projection: one scale tail per blob; a mixed expert (e.g. NVFP4 gate/up + Q8_0 down) has 1.0 for
    // the other projection's scale (tools/iq_pack.py), so every path below multiplies by the tail unconditionally
    if (gate_type == kNvfp4Type || up_type == kNvfp4Type || d_type == kNvfp4Type) {
        f.tail_off = f.bytes;
        f.bytes += kNvfp4Tail;
    }
    f.act_bytes = ggml_row_size(vdt_g, n_embd);
    f.up_act_bytes = ggml_row_size(vdt_u, n_embd);
    f.up_act_off = (vdt_u == vdt_g) ? 0 : ((f.act_bytes + 63u) & ~(size_t) 63u);
    f.h_bytes = ggml_row_size(vdt_d, n_ff);
    if (f.act_bytes > kNativeActBytes || (f.up_act_off + f.up_act_bytes) > kNativeActBytes ||
        f.h_bytes > kNativeHBytes || n_ff > kNativeFFMax) {
        err = "native experts: activation or intermediate width larger than the pool's buffers";
        return false;
    }
    return true;
}

namespace {
// Q8_K (the activations of every i-quant row): ggml-cpu's x86 quantizer is the scalar reference, ~3 us per token
// and layer on the host before the pool can start; q8k_quant_avx2 writes the same bytes.  cpu_avx2_ok() too:
// iq_avx2.cpp is compiled for AVX2 (an AVX-only CPU, or SLENDER_FORCE_ISA=avx, keeps ggml's).  SLENDER_NO_Q8K_AVX2=1:
// ggml's on any CPU.
bool q8k_avx2(int type) {
    static const bool on = cpu_avx2_ok() && std::getenv("SLENDER_NO_Q8K_AVX2") == nullptr;
    return on && type == (int) GGML_TYPE_Q8_K;
}
// the older CPUs' copy (iq_avx1.cpp): byte-identical like the AVX-2 one, and only where AVX2 is absent (same
// policy as SLENDER_NO_IQ128 above; SLENDER_NO_Q8K_AVX1=1 keeps ggml's scalar reference on those CPUs).
bool q8k_avx1(int type) {
    static const bool on = !cpu_avx2_ok() && cpu_avx1_ok() && std::getenv("SLENDER_NO_Q8K_AVX1") == nullptr;
    return on && type == (int) GGML_TYPE_Q8_K;
}
}  // namespace

// SLENDER_ACT_DUMP=<prefix> (research, off by default): the second moments of the vectors that enter the CPU experts, in the
// basis the experts use (after the Hadamard rotation of a folded layer): per layer the gate/up input (the token's hidden
// state, once per token) and the down input (the SwiGLU output, once per routed expert).  SLENDER_ACT_DUMP_LAYERS=10,20 picks
// the layers (default none), SLENDER_ACT_DUMP_COV=1 adds the full covariance.  Files <prefix>_L<l>_<gu|dn>.bin: int64 n,
// int64 count, double sum x^2 [n], (double sum x x^T [n*n]); rewritten every 2000 records and at exit.
namespace {
struct ActAcc {
    int64_t n = 0, count = 0;
    std::vector<double> sq, cov;
};
struct ActDump {
    bool on = false, cov = false;
    std::string prefix;
    std::vector<int> layers;
    std::map<std::pair<int, int>, ActAcc> acc;
    std::mutex mu;
    int64_t records = 0;
    ActDump() {
        const char* p = std::getenv("SLENDER_ACT_DUMP");
        if (p == nullptr || *p == 0) return;
        prefix = p;
        cov = std::getenv("SLENDER_ACT_DUMP_COV") != nullptr && std::atoi(std::getenv("SLENDER_ACT_DUMP_COV")) != 0;
        if (const char* l = std::getenv("SLENDER_ACT_DUMP_LAYERS")) {
            std::string s(l);
            size_t at = 0;
            while (at < s.size()) {
                layers.push_back(std::atoi(s.c_str() + at));
                const size_t c = s.find(',', at);
                if (c == std::string::npos) break;
                at = c + 1;
            }
        }
        on = !layers.empty();
        if (on) std::atexit([] { act_dump_flush(); });
    }
    static void act_dump_flush();
};
ActDump& act_dump() {
    static ActDump* d = new ActDump;   // never destroyed: the atexit flush must still find it
    return *d;
}
void ActDump::act_dump_flush() {
    ActDump& d = act_dump();
    std::lock_guard<std::mutex> lk(d.mu);
    for (auto& kv : d.acc) {
        const std::string path = d.prefix + "_L" + std::to_string(kv.first.first) + (kv.first.second ? "_dn.bin" : "_gu.bin");
        FILE* f = std::fopen((path + ".tmp").c_str(), "wb");
        if (!f) continue;
        std::fwrite(&kv.second.n, 8, 1, f);
        std::fwrite(&kv.second.count, 8, 1, f);
        std::fwrite(kv.second.sq.data(), 8, kv.second.sq.size(), f);
        if (!kv.second.cov.empty()) std::fwrite(kv.second.cov.data(), 8, kv.second.cov.size(), f);
        std::fclose(f);
        std::rename((path + ".tmp").c_str(), path.c_str());
    }
}
void act_dump_record(int layer, int kind, const float* v, int64_t n) {
    ActDump& d = act_dump();
    if (std::find(d.layers.begin(), d.layers.end(), layer) == d.layers.end()) return;
    std::lock_guard<std::mutex> lk(d.mu);
    ActAcc& a = d.acc[{layer, kind}];
    if (a.n == 0) {
        a.n = n;
        a.sq.assign((size_t) n, 0.0);
        if (d.cov) a.cov.assign((size_t) n * (size_t) n, 0.0);
    }
    for (int64_t i = 0; i < n; ++i) a.sq[(size_t) i] += (double) v[i] * v[i];
    if (d.cov)
        for (int64_t i = 0; i < n; ++i) {
            double* row = a.cov.data() + (size_t) i * (size_t) n;
            const double vi = v[i];
            for (int64_t j = 0; j < n; ++j) row[j] += vi * v[j];
        }
    ++a.count;
    if (++d.records % (d.cov ? 400000 : 2000) == 0) {
        d.mu.unlock();
        ActDump::act_dump_flush();
        d.mu.lock();
    }
}
}  // namespace

void native_quant_act(const NativeFmt& f, const float* x, void* dst) {
    if (slender::kernels::is_exl3_type(f.gu_type)) {
        if (act_dump().on) act_dump_record(f.layer, 0, x, f.n_embd);
        std::memcpy(dst, x, static_cast<size_t>(f.n_embd) * sizeof(float));
        return;
    }
    if (f.had_gu) {   // Hadamard-folded gate/up: quantize H (s * x), never x itself (hadamard.hpp)
        thread_local std::vector<float> tmp;
        tmp.assign(x, x + f.n_embd);
        hadamard_rotate(tmp.data(), (int) f.n_embd, f.had_block, f.gu_signs);
        x = tmp.data();
    }
    if (act_dump().on) act_dump_record(f.layer, 0, x, f.n_embd);
    auto quant_one = [&](int act_type, void* out) {
        if (q8k_avx2(act_type)) { q8k_quant_avx2(x, out, f.n_embd); return; }
        if (q8k_avx1(act_type)) { q8k_quant_avx1(x, out, f.n_embd); return; }
        traits(act_type)->from_float(x, out, f.n_embd);
    };
    quant_one(f.gu_act, dst);
    if (f.up_act_off != 0) {
        quant_one(f.eff_up_act(), static_cast<uint8_t*>(dst) + f.up_act_off);
    }
}

void native_quant_h(const NativeFmt& f, const float* h, void* dst) {
    if (slender::kernels::is_exl3_type(f.d_type)) {
        if (act_dump().on) act_dump_record(f.layer, 1, h, f.n_ff);
        std::memcpy(dst, h, static_cast<size_t>(f.n_ff) * sizeof(float));
        return;
    }
    if (f.had_d) {
        thread_local std::vector<float> tmp;
        tmp.assign(h, h + f.n_ff);
        hadamard_rotate(tmp.data(), (int) f.n_ff, f.had_block, f.d_signs);
        h = tmp.data();
    }
    if (act_dump().on) act_dump_record(f.layer, 1, h, f.n_ff);
    if (q8k_avx2(f.d_act)) { q8k_quant_avx2(h, dst, f.n_ff); return; }
    if (q8k_avx1(f.d_act)) { q8k_quant_avx1(h, dst, f.n_ff); return; }
    traits(f.d_act)->from_float(h, dst, f.n_ff);
}

int native_gu_mt_min(int gu_type) {
    if (slender::kernels::is_exl3_type(gu_type)) return 1;
    // #152: from how many tokens the multi-token kernels run (ggml's vec_dot below that).  The default 2 is the
    // measured-fastest rule, but a token's expert rows then round differently alone than in a group, so greedy output
    // can depend on how many drafts a verify window held.  SLENDER_IQ_MT_MIN=1 (opt-in, 0.1.30) uses the multi-token
    // kernels for every group: output independent of the drafting, at a measured -1..-3% decode on IQ3_S (AVX-512).
    static const char* env = std::getenv("SLENDER_IQ_MT_MIN");
    static const int mt_min = env ? std::atoi(env) : 2;
    // IQ3_S where the AVX-2 kernel gathers its grid (cpu_gather_fast, unless SLENDER_IQ256_GATHER=0) on a CPU without
    // AVX-512: there that kernel beats ggml's dot for ONE token too (14900KF P-core, an expert's gate/up rows: 0.34 ->
    // 0.19 ms; its E-cores, which keep the scalar decode: 0.71 -> 0.68), and in decode most CPU experts serve one token
    // of the window.  So IQ3_S takes it for every group, and those rows no longer depend on the drafting.  A machine-
    // wide rule, not a per-core one: every core rounds an expert the same.  Every probe here is in expert_layout.cpp
    // and cpu_avx2_ok() comes first, so no AVX2 code runs before the check.  SLENDER_IQ_MT_MIN set keeps its rule.
    // Opt-in (SLENDER_IQ3S_MT1=1): it changes a lone token's IQ3_S rounding on those CPUs, so the default stays 0.1.39's.
    static const bool iq3s_one = env == nullptr && std::getenv("SLENDER_IQ3S_MT1") != nullptr && cpu_avx2_ok() && std::getenv("SLENDER_NO_IQ256") == nullptr &&
                                 !cpu_avx512_ok() && iq256_gather_setting() != 0 && cpu_gather_fast();
    static const bool iq4xs_one = env == nullptr && iq4xs_t1_enabled() &&
                                  ((cpu_avx512_ok() && std::getenv("SLENDER_NO_IQ512") == nullptr) ||
                                   (cpu_avx2_ok() && std::getenv("SLENDER_NO_IQ256") == nullptr));
    if (iq3s_one && gu_type == 21) return 1;
    if (iq4xs_one && gu_type == 23) return 1;
    return mt_min;
}

template <NativeArithmetic Arithmetic>
void native_down_rows_impl(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out,
                           int r0, int r1);

template <NativeArithmetic Arithmetic>
void native_gu_rows_impl(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff,
                    int r0, int r1) {
    if (slender::kernels::is_exl3_type(f.gu_type)) {
        exl3_expert_gu_rows(blob, act, nt, static_cast<int>(f.n_embd), static_cast<int>(f.n_ff), ff, r0, r1, f.act);
        return;
    }
    if (f.mixed_gu()) {
        // Mixed gate_type != up_type: compute gate and up separately using each type's own single-matrix row
        // dispatcher and activation format (up's activation sits at act[t] + f.up_act_off when vec_dot_types differ),
        // then apply optional NVFP4 tail scales and SwiGLU/GeGLU.
        float sg = 1.f, su = 1.f;
        if (f.tail_off) {
            float tail[4];
            std::memcpy(tail, blob + f.tail_off, sizeof tail);
            sg = tail[0];
            su = tail[1];
        }
        NativeFmt fg = f;
        fg.d_type = f.gu_type;
        fg.d_act = f.gu_act;
        fg.d_row = f.gu_row;
        fg.n_ff = f.n_embd;
        fg.down_off = 0;
        fg.tail_off = 0;
        NativeFmt fu = fg;
        fu.d_type = f.eff_up_type();
        fu.d_act = f.eff_up_act();
        fu.d_row = f.eff_up_row();
        const size_t up_row = f.eff_up_row();
        float gbuf[MAXT][64], ubuf[MAXT][64];
        float* gp[MAXT];
        float* up[MAXT];
        const void* act_g[MAXT];
        const void* act_u[MAXT];
        for (int t0 = 0; t0 < nt; t0 += MAXT) {
            const int tcnt = (std::min)(nt - t0, MAXT);
            for (int k = 0; k < tcnt; ++k) {
                gp[k] = gbuf[k];
                up[k] = ubuf[k];
                act_g[k] = act[t0 + k];
                act_u[k] = static_cast<const uint8_t*>(act[t0 + k]) + f.up_act_off;
            }
            for (int c0 = r0; c0 < r1; c0 += 64) {
                const int cnt = (std::min)(r1 - c0, 64);
                native_down_rows_impl<Arithmetic>(fg, blob + (size_t) c0 * f.gu_row, act_g, tcnt, gp, 0, cnt);
                native_down_rows_impl<Arithmetic>(fu, blob + f.up_off + (size_t) c0 * up_row, act_u, tcnt, up, 0, cnt);
                for (int k = 0; k < tcnt; ++k) {
                    float* dst = ff[t0 + k] + c0;
                    for (int i = 0; i < cnt; ++i) {
                        const float g = gbuf[k][i] * sg;
                        const float u = ubuf[k][i] * su;
                        if (f.act == 1)
                            dst[i] = 0.5f * g * (1.0f + std::tanh(0.7978845608028654f * g * (1.0f + 0.044715f * g * g))) * u;
                        else
                            dst[i] = (g / (1.f + std::exp(-g))) * u;
                    }
                }
            }
        }
        return;
    }
    if (f.act == 1) {   // MM2b GeGLU (Gemma 4): fast AVX-512 / AVX2+VNNI K-quant & legacy kernels + IQ + ggml fallback
        if (cpu_avx512_ok() && !no_kq512() && kq512_supported(f.gu_type) && nt >= 1) {
            kq512_gu_rows_geglu(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
            return;
        }
        static const bool kq_geglu = [] {
            const char* v = std::getenv("SLENDER_KQ256");
            return cpu_avx2_ok() && (v == nullptr || std::atoi(v) != 0);
        }();
        if (kq_geglu && kq256_supported(f.gu_type) && nt >= 1) {
            kq256_gu_rows_geglu(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
            return;
        }
        static const bool avx512_g = cpu_avx512_ok() && std::getenv("SLENDER_NO_IQ512") == nullptr;
        static const bool avx2_g = cpu_avx2_ok() && std::getenv("SLENDER_NO_IQ256") == nullptr;
        if ((avx512_g && iq512_supported(f.gu_type)) || (avx2_g && iq256_supported(f.gu_type))) {
            const int n = (int) f.n_embd;
            float gbuf[MAXT][64], ubuf[MAXT][64];
            float* gp[MAXT];
            float* up[MAXT];
            for (int t = 0; t < nt; ++t) { gp[t] = gbuf[t]; up[t] = ubuf[t]; }
            for (int c0 = r0; c0 < r1; c0 += 64) {
                const int cnt = (std::min)(r1 - c0, 64);
                if (avx512_g && iq512_supported(f.gu_type)) {
                    iq512_rows(f.gu_type, blob + (size_t) c0 * f.gu_row, f.gu_row, n, act, nt, gp, 0, cnt);
                    iq512_rows(f.gu_type, blob + f.up_off + (size_t) c0 * f.gu_row, f.gu_row, n, act, nt, up, 0, cnt);
                } else {
                    iq256_rows(f.gu_type, blob + (size_t) c0 * f.gu_row, f.gu_row, n, act, nt, gp, 0, cnt);
                    iq256_rows(f.gu_type, blob + f.up_off + (size_t) c0 * f.gu_row, f.gu_row, n, act, nt, up, 0, cnt);
                }
                for (int t = 0; t < nt; ++t) {
                    for (int i = 0; i < cnt; ++i) {
                        const float g = gbuf[t][i];
                        ff[t][c0 + i] =
                            0.5f * g * (1.0f + std::tanh(0.7978845608028654f * g * (1.0f + 0.044715f * g * g))) *
                            ubuf[t][i];
                    }
                }
            }
            return;
        }
        const ggml_vec_dot_t dot = traits(f.gu_type)->vec_dot;
        const int n = (int) f.n_embd;
        const int pf = kq_prefetch_rows();
        for (int r = r0; r < r1; ++r) {
            const uint8_t* gr = blob + (size_t) r * f.gu_row;
            const uint8_t* ur = blob + f.up_off + (size_t) r * f.gu_row;
            const bool do_pf = pf > 0 && r + pf < r1;
            for (int t = 0; t < nt; ++t) {
                float g = 0.f, u = 0.f;
                if (t == 0 && do_pf) prefetch_row(gr + (size_t) pf * f.gu_row, f.gu_row, 6);
                dot(n, &g, 0, gr, 0, act[t], 0, 1);
                if (t == 0 && do_pf) prefetch_row(ur + (size_t) pf * f.gu_row, f.gu_row, 6);
                dot(n, &u, 0, ur, 0, act[t], 0, 1);
                ff[t][r] = 0.5f * g * (1.0f + std::tanh(0.7978845608028654f * g * (1.0f + 0.044715f * g * g))) * u;
            }
        }
        return;
    }
    // the multi-token kernels decode the weights once for all tokens: 2.0-2.4x ggml-cpu at three tokens, no faster
    // at one (all are bound by the codebook lookups, ~5 GB/s per core), measured by native_expert_parity.  AVX-512
    // first, then the AVX-2 one (Zen 2/3, Intel 12th-14th gen).  SLENDER_NO_IQ512 drops an AVX-512 CPU to the
    // AVX-2 kernel, SLENDER_NO_IQ256 drops the AVX-2 kernel; ggml-cpu's single-token vec_dot is reached only with
    // both set (and on a CPU without AVX-512, SLENDER_NO_IQ512 changes nothing).
    static const bool avx512 = cpu_avx512_ok() && std::getenv("SLENDER_NO_IQ512") == nullptr;
    // SLENDER_NO_IQ256 drops the AVX-2 kernel.  cpu_avx2_ok() is ALSO required: iq_avx2.cpp and kq_avx2.cpp
    // are compiled /arch:AVX2 and use AVX2 and FMA3, so calling them on a CPU without either is an
    // illegal instruction, not a slow path.  The gate sat next to `avx512` above, which does test
    // cpu_avx512_ok(), and that asymmetry is what let a pre-Haswell CPU reach iq256_gu_rows.
    // Without it this falls through to ggml-cpu's vec_dot below, which is compiled for whatever
    // baseline the build selected (AVX1 here) and covers the same types - IQ2_XXS and IQ2_S among
    // them.  That path loops over tokens itself, so it is correct for any `nt`, not just one.
    static const bool avx2 = cpu_avx2_ok() && std::getenv("SLENDER_NO_IQ256") == nullptr;
    // The older-CPU tier (SLENDER_ISA_FLOOR=avx builds): without it every expert on such a CPU runs on ggml-cpu's
    // scalar _generic dots.  Only where AVX2 is absent, so a modern CPU's rounding never moves (and
    // SLENDER_NO_IQ256=1 there still means ggml, as before).  iq_avx1.cpp is compiled for AVX and gated on
    // cpu_avx1_ok().  Measured on an E5-2470 v2 (iq_avx1_parity --bench): 1.2-3.1x ggml's dot from two tokens on,
    // at one token ggml's auto-vectorized generic loop matches the 128-bit kernel - so the same #152 mt_min rule
    // as the AVX-2 kernels, and SLENDER_IQ_MT_MIN=1 takes the kernel for one token too (its rows are then
    // independent of the drafting: iq_avx1_parity checks every width bit for bit).
    static const bool avx1 = !cpu_avx2_ok() && cpu_avx1_ok() && std::getenv("SLENDER_NO_IQ128") == nullptr;
    // The exact rows are ggml-cpu's AVX2 single-token dot bit for bit, so they need ggml-cpu itself built for AVX2 and
    // not AVX-512 (ggml_cpu_has_*): a SLENDER_ISA_FLOOR build runs ggml's AVX1/SSE dots, a native build on an AVX-512 CPU
    // run with SLENDER_FORCE_AVX2=1 runs its AVX-512 one, and both round differently (#2215's guard).
    static const bool exact_one = [] {
        const char* v = std::getenv("SLENDER_CPU_IQ_ALL_EXACT1");
        return v && v[0] == '1' && v[1] == 0 && ggml_cpu_has_avx2() && !ggml_cpu_has_avx512();
    }();
    // only where ggml's dot runs today (below the #152 multi-token rule): with SLENDER_IQ_MT_MIN=1 a lone token keeps the
    // multi-token kernel, so a token's rows still do not depend on how many tokens share its expert
    if (exact_one && nt == 1 && nt < native_gu_mt_min(f.gu_type) && avx2 && !cpu_avx512_ok() &&
        (f.gu_type == 16 || f.gu_type == 17 || f.gu_type == 18 || f.gu_type == 21 || f.gu_type == 22)) {
        static std::once_flag announced;
        std::call_once(announced, [] { std::fprintf(stderr, "slender ab: GATE=SLENDER_CPU_IQ_ALL_EXACT1 active=1\n"); });
        iq256_gu_rows_exact_one(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act[0], ff[0], r0, r1);
        return;
    }
    // 0.2.5 (AVX-512 CPUs where a gather is cheap: Intel Sapphire Rapids and later): ONE token of an IQ3_XXS / IQ3_S expert on the
    // 512-bit exact rows, ggml-cpu's single-token AVX2 dot bit for bit with the grid words gathered: 1.3x ggml's dot on a Xeon 8468
    // (x512_bench), the same output.  Where the multi-token rule (#152) already sends one token to the multi-token kernel
    // (SLENDER_IQ_MT_MIN=1) that stays; SLENDER_NO_IQ512X1=1 turns this off; the first use checks the bits against this ggml.
    static const bool x512_one = avx512 && iq512_gather_on() && std::getenv("SLENDER_NO_IQ512X1") == nullptr;
    if (x512_one && nt == 1 && nt < native_gu_mt_min(f.gu_type) && f.tail_off == 0 && (f.gu_type == 18 || f.gu_type == 21) &&
        x512_one_ok(f.gu_type)) {
        const int n1 = (int) f.n_embd;
        float g[64], u[64];
        float* gp[1] = {g};
        float* up[1] = {u};
        for (int c0 = r0; c0 < r1; c0 += 64) {
            const int c1 = std::min(r1, c0 + 64);
            iq512x_rows(f.gu_type, blob + (size_t) c0 * f.gu_row, f.gu_row, n1, act, 1, gp, 0, c1 - c0);
            iq512x_rows(f.gu_type, blob + f.up_off + (size_t) c0 * f.gu_row, f.gu_row, n1, act, 1, up, 0, c1 - c0);
            for (int r = c0; r < c1; ++r) ff[0][r] = (g[r - c0] / (1.f + std::exp(-g[r - c0]))) * u[r - c0];
        }
        return;
    }
    const int mt_min = native_gu_mt_min(f.gu_type);   // #152
    const bool singleton_iq = Arithmetic == NativeArithmetic::WindowInvariant && mt_min > 1;
    // K-quant & legacy 512-bit AVX-512 VNNI kernels (Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K):
    // 0-ULP bit-exact against kq256 / ggml-cpu AVX2 vec_dot; enabled at nt >= 1 because portable builds compile
    // ggml-cpu without AVX-512 VNNI.  SLENDER_NO_KQ512=1 opts out to kq256 below.
    if (cpu_avx512_ok() && !no_kq512() && kq512_supported(f.gu_type) && nt >= 1 &&
        (Arithmetic == NativeArithmetic::Default || (ggml_cpu_has_avx2() && ggml_cpu_has_fma()))) {
        kq512_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
        return;
    }
    // K-quant & legacy multi-token AVX2 kernels: unpack each weight block once across all nt tokens,
    // bit-exact against ggml-cpu's AVX2 vec_dot (any group size, no #152 rule).  Default ON on AVX2 unless
    // SLENDER_KQ256=0 is explicitly set (nt == 1 stays on ggml's dot below: same bits, less overhead).
    static const bool kq = [] {
        const char* v = std::getenv("SLENDER_KQ256");
        return cpu_avx2_ok() && (v == nullptr || std::atoi(v) != 0);
    }();
    // Q8_0 (type 8) multi-token verify (nt >= 2): enabled by default on AVX2 (SLENDER_NO_KQ256_Q8=1 disables) so
    // CPU-offloaded Q8_0 experts are read from RAM once across all verify tokens instead of nt times; bit-exact
    // against ggml's AVX2 vec_dot_q8_0_q8_0 (nt == 1 stays on ggml's dot below).
    static const bool kq_q8 = [] {
        const char* v = std::getenv("SLENDER_NO_KQ256_Q8");
        return cpu_avx2_ok() && (v == nullptr || std::atoi(v) == 0);
    }();
    // KQ matches the ggml AVX2/FMA dot; Q4_K/Q5_K/Q6_K also take kq256 at nt == 1 (SLENDER_KQ256_T1=0 opts out).
    const bool gu_kq = (kq && f.gu_type != 8 && kq256_supported(f.gu_type)) || (kq_q8 && f.gu_type == 8);
    const int gu_kq_min = (kq256_t1_enabled() && kq256_t1_type(f.gu_type)) ? 1 : 2;
    if (gu_kq && nt >= gu_kq_min &&
        (Arithmetic == NativeArithmetic::Default || gu_kq_min == 1 || (ggml_cpu_has_avx2() && ggml_cpu_has_fma()))) {
        kq256_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
        return;
    }
    // The trellis types (TQ2_T / TQK6 / TQK7): Slender's own kernels (tq_cpu.hpp), for every group size - they decode
    // a block once for all the tokens and give each token the same bits whatever the group (no #152 rule needed).
    if (tq_rows_own(f.gu_type)) {
        tq_gu_rows(tq_isa(), f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
        return;
    }
    // IQ1_M (type 29): bit-exact against ggml's AVX2 vec_dot_iq1_m_q8_K for any nt.
    if (f.gu_type == 29 &&
        (Arithmetic == NativeArithmetic::Default || (ggml_cpu_has_avx2() && ggml_cpu_has_fma()))) {
        if (avx512 && nt >= 1) {
            iq512_gu_rows(29, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
            return;
        }
        if (avx2 && nt >= mt_min) {
            iq256_gu_rows(29, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
            return;
        }
    }
    // IQ4_NL (type 20) multi-token gate/up: AVX-512 first, then AVX2 (SLENDER_NO_IQ4NL opts out).
    static const bool iq4nl_mt = std::getenv("SLENDER_NO_IQ4NL") == nullptr;
    if (f.gu_type == 20 && iq4nl_mt && nt >= mt_min && !singleton_iq) {
        if (avx512) {
            iq512_gu_rows(20, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
            return;
        }
        if (avx2) {
            iq256_gu_rows(20, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
            return;
        }
    }
    // IQ4_XS (type 23): 0-ULP bit-exact against ggml-cpu's AVX2 vec_dot for any nt >= 1 (SLENDER_IQ4XS_T1=0 reverts
    // nt == 1 to ggml-cpu): AVX-512 first, then AVX2 (2-subblock 32B decode + vectorized 8-scale + AVX-VNNI).
    if (f.gu_type == 23 && iq4xs_t1_enabled() && nt >= 1) {
        if (avx512) {
            iq512_gu_rows(23, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
            return;
        }
        if (avx2) {
            iq256_gu_rows(23, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
            return;
        }
    }
    // Each kernel runs only for the formats it implements: AVX-512 first when supported, falling back to AVX-2
    // whenever iq512_supported(f.gu_type) is false or AVX-512 is unavailable/disabled.
    if (nt >= mt_min && f.gu_type != 20 && f.gu_type != 29 &&
        (iq512_supported(f.gu_type) || iq256_supported(f.gu_type))) {
        if (singleton_iq) {
#if defined(__x86_64__) || defined(_M_X64)
            if (avx512 && ggml_cpu_has_avx2() && ggml_cpu_has_fma() &&
                (f.gu_type == 18 || f.gu_type == 21 || f.gu_type == 22) && iq512_reference_ok(f.gu_type)) {
                iq512_reference_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
                return;
            }
#endif
            // Otherwise use the singleton dot below, keeping its row-major weight reuse across tokens.
        } else {
            if (avx512 && iq512_supported(f.gu_type)) {
                iq512_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
                return;
            }
            if (avx2 && iq256_supported(f.gu_type)) {
                iq256_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
                return;
            }
        }
    }
    if (!singleton_iq && avx1 && nt >= mt_min && iq128_supported(f.gu_type)) {
        iq128_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
        return;
    }
    const int n = (int) f.n_embd;
    // NVFP4: the per-expert global scales from the blob's tail (1 and 1 otherwise). s_down goes on the down output:
    // folded into up it left the hidden near 1e-5, whose Q8_0 block scale is an FP16 subnormal (expert error 2-12%)
    float sg = 1.f, su = 1.f;
    if (f.tail_off) {
        float tail[4];
        std::memcpy(tail, blob + f.tail_off, sizeof tail);
        sg = tail[0];
        su = tail[1];
    }
    // NVFP4 in 512-bit lanes: ggml's arithmetic, blocks decoded once per window; 1.8x at one token, 3.7x at seven
    // (nvfp4_avx512_parity). SLENDER_NO_NVFP4_512 falls back to ggml-cpu.
    static const bool nvfp4_512 = cpu_avx512_ok() && std::getenv("SLENDER_NO_NVFP4_512") == nullptr;
    if (f.gu_type == kNvfp4Type && nvfp4_512 && nvfp4_512_fits(n)) {
        nvfp4_512_gu_rows(blob, f.gu_row, f.up_off, n, act, nt, ff, r0, r1, sg, su);
        return;
    }
    // Without AVX-512: the same rows in 256-bit lanes, bit-equal to ggml-cpu's AVX2 dot below; 2.0-2.4x it at 4-8
    // tokens, 2x under DRAM load with 6 threads (nvfp4_avx512_parity). SLENDER_NO_NVFP4_256 falls back to ggml-cpu.
    static const bool nvfp4_256 = cpu_avx2_ok() && std::getenv("SLENDER_NO_NVFP4_256") == nullptr;
    if (f.gu_type == kNvfp4Type && nvfp4_256 && nvfp4_256_fits(n)) {
        nvfp4_256_gu_rows(blob, f.gu_row, f.up_off, n, act, nt, ff, r0, r1, sg, su);
        return;
    }
    const ggml_vec_dot_t dot = traits(f.gu_type)->vec_dot;
    const int pf = kq_prefetch_rows();   // WP1, 0 = off (default 1 row ahead, capped lines)
    for (int r = r0; r < r1; ++r) {
        const uint8_t* gr = blob + (size_t) r * f.gu_row;
        const uint8_t* ur = blob + f.up_off + (size_t) r * f.gu_row;
        const bool do_pf = pf > 0 && r + pf < r1;
        for (int t = 0; t < nt; ++t) {
            float g = 0.f, u = 0.f;
            if (t == 0 && do_pf) prefetch_row(gr + (size_t) pf * f.gu_row, f.gu_row, 6);
            dot(n, &g, 0, gr, 0, act[t], 0, 1);
            if (t == 0 && do_pf) prefetch_row(ur + (size_t) pf * f.gu_row, f.gu_row, 6);
            dot(n, &u, 0, ur, 0, act[t], 0, 1);
            g *= sg;
            u *= su;
            ff[t][r] = (g / (1.f + std::exp(-g))) * u;
        }
    }
}

template <NativeArithmetic Arithmetic>
void native_down_rows_impl(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out,
                      int r0, int r1) {
    if (slender::kernels::is_exl3_type(f.d_type)) {
        exl3_expert_down_rows(blob, hq, nt, static_cast<int>(f.n_embd), static_cast<int>(f.n_ff), out, r0, r1);
        return;
    }
    // IQ4_NL down rows: the AVX-2 multi-token kernel decodes the nibbles and absolutises the weights once per
    // block instead of once per token; ggml-cpu's dot is single-token.  SLENDER_NO_IQ4NL falls back to it.
    static const bool iq4nl_mt = std::getenv("SLENDER_NO_IQ4NL") == nullptr;
    static const int mt_min = [] { const char* e = std::getenv("SLENDER_IQ_MT_MIN"); return e ? std::atoi(e) : 2; }();
    static const bool kq = [] {
        const char* v = std::getenv("SLENDER_KQ256");
        return v == nullptr || std::atoi(v) != 0;
    }();
    static const bool kq_q8 = [] {
        const char* v = std::getenv("SLENDER_NO_KQ256_Q8");
        return v == nullptr || std::atoi(v) == 0;
    }();
    // Both multi-token kernels below are /arch:AVX2 translation units (kq_avx2.cpp and iq_avx2.cpp),
    // so a CPU without AVX2 has to reach ggml-cpu's vec_dot instead - same reasoning as the gate/up
    // rows above, where `avx512` tested cpu_avx512_ok() and `avx2` did not.
    if (tq_rows_own(f.d_type)) {   // the trellis types, as in native_gu_rows
        tq_rows(tq_isa(), f.d_type, blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
        return;
    }
    if (cpu_avx512_ok() && !no_kq512() && kq512_supported(f.d_type) && nt >= 1 &&
        (Arithmetic == NativeArithmetic::Default || (ggml_cpu_has_avx2() && ggml_cpu_has_fma()))) {
        kq512_rows(f.d_type, blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
        return;
    }
    const bool d_kq = (kq && f.d_type != 8 && kq256_supported(f.d_type)) || (kq_q8 && f.d_type == 8);
    const int d_kq_min = (f.act == 1 || (kq256_t1_enabled() && kq256_t1_type(f.d_type))) ? 1 : 2;
    if (cpu_avx2_ok() && nt >= d_kq_min && d_kq &&
        (Arithmetic == NativeArithmetic::Default || d_kq_min == 1 || (ggml_cpu_has_avx2() && ggml_cpu_has_fma()))) {   // K-quant & legacy down: bit-exact, any group size
        kq256_rows(f.d_type, blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
        return;
    }
    static const bool avx512 = cpu_avx512_ok() && std::getenv("SLENDER_NO_IQ512") == nullptr;
    static const bool avx2 = cpu_avx2_ok() && std::getenv("SLENDER_NO_IQ256") == nullptr;
    // IQ1_M (type 29) down rows: bit-exact against ggml's AVX2 vec_dot_iq1_m_q8_K for any nt.
    if (f.d_type == 29 &&
        (Arithmetic == NativeArithmetic::Default || (ggml_cpu_has_avx2() && ggml_cpu_has_fma()))) {
        if (avx512 && nt >= 1) {
            iq512x_rows(29, blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
            return;
        }
        if (avx2 && nt >= mt_min) {
            iq256x_rows(29, blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
            return;
        }
    }
    // IQ4_XS (type 23) down rows: 0-ULP bit-exact against ggml-cpu's AVX2 vec_dot for any nt >= 1 (AVX-512 first, then AVX2).
    if (f.d_type == 23 && iq4xs_t1_enabled() && nt >= 1) {
        if (avx512) {
            iq512_rows(23, blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
            return;
        }
        if (avx2) {
            iq256_rows(23, blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
            return;
        }
    }
    // Supported IQ down rows (IQ2_XXS=16, IQ2_XS=17, IQ3_XXS=18, IQ3_S=21, IQ2_S=22, IQ4_XS=23):
    // AVX-512 first, then AVX-2 (matches gate/up dispatch; #152 mt_min rule).
    if (nt >= mt_min &&
        (f.d_type == 16 || f.d_type == 17 || f.d_type == 18 || f.d_type == 21 || f.d_type == 22 || f.d_type == 23) &&
        (Arithmetic == NativeArithmetic::Default || mt_min <= 1)) {
        if (avx512 && iq512_supported(f.d_type)) {
            iq512_rows(f.d_type, blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
            return;
        }
        if (avx2 && iq256_supported(f.d_type)) {
            iq256_rows(f.d_type, blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
            return;
        }
    }
    if (nt >= mt_min && f.d_type == 20 && iq4nl_mt) {   // #152: the same rule as the gate/up rows
        if (Arithmetic == NativeArithmetic::Default || mt_min <= 1) {
            if (avx512) {
                iq512_rows(20, blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
                return;
            }
            if (cpu_avx2_ok()) {
                iq4nl256_down_rows(blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
                return;
            }
        }
#if defined(__x86_64__) || defined(_M_X64)
        if (cpu_avx2_ok() && ggml_cpu_has_avx2() && ggml_cpu_has_fma() && iq4nl_reference_ok()) {
            iq4nl_reference_rows(blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
            return;
        }
#endif
    }
    // the older-CPU tier: IQ4_NL and Q2_0 down rows in 128-bit (ggml-cpu's dots for both are scalar here)
    static const bool avx1 = !cpu_avx2_ok() && cpu_avx1_ok() && std::getenv("SLENDER_NO_IQ128") == nullptr;
    if (avx1 && iq128_down_supported(f.d_type)) {
        iq128_down_rows(f.d_type, blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
        return;
    }
    const int n = (int) f.n_ff;
    float sd = 1.f;                                   // NVFP4: the expert's s_down (see native_gu_rows)
    if (f.tail_off) std::memcpy(&sd, blob + f.tail_off + 2 * sizeof(float), sizeof sd);
    static const bool nvfp4_512 = cpu_avx512_ok() && std::getenv("SLENDER_NO_NVFP4_512") == nullptr;
    if (f.d_type == kNvfp4Type && nvfp4_512 && nvfp4_512_fits(n)) {
        nvfp4_512_rows(blob + f.down_off, f.d_row, n, hq, nt, out, r0, r1, sd);
        return;
    }
    static const bool nvfp4_256 = cpu_avx2_ok() && std::getenv("SLENDER_NO_NVFP4_256") == nullptr;   // see above
    if (f.d_type == kNvfp4Type && nvfp4_256 && nvfp4_256_fits(n)) {
        nvfp4_256_rows(blob + f.down_off, f.d_row, n, hq, nt, out, r0, r1, sd);
        return;
    }
    const ggml_vec_dot_t dot = traits(f.d_type)->vec_dot;
    const int pf = kq_prefetch_rows();   // WP1, 0 = off (default 1 row ahead, capped at 8 cache lines)
    for (int r = r0; r < r1; ++r) {
        const uint8_t* dr = blob + f.down_off + (size_t) r * f.d_row;
        if (pf > 0 && r + pf < r1) prefetch_row(dr + (size_t) pf * f.d_row, f.d_row, 8);
        for (int t = 0; t < nt; ++t) {
            float s = 0.f;
            dot(n, &s, 0, dr, 0, hq[t], 0, 1);
            out[t][r] = s * sd;
        }
    }
}

// Keep one dispatch implementation: only width-sensitive IQ kernels need a different arithmetic path.
// Already invariant kernels (including NVFP4) retain their shared decoding and scale handling.
void native_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt,
                    float* const* ff, int r0, int r1) {
    native_gu_rows_impl<NativeArithmetic::Default>(f, blob, act, nt, ff, r0, r1);
}

void native_down_rows(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt,
                      float* const* out, int r0, int r1) {
    native_down_rows_impl<NativeArithmetic::Default>(f, blob, hq, nt, out, r0, r1);
}

void native_gu_rows_invariant(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt,
                              float* const* ff, int r0, int r1) {
    native_gu_rows_impl<NativeArithmetic::WindowInvariant>(f, blob, act, nt, ff, r0, r1);
}

void native_down_rows_invariant(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt,
                                float* const* out, int r0, int r1) {
    native_down_rows_impl<NativeArithmetic::WindowInvariant>(f, blob, hq, nt, out, r0, r1);
}

}  // namespace slender::kernels::cpu
