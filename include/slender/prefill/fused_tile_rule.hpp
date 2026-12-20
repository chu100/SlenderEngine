// include/slender/prefill/fused_tile_rule.hpp - which work item the CUDA fused prompt kernels take for a launch (pick_ww in src/prefill/moe_fused_iq.cu), as a pure
// function of the card class and the launch's routed rows, so the rule can be tested without a GPU.
//
// The item is 128 routed rows (WW 2: 128 weight rows x 128 routed rows) or 64 (WW 4: 256 x 64).  The tile only groups routed rows: the output bits are the same
// either way, so the choice is a speed choice (tests/cuda/prefill_fused_iq_test prints a hash of the fused output's bits: equal at 64, 128 and the default).
// avg = routed rows / experts (T tokens at top 10 over 512 experts: T * 10 / 512).  A prompt of N tokens routes N - 1 positions on the prompt path.
//
// Evidence, REAL routing (the routed expert ids of a UD-IQ4_XS and a UD-Q4_K_XL prompt replayed through the one-layer test; 64-row time / 128-row time, > 1: the
// 128-row tile is faster), at 20 / 40 / 80 / 120 / 160 / 234 / 312 / 391 rows an expert:
//   RTX 5070 (sm_120, 48 SMs)  IQ3_S/IQ4_NL 0.877 0.927 1.020 1.073 1.106 1.154 1.194 1.207;  IQ4_XS/IQ4_NL 0.841 0.884 0.967 1.017 1.067 1.095 1.131 1.148
//   PRO 5000 (110 SMs)         IQ3_S/IQ4_NL 0.929 0.959 1.037 1.097 1.101 1.152 1.181 1.204;  IQ4_XS/IQ4_NL 0.930 0.958 1.023 1.079 1.080 1.126 1.156 1.176
//   PRO 6000 (188 SMs)         IQ3_S/IQ4_NL 0.967 0.947 0.971 1.004 1.068 1.129 1.140 1.172;  IQ4_XS/IQ4_NL 0.930 0.909 0.926 0.960 1.026 1.078 1.091 1.120
// It is one-layer evidence with real routing: the end-to-end rows are the PRO 5000 (+1.9% at 8K, +3.5% at 20K) and the PRO 6000 (lane OWN-4K's kq128 arm); there is no
// end-to-end row on a 5070-class card yet, and the fused kernels are opt-in on that class today (MMQ is its default).
#pragma once

#include <cstddef>
#include <cstdint>

namespace slender::prefill::fused_tile {

struct Card {
    bool s120 = false;   // compute capability 12.0 (sm120_series.hpp: SLENDER_SM120_PERF not 0)
    bool s121 = false;   // GB10 (DGX Spark)
    int sms = 0;
    bool s86 = false;    // the sm_86 rule class, s86_class below: compute capability 8.0, 8.6 or 8.9 (appended last: the aggregate initializers {s120, s121, sms} of the callers and the test stay valid)
    bool mid_all = false;   // sm_120 with 80+ SMs (RTX 5080: 84, RTX 5090: 170, RTX PRO 6000: 188) takes the 100-149 SM mid rule too, for the K-quant pairs of the wide class only (the `wide` argument): 128 rows from above kS120MidAvg (SLENDER_PF_S120_MID_ALL; false = the rule as it was)
};

// The compute capabilities that take the sm_86 rules (the 80+ SM default, the staged default of the 40-79 SM cards, the staged / wide tile lines, the Gyro-S default of fused_tq_default.hpp).  8.6 is the class
// the rules were gated on (RTX A4000 and RTX A6000); 8.0 (A100 class) and 8.9 (RTX 40 / Ada class) joined on the owner's word of 11-12 ("1 Yes" to: may RTX 40 / A100 take the defaults of the cards we
// tested, since they run the same code?).  No card of those two capabilities has run these kernels here: the evidence is the 8.6 and 12.0 rows below, and the same source compiled for sm_80 / sm_89.
// 8.7 (Jetson Orin), 9.0, 10.x, 12.0 / 12.1 and everything below 8.0 are not in the class.  `off` is SLENDER_PF_FUSED_SM86=0 (a diagnostic: the class is empty then, whatever the card).
constexpr bool s86_class(int major, int minor, bool off = false) { return !off && major == 8 && (minor == 0 || minor == 6 || minor == 9); }

enum class Why { kBand, kS121, kS120Large, kS120Mid, kS120Small, kStaged, kS86Wide, kS86Kq, kS120Kq };

struct Pick {
    int ww;     // 2 (128 routed rows) or 4 (64)
    Why why;
};

constexpr double kS120LargeAvg = 159.9;   // sm_120, 80+ SMs: a prompt of 8,192 tokens routes 8,191 positions = 81,910 rows = 159.98 an expert
constexpr double kS120MidAvg = 112.0;     // sm_120, 100-149 SMs (PRO 5000): from above the band, continuous with it
constexpr double kS120SmallAvg = 119.9;   // sm_120, 40-79 SMs (RTX 5070): a prompt of 6,144 tokens routes 6,143 positions = 119.98 an expert
constexpr bool kS120MidAllDefault = false;   // Card::mid_all when SLENDER_PF_S120_MID_ALL is unset and the geometry is not n_ff % 256 == 0 (moe_fused_iq.cu makes it true for Qwen4 n_ff=512)
constexpr double kKqMinAvg = 5.8;     // sm_86 class, 80-99 SMs, Flash-Next's K-quant pairs: the smallest launch measured is 300 tokens x top 10 over 512 experts = 5.86 an expert

// staged: the launch's gate/up kernel is a weight-staging instance (sw_on in src/prefill/moe_fused_iq.cu).  wide: the launch's pair is in the class of wide_pair below (a Q6_K or Q8_0 gate/up; Qwen3.6/Qwen4's K-quant pairs).
// kq: 0, or the launch's pair is one of Flash-Next's K-quant pairs (kq_flash_kind below: 1 = a Q5_1 down, 2 = a Q8_0 down).  Defaults 0 = the rule as it was.
constexpr Pick pick(const Card& c, int64_t n, int n_expert, bool staged = false, bool wide = false, int kq = 0) {
    const double avg = (double) n / (double) (n_expert > 1 ? n_expert : 1);
    // GB10 (sm_121, 48 SMs): the launch's average is above 112 rows an expert for every prompt size here, so the 56-112 band never fires and the 64-row tile would be
    // chosen everywhere.  Forcing 128 rows measured +3.7% [1.030, 1.079] and +3.4% [1.030, 1.038] at 16K in two independent order-balanced block pairs (12 samples a
    // cell) and +4.3% at 32K in the second pair, with 4K neutral-to-slightly-worse (0.989x, 0.962x, intervals spanning 1.0).  So on this part the 128-row tile is taken from
    // 65,536 routed rows a launch (about an 11K-token prompt at six experts) up; 4K keeps 64.
    if (c.s121) return {n >= 65536 ? 2 : 4, Why::kS121};
    // Staged launches (weight staging: a gate/up kernel of IQ3_XXS / IQ3_S / IQ4_XS / Q8_0 / Q6_K / Q4_K / Q5_K) on an sm_86 or sm_120 card under 80 SMs: 128 rows from every size.
    if (staged && (c.s86 || c.s120) && c.sms > 0 && c.sms < 80) return {2, Why::kStaged};
    // sm_120 with 80 SMs and up (the cards that take these kernels by default: RTX 5080 / 5090, PRO 5000 / 6000): 128 rows from 159.9 rows an expert on, the first
    // measured point at or above 1.000 on every pair of the PRO 5000 and PRO 6000 rows above.  Below it the answer depends on the card (the PRO 6000 loses 3-7% at 80
    // rows), so the 56-112 band below is left as it was.  A card with 100 to 149 SMs (PRO 5000) also takes 128 rows above the band, so from 56 rows on without a gap.
    // An 80+ SM card (RTX 5080 84 SMs, RTX 5090 170 SMs, PRO 6000 188) with a wide K-quant pair (Qwen4's UD-Q4_K_XL: 256 experts, so a prompt of 3,585-5,119 tokens is 112-160 rows an expert) takes the same line with mid_all.
    if (c.s120 && c.sms >= 80 && (avg >= kS120LargeAvg || (((c.sms >= 100 && c.sms < 150) || (c.mid_all && wide)) && avg > kS120MidAvg)))
        return {2, (avg >= kS120LargeAvg) ? Why::kS120Large : Why::kS120Mid};
    // sm_120 with 40 to 79 SMs (RTX 5070 measured; the 5070 Ti is inside the class, the 5060 Ti and smaller are not: no measurement below 48 SMs): one threshold, 128 rows
    // from 119.9 rows an expert, the 56-112 band dropped here.  The crossovers measured are about 70 rows (IQ3_S) and 106 (IQ4_XS); at 120 the worst pair is +1.7%.  The band
    // returned 128 where IQ4_XS loses 3.3% (80 rows) and 64 above 112 where 128 wins up to 20%.
    if (c.s120 && c.sms >= 40 && c.sms < 80) return {avg >= kS120SmallAvg ? 2 : 4, Why::kS120Small};
    // sm_86-class cards (s86_class: 8.0, 8.6, 8.9) with 40 SMs and up, a Q6_K or Q8_0 gate/up or Qwen3.6/Qwen4 K-quant wide pair, above 112 rows an expert: 128 rows.
    if (wide && c.s86 && c.sms >= 40 && avg > 112.0) return {2, Why::kS86Wide};
    // Flash-Next's K-quant pairs (UD-Q4_K_XL: Q4_K / Q5_1, Q4_K / Q8_0, Q5_K / Q8_0; kq_flash_kind) on an sm_86-class card with 80 to 99 SMs: 128 rows from kKqMinAvg up.
    if (kq != 0 && c.s86 && c.sms >= 80 && c.sms < 100 && avg >= kKqMinAvg) return {2, Why::kS86Kq};
    // The two Q8_0-down pairs (kq == 2) on an sm_120 card with 100 to 149 SMs (RTX PRO 5000): 128 rows from kKqMinAvg up.
    if (kq == 2 && c.s120 && c.sms >= 100 && c.sms < 150 && avg >= kKqMinAvg) return {2, Why::kS120Kq};
    // #6489: staged launches on sm_86-class (8.0 / 8.6 / 8.9) cards with 80+ SMs (e.g. RTX 4090 D 114 SMs, RTX 4090
    // 128 SMs) above the 56-112 band (16K+ cold prefill on IQ3_S): falling through to the 64-row unstaged tile both
    // halves weight reuse and turns off cp.async weight staging (-21% on RTX 4090 D). Keep 128-row staged above 112.
    if (staged && c.s86 && c.sms >= 80 && avg > 112.0) return {2, Why::kStaged};
    return {avg > 56.0 && avg <= 112.0 ? 2 : 4, Why::kBand};
}

// Turing (sm_75: the m8n8k16 int8 path of the native kernels, `t75` in src/prefill/moe_fused_iq.cu, which calls this instead of pick): an i-quant gate/up takes 128 routed rows from above 56 rows
// an expert, with no upper end (pick's band goes back to 64 above 112).  A Q2_0 gate/up (the Q2_0 / Q2_0 pair) keeps the band: its tile was not measured on Turing.
constexpr double kT75MinAvg = 56.0;
constexpr int t75_pick(int64_t n, int n_expert, bool q2_gate) {
    if (q2_gate) return pick(Card{}, n, n_expert).ww;
    const double avg = (double) n / (double) (n_expert > 1 ? n_expert : 1);
    return avg > kT75MinAvg ? 2 : 4;
}

// The gate/up + down pairs of the wide line (ggml type ids as in moe_fused_iq.cu): a Q6_K or Q8_0 gate/up (Q6_K + Q8_0, Q6_K / Q6_K, Q8_0 / Q8_0), and the K-quant pairs of Qwen3.6/Qwen4's UD-Q4_K_XL, a Q4_K or Q5_K gate/up
// with a Q5_K or Q6_K down (Flash-Next's K-quant gate/up has a Q5_1 / Q8_0 down and keeps its rule).
constexpr int kTypeQ5_1 = 7, kTypeQ8_0 = 8, kTypeQ4K = 12, kTypeQ5K = 13, kTypeQ6K = 14;
constexpr bool wide_pair(int gu_type, int d_type) {
    return gu_type == kTypeQ6K || gu_type == kTypeQ8_0 || ((gu_type == kTypeQ4K || gu_type == kTypeQ5K) && (d_type == kTypeQ5K || d_type == kTypeQ6K));
}
// Flash-Next's K-quant pairs, the last argument class of pick (1 = Q5_1 down, 2 = Q8_0 down, 0 = any other pair): a Q4_K or Q5_K gate/up with a Q5_1 or Q8_0 down (UD-Q4_K_XL: Q4_K / Q5_1, Q4_K / Q8_0, Q5_K / Q8_0).  Disjoint from wide_pair's K-quant pairs (Q5_K / Q6_K downs: Qwen3.6/Qwen4).
constexpr int kq_flash_kind(int gu_type, int d_type) {
    return (gu_type == kTypeQ4K || gu_type == kTypeQ5K) ? (d_type == kTypeQ5_1 ? 1 : d_type == kTypeQ8_0 ? 2 : 0) : 0;
}

// Whether native_supported's default rule (SLENDER_PF_FUSED unset; the IQ3_S pack's gate/up IQ2_S / IQ3_XXS / IQ3_S / IQ4_XS with an IQ4_NL / Q2_0 down) takes a launch on this card, as a pure function so the
// rule can be tested without a GPU.  sm_86-class (s86_class: 8.0, 8.6, 8.9) and sm_120 cards with 80+ SMs: always.  sm40 (the 40-79 SM rule; ON by default, SLENDER_PF_FUSED_SM40=0 turns it off) adds the
// sm_86 / sm_120 cards with 40-79 SMs for the launches whose gate/up kernel is a weight-staging instance (gate_staged: IQ3_XXS / IQ3_S / IQ4_XS, sw_on in src/prefill/moe_fused_iq.cu) with an IQ4_NL or Q2_0 down (down_ok).
constexpr bool takes_by_default(const Card& c, bool sm40, bool gate_staged, bool down_ok) {
    if (!(c.s86 || c.s120)) return false;
    if (c.sms >= 80) return true;
    return sm40 && gate_staged && down_ok && c.sms >= 40;
}

// The gate/up formats native_supported's default rule (CUDA, SLENDER_PF_FUSED unset) takes at all: IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, as ggml type ids (moe_fused_iq.cu static_asserts
// that they are GGML_TYPE_*).
constexpr int kTypeIq2Xxs = 16, kTypeIq2Xs = 17, kTypeIq3Xxs = 18, kTypeIq3S = 21, kTypeIq2S = 22, kTypeIq4Xs = 23;
constexpr bool default_gate_format(int t) {
    return t == kTypeIq2Xxs || t == kTypeIq2Xs || t == kTypeIq2S || t == kTypeIq3Xxs || t == kTypeIq3S || t == kTypeIq4Xs;
}

// native_supported's CUDA default decision for a gate/up format on a card: `env` is SLENDER_PF_FUSED as native_supported reads it (-1 unset, 0 = "0", 1 = other: the opt-in, decided
// elsewhere, never "by default"), so only an unset variable can take a layer here, and SLENDER_PF_FUSED=0 turns the default off again.
constexpr bool default_takes(int env, const Card& c, bool sm40, bool gate_staged, bool down_ok, int gu_type) {
    return env < 0 && default_gate_format(gu_type) && takes_by_default(c, sm40, gate_staged, down_ok);
}

// SLENDER_PF_FUSED_SM40 as moe_fused_iq.cu reads it: -1 unset, 0 = a value starting with '0', 1 = any other value.  The 40-79 SM rule of takes_by_default is ON unless the variable is "0".
constexpr bool sm40_on(int sm40_env) { return sm40_env != 0; }
constexpr bool default_takes_env(int env, const Card& c, int sm40_env, bool gate_staged, bool down_ok, int gu_type) {
    return default_takes(env, c, sm40_on(sm40_env), gate_staged, down_ok, gu_type);
}

// ---- environment variable parsers
constexpr int pf_env(const char* v) { return v == nullptr || v[0] == '\0' ? -1 : (v[0] == '1' ? 1 : 0); }
constexpr int sm40_env_of(const char* v) { return v == nullptr ? -1 : (v[0] == '0' ? 0 : 1); }   // SLENDER_PF_FUSED_SM40 as moe_fused_iq.cu reads it
constexpr bool q36_takes(int env, const Card& c, int sm40_env, bool gate_staged, bool down_ok, bool covered) {
    if (!covered || env == 0) return false;
    if (env > 0) return true;
    return takes_by_default(c, sm40_on(sm40_env), gate_staged, down_ok);
}
constexpr bool q36_takes_gfx12(int env, bool gfx12, bool covered) { return covered && gfx12 && env > 0; }
constexpr int q36_start_env(bool mmq_built, int env) { return !mmq_built && env < 0 ? 1 : env; }

// ---- Flash-Next's K-quant experts (UD-Q4_K_XL, and the other packs with a Q4_K / Q5_K gate/up and a Q5_1 or Q8_0 down: CUDA)
constexpr bool kq_takes(int kq_env, const Card& c, int sm40_env) {
    if (kq_env == 0) return false;
    if (kq_env > 0) return true;
    return takes_by_default(c, sm40_on(sm40_env), true, true);
}

// ---- the weight-staging guard (staged_blobs_ok's decision in src/prefill/moe_fused_iq.cu), as pure functions so the decision can be tested without a GPU.
// The staging kernels (sw_on instances) copy the expert blobs into shared memory with cp.async and read 16-bit words at the rows' offsets: they need blobs in device (or managed)
// memory at 2-byte aligned addresses and 2-byte aligned rows and offsets.  A launch that fails the check does NOT end the process: it takes the unstaged 64-row kernel of the same
// formats (same output bits), whatever SLENDER_PF_FUSED_TILE says.  The memory kinds are cudaMemoryType's, as the kernel's host code reads them.
enum class BlobMem { kDevice, kManaged, kHost, kUnregistered, kUnknown };   // kUnknown: cudaPointerGetAttributes failed (the launch's own error says so)

constexpr bool staged_geometry_ok(std::size_t gu_row, std::size_t d_row, std::size_t up_off, std::size_t down_off) { return ((gu_row | d_row | up_off | down_off) & 1) == 0; }
constexpr bool staged_blob_ok(BlobMem m, std::uintptr_t addr) {
    if (m == BlobMem::kUnknown) return true;   // as before: not a pointer the driver knows, the launch reports it
    return (m == BlobMem::kDevice || m == BlobMem::kManaged) && (addr & 1) == 0;
}

// The per-process state of the check.  The check costs a driver call per blob, so it runs on the first `left` launches only; once one launch has failed it, every later launch of
// the process takes the unstaged kernel without asking again (sticky).
struct StagedGuard {
    enum class Step { kUnstaged, kCheck, kTrust };
    int left = 256;
    bool bad = false;
    constexpr Step next() {
        if (bad) return Step::kUnstaged;
        if (left <= 0) return Step::kTrust;
        --left;
        return Step::kCheck;
    }
    constexpr bool report(bool ok) {   // true: this failure is the first, log it
        if (ok) return false;
        const bool first = !bad;
        bad = true;
        return first;
    }
};

constexpr int kUnstagedWw = 4;   // the fallback's work item: the 64-row instances, which no weight-staging instance shares

}  // namespace slender::prefill::fused_tile
