// slender/core/nv_defaults.hpp - the per-architecture defaults of switches that are exact (bitwise) on NVIDIA sm_86 and sm_60.
//
// 148-nv measured every switch of the 0.1.45 bit-exact ON set, one at a time and in the stacked set, on an RTX 3060, an RTX A4000
// (sm_86) and a Tesla P100 (sm_60): a switch is in a table only when its token ids equal the default's and it was faster on that
// architecture (5+ interleaved pairs of fresh engines, noise arm, equal expert-cache slots; notes-148-nv.md).  The identity gate
// (10 prompts + exact_pp 4K/20K, fixed flags) is IDENTICAL with the whole table on.  Switches that change bits, hang or lost speed
// on a card (SLENDER_EXCHANGE_ROTATE, SLENDER_PCIE_BALANCE, SLENDER_QSA_WARP, ...) are not in any table.
//
//   SLENDER_SM86_PERF=0   turns the sm_86 table off (cards of compute capability 8.6: RTX 3050-3090, RTX A2000-A6000)
//   SLENDER_SM89_PERF=0   turns the sm_89 table off (cards of compute capability 8.9: RTX 40)
//   SLENDER_SM60_PERF=0   turns the sm_60 table off (Pascal GP100: Tesla P100)
//   SLENDER_SM121_PERF=0  turns the sm_121 table off (GB10: NVIDIA DGX Spark; new in 0.2.7.1, also off under SLENDER_DEFAULTS=026).  Its
//                        switches are measured speed settings, not bit-exact ones: the fused prompt kernels and the FP4-activation NVFP4
//                        prompt round differently from the paths they replace (24 of 24 greedy answers identical; no KL run yet).
//
// A switch the user set (to anything, including 0) is never overridden.  Applied once at start, before any engine code reads its
// switches; the table is used only when every visible CUDA device has the same compute capability.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace slender::core {

/// SLENDER_ADAPT_FETCH=2 as a default (0.2.17 / 0.2.20): compute capability 12.x cards with at most
/// kAdaptFetchMaxVramBytes (16 GiB), Volta sm_70 cards with at most kAdaptFetchVoltaVramBytes (17 GiB, V100 16 GB),
/// or sm_75/sm_86/sm_89 cards with at most kAdaptFetchLowVramBytes (13 GiB).
/// A card with more VRAM keeps it opt-in.  Only a single-GPU run uses it (a layer split, helper cards,
/// a peer tier, --batch, resident RAM mode and the other cases the start-up line names turn it off).
constexpr uint64_t kAdaptFetchMaxVramBytes = 16ull << 30;
constexpr uint64_t kAdaptFetchVoltaVramBytes = 17ull << 30;
constexpr uint64_t kAdaptFetchLowVramBytes = 13ull << 30;
/// Whether SLENDER_ADAPT_FETCH=2 is the default of a card with compute capability major.minor (raw) and `vram_bytes`
/// of memory (cudaDeviceProp::totalGlobalMem; 0 = unknown, which is no).  Not about the environment: the off switches
/// are in nv_default_env.
bool adapt_fetch_default_card(int major, int minor, uint64_t vram_bytes);

/// The environment settings that are the defaults of a card with compute capability major.minor (raw, as the driver reports it);
/// empty for every other card and when its off switch is 0.
std::vector<std::pair<std::string, std::string>> nv_default_env(int major, int minor);
/// The same with the answer of SLENDER_DEFAULTS=026 given (the sm_121 table is empty then), so a test can check both without the environment.
std::vector<std::pair<std::string, std::string>> nv_default_env(int major, int minor, bool defaults026);
/// The same for a main card with `main_vram_bytes` of memory: cards matching adapt_fetch_default_card also get
/// SLENDER_ADAPT_FETCH=2 (unless defaults026 is true).  main_vram_bytes = 0 (the two overloads above) leaves it out.
std::vector<std::pair<std::string, std::string>> nv_default_env(int major, int minor, bool defaults026, uint64_t main_vram_bytes);

/// Sets `nv_default_env(major, minor)` in this process's environment where the user has not set the variable, prints one line to
/// stderr when it set anything, and returns the names it set.  main_vram_bytes: the engine's main card's memory (0 = not given).
std::vector<std::string> apply_nv_defaults(int major, int minor, uint64_t main_vram_bytes = 0);
/// Whether apply_nv_defaults put SLENDER_ADAPT_FETCH in the environment (it was the default, not the user's setting).
inline bool& adapt_fetch_default_flag() { static bool v = false; return v; }
inline bool adapt_fetch_is_default() { return adapt_fetch_default_flag(); }

}  // namespace slender::core

namespace slender::core {

/// NVIDIA default that changes the answers (round 0212, NVSINGLE; the owner said yes 11-03): SLENDER_MMQ_KQ=1, the K-quant MMQ prompt
/// kernels for the experts of Unsloth's UD-Q4/Q5/Q6_K_XL files (Q4_K / Q5_K / Q5_1 / Q6_K), which otherwise are dequantized to FP16 and multiplied by
/// cuBLAS.  A pack without K-quant experts never reads the variable.  Cards of compute capability 8.0 and up only (measured on sm_86 and sm_120).
/// On by default; SLENDER_MMQ_KQ=0, SLENDER_NV_KQ_DEFAULT=0 and SLENDER_DEFAULTS=026 are the off switches (kNvKqDefaultOn=false would leave it behind
/// SLENDER_NV_KQ_DEFAULT=1).  Measured: RTX PRO 6000 prompt +26..38%, A6000 +2..11%, first-token KL 0.024 / 0.035, 61-task suite 54 vs 53.
/// min_major / min_minor are the lowest compute capability among the visible cards.
constexpr bool kNvKqDefaultOn = true;
std::vector<std::pair<std::string, std::string>> nv_kq_default_env(int min_major, int min_minor, bool defaults026);
std::vector<std::pair<std::string, std::string>> nv_kq_default_env(int min_major, int min_minor);
/// Sets what nv_kq_default_env returns where the user has not set the variable; prints one line to stderr when it set anything.
std::vector<std::string> apply_nv_kq_default(int min_major, int min_minor);

/// dflash2-kern: the speculative runs' faster start-up adaptation of the expert tier (opt-in on sm_86 with SLENDER_SPEC_ADAPT_SM86=1 since owner round 9; SLENDER_SPEC_ADAPT_EVERY / _WARM, read by
/// generate.cpp): sm_86 only (z440 A4000 Q2_0; the P100 is opt-in through the two variables, notes-dflash2-kern.md).  Not part of
/// the exact table above: the residency it changes decides which experts the GPU rounds, as the adaptive tier always does.  The user's
/// own settings and the cards' off switches (SLENDER_SM86_PERF=0) is kept.
void apply_spec_adapt_default(int major, int minor);

}  // namespace slender::core
