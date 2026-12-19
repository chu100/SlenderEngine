// slender/core/bw_dense_defaults.hpp - defaults of the bitwise load-ordering variants from the Blackwell Qwen speed work (BW-DENSE).
//
// Each is bitwise equal to the kernel it replaces (the screens and the engine A/Bs are in phaseA-tests/blackwell/decisions/E15.md and
// E21-small-kernel-loads.md).  SLENDER_GR_V3_PF stays on compute capability 12.0; SLENDER_SMALL_UNR (constant-trip unrolled 2560/2048
// BF16 router GEMV and GDN a/b projection) is enabled on both compute capability 12.0 (Blackwell) and 8.9 (Ada Lovelace).
// SLENDER_SM120_PERF=0, SLENDER_SM89_PERF=0, SLENDER_NV_DEFAULTS=0, and SLENDER_DEFAULTS=026 turn them off; an explicit variable
// (SLENDER_GR_V3_PF, SLENDER_SMALL_UNR) wins on any card in both directions.
#pragma once

#include "slender/core/defaults_026.hpp"
#include "slender/core/sm120_series.hpp"

#include <cstdlib>

namespace slender {

/// SLENDER_GR_V3_PF when unset (gr_down_v3 / gr_up_v3 load-ordering variants): bits 0 (gr_down batched staging loads), 2 (gr_up batched loads) and 7 (gr_down: windows of 5+ rows
/// take 2 rows a warp with the activations read from shared memory once for both rows; bitwise the same dots, DF2-MORE: down 16.1 / 16.2 / 17.6 / 19.5 -> 13.3 / 14.1 / 14.7 / 15.6 us at T 5-8).
inline int gr_v3_pf_default(int major, int minor) { return sm120_default(major, minor) && !qwen_defaults_026() ? 133 : 0; }

/// SLENDER_SMALL_UNR when unset: bit 0 the bf16 router read, bit 1 the GDN a/b projection (constant-trip loops for N=2560 and N=2048).
inline int small_unr_default(int major, int minor, bool defaults026) {
    if (defaults026) return 0;
    const char* nv = std::getenv("SLENDER_NV_DEFAULTS");
    if (nv != nullptr && nv[0] == '0') return 0;
    if (sm120_default(major, minor)) return 3;
    if (cc_major_of(major) == 8 && cc_minor_of(minor) == 9) {
        const char* s89 = std::getenv("SLENDER_SM89_PERF");
        if (s89 == nullptr || s89[0] != '0') return 3;
    }
    return 0;
}
inline int small_unr_default(int major, int minor) {
    return small_unr_default(major, minor, qwen_defaults_026());
}

}  // namespace slender
