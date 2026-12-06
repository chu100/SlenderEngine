// strata/core/sm75_series.hpp - the Turing (RTX 20, compute capability 7.5) kernel series: default-ON with opt-out.
//
// The Turing kernels of PRs #2069-#2072, #2081, #2091-#2093, #2145-#2146, #2220-#2223, #1821 are bitwise equal
// to the kernels they replace and are verified under 75-virtual + STRATA_EMULATE_CC=75.  They are ON by default
// on compute capability 7.5 cards:
//
//   STRATA_SM75_PERF=0   turns off the Turing kernel series on a compute capability 7.5 card.
//
// Each kernel keeps its own switch, which wins over STRATA_SM75_PERF in both directions (=0 off, =1 on).
// Nothing here changes a card that is not a 7.5: the check is the card's compute capability (STRATA_EMULATE_CC=75
// counts, so a 75-virtual build runs the series for tests).
#pragma once

#include "strata/core/emulate.hpp"

#include <cstdlib>

namespace strata {

/// Default ON on sm_75; STRATA_SM75_PERF=0 turns off (read once).
inline bool sm75_series() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_SM75_PERF");
        return e == nullptr || e[0] == '\0' || std::atoi(e) != 0;
    }();
    return on;
}

/// the device (raw cudaDevAttrComputeCapabilityMajor / Minor) is a Turing card, or emulates one (STRATA_EMULATE_CC=75)
inline bool is_sm75(int major, int minor) { return cc_major_of(major) == 7 && cc_minor_of(minor) == 5; }

/// the default of a bitwise Turing kernel switch: on for a Turing card when STRATA_SM75_PERF=1
inline bool sm75_default(int major, int minor) { return is_sm75(major, minor) && sm75_series(); }

/// a Turing switch with its own variable: `name` set means 0 off / anything else on (Turing only); unset follows the series
inline bool sm75_switch(const char* name, int major, int minor) {
    if (!is_sm75(major, minor)) return false;
    const char* v = std::getenv(name);
    return v != nullptr ? std::atoi(v) != 0 : sm75_series();
}

}  // namespace strata
