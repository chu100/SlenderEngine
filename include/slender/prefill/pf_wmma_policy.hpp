#pragma once
// include/slender/prefill/pf_wmma_policy.hpp - Pure per-device PF_WMMA admission policy (unit-testable without a GPU).

#include <cstdint>
#include <cstring>

namespace slender::prefill {

/// Per-device PF_WMMA decision given the `SLENDER_PF_WMMA` / `SLENDER_PF_WMMA` env value, effective compute capability
/// (`cc_major`, `cc_minor`), and `qwen_defaults_026()`.
///   - Devices with `cc_major < 7` (e.g. Pascal sm_60 P100, sm_61 P40) have no Tensor Cores and ALWAYS return false.
///   - Explicit `"0"` / `"false"` / `"off"` always disables PF_WMMA.
///   - Explicit `"1"` / truthy enables PF_WMMA on any `cc_major >= 7` device.
///   - Unset / empty (auto): enabled on Volta `sm_70` unless `defaults026` is set; off elsewhere.
inline bool pf_wmma_enabled_for_cc(const char* env_val, int cc_major, int cc_minor, bool defaults026) {
    if (cc_major < 7) return false;
    if (env_val != nullptr && env_val[0] != '\0') {
        if (std::strcmp(env_val, "0") == 0 || std::strcmp(env_val, "false") == 0 ||
            std::strcmp(env_val, "FALSE") == 0 || std::strcmp(env_val, "off") == 0 ||
            std::strcmp(env_val, "OFF") == 0) {
            return false;
        }
        return true;
    }
    return cc_major == 7 && cc_minor == 0 && !defaults026;
}

/// True when `Prefill::run_multi()` can run with DFlash2 prompt taps active (lead segment `seg == 0` captures taps on
/// a single-stage prefill when `on_taps` is bound and `tap_cap > 0`).
inline bool bco_taps_allowed(bool has_tap_layers, bool is_layer_split, bool has_on_taps, int64_t tap_cap) {
    if (!has_tap_layers) return true;
    return !is_layer_split && has_on_taps && tap_cap > 0;
}

}  // namespace slender::prefill
