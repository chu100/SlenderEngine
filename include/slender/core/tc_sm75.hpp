// include/slender/core/tc_sm75.hpp - sm_75 (RTX 20 / Turing) tensor-core paths.
//
// Turing has no tf32 MMA and no cp.async, so three of this engine's prompt-path kernels are compiled out below
// sm_80 and fall back to slower paths (see `qsa_prompt_attn.cu`, `qsa_select.cu`).  It does have fp16 MMA
// (m16n8k8; m16n8k16 is sm_80+) and cuBLAS has no bf16 GEMM kernel below sm_80 - it runs an FFMA one, which
// measured 19.5% of the prompt's GPU time on a 2x2080 Ti.  These switches select the Turing paths.
//
// **ONLY sm_75 IS EVER AFFECTED.**  The predicate below answers true for compute capability 7.5 and for nothing
// else: cc 7.0/7.2 (Volta) keeps its own behaviour, and every cc >= 8 keeps the paths the engine was written
// with.  A machine that is not a 2080 Ti cannot be moved onto them by an environment variable.
// The kernels themselves are gated a second time, at compile time, by `__CUDA_ARCH__ == 750`.
//
// 0.1.45+: the Turing paths are ON by default on sm_75 (SLENDER_SM75_PERF=0 or SLENDER_TC_SM75=0 turns them off).
// Non-TC Turing SKUs (TU116/TU117: GTX 16xx, Quadro T400..T2000, MX450/MX550) report cc 7.5 but physically lack
// Tensor Cores; `is_turing_non_tc_name` / `device_has_tensor_cores` guard raw `mma.sync` PTX paths so they fall
// back to portable SIMT instead of trapping.
#pragma once

#include "slender/core/sm75_series.hpp"

#include <cstdlib>
#include <cstring>

namespace slender::core {

inline bool tc_sm75_enabled(int cc_major, int cc_minor) {
    return slender::sm75_switch("SLENDER_TC_SM75", cc_major, cc_minor);   // 7.5 and only 7.5 - never another SM model
}

/// True if the CUDA device name identifies a Turing (sm_75) GPU without hardware Tensor Cores (TU116/TU117).
inline bool is_turing_non_tc_name(const char* name) {
    if (name == nullptr) return false;
    return std::strstr(name, "GTX 16") != nullptr ||
           std::strstr(name, "T400") != nullptr ||
           std::strstr(name, "T500") != nullptr ||
           std::strstr(name, "T550") != nullptr ||
           std::strstr(name, "T600") != nullptr ||
           std::strstr(name, "T1000") != nullptr ||
           std::strstr(name, "T2000") != nullptr ||
           std::strstr(name, "MX450") != nullptr ||
           std::strstr(name, "MX550") != nullptr;
}

/// Global opt-out for raw Tensor-Core `mma.sync` paths (useful for testing GTX 16xx fallback on RTX hardware).
inline bool tc_disabled_by_env() {
    static const bool off = [] {
        const char* e = std::getenv("SLENDER_NO_TC");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return off;
}

}  // namespace slender::core
