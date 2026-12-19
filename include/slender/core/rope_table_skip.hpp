// include/slender/core/rope_table_skip.hpp - On-the-fly 0-ULP QSA RoPE table skip policy & exact float64 fallback.
//
// In normal `--native` runs (`native_rope_enabled() && native_qsa_indexer_enabled()`) without `SLENDER_ROPE_TABLE=1`,
// no kernel reads `QsaState::cos_tab` or `QsaState::sin_tab`, yet `qsa_state_init` allocated and computed a 64-256 MiB
// table (64 MiB at 262K, 256 MiB at 1M) in VRAM or pinned host RAM. Skipping that dead allocation frees 64-256 MiB
// across CUDA and AMD HIP GPUs with literal 0-ULP bit-exactness and zero startup CPU table-build latency.
//
// If a non-native caller (`rope_neox_apply` or `indexer_key_append`) is invoked while `cos_tab`/`sin_tab` are null
// (e.g. explicit `SLENDER_ROPE_TABLE_SKIP=1`), `rope_skip_cs()` computes the identical float64 rotation angles on the fly.
#pragma once

#include "slender/kernels/rope_scaling.hpp"
#include "slender/platform/slender_env.hpp"

#include <cmath>
#include <cstdlib>

namespace slender::core {

/// True if the user explicitly requested the float64 lookup table for native RoPE kernels (`SLENDER_ROPE_TABLE=1`).
inline bool rope_table_explicitly_requested() {
    const char* v = slender::env_get("ROPE_TABLE");
    return v != nullptr && v[0] == '1';
}

/// Resolve whether QSA RoPE cos/sin table allocation should be skipped given native kernel enablement.
///   - `SLENDER_ROPE_TABLE=1` always forces building the table (`false`).
///   - Explicit `SLENDER_ROPE_TABLE_SKIP=0|1` (or `SLENDER_ROPE_TABLE_SKIP=0|1`) overrides `auto`.
///   - Unset (`auto`): `true` when `native_rope && native_qsa_indexer` (table is completely unused -> 0-ULP exact).
inline bool resolve_rope_table_skip(bool native_rope, bool native_qsa_indexer) {
    if (rope_table_explicitly_requested()) return false;
    const char* v = slender::env_get("ROPE_TABLE_SKIP");
    if (v != nullptr && v[0] != '\0') return std::atoi(v) != 0;
    return native_rope && native_qsa_indexer;
}

/// Compact POD constants passed to device fallback kernels when `cos_tab`/`sin_tab` are omitted.
struct RopeSkipDeviceArgs {
    int type = 0;         ///< 0 = None, 1 = Linear, 2 = YaRN
    double freq_base = 1e7;
    double freq_scale = 1.0;
    double mscale = 1.0;
    double ext_factor = 0.0;
    float corr_low = 0.0f;
    float corr_high = 0.0f;
};

inline RopeSkipDeviceArgs make_rope_skip_device_args(int n_rot, const slender::kernels::RopeScaling& sc) {
    RopeSkipDeviceArgs a;
    a.type = sc.type == slender::kernels::RopeScalingType::None ? 0
           : sc.type == slender::kernels::RopeScalingType::Linear ? 1 : 2;
    a.freq_base = sc.freq_base;
    if (sc.type != slender::kernels::RopeScalingType::None) {
        a.freq_scale = sc.freq_scale();
        a.mscale = sc.mscale();
        a.ext_factor = sc.ext_factor;
        double cd[2] = {0.0, 0.0};
        sc.corr_dims(n_rot, cd);
        a.corr_low = (float) cd[0];
        a.corr_high = (float) cd[1];
    }
    return a;
}

#if defined(__CUDACC__) || defined(__HIPCC__)
/// Exact float64 transcription of `build_rope_table` for on-the-fly rotation when `cos_tab == nullptr`.
__device__ inline void rope_skip_cs(const RopeSkipDeviceArgs& a, int pos, int pair, int n_rot,
                                    float& c, float& s) {
    const double inv = pow(a.freq_base, -2.0 * (double) pair / (double) n_rot);
    const double extrap = (double) pos * inv;
    if (a.type == 0) {
        c = (float) cos(extrap);
        s = (float) sin(extrap);
        return;
    }
    const double interp = a.freq_scale * extrap;
    double ang = interp;
    if (a.ext_factor != 0.0) {
        const double ramp = (double) slender::kernels::rope_yarn_ramp(a.corr_low, a.corr_high, pair) * a.ext_factor;
        ang = interp * (1.0 - ramp) + extrap * ramp;
    }
    c = (float) (cos(ang) * a.mscale);
    s = (float) (sin(ang) * a.mscale);
}
#endif

}  // namespace slender::core
