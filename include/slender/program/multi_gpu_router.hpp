// include/slender/program/multi_gpu_router.hpp - Pure C++ decision engine for `--tp auto`.
//
// Selects Weighted Asymmetric Tensor Parallelism (sFNX split binary) vs Smart Asymmetric Layer-Split
// from probed per-GPU capabilities (CC, VRAM, bandwidth), model sharded/fixed footprint, and binary/quant support.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace slender::program::multi_gpu {

struct GpuInfo {
    int dev = 0;
    int cc = 0;             ///< compute capability integer (major * 10 + minor, e.g. 86, 89, 120)
    double bw_gbps = 0.0;   ///< memory bandwidth in GB/s
    uint64_t total_vram = 0;
    uint64_t free_vram = 0;
};

enum class RouteMode {
    WeightedTP,
    LayerSplit,
};

struct RouteInput {
    std::vector<GpuInfo> gpus;
    bool has_split_binary = false;
    bool routed_quant_supported = true;
    std::vector<int> supported_ncards;   ///< e.g. {2, 4} for Qwen4, {2, 3, 4} for Flash-Next
    uint64_t sharded_bytes = 0;          ///< model bytes sharded across TP cards
    uint64_t fixed_per_card = 0;         ///< replicated weights + KV + runtime overhead per card
    double vram_margin_gib = 1.2;        ///< required free VRAM safety margin per card (GiB)
    double max_bw_ratio = 2.2;           ///< max(bw)/min(bw) cutoff for TP all-reduce efficiency
    int min_cc_for_tp = 75;              ///< minimum compute capability for split TP (sm_75 = Turing)
};

struct RouteDecision {
    RouteMode mode = RouteMode::LayerSplit;
    std::vector<double> tp_weights;      ///< normalized weights when WeightedTP is selected
    std::string reason;
};

namespace detail {

inline std::vector<double> project_simplex(const std::vector<double>& target,
                                           const std::vector<double>& lo,
                                           const std::vector<double>& hi) {
    const int n = (int) target.size();
    std::vector<double> out((size_t) n, 0.0);
    if (n <= 0) return out;
    double sum_t = 0.0;
    for (int i = 0; i < n; ++i) sum_t += (target[(size_t) i] > 0.0 ? target[(size_t) i] : 0.0);
    for (int i = 0; i < n; ++i) {
        out[(size_t) i] = (sum_t > 0.0) ? ((target[(size_t) i] > 0.0 ? target[(size_t) i] : 0.0) / sum_t)
                                        : (1.0 / (double) n);
    }
    std::vector<char> fixed((size_t) n, 0);
    for (int iter = 0; iter <= n + 1; ++iter) {
        bool changed = false;
        for (int i = 0; i < n; ++i) {
            if (!fixed[(size_t) i]) {
                if (out[(size_t) i] < lo[(size_t) i] - 1e-12) {
                    out[(size_t) i] = lo[(size_t) i];
                    fixed[(size_t) i] = 1;
                    changed = true;
                } else if (out[(size_t) i] > hi[(size_t) i] + 1e-12) {
                    out[(size_t) i] = hi[(size_t) i];
                    fixed[(size_t) i] = 1;
                    changed = true;
                }
            }
        }
        double rem_mass = 1.0, rem_w = 0.0;
        for (int i = 0; i < n; ++i) {
            if (fixed[(size_t) i]) rem_mass -= out[(size_t) i];
            else rem_w += (target[(size_t) i] > 0.0 ? target[(size_t) i] : 1.0);
        }
        if (rem_mass < 0.0) rem_mass = 0.0;
        if (rem_w > 0.0) {
            for (int i = 0; i < n; ++i) {
                if (!fixed[(size_t) i]) {
                    out[(size_t) i] = rem_mass * ((target[(size_t) i] > 0.0 ? target[(size_t) i] : 1.0) / rem_w);
                }
            }
        }
        if (!changed) break;
    }
    double fs = 0.0;
    for (double v : out) fs += v;
    if (fs > 0.0) {
        for (double& v : out) v /= fs;
    }
    return out;
}

}  // namespace detail

inline RouteDecision route_multi_gpu(const RouteInput& in) {
    RouteDecision d;
    d.mode = RouteMode::LayerSplit;
    const int n = (int) in.gpus.size();
    if (n < 2) {
        d.reason = "fewer than 2 GPUs (" + std::to_string(n) + ")";
        return d;
    }
    if (!in.has_split_binary) {
        d.reason = "no sibling split TP" + std::to_string(n) + " binary found";
        return d;
    }
    if (!in.routed_quant_supported) {
        d.reason = "model architecture or routed expert quant not supported by split TP binary";
        return d;
    }
    const std::vector<int> def_nc{2, 4};
    const std::vector<int>& allowed_nc = in.supported_ncards.empty() ? def_nc : in.supported_ncards;
    if (std::find(allowed_nc.begin(), allowed_nc.end(), n) == allowed_nc.end()) {
        d.reason = std::to_string(n) + " GPUs not in supported TP card counts";
        return d;
    }

    int min_cc = in.gpus[0].cc;
    double min_bw = in.gpus[0].bw_gbps, max_bw = in.gpus[0].bw_gbps;
    for (int i = 1; i < n; ++i) {
        min_cc = (std::min)(min_cc, in.gpus[(size_t) i].cc);
        min_bw = (std::min)(min_bw, in.gpus[(size_t) i].bw_gbps);
        max_bw = (std::max)(max_bw, in.gpus[(size_t) i].bw_gbps);
    }
    if (min_cc < in.min_cc_for_tp) {
        d.reason = "min compute capability sm_" + std::to_string(min_cc) + " < sm_" + std::to_string(in.min_cc_for_tp);
        return d;
    }
    if (min_bw <= 0.0 || max_bw <= 0.0) {
        d.reason = "GPU memory bandwidth unavailable for TP auto-weighting";
        return d;
    }
    const double bw_ratio = max_bw / min_bw;
    if (bw_ratio > in.max_bw_ratio) {
        char buf[128];
        std::snprintf(buf, sizeof buf, "BW ratio %.2fx > %.2fx (TP all-reduce stall risk)", bw_ratio, in.max_bw_ratio);
        d.reason = buf;
        return d;
    }

    // Compute BW-weighted + VRAM water-filled TP weights and verify every card fits with margin.
    const double margin_bytes = (std::max)(0.0, in.vram_margin_gib) * (double) (1ull << 30);
    const double fixed_plus_margin = (double) in.fixed_per_card + margin_bytes;
    const double sharded = (double) in.sharded_bytes;
    const double min_w = (std::max)(0.0625, 0.5 / (double) n);
    const double max_w = 0.75;

    std::vector<double> bw((size_t) n, 0.0);
    std::vector<double> avail((size_t) n, 0.0);
    std::vector<double> lo((size_t) n, min_w);
    std::vector<double> hi((size_t) n, max_w);
    double sum_avail = 0.0;
    for (int i = 0; i < n; ++i) {
        bw[(size_t) i] = in.gpus[(size_t) i].bw_gbps;
        const double fv = (double) in.gpus[(size_t) i].free_vram;
        avail[(size_t) i] = (fv > fixed_plus_margin) ? (fv - fixed_plus_margin) : 0.0;
        sum_avail += avail[(size_t) i];
    }

    if (sharded > 0.0) {
        if (sum_avail < sharded) {
            char buf[160];
            std::snprintf(buf, sizeof buf,
                          "total free VRAM after fixed+%.1f GiB margin/card (%.2f GiB) < sharded weights (%.2f GiB)",
                          in.vram_margin_gib, sum_avail / (double) (1ull << 30), sharded / (double) (1ull << 30));
            d.reason = buf;
            return d;
        }
        double sum_hi = 0.0;
        for (int i = 0; i < n; ++i) {
            hi[(size_t) i] = (std::min)(max_w, avail[(size_t) i] / sharded);
            sum_hi += hi[(size_t) i];
        }
        if (sum_hi < 1.0 - 1e-9) {
            char buf[160];
            std::snprintf(buf, sizeof buf,
                          "weighted TP VRAM does not fit within per-card %.0f%% FF cap and %.1f GiB margin",
                          max_w * 100.0, in.vram_margin_gib);
            d.reason = buf;
            return d;
        }
        for (int i = 0; i < n; ++i) {
            if (lo[(size_t) i] > hi[(size_t) i]) lo[(size_t) i] = hi[(size_t) i];
        }
        double sum_lo = 0.0;
        for (double v : lo) sum_lo += v;
        if (sum_lo > 1.0) {
            for (double& v : lo) v = (std::min)(v, 0.0625);
        }
    }

    std::vector<double> w = detail::project_simplex(bw, lo, hi);
    double w_min = w[0], w_max = w[0];
    for (int i = 1; i < n; ++i) {
        w_min = (std::min)(w_min, w[(size_t) i]);
        w_max = (std::max)(w_max, w[(size_t) i]);
    }
    if (w_min > 0.0 && (w_max / w_min) <= 1.05) {
        // Only snap to uniform if uniform ALSO fits VRAM margin on every card
        bool unif_fits = true;
        if (sharded > 0.0) {
            const double need = sharded / (double) n;
            for (int i = 0; i < n; ++i) {
                if (need > avail[(size_t) i] + 1.0) { unif_fits = false; break; }
            }
        }
        if (unif_fits) w.assign((size_t) n, 1.0 / (double) n);
    }

    if (sharded > 0.0) {
        for (int i = 0; i < n; ++i) {
            const double need_b = fixed_plus_margin + w[(size_t) i] * sharded;
            const double free_b = (double) in.gpus[(size_t) i].free_vram;
            if (need_b > free_b + (double) (1ull << 20)) {
                char buf[192];
                std::snprintf(buf, sizeof buf,
                              "weighted TP VRAM exceeds GPU%d free memory (need %.2f GiB incl. %.1f GiB margin, have %.2f GiB)",
                              in.gpus[(size_t) i].dev, need_b / (double) (1ull << 30),
                              in.vram_margin_gib, free_b / (double) (1ull << 30));
                d.reason = buf;
                return d;
            }
        }
    }

    d.mode = RouteMode::WeightedTP;
    d.tp_weights = std::move(w);
    char buf[160];
    std::snprintf(buf, sizeof buf,
                  "weighted TP%d (BW ratio %.2fx <= %.2fx, min sm_%d, all cards fit with >=%.1f GiB margin)",
                  n, bw_ratio, in.max_bw_ratio, min_cc, in.vram_margin_gib);
    d.reason = buf;
    return d;
}

}  // namespace slender::program::multi_gpu
