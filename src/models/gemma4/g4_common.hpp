// src/models/gemma4/g4_common.hpp - Gemma 4 26B-A4B (GGUF `gemma4`): the shared shapes and the arithmetic that more
// than one file in this module needs (MM2b-3, G1a).
//
// The reference for every number here is src/gemma4/g4ref.cu, which follows llama.cpp's src/models/gemma4.cpp.  G1a's
// acceptance is that this path reproduces g4ref's logits to the last bit at the same expert placement, so the
// arithmetic below is a port, not a re-derivation:
//
//   x = token_embd[tok] * sqrt(2816)
//   per layer: h = rms(x)*attn_norm; q/k/v projections; per-head RMS q and k (and v without weights); RoPE on q,k;
//              a = softmax(q k^T) v (scale 1); x1 = x + rms(a)*post_attention_norm;
//              dense: u = rms(x1)*ffn_norm; d = rms(Wd(gelu(Wg u)*Wu u))*post_ffw_norm_1;
//              experts: router = W(gate_inp)(rms(x1)/sqrt(2816) * gate_inp.scale); softmax, top-8, renormalised,
//                       times ffn_down_exps.scale[e]; e = rms(sum p_s*down_e(geglu))*post_ffw_norm_2;
//              x = (x1 + rms(d+e)*post_ffw_norm) * layer_output_scale
//   logits = 30 tanh(W_embd(rms(x)*output_norm) / 30)
//
// The RoPE is the one contract that is not obvious from the metadata: `rope.dimension_count = 512` on the global layers
// is the NEOX width, NOT how many pairs turn.  `rope_freqs.weight` (1,024 bytes: 64 x 1.0 then 192 x 1e30) divides the
// angle, so pairs 0..63 turn and 64..255 are the identity.  G4Rope reads the table by default; `pairs_from_n_rot` is
// the WRONG reading gate E1 rejects, kept here so the gate can name both and compare them.
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

namespace slender::models::gemma4 {

inline constexpr float kRmsEps = 1e-6f;   // gemma4.attention.layer_norm_rms_epsilon (this file)
inline constexpr int kMaxHead = 512;      // the widest head (global layers)
inline constexpr int kMaxPairs = 256;     // hd / 2 of that head
inline constexpr int kMaxExperts = 128;
inline constexpr int kMaxTopK = 16;

/// Per-step dynamic arguments read on the device so captured CUDA Graphs stay invariant across (tok, pos).
struct G4StepArgs {
    int32_t tok;
    int32_t pos;
    int32_t pad0;
    int32_t pad1;
};

/// The tanh form of GELU, the expression g4ref.cu's gelu() and llama.cpp use: 0.5 x (1 + tanh(sqrt(2/pi)(x + 0.044715x^3))).
/// __host__ __device__ so one expression is both the host oracle and the kernel (g4ref's k_gelu_mul is the GPU copy);
/// a plain C++ translation unit (g4_run.cpp) sees an ordinary inline function.
#if defined(__CUDACC__) || defined(__HIPCC__)
#define G4_HD __host__ __device__
#else
#define G4_HD
#endif
G4_HD inline float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * x * (1.0f + 0.044715f * x * x)));
}

/// Softmax in the order the router uses it (ascending index, float exp, double sum - g4ref's host pass).
inline void softmax_in_place(float* p, int n) {
    float mx = p[0];
    for (int i = 1; i < n; ++i) mx = p[i] > mx ? p[i] : mx;
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        p[i] = (float) std::exp((double) (p[i] - mx));
        sum += (double) p[i];
    }
    for (int i = 0; i < n; ++i) p[i] = (float) ((double) p[i] / sum);
}

/// The proportional/full RoPE of one layer, in the two forms gate E1 compares.
///
/// `apply` is the engine's form, and is written to be the SAME arithmetic as g4ref.cu's k_rope (float powf/cosf/sinf,
/// `theta = pos * base^(-2i/n) / factor`), which is also what llama.cpp's CUDA rope does.  `apply_hf` is the scalar
/// double-precision recomputation of the HF `proportional` formula - the independent oracle the gate needs.
struct G4Rope {
    int n_rot = 512;                 // rope.dimension_count / _swa: the NEOX width the kernel walks
    float base = 1e6f;               // rope.freq_base / _swa
    const float* factor = nullptr;   // rope_freqs.weight (global layers only)
    int n_factor = 0;
    bool pairs_from_n_rot = false;   // the rejected reading: all n_rot/2 pairs turn

    /// How many (i, i + n_rot/2) pairs actually turn.
    int turned_pairs() const {
        if (pairs_from_n_rot || !factor) return n_rot / 2;
        int n = 0;
        for (int i = 0; i < n_rot / 2 && i < n_factor; ++i) n += factor[i] < 1e30f ? 1 : 0;
        return n;
    }

    /// The engine's rotation of one head row (D values; only the first n_rot are read).
    void apply(float* v, int D, int pos) const {
        (void) D;
        const int half = n_rot / 2;
        const float theta_scale = std::pow(base, -2.0f / (float) n_rot);
        for (int i = 0; i < half; ++i) {
            const float ff = (pairs_from_n_rot || !factor || i >= n_factor) ? 1.0f : factor[i];
            const float theta = (float) pos * std::pow(theta_scale, (float) i) / ff;
            const float cs = std::cos(theta), sn = std::sin(theta);
            const float a = v[i], b = v[i + half];
            v[i] = a * cs - b * sn;
            v[i + half] = a * sn + b * cs;
        }
    }

    /// The independent double-precision recomputation: the closed-form HF proportional angle, the factor as a divisor
    /// exactly as the GGUF's mask means it.
    void apply_hf(float* v, int D, int pos) const {
        (void) D;
        const int half = n_rot / 2;
        for (int i = 0; i < half; ++i) {
            const double ff = (pairs_from_n_rot || !factor || i >= n_factor) ? 1.0 : (double) factor[i];
            const double theta = (double) pos * std::pow((double) base, -2.0 * (double) i / (double) n_rot) / ff;
            const double cs = std::cos(theta), sn = std::sin(theta);
            const double a = (double) v[i], b = (double) v[i + half];
            v[i] = (float) (a * cs - b * sn);
            v[i + half] = (float) (a * sn + b * cs);
        }
    }

    /// cos/sin of a pair at `pos`, in the engine's float arithmetic (for logs and fingerprints).
    void angle(int i, int pos, float& cs, float& sn) const {
        const float theta_scale = std::pow(base, -2.0f / (float) n_rot);
        const float ff = (pairs_from_n_rot || !factor || i >= n_factor) ? 1.0f : factor[i];
        const float theta = (float) pos * std::pow(theta_scale, (float) i) / ff;
        cs = std::cos(theta);
        sn = std::sin(theta);
    }
};

}  // namespace slender::models::gemma4
