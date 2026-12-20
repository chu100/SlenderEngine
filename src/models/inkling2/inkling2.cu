// src/qwen35/q36_engine.cu by MR-5.
//
// Three parts, in the order the old file had them:
//   * load_inkling2: the family's geometry and tensor check, then (with SLENDER_INK2_IDS) the native host forward;
//   * namespace ink2: the verified host forward (INK-6), the oracle every later step is measured against;
//   * InkBackend / InkSession: the runtime contract over that forward (MR-4), whose Session re-runs the whole
//     sequence per call.  MR-6 gives it per-application state; this path then stays as --inkling-replay.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <map>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#include <direct.h>
#include <sys/stat.h>
#else
#include <sys/stat.h>
#include <sys/types.h>
#endif

#include "slender/artifact/dequant.hpp"
#include "slender/artifact/gguf_reader.hpp"
#include "slender/artifact/native_ckpt.hpp"
#include "slender/core/ctx_bound.hpp"      // ctx_room / ctx_fits: the --max-context boundary the session refuses on
#include "slender/models/backends.hpp"     // kNeedsLegacyPath
#include "slender/models/inkling2.hpp"     // inkling2_open
#include "slender/runtime/backend.hpp"
#include "slender/runtime/cli.hpp"         // runtime::model_path
#include "slender/runtime/driver.hpp"      // runtime::has_flag
#include "slender/runtime/gguf_eos.hpp"    // runtime::read_gguf_eos_ids
#include "slender/runtime/serve.hpp"       // runtime::ProposalHooks
#include "memory/detail.hpp"              // CK
#include "models/inkling2/ink2_native_load_api.hpp"
#include "models/inkling2/inkling2.hpp"
#include "models/inkling2/inkling2_gpu.hpp"
#include "models/model_types.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "../../../third_party/ggml/ggml-common.h"

namespace ink2 {
int run_from_env(const slender::GgufModel& gm);   // INK-6, defined below
}

namespace slender::models {

/// The context a command line that names no --max-context serves: the shared default (EngineOpts::ctx), which is what
/// this engine reported before it answered READY with the model's own 1M ceiling instead.
constexpr int64_t kInkDefaultContext = 32768;

/// Inkling 2 Mini (inkling2): 24 physical blocks; the loop core [loop.core_start, loop.core_end) runs num_loops
/// times, so one token walks 24 + (passes - 1) * core blocks from 24 weight sets. 128 experts, top 8; relative
/// position bias with L2 clips and no RoPE; sliding window on the local blocks, full attention on four.
bool load_inkling2(Model& m, std::string& err) {
    const slender::GgufModel& gm = *m.file;
    const slender::GgufFile& meta = gm.meta();
    const std::string p = "inkling2.";
    auto num = [&](const char* k, double dflt) {
        const slender::MetaValue* v = meta.get(p + k);
        return v && v->is_num() ? v->num() : dflt;
    };
    auto arr = [&](const char* k, int n, std::vector<int>& out) {
        const slender::MetaValue* v = meta.get(p + k);
        if (!v) return false;
        out.assign((size_t) n, 0);
        if (v->type == slender::MetaType::ARRAY) {
            if ((int) v->items.size() < n) return false;
            for (int i = 0; i < n; ++i) out[(size_t) i] = (int) v->items[(size_t) i].u;
        } else
            for (int i = 0; i < n; ++i) out[(size_t) i] = (int) v->u;
        return true;
    };
    auto& g = m.g;
    g = slender::core::ModelGeometry{};
    g.family = slender::ModelFamily::Unknown;

    const int n_blocks = (int) num("block_count", 0);
    m.loop_start  = (int) num("loop.core_start", 0);
    m.loop_end    = (int) num("loop.core_end", 0);
    m.loop_passes = (int) num("num_loops", 1);
    m.loop_rank   = (int) num("loop.gate_rank", 0);
    // the file counts every application of a looped block; the weights exist once
    const int n_phys = n_blocks - (m.loop_passes - 1) * (m.loop_end - m.loop_start);
    if (m.loop_passes < 1 || m.loop_end <= m.loop_start || m.loop_rank <= 0 || n_phys <= 0 || n_phys % 6) {
        err = "inkling2: invalid loop state";
        return false;
    }
    g.n_layers = n_phys;
    g.n_embd   = (int64_t) num("embedding_length", 0);
    g.n_expert = (int64_t) num("expert_count", 0);
    m.top_k    = (int64_t) num("expert_used_count", 0);
    g.n_expert_used = m.top_k;
    g.n_ff     = (int64_t) num("expert_feed_forward_length", 0);
    g.n_ff_shexp = 0;   // no shared expert, no dense FFN beside the experts
    g.head_dim = (int) num("attention.key_length", 0);
    m.eps      = (float) num("attention.layer_norm_rms_epsilon", 1e-6);
    m.window   = (int) num("attention.sliding_window", 0);
    m.softcap  = (float) num("final_logit_softcapping", 0);
    m.rope_base = 0.f;   // no RoPE: a relative position bias carries the positions
    m.n_rot = 0;
    // MR-7b.2 P1a: `inkling2.attention.log_scale_floor` / `log_scale_alpha` are the full-attention layers' log-scaled
    // positions.  They are read (and logged) at backend creation, where the GgufModel is first in hand; see the
    // "inkling2: tau log_scale_floor=..." line there.
    g.n_vocab = 0;
    if (const slender::MetaValue* v = meta.get("tokenizer.ggml.tokens")) g.n_vocab = (int64_t) v->count;

    g.ssm_state_size = g.ssm_k_heads = g.ssm_v_heads = g.ssm_d_conv = g.ssm_conv_channels = g.ssm_value_dim = 0;
    g.idx_q_heads = g.idx_key_dim = g.hc = g.hc_lr = 0;
    g.n_mtp_layers = 0;
    g.qsa_interval = 1;
    std::vector<int> nh, nkv, pat;
    if (!arr("attention.head_count", n_phys, nh) || !arr("attention.head_count_kv", n_phys, nkv) ||
        !arr("attention.sliding_window_pattern", n_phys, pat)) {
        err = "inkling2: per-layer attention arrays missing";
        return false;
    }
    g.n_head = *std::max_element(nh.begin(), nh.end());
    g.n_head_kv = *std::max_element(nkv.begin(), nkv.end());
    g.n_rot = 0;
    if (g.n_layers != 24 || g.n_embd != 2304 || g.n_expert != 128 || m.top_k != 8 || g.n_ff != 1152 ||
        g.head_dim != 128 || g.n_head != 24 || g.n_head_kv != 8 || m.window != 1024 || g.n_vocab <= 0) {
        err = "inkling2: a geometry this engine does not take";
        return false;
    }
    m.arch = Model::Arch::Inkling2;
    m.has_mtp = false;

    // the tensors the definition needs, checked by name and count before INK-2 wires them into the layers
    size_t found = 0, missing = 0, checked = 0;
    auto want = [&](const std::string& name) {
        ++checked;
        size_t sh = 0;
        if (gm.find(name, &sh) != nullptr) { ++found; return; }
        if (missing < 8) std::fprintf(stderr, "slenderengine: inkling2: missing %s\n", name.c_str());
        ++missing;
    };
    want("token_embd.weight");
    want("token_embd_norm.weight");
    want("output.weight");
    want("output_norm.weight");
    want("output_res_query.weight");
    want("loop_res_query.weight");
    want("loop_kv_res_query.weight");
    for (int i = 0; i < n_phys; ++i) {
        const bool swa = pat[(size_t) i] != 0;
        const bool core = i >= m.loop_start && i < m.loop_end;
        const std::string b = "blk." + std::to_string(i) + ".";
        for (const char* k : { "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                               "attn_gate.weight", "attn_q_clip.weight", "attn_sink_proj.weight", "attn_rel.weight",
                               "attn_rel_bias.weight", "attn_rel_clip.weight", "attn_k_conv.weight",
                               "attn_v_conv.weight", "attn_post_conv.weight", "ffn_post_conv.weight", "ffn_norm.weight",
                               "ffn_gate_up_exps.weight", "ffn_down_exps.weight", "ffn_gate_inp.weight",
                               "exp_probs_b.bias", "ffn_res_query.weight" })
            want(b + k);
        if (i > 0) want(b + "attn_res_query.weight");
        if (swa) {
            want(b + "attn_norm.weight");
        } else {
            for (const char* k : { "attn_q_inp_norm.weight", "attn_k_inp_norm.weight", "attn_v_inp_norm.weight",
                                   "attn_k_conv_proj.weight", "attn_v_conv_proj.weight" })
                want(b + k);
        }
        if (core)
            for (const char* k : { "loop_attn_down.weight", "loop_attn_gain.weight", "loop_attn_forget.weight",
                                   "loop_k_down.weight", "loop_k_gain.weight", "loop_k_forget.weight",
                                   "loop_v_down.weight", "loop_v_gain.weight", "loop_v_forget.weight",
                                   "loop_mlp_down.weight", "loop_mlp_gain.weight", "loop_mlp_forget.weight" })
                want(b + k);
    }
    if (missing) {
        err = "inkling2: " + std::to_string(missing) + " of " + std::to_string(checked) + " tensors not found";
        return false;
    }
    std::fprintf(stderr,
                 "slenderengine: inkling2 load check: %d physical blocks, loop core [%d, %d) x%d = %d applications, "
                 "%lld experts top %lld, n_embd %lld, %lld heads / %lld kv x %d, window %d, %zu tensors checked\n",
                 n_phys, m.loop_start, m.loop_end, m.loop_passes,
                 n_phys + (m.loop_passes - 1) * (m.loop_end - m.loop_start), (long long) g.n_expert,
                 (long long) m.top_k, (long long) g.n_embd, (long long) g.n_head, (long long) g.n_head_kv, g.head_dim,
                 m.window, checked);
    std::fprintf(stderr, "slenderengine: the Inkling 2 forward is not in this build yet (INK-2)\n");
    // INK-6: with SLENDER_INK2_IDS set, run the native host forward instead of stopping here.
    ink2::run_from_env(gm);
    std::exit(0);
}

}  // namespace slender::models

// =====================================================================================================
// INK-6: the Inkling 2 forward, host side, correctness first.
//
// Every formula here is the one verified numerically against llama.cpp's graph trace and then against the
// eight non-instrumented INK-0 logit files (memtools/inkling/ink2_forward.py reproduces all eight argmax).
// This is deliberately not a CUDA kernel: the point is a native path that is provably right, reusing the
// GGUF reader and the artifact dequantizers.  Speed work is INK-7.
//
// Layouts.  A weight tensor in the file has shape [ne0 = in, ne1 = out, ...] with ne0 contiguous, so it
// reads as W[out][in].  Activations here are column-per-token, X[in][token].
// =====================================================================================================
namespace ink2 {

constexpr int NE = 2304, NHEADS = 24, NKVH = 8, HD = 128, NCONV = 4;
constexpr int NPHYS = 24, CORE0 = 6, CORE1 = 18, NPASS = 3;
constexpr int NEXP = 128, TOPK = 8, NFF = 1152, RELLEN = 16, RELEXT = 1024;
constexpr int N_VOCAB_UNPADDED = 200058;
/// The full-attention layers' log-scaled position factor (llama.cpp inkling2.cpp:258-261, and ink2_forward.py's
/// `positions_tau`): 1 below the floor, so a prompt of `floor` tokens or fewer takes exactly the old numbers.
/// MR-7b.2 P1a: the floor and the alpha come from the GGUF (`inkling2.attention.log_scale_*`, see load_inkling2's log
/// line); these are only the fallback the loader uses when the file carries no such key.
constexpr int TAU_FLOOR = 8192;
constexpr float TAU_ALPHA = 0.1f;
inline float tau_at(int pos, int floor, float alpha) {
    const double x = (double) (pos + 1) / (double) floor;
    return (float) (1.0 + (double) alpha * std::log(x > 1.0 ? x : 1.0));
}
/// logical applications of a token: the prelude, the loop core three times, then the post-loop blocks.  A logical
/// slot owns its own attention/conv state; the weights are the 24 physical blocks' (MR-6).
constexpr int NLOG = NPHYS + (NPASS - 1) * (CORE1 - CORE0);
constexpr int KVROW = NKVH * HD;
static_assert(NLOG == 48, "the loop geometry changed");
constexpr float QKCLIP = 22.627416997969522f, RELCLIP = 8.0f, WSCALE = 8.0f;
constexpr float SITU_BETA = 4.0f, SITU_LB = 25.0f, SOFTCAP = 30.0f, EPS = 1e-6f;

/// block geometry per ggml type, for all 24 supported GGML quant formats
bool blk_geom(uint32_t t, int& elems, int& bytes) {
    switch (t) {
    case 0:  elems = 1;   bytes = 4;   return true;   // F32
    case 1:  elems = 1;   bytes = 2;   return true;   // F16
    case 2:  elems = 32;  bytes = 18;  return true;   // Q4_0
    case 3:  elems = 32;  bytes = 20;  return true;   // Q4_1
    case 6:  elems = 32;  bytes = 22;  return true;   // Q5_0
    case 7:  elems = 32;  bytes = 24;  return true;   // Q5_1
    case 8:  elems = 32;  bytes = 34;  return true;   // Q8_0
    case 10: elems = 256; bytes = 84;  return true;   // Q2_K
    case 11: elems = 256; bytes = 110; return true;   // Q3_K
    case 12: elems = 256; bytes = 144; return true;   // Q4_K
    case 13: elems = 256; bytes = 176; return true;   // Q5_K
    case 14: elems = 256; bytes = 210; return true;   // Q6_K
    case 16: elems = 256; bytes = 66;  return true;   // IQ2_XXS
    case 17: elems = 256; bytes = 74;  return true;   // IQ2_XS
    case 18: elems = 256; bytes = 98;  return true;   // IQ3_XXS
    case 19: elems = 256; bytes = 50;  return true;   // IQ1_S
    case 20: elems = 32;  bytes = 18;  return true;   // IQ4_NL
    case 21: elems = 256; bytes = 110; return true;   // IQ3_S
    case 22: elems = 256; bytes = 82;  return true;   // IQ2_S
    case 23: elems = 256; bytes = 136; return true;   // IQ4_XS
    case 29: elems = 256; bytes = 56;  return true;   // IQ1_M
    case 30: elems = 1;   bytes = 2;   return true;   // BF16
    case 39: elems = 32;  bytes = 17;  return true;   // MXFP4
    case 40: elems = 64;  bytes = 36;  return true;   // NVFP4
    default: return false;
    }
}

/// NVFP4: 64 values are 4 UE4M3 sub-block scales then 32 bytes of E2M1 codes; per sub-block the 16 codes
/// are 8 low nibbles then 8 high nibbles, the codes are the doubled MXFP4 table and the scale carries a
/// further 0.5 (the ggml convention; see gguf-py quants.NVFP4).
inline float ue4m3(unsigned x) {
    const unsigned e = (x >> 3) & 0xF, m = x & 0x7;
    if (x == 0 || x == 0x7F) return 0.0f;
    const float raw = (e == 0) ? (float) m * 1.953125e-3f                  // m * 2^-9
                               : (1.0f + (float) m / 8.0f) * std::pow(2.0f, (int) e - 7);
    return raw * 0.5f;
}
inline float e2m1(unsigned c) {
    static const float t[16] = {0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f,
                                0.f, -1.f, -2.f, -3.f, -4.f, -6.f, -8.f, -12.f};
    return t[c & 15];
}
inline uint32_t read_u32_le(const uint8_t* p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

void dequant_nvfp4(const uint8_t* src, float* out, int64_t n) {
    for (int64_t b = 0; b < n / 64; ++b) {
        const uint8_t* q = src + (size_t) b * 36;
        for (int s = 0; s < 4; ++s) {
            const float d = ue4m3(q[s]);
            const uint8_t* codes = q + 4 + s * 8;
            for (int j = 0; j < 8; ++j) out[(size_t) b * 64 + s * 16 + j] = d * e2m1(codes[j] & 0x0F);
            for (int j = 0; j < 8; ++j) out[(size_t) b * 64 + s * 16 + 8 + j] = d * e2m1(codes[j] >> 4);
        }
    }
}

inline void dequant_q4_1_blk(const uint8_t* b, float* out) {
    const float d = slender::fp16_to_fp32(slender::read_u16(b));
    const float m = slender::fp16_to_fp32(slender::read_u16(b + 2));
    const uint8_t* qs = b + 4;
    for (int j = 0; j < 16; ++j) {
        out[j] = (float) (qs[j] & 0x0F) * d + m;
        out[j + 16] = (float) (qs[j] >> 4) * d + m;
    }
}

inline void dequant_q2_K_blk(const uint8_t* b, float* out) {
    const float d = slender::fp16_to_fp32(slender::read_u16(b + 80));
    const float mn = slender::fp16_to_fp32(slender::read_u16(b + 82));
    const uint8_t* q = b + 16;
    float* y = out;
    int is = 0;
    for (int n = 0; n < 256; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc = b[is++];
            float dl = d * (float) (sc & 0x0F), ml = mn * (float) (sc >> 4);
            for (int l = 0; l < 16; ++l) *y++ = dl * (float) ((int8_t) ((q[l] >> shift) & 3)) - ml;
            sc = b[is++];
            dl = d * (float) (sc & 0x0F);
            ml = mn * (float) (sc >> 4);
            for (int l = 0; l < 16; ++l) *y++ = dl * (float) ((int8_t) ((q[l + 16] >> shift) & 3)) - ml;
            shift += 2;
        }
        q += 32;
    }
}

inline void dequant_iq2_xxs_blk(const uint8_t* b, float* out) {
    const float d = slender::fp16_to_fp32(slender::read_u16(b));
    float* y = out;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint8_t* p = b + 2 + ib32 * 8;
        const uint32_t aux1 = read_u32_le(p + 4);
        const float db = d * (0.5f + (float) (aux1 >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint64_t gw = iq2xxs_grid[p[l]];
            const uint8_t signs = ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
            for (int j = 0; j < 8; ++j) {
                const uint8_t g = (uint8_t) ((gw >> (8 * j)) & 0xFFu);
                y[j] = db * (float) g * ((signs & kmask_iq2xs[j]) ? -1.0f : 1.0f);
            }
            y += 8;
        }
    }
}

inline void dequant_iq2_xs_blk(const uint8_t* b, float* out) {
    const float d = slender::fp16_to_fp32(slender::read_u16(b));
    float* y = out;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint8_t sc = b[66 + ib32];
        const float db[2] = {d * (0.5f + (float) (sc & 0x0F)) * 0.25f, d * (0.5f + (float) (sc >> 4)) * 0.25f};
        for (int l = 0; l < 4; ++l) {
            const uint16_t q16 = slender::read_u16(b + 2 + (ib32 * 4 + l) * 2);
            const uint64_t gw = iq2xs_grid[q16 & 511u];
            const uint8_t signs = ksigns_iq2xs[q16 >> 9];
            for (int j = 0; j < 8; ++j) {
                const uint8_t g = (uint8_t) ((gw >> (8 * j)) & 0xFFu);
                y[j] = db[l >> 1] * (float) g * ((signs & kmask_iq2xs[j]) ? -1.0f : 1.0f);
            }
            y += 8;
        }
    }
}

inline void dequant_iq3_xxs_blk(const uint8_t* b, float* out) {
    const float d = slender::fp16_to_fp32(slender::read_u16(b));
    const uint8_t* qs = b + 2;
    const uint8_t* ss = b + 66;
    float* y = out;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint32_t aux32 = read_u32_le(ss + ib32 * 4);
        const float db = d * (0.5f + (float) (aux32 >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
            const uint32_t g1 = iq3xxs_grid[qs[2 * l + 0]];
            const uint32_t g2 = iq3xxs_grid[qs[2 * l + 1]];
            for (int j = 0; j < 4; ++j) {
                y[j + 0] = db * (float) ((g1 >> (8 * j)) & 0xFFu) * ((signs & kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                y[j + 4] = db * (float) ((g2 >> (8 * j)) & 0xFFu) * ((signs & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
            }
            y += 8;
        }
        qs += 8;
    }
}

inline void dequant_iq1_s_blk(const uint8_t* b, float* out) {
    const float d = slender::fp16_to_fp32(slender::read_u16(b));
    const uint8_t* qs = b + 2;
    float* y = out;
    for (int ib = 0; ib < 8; ++ib) {
        const uint16_t qh = slender::read_u16(b + 34 + ib * 2);
        const float dl = d * (float) (2 * ((qh >> 12) & 7u) + 1);
        const float delta = (qh & 0x8000u) ? -IQ1S_DELTA : IQ1S_DELTA;
        for (int l = 0; l < 4; ++l) {
            const uint64_t gw = iq1s_grid[qs[l] | (((qh >> (3 * l)) & 7u) << 8)];
            for (int j = 0; j < 8; ++j) {
                const int8_t g = (int8_t) ((gw >> (8 * j)) & 0xFFu);
                y[j] = dl * ((float) g + delta);
            }
            y += 8;
        }
        qs += 4;
    }
}

inline void dequant_iq3_s_blk(const uint8_t* b, float* out) {
    const float d = slender::fp16_to_fp32(slender::read_u16(b));
    const uint8_t* qs = b + 2;
    const uint8_t* qh = b + 66;
    const uint8_t* signs = b + 74;
    float* y = out;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint8_t sc = b[106 + (ib32 >> 1)];
        const float db = d * (float) (1 + 2 * (int) ((ib32 & 1) ? (sc >> 4) : (sc & 0x0F)));
        for (int l = 0; l < 4; ++l) {
            const uint32_t g1 = iq3s_grid[(unsigned) qs[2 * l + 0] | (((unsigned) qh[ib32] << (8 - 2 * l)) & 256u)];
            const uint32_t g2 = iq3s_grid[(unsigned) qs[2 * l + 1] | (((unsigned) qh[ib32] << (7 - 2 * l)) & 256u)];
            for (int j = 0; j < 4; ++j) {
                y[j + 0] = db * (float) ((g1 >> (8 * j)) & 0xFFu) * ((signs[l] & kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                y[j + 4] = db * (float) ((g2 >> (8 * j)) & 0xFFu) * ((signs[l] & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
            }
            y += 8;
        }
        qs += 8;
        signs += 4;
    }
}

inline void dequant_iq2_s_blk(const uint8_t* b, float* out) {
    const float d = slender::fp16_to_fp32(slender::read_u16(b));
    const uint8_t* qs = b + 2;
    const uint8_t* signs = b + 34;
    const uint8_t* qh = b + 66;
    float* y = out;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint8_t sc = b[74 + ib32];
        const float db[2] = {d * (0.5f + (float) (sc & 0x0F)) * 0.25f, d * (0.5f + (float) (sc >> 4)) * 0.25f};
        for (int l = 0; l < 4; ++l) {
            const float dl = db[l >> 1];
            const uint64_t gw = iq2s_grid[(unsigned) qs[l] | (((unsigned) qh[ib32] << (8 - 2 * l)) & 0x300u)];
            for (int j = 0; j < 8; ++j) {
                const uint8_t g = (uint8_t) ((gw >> (8 * j)) & 0xFFu);
                y[j] = dl * (float) g * ((signs[l] & kmask_iq2xs[j]) ? -1.0f : 1.0f);
            }
            y += 8;
        }
        qs += 4;
        signs += 4;
    }
}

inline void dequant_iq1_m_blk(const uint8_t* b, float* out) {
    const uint16_t sc[4] = {slender::read_u16(b + 48), slender::read_u16(b + 50),
                            slender::read_u16(b + 52), slender::read_u16(b + 54)};
    const uint16_t d_u16 = (uint16_t) ((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) |
                                       ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
    const float d = slender::fp16_to_fp32(d_u16);
    const uint8_t* qs = b;
    const uint8_t* qh = b + 32;
    float* y = out;
    for (int ib = 0; ib < 8; ++ib) {
        const float dl1 = d * (float) (2 * ((sc[ib >> 1] >> (6 * (ib & 1) + 0)) & 0x7u) + 1);
        const float dl2 = d * (float) (2 * ((sc[ib >> 1] >> (6 * (ib & 1) + 3)) & 0x7u) + 1);
        const uint16_t idx[4] = {
            (uint16_t) (qs[0] | (((unsigned) qh[0] << 8) & 0x700u)),
            (uint16_t) (qs[1] | (((unsigned) qh[0] << 4) & 0x700u)),
            (uint16_t) (qs[2] | (((unsigned) qh[1] << 8) & 0x700u)),
            (uint16_t) (qs[3] | (((unsigned) qh[1] << 4) & 0x700u)),
        };
        const float delta[4] = {
            (qh[0] & 0x08u) ? -IQ1S_DELTA : IQ1S_DELTA,
            (qh[0] & 0x80u) ? -IQ1S_DELTA : IQ1S_DELTA,
            (qh[1] & 0x08u) ? -IQ1S_DELTA : IQ1S_DELTA,
            (qh[1] & 0x80u) ? -IQ1S_DELTA : IQ1S_DELTA,
        };
        for (int l = 0; l < 4; ++l) {
            const float dl = (l < 2) ? dl1 : dl2;
            const uint64_t gw = iq1s_grid[idx[l]];
            for (int j = 0; j < 8; ++j) {
                const int8_t g = (int8_t) ((gw >> (8 * j)) & 0xFFu);
                y[j] = dl * ((float) g + delta[l]);
            }
            y += 8;
        }
        qs += 4;
        qh += 2;
    }
}

inline void dequant_mxfp4_blk(const uint8_t* b, float* out) {
    const uint8_t e = b[0];
    const uint32_t bits = (e < 2u) ? (0x00200000u << e) : ((uint32_t) (e - 1u) << 23);
    float d;
    std::memcpy(&d, &bits, sizeof(float));
    const uint8_t* qs = b + 1;
    for (int j = 0; j < 16; ++j) {
        out[j + 0] = (float) kvalues_mxfp4[qs[j] & 0x0F] * d;
        out[j + 16] = (float) kvalues_mxfp4[qs[j] >> 4] * d;
    }
}

/// dequantize `n` contiguous values of `type` (`n` a whole number of blocks)
void dequant(uint32_t type, const uint8_t* src, float* out, int64_t n) {
    if (type == 40) { dequant_nvfp4(src, out, n); return; }
    int el = 0, by = 0;
    if (!blk_geom(type, el, by)) {
        std::fprintf(stderr, "ink2: unsupported tensor type %u (%s)\n", type, slender::ggml_type_name(type));
        std::exit(1);
    }
    for (int64_t i = 0; i < n; i += el) {
        const uint8_t* b = src + (size_t) (i / el) * (size_t) by;
        switch (type) {
        case 0:  slender::dequantize_f32(b, out + i, (int) el); break;
        case 1:  slender::dequantize_f16(b, out + i, (int) el); break;
        case 2:  slender::dequantize_q4_0(b, out + i); break;
        case 3:  dequant_q4_1_blk(b, out + i); break;
        case 6:  slender::dequantize_q5_0(b, out + i); break;
        case 7:  slender::dequantize_q5_1(b, out + i); break;
        case 8:  slender::dequantize_q8_0(b, out + i); break;
        case 10: dequant_q2_K_blk(b, out + i); break;
        case 11: slender::dequantize_q3_K(b, out + i); break;
        case 12: slender::dequantize_q4_K(b, out + i); break;
        case 13: slender::dequantize_q5_K(b, out + i); break;
        case 14: slender::dequantize_q6_K(b, out + i); break;
        case 16: dequant_iq2_xxs_blk(b, out + i); break;
        case 17: dequant_iq2_xs_blk(b, out + i); break;
        case 18: dequant_iq3_xxs_blk(b, out + i); break;
        case 19: dequant_iq1_s_blk(b, out + i); break;
        case 20: slender::dequantize_iq4_nl(b, out + i); break;
        case 21: dequant_iq3_s_blk(b, out + i); break;
        case 22: dequant_iq2_s_blk(b, out + i); break;
        case 23: slender::dequantize_iq4_xs(b, out + i); break;
        case 29: dequant_iq1_m_blk(b, out + i); break;
        case 30: slender::dequantize_bf16(b, out + i, (int) el); break;
        case 39: dequant_mxfp4_blk(b, out + i); break;
        default: std::exit(1);
        }
    }
}

/// row-major dense matrix, `r` rows and `c` columns
struct M {
    int r = 0, c = 0;
    std::vector<float> a;
    M() = default;
    M(int r_, int c_) : r(r_), c(c_), a((size_t) r_ * c_, 0.0f) {}
    float& operator()(int i, int j) { return a[(size_t) i * c + j]; }
    float operator()(int i, int j) const { return a[(size_t) i * c + j]; }
};

// =====================================================================================================
// MR-0b: intermediate tensor dumps, the C++ half of the comparison against the NumPy reference.
//
// SLENDER_INK2_DUMP_TENSORS=<dir> - or SLENDER_INK2_DUMP=<an existing directory> - turns it on for the FIRST
// whole-prompt forward of the process; SLENDER_INK2_DUMP_SLOTS=<csv of logical slots> picks the applications that
// also get the attention/MoE detail (default 0,6,17,23,24,36,47 - the prelude's first, the loop core's first and
// last, the post-loop's first and last, and both later passes' first and last).  Every application writes l_in and
// l_out, whatever the slot list says.
//
// Each tensor is a raw little-endian f32 file, row-major [rows][cols], rows = channels and cols = tokens, named
// <dir>/<ll>_<what>.f32 with `ll` the logical slot; <dir>/index.txt lists "name rows cols" in write order, so a
// comparator never has to guess a shape.  The prompt's ids go to <dir>/ids.i32, one int32 row.
// `memtools/inkling/ink2_forward.py --dump=<dir>` writes the same names and layout from NumPy.
//
// Default off.  With the switch unset the forward pays one predictable branch per application and nothing else; with
// it on the math is untouched (every write is a copy of a value the forward already has).
struct TDump {
    bool on = false;            ///< the switch is set (parsed once, from the environment)
    bool live = false;          ///< inside the forward being dumped
    bool done = false;          ///< that forward has finished; a second one is not dumped
    std::string dir;
    std::vector<char> detail;   ///< per logical slot: also write the detail tensors for this application
    std::FILE* index = nullptr;
    int nt = 0;                 ///< tokens in the dumped forward
    int64_t base = 0;           ///< absolute position of its first token

    /// the detail tensors of logical slot `il` are wanted
    bool want(int il) const { return live && il >= 0 && (size_t) il < detail.size() && detail[(size_t) il] != 0; }

    /// a file name for logical slot `il` with suffix `what` ("l_in", "Q", ...), zero padded so a directory sorts
    static std::string name(int il, const char* what) {
        char b[48];
        std::snprintf(b, sizeof b, "%02d_%s", il, what);
        return b;
    }

    void begin(const std::vector<int>& ids, int64_t base_pos);
    void end();
    void put(const std::string& n, const M& m) { putf(n, m.r, m.c, m.a.data()); }
    void putf(const std::string& n, int rows, int cols, const float* a);
    void puti(const std::string& n, int rows, int cols, const int* a);
    /// parse SLENDER_INK2_DUMP_TENSORS / SLENDER_INK2_DUMP / SLENDER_INK2_DUMP_SLOTS; idempotent
    void open_env();
};

inline TDump g_dump;

inline bool is_dir_path(const std::string& p) {
#if defined(_WIN32)
    struct _stat st;
    return _stat(p.c_str(), &st) == 0 && (st.st_mode & _S_IFDIR) != 0;
#else
    struct stat st;
    return stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
#endif
}

inline void make_dir_path(const std::string& p) {
#if defined(_WIN32)
    _mkdir(p.c_str());
#else
    mkdir(p.c_str(), 0777);
#endif
}

inline void TDump::open_env() {
    if (on) return;
    const char* tens = std::getenv("SLENDER_INK2_DUMP_TENSORS");
    if (!tens || !*tens) {
        // the MR-0b switch also answers to SLENDER_INK2_DUMP when that names an existing directory (its other use is a
        // logits file name, which is a path that is not a directory)
        const char* d = std::getenv("SLENDER_INK2_DUMP");
        if (d && *d && is_dir_path(d)) tens = d;
    }
    if (!tens || !*tens) return;
    dir = tens;
    make_dir_path(dir);
    detail.assign((size_t) NLOG, 0);
    const char* slots = std::getenv("SLENDER_INK2_DUMP_SLOTS");
    if (slots && *slots) {
        for (const char* p = slots; *p;) {
            char* e = nullptr;
            const long v = std::strtol(p, &e, 10);
            if (e == p) break;
            if (v >= 0 && v < NLOG) detail[(size_t) v] = 1;
            p = (*e == ',') ? e + 1 : e;
        }
    } else {
        for (int s : {0, 6, 17, 23, 24, 36, 47}) detail[(size_t) s] = 1;
    }
    on = true;
    std::fprintf(stderr, "ink2: intermediate tensor dumps to %s (slots", dir.c_str());
    for (int i = 0; i < NLOG; ++i)
        if (detail[(size_t) i]) std::fprintf(stderr, " %d", i);
    std::fprintf(stderr, ")\n");
}

inline void TDump::begin(const std::vector<int>& ids, int64_t base_pos) {
    if (!on || done) return;
    live = true;
    nt = (int) ids.size();
    base = base_pos;
    index = std::fopen((dir + "/index.txt").c_str(), "wb");
    if (!index) std::fprintf(stderr, "ink2: cannot write %s/index.txt (%s)\n", dir.c_str(), std::strerror(errno));
    std::vector<int> i32(ids.begin(), ids.end());
    puti("ids", 1, nt, i32.data());
    char hdr[64];
    std::snprintf(hdr, sizeof hdr, "# base %lld tokens %d", (long long) base, nt);
    if (index) std::fprintf(index, "%s\n", hdr);
}

inline void TDump::end() {
    if (!live) return;
    live = false;
    done = true;
    if (index) std::fclose(index);
    index = nullptr;
}

inline void TDump::putf(const std::string& n, int rows, int cols, const float* a) {
    if (!live) return;
    const std::string p = dir + "/" + n + ".f32";
    std::FILE* f = std::fopen(p.c_str(), "wb");
    if (!f) {
        std::fprintf(stderr, "ink2: cannot write %s (%s)\n", p.c_str(), std::strerror(errno));
        return;
    }
    const size_t got = std::fwrite(a, sizeof(float), (size_t) rows * (size_t) cols, f);
    std::fclose(f);
    if (got != (size_t) rows * (size_t) cols) std::fprintf(stderr, "ink2: short write to %s\n", p.c_str());
    if (index) std::fprintf(index, "%s %d %d\n", n.c_str(), rows, cols);
}

inline void TDump::puti(const std::string& n, int rows, int cols, const int* a) {
    if (!live) return;
    const std::string p = dir + "/" + n + ".i32";
    std::FILE* f = std::fopen(p.c_str(), "wb");
    if (!f) {
        std::fprintf(stderr, "ink2: cannot write %s (%s)\n", p.c_str(), std::strerror(errno));
        return;
    }
    std::fwrite(a, sizeof(int), (size_t) rows * (size_t) cols, f);
    std::fclose(f);
    if (index) std::fprintf(index, "%s.i32 %d %d\n", n.c_str(), rows, cols);
}


int thread_count() {
    static const int n = (int) std::max(1u, std::thread::hardware_concurrency());
    return n;
}

/// W[rows][k] * X[k][cols] -> [rows][cols], split over rows with plain threads (this build has no OpenMP)
M mul(const M& W, const M& X) {
    M Y(W.r, X.c);
    const int T = std::max(1, std::min(thread_count(), W.r));
    auto work = [&](int t) {
        const int lo = (int) ((int64_t) W.r * t / T), hi = (int) ((int64_t) W.r * (t + 1) / T);
        for (int i = lo; i < hi; ++i) {
            const float* w = &W.a[(size_t) i * W.c];
            float* y = &Y.a[(size_t) i * X.c];
            for (int j = 0; j < X.c; ++j) y[j] = 0.0f;
            for (int k = 0; k < W.c; ++k) {
                const float wv = w[k];
                if (wv == 0.0f) continue;
                const float* x = &X.a[(size_t) k * X.c];
                for (int j = 0; j < X.c; ++j) y[j] += wv * x[j];
            }
        }
    };
    std::vector<std::thread> th;
    for (int t = 1; t < T; ++t) th.emplace_back(work, t);
    work(0);
    for (auto& x : th) x.join();
    return Y;
}

inline float sig_(float x) { return 1.0f / (1.0f + std::exp(-x)); }

/// weighted rms over the row axis, per token; `w` is [1][r]
M rmsnorm(const M& X, const M& w) {
    M Y(X.r, X.c);
    for (int j = 0; j < X.c; ++j) {
        float ss = 0.0f;
        for (int i = 0; i < X.r; ++i) ss += X(i, j) * X(i, j);
        const float inv = 1.0f / std::sqrt(ss / (float) X.r + EPS);
        for (int i = 0; i < X.r; ++i) Y(i, j) = X(i, j) * inv * w(0, i);
    }
    return Y;
}

/// unweighted rms over the row axis, per token
M rmsplain(const M& X) {
    M Y(X.r, X.c);
    for (int j = 0; j < X.c; ++j) {
        float ss = 0.0f;
        for (int i = 0; i < X.r; ++i) ss += X(i, j) * X(i, j);
        const float inv = 1.0f / std::sqrt(ss / (float) X.r + EPS);
        for (int i = 0; i < X.r; ++i) Y(i, j) = X(i, j) * inv;
    }
    return Y;
}

/// L2 clip each group of `group` rows to at most `threshold`, after the optional per-group scale
void l2clip_rows(M& X, int group, const M* scale, float threshold) {
    for (int j = 0; j < X.c; ++j) {
        for (int g = 0; g < X.r / group; ++g) {
            if (scale)
                for (int i = 0; i < group; ++i) X(g * group + i, j) *= (*scale)(g, i);
            float ss = 0.0f;
            for (int i = 0; i < group; ++i) ss += X(g * group + i, j) * X(g * group + i, j);
            const float f = std::min(1.0f, threshold / (std::sqrt(ss) + 1e-6f));
            if (f < 1.0f)
                for (int i = 0; i < group; ++i) X(g * group + i, j) *= f;
        }
    }
}

/// static short conv with the residual: (x + sum_k w[:,k] x[t-(n_conv-1-k)]) / sqrt(n_conv+1)
M conv_static(const M& X, const M& w) {
    M Y(X.r, X.c);
    for (int j = 0; j < X.c; ++j)
        for (int i = 0; i < X.r; ++i) {
            float acc = X(i, j);
            for (int k = 0; k < NCONV; ++k) {
                const int src = j - (NCONV - 1 - k);
                if (src >= 0) acc += w(i, k) * X(i, src);
            }
            Y(i, j) = acc / std::sqrt((float) NCONV + 1.0f);
        }
    return Y;
}

/// full-attention K/V: static taps plus the input-dependent taps, residual over sqrt(2*n_conv+1).  The tap
/// tensor is [NCONV*NKVH][tokens] with ne0 fastest, so the tap index is lag + NCONV*head, and the dynamic
/// window reads x[t - lag] - the opposite convention to the static taps.
M conv_dynamic(const M& P, const M& w, const M& dyn) {
    M Y(P.r, P.c);
    const int per_head = P.r / NKVH;
    for (int j = 0; j < P.c; ++j)
        for (int i = 0; i < P.r; ++i) {
            float acc = P(i, j);
            for (int k = 0; k < NCONV; ++k) {
                const int src = j - (NCONV - 1 - k);
                if (src >= 0) acc += w(i, k) * P(i, src);
            }
            const int head = i / per_head;
            for (int lag = 0; lag < NCONV; ++lag) {
                const int src = j - lag;
                if (src >= 0) acc += dyn(lag + NCONV * head, j) * P(i, src);
            }
            Y(i, j) = acc / std::sqrt(2.0f * NCONV + 1.0f);
        }
    return Y;
}

/// depth mix over the bank plus the current stream: rms over ne0 per token, a learned query softmaxed over
/// the depth axis, and the result mixed.  Returns [nq*NE][tokens].
M mix_states(const std::vector<M>& bank, const M& cur, const M& query, int nq) {
    const int depth = (int) bank.size() + 1, e = cur.r, n = cur.c;
    std::vector<M> st;
    st.reserve((size_t) depth);
    for (size_t i = bank.size(); i-- > 0;) st.push_back(rmsplain(bank[i]));   // reversed bank
    st.push_back(rmsplain(cur));
    M res(nq * e, n);
    for (int k = 0; k < nq; ++k)
        for (int j = 0; j < n; ++j) {
            std::vector<double> sc((size_t) depth);
            double mx = 0.0;
            for (int d = 0; d < depth; ++d) {
                double acc = 0.0;
                for (int i = 0; i < e; ++i) acc += (double) st[(size_t) d](i, j) * (double) query(k, i);
                sc[(size_t) d] = acc / std::sqrt((double) e);
                mx = std::max(mx, sc[(size_t) d]);
            }
            double den = 0.0;                                              // no virtual zero sink on the depth axis
            for (double v : sc) den += std::exp(v - mx);
            for (int i = 0; i < e; ++i) {
                double acc = 0.0;
                for (int d = 0; d < depth; ++d) acc += std::exp(sc[(size_t) d] - mx) * (double) st[(size_t) d](i, j);
                res(k * e + i, j) = (float) (acc / den);
            }
        }
    return res;
}

/// (1 - forget) * cur + gain * message, both gates tanh of a rank-64 projection of the two rms norms
M control(const M& cur, const M& msg, const M& down, const M& gainw, const M& forgetw) {
    M cat(2 * cur.r, cur.c);
    const M rc = rmsplain(cur), rm = rmsplain(msg);
    for (int i = 0; i < cur.r; ++i)
        for (int j = 0; j < cur.c; ++j) { cat(i, j) = rc(i, j); cat(cur.r + i, j) = rm(i, j); }
    const M g = mul(down, cat);
    const M gain = mul(gainw, g), forget = mul(forgetw, g);
    M out(cur.r, cur.c);
    for (int i = 0; i < cur.r; ++i)
        for (int j = 0; j < cur.c; ++j)
            out(i, j) = (1.0f - std::tanh(forget(i, j))) * cur(i, j) + std::tanh(gain(i, j)) * msg(i, j);
    return out;
}

/// file access: whole tensors cached as f32, expert slices dequantized on demand
struct Src {
    const slender::GgufModel& gm;
    std::unordered_map<std::string, M> w;
    std::unordered_map<std::string, std::vector<float>> v;
    std::unordered_map<std::string, M> experts;

    explicit Src(const slender::GgufModel& g) : gm(g) {}

    bool has(const std::string& n) const { return gm.find(n, nullptr) != nullptr; }

    const slender::TensorInfo& info(const std::string& n, size_t* sh) const {
        const auto* t = gm.find(n, sh);
        if (!t) {
            std::fprintf(stderr, "ink2: missing tensor %s\n", n.c_str());
            std::exit(1);
        }
        return *t;
    }

    /// a 2-D weight as [ne1][ne0]; a 1-D tensor becomes a single row
    const M& W(const std::string& n) {
        const auto it = w.find(n);
        if (it != w.end()) return it->second;
        size_t sh = 0;
        const auto& t = info(n, &sh);
        const int64_t elems = (int64_t) t.elements();
        const int cols = (int) t.shape[0];
        M m((int) (elems / cols), cols);
        const uint8_t* ptr = gm.shard(sh).tensor_data(t);
        if (!ptr) {
            std::fprintf(stderr, "ink2: null tensor payload for %s\n", n.c_str());
            std::exit(1);
        }
        dequant(t.type, ptr, m.a.data(), elems);
        return w.emplace(n, std::move(m)).first->second;
    }

    const std::vector<float>& V(const std::string& n) {
        const auto it = v.find(n);
        if (it != v.end()) return it->second;
        const M& m = W(n);
        return v.emplace(n, m.a).first->second;
    }

    /// expert `e` of a 3-D expert tensor, as [ne1][ne0]
    const M& E(const std::string& n, int e) {
        const std::string key = n + "#" + std::to_string(e);
        const auto it = experts.find(key);
        if (it != experts.end()) return it->second;
        size_t sh = 0;
        const auto& t = info(n, &sh);
        const int nin = (int) t.shape[0], nout = (int) t.shape[1];
        int el = 0, by = 0;
        if (!blk_geom(t.type, el, by)) {
            std::fprintf(stderr, "ink2: bad expert quant type %u\n", t.type);
            std::exit(1);
        }
        const size_t row_bytes = (size_t) (nin / el) * by;
        const uint8_t* base = gm.shard(sh).tensor_data(t) + (size_t) e * (size_t) nout * row_bytes;
        M m(nout, nin);
        for (int r = 0; r < nout; ++r) dequant(t.type, base + (size_t) r * row_bytes, &m.a[(size_t) r * nin], nin);
        return experts.emplace(key, std::move(m)).first->second;
    }

    /// one row of a weight tensor dotted with `vec`, without materializing the whole tensor (the 201k-row head)
    float row_dot(const std::string& n, int row, const float* vec) {
        size_t sh = 0;
        const auto& t = info(n, &sh);
        const int nin = (int) t.shape[0];
        int el = 0, by = 0;
        blk_geom(t.type, el, by);
        const size_t row_bytes = (size_t) (nin / el) * by;
        const uint8_t* src = gm.shard(sh).tensor_data(t) + (size_t) row * row_bytes;
        std::vector<float> tmp((size_t) nin);
        dequant(t.type, src, tmp.data(), nin);
        double acc = 0.0;
        for (int i = 0; i < nin; ++i) acc += (double) tmp[(size_t) i] * (double) vec[i];
        return (float) acc;
    }

    /// one row of a quantized embedding table
    void emb_row(const std::string& n, int row, float* out) {
        size_t sh = 0;
        const auto& t = info(n, &sh);
        const int nin = (int) t.shape[0];
        int el = 0, by = 0;
        blk_geom(t.type, el, by);
        const size_t row_bytes = (size_t) (nin / el) * by;
        dequant(t.type, gm.shard(sh).tensor_data(t) + (size_t) row * row_bytes, out, nin);
    }

    void clear_experts() { experts.clear(); }
};

struct Block {
    M q, k, v, out, gate, qclip, sink, rel, relbias, relclip;
    M kconv, vconv, postconv, ffnpostconv, ffnnorm, router, resq, ffnresq, attn_norm;
    M qn, kn, vn, kconvp, vconvp;
    M ctrl_down[4], ctrl_gain[4], ctrl_forget[4];
    bool swa = true;

    void load(Src& s, int phys) {
        const std::string p = "blk." + std::to_string(phys) + ".";
        q = s.W(p + "attn_q.weight");
        k = s.W(p + "attn_k.weight");
        v = s.W(p + "attn_v.weight");
        out = s.W(p + "attn_output.weight");
        gate = s.W(p + "attn_gate.weight");
        qclip = s.W(p + "attn_q_clip.weight");
        sink = s.W(p + "attn_sink_proj.weight");
        rel = s.W(p + "attn_rel.weight");
        relbias = s.W(p + "attn_rel_bias.weight");
        // the file's table has RELEXT rows; a distance of RELEXT or more clamps to a padded row of zeros (llama.cpp
        // pads the table by one row: ggml_pad(..., 0, 1)).  Without it, row == RELEXT reads one row past the end.
        {
            M padded(relbias.r + 1, relbias.c);
            for (int r = 0; r < relbias.r; ++r)
                for (int c = 0; c < relbias.c; ++c) padded(r, c) = relbias(r, c);
            relbias = std::move(padded);
        }
        relclip = s.W(p + "attn_rel_clip.weight");
        kconv = s.W(p + "attn_k_conv.weight");
        vconv = s.W(p + "attn_v_conv.weight");
        postconv = s.W(p + "attn_post_conv.weight");
        ffnpostconv = s.W(p + "ffn_post_conv.weight");
        ffnnorm = s.W(p + "ffn_norm.weight");
        router = s.W(p + "ffn_gate_inp.weight");
        ffnresq = s.W(p + "ffn_res_query.weight");
        swa = !(phys == 5 || phys == 11 || phys == 17 || phys == 23);
        if (swa) {
            attn_norm = s.W(p + "attn_norm.weight");
        } else {
            qn = s.W(p + "attn_q_inp_norm.weight");
            kn = s.W(p + "attn_k_inp_norm.weight");
            vn = s.W(p + "attn_v_inp_norm.weight");
            kconvp = s.W(p + "attn_k_conv_proj.weight");
            vconvp = s.W(p + "attn_v_conv_proj.weight");
        }
        if (phys > 0) resq = s.W(p + "attn_res_query.weight");
        // the cross-pass control exists on the loop core only
        if (phys >= CORE0 && phys < CORE1) {
            static const char* names[4] = {"attn_", "k_", "v_", "mlp_"};
            for (int c = 0; c < 4; ++c) {
                const std::string pre = p + "loop_" + names[c];
                ctrl_down[c] = s.W(pre + "down.weight");
                ctrl_gain[c] = s.W(pre + "gain.weight");
                ctrl_forget[c] = s.W(pre + "forget.weight");
            }
        }
    }
};

struct Ctx {
    Src src;
    std::vector<Block> blocks;
    M res_q, res_kv, out_res_q, out_norm, tok_norm;
    std::string path_emb, path_head;
    /// MR-7b.2 P1a: the full-attention layers' log-scaled positions, from the GGUF (see the loader's tau log line).
    /// Set before `load()`; the defaults are the reference implementation's, used only when the file has no such key.
    int tau_floor = TAU_FLOOR;
    float tau_alpha = TAU_ALPHA;

    explicit Ctx(const slender::GgufModel& g) : src(g) {}

    void load() {
        blocks.resize(NPHYS);
        for (int i = 0; i < NPHYS; ++i) blocks[(size_t) i].load(src, i);
        res_q = src.W("loop_res_query.weight");
        res_kv = src.W("loop_kv_res_query.weight");
        out_res_q = src.W("output_res_query.weight");
        out_norm = src.W("output_norm.weight");
        tok_norm = src.W("token_embd_norm.weight");
        path_emb = "token_embd.weight";
        path_head = "output.weight";
        // Every dense matrix has been copied into `blocks` / members above; drop the duplicate cache (~3 GiB FP32).
        src.w.clear();
    }

    /// the four message queries of a core layer: [res_q[2i], res_kv[2i], res_kv[2i+1], res_q[2i+1]]
    M msg_query(int ip) const {
        const int i = ip - CORE0;
        M q(4, NE);
        for (int k = 0; k < NE; ++k) {
            q(0, k) = res_q(2 * i, k);
            q(1, k) = res_kv(2 * i, k);
            q(2, k) = res_kv(2 * i + 1, k);
            q(3, k) = res_q(2 * i + 1, k);
        }
        return q;
    }
};

// =====================================================================================================
// MR-6: per-application decode state, so a decode step costs one token instead of the whole sequence.
//
// The replay above is O(n) per token because it re-runs every application over the whole prefix.  What a token
// actually needs from the past is small, and it is the same list for all 48 applications:
//
//   * the attention K/V of the tokens still in reach - the last 1,024 on a sliding-window application (40 of the
//     48 slots), everything on a full-attention one (8 slots: logical 5, 11, 17, 23, 29, 35, 41 and 47, i.e. the
//     applications whose weight block is a full-attention one);
//   * the last NCONV-1 inputs of each of the four short convolutions (K pre-conv, V pre-conv, the attention output
//     before attn_post_conv, and the MoE output before ffn_post_conv), each independent per slot.
//
// Everything else is token-local by construction and needs no state: the depth bank is rebuilt from this token's
// own streams, the cross-pass messages are mixed from this token's own pass outputs, and the relative-position
// bias is a function of the distance only.  So a Session is 48 SlotStates plus the weights.
//
// Parity: the arithmetic below is the replay's, one column at a time and in the same order (same double
// accumulators over the same key order, same convolution tap order), which is what makes the two agree bitwise.
// =====================================================================================================

/// the sliding window of a local application, and the number of tokens a full-attention one appends
constexpr int WINDOW = RELEXT;

/// one application's short-convolution history: the previous NCONV-1 columns, most recent first
struct Hist {
    std::vector<std::vector<float>> prev;   ///< [NCONV-1] columns of `rows` floats
    int filled = 0;                         ///< how many of them are real tokens (the rest are not added at all)

    void init(int rows) {
        prev.assign((size_t) (NCONV - 1), std::vector<float>((size_t) rows, 0.0f));
        filled = 0;
    }
    /// the column `lag` tokens back (lag >= 1); only valid while lag <= filled
    const float* back(int lag) const { return prev[(size_t) (lag - 1)].data(); }
    void push(const float* col, int rows) {
        // rotate by copy, not move: prev[0] is written next, and a moved-from vector has no storage.
        // prev has NCONV-1 slots, so the last shift is from index NCONV-3 into NCONV-2.
        for (int i = NCONV - 3; i >= 0; --i)
            std::copy(prev[(size_t) i].begin(), prev[(size_t) i].begin() + rows, prev[(size_t) i + 1].begin());
        std::copy(col, col + rows, prev[0].begin());
        if (filled < NCONV - 1) ++filled;
    }
};

/// one logical slot's decode state: its KV cache and its four conv histories
struct SlotState {
    bool swa = true;
    int cap = 0;                 ///< ring size (WINDOW) on a local slot; grows with the sequence on a full one
    int n = 0;                   ///< tokens stored (on a ring this keeps counting past cap: it wrapped)
    int n0 = 0;                  ///< a batched prefill records from this position on
    std::vector<float> ck, cv;   ///< [cap][KVROW]
    Hist hk, hv, hp, hm;         ///< K pre-conv, V pre-conv, attn-out pre-conv, MoE pre-conv

    void init(bool sliding) {
        swa = sliding;
        cap = swa ? WINDOW : 0;
        n = 0;
        ck.assign((size_t) cap * KVROW, 0.0f);
        cv.assign((size_t) cap * KVROW, 0.0f);
        hk.init(KVROW);
        hv.init(KVROW);
        hp.init(NE);
        hm.init(NE);
    }

    /// make room for the token at `pos` (a local slot already has it: its ring is exactly the window)
    void reserve(int pos) {
        if (swa || pos < cap) return;
        int want = cap ? cap : 256;
        while (want <= pos) want *= 2;
        ck.resize((size_t) want * KVROW, 0.0f);
        cv.resize((size_t) want * KVROW, 0.0f);
        cap = want;
    }

    int at(int pos) const { return swa ? (pos % WINDOW) : pos; }

    /// the K/V column of `pos`, as the replay stores them (already clipped and V-normalized)
    float* kcol(int pos) { return &ck[(size_t) at(pos) * KVROW]; }
    float* vcol(int pos) { return &cv[(size_t) at(pos) * KVROW]; }

    void clear() {
        std::fill(ck.begin(), ck.end(), 0.0f);
        std::fill(cv.begin(), cv.end(), 0.0f);
        n = 0;
        hk.init(KVROW);
        hv.init(KVROW);
        hp.init(NE);
        hm.init(NE);
    }
};

/// one token of the static short conv, from the current column plus the history (the replay's tap order)
M conv_static_1(const M& X, const M& w, const Hist& h) {
    M Y(X.r, 1);
    for (int i = 0; i < X.r; ++i) {
        float acc = X(i, 0);
        for (int k = 0; k < NCONV; ++k) {
            const int lag = NCONV - 1 - k;                 // k = NCONV-1 is the current token
            if (lag == 0) acc += w(i, k) * X(i, 0);
            else if (lag <= h.filled) acc += w(i, k) * h.back(lag)[i];
        }
        Y(i, 0) = acc / std::sqrt((float) NCONV + 1.0f);
    }
    return Y;
}

/// one token of the full-attention conv: static taps plus the input-dependent ones, same residual
M conv_dynamic_1(const M& P, const M& w, const M& dyn, const Hist& h) {
    M Y(P.r, 1);
    const int per_head = P.r / NKVH;
    for (int i = 0; i < P.r; ++i) {
        float acc = P(i, 0);
        for (int k = 0; k < NCONV; ++k) {
            const int lag = NCONV - 1 - k;
            if (lag == 0) acc += w(i, k) * P(i, 0);
            else if (lag <= h.filled) acc += w(i, k) * h.back(lag)[i];
        }
        const int head = i / per_head;
        for (int lag = 0; lag < NCONV; ++lag) {
            if (lag == 0) acc += dyn(lag + NCONV * head, 0) * P(i, 0);
            else if (lag <= h.filled) acc += dyn(lag + NCONV * head, 0) * h.back(lag)[i];
        }
        Y(i, 0) = acc / std::sqrt(2.0f * NCONV + 1.0f);
    }
    return Y;
}

/// attention for one token over the slot's cache: the replay's softmax, with the virtual zero-logit sink and the
/// double accumulators kept in the same order (j from `lo` up), so the two paths agree bitwise
M attend_cached(const Block& b, const SlotState& st, int pos, const M& Q, const M& R, const M& sink) {
    M attn(NHEADS * HD, 1);
    const int lo = b.swa ? std::max(0, pos - RELEXT + 1) : 0;
    const int n_k = pos - lo + 1;
    std::vector<double> sc((size_t) n_k);
    for (int h = 0; h < NHEADS; ++h) {
        const int kvh = h / (NHEADS / NKVH);
        double mx = 0.0;
        for (int j = lo; j <= pos; ++j) {
            const float* kc = st.swa ? &st.ck[(size_t) (j % WINDOW) * KVROW] : &st.ck[(size_t) j * KVROW];
            double dot = 0.0;
            for (int d = 0; d < HD; ++d) dot += (double) Q(h * HD + d, 0) * (double) kc[kvh * HD + d];
            const int dist = pos - j;
            const int row = (dist >= 0 && dist < RELEXT) ? dist : RELEXT;
            double bias = 0.0;
            for (int r = 0; r < RELLEN; ++r) bias += (double) b.relbias(row, r) * (double) R(h * RELLEN + r, 0);
            sc[(size_t) (j - lo)] = dot / std::sqrt((double) HD) + bias - (double) sink(h, 0);
            mx = std::max(mx, sc[(size_t) (j - lo)]);
        }
        double den = std::exp(-mx);                       // the virtual zero-logit sink
        for (double v : sc) den += std::exp(v - mx);
        for (int d = 0; d < HD; ++d) {
            double acc = 0.0;
            for (int j = lo; j <= pos; ++j) {
                const float* vc = st.swa ? &st.cv[(size_t) (j % WINDOW) * KVROW] : &st.cv[(size_t) j * KVROW];
                acc += std::exp(sc[(size_t) (j - lo)] - mx) * (double) vc[kvh * HD + d];
            }
            attn(h * HD + d, 0) = (float) (acc / den);
        }
    }
    return attn;
}

/// one application of a layer; `il` is the cache slot (weights from layer_phys), `ip` the logical index.
/// `rec` (optional) also records this application's K/V and conv history into a decode slot, which is how a batched
/// prefill leaves the state exactly where the token path would have left it (the dequantized expert slices are then
/// reused across the whole prompt instead of thrown away per token).
M run_layer(Ctx& c, int il, int ip, const M& cur, std::vector<M>& bank, const M* messages, SlotState* rec = nullptr) {
    const int phys = il < NPHYS ? il : CORE0 + (il - NPHYS) % (CORE1 - CORE0);
    const Block& b = c.blocks[(size_t) phys];
    const int nt = cur.c;
    const M inpSA = cur;
    const bool det = g_dump.want(il);
    if (g_dump.live) g_dump.put(TDump::name(il, "l_in"), inpSA);
    c.src.clear_experts();

    M inputs[3] = {cur, cur, cur};
    if (ip > 0) {
        const int nq = b.swa ? 1 : 3;
        const M mixed = mix_states(bank, cur, b.resq, nq);
        for (int j = 0; j < 3; ++j) {
            M part(NE, nt);
            const int row = b.swa ? 0 : j;
            for (int i = 0; i < NE; ++i)
                for (int t = 0; t < nt; ++t) part(i, t) = mixed(row * NE + i, t);
            inputs[j] = std::move(part);
        }
        if (det) {
            // the pre-control inputs of the three attention streams, so a bank or a message defect is separable
            M pre(3 * NE, nt);
            for (int j = 0; j < 3; ++j)
                for (int i = 0; i < NE; ++i)
                    for (int t = 0; t < nt; ++t) pre(j * NE + i, t) = inputs[j](i, t);
            g_dump.put(TDump::name(il, "mix_attn"), pre);
        }
    }
    if (messages) {
        if (det) {
            g_dump.put(TDump::name(il, "messages"), *messages);
            M post(3 * NE, nt);
            for (int j = 0; j < 3; ++j) {
                M msg(NE, nt);
                for (int i = 0; i < NE; ++i)
                    for (int t = 0; t < nt; ++t) msg(i, t) = (*messages)(j * NE + i, t);
                const M ctl = control(inputs[j], msg, b.ctrl_down[j], b.ctrl_gain[j], b.ctrl_forget[j]);
                for (int i = 0; i < NE; ++i)
                    for (int t = 0; t < nt; ++t) post(j * NE + i, t) = ctl(i, t);
            }
            g_dump.put(TDump::name(il, "ctrl_attn"), post);
        }
        static const char* names[4] = {"attn_", "k_", "v_", "mlp_"};
        (void) names;
        for (int j = 0; j < 3; ++j) {
            M msg(NE, nt);
            for (int i = 0; i < NE; ++i)
                for (int t = 0; t < nt; ++t) msg(i, t) = (*messages)(j * NE + i, t);
            inputs[j] = control(inputs[j], msg, b.ctrl_down[j], b.ctrl_gain[j], b.ctrl_forget[j]);
        }
    }

    M xi[3];
    if (b.swa) {
        if (messages) {
            for (int j = 0; j < 3; ++j) xi[j] = rmsnorm(inputs[j], b.attn_norm);
        } else {
            xi[0] = rmsnorm(inputs[0], b.attn_norm);
            xi[1] = xi[0];
            xi[2] = xi[0];
        }
    } else {
        xi[0] = rmsnorm(inputs[0], b.qn);
        xi[1] = rmsnorm(inputs[1], b.kn);
        xi[2] = rmsnorm(inputs[2], b.vn);
    }

    M Q = mul(b.q, xi[0]);
    l2clip_rows(Q, HD, &b.qclip, QKCLIP);
    if (det) g_dump.put(TDump::name(il, "Q"), Q);
    const M Pk = mul(b.k, xi[1]), Pv = mul(b.v, xi[2]);
    M K, V;
    if (b.swa) {
        K = conv_static(Pk, b.kconv);
        V = conv_static(Pv, b.vconv);
    } else {
        const M dk = mul(b.kconvp, xi[1]), dv = mul(b.vconvp, xi[2]);
        K = conv_dynamic(Pk, b.kconv, dk);
        V = conv_dynamic(Pv, b.vconv, dv);
    }
    l2clip_rows(K, HD, nullptr, QKCLIP);
    if (det) g_dump.put(TDump::name(il, "K"), K);
    for (int t = 0; t < nt; ++t)
        for (int h = 0; h < NKVH; ++h) {
            float ss = 0.0f;
            for (int d = 0; d < HD; ++d) ss += V(h * HD + d, t) * V(h * HD + d, t);
            const float inv = 1.0f / std::sqrt(ss / (float) HD + EPS);
            for (int d = 0; d < HD; ++d) V(h * HD + d, t) *= inv;
        }
    if (det) g_dump.put(TDump::name(il, "V"), V);
    M R = mul(b.rel, xi[0]);
    l2clip_rows(R, RELLEN, &b.relclip, RELCLIP);
    // MR-7b: the full-attention layers' log-scaled positions, on Q and R after their clips and on nothing else
    if (!b.swa) {
        for (int t = 0; t < nt; ++t) {
            // `run_layer` is the whole-sequence forward: its column index is the absolute position
            const float tau = tau_at(t, c.tau_floor, c.tau_alpha);
            if (tau != 1.0f) {
                for (int i = 0; i < Q.r; ++i) Q(i, t) *= tau;
                for (int i = 0; i < R.r; ++i) R(i, t) *= tau;
            }
        }
    }
    if (det) g_dump.put(TDump::name(il, "R"), R);

    const M sink = mul(b.sink, xi[0]);
    M attn(NHEADS * HD, nt);
    for (int t = 0; t < nt; ++t)
        for (int h = 0; h < NHEADS; ++h) {
            const int kvh = h / (NHEADS / NKVH);
            const int lo = b.swa ? std::max(0, t - RELEXT + 1) : 0;
            const int n_k = t - lo + 1;
            std::vector<double> sc((size_t) n_k);
            double mx = 0.0;
            for (int j = lo; j <= t; ++j) {
                double dot = 0.0;
                for (int d = 0; d < HD; ++d) dot += (double) Q(h * HD + d, t) * (double) K(kvh * HD + d, j);
                const int dist = t - j;
                const int row = (dist >= 0 && dist < RELEXT) ? dist : RELEXT;
                double bias = 0.0;
                for (int r = 0; r < RELLEN; ++r) bias += (double) b.relbias(row, r) * (double) R(h * RELLEN + r, t);
                sc[(size_t) (j - lo)] = dot / std::sqrt((double) HD) + bias - (double) sink(h, t);
                mx = std::max(mx, sc[(size_t) (j - lo)]);
            }
            double den = std::exp(-mx);                       // the virtual zero-logit sink
            for (double v : sc) den += std::exp(v - mx);
            for (int d = 0; d < HD; ++d) {
                double acc = 0.0;
                for (int j = lo; j <= t; ++j)
                    acc += std::exp(sc[(size_t) (j - lo)] - mx) * (double) V(kvh * HD + d, j);
                attn(h * HD + d, t) = (float) (acc / den);
            }
        }

    const M ag = mul(b.gate, xi[0]);
    for (int i = 0; i < attn.r; ++i)
        for (int t = 0; t < nt; ++t) attn(i, t) *= sig_(ag(i, t));
    if (det) g_dump.put(TDump::name(il, "attn"), attn);
    const M wo = mul(b.out, attn);
    M post = conv_static(wo, b.postconv);
    if (det) g_dump.put(TDump::name(il, "attn_post"), post);
    const bool group_start = (ip % 6 == 0);
    if (group_start) {
        bank.push_back(inpSA);                               // the bank records each block-start stream
    } else {
        for (int i = 0; i < NE; ++i)
            for (int t = 0; t < nt; ++t) post(i, t) += inpSA(i, t);
    }
    const M ffn_inp = post;

    M cur2 = mix_states(bank, ffn_inp, b.ffnresq, 1);
    if (messages) {
        M msg(NE, nt);
        for (int i = 0; i < NE; ++i)
            for (int t = 0; t < nt; ++t) msg(i, t) = (*messages)(3 * NE + i, t);
        cur2 = control(cur2, msg, b.ctrl_down[3], b.ctrl_gain[3], b.ctrl_forget[3]);
    }
    cur2 = rmsnorm(cur2, b.ffnnorm);

    const std::string p = "blk." + std::to_string(phys) + ".";
    const M logits = mul(b.router, cur2);
    if (det) g_dump.put(TDump::name(il, "router"), logits);
    const std::vector<float>& bias = c.src.V(p + "exp_probs_b.bias");
    const bool has_gu_s = c.src.has(p + "ffn_gate_up_exps.scale");
    const bool has_dn_s = c.src.has(p + "ffn_down_exps.scale");
    const M* gu_s = has_gu_s ? &c.src.W(p + "ffn_gate_up_exps.scale") : nullptr;
    const M* dn_s = has_dn_s ? &c.src.W(p + "ffn_down_exps.scale") : nullptr;

    M moe(NE, nt);
    std::vector<int> order((size_t) NEXP);
    std::vector<int> d_ids;                     // MR-0b: the chosen experts and their weights, [TOPK][nt]
    std::vector<float> d_w;
    if (det) { d_ids.assign((size_t) TOPK * nt, 0); d_w.assign((size_t) TOPK * nt, 0.0f); }
    for (int t = 0; t < nt; ++t) {
        std::vector<float> pr((size_t) NEXP), pb((size_t) NEXP);
        for (int e = 0; e < NEXP; ++e) {
            pr[(size_t) e] = sig_(logits(e, t));
            pb[(size_t) e] = pr[(size_t) e] + bias[(size_t) e];
        }
        for (int e = 0; e < NEXP; ++e) order[(size_t) e] = e;
        std::partial_sort(order.begin(), order.begin() + TOPK, order.end(),
                          [&](int x, int y) { return pb[(size_t) x] > pb[(size_t) y]; });
        float sum = 0.0f;
        for (int r = 0; r < TOPK; ++r) sum += pr[(size_t) order[(size_t) r]];
        const float denom = std::max(sum, 1e-20f);

        std::vector<double> acc((size_t) NE, 0.0);
        for (int r = 0; r < TOPK; ++r) {
            const int e = order[(size_t) r];
            const float w = pr[(size_t) e] / denom * WSCALE;
            if (det) { d_ids[(size_t) r * nt + t] = e; d_w[(size_t) r * nt + t] = w; }
            const M& gu = c.src.E(p + "ffn_gate_up_exps.weight", e);
            std::vector<float> g((size_t) gu.r, 0.0f);
            for (int o = 0; o < gu.r; ++o) {
                double d2 = 0.0;
                const float* row = &gu.a[(size_t) o * gu.c];
                for (int k = 0; k < gu.c; ++k) d2 += (double) row[k] * (double) cur2(k, t);
                g[(size_t) o] = (float) d2;
            }
            if (gu_s) for (int o = 0; o < gu.r; ++o) g[(size_t) o] *= (*gu_s)(0, e);
            std::vector<float> act((size_t) NFF);
            for (int o = 0; o < NFF; ++o) {
                const float gv = g[(size_t) o], uv = g[(size_t) (NFF + o)];
                act[(size_t) o] = SITU_BETA * std::tanh(gv / SITU_BETA) * sig_(gv)
                                * (SITU_LB * std::tanh(uv / SITU_LB));
            }
            const M& dn = c.src.E(p + "ffn_down_exps.weight", e);
            for (int o = 0; o < dn.r; ++o) {
                double d2 = 0.0;
                const float* row = &dn.a[(size_t) o * dn.c];
                for (int k = 0; k < dn.c; ++k) d2 += (double) row[k] * (double) act[(size_t) k];
                float v = (float) d2;
                if (dn_s) v *= (*dn_s)(0, e);
                acc[(size_t) o] += (double) v * (double) w;
            }
        }
        for (int i = 0; i < NE; ++i) moe(i, t) = (float) acc[(size_t) i];
    }

    if (det) {
        g_dump.puti(TDump::name(il, "topk"), TOPK, nt, d_ids.data());
        g_dump.putf(TDump::name(il, "weights"), TOPK, nt, d_w.data());
        g_dump.put(TDump::name(il, "moe"), moe);
        g_dump.put(TDump::name(il, "ffn_inp"), ffn_inp);
    }
    const M ffn_out = conv_static(moe, b.ffnpostconv);
    if (det) g_dump.put(TDump::name(il, "ffn_out"), ffn_out);
    M res(NE, nt);
    for (int i = 0; i < NE; ++i)
        for (int t = 0; t < nt; ++t) res(i, t) = ffn_inp(i, t) + ffn_out(i, t);
    if (g_dump.live) g_dump.put(TDump::name(il, "l_out"), res);
    if (rec) {
        // the same state the token path stores, for the whole prompt at once: each position's K/V into the ring (or
        // the growable full-attention cache), and the four conv histories left holding the last NCONV-1 columns
        const int nt = res.c;
        rec->reserve((int) rec->n0 + nt - 1);
        std::vector<float> col((size_t) std::max(KVROW, NE));
        for (int t = 0; t < nt; ++t) {
            const int pos = (int) rec->n0 + t;
            for (int i = 0; i < KVROW; ++i) col[(size_t) i] = K(i, t);
            std::memcpy(rec->kcol(pos), col.data(), sizeof(float) * (size_t) KVROW);
            for (int i = 0; i < KVROW; ++i) col[(size_t) i] = V(i, t);
            std::memcpy(rec->vcol(pos), col.data(), sizeof(float) * (size_t) KVROW);
        }
        rec->n = (int) rec->n0 + nt;
        // the histories must end as if the last NCONV-1 tokens had been pushed through the token path
        auto keep = [&](Hist& h, const M& src, int rows) {
            const int n = std::min(NCONV - 1, nt);
            for (int t = nt - n; t < nt; ++t) {
                for (int i = 0; i < rows; ++i) col[(size_t) i] = src(i, t);
                h.push(col.data(), rows);
            }
        };
        keep(rec->hk, Pk, KVROW);
        keep(rec->hv, Pv, KVROW);
        keep(rec->hp, wo, NE);
        keep(rec->hm, moe, NE);
    }
    return res;
}

/// One token of one application, with state.  This is `run_layer` column by column: the same order of operations, the
/// same double accumulators, the same tap order, so the result is bitwise the replay's.  `pos` is the token's absolute
/// position (the replay's column index); `st` is this slot's cache and conv history.  The depth bank is appended
/// here exactly where the replay appends it (`ip % 6 == 0`).
M run_layer_1(Ctx& c, int il, int ip, int pos, const M& cur, std::vector<M>& bank, const M* messages,
              SlotState& st) {
    const int phys = il < NPHYS ? il : CORE0 + (il - NPHYS) % (CORE1 - CORE0);
    const Block& b = c.blocks[(size_t) phys];
    const M inpSA = cur;
    const bool det = g_dump.want(il);
    if (g_dump.live) g_dump.put(TDump::name(il, "l_in"), inpSA);
    c.src.clear_experts();

    M inputs[3] = {cur, cur, cur};
    if (ip > 0) {
        const int nq = b.swa ? 1 : 3;
        const M mixed = mix_states(bank, cur, b.resq, nq);
        for (int j = 0; j < 3; ++j) {
            M part(NE, 1);
            const int row = b.swa ? 0 : j;
            for (int i = 0; i < NE; ++i) part(i, 0) = mixed(row * NE + i, 0);
            inputs[j] = std::move(part);
        }
        if (det) {
            M pre(3 * NE, 1);
            for (int j = 0; j < 3; ++j)
                for (int i = 0; i < NE; ++i) pre(j * NE + i, 0) = inputs[j](i, 0);
            g_dump.put(TDump::name(il, "mix_attn"), pre);
        }
    }
    if (messages) {
        if (det) {
            g_dump.put(TDump::name(il, "messages"), *messages);
            M post(3 * NE, 1);
            for (int j = 0; j < 3; ++j) {
                M msg(NE, 1);
                for (int i = 0; i < NE; ++i) msg(i, 0) = (*messages)(j * NE + i, 0);
                const M ctl = control(inputs[j], msg, b.ctrl_down[j], b.ctrl_gain[j], b.ctrl_forget[j]);
                for (int i = 0; i < NE; ++i) post(j * NE + i, 0) = ctl(i, 0);
            }
            g_dump.put(TDump::name(il, "ctrl_attn"), post);
        }
        for (int j = 0; j < 3; ++j) {
            M msg(NE, 1);
            for (int i = 0; i < NE; ++i) msg(i, 0) = (*messages)(j * NE + i, 0);
            inputs[j] = control(inputs[j], msg, b.ctrl_down[j], b.ctrl_gain[j], b.ctrl_forget[j]);
        }
    }

    M xi[3];
    if (b.swa) {
        if (messages) {
            for (int j = 0; j < 3; ++j) xi[j] = rmsnorm(inputs[j], b.attn_norm);
        } else {
            xi[0] = rmsnorm(inputs[0], b.attn_norm);
            xi[1] = xi[0];
            xi[2] = xi[0];
        }
    } else {
        xi[0] = rmsnorm(inputs[0], b.qn);
        xi[1] = rmsnorm(inputs[1], b.kn);
        xi[2] = rmsnorm(inputs[2], b.vn);
    }

    M Q = mul(b.q, xi[0]);
    l2clip_rows(Q, HD, &b.qclip, QKCLIP);
    if (det) g_dump.put(TDump::name(il, "Q"), Q);
    const M Pk = mul(b.k, xi[1]), Pv = mul(b.v, xi[2]);
    M K, V;
    if (b.swa) {
        K = conv_static_1(Pk, b.kconv, st.hk);
        V = conv_static_1(Pv, b.vconv, st.hv);
    } else {
        const M dk = mul(b.kconvp, xi[1]), dv = mul(b.vconvp, xi[2]);
        K = conv_dynamic_1(Pk, b.kconv, dk, st.hk);
        V = conv_dynamic_1(Pv, b.vconv, dv, st.hv);
    }
    l2clip_rows(K, HD, nullptr, QKCLIP);
    if (det) g_dump.put(TDump::name(il, "K"), K);
    for (int h = 0; h < NKVH; ++h) {
        float ss = 0.0f;
        for (int d = 0; d < HD; ++d) ss += V(h * HD + d, 0) * V(h * HD + d, 0);
        const float inv = 1.0f / std::sqrt(ss / (float) HD + EPS);
        for (int d = 0; d < HD; ++d) V(h * HD + d, 0) *= inv;
    }
    if (det) g_dump.put(TDump::name(il, "V"), V);
    M R = mul(b.rel, xi[0]);
    l2clip_rows(R, RELLEN, &b.relclip, RELCLIP);
    // MR-7b: the full-attention layers' log-scaled positions (1 below the floor, so a short prompt is unchanged)
    if (!b.swa) {
        const float tau = tau_at(pos, c.tau_floor, c.tau_alpha);
        if (tau != 1.0f) {
            for (int i = 0; i < Q.r; ++i) Q(i, 0) *= tau;
            for (int i = 0; i < R.r; ++i) R(i, 0) *= tau;
        }
    }
    if (det) g_dump.put(TDump::name(il, "R"), R);

    // this token's K/V into the slot's cache, at the position it belongs to (a local slot's ring overwrites the
    // token 1,024 positions back, which is exactly the one that leaves the window)
    st.reserve(pos);
    std::memcpy(st.kcol(pos), K.a.data(), sizeof(float) * (size_t) KVROW);
    std::memcpy(st.vcol(pos), V.a.data(), sizeof(float) * (size_t) KVROW);
    st.n = std::max(st.n, pos + 1);

    const M sink = mul(b.sink, xi[0]);
    M attn = attend_cached(b, st, pos, Q, R, sink);

    const M ag = mul(b.gate, xi[0]);
    for (int i = 0; i < attn.r; ++i) attn(i, 0) *= sig_(ag(i, 0));
    if (det) g_dump.put(TDump::name(il, "attn"), attn);
    const M wo = mul(b.out, attn);
    M post = conv_static_1(wo, b.postconv, st.hp);
    if (det) g_dump.put(TDump::name(il, "attn_post"), post);
    const bool group_start = (ip % 6 == 0);
    if (group_start) {
        bank.push_back(inpSA);
    } else {
        for (int i = 0; i < NE; ++i) post(i, 0) += inpSA(i, 0);
    }
    const M ffn_inp = post;

    M cur2 = mix_states(bank, ffn_inp, b.ffnresq, 1);
    if (messages) {
        M msg(NE, 1);
        for (int i = 0; i < NE; ++i) msg(i, 0) = (*messages)(3 * NE + i, 0);
        cur2 = control(cur2, msg, b.ctrl_down[3], b.ctrl_gain[3], b.ctrl_forget[3]);
    }
    cur2 = rmsnorm(cur2, b.ffnnorm);

    const std::string p = "blk." + std::to_string(phys) + ".";
    const M logits = mul(b.router, cur2);
    if (det) g_dump.put(TDump::name(il, "router"), logits);
    const std::vector<float>& bias = c.src.V(p + "exp_probs_b.bias");
    const bool has_gu_s = c.src.has(p + "ffn_gate_up_exps.scale");
    const bool has_dn_s = c.src.has(p + "ffn_down_exps.scale");
    const M* gu_s = has_gu_s ? &c.src.W(p + "ffn_gate_up_exps.scale") : nullptr;
    const M* dn_s = has_dn_s ? &c.src.W(p + "ffn_down_exps.scale") : nullptr;

    M moe(NE, 1);
    std::vector<int> order((size_t) NEXP);
    std::vector<int> d_ids;
    std::vector<float> d_w;
    if (det) { d_ids.assign((size_t) TOPK, 0); d_w.assign((size_t) TOPK, 0.0f); }
    {
        std::vector<float> pr((size_t) NEXP), pb((size_t) NEXP);
        for (int e = 0; e < NEXP; ++e) {
            pr[(size_t) e] = sig_(logits(e, 0));
            pb[(size_t) e] = pr[(size_t) e] + bias[(size_t) e];
        }
        for (int e = 0; e < NEXP; ++e) order[(size_t) e] = e;
        std::partial_sort(order.begin(), order.begin() + TOPK, order.end(),
                          [&](int x, int y) { return pb[(size_t) x] > pb[(size_t) y]; });
        float sum = 0.0f;
        for (int r = 0; r < TOPK; ++r) sum += pr[(size_t) order[(size_t) r]];
        const float denom = std::max(sum, 1e-20f);

        std::vector<double> acc((size_t) NE, 0.0);
        for (int r = 0; r < TOPK; ++r) {
            const int e = order[(size_t) r];
            const float w = pr[(size_t) e] / denom * WSCALE;
            if (det) { d_ids[(size_t) r] = e; d_w[(size_t) r] = w; }
            const M& gu = c.src.E(p + "ffn_gate_up_exps.weight", e);
            std::vector<float> g((size_t) gu.r, 0.0f);
            for (int o = 0; o < gu.r; ++o) {
                double d2 = 0.0;
                const float* row = &gu.a[(size_t) o * gu.c];
                for (int k = 0; k < gu.c; ++k) d2 += (double) row[k] * (double) cur2(k, 0);
                g[(size_t) o] = (float) d2;
            }
            if (gu_s) for (int o = 0; o < gu.r; ++o) g[(size_t) o] *= (*gu_s)(0, e);
            std::vector<float> act((size_t) NFF);
            for (int o = 0; o < NFF; ++o) {
                const float gv = g[(size_t) o], uv = g[(size_t) (NFF + o)];
                act[(size_t) o] = SITU_BETA * std::tanh(gv / SITU_BETA) * sig_(gv)
                                * (SITU_LB * std::tanh(uv / SITU_LB));
            }
            const M& dn = c.src.E(p + "ffn_down_exps.weight", e);
            for (int o = 0; o < dn.r; ++o) {
                double d2 = 0.0;
                const float* row = &dn.a[(size_t) o * dn.c];
                for (int k = 0; k < dn.c; ++k) d2 += (double) row[k] * (double) act[(size_t) k];
                float v = (float) d2;
                if (dn_s) v *= (*dn_s)(0, e);
                acc[(size_t) o] += (double) v * (double) w;
            }
        }
        for (int i = 0; i < NE; ++i) moe(i, 0) = (float) acc[(size_t) i];
    }

    if (det) {
        g_dump.puti(TDump::name(il, "topk"), TOPK, 1, d_ids.data());
        g_dump.putf(TDump::name(il, "weights"), TOPK, 1, d_w.data());
        g_dump.put(TDump::name(il, "moe"), moe);
        g_dump.put(TDump::name(il, "ffn_inp"), ffn_inp);
    }
    const M ffn_out = conv_static_1(moe, b.ffnpostconv, st.hm);
    if (det) g_dump.put(TDump::name(il, "ffn_out"), ffn_out);
    M res(NE, 1);
    for (int i = 0; i < NE; ++i) res(i, 0) = ffn_inp(i, 0) + ffn_out(i, 0);
    if (g_dump.live) g_dump.put(TDump::name(il, "l_out"), res);

    // push the four histories after the layer has consumed them: the replay's convs read x[t-k] of these same
    // columns, so the next token sees exactly what it would have seen in a whole-sequence forward
    st.hk.push(Pk.a.data(), KVROW);
    st.hv.push(Pv.a.data(), KVROW);
    st.hp.push(wo.a.data(), NE);
    st.hm.push(moe.a.data(), NE);
    return res;
}

void head_rows(Ctx& c, const M& normed, int cols, std::vector<float>& out);   // defined below

/// A session's whole decode state: the 48 slot states, plus the previous pass's output (the `bank_out` the next pass
/// mixes its messages against).  Nothing else survives a token: the depth banks and the cross-pass messages are built
/// from the current token's own streams, which is what makes this the whole state.
struct State {
    SlotState slots[NLOG];
    M pass_out;                    ///< the last pass's final stream (empty before the first pass of a sequence)
    int64_t pos = 0;               ///< tokens in this state

    void init() {
        for (int il = 0; il < NLOG; ++il) {
            const int phys = il < NPHYS ? il : CORE0 + (il - NPHYS) % (CORE1 - CORE0);
            slots[(size_t) il].init(!(phys == 5 || phys == 11 || phys == 17 || phys == 23));
        }
        pos = 0;
        reset_seq();
    }

    /// what a fresh sequence clears: the caches, the conv histories, the pass output.  The weights stay.
    void reset_seq() {
        for (auto& s : slots) s.clear();
        pass_out = M();
        pos = 0;
    }
};

/// One token through the whole model with state: the replay's order (prelude, three loop passes, post-loop blocks,
/// output mix, norm, head), one column at a time.  Appends to `st`.  Returns the softcapped logit row.
void forward_one_token(Ctx& c, State& st, int tok, std::vector<float>& logits) {
    const int pos = (int) st.pos;
    g_dump.open_env();
    if (pos == 0) {
        std::vector<int> ids{(int) tok};
        g_dump.begin(ids, 0);
    }

    M cur(NE, 1);
    std::vector<float> row((size_t) NE);
    c.src.emb_row(c.path_emb, tok, row.data());
    for (int i = 0; i < NE; ++i) cur(i, 0) = row[(size_t) i];
    if (g_dump.live) g_dump.put("emb", cur);
    cur = rmsnorm(cur, c.tok_norm);
    if (g_dump.live) g_dump.put("tok_norm", cur);

    std::vector<M> bank;
    for (int il = 0; il < CORE0; ++il) {
        cur = run_layer_1(c, il, il, pos, cur, bank, nullptr, st.slots[(size_t) il]);
    }

    const M prelude = cur;
    // the prelude's bank is what every later pass resets to: the streams pushed at ip 0 and ip 6 (slot 0 is the
    // token-norm push at ip 0; ip 6 and ip 12 are the two after it).  run_layer pushes at ip % 6 == 0.
    const std::vector<M> prelude_bank = bank;

    for (int pass = 0; pass < NPASS; ++pass) {
        std::vector<M> bank_prev;
        M bank_out;
        if (pass > 0) {
            bank_prev.assign(bank.begin() + (ptrdiff_t) prelude_bank.size() + 1, bank.end());
            bank_out = st.pass_out;
            cur = prelude;
            bank = prelude_bank;
        }
        for (int ip = CORE0; ip < CORE1; ++ip) {
            const int il = pass == 0 ? ip : NPHYS + (pass - 1) * (CORE1 - CORE0) + (ip - CORE0);
            M messages;
            const M* msg = nullptr;
            if (pass > 0) {
                // bank_prev is the earlier pass's blocks after the first core block (`l_in 6`, `l_in 12`), exactly what
                // the replay's `bank_prev.assign(bank.begin() + prelude_bank.size() + 1, bank.end())` captures
                messages = mix_states(bank_prev, bank_out, c.msg_query(ip), 4);
                msg = &messages;
            }
            cur = run_layer_1(c, il, ip, pos, cur, bank, msg, st.slots[(size_t) il]);
        }
        // the next pass mixes its messages against this pass's final stream (`bank_out` in the replay)
        st.pass_out = cur;
    }

    // the post-loop blocks run on the bank the loop left (the replay's order), then the output mix reads it
    for (int il = CORE1; il < NPHYS; ++il) cur = run_layer_1(c, il, il, pos, cur, bank, nullptr, st.slots[(size_t) il]);

    const M mixed = mix_states(bank, cur, c.out_res_q, 1);
    if (g_dump.live) g_dump.put("out_mixed", mixed);
    const M normed = rmsnorm(mixed, c.out_norm);
    if (g_dump.live) g_dump.put("out_normed", normed);
    head_rows(c, normed, 1, logits);
    if (g_dump.live) {
        std::vector<float> tr((size_t) N_VOCAB_UNPADDED, 0.0f);
        for (int o = 0; o < N_VOCAB_UNPADDED; ++o) tr[(size_t) o] = logits[(size_t) o];
        g_dump.putf("logits", N_VOCAB_UNPADDED, 1, tr.data());
        g_dump.end();
    }
    ++st.pos;
}

/// Batched prefill with state recording: `forward_ctx`'s loop, plus each application leaving its K/V and conv
/// history in `st`.  The prompt then costs the replay's price (the expert slices are dequantized once per layer for
/// the whole chunk) and the session can go on token by token.
void forward_prompt(Ctx& c, State& st, const std::vector<int>& ids, std::vector<float>& logits) {
    const int nt = (int) ids.size();
    const int base = (int) st.pos;
    g_dump.open_env();
    g_dump.begin(ids, 0);

    M cur(NE, nt);
    std::vector<float> row((size_t) NE);
    for (int t = 0; t < nt; ++t) {
        c.src.emb_row(c.path_emb, ids[(size_t) t], row.data());
        for (int i = 0; i < NE; ++i) cur(i, t) = row[(size_t) i];
    }
    cur = rmsnorm(cur, c.tok_norm);

    // every slot records starting at this prompt's first position
    for (auto& s : st.slots) s.n0 = base;

    std::vector<M> bank;
    for (int il = 0; il < CORE0; ++il)
        cur = run_layer(c, il, il, cur, bank, nullptr, &st.slots[(size_t) il]);

    const M prelude = cur;
    const std::vector<M> prelude_bank = bank;
    M bank_out;
    std::vector<M> bank_prev;
    for (int pass = 0; pass < NPASS; ++pass) {
        if (pass > 0) {
            bank_prev.assign(bank.begin() + (ptrdiff_t) prelude_bank.size() + 1, bank.end());
            bank_out = cur;
            cur = prelude;
            bank = prelude_bank;
        }
        for (int ip = CORE0; ip < CORE1; ++ip) {
            const int il = pass == 0 ? ip : NPHYS + (pass - 1) * (CORE1 - CORE0) + (ip - CORE0);
            M messages;
            const M* msg = nullptr;
            if (pass > 0) {
                messages = mix_states(bank_prev, bank_out, c.msg_query(ip), 4);
                msg = &messages;
            }
            cur = run_layer(c, il, ip, cur, bank, msg, &st.slots[(size_t) il]);
        }
    }
    for (int il = CORE1; il < NPHYS; ++il)
        cur = run_layer(c, il, il, cur, bank, nullptr, &st.slots[(size_t) il]);

    const M mixed = mix_states(bank, cur, c.out_res_q, 1);
    const M normed = rmsnorm(mixed, c.out_norm);
    head_rows(c, normed, 1, logits);
    st.pos = base + nt;
    g_dump.end();
}

/// the output head over the last `cols` columns of `normed`, ascending column order, softcapped: appends
/// cols*N_VOCAB_UNPADDED floats to `out`.  One column is what a decode row is; the replay's whole-column dump
/// (MR-6's oracle) asks for more, and column j is the last row of a forward over the first j+1 tokens.
void head_rows(Ctx& c, const M& normed, int cols, std::vector<float>& out) {
    const int nt = normed.c;
    cols = std::max(1, std::min(cols, nt));
    std::vector<float> col((size_t) NE);
    out.resize((size_t) cols * N_VOCAB_UNPADDED);
    for (int j = nt - cols; j < nt; ++j) {
        for (int i = 0; i < NE; ++i) col[(size_t) i] = normed(i, j);
        float* row = &out[(size_t) (j - (nt - cols)) * N_VOCAB_UNPADDED];
        for (int o = 0; o < N_VOCAB_UNPADDED; ++o) {
            const float x = c.src.row_dot(c.path_head, o, col.data());
            row[o] = SOFTCAP * std::tanh(x / SOFTCAP);
        }
    }
}

/// the whole model for one prompt: prelude 0..5, core pass 0 (6..17), passes 1-2 (slots 24..47), then blocks 18..23,
/// then the output mix, the norm, the head and the softcap.  The whole-sequence replay of a prompt is the permanent
/// correctness reference.  `logit_cols` = 1 is the decode row; the MR-6 oracle dumps more columns of a longer
/// forward, because column j of it is the last row of a forward over the first j+1 tokens (the forward is causal).
std::vector<float> forward_ctx(Ctx& c, const std::vector<int>& ids, int logit_cols = 1) {
    const int nt = (int) ids.size();
    g_dump.open_env();                                   // MR-0b: a no-op unless the dump switch is set
    g_dump.begin(ids, 0);

    M cur(NE, nt);
    std::vector<float> row((size_t) NE);
    for (int t = 0; t < nt; ++t) {
        c.src.emb_row(c.path_emb, ids[(size_t) t], row.data());
        for (int i = 0; i < NE; ++i) cur(i, t) = row[(size_t) i];
    }
    if (g_dump.live) g_dump.put("emb", cur);
    cur = rmsnorm(cur, c.tok_norm);
    if (g_dump.live) g_dump.put("tok_norm", cur);

    std::vector<M> bank;
    for (int il = 0; il < CORE0; ++il) cur = run_layer(c, il, il, cur, bank, nullptr);

    const M prelude = cur;
    const std::vector<M> prelude_bank = bank;
    M bank_out;
    std::vector<M> bank_prev;
    for (int pass = 0; pass < NPASS; ++pass) {
        if (pass > 0) {
            bank_prev.assign(bank.begin() + (ptrdiff_t) prelude_bank.size() + 1, bank.end());
            bank_out = cur;
            cur = prelude;
            bank = prelude_bank;
        }
        for (int ip = CORE0; ip < CORE1; ++ip) {
            const int il = pass == 0 ? ip : NPHYS + (pass - 1) * (CORE1 - CORE0) + (ip - CORE0);
            M messages;
            const M* msg = nullptr;
            if (pass > 0) {
                messages = mix_states(bank_prev, bank_out, c.msg_query(ip), 4);
                msg = &messages;
            }
            cur = run_layer(c, il, ip, cur, bank, msg);
        }
    }
    for (int il = CORE1; il < NPHYS; ++il) cur = run_layer(c, il, il, cur, bank, nullptr);

    const M mixed = mix_states(bank, cur, c.out_res_q, 1);
    if (g_dump.live) g_dump.put("out_mixed", mixed);
    const M normed = rmsnorm(mixed, c.out_norm);
    if (g_dump.live) g_dump.put("out_normed", normed);

    std::vector<float> logits;
    head_rows(c, normed, logit_cols, logits);
    if (g_dump.live) {
        // one row per vocabulary entry, one column per token: the same layout as every other tensor here
        std::vector<float> tr((size_t) logit_cols * N_VOCAB_UNPADDED);
        for (int j = 0; j < logit_cols; ++j)
            for (int o = 0; o < N_VOCAB_UNPADDED; ++o) tr[(size_t) o * logit_cols + j] = logits[(size_t) j * N_VOCAB_UNPADDED + o];
        g_dump.putf("logits", N_VOCAB_UNPADDED, logit_cols, tr.data());
        g_dump.end();
    }
    return logits;
}

std::vector<float> forward(const slender::GgufModel& gm, const std::vector<int>& ids) {
    Ctx c(gm);
    c.load();
    return forward_ctx(c, ids);
}

// ---- the dump's shared entry points (ink2_dump.hpp): the host forward calls these, and so does the device one ------
// `dump_enabled` answers "may the dump still be written": the switch is set and this forward has not been flushed.
// The device path runs a prompt one token at a time, so the flag has to stay up for every token of the prompt; the
// host path writes each tensor whole and flushes at once.
bool dump_enabled() {
    g_dump.open_env();
    return g_dump.on && !g_dump.done;
}

bool dump_wants(int il) { return g_dump.want(il); }

void dump_begin(int64_t base, const std::vector<int>& ids) {
    g_dump.open_env();
    if (!g_dump.on || g_dump.done) return;
    g_dump.begin(ids, base);
}

void dump_end() { g_dump.end(); }

void dump_put(const char* name, int rows, int cols, const float* host) { g_dump.putf(name, rows, cols, host); }

void dump_puti(const char* name, int rows, int cols, const int32_t* host) {
    g_dump.puti(name, rows, cols, (const int*) host);
}

// ---- the column-accumulating form, for the device forward's token-by-token prefill -------------------------------
//
// The device path produces one token at a time, so each tensor arrives one column per call.  These buffer every
// column (keyed by name) and `dump_flush` writes each tensor once with all `nt` columns, which is the layout the
// comparator and the NumPy reference use.  Floats and int32 live in separate maps so a name can be either.
namespace {
struct ColBuf {
    int rows = 0, cols = 0;
    std::vector<float> f;
    std::vector<int32_t> i;
    bool is_int = false;
};
std::map<std::string, ColBuf>& dump_cols() {
    static std::map<std::string, ColBuf> m;
    return m;
}
}  // namespace

/// `row0`: where this slice starts in the tensor's row axis (a block-stacked tensor writes one block a call).  `total`
/// is the tensor's full row count - 0 for a plain tensor (`rows`), the stacked height for a block-stacked one.
void dump_put_col_at(const char* name, int rows, int row0, int col, const float* host) {
    if (!g_dump.on || g_dump.done || rows <= 0 || col < 0 || col >= g_dump.nt) return;
    ColBuf& b = dump_cols()[name];
    const int want = row0 + rows;
    if (b.rows < want) {
        // grow to hold this block: the buffer is the whole tensor, `cols` columns of it
        const int old = b.rows;
        b.f.resize((size_t) want * (size_t) g_dump.nt, 0.0f);
        b.rows = want;
        (void) old;
    }
    b.cols = g_dump.nt;
    for (int i = 0; i < rows; ++i) b.f[(size_t) (row0 + i) * (size_t) b.cols + (size_t) col] = host[i];
}

void dump_put_col(const char* name, int rows, int col, const float* host) {
    dump_put_col_at(name, rows, 0, col, host);
}

void dump_puti_col(const char* name, int rows, int col, const int32_t* host) {
    if (!g_dump.on || g_dump.done || rows <= 0 || col < 0 || col >= g_dump.nt) return;
    ColBuf& b = dump_cols()[name];
    if (b.rows == 0) {
        b.rows = rows;
        b.cols = g_dump.nt;
        b.i.assign((size_t) rows * (size_t) b.cols, 0);
        b.is_int = true;
    }
    if (b.rows != rows || !b.is_int) return;
    for (int i = 0; i < rows; ++i) b.i[(size_t) i * (size_t) b.cols + (size_t) col] = host[i];
}

void dump_flush() {
    if (!g_dump.on) return;
    for (auto& kv : dump_cols()) {
        if (kv.second.is_int)
            g_dump.puti(kv.first.c_str(), kv.second.rows, kv.second.cols, kv.second.i.data());
        else
            g_dump.putf(kv.first.c_str(), kv.second.rows, kv.second.cols, kv.second.f.data());
    }
    dump_cols().clear();
}

void dump_bin(const std::string& path, const std::vector<float>& v) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        std::fprintf(stderr, "ink2: cannot open %s for writing (%s)\n", path.c_str(), std::strerror(errno));
        return;
    }
    const size_t n = std::fwrite(v.data(), sizeof(float), v.size(), f);
    std::fclose(f);
    std::fprintf(stderr, "ink2: wrote %zu of %zu floats to %s\n", n, v.size(), path.c_str());
}

/// reads `SLENDER_INK2_IDS` (comma separated token ids) and runs the forward; `SLENDER_INK2_DUMP` writes the
/// logits as f32, `SLENDER_INK2_STEPS` also generates that many greedy tokens by re-running the sequence
int run_from_env(const slender::GgufModel& gm) {
    const char* ids_s = std::getenv("SLENDER_INK2_IDS");
    if (!ids_s || !*ids_s) return 0;
    std::vector<int> ids;
    for (const char* p = ids_s; *p;) {
        char* end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end == p) break;
        ids.push_back((int) v);
        p = (*end == ',') ? end + 1 : end;
    }
    if (ids.empty()) return 0;
    // MR-6's oracle: one whole-sequence forward over the given ids, every column dumped ([vocab][tokens], column j is
    // the logits after consuming tokens 0..j - the forward is causal).  A gate over a 16-step decode then costs one
    // forward instead of one per step, and each column is exactly what a re-forward of that prefix would produce.
    if (const char* cols = std::getenv("SLENDER_INK2_COLS")) {
        Ctx c(gm);
        c.load();
        const std::vector<float> all = forward_ctx(c, ids, (int) ids.size());
        FILE* f = std::fopen(cols, "wb");
        if (!f) { std::fprintf(stderr, "ink2: cannot write %s\n", cols); return 1; }
        const size_t n = std::fwrite(all.data(), sizeof(float), all.size(), f);
        std::fclose(f);
        std::fprintf(stderr, "ink2: %d tokens, %zu of %zu floats written to %s\n", (int) ids.size(), n, all.size(),
                     cols);
        return 0;
    }
    if (const char* d = std::getenv("SLENDER_INK2_DUMP")) {
        const std::vector<float> lg = forward(gm, ids);
        dump_bin(d, lg);
        int best = 0;
        for (int i = 1; i < (int) lg.size(); ++i) if (lg[(size_t) i] > lg[(size_t) best]) best = i;
        std::fprintf(stderr, "ink2: %d tokens, argmax %d, written to %s\n", (int) ids.size(), best, d);
        return 0;
    }
    const char* steps_env = std::getenv("SLENDER_INK2_STEPS");
    const int steps = steps_env ? std::atoi(steps_env) : 0;
    Ctx c(gm);
    c.load();                                            // once, so each decode step does not reload the model
    std::printf("ink2: prompt %d tokens", (int) ids.size());
    for (int step = 0; step <= steps; ++step) {
        const std::vector<float> lg = forward_ctx(c, ids);
        int best = 0;
        for (int i = 1; i < (int) lg.size(); ++i) if (lg[(size_t) i] > lg[(size_t) best]) best = i;
        std::printf(" | step %d argmax %d", step, best);
        std::fflush(stdout);
        if (step < steps) ids.push_back(best);
    }
    std::printf("\n");
    std::printf("ink2: tokens");
    for (int v : ids) std::printf(" %d", v);
    std::printf("\n");
    return 0;
}

}  // namespace ink2

// ---- the Inkling 2 backend (MR-4): the host forward behind the runtime contract --------------------------------
// A Session holds the token sequence and re-runs the whole forward per call - the same shape as SLENDER_INK2_STEPS, so
// the logits are the reference's by construction.  MR-6 gives it per-application state; this path then stays as
// --inkling-replay.  The INK-0 harness (SLENDER_INK2_IDS) keeps the direct path: inkling2_open runs load_inkling2 and
// exits 0 without building a backend.
namespace slender::models {
namespace {

class InkSink final : public slender::runtime::ChunkSink {
public:
    bool on_chunk(int64_t) override { return true; }
};

class InkSession final : public slender::runtime::Session {
public:
    /// `replay`: the whole-sequence forward per call (the oracle, `--inkling-replay`).  `cpu`: the stateful host path
    /// (MR-6) instead of the GPU one - the oracle for MR-7a's gates, `--inkling-cpu` or SLENDER_INK2_CPU=1.  `ctx`: the
    /// cells this run serves (`--max-context`, read by inkling2_open); 0 keeps the model's own ceiling.
    InkSession(std::shared_ptr<const slender::GgufModel> gm,
               std::shared_ptr<slender::inkling2native::NativeSource> native_src,
               std::string native_path, bool dense_bf16,
               bool replay, bool cpu, int64_t ctx, int tau_floor,
               float tau_alpha, const slender::ink2gpu::GpuModel::SparseCfg& sparse = {})
        : gm_(std::move(gm)), native_src_(std::move(native_src)), native_path_(std::move(native_path)),
          dense_bf16_(dense_bf16), replay_(replay), cpu_(cpu), ctx_(ctx > 0 ? ctx : kMaxTokens),
          tau_floor_(tau_floor), tau_alpha_(tau_alpha), sparse_(sparse) {
        if (!replay_ && !cpu_) {
            open_gpu();
        } else {
            ensure_cpu_ctx();
            if (!replay_ && cpu_) {
                if (!st_) st_ = std::make_unique<ink2::State>();
                st_->init();
            }
        }
    }

    int slot() const override { return 0; }
    int64_t position() const override { return (int64_t) ids_.size(); }
    std::vector<int32_t>& held() override { return held_; }
    std::vector<slender::runtime::PictureRef>& held_pictures() override { return imgs_; }
    /// The cells the serve loop may fill: `--max-context` (the number READY reports, and what the server plans every
    /// request against).  It used to answer the model's own ceiling (1M) whatever the command line said, so
    /// `--max-context 32768` printed `READY 1048576` and the server sized requests for a context the run had not
    /// asked for.  The state itself grows with the sequence (the full-attention slots double, the sliding ones are a
    /// fixed window), bounded by this.
    int64_t capacity() const override { return ctx_; }
    bool busy() const override { return false; }
    uint64_t stamp() const override { return ++stamp_; }

    /// How many more tokens this sequence may take before it is out of cells.  A prompt longer than the run's
    /// context is refused here (as the q36 engine's prefill refuses it), not run until an allocation fails.
    int64_t room() const { return slender::core::ctx_room(ctx_, (int64_t) ids_.size()); }

    bool prefill(const int32_t* ids, int64_t n, slender::runtime::ChunkSink& sink) override {
        if (!slender::core::ctx_fits(ctx_, (int64_t) ids_.size(), n)) return false;
        ids_.reserve(ids_.size() + (size_t) n);
        for (int64_t i = 0; i < n; ++i) ids_.push_back((int) ids[i]);
        if (replay_) return run() && sink.on_chunk(n);
        if (gpu_) {
            spec_buf_.clear();
            spec_idx_ = 0;
            spec_pick_ = -1;
            if (!gpu_->prefill(ids_, logits_)) return false;
            if (std::getenv("INK2_HEAD_DEBUG"))
                std::fprintf(stderr, "ink2: after gpu prefill logits_ size %zu head %g\n", logits_.size(),
                             logits_.empty() ? 0.0f : logits_[0]);
            return sink.on_chunk(n);
        }
        // one batched forward for the whole prompt that also fills the decode state (MR-6), so a prompt costs what the
        // replay costs while the session comes out ready to step token by token
        if (!ensure_cpu_ctx()) return false;
        if (!st_) {
            st_ = std::make_unique<ink2::State>();
            st_->init();
        }
        ink2::forward_prompt(*c_, *st_, ids_, logits_);
        return sink.on_chunk(n);
    }

    bool step(const slender::runtime::Row* rows, int n_rows) override {
        if (n_rows != 1 || rows[0].n < 1) return false;
        // the same bound as prefill: a step that would land one cell past the run's context is refused here, so no
        // caller (the serve loop, --tokens, a verify window) can write a row the state was never sized for.
        if (!slender::core::ctx_fits(ctx_, (int64_t) ids_.size(), rows[0].n)) return false;
        for (int k = 0; k < rows[0].n; ++k) ids_.push_back((int) rows[0].tok[k]);
        if (replay_) return run();
        if (gpu_) {
            if (gpu_->spec_enabled() && !proposals_active_ && rows[0].n == 1 &&
                gpu_->position() + gpu_->spec_max() <= ctx_) {
                const int tok = (int) rows[0].tok[0];
                if (spec_idx_ + 1 < spec_buf_.size() && tok == spec_buf_[spec_idx_]) {
                    ++spec_idx_;
                    spec_pick_ = (int32_t) spec_buf_[spec_idx_];
                    return true;
                }
                spec_buf_.clear();
                spec_idx_ = 0;
                spec_pick_ = -1;
                if (!gpu_->spec_step(tok, spec_buf_) || spec_buf_.empty()) return false;
                spec_idx_ = 0;
                spec_pick_ = (int32_t) spec_buf_[0];
                return true;
            }
            spec_buf_.clear();
            spec_idx_ = 0;
            spec_pick_ = -1;
            for (int k = 0; k < rows[0].n; ++k)
                if (!gpu_->step((int) rows[0].tok[k], logits_)) return false;
            return true;
        }
        for (int k = 0; k < rows[0].n; ++k)
            if (!token((int) rows[0].tok[k])) return false;
        return true;
    }

    int32_t pick(int) const override {
        if (spec_pick_ >= 0) return spec_pick_;
        if (std::getenv("INK2_HEAD_DEBUG") && !logits_.empty())
            std::fprintf(stderr, "ink2: session logits_ size %zu head %g %g %g\n", logits_.size(), logits_[0],
                         logits_[1], logits_[2]);
        int best = 0;
        for (int i = 1; i < (int) logits_.size(); ++i)
            if (logits_[(size_t) i] > logits_[(size_t) best]) best = i;
        return best;
    }

    bool logits(int row, float* dst, int64_t n) const override {
        if (gpu_ && in_verify_) {
            return gpu_->verify_logits(row, dst, n);
        }
        const int64_t m = (std::min)(n, (int64_t) logits_.size());
        if (m > 0) std::memcpy(dst, logits_.data(), (size_t) m * sizeof(float));
        return m == n;
    }

    void set_proposals_active(bool v) { proposals_active_ = v; }

    bool step_single_raw(int32_t tok) {
        spec_buf_.clear();
        spec_idx_ = 0;
        spec_pick_ = -1;
        in_verify_ = false;
        if (!slender::core::ctx_fits(ctx_, (int64_t) ids_.size(), 1)) return false;
        ids_.push_back((int) tok);
        if (gpu_) return gpu_->step((int) tok, logits_);
        return token((int) tok);
    }

    int speculate_step(int32_t x, std::vector<int32_t>& drafts, int32_t* picks, const std::atomic<bool>* cancel,
                       const std::function<int(int)>* sample_row, int& out_n_drafted) {
        spec_buf_.clear();
        spec_idx_ = 0;
        spec_pick_ = -1;
        out_n_drafted = 0;
        if (!gpu_ || !gpu_->spec_enabled() || (cancel && cancel->load())) {
            step_single_raw(x);
            picks[0] = sample_row ? (int32_t) (*sample_row)(0) : pick(0);
            drafts.clear();
            return 0;
        }
        struct VerifyGuard {
            bool& flag;
            explicit VerifyGuard(bool& f) : flag(f) { flag = true; }
            ~VerifyGuard() { flag = false; }
        } guard(in_verify_);

        std::vector<int> out_toks;
        int n_drafted = 0;
        auto on_drafts = [&](const int32_t* dt, int nd) {
            drafts.assign(dt, dt + nd);
        };
        if (!gpu_->spec_step_sampled((int) x, out_toks, &n_drafted, on_drafts, sample_row) || out_toks.empty()) {
            drafts.clear();
            return 0;
        }
        const int n_acc = (std::max)(0, (int) out_toks.size() - 1);
        ids_.push_back((int) x);
        drafts.resize((size_t) n_acc);
        for (int i = 0; i < n_acc; ++i) {
            const int32_t tk = (int32_t) out_toks[(size_t) i];
            drafts[(size_t) i] = tk;
            picks[i] = tk;
            ids_.push_back((int) tk);
        }
        picks[n_acc] = (int32_t) out_toks[(size_t) n_acc];
        out_n_drafted = n_drafted;
        return n_acc;
    }

    void reset() override {
        ids_.clear();
        logits_.clear();
        held_.clear();
        imgs_.clear();
        spec_buf_.clear();
        spec_idx_ = 0;
        spec_pick_ = -1;
        in_verify_ = false;
        if (gpu_) gpu_->reset();
        if (!replay_ && cpu_ && st_) st_->reset_seq();
    }

private:
    static constexpr int64_t kMaxTokens = 1 << 20;
    std::vector<int> spec_buf_;
    size_t spec_idx_ = 0;
    int32_t spec_pick_ = -1;
    bool proposals_active_ = false;
    bool in_verify_ = false;
    int64_t ctx_ = kMaxTokens;   ///< the cells this run serves (--max-context); the sequence may not pass it
    int tau_floor_ = ink2::TAU_FLOOR;  ///< MR-7b.2 P1a: from the GGUF (or the loader's default), see inkling2.cu's log line
    float tau_alpha_ = ink2::TAU_ALPHA;

    bool ensure_cpu_ctx() {
        if (c_) return true;
        if (!gm_ && !native_path_.empty()) {
            native_src_.reset();
            std::string nerr;
            gm_ = slender::inkling2native::open(native_path_, dense_bf16_, nerr);
            if (!gm_) {
                std::fprintf(stderr, "slenderengine: inkling2: CPU fallback open failed: %s\n", nerr.c_str());
                return false;
            }
        }
        if (!gm_) return false;
        c_ = std::make_unique<ink2::Ctx>(*gm_);
        c_->tau_floor = tau_floor_;
        c_->tau_alpha = tau_alpha_;
        c_->load();
        return true;
    }

    /// MR-7a: the device model.  A failure here is not fatal: the session falls back to the host forward, which is the
    /// oracle anyway, with a line saying so (a GPU-less box then runs, slowly, instead of refusing).
    void open_gpu() {
        const char* tr = std::getenv("SLENDER_INK2_OPEN_TRACE");
        const bool trace = (tr != nullptr && tr[0] == '1');
        if (trace) {
            std::fprintf(stderr, "ink2gpu: [trace] session:open_gpu enter (native=%d)\n", native_src_ != nullptr ? 1 : 0);
            std::fflush(stderr);
        }
        std::string err;
        // MR-7b.2 P1a: the tau the loader read from the GGUF (or its default) goes to the device path too, so the host
        // forward and the GPU forward scale the same positions by the same factor.
        slender::ink2gpu::TauParams tp;
        tp.floor = tau_floor_;
        tp.alpha = tau_alpha_;
        if (native_src_) {
            gpu_ = slender::ink2gpu::GpuModel::open_native(*native_src_, ctx_, tp, sparse_, err);
        } else if (gm_) {
            gpu_ = slender::ink2gpu::GpuModel::open(*gm_, ctx_, tp, sparse_, err);
        } else {
            err = "no model source";
        }
        if (!gpu_) {
            std::fprintf(stderr, "slenderengine: inkling2: the GPU path is unavailable (%s); using the host forward\n",
                         err.c_str());
            std::fflush(stderr);
            cpu_ = true;
            if (ensure_cpu_ctx()) {
                if (!st_) st_ = std::make_unique<ink2::State>();
                st_->init();
            }
            return;
        }
        // `GpuModel` has already uploaded/pinned everything it needs and holds zero pointers into `native_src_` / `gm_`.
        // Drop both references immediately so any safetensors mmap or synthetic heap buffers are reclaimed at once!
        native_src_.reset();
        gm_.reset();
        size_t dense = 0, experts = 0, state = 0, staging = 0;
        gpu_->vram(dense, experts, state, staging);
        std::string note;
        gpu_->residency(note);
        std::fprintf(stderr,
                     "slenderengine: inkling2 on the GPU: dense %.2f GiB + resident experts %.2f GiB + staging %.2f GiB + "
                     "48 slots' state %.3f GiB = %.2f GiB of VRAM; %.2f GiB of experts pinned in host RAM\n",
                     dense / 1073741824.0, experts / 1073741824.0, staging / 1073741824.0, state / 1073741824.0,
                     (dense + experts + staging + state) / 1073741824.0,
                     (double) gpu_->pinned_experts() / 1073741824.0);
        std::fprintf(stderr, "slenderengine: %s\n", note.c_str());
        if (sparse_.sparse_kv) {
            size_t host_pinned = 0, store_vram = 0;
            gpu_->sparse_vram(host_pinned, store_vram);
            std::string snote;
            gpu_->sparse_note(snote);
            if (!snote.empty()) std::fprintf(stderr, "slenderengine: %s\n", snote.c_str());
            (void) host_pinned;
            (void) store_vram;
        }
        std::fflush(stderr);
    }

    bool run() {
        if (!ensure_cpu_ctx()) return false;
        logits_ = ink2::forward_ctx(*c_, ids_);
        return !logits_.empty();
    }

    /// one stateful token: the whole model for this token only, state carried in st_
    bool token(int tok) {
        if (!ensure_cpu_ctx()) return false;
        if (!st_) {
            st_ = std::make_unique<ink2::State>();
            st_->init();
        }
        ink2::forward_one_token(*c_, *st_, tok, logits_);
        return !logits_.empty();
    }

    std::shared_ptr<const slender::GgufModel> gm_;
    std::shared_ptr<slender::inkling2native::NativeSource> native_src_;
    std::string native_path_;
    bool dense_bf16_ = false;
    std::unique_ptr<ink2::Ctx> c_;
    std::unique_ptr<ink2::State> st_;
    std::unique_ptr<slender::ink2gpu::GpuModel> gpu_;   ///< MR-7a: the device path (null: host, or replay)
    bool replay_ = false;
    bool cpu_ = false;
    slender::ink2gpu::GpuModel::SparseCfg sparse_;   ///< MR-7c P5: the paged-sparse / Split-K configuration
    std::vector<int> ids_;
    std::vector<float> logits_;
    std::vector<int32_t> held_;
    std::vector<slender::runtime::PictureRef> imgs_;
    mutable uint64_t stamp_ = 0;

public:
    /// M2: the device model, for the profile's ledger (null on the host/replay paths).
    slender::ink2gpu::GpuModel* gpu_model() const { return gpu_.get(); }
};

class InkProposals final : public slender::runtime::ProposalHooks {
public:
    explicit InkProposals(InkSession* s) : s_(s) {
        if (s_ && s_->gpu_model() && s_->gpu_model()->spec_enabled()) {
            draft_n_ = (std::max)(1, s_->gpu_model()->spec_max() - 1);
            s_->set_proposals_active(true);
        }
    }

    int max_rows() const override { return draft_n_ + 1; }
    int drafts() const override { return draft_n_; }

    int speculate(int, int32_t x, const std::vector<int32_t>&, std::vector<int32_t>& drafts,
                  int32_t* picks, const std::atomic<bool>* cancel,
                  const std::function<int(int)>* sample_row) override {
        int n_drafted = 0;
        const int n_acc = s_->speculate_step(x, drafts, picks, cancel, sample_row, n_drafted);
        skipped_ = (std::max)(0, draft_n_ - n_drafted);
        return n_acc;
    }

    int verify_drafts(int, int32_t x, std::vector<int32_t>& drafts, int32_t* picks,
                      const std::atomic<bool>*, const std::function<int(int)>* sample_row) override {
        s_->step_single_raw(x);
        picks[0] = sample_row ? (int32_t) (*sample_row)(0) : s_->pick(0);
        drafts.clear();
        skipped_ = 0;
        return 0;
    }

    bool window(const slender::runtime::Row*, int, int32_t*) override { return false; }
    void commit(const slender::runtime::Row*, const int*, int) override {}
    void drafts_for(const Seed*, int) override {}
    int32_t draft_pick(int) const override { return 0; }
    const float* seed_at(int, int) const override { return nullptr; }
    void keep_seed(int, int) override {}
    int skipped() const override { return skipped_; }
    float draft_pmin() const override { return 0.0f; }

private:
    InkSession* s_ = nullptr;
    int draft_n_ = 0;
    int skipped_ = 0;
};

class InkBackend final : public slender::runtime::ModelBackend {
public:
    InkBackend(std::shared_ptr<const slender::GgufModel> gm,
               std::shared_ptr<slender::inkling2native::NativeSource> native_src,
               std::string native_path, bool dense_bf16,
               bool replay, bool cpu, int64_t ctx, int tau_floor,
               float tau_alpha, const slender::ink2gpu::GpuModel::SparseCfg& sparse = {},
               std::vector<int32_t> eos_ids = {})
        : gm_(std::move(gm)), native_src_(std::move(native_src)), native_path_(std::move(native_path)),
          dense_bf16_(dense_bf16), replay_(replay), cpu_(cpu), ctx_(ctx), tau_floor_(tau_floor), tau_alpha_(tau_alpha),
          sparse_(sparse), eos_ids_(std::move(eos_ids)) {}

    const slender::runtime::BackendInfo& info() const override {
        static const slender::runtime::BackendInfo i{"inkling2", "Inkling 2 Mini"};
        return i;
    }
    slender::runtime::BackendCaps caps() const override {
        slender::runtime::BackendCaps c;
        c.max_slots = 1;
        c.speculative = s_
            ? (s_->gpu_model() != nullptr && s_->gpu_model()->spec_enabled())
            : (!replay_ && !cpu_ && !sparse_.sparse_kv && sparse_.spec_max >= 2 && !sparse_.mtp_path.empty());
        return c;
    }
    int64_t vocab() const override { return (int64_t) ink2::N_VOCAB_UNPADDED; }
    int slots() const override { return 1; }
    std::vector<int32_t> default_eos_ids() const override { return eos_ids_; }

    slender::runtime::ProposalHooks* proposals() override {
        session(0);
        if (!s_ || !s_->gpu_model() || !s_->gpu_model()->spec_enabled()) return nullptr;
        if (!proposals_) proposals_ = std::make_unique<InkProposals>(s_.get());
        return proposals_.get();
    }

    slender::runtime::Session* session(int slot) override {
        if (slot != 0) return nullptr;
        if (!s_) {
            const char* tr = std::getenv("SLENDER_INK2_OPEN_TRACE");
            if (tr != nullptr && tr[0] == '1') {
                std::fprintf(stderr, "ink2gpu: [trace] backend:session(0) enter\n");
                std::fflush(stderr);
            }
            s_ = std::make_unique<InkSession>(gm_, native_src_, native_path_, dense_bf16_, replay_, cpu_, ctx_,
                                              tau_floor_, tau_alpha_, sparse_);
            if (s_->gpu_model() != nullptr) {
                // Single-slot backend: once `s_` holds the live GPU model, release backend references to the file/mmap.
                native_src_.reset();
                gm_.reset();
            }
        }
        return s_.get();
    }
    void reset_all() override {
        if (s_) s_->reset();
    }
    /// M2: the decode step ledger, when SLENDER_INK2_PROFILE=1 was set at open.  Nothing otherwise, so a default run's
    /// output is unchanged.
    void print_profile() override {
        if (gpu() != nullptr) gpu()->print_profile();
    }

private:
    std::shared_ptr<const slender::GgufModel> gm_;
    std::shared_ptr<slender::inkling2native::NativeSource> native_src_;
    std::string native_path_;
    bool dense_bf16_ = false;
    bool replay_ = false;
    bool cpu_ = false;
    int64_t ctx_ = 0;
    int tau_floor_ = ink2::TAU_FLOOR;   ///< MR-7b.2 P1a: the GGUF's log_scale_floor / log_scale_alpha (or their defaults)
    float tau_alpha_ = ink2::TAU_ALPHA;
    slender::ink2gpu::GpuModel::SparseCfg sparse_;   ///< MR-7c P5
    std::vector<int32_t> eos_ids_;
    std::unique_ptr<InkSession> s_;
    std::unique_ptr<InkProposals> proposals_;

public:
    /// M2: the session's device model (the profile prints the step ledger from the owner that holds it).
    slender::ink2gpu::GpuModel* gpu() const { return s_ ? s_->gpu_model() : nullptr; }
};

}  // namespace

std::unique_ptr<slender::runtime::ModelBackend> inkling2_open(const slender::runtime::OpenRequest& req, std::string& err) {
    if (std::getenv("SLENDER_INK2_IDS") != nullptr) {
        // The INK-0 reference harness keeps the model's own direct path: the family's loader and tensor check
        // (load_inkling2), then the native host forward from SLENDER_INK2_IDS (ink2::run_from_env), which exits 0.  This
        // used to be reached through the Qwen3.6 engine's legacy load(); that engine is retired from this build, so the
        // direct route lives here.  Nothing about the check or the forward changes.
        const std::string ink_path = slender::runtime::model_path(req.argc, req.argv);
        if (ink_path.empty()) {
            err = "bad arguments";
            return nullptr;
        }
        try {
            Model m;
            m.file = std::make_shared<slender::GgufModel>(slender::GgufModel::open(ink_path));
            m.path = ink_path;
            if (!load_inkling2(m, err)) return nullptr;
        } catch (const std::exception& e) {
            err = e.what();
            return nullptr;
        }
        std::exit(0);   // load_inkling2 already ran the forward and exited; only reached if that ever returns
    }
    const std::string path = slender::runtime::model_path(req.argc, req.argv);
    if (path.empty()) {
        err = "bad arguments";
        return nullptr;
    }
    try {
        const bool replay = slender::runtime::has_flag(req.argc, req.argv, "--inkling-replay");
        const char* cpu_env = std::getenv("SLENDER_INK2_CPU");
        const bool cpu = slender::runtime::has_flag(req.argc, req.argv, "--inkling-cpu") ||
                         (cpu_env && *cpu_env && std::strcmp(cpu_env, "0") != 0);
        const bool dense_bf16 = std::getenv("SLENDER_INK2_DENSE_BF16") != nullptr;

        std::shared_ptr<slender::GgufModel> gm;
        std::shared_ptr<slender::inkling2native::NativeSource> native_src;
        std::string native_path;
        const slender::MetaValue* tf = nullptr;
        const slender::MetaValue* ta = nullptr;

        if (slender::NativeCheckpoint::looks_native(path)) {
            native_path = path;
            if (!replay && !cpu) {
                // Streaming GPU path: open lightweight metadata + read-only mmap (< 2 MiB host RAM) and convert
                // directly into VRAM / pinned arena inside `GpuModel::open_native()` — eliminating ~15.25 GiB of
                // redundant host heap buffers!
                std::string nerr;
                native_src = slender::inkling2native::NativeSource::open(path, dense_bf16, nerr);
                if (!native_src) {
                    err = nerr.empty() ? "native checkpoint: the load failed" : nerr;
                    return nullptr;
                }
                if (!native_src->mx_layers().empty()) {
                    std::fprintf(stderr,
                                 "inkling2: native checkpoint: layers %s carried MXFP8 experts, requantized once at "
                                 "load to the same NVFP4 blocks as the rest (one expert path for every layer)\n",
                                 native_src->mx_layers().c_str());
                }
                std::fprintf(stderr, "inkling2: native checkpoint %s: %zu tensors (%s trunk, NVFP4 experts)\n",
                             path.c_str(), native_src->tensors().size(), dense_bf16 ? "BF16" : "Q8_0");
                const slender::MetaValue* a = native_src->get_meta("general.architecture");
                if (!a || a->s != "inkling2") {
                    err = "not an inkling2 file";
                    return nullptr;
                }
                tf = native_src->get_meta("inkling2.attention.log_scale_floor");
                ta = native_src->get_meta("inkling2.attention.log_scale_alpha");
            } else {
                std::string nerr;
                gm = std::const_pointer_cast<slender::GgufModel>(slender::inkling2native::open(path, dense_bf16, nerr));
                if (!gm) {
                    err = nerr.empty() ? "native checkpoint: the load failed" : nerr;
                    return nullptr;
                }
                std::fprintf(stderr, "inkling2: native checkpoint %s: %zu tensors (%s trunk, NVFP4 experts)\n",
                             path.c_str(), gm->meta().tensors().size(), dense_bf16 ? "BF16" : "Q8_0");
                const slender::MetaValue* a = gm->meta().get("general.architecture");
                if (!a || a->s != "inkling2") {
                    err = "not an inkling2 file";
                    return nullptr;
                }
                tf = gm->meta().get("inkling2.attention.log_scale_floor");
                ta = gm->meta().get("inkling2.attention.log_scale_alpha");
            }
        } else {
            gm = std::make_shared<slender::GgufModel>(slender::GgufModel::open(path));
            const slender::MetaValue* a = gm->meta().get("general.architecture");
            if (!a || a->s != "inkling2") {
                err = "not an inkling2 file";
                return nullptr;
            }
            tf = gm->meta().get("inkling2.attention.log_scale_floor");
            ta = gm->meta().get("inkling2.attention.log_scale_alpha");
        }
        slender::ink2gpu::TauParams tau;
        if (tf && tf->is_num() && tf->num() >= 1.0) tau.floor = (int) tf->num();
        if (ta && ta->is_num() && ta->num() >= 0.0) tau.alpha = (float) ta->num();
        std::fprintf(stderr,
                     "inkling2: tau log_scale_floor=%d (%s), log_scale_alpha=%.6g (%s)\n", tau.floor,
                     (tf && tf->is_num()) ? "read from GGUF" : "DEFAULT 8192: the file has no such key",
                     (double) tau.alpha,
                     (ta && ta->is_num()) ? "read from GGUF" : "DEFAULT 0.1: the file has no such key");
        std::fflush(stderr);
        // MR-7b: --inkling-kv / --inkling-acc, with the environment as the fallback.  The device model reads the same
        // two variables at open, so a flag is applied by putting it where that one read looks - one decision site.
        // Last-wins via flag_value so CLI always overrides --config.
        auto arg_of = [&](const char* name, const char* alt = nullptr) -> std::string {
            return slender::runtime::flag_value(req.argc, req.argv, name, alt);
        };
        const std::string evram = arg_of("--expert-vram", "--vram-budget");
        if (!evram.empty() && evram != "auto") {
#if defined(_WIN32)
            _putenv_s("SLENDER_INK2_EXPERT_VRAM_GIB", evram.c_str());
#else
            setenv("SLENDER_INK2_EXPERT_VRAM_GIB", evram.c_str(), 1);
#endif
        }
        const std::string kv_raw = arg_of("--inkling-kv", "--kv");
        const std::string kv = slender::runtime::kv_name_for(kv_raw);
        if (!kv.empty()) {
            if (kv != "q8_0" && kv != "q4_0" && kv != "f32") {
                err = "--inkling-kv takes q8_0, q4_0 or f32 (got " + kv + ")";
                return nullptr;
            }
#if defined(_WIN32)
            _putenv_s("SLENDER_INK2_KV", kv.c_str());
#else
            setenv("SLENDER_INK2_KV", kv.c_str(), 1);
#endif
        }
        const std::string acc = arg_of("--inkling-acc");
        if (!acc.empty()) {
            if (acc != "float" && acc != "double") {
                err = "--inkling-acc takes float or double (got " + acc + ")";
                return nullptr;
            }
#if defined(_WIN32)
            _putenv_s("SLENDER_INK2_ACC_DOUBLE", acc == "double" ? "1" : "0");
#else
            setenv("SLENDER_INK2_ACC_DOUBLE", acc == "double" ? "1" : "0", 1);
#endif
        }
        // MR-7c P5: the Split-K kernel's oracle.  The flag lands where the device model reads the switch, exactly as
        // --inkling-kv does, so the flag and SLENDER_INK2_NO_FLASH_ATTN=1 cannot disagree.
        if (slender::runtime::has_flag(req.argc, req.argv, "--inkling-no-flash-attn")) {
#if defined(_WIN32)
            _putenv_s("SLENDER_INK2_NO_FLASH_ATTN", "1");
#else
            setenv("SLENDER_INK2_NO_FLASH_ATTN", "1", 1);
#endif
        }
        // MR-7c P5: the paged-sparse full-attention KV, the Split-K kernel and the block-sparse prefill.  Every switch
        // lands where the device model already looks (the environment), so the flags and the env cannot disagree.
        slender::ink2gpu::GpuModel::SparseCfg sparse_cfg;
        const char* skv_env = std::getenv("SLENDER_INK2_SPARSE_KV");
        // U1: `--sparse-kv` / `--sparse-topk` are the model-agnostic spellings of the two flags below.
        sparse_cfg.sparse_kv = slender::runtime::has_flag(req.argc, req.argv, "--inkling-sparse-kv") ||
                               slender::runtime::has_flag(req.argc, req.argv, "--sparse-kv") ||
                               (skv_env != nullptr && *skv_env && std::strcmp(skv_env, "0") != 0);
        {
            // --sparse-topk / --inkling-sparse-topk takes a token budget (matching --help 16384; converted to
            // 64-token pages via ceil(tokens/64)). Small values < 64 are treated as an explicit page count.
            auto parse_sparse_topk_pages = [](const std::string& s) -> int {
                if (s == "all" || s == "0") return 0;
                const long val = std::strtol(s.c_str(), nullptr, 10);
                if (val <= 0) return -1;
                return (val >= 64) ? (int) ((val + 63) / 64) : (int) val;
            };
            const std::string v = arg_of("--inkling-sparse-topk", "--sparse-topk");
            if (!v.empty()) {
                const int pages = parse_sparse_topk_pages(v);
                if (pages < 0) {
                    err = "--sparse-topk / --inkling-sparse-topk takes a token count (e.g. 16384), all or 0 (got " + v + ")";
                    return nullptr;
                }
                sparse_cfg.sparse_topk = pages;
            } else if (const char* e = std::getenv("SLENDER_INK2_SPARSE_TOPK")) {
                const int pages = parse_sparse_topk_pages(std::string(e));
                sparse_cfg.sparse_topk = (pages >= 0) ? pages : (16384 / 64);
            } else {
                sparse_cfg.sparse_topk = 16384 / 64;   // 256 pages of P=64 (16384 tokens), the flag's documented default
            }
            const std::string f = arg_of("--inkling-sparse-kv-fmt");
            const std::string fmt = !f.empty() ? f : (std::getenv("SLENDER_INK2_SPARSE_KV_FMT") != nullptr
                                                          ? std::getenv("SLENDER_INK2_SPARSE_KV_FMT")
                                                          : std::string("q8_q4"));
            if (fmt == "q8_q4") {
                sparse_cfg.kv_k = 1;   // KV_MODE_Q8: the store's q8_0
                sparse_cfg.kv_v = 2;   // KV_MODE_Q4: the store's q4_0
            } else if (fmt == "q8_q8") {
                sparse_cfg.kv_k = 1;
                sparse_cfg.kv_v = 1;
            } else if (fmt == "q4_q4") {
                sparse_cfg.kv_k = 2;
                sparse_cfg.kv_v = 2;
            } else if (fmt == "nvfp4") {
                sparse_cfg.kv_k = 4;   // KV_MODE_NVFP4 == KvFmt::NVFP4 (80 B/head Hadamard-rotated)
                sparse_cfg.kv_v = 4;
            } else if (fmt == "f32") {
                sparse_cfg.kv_k = 0;
                sparse_cfg.kv_v = 0;
            } else {
                err = "--inkling-sparse-kv-fmt takes q8_q4, q8_q8, q4_q4, nvfp4 or f32 (got " + fmt + ")";
                return nullptr;
            }
            const std::string h = arg_of("--inkling-sparse-hot-mib");
            sparse_cfg.hot_mib = !h.empty() ? (size_t) std::atoll(h.c_str())
                                            : (size_t) std::atoll(std::getenv("SLENDER_INK2_SPARSE_HOT_MIB") != nullptr
                                                                      ? std::getenv("SLENDER_INK2_SPARSE_HOT_MIB")
                                                                      : "512");
            const std::string t = arg_of("--inkling-sparse-prefill-threshold");
            sparse_cfg.prefill_threshold = !t.empty() ? std::atoll(t.c_str())
                                                      : (std::getenv("SLENDER_INK2_SPARSE_PREFILL_THRESHOLD") != nullptr
                                                             ? std::atoll(std::getenv("SLENDER_INK2_SPARSE_PREFILL_THRESHOLD"))
                                                             : 65536);
            if (sparse_cfg.prefill_threshold < 0) sparse_cfg.prefill_threshold = 0;
            if (sparse_cfg.sparse_kv && !sparse_cfg.sparse_topk)
                std::fprintf(stderr, "inkling2: --inkling-sparse-kv with top-K all: every used page is attended to "
                                     "(the exact-parity form)\n");
            if (sparse_cfg.sparse_kv) {
                const std::string topk_desc =
                    sparse_cfg.sparse_topk > 0
                        ? (std::to_string(sparse_cfg.sparse_topk * 64) + " tokens (" +
                           std::to_string(sparse_cfg.sparse_topk) + " pages)")
                        : std::string("all pages");
                std::fprintf(stderr,
                             "inkling2: paged-sparse KV on (topk %s, %s, hot %zu MiB, prefill sparse > %lld "
                             "tokens)\n",
                             topk_desc.c_str(),
                             fmt.c_str(), sparse_cfg.hot_mib, (long long) sparse_cfg.prefill_threshold);
            }
        }
        // MR-7c P7b + Fix 3: DSpark speculative drafting (`--spec N` or `SLENDER_INK2_SPEC=N`, N=2..8; `--mtp <path>`).
        // Auto-discover sibling `mtp.safetensors` by default with `sm = 6` (up to 5 draft tokens) unless explicitly
        // disabled (`--drafter off|none`, `--no-mtp`, `--exact`, `--spec 0|1`, `SLENDER_INK2_SPEC=0|1`, `--mtp 0`).
        {
            auto is_plain_int = [](const std::string& s) {
                if (s.empty()) return false;
                size_t i = (s[0] == '-' || s[0] == '+') ? 1 : 0;
                if (i == s.size()) return false;
                for (; i < s.size(); ++i) {
                    if (s[i] < '0' || s[i] > '9') return false;
                }
                return true;
            };
            const std::string drafter = arg_of("--drafter");
            const std::string sp = arg_of("--spec");
            const std::string mtp_arg = arg_of("--mtp");
            const char* spe = std::getenv("SLENDER_INK2_SPEC");
            const bool explicit_off =
                (drafter == "none" || drafter == "off") ||
                slender::runtime::has_flag(req.argc, req.argv, "--no-mtp") ||
                slender::runtime::has_flag(req.argc, req.argv, "--exact") ||
                (!sp.empty() && std::atoi(sp.c_str()) < 2) ||
                (sp.empty() && spe != nullptr && *spe && std::atoi(spe) < 2) ||
                (mtp_arg == "0" || mtp_arg == "off" || mtp_arg == "none");

            std::string mtp;
            if (!mtp_arg.empty() && !is_plain_int(mtp_arg) && mtp_arg != "off" && mtp_arg != "none") {
                mtp = mtp_arg;
            }
            if (mtp.empty() && !drafter.empty() && drafter != "auto" && drafter != "dspark" && drafter != "none" &&
                drafter != "off" && drafter != "mtp") {
                mtp = drafter;   // the drafter pack a --drafter <path> named
            }
            if (mtp.empty() && !explicit_off) {
                std::error_code ec;
                std::filesystem::path mp(path);
                std::filesystem::path cand = std::filesystem::is_directory(mp, ec)
                                                 ? (mp / "mtp.safetensors")
                                                 : (mp.parent_path() / "mtp.safetensors");
                if (std::filesystem::exists(cand, ec)) mtp = cand.string();
            }

            int sm = !sp.empty() ? std::atoi(sp.c_str()) : (spe != nullptr ? std::atoi(spe) : 0);
            if (!explicit_off && !replay && !cpu && !sparse_cfg.sparse_kv) {
                if (sm < 2 && (!mtp.empty() || drafter == "dspark")) {
                    sm = 6;   // default window M=6 (up to 5 draft tokens; adaptive DraftPolicy tunes K=2..5)
                }
            }
            if (!explicit_off && sm >= 2) {
                sparse_cfg.spec_max = (std::min)(8, sm);
                sparse_cfg.mtp_path = mtp;
            }
        }
        // Fix 4: Resolve model-aware EOS token IDs (native safetensors config/tokenizer or GGUF metadata, fallback 200006).
        std::vector<int32_t> eos_ids;
        if (!native_path.empty()) {
            eos_ids = slender::inkling2native::read_native_eos_ids(native_path, (int64_t) ink2::N_VOCAB_UNPADDED);
        } else {
            eos_ids = slender::runtime::read_gguf_eos_ids(
                path, {"<|content_model_end_sampling|>", "<|end_of_text|>"}, (int64_t) ink2::N_VOCAB_UNPADDED);
            if (eos_ids.empty()) eos_ids.push_back(200006);
        }
        return std::make_unique<InkBackend>(std::move(gm), std::move(native_src), std::move(native_path), dense_bf16,
                                            replay, cpu,
                                            slender::runtime::context_from_args(req.argc, req.argv, kInkDefaultContext),
                                            tau.floor, tau.alpha, sparse_cfg, std::move(eos_ids));
    } catch (const std::exception& e) {
        err = e.what();
        return nullptr;
    }
}
}  // namespace slender::models
