// src/models/model_types.hpp - the model definition the Qwen 3.6 engine and the Inkling 2 loader share (MR-5).
//
// Mat, Mix, Layer and Model were the top of src/qwen35/q36_engine.cu's anonymous namespace; MM1 made the engine a
// per-model definition (Mix picks the layers' mixers) and MM2b-2 added Gemma 4's fields to the same structs, so the
// Inkling 2 loader fills this shape too.  MR-5 moved the definitions here verbatim - every field, every comment and
// every default unchanged - so both translation units see one definition instead of one copy each.
//
// What changed in the move: the layout type is named `slender::kernels::NativeExpertLayout` (the engine's TU has a
// `K::` alias for the same type), `kMmqTail` is `inline constexpr` and `expert_blob` is `inline`, because one header
// now defines them for two translation units.  Nothing about their values or their arithmetic changed.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "slender/artifact/gguf_reader.hpp"   // slender::GgufModel, slender::TensorInfo
#include "slender/core/geometry.hpp"          // slender::core::ModelGeometry
#include "slender/kernels/iq_kernels.hpp"     // slender::kernels::NativeExpertLayout

namespace slender::models {

struct Mat {
    const uint8_t* d = nullptr;   // device, GGUF blocks
    int type = -1;
    int n_in = 0, n_out = 0;
};

/// MM1: the layer's token mixer (its attention kind); the per-model definition picks one per layer
/// MM2b-2: GemmaSWA / GemmaGlobal, Gemma 4's sliding-window (head 256, a ring of the window) and global (head 512,
/// V = K) attention layers
enum class Mix : uint8_t { GDN, QwenAttn, GemmaSWA, GemmaGlobal };

struct Layer {
    bool attn = false;
    Mix mix = Mix::GDN;
    const float *attn_norm = nullptr, *post_norm = nullptr;
    // GDN
    Mat qkv, zg, ssm_out;
    const float *alpha = nullptr, *beta = nullptr, *dt = nullptr, *ssm_a = nullptr, *conv = nullptr, *ssm_norm = nullptr;
    // attention
    Mat wq, wk, wv, wo;
    const float *q_norm = nullptr, *k_norm = nullptr;
    // MoE
    const float* router = nullptr;   // [n_expert][N] f32
    float* router_ext = nullptr;     // the same with the shared expert's gate row appended: [n_expert + 1][N]
    Mat sh_gate, sh_up, sh_down;
    const float* sh_gate_inp = nullptr;   // [N]
    slender::kernels::NativeExpertLayout L;
    uint8_t* blobs = nullptr;   // n_expert blobs, `stride` bytes apart (L.bytes rounded up to whole blocks of every
    size_t stride = 0;          // part's type, so MMQ can step over them by blocks), then kMmqTail zero bytes
                                // (hybrid mode: n_slots slots, see place_experts)
    // the GGUF's expert tensors (the mapped file stays open): place_experts builds the blobs from them
    const uint8_t *src_g = nullptr, *src_u = nullptr, *src_d = nullptr;
    size_t src_gsz = 0, src_dsz = 0;
    uint8_t* hblobs = nullptr;  // hybrid mode: every expert's blob in host memory, `stride` apart
    int n_slots = 0;            // hybrid mode: the experts resident in VRAM
    size_t src_gstride = 0;     // bytes between experts in src_g / src_u (0: src_gsz; Gemma's fused gate_up: 2 src_gsz)
    // MM2b-2 Gemma 4: the layer's own attention geometry and the weights Qwen has not.  The dense FFN beside the
    // experts is in sh_gate / sh_up / sh_down (GeGLU; no sigmoid gate: sh_gate_inp stays null)
    int hd = 0, n_kv = 0, n_rot = 0;
    float rope_base = 0.f;
    const float *ffn_norm = nullptr, *post_ffw_norm = nullptr, *post_ffw_norm_1 = nullptr, *post_ffw_norm_2 = nullptr,
                *pre_ffw_norm_2 = nullptr, *gate_inp_scale = nullptr, *down_scale = nullptr, *out_scale = nullptr;
};

struct Model {
    /// MM2b-2: which model the definition below holds (the forward's per-layer kinds are in Layer::mix)
    enum class Arch : uint8_t { Qwen36, Gemma4, Inkling2 };
    Arch arch = Arch::Qwen36;
    // Inkling 2: the core blocks [loop_start, loop_end) run loop_passes times, so a token walks
    // n_layers + (loop_passes - 1) * (loop_end - loop_start) blocks from n_layers weight sets
    int loop_start = 0, loop_end = 0, loop_passes = 1, loop_rank = 0;
    // Gemma 4: the global layers' RoPE frequency divisors, the sliding window, the final logit softcap
    const float* rope_freqs = nullptr;
    int window = 0;
    float softcap = 0.f;
    slender::core::ModelGeometry g;
    std::shared_ptr<slender::GgufModel> file;   // kept mapped: the experts are placed after the engine's buffers
    std::string path;                          // the GGUF (the expert blob cache is named after it)
    bool hybrid = false;                       // not every expert fits in VRAM: slots + the CPU pool
    // the packed Q8_0 decode copies (gguf weights, packed copy, bytes): given back when that lets every expert fit
    std::vector<std::tuple<const uint8_t*, uint8_t*, size_t>> packed;
    // the GGUF-native MTP block (blk.<n_layers>, loaded with --mtp): eh_proj over [enorm(e) | hnorm(h)], then an
    // attention + MoE layer, shared_head_norm, the main head
    bool has_mtp = false;
    Layer mtp;
    Mat eh_proj;
    const float *mtp_enorm = nullptr, *mtp_hnorm = nullptr, *mtp_shnorm = nullptr;
    int64_t top_k = 8;
    float eps = 1e-6f, rope_base = 1e7f;
    int n_rot = 64;
    // MR-7b.2 P1a (Inkling 2): the full-attention layers' log-scaled positions, read from the GGUF's
    // `inkling2.attention.log_scale_floor` / `log_scale_alpha`.  The defaults are the reference implementation's and
    // apply only when the file carries no such key; the two flags say which, so a fallback is never silent.
    int tau_floor = 8192;
    float tau_alpha = 0.1f;
    bool tau_floor_gguf = false, tau_alpha_gguf = false;
    std::vector<Layer> layers;
    const float* out_norm = nullptr;
    Mat head;
    const uint8_t* embd = nullptr;
    int embd_type = -1;
    size_t embd_row = 0;
};

// zeroed bytes after the last expert (MMQ reads a little past a matrix)
inline constexpr size_t kMmqTail = 4096;

/// Expert e of layer L as its native blob [gate | up | down] (L.L.bytes) at dst (host memory).
inline void expert_blob(const Layer& L, int64_t e, uint8_t* dst) {
    const size_t gs = L.src_gstride ? L.src_gstride : L.src_gsz;
    std::memcpy(dst, L.src_g + (size_t) e * gs, L.src_gsz);
    std::memcpy(dst + L.L.up_off, L.src_u + (size_t) e * gs, L.src_gsz);
    std::memcpy(dst + L.L.down_off, L.src_d + (size_t) e * L.src_dsz, L.src_dsz);
}

}  // namespace slender::models
