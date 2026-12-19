// src/models/inkling2/inkling2_gpu.cu - the Inkling 2 Mini forward on the GPU (MR-7a; MR-7b's residency, chunked
// prefill, decode and graph work on top).
//
// This is the host forward (`namespace ink2` in inkling2.cu) on the device: the same 48 logical applications, the same
// prelude / loop-pass / post-loop order, the same convs, the same depth mix and cross-pass control, the same attention
// with the relative bias and the virtual zero sink, the same Situ MoE.
//
// **MR-7b's decisions, and what each buys:**
//
//   * **Residency (ink2_residency).**  The loop core (physical 6..17, 6,561 MiB) is resident and never moves; the outer
//     layers are pinned into the rest of VRAM in priority order (20, 21, 22, 23, 0..5, 18, 19), and whatever is left
//     goes to one pinned host arena.  Two staging buffers as large as the largest layer pair are allocated at open and
//     never freed.  Neither a prefill nor a decode ever releases or re-uploads a resident layer, and no allocation
//     happens inside a step.
//   * **Decode is a step with no host round trip.**  The router's ids/weights become `ExpertJob`s on the device
//     (`moe_build_jobs`), the conv histories' depth is a device int, and a pinned layer's routed experts are gathered
//     from the host arena by one kernel (UVA) instead of the whole 546 MiB pair being staged.
//   * **Prefill is chunked and layer-major.**  A chunk of up to `kMaxCols` columns walks the layers once, so a spilled
//     layer is streamed once a chunk (double-buffered through the permanent staging buffers) rather than once a token.
//     Chunks are capped so even a 32K prompt cannot blow the activation workspace.
//   * **The KV cache has three modes** (f32 / q8_0 / q4_0), q8_0 by default: 34 bytes a 32-value block instead of 128,
//     which is what makes 32K of full-attention context fit.
//   * **Tau.**  The full-attention layers scale Q and R by `1 + alpha*log(max(1,(pos+1)/8192))`, as llama.cpp does and
//     as the host forward now does too.  It is 1 below the floor, so every existing gate stays bit-identical.
//
// What this file is NOT: no 1M paged-sparse KV, no DSpark, no Qwen 27B (MR-7c), and no Q-STD panel (INK-8's row).
#include "inkling2_gpu.hpp"
#include "slender/core/emulate.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <cuda_runtime.h>

#include <slender/artifact/gguf_reader.hpp>
#include <slender/core/ctx_bound.hpp>

#include "ink2_attn_prompt.hpp"
#include "ink2_dspark.hpp"
#include "ink2_dump.hpp"
#include "ink2_expert_cache.hpp"
#include "ink2_kernels.hpp"
#include "ink2_native_load_api.hpp"
#include "ink2_nvfp4_prefill.hpp"
#if defined(SLENDER_USE_HIP)
#include "ink2_wmma_hip.hpp"
#endif
#include "ink2_q8_gemm.hpp"
#include "ink2_residency.hpp"
#include "ink2_cpu_moe.hpp"
#include "memory/detail.hpp"
#include "memory/paged_sparse_kv.hpp"

#include <slender/prefill/gemm.hpp>
#include <slender/prefill/moe_mmq.hpp>

namespace slender::ink2gpu {
namespace {

/// MR-7b.2 P1a: the prompt path's BF16 tile shapes.  `kPfMaxK` is the widest K any dense weight of this model reads
/// (the control block's `cat` is 2 * NE = 4,608), `kPfMaxRows` the largest N one product writes (q's and the gate's
/// 3,072), and `kPfWElems` the largest weight SENT as one tile - q and the output projection are each 3,072 x 2,304
/// values, so 14.2 MiB of BF16 is the whole weight budget (the control's `cat` input is wider but only 64 rows out, so
/// `n_out * n_in` is what has to fit, not the two maxima multiplied).
constexpr int kPfMaxK = 2 * NE;
constexpr int kPfMaxRows = 3072;
constexpr int64_t kPfWElems = (int64_t) 3072 * NE;
/// The width at which the batched GEMM beats the GEMV: below it a chunk is a decode-shaped problem and the GEMV wins.
///
/// MR-7b.2 P1b raised this from 8 to 32.  P1a measured the GEMM path LOSING at 10-13 columns (935-1,046 ms against the
/// oracle's 662-934 ms) because a chunk dequantizes every dense weight it sends, and that fixed cost is not repaid until
/// the chunk is wide; 32 is the first bucket of the 32-column chunking the prompt loop then uses, and every width below
/// it keeps the uninterrupted `gemv_f32` that P1a gated byte for byte.
constexpr int kPfGemmCols = 32;
/// MR-7b.2 P1b: the width at which the GROUPED Top-8 Situ MoE takes over from the per-job path.  A routed expert is a
/// dense `m x 2304 x 2304` FFN per bucket, so at 16 columns the smallest bucket (one token) is already a 16-row GEMM -
/// the tensor-core shape the grouped path exists for.  Below 16 columns (and under the GEMV oracle) the per-job path
/// stays, bit for bit.
constexpr int kPfMoeCols = 16;
/// The most experts one staging batch may hold (the plan's sub-batch ceiling), whatever the buffer could fit.
constexpr int kPfMaxBatch = 48;
constexpr int64_t kPfWsBytes = 32ll << 20;   ///< the cuBLAS workspace Gemm::init_external requires

int env_int(const char* name, int dflt) {
    const char* v = std::getenv(name);
    return (v && *v) ? std::atoi(v) : dflt;
}

std::atomic<const char*> g_open_phase{nullptr};

bool open_trace_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("SLENDER_INK2_OPEN_TRACE");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

void open_trace(const char* phase) {
    g_open_phase.store(phase, std::memory_order_release);
    if (open_trace_enabled()) {
        std::fprintf(stderr, "ink2gpu: [trace] %s\n", phase ? phase : "<none>");
        std::fflush(stderr);
    }
}

#if defined(_WIN32)
LONG WINAPI win32_open_exception_filter(EXCEPTION_POINTERS* ep) {
    const char* phase = g_open_phase.load(std::memory_order_acquire);
    const DWORD code = (ep && ep->ExceptionRecord) ? ep->ExceptionRecord->ExceptionCode : 0;
    const void* ip = (ep && ep->ExceptionRecord) ? ep->ExceptionRecord->ExceptionAddress : nullptr;
    char mod_path[MAX_PATH] = {};
    const char* mod_name = "<unknown>";
    unsigned long long rva = 0;
    HMODULE mod = nullptr;
    if (ip != nullptr &&
        GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCSTR>(ip), &mod) &&
        mod != nullptr) {
        rva = (unsigned long long) ((uintptr_t) ip - (uintptr_t) mod);
        if (GetModuleFileNameA(mod, mod_path, MAX_PATH) > 0) {
            const char* s1 = std::strrchr(mod_path, '\\');
            const char* s2 = std::strrchr(mod_path, '/');
            const char* slash = s1;
            if (s2 != nullptr && (slash == nullptr || s2 > slash)) slash = s2;
            mod_name = slash ? (slash + 1) : mod_path;
        }
    }
    const char* op_str = "N/A";
    unsigned long long fault_addr = 0;
    if (code == EXCEPTION_ACCESS_VIOLATION && ep && ep->ExceptionRecord &&
        ep->ExceptionRecord->NumberParameters >= 2) {
        const ULONG_PTR op = ep->ExceptionRecord->ExceptionInformation[0];
        op_str = (op == 0) ? "READ" : (op == 1) ? "WRITE" : (op == 8) ? "DEP" : "OTHER";
        fault_addr = (unsigned long long) ep->ExceptionRecord->ExceptionInformation[1];
    }
    std::fprintf(stderr,
                 "ink2gpu: FATAL Win32 exception 0x%08lX at %s+0x%llX (ip=0x%llX, op=%s, fault_addr=0x%llX) "
                 "during phase \"%s\"\n",
                 (unsigned long) code, mod_name, rva, (unsigned long long) (uintptr_t) ip, op_str, fault_addr,
                 phase ? phase : "<unknown>");
    std::fflush(stderr);
    return EXCEPTION_CONTINUE_SEARCH;
}

struct ScopedWin32CrashBreadcrumb {
    LPTOP_LEVEL_EXCEPTION_FILTER prev_ = nullptr;
    ScopedWin32CrashBreadcrumb() : prev_(SetUnhandledExceptionFilter(&win32_open_exception_filter)) {}
    ~ScopedWin32CrashBreadcrumb() {
        SetUnhandledExceptionFilter(prev_);
        g_open_phase.store(nullptr, std::memory_order_release);
    }
};
#endif

/// Stage 2 Prefill tile allocation plan (shared between `place_experts` budget reservation and `prefill_tiles_alloc`).
struct TileLayoutCfg {
    int64_t w_elems = kPfWElems;    ///< uint16 elements for `pf_w`
    int64_t x_elems = 0;            ///< uint16 elements for `pf_x`
    bool alloc_yh = true;           ///< allocate `pf_y` and `pf_h` (only needed for BF16 `moe_grouped`)
};

/// The prompt path's tile bytes: weight tile, activation tile, optional BF16 MoE tiles (`pf_y`/`pf_h`), and cuBLAS/fp4pf workspace.
int64_t prefill_tile_bytes(int max_cols, const TileLayoutCfg& cfg) {
    const int64_t c = std::max(1, max_cols);
    return cfg.w_elems * 2                                      // pf_w
           + cfg.x_elems * 2                                    // pf_x
           + (cfg.alloc_yh ? c * kPfMaxRows * 4 : 0)            // pf_y
           + (cfg.alloc_yh ? c * NFF * 2 : 0)                   // pf_h
           + kPfWsBytes;                                        // pf_ws
}

/// MR-7c P7a Part 2b: the fused MMQ prefill's scratch, at `max_cols` (the same expression `mmq_open` allocates).
///
/// `rows` is `max_cols * TOPK` - one row a (token, expert) job - and the padded image adds `max_cols` rows of slack for
/// the last bucket's tile.  The packing (`mmq_src`) and the dense product (`mmq_dense`) are what make this expensive at
/// a wide chunk, and they are why the reservation has to be taken before the experts are placed.
int64_t mmq_scratch_bytes(int max_cols, bool dense) {
    const int64_t c = std::max(1, max_cols);
    const int64_t rows = c * TOPK + c;                                   // + the tile slack
    const int64_t xq = (std::max)((int64_t) slender::prefill::mmq::q8_bytes(rows, NE),
                                  (int64_t) slender::prefill::mmq::q8_bytes(c, kPfMaxK));
    return xq
           + rows * 2 * NFF * 4                     // mmq_gu
           + rows * NFF * 4                         // mmq_h
           + (int64_t) slender::prefill::mmq::q8_bytes(rows, NFF)   // mmq_hq
           + rows * NE * 4                          // mmq_dn
           + (int64_t) (NEXP + 1) * 4               // mmq_bounds
           + (int64_t) (c * TOPK) * 4               // mmq_ids
           + (int64_t) 4 * NEXP * 4                 // mmq_tails
           + c * TOPK * NE * 4                      // mmq_src (the routed path's packing)
           + (dense ? c * kPfMaxRows * 4 : 0);      // mmq_dense (only the opt-in dense path uses it)
}



/// The widest activation chunk.  512 columns is 205 MiB of workspace at this model's buffer list, which fits the
/// plan's 512 MiB reserve; SLENDER_INK2_COLS raises it for a bench (a bigger workspace is a bigger allocation).
constexpr int kMaxColsDefault = 512;
constexpr int kMaxColsCeiling = 4096;
constexpr int kMaxBank = 4;   ///< the largest depth bank (ip % 6 == 0: ip = 0, 6, 12, 18 -> 4 entries)
/// The floor a full-attention slot is allocated with.  It grows by doubling, so it only has to cover what a run
/// actually reaches; 4,096 lets a 32K context's first growth land without a mid-chunk reallocation.
constexpr int kFullCapFloor = 4096;

/// The cells a run serves unless the command line says otherwise (--max-context's default).  The full-attention slots
/// grow with the sequence up to the run's context and no further: a state sized for the model's own ceiling (1M) grew
/// by doubling past what the run asked for and charged the growth to the VRAM left after the experts were placed.
constexpr int64_t kDefaultContext = 32768;

/// The engine's stream, for the free functions that have to name it (the dump helpers).  One engine, one stream.
cudaStream_t g_stream = nullptr;

/// a device buffer that grows to the largest request and is never shrunk
///
/// **The free before the regrow must wait for the engine's stream** (MR-7a): every reader is a kernel on a
/// `cudaStreamNonBlocking` stream, and `cudaFree` does not drain one.  MR-7b allocates every hot buffer at open, so
/// this only ever runs for a workspace the caller resized, never inside a step.
struct Dev {
    void* p = nullptr;
    size_t n = 0;
    cudaStream_t stream = nullptr;

    void* raw(size_t bytes, const char* who = "?") {
        if (bytes > n) {
            if (p) {
                if (stream) CK(cudaStreamSynchronize(stream));
                cudaFree(p);
            }
            if (cudaMalloc(&p, bytes) != cudaSuccess) {
                size_t famt = 0, famt_total = 0;
                cudaMemGetInfo(&famt, &famt_total);
                std::fprintf(stderr, "ink2gpu: %s: %zu bytes failed (%zu MiB free)\n", who, bytes, famt >> 20);
                std::exit(1);
            }
            n = bytes;
        }
        return p;
    }
    float* f(size_t floats, const char* who = "f") { return (float*) raw(floats * sizeof(float), who); }
    void release() {
        if (p) {
            if (stream) cudaStreamSynchronize(stream);
            cudaFree(p);
        }
        p = nullptr;
        n = 0;
    }
};

/// one weight tensor on the device: the file's bytes as they are, plus the geometry the GEMV needs
struct W {
    void* p = nullptr;
    size_t bytes = 0;
    int type = 0;
    int n_in = 0;
    int n_out = 0;

    void free_dev() {
        if (p) cudaFree(p);
        p = nullptr;
        bytes = 0;
    }
    bool present() const { return p != nullptr; }
    const float* f() const { return (const float*) p; }
};

/// one logical slot's decode state (the host's `SlotState`)
struct Slot {
    bool swa = true;
    int phys = 0;
    int cap = 0;                 ///< WINDOW on a local slot; grows on a full one
    void* ck = nullptr;          ///< kv_bytes(mode, KVROW, cap)
    void* cv = nullptr;
    float* hk = nullptr;         ///< [NCONV-1][KVROW] the K pre-conv history, most recent first
    float* hv = nullptr;
    float* hp = nullptr;         ///< [NCONV-1][NE] the attention output before attn_post_conv
    float* hm = nullptr;         ///< [NCONV-1][NE] the MoE output before ffn_post_conv
    int* filled_k = nullptr;
    int* filled_v = nullptr;
    int* filled_p = nullptr;
    int* filled_m = nullptr;
};

/// one physical block's weights
struct Block {
    int phys = -1;
    bool swa = true;
    W q, k, v, out, gate, rel;
    W qclip, relclip, relbias, sink, kconv, vconv;
    W postconv, ffnpostconv, ffnnorm, router, resq, ffnresq, attn_norm, bias;
    W qn, kn, vn, kconvp, vconvp;
    W proj;                        ///< P8: fused Q8_0 attention trunk (q|rel|gate|sink|k[|ktaps]|v[|vtaps])
    bool proj_fused = false;       ///< true when q/rel/gate/sink/k/v[/kconvp/vconvp] alias slices of `proj`
    W ctrl_down[4], ctrl_gain[4], ctrl_forget[4];
    bool has_ctrl = false;
    W gu_scale, dn_scale;          ///< the per-expert scale vectors (a W so they are freed with the rest)
    LayerExperts ex;               ///< MR-7b: where the expert pair lives
};

// P8 fused Q8_0 attention trunk row offsets (kProj = 8600 SWA / 8664 full)
constexpr int kTrunkOffQ = 0;
constexpr int kTrunkOffR = 3072;
constexpr int kTrunkOffGate = 3456;
constexpr int kTrunkOffSink = 6528;
constexpr int kTrunkProjQ = 6552;
constexpr int kTrunkOffKSwa = 6552;
constexpr int kTrunkOffVSwa = 7576;
constexpr int kTrunkProjSwa = 8600;
constexpr int kTrunkOffKFull = 6552;
constexpr int kTrunkOffKTaps = 7576;
constexpr int kTrunkOffVFull = 7608;
constexpr int kTrunkOffVTaps = 8632;
constexpr int kTrunkProjFull = 8664;
constexpr int kTrunkProjKVFull = 1056;

/// the working set of one application, all column-per-token
///
/// **MR-7c P7a: two of these buffers are ALIASED into one region.**  `split_work` used to lay every buffer out end to
/// end, so the workspace was the sum of all of them - 1,072 MiB at a 2,048-column chunk, which is 769 MiB more than the
/// 512-column chunk and is what stopped a wider chunk from fitting beside the resident experts on a 16 GB card.
///
/// The buffers divide into two sets that are never live at the same time, because the attention block ends before the
/// FFN's routed experts start being written:
///
///   * **attention-only** (dead once `apply` has read `w.wo`): `proj`, `proj2`, `attn`, `gate`, `k`, `v`, `xk`, `xv`,
///     `r`, `dyn`, `sink`, `wo`, `post`, `cat`, `g64`, `gain`, `forget`, `tmp`
///   * **FFN/MoE-only** (first written by `ffn_inp`/`cur2`/`router`/`parts`): `ffn_inp`, `cur2`, `router`, `moe`,
///     `ffn_out`, `res`, `parts`
///
/// `cur`, `inp_sa`, `inputs`, `msg`, `msg_in`, `xi` and `q4` span both (the residual, the depth bank, the norms, the
/// control block's input and the message queries) and stay their own allocations.  The union is taken large enough for
/// either set, so the second one starts at the same `base` - see `Work::alias_floats`.  Every accessor keeps its own
/// name, so no kernel call site changes; the gate proves the reuse is safe by comparing a width at which both sets
/// fit against the un-aliased layout.
struct Work {
    float* cur;
    float* inp_sa;
    float* inputs;
    float* msg;
    float* msg_in;
    float* xi;
    float* ctrl_scratch; ///< non-null under compact layout: 1*NE*c scratch for fused decode/verify control_bf16_fused
    float* proj;
    float* proj2;
    float* attn;      ///< attention-only set: aliased
    float* gate;      ///< attention-only set: aliased
    float* k;         ///< attention-only set: aliased
    float* v;         ///< attention-only set: aliased
    float* xk;        ///< attention-only set: aliased
    float* xv;        ///< attention-only set: aliased
    float* r;         ///< attention-only set: aliased
    float* dyn;       ///< attention-only set: aliased
    float* sink;      ///< attention-only set: aliased
    float* wo;        ///< attention-only set: aliased
    float* post;      ///< attention-only set: aliased (== ffn_inp when !no_alias)
    float* ffn_inp;   ///< FFN/MoE-only set: aliased
    float* cur2;      ///< FFN/MoE-only set: aliased
    float* router;    ///< FFN/MoE-only set: aliased
    float* moe;       ///< FFN/MoE-only set: aliased
    float* ffn_out;   ///< FFN/MoE-only set: aliased (== cur2 when !no_alias)
    float* res;       ///< FFN/MoE-only set: aliased (== parts when !no_alias)
    float* cat;
    float* g64;
    float* gain;
    float* forget;
    float* tmp;
    float* q4;
    float* parts;     ///< FFN/MoE-only set: aliased
    int32_t* ids;
    float* weights;
    float* logits;
};

/// Single source of truth for workspace compaction (shared by `place_experts` budget & `ensure_work`/`split_work`).
struct WorkLayoutCfg {
    bool no_alias = false;      ///< SLENDER_INK2_NO_WORK_ALIAS=1 (un-aliased oracle)
    bool compact_ctrl = false;  ///< fused_decode && !dump_enabled() && !no_alias (`control_into` unreachable)
    int parts_mode = 0;         ///< 0 = FP32 (8*NE*c), 1 = sm_120a FP16 (4*NE*c), 2 = sm_89 FP16+H (6*NE*c)
};

size_t parts_floats(int c, const WorkLayoutCfg& cfg) {
    if (cfg.no_alias || cfg.parts_mode == 0 || c < kPfMoeCols) {
        return (size_t) TOPK * (size_t) NE * (size_t) c;                  // 8 * NE * c (FP32)
    }
    if (cfg.parts_mode == 1) {
        // sm_120a: fp4pf writes non-overlapping h_f16 [n_jobs][NFF] and parts_f16 [n_jobs][NE] uint16 = 4*NE*c floats.
        // Also >= 8 * TOPK * NE for c >= 16 (and >= 4*NE*c for cat/gain/forget if ever touched).
        return (std::max)((size_t) 8 * TOPK * NE, (size_t) (TOPK / 2) * (size_t) NE * (size_t) c);
    }
    // sm_89 (parts_mode == 2): parts_f16 [n_jobs][NE] + h_f16_hi [n_jobs][NFF] uint16 = 6*NE*c floats.
    return (size_t) (TOPK / 2) * (size_t) (NE + NFF) * (size_t) c;
}

/// floats of the attention-only set at `c` columns (the alias region's first half)
size_t attn_only_floats(int c, const WorkLayoutCfg& cfg) {
    return (size_t) c * (
        (size_t) 3072                         // proj (Q)
        + (size_t) (NHEADS * RELLEN)          // proj2 (R: 384, shrunk from 3072)
        + (size_t) (NHEADS * HD)              // attn (3072)
        + (size_t) (NHEADS * HD)              // gate (3072)
        + (size_t) 4 * KVROW                  // k, v, xk, xv (4096)
        + (size_t) (NCONV * NKVH)             // r (verify dyn_v: 32, shrunk from 384)
        + (size_t) (NCONV * NKVH)             // dyn (dyn_k: 32)
        + (size_t) NHEADS                     // sink (24)
        + (size_t) NE                         // wo (2304)
        + (cfg.no_alias ? (size_t) NE : 0u)   // post (aliases ffn_inp when !no_alias)
    );
}
size_t moe_only_base_floats(int c, const WorkLayoutCfg& cfg) {
    // ffn_inp, cur2, moe (+ ffn_out, res only when no_alias; else ffn_out==cur2, res==parts) + router
    return (size_t) c * ((cfg.no_alias ? 5u : 3u) * (size_t) NE + (size_t) NEXP);
}
size_t moe_only_floats(int c, const WorkLayoutCfg& cfg) {
    return moe_only_base_floats(c, cfg) + parts_floats(c, cfg);
}
/// the workspace one application needs (in floats)
size_t work_floats(int c, const WorkLayoutCfg& cfg) {
    const size_t cu = (size_t) c;
    const size_t alias_len = cfg.no_alias
        ? (attn_only_floats(c, cfg) + moe_only_floats(c, cfg))
        : std::max(attn_only_floats(c, cfg), moe_only_floats(c, cfg));
    // Persistent (non-aliased) NE-wide slabs:
    //   no_alias:     cur(1) + inp_sa(1) + inputs(3) + xi(3) + msg(4) + cat/gain/forget(4) + tmp(1) = 17*NE*c
    //   !compact_ctrl:cur(1) + inputs(3) + xi(3) + msg(4)                                           = 11*NE*c
    //   compact_ctrl: cur(1) + msg[3](1)  [inputs/xi at alias+0, msg[0..2] at alias tail!]          =  2*NE*c
    const size_t ne_slabs = cfg.no_alias ? 17u : (cfg.compact_ctrl ? 2u : 11u);
    return ne_slabs * (size_t) NE * cu
           + (size_t) 64 * cu                    // g64
           + (size_t) 4 * NE                     // q4
           + (size_t) 2 * TOPK * cu              // ids, weights
           + (size_t) (N_VOCAB_UNPADDED + 256)   // logits
           + alias_len;
}

Work split_work(float* base, int c, const WorkLayoutCfg& cfg) {
    const size_t cu = (size_t) c;
    Work w{};
    auto take = [&](size_t count) {
        float* p = base;
        base += count;
        return p;
    };
    w.cur = take((size_t) NE * cu);
    w.inp_sa = cfg.no_alias ? take((size_t) NE * cu) : w.cur;
    if (!cfg.compact_ctrl) {
        w.inputs = take((size_t) 3 * NE * cu);
        w.msg = take((size_t) 4 * NE * cu);
        w.msg_in = w.msg + (size_t) 3 * NE * cu;
        w.xi = take((size_t) 3 * NE * cu);
    }
    // ---- the alias region: attention-only vs FFN/MoE-only (including `parts` at the FFN tail) ----
    float* alias = base;
    const size_t alias_len = cfg.no_alias
        ? (attn_only_floats(c, cfg) + moe_only_floats(c, cfg))
        : std::max(attn_only_floats(c, cfg), moe_only_floats(c, cfg));
    base += alias_len;
    // Under `compact_ctrl` (`fused_decode && !dump_enabled() && !no_alias`):
    //   - `w.k/v/attn/wo` occupy [0 .. 7424*c), NOT written until after `w.inputs`/`w.xi` are read.
    //   - `w.proj..w.r` occupy [7424*c .. 16088*c), strictly disjoint from `w.inputs` [0 .. 6912*c).
    //   - `w.msg[3]` (`msg3_slot`) sits immediately AFTER `alias` ([alias_len .. alias_len + 2304*c)), surviving
    //     attention completely, while `w.msg[0..2]` sits at `[alias_len - 6912*c .. alias_len)` (start >= 9344*c,
    //     strictly disjoint from `w.inputs` [0..6912*c) AND `w.ctrl_scratch` [6912*c..9216*c)!).
    float* a = alias;
    if (cfg.compact_ctrl) {
        w.k     = a; a += (size_t) KVROW * cu;            // [0      .. 1024*c)
        w.v     = a; a += (size_t) KVROW * cu;            // [1024*c .. 2048*c)
        w.attn  = a; a += (size_t) NHEADS * HD * cu;      // [2048*c .. 5120*c)
        w.wo    = a; a += (size_t) NE * cu;               // [5120*c .. 7424*c)
        w.proj  = a; a += (size_t) 3072 * cu;             // [7424*c .. 10496*c)
        w.proj2 = a; a += (size_t) NHEADS * RELLEN * cu;  // [10496*c.. 10880*c)
        w.gate  = a; a += (size_t) NHEADS * HD * cu;      // [10880*c.. 13952*c)
        w.sink  = a; a += (size_t) NHEADS * cu;           // [13952*c.. 13976*c)
        w.xk    = a; a += (size_t) KVROW * cu;            // [13976*c.. 15000*c)
        w.xv    = a; a += (size_t) KVROW * cu;            // [15000*c.. 16024*c)
        w.dyn   = a; a += (size_t) NCONV * NKVH * cu;     // [16024*c.. 16056*c)
        w.r     = a; a += (size_t) NCONV * NKVH * cu;     // [16056*c.. 16088*c)
        float* msg3 = take((size_t) NE * cu);
        w.msg = msg3 - (size_t) 3 * NE * cu;
        w.msg_in = msg3;
        w.inputs = alias;
        w.xi = alias;
        w.ctrl_scratch = alias + (size_t) 3 * NE * cu;
    } else {
        w.proj  = a; a += (size_t) 3072 * cu;
        w.proj2 = a; a += (size_t) NHEADS * RELLEN * cu;
        w.attn  = a; a += (size_t) NHEADS * HD * cu;
        w.gate  = a; a += (size_t) NHEADS * HD * cu;
        w.k     = a; a += (size_t) KVROW * cu;
        w.v     = a; a += (size_t) KVROW * cu;
        w.xk    = a; a += (size_t) KVROW * cu;
        w.xv    = a; a += (size_t) KVROW * cu;
        w.r     = a; a += (size_t) NCONV * NKVH * cu;
        w.dyn   = a; a += (size_t) NCONV * NKVH * cu;
        w.sink  = a; a += (size_t) NHEADS * cu;
        w.wo    = a; a += (size_t) NE * cu;
        if (cfg.no_alias) {
            w.post = a; a += (size_t) NE * cu;
        }
        w.ctrl_scratch = nullptr;
    }
    // The FFN/MoE set starts over at `alias`, with `parts` at its tail (strictly disjoint from ffn_inp..router).
    float* m = alias;
    if (cfg.no_alias) m += attn_only_floats(c, cfg);
    w.ffn_inp = m; m += (size_t) NE * cu;
    w.cur2    = m; m += (size_t) NE * cu;
    w.moe     = m; m += (size_t) NE * cu;
    if (cfg.no_alias) {
        w.ffn_out = m; m += (size_t) NE * cu;
        w.res     = m; m += (size_t) NE * cu;
    }
    w.router  = m; m += (size_t) NEXP * cu;
    w.parts   = m; m += parts_floats(c, cfg);
    if (!cfg.no_alias) {
        w.post    = w.ffn_inp;  // disjoint from w.wo (starts at >= 5120*c > 2304*c)
        w.ffn_out = w.cur2;     // cur2 is dead after moe_apply
        w.res     = w.parts;    // parts is dead after moe_apply
    }
    // ---- the rest ----
    if (cfg.no_alias) {
        w.cat    = take((size_t) 2 * NE * cu);
        w.gain   = take((size_t) NE * cu);
        w.forget = take((size_t) NE * cu);
        w.tmp    = take((size_t) NE * cu);
    } else {
        w.cat    = w.parts;
        w.gain   = w.parts + (size_t) 2 * NE * cu;
        w.forget = w.parts + (size_t) 3 * NE * cu;
        w.tmp    = w.moe;       // moe is dead during control_into(j=3) and head_body/head_row
    }
    w.g64     = take((size_t) 64 * cu);
    w.q4      = take((size_t) 4 * NE);
    w.ids     = (int32_t*) take((size_t) TOPK * cu);
    w.weights = take((size_t) TOPK * cu);
    w.logits  = take((size_t) N_VOCAB_UNPADDED);
    return w;
}

// ---------------------------------------------------------------------------------------------------------------
// M2: the decode step ledger, behind SLENDER_INK2_PROFILE=1.
//
// Default off.  When off, every entry point below returns on the first `if (!on)`, so a step issues exactly the same
// launches, copies and synchronizes with exactly the same arguments as the build before this change - the gate proves
// it byte for byte (m0-p1.bin vs the default-off p1 dump).
//
// When on, the step is bracketed by CUDA events at category granularity: each zone records an event at its start and
// its end, and the ledger sums `end - start` per category.  The categories are the plan's M2 rows:
//
//   dense    the resident dense GEMVs (q, k, v, rel, sink, gate, wo) and the two conv projections
//   moe_res  the resident (VRAM) MoE: build-jobs, gu/situ/down, and the combines
//   pin_copy the pinned layers' PCIe staging: the job read-back (a host round trip) and the per-expert H2D copies
//   pin_comp the pinned layers' GPU work on the staged copies
//   attn_swa / attn_full  the 40 sliding-window slots and the 8 full-attention slots, kv_store + attention
//   mix      mix_states and the control block
//   conv     the short convs and the post-convs
//   elem     rmsnorm/rmsplain, clips, sigmoid_mul, add_inplace, hist pushes, the D2D copies and the residual adds
//   head     the output head (its own mix_states, rmsnorm, GEMV, softcap and the logits read-back)
//
// Anything the events do not cover is the host gap: launch cost, the driver, and whatever the host does between two
// kernels.  The ledger prints it as `host`, with the exact launch count and the exact stream-synchronize count a step,
// so the two disagreeing launch-cost figures in the plan get settled by a measurement rather than by a guess.
//
// Event overhead: two event records a zone, ~310 zones a step -> ~620 records, a few hundred ns each.  That is under a
// millisecond on an 87 ms step and it is disclosed, not subtracted.
enum ProfCat : int {
    PC_DENSE = 0, PC_MOE_RES, PC_PIN_COPY, PC_PIN_COMP, PC_ATTN_SWA, PC_ATTN_FULL, PC_MIX, PC_CONV, PC_ELEM,
    PC_HEAD, PC_COUNT
};

const char* prof_name(int c) {
    switch (c) {
    case PC_DENSE: return "dense_gemv";
    case PC_MOE_RES: return "moe_resident";
    case PC_PIN_COPY: return "pinned_pcie";
    case PC_PIN_COMP: return "pinned_compute";
    case PC_ATTN_SWA: return "attn_swa40";
    case PC_ATTN_FULL: return "attn_full8";
    case PC_MIX: return "mix_states";
    case PC_CONV: return "convs";
    case PC_ELEM: return "elementwise";
    case PC_HEAD: return "head";
    default: return "?";
    }
}

/// The process's one ledger.  One engine, one stream, one step at a time - the same assumption the forward already makes.
///
/// Zones nest (the head contains a mix_states; the control block contains three GEMVs), so the stack is LIFO for the
/// *open* order - but every zone gets its OWN event pair.  Sequential siblings would otherwise reuse the same slot, and
/// the second zone's start record would overwrite the first zone's end record on the same stream, leaving the first's
/// start matched to a later end (which is how a first attempt read 0.000 ms for everything).  `zones` is the current
/// step's stack depth; `next` is the next free slot, never reused inside a step.
struct Prof {
    bool on = false;
    static constexpr int kMaxZones = 1024;
    cudaEvent_t ev[kMaxZones * 2] = {};
    int kind[kMaxZones] = {};        ///< the category of slot z, whose events are ev[2z] (start) and ev[2z+1] (end)
    int zones = 0;                   ///< the current step's stack depth (LIFO)
    int next = 0;                    ///< the next free event slot in this step (never reused)
    int created = 0;
    cudaEvent_t step_a = nullptr, step_b = nullptr;
    uint64_t launches_prev = 0;
    uint64_t drains = 0;             ///< cudaStreamSynchronize calls inside the step
    uint64_t steps = 0;
    uint64_t zones_total = 0;        ///< zone opens over every step (the printed mean)
    uint64_t prefill_chunks = 0;     ///< forward() calls that were prompt chunks, not decode steps (reported, not timed)
    double acc[PC_COUNT] = {};
    double wall = 0;
    uint64_t launches = 0;
    int truncated = 0;               ///< zones dropped because the pool ran out (reported, never silently)

    bool ensure() {
        if (created == 0 && !init()) return false;
        return true;
    }
    bool init();
    void reset() {
        zones = 0;
        next = 0;
        drains = 0;
        launches_prev = ink2_launch_count();
        step_a = ev[0];
    }
    int open_zone(int cat) {
        if (!on) return -1;
        if (next >= kMaxZones) { ++truncated; return -1; }
        const int slot = next++;
        kind[slot] = cat;
        cudaEventRecord(ev[slot * 2], g_stream);
        ++zones;
        ++zones_total;
        return slot;
    }
    void close_zone(int slot) {
        if (!on || slot < 0 || slot >= next) return;
        cudaEventRecord(ev[slot * 2 + 1], g_stream);
        --zones;
    }
    void close_step(cudaStream_t s) {
        if (!on) return;
        cudaEventRecord(step_b, s);
        cudaStreamSynchronize(s);
        const int n = std::min(next, kMaxZones);
        for (int z = 0; z < n; ++z) {
            float ms = 0;
            if (cudaEventElapsedTime(&ms, ev[z * 2], ev[z * 2 + 1]) == cudaSuccess) acc[kind[z]] += ms;
        }
        float wms = 0;
        if (cudaEventElapsedTime(&wms, step_a, step_b) == cudaSuccess) wall += wms;
        const uint64_t now = ink2_launch_count();
        launches += now - launches_prev;
        launches_prev = now;
        ++steps;
    }
};

Prof g_prof;

bool Prof::init() {
    for (int i = 0; i < kMaxZones * 2; ++i) {
        if (cudaEventCreate(&ev[i]) != cudaSuccess) return false;
        ++created;
    }
    if (cudaEventCreate(&step_a) != cudaSuccess || cudaEventCreate(&step_b) != cudaSuccess) return false;
    return true;
}

/// Does a zone open right now?  Set per chunk in `forward` (a decode step only).  A plain bool, so a prefill chunk
/// pays one test a zone and no event record.
bool g_zone = false;

/// One zone, in the sense of the ledger: records its category's span.  A no-op when profiling is off, when the chunk is
/// a prefill chunk rather than a decode step, and on close if the pool was full when it opened (that step is reported
/// as truncated).
struct ProfZone {
    int slot;
    explicit ProfZone(int c) : slot(g_zone ? g_prof.open_zone(c) : -1) {}
    ~ProfZone() { g_prof.close_zone(slot); }
};

/// The stream synchronize the profile counts.  Every drain inside the step goes through here so the count is exact
/// rather than estimated; when profiling is off it is the same `cudaStreamSynchronize` it always was.
void sync_counted(cudaStream_t s) {
    if (g_prof.on) ++g_prof.drains;
    CK(cudaStreamSynchronize(s));
}

/// Read `bytes` back to the host, ordered against the engine's own stream.
///
/// **`cudaMemcpy` is not enough here.**  The engine runs on a NON-BLOCKING stream, and a plain `cudaMemcpy` only
/// interleaves with the legacy default stream.  MR-7b keeps host reads to the logits (and a dump), so this is not in a
/// step's hot path.
void read_back(void* dst, const void* src, size_t bytes, cudaStream_t s) {
    CK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, s));
    sync_counted(s);   // a drain: counted by the M2 ledger
}

/// out[i] = scales[idx[i]] for the routed-expert scale gather (see gather_scales)
__global__ void gather_scales_kernel(float* __restrict__ out, const float* __restrict__ scales,
                                     const int* __restrict__ idx, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = scales[idx[i]];
}

/// One GATHER of `nj` per-expert scales out of a 128-entry device array into a device buffer: `d_out[i] = scales[idx[i]]`.
/// One kernel and ONE read-back, instead of `nj` read-backs and `nj` synchronizes (the NVFP4 layers 0..19 route eight
/// experts a token, so that was 16 synchronizes a layer).
void gather_scales(float* d_out, const float* scales, const std::vector<int>& idx, int nj, cudaStream_t s) {
    static int* d_idx = nullptr;
    static size_t cap = 0;
    if ((size_t) nj > cap) {
        if (d_idx) cudaFree(d_idx);
        CK(cudaMalloc(&d_idx, sizeof(int) * (size_t) (nj > 0 ? nj : 1)));
        cap = (size_t) nj;
    }
    CK(cudaMemcpyAsync(d_idx, idx.data(), sizeof(int) * (size_t) nj, cudaMemcpyHostToDevice, s));
    gather_scales_kernel<<<1, 128, 0, s>>>(d_out, scales, d_idx, nj);
}

void dump_tensor_col(const char* what, int il, const float* p, int rows, int ncols, int col, cudaStream_t s) {
    static std::vector<float> host;
    host.resize((size_t) rows * (size_t) ncols);
    read_back(host.data(), p, sizeof(float) * host.size(), s);
    char name[48];
    std::snprintf(name, sizeof name, "%02d_%s", il, what);
    for (int c = 0; c < ncols; ++c)
        ink2::dump_put_col(name, rows, col + c, host.data() + (size_t) c * (size_t) rows);
}

/// A RANK-major device tensor: element (r, c) at `r * ncols + c`.  The router's `ids` and `weights` are the only
/// tensors in this forward with that layout (`router_topk` writes ids[r*ncols + col], `moe_build_jobs` reads it back
/// the same way); everything else is column-major and goes through `dump_tensor_col`.
void dump_tensor_rank_col(const char* what, int il, const float* p, int rows, int ncols, int col, cudaStream_t s) {
    static std::vector<float> host;
    host.resize((size_t) rows * (size_t) ncols);
    read_back(host.data(), p, sizeof(float) * host.size(), s);
    char name[48];
    std::snprintf(name, sizeof name, "%02d_%s", il, what);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < ncols; ++c)
            ink2::dump_put_col(name, rows, col + c, host.data() + (size_t) r * (size_t) ncols + (size_t) c);
}

/// A stack of `nblk` matrices that share one column stride: element (blk, row, col) lives at
/// `blk * rows * ncols + col * rows + row`.  `mix_attn` (3 blocks), `ctrl_attn` (3) and `messages` (4) are the
/// tensors shaped this way; the dump file holds them as `[nblk * rows][cols]`, so block `b` starts at row `b * rows`.
void dump_tensor_blocks_col(const char* what, int il, const float* p, int rows, int nblk, int ncols, int col,
                            cudaStream_t s) {
    static std::vector<float> host;
    char name[48];
    std::snprintf(name, sizeof name, "%02d_%s", il, what);
    // one block at a time: block b occupies `rows * ncols` floats starting at `b * rows * ncols`
    host.resize((size_t) rows * (size_t) ncols);
    std::vector<float> one((size_t) rows);
    for (int b = 0; b < nblk; ++b) {
        read_back(host.data(), p + (size_t) b * (size_t) rows * (size_t) ncols,
                  sizeof(float) * (size_t) rows * (size_t) ncols, s);
        for (int c = 0; c < ncols; ++c) {
            const float* src = host.data() + (size_t) c * (size_t) rows;
            for (int i = 0; i < rows; ++i) one[(size_t) i] = src[i];
            ink2::dump_put_col_at(name, rows, b * rows, col + c, one.data());
        }
    }
}

void dump_tensor_i32_col(const char* what, int il, const int32_t* p, int rows, int ncols, int col, cudaStream_t s) {
    static std::vector<int32_t> host;
    host.resize((size_t) rows * (size_t) ncols);
    read_back(host.data(), p, sizeof(int32_t) * host.size(), s);
    char name[48];
    std::snprintf(name, sizeof name, "%02d_%s", il, what);
    // The device buffers are COLUMN-major: element (r, c) is at r * ncols + c (the router writes ids[r*ncols + col],
    // moe_build_jobs reads the same).  The dump file is [rows][tokens], so element (r, col + c) goes to
    // index r * nt + (col + c) - a contiguous per-row slice - not to a contiguous run of `rows` from this pointer.
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < ncols; ++c)
            ink2::dump_puti_col(name, rows, col + c, host.data() + (size_t) r * (size_t) ncols + (size_t) c);
}

void dump_tensor_plain(const char* what, const float* p, int rows, int ncols, int col, cudaStream_t s) {
    static std::vector<float> host;
    host.resize((size_t) rows * (size_t) ncols);
    read_back(host.data(), p, sizeof(float) * host.size(), s);
    for (int c = 0; c < ncols; ++c) ink2::dump_put_col(what, rows, col + c, host.data() + (size_t) c * (size_t) rows);
}

/// MR-7b: gather the jobs' experts out of a pinned pair into a compact staging layout, one region a job.  UVA: the
/// device reads the host arena directly, so this is one launch and no host round trip.
/// Gather the jobs' experts out of a pinned pair into a compact staging layout: one EXPERT's slice a job (the layer's
/// tensor holds NEXP of them), so `stride` is the per-expert byte count, not the tensor's size.
[[maybe_unused]] __global__ void moe_stage_jobs_kernel(const unsigned char* __restrict__ host_gu,
                                      const unsigned char* __restrict__ host_dn, size_t gu_expert_bytes,
                                      size_t dn_expert_bytes, const float* __restrict__ s_gu,
                                      const float* __restrict__ s_dn, const ExpertJob* __restrict__ jobs, int n_jobs,
                                      unsigned char* __restrict__ stage_gu, unsigned char* __restrict__ stage_dn,
                                      float* __restrict__ stage_sgu, float* __restrict__ stage_sdn,
                                      ExpertJob* __restrict__ compact) {
    const int jb = blockIdx.y;
    if (jb >= n_jobs) return;
    const int e = jobs[jb].expert;
    unsigned char* dgu = stage_gu + (size_t) jb * gu_expert_bytes;
    unsigned char* ddn = stage_dn + (size_t) jb * dn_expert_bytes;
    const unsigned char* sgu = host_gu + (size_t) e * gu_expert_bytes;
    const unsigned char* sdn = host_dn + (size_t) e * dn_expert_bytes;
    // 16 bytes a step when both sides are 16-byte aligned (they are: cudaMalloc's base and expert strides computed
    // from 34/176-byte blocks are not always, so the tail and any misaligned start fall back to a byte copy)
    const size_t stride = (size_t) blockDim.x * 16;
    const bool aligned = (((uintptr_t) dgu | (uintptr_t) sgu | (uintptr_t) ddn | (uintptr_t) sdn) & 15u) == 0;
    if (aligned) {
        for (size_t i = (size_t) blockIdx.x * stride + threadIdx.x * 16; i + 16 <= gu_expert_bytes; i += stride * gridDim.x)
            *(uint4*) (dgu + i) = *(const uint4*) (sgu + i);
        for (size_t i = (size_t) blockIdx.x * stride + threadIdx.x * 16; i + 16 <= dn_expert_bytes; i += stride * gridDim.x)
            *(uint4*) (ddn + i) = *(const uint4*) (sdn + i);
    } else {
        const size_t bs = (size_t) blockDim.x * gridDim.x;
        for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < gu_expert_bytes; i += bs) dgu[i] = sgu[i];
        for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < dn_expert_bytes; i += bs) ddn[i] = sdn[i];
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        ExpertJob j = jobs[jb];
        j.expert = jb;                       // the compact index the kernels then read
        compact[jb] = j;
        stage_sgu[jb] = s_gu ? s_gu[e] : 1.0f;
        stage_sdn[jb] = s_dn ? s_dn[e] : 1.0f;
    }
}

int g_dump_base = 0;
[[maybe_unused]] int g_dump_nt = 0;



}  // namespace

// =================================================================================================================
// The device model
// =================================================================================================================
struct GpuModel::Impl {
    const slender::GgufModel* gm = nullptr;
    const slender::inkling2native::NativeSource* ns = nullptr;
    std::vector<uint8_t> load_scratch;  ///< reusable single-tensor buffer for streaming NativeSource loads (freed after open)
    std::vector<Block> blocks;
    W emb, head, tok_norm, out_res_q, out_norm, res_q, res_kv;
    void* emb_host = nullptr;        ///< P8: page-locked host embedding (`emb.p` is its mapped device alias: 0 MiB VRAM)
    float* d_trunk_out = nullptr;    ///< P8: decode fused trunk output [kTrunkProjFull] (34 KiB)
    void* d_dec_q8 = nullptr;        ///< P8 Step 2: fused decode Q8_1 scratch (3x NE + 1x 3072)
    size_t dec_q8_ne_stride = 0;
    bool fused_decode = true;        ///< P8 Step 2: fused glue + NVFP4 MoE (SLENDER_INK2_NVFP4_REF=1 disables)
    std::vector<Slot> slots;
    ResidencyMap res;

    Dev d_work, d_bank, d_keep;
    Work work;
    WorkLayoutCfg work_cfg{};
    TileLayoutCfg tile_cfg{};
    int work_cols = 0;
    size_t bank_cols = 0;
    float* bank_buf[kMaxBank] = {};
    float** bank_ptrs = nullptr;
    int bank_n = 0;

    cudaStream_t stream = nullptr;
    size_t dense_bytes = 0, state_bytes = 0, workspace_bytes = 0;
    int64_t pos = 0;
    int64_t ctx = kDefaultContext;   ///< the run's --max-context: the growth bound of the full-attention slots
    bool msg_on = false;
    int kv_mode = KV_MODE_Q8;
    int max_cols = kMaxColsDefault;

    float* prev_bank_cols[kMaxBank] = {};
    float** bank_prev_ptrs = nullptr;
    /// MR-7b's per-step device scratch: the router's picks, the job array, and (for a pinned layer) one compact
    /// staging region a job.  Allocated at open, sized for the widest chunk, so no step allocates.
    int32_t* d_ids = nullptr;
    float* d_weights = nullptr;
    ExpertJob* d_jobs = nullptr;
    ExpertJob* d_jobs_c = nullptr;
    unsigned char* st_gu = nullptr;
    unsigned char* st_dn = nullptr;
    float* st_sgu = nullptr;
    float* st_sdn = nullptr;
    int32_t* d_pos = nullptr;
    int32_t* d_tok = nullptr;   ///< [max_cols] the chunk's token ids
    size_t stage_gu_cap = 0, stage_dn_cap = 0;
    int stage_jobs = 0;
    int stage_tokens = 1;       ///< whole tokens a sub-batch of the staging region may hold

    // MR-7b.2 P1a: the prompt path's tensor-core GEMMs.  `gemm` is cuBLAS over caller-owned buffers (init_external), so
    // it allocates nothing itself; `pf_w` and `pf_x` are the ONE BF16 weight tile and activation tile a chunk reuses for
    // every projection (a weight is dequantized again per chunk, never cached across chunks), and `pf_y` is the FP32
    // product.  32 MiB of cuBLAS workspace + 32 MiB of tiles = the 64 MiB the budget holds back before residency.
    slender::prefill::Gemm gemm;
    void* pf_arena = nullptr;   ///< Queue 3 Task 3.3: single contiguous prompt tile arena (lent to ExpertCache in decode)
    size_t pf_arena_bytes = 0;
    uint16_t* pf_w = nullptr;   ///< [kPfMaxRows][kPfMaxK] BF16: the largest weight the dense path sends (in pf_arena)
    uint16_t* pf_x = nullptr;   ///< [max_cols][kPfMaxK] BF16: the chunk's activations (in pf_arena)
    float* pf_y = nullptr;      ///< [max_cols][kPfMaxN] FP32: the product, one projection at a time (in pf_arena)
    void* pf_ws = nullptr;      ///< the cuBLAS/fp4pf workspace (in pf_arena)
    size_t pf_ws_bytes = 0;
    int64_t pf_bytes = 0;       ///< the whole tile + workspace reservation
    bool gemv_prefill = false;  ///< SLENDER_INK2_GEMV_PREFILL=1: every width takes the exact GEMV path (the oracle)
    bool gemm_failed = false;   ///< a Gemm call failed once: every later projection takes the GEMV path
    // MR-7b.2 P1b: the grouped Top-8 Situ MoE's tail (the down product's BF16 [m][NFF] tile) and its host bucket arrays.
    // `pf_h` is the ONE tile the whole prompt path reuses - 512 x 1,152 BF16 = 1.125 MiB, inside `pf_y`'s page budget
    // algebra (the tiles' worst case is 14.2 + 4.7 + 6.3 MiB, and the placement held those back).
    uint16_t* pf_h = nullptr;   ///< [max_cols][NFF] BF16: the Situ output, the down GEMM's X
    /// The router's picks, bucket-sorted, uploaded once a layer (one round trip): `tok_idx` a token, `tok_w` its weight.
    int32_t* pf_tok = nullptr;     ///< [max_cols * TOPK] device: the bucket's token, expert-major
    float* pf_tokw = nullptr;      ///< [max_cols * TOPK] device: the same token's router weight
    std::vector<int32_t> pf_tok_h;   ///< the host bucket arrays (resized at open, never inside a chunk)
    std::vector<float> pf_tokw_h;
    std::vector<int32_t> pf_ids_h;   ///< the router read-back, `ids[r*ncols + t]`
    std::vector<float> pf_wts_h;     ///< the router read-back, `weights[r*ncols + t]`
    std::vector<int> pf_counts;      ///< [NEXP] tokens a expert in the current layer
    std::vector<int> pf_off;         ///< [NEXP] the first bucket slot of an expert
    std::vector<int> pf_fill;        ///< [NEXP] the next free slot of an expert, while bucketing
    std::vector<int> pf_active;      ///< [NEXP] the experts with at least one token, ascending
    /// MR-7b.2 P1b: the pinned layers' staging - ONE copy stream, two events a buffer.  `pf_armed[b]` is the host mirror
    /// of "ev_done[b] has been recorded and not yet waited on", because waiting on a never-recorded event orders
    /// nothing and crossing a layer's teardown on a stale event would be a bug, not a wait.
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t ev_copied[2] = {nullptr, nullptr};
    cudaEvent_t ev_done[2] = {nullptr, nullptr};
    bool pf_armed[2] = {false, false};
    int staged_phys = -1;       ///< Stage 2 Prefill: pinned physical layer currently staged/in-flight in `res.stage(0)`
    bool staged_inflight = false;
    bool grouped_ok = false;    ///< the grouped path's buffers exist (the per-job path otherwise)
    bool moe_grouped_on = true;  ///< SLENDER_INK2_MOE_NOGROUP=1: the per-job MoE path only (the grouped path's oracle)
    bool fp4_prefill_on = true;  ///< MR-7c P8 Step 3: 2-term NVFP4 grouped MoE prefill (SLENDER_INK2_NO_FP4_PREFILL=1 off)
    bool fp4_prefill_f16 = false; ///< SLENDER_INK2_FP4_PREFILL_F16=1: force portable sm_89 mma.f16 fallback
    bool q8_gemm_on = true;      ///< Stage 2 Prefill: direct Q8_0 INT8 TC dense GEMM (SLENDER_INK2_NO_Q8_GEMM=1 off)
    bool all_exps_nvfp4 = false; ///< true when every layer's expert pair in the GGUF is NVFP4 (type 40)
    bool all_dense_q8 = false;   ///< true when every layer has fused Q8_0 trunk and Q8_0 attn_output
    // MR-7b.2 P1a: the full-attention layers' tau, from the GGUF's own log_scale_floor / log_scale_alpha (the model
    // loader reads them, defaulting to 8192 / 0.1 only when the file carries neither).  Set once before any launch.
    int tau_floor = 8192;
    float tau_alpha = 0.1f;

    // -------------------------------------------------------------------------------------------------------------
    // MR-7c P5: the full-attention KV in the paged store, the Split-K FlashDecoding kernel, and the block-sparse
    // prefill.  The eight full-attention physical layers (5, 11, 17, 23, visited through their logical slots) keep
    // their identity as `full_layer_of[il]`; their KV goes to the store instead of the slot's own VRAM cache.
    //
    // The store's page pool holds every position; VRAM holds the sink, the local tail and the hot LRU, so the VRAM a
    // context needs stops growing with `--max-context`.  A decode selects the union of sink + tail + top-K pages
    // (`select_and_gather_dev`, one device-resident args struct, no host read: it captures) and the flash kernel
    // attends to `d_selected`/`d_ptrs` directly.  The step's own key is not in the store yet (a captured decode
    // appends after the replay), so it is passed as the live row.
    // -------------------------------------------------------------------------------------------------------------
    SparseCfg sparse;
    std::unique_ptr<slender::memory::PagedSparseKv> store;
    int full_layer_of[NLOG] = {};      ///< the store's layer index for a full-attention logical slot, -1 otherwise
    int n_full_slots = 0;
    int store_page_size = 64;
    int store_channels = 0;
    int64_t store_page_k_bytes = 0;
    std::vector<int> store_slots;      ///< the logical slots whose KV lives in the store
    slender::memory::PagedSelect sel{};  ///< the decode's union (one row)
    slender::memory::PagedSelectArgs* d_sel_args = nullptr;
    /// The HOST side of `d_sel_args`.  It is a member, not a local, because a captured decode records the memcpy's host
    /// address: a stack temporary would be gone by the replay, and the kernel would then read garbage (that is what
    /// made the second sparse run of one prompt fault intermittently).
    slender::memory::PagedSelectArgs h_sel_args{};
    float* d_sel_q = nullptr;          ///< [1][NHEADS][HD]: this column's q, laid out for the selector's rows
    float* d_flash_partial = nullptr;  ///< the Split-K partials, one decode column
    int flash_splits_cap = 0;
    void* d_swa_stage_k = nullptr;     ///< Stage 1 TC prefill: chunk-local Q8_0 K staging for SWA rings
    void* d_swa_stage_v = nullptr;     ///< Stage 1 TC prefill: chunk-local Q8_0 V staging for SWA rings
    int swa_stage_cap = 0;
    float* d_sparse_k = nullptr;       ///< one page of K f32, the append's source
    float* d_sparse_v = nullptr;
    float* d_kvscratch = nullptr;      ///< [NLOG][2][KVROW]: a decode's own K/V row, appended after the step
    int64_t store_keys = 0;            ///< tokens appended to the store
    int32_t* d_store_pages = nullptr;  ///< a prefill's page list (select_pages_for_block's output)
    int64_t sparse_kv_vram = 0, sparse_kv_host = 0;
    bool flash_attn = true;
    bool swa_gqa3_on = true;           ///< Queue 3 Task 3.1: fused GQA-3 Split-K Q8 SWA decode/verify kernel
    float* d_prefill_q = nullptr;      ///< [max_cols][NHEADS][HD]: a block-sparse prefill's queries, per head
    size_t prefill_q_cap = 0;
    std::vector<float> h_page_k, h_page_v;

    ~Impl() { release_all(); }

    void release_all();
    const slender::TensorInfo* find_tensor(const std::string& name, size_t* out_sh = nullptr) const;
    const uint8_t* read_tensor_host(const std::string& name, const slender::TensorInfo*& out_t, bool& need_sync,
                                    std::string& err);
    W upload(const std::string& name, std::string& err);
    W upload_bf16(const std::string& name, std::string& err);
    W upload_opt(const std::string& name, bool* ok, std::string& err);
    W upload_padded_relbias(const std::string& name, std::string& err);
    bool load_dense(std::string& err);
    bool place_experts(std::string& err);
    void init_slots();
    void ensure_work(int ncols);
    void ensure_bank(int ncols);
    void ensure_cap(Slot& s, int need);
    void reset_state();
    bool prefill_tiles_alloc();

    void forward(const int32_t* ids, int n, float* logits_host);
    void apply(int il, int ip, int ncols, int base);
    // MR-7c P5: the store's side of one full-attention slot's write, and the two attention forms over it.
    bool sparse_open();
    bool sparse_full_slot(int il) const { return store != nullptr && il >= 0 && il < NLOG && full_layer_of[il] >= 0; }
    void sparse_append(int il, const float* d_k, const float* d_v, int pos, cudaStream_t s);
    void sparse_attention(int il, int ncols, int base, bool captured, float* q, float* r, const float* sink,
                          float* attn);
    void sparse_prefill_attention(int il, int ncols, int base, float* q, float* r, const float* sink, float* attn);
    /// The Split-K partials, grown to `splits` columns ONCE and never freed inside a run: a queued kernel may still
    /// read the old buffer, so a regrow drains the stream first (and only ever happens outside a capture).
    bool ensure_flash_partial(int splits) {
        if (splits <= flash_splits_cap && d_flash_partial != nullptr) return true;
        if (d_flash_partial) {
            CK(cudaStreamSynchronize(stream));
            cudaFree(d_flash_partial);
            d_flash_partial = nullptr;
            flash_splits_cap = 0;
        }
        const int ncols_cap = spec_on ? kVerifyMax : 1;
        CK(cudaMalloc((void**) &d_flash_partial, attention_partial_floats(splits, ncols_cap) * sizeof(float)));
        flash_splits_cap = splits;
        return true;
    }
    bool ensure_swa_stage(int rows) {
        if (rows <= swa_stage_cap && d_swa_stage_k != nullptr && d_swa_stage_v != nullptr) return true;
        if (d_swa_stage_k || d_swa_stage_v) {
            CK(cudaStreamSynchronize(stream));
            if (d_swa_stage_k) cudaFree(d_swa_stage_k);
            if (d_swa_stage_v) cudaFree(d_swa_stage_v);
            d_swa_stage_k = d_swa_stage_v = nullptr;
            swa_stage_cap = 0;
        }
        const size_t bytes = kv_bytes(KV_MODE_Q8, KVROW, rows);
        CK(cudaMalloc(&d_swa_stage_k, bytes));
        CK(cudaMalloc(&d_swa_stage_v, bytes));
        swa_stage_cap = rows;
        return true;
    }
    /// The decode's own key into the store, once per step and OUTSIDE any graph: one append a full-attention slot.
    void flush_sparse(int pos);
    void control_into(float* dst, const float* cur, const float* msg, const Block& b, int j, int ncols);
    void moe_apply(const Block& b, int ncols, int base, int il = -1);
    void head_row(int ncols, float* logits_host);

    /// MR-7b.2 P1a: Y[ncols][n_out] = X[ncols][n_in] . W[n_out][n_in]^T, one projection of a chunk.
    ///
    /// A chunk of `ncols >= kPfGemmCols` (and not the oracle's SLENDER_INK2_GEMV_PREFILL=1) takes the batched path: the
    /// activation column block is cast to BF16, the weight is dequantized to BF16 once for this chunk, and both go to
    /// `Gemm::bf16` - which is documented as row-major X[T, K] and row-major W[N, K] with an FP32 [T, N] out, i.e.
    /// exactly the token-major buffers here, so nothing is transposed.  Every other width, and every failure, falls
    /// through to the uninterrupted `gemv_f32` the decode path has always used.
    bool gemm_rows(int ggml_type, const void* w, const float* x, float* y, int n_in, int n_out, int ncols,
                   bool reuse_x = false);
    int next_pinned_nvfp4_after(int cur_il) const {
        // Exact forward execution order of the 48 logical slots (covers pinned outer AND pinned loop-core layers):
        static constexpr int kSlotOrder[NLOG] = {
            0, 1, 2, 3, 4, 5,
            6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
            24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35,
            36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
            18, 19, 20, 21, 22, 23
        };
        bool seen = (cur_il < 0);
        for (int il : kSlotOrder) {
            if (!seen) {
                if (il == cur_il) seen = true;
                continue;
            }
            const int p = il < NPHYS ? il : CORE0 + (il - NPHYS) % (CORE1 - CORE0);
            const LayerExperts& L = res.layer(p);
            if (L.where == Residency::Pinned && L.gu_type == 40 && L.dn_type == 40 && L.host != nullptr &&
                res.staging_contiguous() && L.gu_bytes + L.dn_bytes <= res.staging_bytes()) {
                return p;
            }
        }
        return -1;
    }
    void prefetch_pinned_layer(int phys) {
        if (phys < 0 || !fp4_prefill_on || gemv_prefill || copy_stream == nullptr || !res.staging_contiguous()) return;
        const LayerExperts& L = res.layer(phys);
        if (L.where != Residency::Pinned || L.gu_type != 40 || L.dn_type != 40 || L.host == nullptr) return;
        const size_t nbytes = L.gu_bytes + L.dn_bytes;
        if (nbytes > res.staging_bytes()) return;
        if (staged_phys == phys) return;  // already resident or in-flight in `res.stage(0)`
        CK(cudaEventRecord(ev_done[0], stream));
        CK(cudaStreamWaitEvent(copy_stream, ev_done[0], 0));
        CK(cudaMemcpyAsync(res.stage(0), L.host, nbytes, cudaMemcpyHostToDevice, copy_stream));
        CK(cudaEventRecord(ev_copied[0], copy_stream));
        staged_phys = phys;
        staged_inflight = true;
    }
    void invalidate_staged_layer() {
        if (staged_inflight && ev_copied[0] != nullptr) {
            CK(cudaStreamWaitEvent(stream, ev_copied[0], 0));
            staged_inflight = false;
        }
        staged_phys = -1;
    }
    bool prefill_tiles_ok() const { return pf_w != nullptr && pf_x != nullptr; }
    bool prefill_moe_tiles_ok() const { return pf_w != nullptr && pf_x != nullptr && pf_y != nullptr && pf_h != nullptr; }

    // -------------------------------------------------------------------------------------------------------------
    // MR-7c P7a: the decode's dense projection, on the dp4a dot when the weight type and width allow it.
    //
    // `gemv_f32` is arithmetic-bound on an Inkling 2 weight: 4-5 bits a value, and the FP32 unpack costs a UE4M3
    // decode, an E2M1 lookup and a multiply-add each.  `gemv_q8` (ink2_kernels.cu) runs the SAME product over
    // llama.cpp's q8_1 blocks through the build's existing `iq_mmvq` / `native_mmvq`, so this routes a projection
    // there whenever `gemv_q8_supported(type, n_in)` says both sides cover it, and keeps the exact `gemv_f32`
    // otherwise.  The activation is quantized ONCE per input buffer (`q8_apply`) and reused by every projection that
    // reads that buffer, which is why `mx` is threaded through the layer instead of quantized per call.
    //
    // The opt-out is `SLENDER_INK2_NO_MMVQ=1` (the Q-STD oracle: every projection back on the exact FP32 GEMV on the
    // same binary), and `SLENDER_INK2_ACC_DOUBLE=1` also forces it, because a dp4a chain is FP32 by construction and
    // could not reproduce the host's `double` accumulator.
    // -------------------------------------------------------------------------------------------------------------
    bool mmvq_on = true;                 ///< SLENDER_INK2_NO_MMVQ=1: the exact FP32 GEMV everywhere (the P7a oracle)
    /// The q8_1 image of one activation buffer, quantized once per `apply` (a graph records that one kernel an
    /// application, so a replay re-quantizes the live data - the host decision is the same at capture and eagerly).
    struct Q8Slot {
        const float* x = nullptr;
        int n_in = 0;
        int ncols = 0;
        void* q = nullptr;
        uint64_t epoch = 0;
    };
    static constexpr int kQ8Slots = 8;
    Q8Slot q8_slot[kQ8Slots];
    uint64_t q8_epoch = 0;
    int q8_next = 0;
    Dev d_q8;                            ///< kQ8Slots x the widest slot's q8_1 bytes, bought at open
    size_t q8_slot_stride = 0;           ///< fixed per-slot stride (covers up to kVerifyMax columns, zero overlap)
    size_t q8_bytes_cap = 0;             ///< the bytes `d_q8` holds (never allocated inside a capture)
    /// MR-7c P7a: the routed experts' dp4a halves - the hidden's q8_1 image (one block a 32 values of NE) and every
    /// job's Situ output quantized (n_jobs x NFF/32 blocks).
    void* d_moe_xq = nullptr;
    void* d_moe_hq = nullptr;
    /// A new epoch: the buffers' contents change here, so every cached image is stale.
    void q8_new_epoch() { ++q8_epoch; q8_next = 0; }
    /// The q8_1 image of `x` for this epoch, quantized on first use and cached across the projections that read it.
    const void* q8_apply(const float* x, int n_in, int ncols);
    /// `y[c][o] = W[o] . x[c]`, the decode's projection: dp4a when the type, width and switches allow it, the exact
    /// `gemv_f32` otherwise.  A dispatch failure falls back to the GEMV rather than aborting a step.
    void gemv_decode(int ggml_type, const void* w, const float* x, float* y, int n_in, int n_out, int ncols);

    /// MR-7b.2 P1b: the grouped Top-8 Situ MoE.  One expert's bucket walked as a dense FFN on BF16 tensor cores.
    bool moe_grouped(const Block& b, int ncols);
    /// One expert's bucket, the exact seven steps (gather, gu dequant, GEMM, Situ, dn dequant, GEMM, scatter).
    void moe_expert_rows(int gu_type, int dn_type, const unsigned char* gu, const unsigned char* dn, int m,
                         const int32_t* tok_idx, const float* tok_w, const float* s_gu_dev, const float* s_dn_dev,
                         float* dst_moe);
    /// The grouped path's persistent buffers, its copy stream and its four events, once at open.
    bool moe_grouped_alloc();
    /// MR-7b.2 P3b: the mapped doorbell block, the pinned layers' descriptors and the AVX2 pool, once at open.
    bool cpu_moe_open();

    // -------------------------------------------------------------------------------------------------------------
    // MR-7c P7a Part 2b: the fused MMQ prefill.
    //
    // The BF16 prompt path dequantizes each expert's pair to BF16 and runs two cuBLAS GEMMs - 6,144 `dequant_bf16_mat`
    // calls a 2,048-column chunk (one a projection of a bucket), plus 2 x 128 x (chunks / 32) of them for the routed
    // experts.  `slender::prefill::mmq::Context::run` multiplies the weights where they lie (int8 tensor cores, q8_1
    // activations) - one call an expert group an product - so the dequantize and its bandwidth leave the chunk.
    //
    // What it costs: the activations are rounded to q8_1 (the W4A8 form, `moe_mmq.hpp`'s default), which is NOT the
    // BF16 path's rounding.  `SLENDER_INK2_NO_MMQ_PREFILL=1` keeps the BF16 path on the same binary as the Q-STD oracle,
    // and `SLENDER_PREFILL_NVFP4=w4a4` (sm_12x) selects Blackwell's FP4 x FP4 MMA for the benchmark comparison.
    //
    // The plan's shape: quantize `work.cur2` once a layer, then ONE `run` across every active expert for gate/up, the
    // exact Situ (beta 4, lb 25) with the per-expert `s_gu` folded in, ONE `run` for down, and a weighted scatter-add
    // with `s_dn`.  The per-expert scales stay on the device (`scale_gu_rows` / `scale_down_rows`, the API that already
    // exists for exactly this), so nothing here reads one on the host.
    // -------------------------------------------------------------------------------------------------------------
    bool mmq_prefill = false;            ///< SLENDER_INK2_NO_MMQ_PREFILL=1 turns it off (the BF16 oracle)
    bool mmq_dense_on = false;           ///< SLENDER_INK2_MMQ_DENSE=1: the dense chunk projections on MMQ too (opt-in)
    std::unique_ptr<slender::prefill::mmq::Context> mmq_ctx;
    /// The scratch a fused prefill needs, allocated once at open for the widest chunk:
    ///   `mmq_xq`   the layer's q8_1 activation image, `q8_bytes(total_rows, w_cols)` (row padded to 512)
    ///   `mmq_gu`   the gate/up product, [rows][2*NFF] FP32
    ///   `mmq_h`    the Situ output, [rows][NFF] FP32 (the down product's input)
    ///   `mmq_hq`   the q8_1 image of `mmq_h`
    ///   `mmq_dn`   the down product, [rows][NE] FP32
    ///   `mmq_bounds` [NEXP+1] int32: every expert's row range, and `mmq_ids` [rows] int32: the identity row map
    ///   `mmq_tails`  [NEXP][4] float: {s_gate, s_up, s_down, 0} an expert, gathered on the device once a layer
    void* mmq_xq = nullptr;
    float* mmq_gu = nullptr;
    float* mmq_h = nullptr;
    void* mmq_hq = nullptr;
    float* mmq_dn = nullptr;
    int32_t* mmq_bounds = nullptr;
    int32_t* mmq_ids = nullptr;
    int32_t* pf_by_tok = nullptr;        ///< [max_cols * TOPK] device: token t's router ranks -> its rows in `mmq_dn`
    std::vector<int32_t> pf_by_tok_h;    ///< the host mirror of `pf_by_tok`
    std::vector<float> pf_by_tokw;       ///< the same token/rank order's router weights (host)
    float* mmq_tails = nullptr;
    float* mmq_src = nullptr;            ///< [max_cols * kPfMaxK] the row-major packing of one chunk's activations
    float* mmq_dense = nullptr;          ///< [max_cols * kPfMaxRows] a dense product in MMQ's row-major order
    int64_t mmq_src_cap = 0;
    int64_t mmq_rows_cap = 0;            ///< rows the buffers above hold
    std::vector<int32_t> h_bounds;       ///< the host mirror of `mmq_bounds` (NEXP + 1 entries, never inside a chunk)
    std::vector<int32_t> h_bounds2;      ///< the same for ONE dense matrix (2 entries)
    bool mmq_open();
    /// One fused expert group: `n` experts' gate/up + Situ + down into `work.moe`, the router weights folded in.
    bool moe_mmq_group(const Block& b, int ncols);
    /// The dense projections of a chunk on MMQ (`q`/`k`/`v`/`rel`/`sink`/`gate`/`out`/`router` and the control block).
    bool mmq_rows(int ggml_type, const void* w, const float* x, float* y, int n_in, int n_out, int ncols);

    // -------------------------------------------------------------------------------------------------------------
    // MR-7b.2 P3a: the decode step's CUDA graphs.
    //
    // P2 measured the step at 2,621 kernel launches and `host_gap` 9.2 ms of an 83.3 ms step: the WDDM submission path
    // charges 10-22 us a call, so the launches themselves are a large share of a decode step whose arithmetic is
    // resident and tiny.  A CUDA graph replays a recorded body with ONE launch, so the step's launch cost falls with the
    // number of graphs (three) rather than with the number of kernels (thousands).
    //
    // What is captured, in the order the step runs it (`forward`):
    //
    //   * **the 36-slot resident loop core** - logical applications 6..17, 24..35, 36..47, i.e. physical layers 6..17
    //     visited by all three passes, ~1,960 launches, ONE graph.  This is the whole point of the step: the loop core
    //     is 100 % VRAM-resident (`ink2_residency.hpp`), so nothing in it can reach the host.
    //   * **runs of consecutive resident applications outside it** - in this placement the coda's layer 20 is the only
    //     one (the prelude's 0..5 and the coda's 18, 19, 21..23 are pinned, and a pinned layer's routed experts take a
    //     host round trip, which is exactly what P3b replaces with the CPU AVX2 doorbell).  A run of one is still a
    //     graph; the code makes no assumption about its length.
    //   * **the output head** - the last mix_states, the output norm, the lm_head GEMV and the softcap.  The logits
    //     read-back is the one host round trip a decode legitimately needs, so it stays outside, after the replay.
    //
    // **A graph re-reads its input BUFFERS at replay, never its kernel ARGUMENTS** (`include/slender/core/graph.hpp`
    // NOTE 2).  Every per-step value therefore lives in device memory: `d_step_args` (the position), `d_tok` (the
    // token, uploaded before the replay on the same stream), and the buffers the body itself carries forward.  The host
    // state a captured body advances - `bank_n` and `msg_on`, both pure functions of which application runs - is
    // snapshotted into the cache entry and restored after each replay, so the next (eager) segment sees the same
    // counters the captured body left.
    //
    // **Lifecycle**: a graph is bound to the buffers the body recorded, so `graphs_invalidate()` (destroy execs, then
    // graphs) runs on `reset_state()`, on any full-attention KV buffer reallocation (`ensure_cap`), and in
    // `release_all()`.  `SLENDER_INK2_NO_GRAPH=1` is the oracle; `SLENDER_INK2_PROFILE=1` and an active tensor dump both
    // force it off, because the ledger's events and the dump's read-backs cannot be recorded (and must not be).
    // -------------------------------------------------------------------------------------------------------------
    enum GraphKind : int { GK_CORE = 0, GK_RUN = 1, GK_HEAD = 2, GK_VERIFY = 3 };
    struct StepGraph {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t exec = nullptr;
        int kind = -1;
        int il0 = 0;          ///< the first logical application of a GK_RUN segment (0 for the others)
        int count = 0;        ///< how many applications a GK_RUN segment holds
        int bucket = 0;       ///< the full-attention position bucket (see attn_bucket)
        size_t nodes = 0;
        int bank_after = 0;   ///< `bank_n` as the captured body left it
        bool msg_after = false;
    };
    std::vector<StepGraph> graphs;
    bool graph_on = false;
    StepArgs step_args{};           ///< the host mirror written to `d_step_args` once a step
    StepArgs* d_step_args = nullptr;
    uint64_t graph_nodes_core = 0;
    uint64_t graph_launches = 0;
    uint64_t step_calls = 0;        ///< decode steps taken (for the launch-count report)
    int graph_captures = 0;
    /// The launch-count report is a STEADY-STATE decode number: the counter at the first decode step's start, and the
    /// launches the capturing body itself issued (a capture records nodes and issues no work, so its launches are not a
    /// step's cost).  Excluding both is what makes "launches a step" mean what it did before P3a.
    uint64_t dec_launch_base = 0;
    uint64_t dec_capture_launches = 0;
    bool dec_base_set = false;
    /// >= 0 while a captured body is being recorded: the bucket's TOP position, which is what `apply` sizes the
    /// attention kernels and the KV writes for.  Negative on every eager path (prefill, the oracle, a batch under a
    /// pinned layer), where `base` is the live position and nothing is captured.
    int graph_pos_top = -1;
    int graph_bucket = 0;

    bool graph_ok() const { return graph_on; }
    StepGraph* graph_find(int kind, int il0, int count, int bucket);
    /// Capture `body` for the key if it is not cached, then launch it.  `body` runs the applications once at capture
    /// time only (a capture does not execute), so the caller must have pre-sized every buffer the body touches.
    bool graph_run(int kind, int il0, int count, int bucket, const std::function<void()>& body, std::string& err);
    void graphs_invalidate(const char* why);
    /// The position bucket a graph is captured for (see the definition): the attention kernels' shared memory and
    /// kernel are fixed at the bucket's TOP cell, so a replay below it is exact and no capture happens a token.
    static int attn_bucket(int64_t pos);
    /// Pre-size what a captured body must never do itself (allocations, KV growth) for a replay up to `pos_top`.
    void graph_prepare(int64_t pos_top);
    /// The three-pass loop core, shared by the eager path (`drain` true) and the captured body (false: the per-pass
    /// `cudaStreamSynchronize` is not recordable, and it was never load-bearing - every consumer of a pass is a kernel
    /// on this stream, and `prev_n` is host bookkeeping).
    void core_passes(int n, int base, float* prelude, float* keep_bank, float* prev_bank, float* pass_out, size_t nke,
                     int prelude_bank, bool drain, bool graphable);
    /// A maximal run of consecutive resident applications starting at `il`, and its length.
    int resident_run(int il) const;
    /// Fill `dst[i] = base + i * stride` on the DEVICE (the bank pointers a captured `mix_states` body reads).
    void bank_ptrs_fill(const float* base, size_t stride, int n, bool graphable);
    void head_body(int ncols);
    void print_graph_stats() const;

    // -------------------------------------------------------------------------------------------------------------
    // MR-7b.2 P3b: the pinned layers' CPU doorbell.
    //
    // A pinned layer's routed experts already live in host RAM, so the AVX2 pool in ink2_cpu_moe.cpp multiplies them
    // there and the GPU waits on a doorbell in host-mapped memory.  `cpu_moe_apply` is ONE kernel (pack, ring, unpack),
    // it reads no host state (the request number is the block's own `req_seq` plus one), and it is the only thing a
    // pinned layer does for its MoE - so the layer joins the step's graph instead of taking a host round trip.  That is
    // what turns P3a's three graphs into one.
    //
    // `cpu_on` is false for the P3a oracle (`SLENDER_INK2_NO_CPU_MOE=1`), when no CPU row kernel covers a pinned
    // layer's types, or when a capture is impossible (a profile or a dump, which the graphs are already off for).
    // `cpu_layers` mirrors `res`'s placement; `cpu_io_dev` is the device alias of `cpu_io` (UVA: the same memory).
    // -------------------------------------------------------------------------------------------------------------
    CpuMoeIo* cpu_io = nullptr;              ///< the HOST mapping of the doorbell block
    CpuMoeIo* cpu_io_dev = nullptr;          ///< the same memory as the GPU sees it
    std::vector<CpuMoeLayer> cpu_layers;     ///< indexed by physical layer; `ok` says the pool can take it
    std::unique_ptr<CpuMoe> cpu_pool;
    bool cpu_on = false;
    bool cpu_handles_layer(int phys) const {
        return cpu_on && phys >= 0 && (size_t) phys < cpu_layers.size() &&
               blocks[(size_t) phys].ex.where == Residency::Pinned && cpu_layers[(size_t) phys].ok;
    }
    bool cpu_covers_all_pinned() const {
        if (!cpu_on || res.pinned_layers().empty()) return false;
        for (int phys : res.pinned_layers()) {
            if (!cpu_handles_layer(phys)) return false;
        }
        return true;
    }
    bool all_pinned_covered_for_graph() const {
        for (int phys : res.pinned_layers()) {
            if (cpu_handles_layer(phys)) continue;
            if (fused_decode && expert_cache.has_layer(phys)) continue;
            return false;
        }
        return true;
    }

    // -------------------------------------------------------------------------------------------------------------
    // MR-7c P7b: DSpark speculative drafter (`mtp.safetensors`) + row-invariant batched M=1..8 verify + rollback.
    // -------------------------------------------------------------------------------------------------------------
    static constexpr int kVerifyMax = 8;
    DsparkDrafter dspark;
    bool spec_on = false;
    int spec_max_m = 0;
    bool verify_mode = false;
    float* d_taps[4] = {nullptr, nullptr, nullptr, nullptr};
    float* d_vhist_xk = nullptr;
    float* d_vhist_xv = nullptr;
    float* d_vhist_wo = nullptr;
    float* d_vhist_moe = nullptr;
    VerifyHistSlot* d_vhist_slots = nullptr;
    ExpertJob* d_vhist_jobs = nullptr;
    int32_t* d_slot_managed_idx = nullptr;
    cudaStream_t dspark_commit_stream = nullptr;
    cudaEvent_t dspark_commit_ev = nullptr;
    bool dspark_commit_pending = false;
    void sync_dspark_commit() {
        if (dspark_commit_pending && dspark_commit_ev != nullptr) {
            CK(cudaStreamWaitEvent(stream, dspark_commit_ev, 0));
            dspark_commit_pending = false;
        }
    }
    float* d_verify_logits = nullptr;
    int32_t* d_verify_argmax = nullptr;
    int last_verify_m = 0;
    VerifyExpertGroup* d_vgroups = nullptr;
    int32_t* d_vn_unique = nullptr;
    float* d_vparts = nullptr;
    uint64_t spec_steps = 0;
    uint64_t spec_drafted = 0;
    uint64_t spec_accepted = 0;
    double spec_draft_ms = 0.0;
    double spec_verify_ms = 0.0;
    double spec_commit_ms = 0.0;
    float spec_ema_match = 3.0f;

    bool open_dspark(std::string& err);
    void init_verify_tables();
    void forward_verify(const int32_t* ids, int M, int32_t* out_argmax_host);
    void print_spec_stats() const;
    int cpu_threads = 0;
    uint64_t cpu_steps = 0;                  ///< pinned layers computed over the doorbell (for the report)
    ExpertCache expert_cache;                ///< MR-7c P8 Step 4: per-expert hot/cold VRAM cache + Prompt Loan
};


// ---------------------------------------------------------------------------------------------------------------
// MR-7b.2 P1a: one dense projection of a prompt chunk on BF16 tensor cores.
//
// BF16-rounded activation x BF16-rounded weight, accumulated in FP32: the contract llama.cpp's batched CUDA path runs and
// the same one the dense GEMM already uses for Flash-Next.  It is NOT bit-identical to the FP32 GEMV by construction, so
// SLENDER_INK2_GEMV_PREFILL=1 keeps the GEMV path as the parity oracle, and this returns false (caller runs the GEMV)
// whenever the shape, the tiles or an error says the batched path does not apply.
// ---------------------------------------------------------------------------------------------------------------
bool GpuModel::Impl::gemm_rows(int ggml_type, const void* w, const float* x, float* y, int n_in, int n_out, int ncols,
                               bool reuse_x) {
    if (gemv_prefill || gemm_failed || ncols < kPfGemmCols) return false;
    if (!prefill_tiles_ok() || n_in <= 0 || n_out <= 0) return false;
    if (mmq_rows(ggml_type, w, x, y, n_in, n_out, ncols)) return true;
    if (n_in > kPfMaxK || n_out > kPfMaxRows || ncols > work_cols) return false;
    if ((int64_t) n_out * n_in > tile_cfg.w_elems) return false;
    if ((int64_t) n_in * ncols > tile_cfg.x_elems) return false;
    // the weight tile is per chunk: dequantized again for every projection (vectorized for Q8_0 / F32).
    dequant_bf16_mat(ggml_type, w, n_out, n_in, nullptr, pf_w, stream);
    if (!reuse_x) cast_f32_to_bf16(x, pf_x, (int64_t) n_in * ncols, stream);
    // Write [ncols][n_out] FP32 product directly into `y` (same contiguous layout as `pf_y`, eliminating D2D copy!).
    gemm.bf16(pf_x, pf_w, y, ncols, n_out, n_in);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// MR-7c P7a: the decode's dense projection on the dp4a dot.
//
// One slot per distinct input buffer, keyed by (pointer, n_in) and cleared at the start of every `apply`, so a buffer
// read by several projections (xi by q/k/v/rel/sink/gate, cur2 by the router) is quantized once and not once a
// projection.  The slot's bytes are a permanent device buffer: the quantization is one kernel inside the captured
// body or on the eager path, so a graph replay re-quantizes the LIVE data and nothing here reads the host.
// ---------------------------------------------------------------------------------------------------------------
const void* GpuModel::Impl::q8_apply(const float* x, int n_in, int ncols) {
    for (int i = 0; i < kQ8Slots; ++i) {
        Q8Slot& s = q8_slot[i];
        if (s.epoch == q8_epoch && s.q != nullptr && s.x == x && s.n_in == n_in && s.ncols == ncols) return s.q;
    }
    const size_t bytes = q8_1_bytes(n_in, ncols);
    if (bytes == 0 || n_in <= 0 || ncols <= 0) return nullptr;
    const size_t stride = (bytes + 127) / 128 * 128;   // 16-byte aligned slots, so each quantize is aligned
    if (stride == 0 || stride > q8_slot_stride) return nullptr;
    // **The buffer is bought at OPEN, never here.**  A decode's `apply` runs inside a CUDA graph capture, where a
    // `cudaMalloc` is illegal.  Using fixed `q8_slot_stride` guarantees slots never overlap across varying `n_in`.
    if (q8_slot_stride * (size_t) kQ8Slots > q8_bytes_cap) return nullptr;
    if (q8_next >= kQ8Slots) return nullptr;   // more distinct buffers than slots in one application: stay exact
    Q8Slot& s = q8_slot[q8_next++];
    s.x = x;
    s.n_in = n_in;
    s.ncols = ncols;
    s.q = (uint8_t*) d_q8.p + q8_slot_stride * (size_t) (q8_next - 1);
    s.epoch = q8_epoch;
    quantize_q8_1(x, s.q, n_in, ncols, stream);
    return s.q;
}

void GpuModel::Impl::gemv_decode(int ggml_type, const void* w, const float* x, float* y, int n_in, int n_out, int ncols) {
    if (mmvq_on && ncols >= 1 && ncols <= 8 && gemv_q8_supported(ggml_type, n_in)) {
        const void* qs = q8_apply(x, n_in, ncols);
        if (qs != nullptr) {
            gemv_q8(ggml_type, w, qs, y, n_in, n_out, ncols, stream);
            return;
        }
    }
    gemv_f32(ggml_type, w, x, y, n_in, n_out, ncols, stream);
}

// ---------------------------------------------------------------------------------------------------------------
// MR-7c P7a Part 2b: the fused MMQ prefill.
//
// The BF16 prompt path is a dequantize-a-weight-then-GEMM path: a chunk of `c` columns dequantizes every routed
// expert's pair it touches to BF16 (`dequant_bf16_mat`, 2 x NFF x NE + NE x NFF values a bucket) and hands it to
// cuBLAS.  At a 2,048-column chunk that is 6,144 dequantize launches, each writing 7.1 MiB (gate/up) or 5.3 MiB (down)
// of BF16 that is then read once - and it is why the prompt does not get faster with a wider chunk the way it should.
//
// `slender::prefill::mmq::Context::run` reads the expert where it lies: the weights stay in their 4-bit blocks and the
// activations are rounded to q8_1, multiplied by int8 tensor cores.  ONE call covers every expert of a layer (its `n`,
// `bounds` walk), so the gate/up product and the down product are two launches a layer wherever the experts live -
// resident, or read through the pinned arena's UVA alias.
//
// Rounding: W4A8 rounds the ACTIVATION to q8_1, not to BF16, so the first token moves.  The Q-STD gate measures it
// against `SLENDER_INK2_NO_MMQ_PREFILL=1` (the BF16 path on the same binary).  `SLENDER_PREFILL_NVFP4=w4a4` selects the
// sm_12x FP4 x FP4 MMA for a speed comparison; it is opt-in and documented as the larger drift.
//
// The per-expert scales never touch the host: `mmq_tails` is gathered on the device from the layer's two scale tensors
// once a layer, `scale_gu_rows` folds {s_gate, s_up} into the product's gate and up halves, and `scale_down_rows` puts
// s_down on the down product's FP32 output (folding it into `up` would sit the hidden in FP16's subnormals).
// ---------------------------------------------------------------------------------------------------------------
namespace {

/// `dst[row][j] = src[j][row]`: a column-per-token block into MMQ's row-major activation form
__global__ void transpose_cols_kernel(const float* __restrict__ src, float* __restrict__ dst, int n_in, int ncols) {
    const int c = blockIdx.y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_in; i += gridDim.x * blockDim.x)
        dst[(size_t) c * n_in + i] = src[(size_t) i * ncols + c];
}

/// the routed experts' form: `dst[row][j] = src[j][tok[row]]` - a column-per-token block into MMQ's row order, one row a
/// (token, expert) job (a token appears TOPK times, its eight experts' rows all read the same activation column)
__global__ void gather_cols_kernel(const float* __restrict__ src, const int32_t* __restrict__ tok, float* __restrict__ dst,
                                   int n_in, int ncols) {
    const int c = blockIdx.y;
    const int t = tok[c];
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_in; i += gridDim.x * blockDim.x)
        dst[(size_t) c * n_in + i] = src[(size_t) i * ncols + t];
}

/// `dst[j][row] = src[row][j]`: MMQ's row-major product back into the caller's column-per-token `y`
__global__ void transpose_rows_kernel(const float* __restrict__ src, float* __restrict__ dst, int n_out, int ncols) {
    const int r = blockIdx.y;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n_out; j += gridDim.x * blockDim.x)
        dst[(size_t) j * ncols + r] = src[(size_t) r * n_out + j];
}

int gs_blocks(int64_t n) { return (int) ((n + 255) / 256); }

}  // namespace

bool GpuModel::Impl::mmq_rows(int ggml_type, const void* w, const float* x, float* y, int n_in, int n_out, int ncols) {
    if (!mmq_prefill || !mmq_ctx || ncols < kPfGemmCols || n_in <= 0 || n_out <= 0) return false;
    if (!mmq_dense_on || mmq_dense == nullptr) return false;
    if (!slender::prefill::mmq::fits(ggml_type, n_out)) return false;
    if ((int64_t) ncols > mmq_rows_cap) return false;
    if ((int64_t) ncols * n_in > mmq_src_cap) return false;
    // Inkling's activations are COLUMN-per-token (`X[in][token]`); MMQ's `xq` is ROW-major (a token a row), and
    // `quantize` reads contiguous rows.  So the chunk is packed into that form first: one strided transpose, the same
    // values the GEMM path's `cast_f32_to_bf16` walks.  (The routed-expert path needs no transpose: its gather kernel
    // packs token `pf_tok[row]`'s column, and a token appears TOPK times.)
    transpose_cols_kernel<<<dim3(gs_blocks(n_in), (unsigned) ncols), 256, 0, stream>>>(x, mmq_src, n_in, ncols);
    slender::prefill::mmq::quantize(mmq_src, nullptr, mmq_xq, ggml_type, n_in, n_in, ncols, stream);
    h_bounds2.assign(2, 0);
    h_bounds2[1] = ncols;
    CK(cudaMemcpyAsync(mmq_bounds, h_bounds2.data(), sizeof(int32_t) * 2, cudaMemcpyHostToDevice, stream));
    slender::prefill::mmq::Product p;
    p.w = w;
    p.type = ggml_type;
    p.w_rows = n_out;
    p.w_cols = n_in;
    p.expert_bytes = slender::prefill::mmq::matrix_bytes(ggml_type, n_out, n_in);
    p.n = 1;
    p.xq = mmq_xq;
    p.bounds = mmq_bounds;
    p.ids = mmq_ids;
    p.total_rows = ncols;
    p.max_rows = ncols;
    // the product lands row-major ([token][n_out], what MMQ writes), so it goes into the scratch and is packed back
    // into the caller's column-per-token `y`.  The scratch is sized for the widest dense product (`kPfMaxRows` rows).
    p.dst = mmq_dense;
    p.ld_dst = n_out;
    mmq_ctx->run(p, stream);
    transpose_rows_kernel<<<dim3(gs_blocks(n_out), (unsigned) ncols), 256, 0, stream>>>(mmq_dense, y, n_out, ncols);
    return true;
}

bool GpuModel::Impl::mmq_open() {

    if (!mmq_prefill) return false;
    if (!slender::prefill::mmq::built()) {
        std::fprintf(stderr, "ink2gpu: this build has no MMQ prompt kernels; the prompt stays on the BF16 path\n");
        return false;
    }
    // The buffers are bought at the widest chunk, once, so no chunk allocates.
    const int64_t rows = (int64_t) max_cols * TOPK;
    // An MMQ launch walks each expert's rows in tiles of up to J rows, so the LAST bucket's final tile reads up to
    // `max_rows` rows past its end (the next bucket's rows, or past the image for the last expert).  The images are
    // therefore bought with `max_cols` rows of slack - the same padding llama.cpp's own MUL_MAT_ID copies leave.
    const int64_t rows_pad = rows + max_cols;
    // `mmq_xq` holds EITHER the routed path's `rows` rows of NE values, OR a dense projection's `max_cols` rows of up to
    // `kPfMaxK` values (the control block's `cat` is 2 * NE = 4,608 wide), whichever needs more bytes.
    const int64_t xq = (std::max)((int64_t) slender::prefill::mmq::q8_bytes(rows_pad, NE),
                                  (int64_t) slender::prefill::mmq::q8_bytes(max_cols, kPfMaxK));
    const int64_t gu = rows_pad * 2 * NFF * 4;
    const int64_t h = rows_pad * NFF * 4;
    const int64_t hq = (int64_t) slender::prefill::mmq::q8_bytes(rows_pad, NFF);
    const int64_t dn = rows_pad * NE * 4;
    cudaError_t e = cudaMalloc((void**) &mmq_xq, (size_t) xq);
    if (e == cudaSuccess) e = cudaMalloc((void**) &mmq_gu, (size_t) gu);
    if (e == cudaSuccess) e = cudaMalloc((void**) &mmq_h, (size_t) h);
    if (e == cudaSuccess) e = cudaMalloc((void**) &mmq_hq, (size_t) hq);
    if (e == cudaSuccess) e = cudaMalloc((void**) &mmq_dn, (size_t) dn);
    if (e == cudaSuccess) e = cudaMalloc((void**) &mmq_bounds, sizeof(int32_t) * (size_t) (NEXP + 1));
    if (e == cudaSuccess) e = cudaMalloc((void**) &mmq_ids, sizeof(int32_t) * (size_t) rows);
    if (e == cudaSuccess) e = cudaMalloc((void**) &pf_by_tok, sizeof(int32_t) * (size_t) rows);
    if (e == cudaSuccess) e = cudaMalloc((void**) &mmq_tails, sizeof(float) * 4 * (size_t) NEXP);
    // `mmq_src`: the row-major packing of BOTH activation forms - the routed path's `rows` rows of NE values (a
    // (token, expert) job a row) or a dense projection's `max_cols` rows of up to kPfMaxK values.
    //
    // FUNDING.  The BF16 prompt path's activation tile `pf_x` IS this buffer's job: `cast_f32_to_bf16(x, pf_x, ...)`
    // for a dense product, `gather_rows_f32_to_bf16(work.cur2, ..., pf_x, ...)` for a bucket.  With MMQ owning the
    // routed experts, the only writer of `pf_x` left is the dense path - so the fused path reuses `pf_x`'s BYTES
    // (reinterpreting uint16 as float, the packing needs `rows * NE * 4` against the tile's `max_cols * kPfMaxK * 2`;
    // at the 2,048-column ceiling that is 151 MiB against 18.9 MiB, so the tile is too small and a slice of `pf_y` is
    // used instead, `pf_y` being the FP32 product tile the dense path also only writes).  The two are never live
    // together: `mmq_rows` (dense on MMQ) and `gemm_rows` (dense on BF16) cannot both run for one chunk.
    const int64_t src = (std::max)((int64_t) rows * NE, (int64_t) max_cols * kPfMaxK) * 4;
    (void) src;
    // the dense path's own weights/activations stay in `pf_w`/`pf_x`; the routed path's packing is its own allocation,
    // sized for the widest job set (a (token, expert) job a row), which is what `mmq_rows_cap` guards.
    if (e == cudaSuccess) e = cudaMalloc((void**) &mmq_src, (size_t) (rows_pad * NE * 4));
    // `mmq_dense` is the opt-in dense path's product tile (`SLENDER_INK2_MMQ_DENSE=1`): not bought unless it can run.
    if (e == cudaSuccess && mmq_dense_on)
        e = cudaMalloc((void**) &mmq_dense, sizeof(float) * (size_t) max_cols * (size_t) kPfMaxRows);
    if (e != cudaSuccess) {
        std::fprintf(stderr, "ink2gpu: the %.1f MiB MMQ prefill scratch could not be allocated (%s); the prompt stays on "
                             "the BF16 path\n", (double) (xq + gu + h + hq + dn + rows * NE * 4) / 1048576.0,
                     cudaGetErrorString(e));
        return false;
    }
    mmq_rows_cap = rows;
    mmq_src_cap = (std::max)((int64_t) rows * NE, (int64_t) max_cols * kPfMaxK);
    mmq_ctx = std::make_unique<slender::prefill::mmq::Context>();
    slender::prefill::mmq::iota(mmq_ids, rows, stream);
    std::fprintf(stderr, "ink2gpu: MMQ prefill on: W4A8 (int8 tensor cores + q8_1 activations), one run across all active "
                         "experts a product; %.1f MiB of scratch for %lld rows (SLENDER_INK2_NO_MMQ_PREFILL=1 keeps the "
                         "BF16 path, SLENDER_PREFILL_NVFP4=w4a4 the sm_12x FP4 MMA)\n",
                 (double) (xq + gu + h + hq + dn) / 1048576.0, (long long) rows);
    return true;
}


// ---------------------------------------------------------------------------------------------------------------
// Buffers and loading
// ---------------------------------------------------------------------------------------------------------------

void GpuModel::Impl::release_all() {
    if (stream) cudaStreamSynchronize(stream);
    if (dspark_commit_stream) cudaStreamSynchronize(dspark_commit_stream);
    dspark_commit_pending = false;
    // MR-7b.2 P3b: the pool must be joined before the block it answers into is freed, and before the pinned arena the
    // descriptors point into.  The drain above guarantees no request is in flight when it stops.
    cpu_on = false;
    if (cpu_pool) {
        cpu_pool->close();
        cpu_pool.reset();
    }
    if (cpu_io) {
        cudaFreeHost(cpu_io);
        cpu_io = nullptr;
        cpu_io_dev = nullptr;
    }
    cpu_layers.clear();
    expert_cache.close();
    // MR-7b.2 P3a: before any buffer a graph recorded is freed
    graphs_invalidate(nullptr);
    for (auto& b : blocks) {
        if (b.proj_fused) {
            b.q.p = b.rel.p = b.gate.p = b.sink.p = b.k.p = b.v.p = nullptr;
            b.kconvp.p = b.vconvp.p = nullptr;
            b.proj.free_dev();
            b.proj_fused = false;
        }
        for (W* w : {&b.q, &b.k, &b.v, &b.out, &b.gate, &b.rel, &b.qclip, &b.relclip, &b.relbias, &b.sink, &b.kconv,
                     &b.vconv, &b.postconv, &b.ffnpostconv, &b.ffnnorm, &b.router, &b.resq, &b.ffnresq, &b.attn_norm,
                     &b.qn, &b.kn, &b.vn, &b.kconvp, &b.vconvp, &b.gu_scale, &b.dn_scale})
            w->free_dev();
        for (int c = 0; c < 4; ++c) {
            b.ctrl_down[c].free_dev();
            b.ctrl_gain[c].free_dev();
            b.ctrl_forget[c].free_dev();
        }
    }
    blocks.clear();
    res.close();
    if (emb_host) {
        cudaFreeHost(emb_host);
        emb_host = nullptr;
        emb.p = nullptr;
        emb.bytes = 0;
    }
    if (d_trunk_out) {
        cudaFree(d_trunk_out);
        d_trunk_out = nullptr;
    }
    if (d_dec_q8) {
        cudaFree(d_dec_q8);
        d_dec_q8 = nullptr;
    }
    for (W* w : {&emb, &head, &tok_norm, &out_res_q, &out_norm, &res_q, &res_kv}) w->free_dev();
    for (auto& s : slots) {
        if (s.ck) cudaFree(s.ck);
        if (s.cv) cudaFree(s.cv);
        for (float** p : {&s.hk, &s.hv, &s.hp, &s.hm})
            if (*p) cudaFree(*p);
        for (int** p : {&s.filled_k, &s.filled_v, &s.filled_p, &s.filled_m})
            if (*p) cudaFree(*p);
    }
    slots.clear();
    d_work.release();
    d_bank.release();
    d_keep.release();
    if (bank_prev_ptrs) cudaFree(bank_prev_ptrs);
    bank_prev_ptrs = nullptr;
    if (bank_ptrs) cudaFree(bank_ptrs);
    bank_ptrs = nullptr;
    if (d_ids) cudaFree(d_ids);
    d_ids = nullptr;
    if (d_weights) cudaFree(d_weights);
    d_weights = nullptr;
    if (d_jobs) cudaFree(d_jobs);
    d_jobs = nullptr;
    if (d_jobs_c) cudaFree(d_jobs_c);
    d_jobs_c = nullptr;
    st_gu = nullptr;   // inside the residency's staging buffer, freed by res.close()
    st_dn = nullptr;
    if (st_sgu) cudaFree(st_sgu);
    st_sgu = nullptr;
    if (st_sdn) cudaFree(st_sdn);
    st_sdn = nullptr;
    if (d_moe_xq) cudaFree(d_moe_xq);
    d_moe_xq = nullptr;
    if (d_moe_hq) cudaFree(d_moe_hq);
    d_moe_hq = nullptr;
    // MR-7c P7a Part 2b: the fused MMQ prefill's scratch and its context
    for (void** p : {(void**) &mmq_xq, (void**) &mmq_gu, (void**) &mmq_h, (void**) &mmq_hq, (void**) &mmq_dn,
                     (void**) &mmq_tails, (void**) &mmq_src, (void**) &mmq_dense}) {
        if (*p) cudaFree(*p);
        *p = nullptr;
    }
    for (void** p : {(void**) &mmq_bounds, (void**) &mmq_ids, (void**) &pf_by_tok}) {
        if (*p) cudaFree(*p);
        *p = nullptr;
    }
    mmq_ctx.reset();
    d_q8.release();
    if (d_pos) cudaFree(d_pos);
    d_pos = nullptr;
    if (d_tok) cudaFree(d_tok);
    d_tok = nullptr;
    if (d_step_args) cudaFree(d_step_args);
    d_step_args = nullptr;
    dspark.close();
    if (dspark_commit_ev) {
        cudaEventDestroy(dspark_commit_ev);
        dspark_commit_ev = nullptr;
    }
    if (dspark_commit_stream) {
        cudaStreamDestroy(dspark_commit_stream);
        dspark_commit_stream = nullptr;
    }
    for (int i = 0; i < 4; ++i) {
        if (d_taps[i]) cudaFree(d_taps[i]);
        d_taps[i] = nullptr;
    }
    for (void** p : {(void**) &d_vhist_xk, (void**) &d_vhist_xv, (void**) &d_vhist_wo, (void**) &d_vhist_moe,
                     (void**) &d_vhist_slots, (void**) &d_vhist_jobs, (void**) &d_slot_managed_idx,
                     (void**) &d_verify_logits, (void**) &d_verify_argmax, (void**) &d_vgroups,
                     (void**) &d_vn_unique, (void**) &d_vparts}) {
        if (*p) cudaFree(*p);
        *p = nullptr;
    }
    // MR-7b.2 P1a + Queue 3 Task 3.3: contiguous prompt tile arena (pf_w..pf_ws are sub-pointers into pf_arena)
    if (pf_arena) cudaFree(pf_arena);
    pf_arena = nullptr;
    pf_arena_bytes = 0;
    pf_w = nullptr;
    pf_x = nullptr;
    pf_y = nullptr;
    pf_h = nullptr;
    pf_ws = nullptr;
    // MR-7b.2 P1b: the grouped MoE's device bucket arrays and its copy stream
    if (pf_tok) cudaFree(pf_tok);
    pf_tok = nullptr;
    if (pf_tokw) cudaFree(pf_tokw);
    pf_tokw = nullptr;
    for (int i = 0; i < 2; ++i) {
        if (ev_copied[i]) cudaEventDestroy(ev_copied[i]);
        ev_copied[i] = nullptr;
        if (ev_done[i]) cudaEventDestroy(ev_done[i]);
        ev_done[i] = nullptr;
        pf_armed[i] = false;
    }
    if (copy_stream) {
        // the staging copies are all consumed by a compute batch that `stream` has already finished; the drain is
        // belt-and-braces so no H2D into the residency's buffers can be in flight when `res.close` frees them
        cudaStreamSynchronize(copy_stream);
        cudaStreamDestroy(copy_stream);
    }
    copy_stream = nullptr;
    // MR-7c P5: the paged store (it owns a pinned pool and its own VRAM tiers) and the sparse buffers
    if (store) {
        slender::memory::paged_select_free(sel);
        store.reset();
    }
    for (void** p : {(void**) &d_sel_args, (void**) &d_sel_q, (void**) &d_flash_partial, (void**) &d_swa_stage_k,
                     (void**) &d_swa_stage_v, (void**) &d_sparse_k,
                     (void**) &d_sparse_v, (void**) &d_store_pages, (void**) &d_prefill_q, (void**) &d_kvscratch}) {
        if (*p) cudaFree(*p);
        *p = nullptr;
    }
    if (stream) cudaStreamDestroy(stream);
    stream = nullptr;
}

const slender::TensorInfo* GpuModel::Impl::find_tensor(const std::string& name, size_t* out_sh) const {
    if (out_sh) *out_sh = 0;
    if (ns != nullptr) return ns->find(name);
    return gm != nullptr ? gm->find(name, out_sh) : nullptr;
}

const uint8_t* GpuModel::Impl::read_tensor_host(const std::string& name, const slender::TensorInfo*& out_t,
                                                bool& need_sync, std::string& err) {
    out_t = nullptr;
    need_sync = false;
    if (ns != nullptr) {
        out_t = ns->find(name);
        if (!out_t) {
            err = "ink2gpu: missing tensor " + name;
            return nullptr;
        }
        if (!ns->read_tensor(name, load_scratch, nullptr, err)) return nullptr;
        need_sync = true;
        return load_scratch.data();
    }
    if (gm == nullptr) {
        err = "ink2gpu: no model source for " + name;
        return nullptr;
    }
    size_t sh = 0;
    out_t = gm->find(name, &sh);
    if (!out_t) {
        err = "ink2gpu: missing tensor " + name;
        return nullptr;
    }
    const uint8_t* p = gm->shard(sh).tensor_data(*out_t);
    if (!p) {
        err = "ink2gpu: null payload pointer for tensor " + name;
        return nullptr;
    }
    return p;
}

W GpuModel::Impl::upload(const std::string& name, std::string& err) {
    const slender::TensorInfo* t = nullptr;
    bool need_sync = false;
    const uint8_t* data = read_tensor_host(name, t, need_sync, err);
    if (!data || !t) return W{};
    W w;
    w.type = (int) t->type;
    w.n_in = (int) t->shape[0];
    w.n_out = t->shape.size() > 1 ? (int) t->shape[1] : 1;
    const size_t rb = row_bytes(w.type, w.n_in);
    if (!rb) {
        err = "ink2gpu: " + name + " has type " + std::to_string(t->type) + ", which the kernels do not decode";
        return W{};
    }
    w.bytes = rb * (size_t) (t->elements() / (uint64_t) w.n_in);
    if (cudaMalloc(&w.p, w.bytes) != cudaSuccess || w.p == nullptr) {
        (void) cudaGetLastError();
        err = "ink2gpu: cudaMalloc failed for " + name + " (" + std::to_string(w.bytes >> 20) + " MiB)";
        w.p = nullptr;
        w.bytes = 0;
        return W{};
    }
    CK(cudaMemcpyAsync(w.p, data, w.bytes, cudaMemcpyHostToDevice, stream));
    if (need_sync) CK(cudaStreamSynchronize(stream));
    dense_bytes += w.bytes;
    return w;
}

W GpuModel::Impl::upload_bf16(const std::string& name, std::string& err) {
    const slender::TensorInfo* t = find_tensor(name);
    if (!t) {
        err = "ink2gpu: missing tensor " + name;
        return W{};
    }
    if (t->type == 30 || t->type != 0) return upload(name, err);   // only convert F32 -> BF16
    bool need_sync = false;
    const uint8_t* raw = read_tensor_host(name, t, need_sync, err);
    if (!raw || !t) return W{};
    W w;
    w.type = 30;
    w.n_in = (int) t->shape[0];
    w.n_out = t->shape.size() > 1 ? (int) t->shape[1] : 1;
    const size_t n = (size_t) t->elements();
    w.bytes = n * sizeof(uint16_t);
    std::vector<uint16_t> bf(n);
    const float* src = (const float*) raw;
    for (size_t i = 0; i < n; ++i) {
        uint32_t u;
        std::memcpy(&u, &src[i], 4);
        const uint32_t lsb = (u >> 16) & 1u;
        bf[i] = (uint16_t) ((u + 0x7FFFu + lsb) >> 16);
    }
    if (cudaMalloc(&w.p, w.bytes) != cudaSuccess || w.p == nullptr) {
        (void) cudaGetLastError();
        err = "ink2gpu: cudaMalloc failed for " + name;
        w.p = nullptr;
        w.bytes = 0;
        return W{};
    }
    CK(cudaMemcpyAsync(w.p, bf.data(), w.bytes, cudaMemcpyHostToDevice, stream));
    CK(cudaStreamSynchronize(stream));
    dense_bytes += w.bytes;
    return w;
}

W GpuModel::Impl::upload_opt(const std::string& name, bool* ok, std::string& err) {
    *ok = find_tensor(name) != nullptr;
    if (!*ok) return W{};
    return upload(name, err);
}

W GpuModel::Impl::upload_padded_relbias(const std::string& name, std::string& err) {
    W w = upload(name, err);
    if (!w.present()) return W{};
    std::vector<float> host((size_t) (RELEXT + 1) * RELLEN, 0.0f);
    if (w.type == 0) {
        CK(cudaMemcpyAsync(host.data(), w.p, w.bytes, cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
    } else {
        const size_t elems = (size_t) w.n_in * (size_t) w.n_out;
        float* tmp_d = nullptr;
        CK(cudaMalloc((void**) &tmp_d, elems * sizeof(float)));
        dequant_f32(w.type, w.p, tmp_d, (int64_t) elems, stream);
        CK(cudaMemcpyAsync(host.data(), tmp_d, elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
        cudaFree(tmp_d);
    }
    W p;
    p.type = 0;
    p.n_in = RELLEN;
    p.n_out = RELEXT + 1;
    p.bytes = host.size() * sizeof(float);
    if (cudaMalloc(&p.p, p.bytes) != cudaSuccess || p.p == nullptr) {
        (void) cudaGetLastError();
        w.free_dev();
        err = "ink2gpu: cudaMalloc failed for padded " + name;
        return W{};
    }
    CK(cudaMemcpyAsync(p.p, host.data(), p.bytes, cudaMemcpyHostToDevice, stream));
    CK(cudaStreamSynchronize(stream));
    w.free_dev();
    dense_bytes += p.bytes;
    return p;
}

bool GpuModel::Impl::load_dense(std::string& err) {
    open_trace("load_dense:blocks");
    blocks.resize((size_t) NPHYS);
    int n_fused_trunk = 0;
    const bool allow_fuse = std::getenv("SLENDER_INK2_NO_FUSED_TRUNK") == nullptr;
    auto is_q8_ne = [&](const std::string& name, int want_out) -> const slender::TensorInfo* {
        const slender::TensorInfo* t = find_tensor(name);
        if (!t || t->type != 8 || t->shape.size() < 2) return nullptr;
        if ((int) t->shape[0] != NE || (int) t->shape[1] != want_out) return nullptr;
        return t;
    };
    auto must = [&](W& dst, const std::string& name) -> bool {
        dst = upload(name, err);
        return dst.present();
    };
    auto must_bf16 = [&](W& dst, const std::string& name) -> bool {
        dst = upload_bf16(name, err);
        return dst.present();
    };
    for (int i = 0; i < NPHYS; ++i) {
        Block& b = blocks[(size_t) i];
        b.phys = i;
        b.swa = !(i == 5 || i == 11 || i == 17 || i == 23);
        const std::string p = "blk." + std::to_string(i) + ".";
        // P8 Step 1: fuse Q8_0 attention trunk projections into one contiguous matrix (8,600 SWA / 8,664 full rows)
        // so decode issues 1 GEMV launch instead of 6 (SWA pass-0) or 3 instead of 8 (full / msg_on).
        const bool can_fuse =
            allow_fuse &&
            is_q8_ne(p + "attn_q.weight", 3072) && is_q8_ne(p + "attn_rel.weight", 384) &&
            is_q8_ne(p + "attn_gate.weight", 3072) && is_q8_ne(p + "attn_sink_proj.weight", 24) &&
            is_q8_ne(p + "attn_k.weight", 1024) && is_q8_ne(p + "attn_v.weight", 1024) &&
            (b.swa || (is_q8_ne(p + "attn_k_conv_proj.weight", 32) && is_q8_ne(p + "attn_v_conv_proj.weight", 32)));
        if (can_fuse) {
            const size_t rb = row_bytes(8, NE);
            const int total_rows = b.swa ? kTrunkProjSwa : kTrunkProjFull;
            b.proj.type = 8;
            b.proj.n_in = NE;
            b.proj.n_out = total_rows;
            b.proj.bytes = rb * (size_t) total_rows;
            if (cudaMalloc(&b.proj.p, b.proj.bytes) != cudaSuccess || b.proj.p == nullptr) {
                (void) cudaGetLastError();
                err = "ink2gpu: cudaMalloc failed for fused trunk of layer " + std::to_string(i);
                return false;
            }
            dense_bytes += b.proj.bytes;
            b.proj_fused = true;
            ++n_fused_trunk;
            auto place = [&](W& dst, const std::string& name, int row0, int rows) -> bool {
                const slender::TensorInfo* t = nullptr;
                bool need_sync = false;
                const uint8_t* data = read_tensor_host(name, t, need_sync, err);
                if (!data || !t) return false;
                dst.type = 8;
                dst.n_in = NE;
                dst.n_out = rows;
                dst.bytes = rb * (size_t) rows;
                dst.p = (uint8_t*) b.proj.p + (size_t) row0 * rb;
                CK(cudaMemcpyAsync(dst.p, data, dst.bytes, cudaMemcpyHostToDevice, stream));
                if (need_sync) CK(cudaStreamSynchronize(stream));
                return true;
            };
            if (!place(b.q, p + "attn_q.weight", kTrunkOffQ, 3072)) return false;
            if (!place(b.rel, p + "attn_rel.weight", kTrunkOffR, 384)) return false;
            if (!place(b.gate, p + "attn_gate.weight", kTrunkOffGate, 3072)) return false;
            if (!place(b.sink, p + "attn_sink_proj.weight", kTrunkOffSink, 24)) return false;
            if (b.swa) {
                if (!place(b.k, p + "attn_k.weight", kTrunkOffKSwa, 1024)) return false;
                if (!place(b.v, p + "attn_v.weight", kTrunkOffVSwa, 1024)) return false;
            } else {
                if (!place(b.k, p + "attn_k.weight", kTrunkOffKFull, 1024)) return false;
                if (!place(b.kconvp, p + "attn_k_conv_proj.weight", kTrunkOffKTaps, 32)) return false;
                if (!place(b.v, p + "attn_v.weight", kTrunkOffVFull, 1024)) return false;
                if (!place(b.vconvp, p + "attn_v_conv_proj.weight", kTrunkOffVTaps, 32)) return false;
            }
        } else {
            if (!must(b.q, p + "attn_q.weight") || !must(b.k, p + "attn_k.weight") ||
                !must(b.v, p + "attn_v.weight") || !must(b.gate, p + "attn_gate.weight") ||
                !must(b.sink, p + "attn_sink_proj.weight") || !must(b.rel, p + "attn_rel.weight"))
                return false;
            if (!b.swa) {
                if (!must(b.kconvp, p + "attn_k_conv_proj.weight") || !must(b.vconvp, p + "attn_v_conv_proj.weight"))
                    return false;
            }
        }
        if (!must(b.out, p + "attn_output.weight") || !must(b.qclip, p + "attn_q_clip.weight")) return false;
        b.relbias = upload_padded_relbias(p + "attn_rel_bias.weight", err);
        if (!b.relbias.present()) return false;
        if (!must(b.relclip, p + "attn_rel_clip.weight") || !must(b.kconv, p + "attn_k_conv.weight") ||
            !must(b.vconv, p + "attn_v_conv.weight") || !must(b.postconv, p + "attn_post_conv.weight") ||
            !must(b.ffnpostconv, p + "ffn_post_conv.weight") || !must(b.ffnnorm, p + "ffn_norm.weight") ||
            !must(b.router, p + "ffn_gate_inp.weight") || !must(b.bias, p + "exp_probs_b.bias") ||
            !must(b.ffnresq, p + "ffn_res_query.weight"))
            return false;
        if (b.swa) {
            if (!must(b.attn_norm, p + "attn_norm.weight")) return false;
        } else {
            if (!must(b.qn, p + "attn_q_inp_norm.weight") || !must(b.kn, p + "attn_k_inp_norm.weight") ||
                !must(b.vn, p + "attn_v_inp_norm.weight"))
                return false;
        }
        if (i > 0 && !must(b.resq, p + "attn_res_query.weight")) return false;
        if (i >= CORE0 && i < CORE1) {
            b.has_ctrl = true;
            static const char* names[4] = {"attn_", "k_", "v_", "mlp_"};
            for (int c = 0; c < 4; ++c) {
                const std::string pre = p + "loop_" + names[c];
                if (fused_decode) {
                    if (!must_bf16(b.ctrl_down[c], pre + "down.weight") ||
                        !must_bf16(b.ctrl_gain[c], pre + "gain.weight") ||
                        !must_bf16(b.ctrl_forget[c], pre + "forget.weight"))
                        return false;
                } else {
                    if (!must(b.ctrl_down[c], pre + "down.weight") ||
                        !must(b.ctrl_gain[c], pre + "gain.weight") ||
                        !must(b.ctrl_forget[c], pre + "forget.weight"))
                        return false;
                }
            }
        }
        bool ok = false;
        b.gu_scale = upload_opt(p + "ffn_gate_up_exps.scale", &ok, err);
        if (ok && !b.gu_scale.present()) return false;
        b.dn_scale = upload_opt(p + "ffn_down_exps.scale", &ok, err);
        if (ok && !b.dn_scale.present()) return false;
    }
    if (n_fused_trunk > 0) {
        if (cudaMalloc(&d_trunk_out, sizeof(float) * (size_t) kTrunkProjFull * (size_t) kVerifyMax) != cudaSuccess ||
            d_trunk_out == nullptr) {
            (void) cudaGetLastError();
            err = "ink2gpu: cudaMalloc failed for d_trunk_out";
            return false;
        }
        std::fprintf(stderr, "ink2gpu: fused Q8_0 attention trunk on %d/%d layers (8600 SWA / 8664 full rows)\n",
                     n_fused_trunk, NPHYS);
        std::fflush(stderr);
    }
    dec_q8_ne_stride = (q8_1_bytes(NE, kVerifyMax) + 127) / 128 * 128;
    const size_t attn_q8_stride = (q8_1_bytes(3072, kVerifyMax) + 127) / 128 * 128;
    if (cudaMalloc(&d_dec_q8, 3 * dec_q8_ne_stride + attn_q8_stride) != cudaSuccess || d_dec_q8 == nullptr) {
        (void) cudaGetLastError();
        err = "ink2gpu: cudaMalloc failed for d_dec_q8";
        return false;
    }
    // P8 Step 1: keep token_embd.weight in page-locked host memory (0 MiB VRAM) via cudaHostGetDevicePointer.
    // A decode step gathers only 1 row (4.6 KiB BF16) over PCIe; SLENDER_INK2_EMBED_VRAM=1 forces VRAM.
    open_trace("load_dense:emb");
    {
        size_t sh = 0;
        const slender::TensorInfo* te = find_tensor("token_embd.weight", &sh);
        if (!te) {
            err = "ink2gpu: missing tensor token_embd.weight";
            return false;
        }
        const bool force_vram = std::getenv("SLENDER_INK2_EMBED_VRAM") != nullptr;
        const size_t rb = row_bytes((int) te->type, (int) te->shape[0]);
        if (rb == 0) {
            err = "ink2gpu: token_embd.weight has unsupported type " + std::to_string(te->type);
            return false;
        }
        const size_t eb = rb * (size_t) (te->elements() / te->shape[0]);
        bool mapped_ok = false;
        if (!force_vram) {
            size_t avail_ram = 0, total_ram = 0;
            (void) query_host_ram(avail_ram, total_ram);
            const bool ram_allows_pin = (avail_ram == 0 || avail_ram > eb + (2048ULL << 20));
            if (ram_allows_pin) {
                (void) cudaSetDeviceFlags(cudaDeviceMapHost);
                (void) cudaGetLastError();
                void* hp = nullptr;
                void* dp = nullptr;
                if (cudaHostAlloc(&hp, eb, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
                    hp != nullptr && cudaHostGetDevicePointer(&dp, hp, 0) == cudaSuccess && dp != nullptr) {
                    bool copied = false;
                    if (ns != nullptr) {
                        // Stream directly from safetensors mmap into pinned `hp` — zero intermediate 879 MiB copy!
                        copied = ns->read_tensor_into("token_embd.weight", hp, eb, nullptr, err);
                    } else {
                        const uint8_t* src = gm->shard(sh).tensor_data(*te);
                        if (src != nullptr) {
                            std::memcpy(hp, src, eb);
                            copied = true;
                        } else {
                            err = "ink2gpu: null payload for token_embd.weight";
                        }
                    }
                    if (copied) {
                        emb_host = hp;
                        emb.p = dp;
                        emb.bytes = eb;
                        emb.type = (int) te->type;
                        emb.n_in = (int) te->shape[0];
                        emb.n_out = te->shape.size() > 1 ? (int) te->shape[1] : 1;
                        mapped_ok = true;
                        std::fprintf(stderr, "ink2gpu: token_embd.weight in pinned host RAM (%.1f MiB host, 0 MiB VRAM)\n",
                                     (double) eb / 1048576.0);
                        std::fflush(stderr);
                    } else {
                        cudaFreeHost(hp);
                        return false;
                    }
                } else {
                    if (hp) cudaFreeHost(hp);
                    (void) cudaGetLastError();
                }
            }
        }
        if (!mapped_ok && !must(emb, "token_embd.weight")) return false;
    }
    open_trace("load_dense:head");
    if (!must(head, "output.weight") || !must(tok_norm, "token_embd_norm.weight") ||
        !must(out_res_q, "output_res_query.weight") || !must(out_norm, "output_norm.weight") ||
        !must(res_q, "loop_res_query.weight") || !must(res_kv, "loop_kv_res_query.weight"))
        return false;
    open_trace("load_dense:sync");
    CK(cudaStreamSynchronize(stream));
    // Release reusable single-tensor scratch immediately (e.g. 467 MiB output.weight buffer) before expert placement!
    std::vector<uint8_t>().swap(load_scratch);
    return true;
}

bool GpuModel::Impl::place_experts(std::string& err) {
    open_trace("place_experts:plan");
    size_t free_now = 0, total = 0;
    CK(cudaMemGetInfo(&free_now, &total));
#if defined(_WIN32)
    // Windows WDDM shares local VRAM with DWM/compositor; keep 256 MiB headroom by default.
    const int64_t def_res = 256;
#else
    const int64_t def_res = 128;
#endif
    int64_t def_ctx = 64;
    if (!sparse.sparse_kv && this->ctx > kFullCapFloor) {
        const int64_t growth = 8LL * 2LL * (this->ctx - kFullCapFloor) * (int64_t) kv_row_bytes(kv_mode, KVROW);
        const int64_t need_mib = (growth >> 20) + 112;
        if (need_mib > def_ctx) def_ctx = need_mib;
    }
    const int64_t reserve = (int64_t) env_int("SLENDER_INK2_VRAM_RESERVE_MIB", (int) def_res) << 20;
    const int64_t ctx = (int64_t) env_int("SLENDER_INK2_CONTEXT_MIB", (int) def_ctx) << 20;
    // The state and the workspace are allocated after this, so their size is worked out here and taken off the budget
    // first - the placement must not spend VRAM that a cache or a chunk will then need.
    int64_t state = 0;
    for (int il = 0; il < NLOG; ++il) {
        const int phys = il < NPHYS ? il : CORE0 + (il - NPHYS) % (CORE1 - CORE0);
        const bool swa = !(phys == 5 || phys == 11 || phys == 17 || phys == 23);
        int cap = kSwaRing;
        if (!swa) cap = (std::max)(kFullCapFloor, env_int("SLENDER_INK2_FULL_CAP", kFullCapFloor));
        // MR-7c P5: under the paged store a full-attention slot allocates no cache (its KV lives in the pinned pool),
        // so the context reservation is the store's bounded tiers and not `--max-context` x the cache.
        if (!swa && sparse.sparse_kv) cap = 0;
        state += 2 * (int64_t) kv_bytes(kv_mode, KVROW, cap);
        state += 2 * (int64_t) (NCONV - 1) * KVROW * sizeof(float);
        state += 2 * (int64_t) (NCONV - 1) * NE * sizeof(float);
        state += 4 * (int64_t) sizeof(int);
    }
    // Inspect expert & dense quant types so workspace/tile compaction is exact before VRAM placement.
    all_exps_nvfp4 = true;
    for (int phys = 0; phys < NPHYS; ++phys) {
        const slender::TensorInfo* tgu = find_tensor("blk." + std::to_string(phys) + ".ffn_gate_up_exps.weight");
        const slender::TensorInfo* tdn = find_tensor("blk." + std::to_string(phys) + ".ffn_down_exps.weight");
        if (tgu && tdn && (tgu->type != 40 || tdn->type != 40)) {
            all_exps_nvfp4 = false;
            break;
        }
    }
    all_dense_q8 = true;
    for (int phys = 0; phys < NPHYS; ++phys) {
        if (!blocks[(size_t) phys].proj_fused || blocks[(size_t) phys].out.type != 8) {
            all_dense_q8 = false;
            break;
        }
    }
    const bool no_alias = std::getenv("SLENDER_INK2_NO_WORK_ALIAS") != nullptr;
    const bool pinned_direct = std::getenv("SLENDER_INK2_PINNED_DIRECT") != nullptr;
    work_cfg.no_alias = no_alias;
    work_cfg.compact_ctrl = !no_alias && fused_decode && !ink2::dump_enabled();
    if (!no_alias && fp4_prefill_on && !gemv_prefill && all_exps_nvfp4 && moe_grouped_on && !pinned_direct) {
        work_cfg.parts_mode = (!fp4_prefill_f16 && fp4pf::fp4_tc_available()) ? 1 : 2;
    } else {
        work_cfg.parts_mode = 0;
    }
    const bool need_bf16_moe = !all_exps_nvfp4 || !fp4_prefill_on || !moe_grouped_on || no_alias || pinned_direct;
    const bool need_bf16_dense = !q8_gemm_on || !all_dense_q8 || !fused_decode || ink2::dump_enabled() || no_alias;
    tile_cfg.w_elems = (need_bf16_moe || need_bf16_dense)
                           ? kPfWElems
                           : (std::max)((int64_t) NEXP * NE, (int64_t) 128 * 128);
    {
        const size_t c = (size_t) (std::max)(1, max_cols);
        const size_t q8_act_b = q8pf::act_bytes((int) c, NHEADS * HD);
        const size_t bf16_b = c * (size_t) (need_bf16_dense ? kPfMaxK : NE) * 2;
        tile_cfg.x_elems = (int64_t) (((std::max)(q8_act_b, bf16_b) + 1) / 2);
    }
    tile_cfg.alloc_yh = need_bf16_moe;

    // the activation workspace: the work set, the depth bank and the keep buffer (`prelude`, `prev_bank`, `pass_out`)
    const int64_t work = (int64_t) work_floats(max_cols, work_cfg) * (int64_t) sizeof(float);
    const int64_t bank = (int64_t) max_cols * NE * kMaxBank * (int64_t) sizeof(float);
    const int64_t keep = (int64_t) 3 * max_cols * NE * (int64_t) sizeof(float);
    // MR-7b.2 P1a + Stage 2 Prefill: compact prompt tiles + cuBLAS/fp4pf workspace held back before expert placement.
    const int64_t tiles = gemv_prefill ? 0 : prefill_tile_bytes(max_cols, tile_cfg);
    // MR-7c P7a Part 2b: the fused MMQ prefill's scratch is bought AFTER the experts are placed, so its bytes have to be
    // held back here too - otherwise the placement spends them and the chunk's first call is the out-of-VRAM one.
    const int64_t mmq_scratch = mmq_prefill ? mmq_scratch_bytes(max_cols, mmq_dense_on) : 0;
    const int64_t workspace = work + bank + keep + tiles + mmq_scratch;
    const int64_t budget = (int64_t) free_now - reserve - ctx - state - workspace;
    if (budget < 0) {
        err = "ink2gpu: no VRAM budget left (" + std::to_string(free_now >> 20) + " MiB free, " +
              std::to_string((reserve + ctx + state + workspace) >> 20) + " MiB of reserve + context + state + workspace)";
        std::fprintf(stderr, "%s\n", err.c_str());
        return false;
    }
    std::fprintf(stderr, "ink2gpu: VRAM %lld MiB free; holding back reserve %lld + context %lld + state %lld + "
                         "workspace %lld (of it prefill tiles %lld) MiB; %lld MiB for experts and staging\n",
                 (long long) (free_now >> 20), (long long) (reserve >> 20), (long long) (ctx >> 20),
                 (long long) (state >> 20), (long long) (workspace >> 20), (long long) (tiles >> 20),
                 (long long) (budget >> 20));
    std::fflush(stderr);

    open_trace("place_experts:res_open");
    std::string why;
    const bool res_ok = (ns != nullptr) ? res.open(*ns, (size_t) budget, why) : res.open(*gm, (size_t) budget, why);
    if (!res_ok) {
        err = "ink2gpu: expert placement failed: " + why;
        std::fprintf(stderr, "%s\n", err.c_str());
        std::fflush(stderr);
        return false;
    }
    // Defense-in-depth: verify fp4pf can run on every pinned layer (either via whole-layer contiguous staging
    // or directly via UVA `L.devmap` / `ExpertCache` pointer table on 8-10 GB cards). Only fall back to full
    // FP32 `parts` and BF16 MoE tiles if a pinned layer is non-NVFP4 or lacks both whole staging and UVA devmap.
    bool fp4_pinned_ok = true;
    for (int p : res.pinned_layers()) {
        const LayerExperts& L = res.layer(p);
        if (L.gu_type != 40 || L.dn_type != 40) {
            fp4_pinned_ok = false;
            break;
        }
        const bool can_stage_whole = res.staging_contiguous() && L.host != nullptr &&
                                     (L.gu_bytes + L.dn_bytes <= res.staging_bytes());
        if (!can_stage_whole && L.devmap == nullptr) {
            fp4_pinned_ok = false;
            break;
        }
    }
    if (!res.pinned_layers().empty() && !fp4_pinned_ok) {
        work_cfg.parts_mode = 0;
        tile_cfg.alloc_yh = true;
        tile_cfg.w_elems = kPfWElems;
    }
    std::fprintf(stderr, "ink2gpu: VRAM %lld MiB free, budget %lld MiB (reserve %lld + context %lld held back)\n",
                 (long long) (free_now >> 20), (long long) (budget >> 20), (long long) (reserve >> 20),
                 (long long) (ctx >> 20));
    std::fprintf(stderr, "ink2gpu: %s\n", res.note().c_str());
    std::fflush(stderr);

    // The load:
    //   * Streaming native source (`ns != nullptr`):
    //       1) VRAM-resident layers reuse ONE temporary half-layer buffer (~364.5 MiB for gu, reused for dn) and
    //          immediately free it after all VRAM layers are uploaded (0 MiB steady-state host RAM for VRAM layers!).
    //       2) Spilled host layers are repacked/requantized DIRECTLY in-place into `b.ex.host` inside the arena
    //          (zero intermediate heap copy!).
    //   * GGUF source (`gm != nullptr`): copy directly from the mmapped GGUF shards with null-pointer checks.
    if (ns != nullptr) {
        open_trace("place_experts:upload_vram");
        size_t max_vram_half = 0;
        for (int phys = 0; phys < NPHYS; ++phys) {
            Block& b = blocks[(size_t) phys];
            b.ex = res.layer(phys);
            if (b.ex.where == Residency::Vram) {
                max_vram_half = (std::max)(max_vram_half, (std::max)(b.ex.gu_bytes, b.ex.dn_bytes));
            }
        }
        if (max_vram_half > 0) {
            std::vector<uint8_t> tmp;
            try {
                tmp.resize(max_vram_half);
            } catch (const std::exception& e) {
                err = std::string("ink2gpu: host staging allocation failed for VRAM expert upload: ") + e.what();
                return false;
            }
            for (int phys = 0; phys < NPHYS; ++phys) {
                const Block& b = blocks[(size_t) phys];
                if (b.ex.where != Residency::Vram) continue;
                if (b.ex.dev == nullptr) {
                    err = "ink2gpu: null VRAM buffer for layer " + std::to_string(phys);
                    return false;
                }
                uint8_t* dst = static_cast<uint8_t*>(b.ex.dev);
                if (!ns->pack_layer_experts_gu(phys, tmp.data(), b.ex.gu_bytes, err)) return false;
                CK(cudaMemcpyAsync(dst, tmp.data(), b.ex.gu_bytes, cudaMemcpyHostToDevice, stream));
                CK(cudaStreamSynchronize(stream));
                if (!ns->pack_layer_experts_dn(phys, tmp.data(), b.ex.dn_bytes, err)) return false;
                CK(cudaMemcpyAsync(dst + b.ex.gu_bytes, tmp.data(), b.ex.dn_bytes, cudaMemcpyHostToDevice, stream));
                CK(cudaStreamSynchronize(stream));
            }
            std::vector<uint8_t>().swap(tmp);
        }
        open_trace("place_experts:pack_host");
        for (int phys = 0; phys < NPHYS; ++phys) {
            const Block& b = blocks[(size_t) phys];
            if (b.ex.where != Residency::Pinned) continue;
            if (b.ex.host == nullptr) {
                err = "ink2gpu: null host arena pointer for spilled layer " + std::to_string(phys);
                return false;
            }
            uint8_t* dst_gu = const_cast<uint8_t*>(b.ex.host);
            uint8_t* dst_dn = dst_gu + b.ex.gu_bytes;
            if (!ns->pack_layer_experts(phys, dst_gu, b.ex.gu_bytes, dst_dn, b.ex.dn_bytes, err)) return false;
        }
    } else {
        for (int phys = 0; phys < NPHYS; ++phys) {
            Block& b = blocks[(size_t) phys];
            b.ex = res.layer(phys);
            if (b.ex.where == Residency::Missing) continue;
            size_t sh_gu = 0, sh_dn = 0;
            const slender::TensorInfo* tgu = gm->find("blk." + std::to_string(phys) + ".ffn_gate_up_exps.weight", &sh_gu);
            const slender::TensorInfo* tdn = gm->find("blk." + std::to_string(phys) + ".ffn_down_exps.weight", &sh_dn);
            if (!tgu || !tdn) continue;
            const uint8_t* src_gu = gm->shard(sh_gu).tensor_data(*tgu);
            const uint8_t* src_dn = gm->shard(sh_dn).tensor_data(*tdn);
            if (!src_gu || !src_dn) {
                err = "ink2gpu: null expert payload pointer for layer " + std::to_string(phys);
                return false;
            }
            if (b.ex.where == Residency::Vram) {
                if (!b.ex.dev) {
                    err = "ink2gpu: null VRAM expert buffer for layer " + std::to_string(phys);
                    return false;
                }
                uint8_t* dst = (uint8_t*) b.ex.dev;
                CK(cudaMemcpyAsync(dst, src_gu, b.ex.gu_bytes, cudaMemcpyHostToDevice, stream));
                CK(cudaMemcpyAsync(dst + b.ex.gu_bytes, src_dn, b.ex.dn_bytes, cudaMemcpyHostToDevice, stream));
            } else {
                if (!b.ex.host) {
                    err = "ink2gpu: null host arena pointer for spilled layer " + std::to_string(phys);
                    return false;
                }
                std::memcpy(const_cast<uint8_t*>(b.ex.host), src_gu, b.ex.gu_bytes);
                std::memcpy(const_cast<uint8_t*>(b.ex.host) + b.ex.gu_bytes, src_dn, b.ex.dn_bytes);
            }
        }
        CK(cudaStreamSynchronize(stream));
    }
    // the widest job set the step or a chunk can produce
    const int njobs = TOPK * max_cols;
    stage_jobs = njobs;
    CK(cudaMalloc(&d_ids, sizeof(int32_t) * (size_t) njobs));
    CK(cudaMalloc(&d_weights, sizeof(float) * (size_t) njobs));
    CK(cudaMalloc(&d_jobs, sizeof(ExpertJob) * (size_t) njobs));
    CK(cudaMalloc(&d_jobs_c, sizeof(ExpertJob) * (size_t) njobs));
    CK(cudaMalloc(&st_sgu, sizeof(float) * (size_t) njobs));
    CK(cudaMalloc(&st_sdn, sizeof(float) * (size_t) njobs));
    // MR-7c P7a: the decode's dp4a activation images: the hidden (one block a 32 values of NE) and every job's Situ
    // output, quantized for the down product.  A DECODE is one column, so `njobs` is TOPK (8) here; a wider chunk does
    // not take this path (the grouped/MMQ prompt paths quantize their own), so the buffer stays 8 rows - 9 KiB.
    CK(cudaMalloc(&d_moe_xq, q8_1_bytes(NE, kVerifyMax)));
    CK(cudaMalloc(&d_moe_hq, q8_1_bytes(NFF, TOPK * kVerifyMax)));
    // The staging region for a pinned layer: the permanent buffer holds a SUB-BATCH of routed experts, so its size is
    // `tokens * TOPK` expert slices, not one token's.  (Sizing it for TOPK and then writing `nt * TOPK` slices is what
    // made the second sub-batch overwrite the first - the gate/up run crossed into the down region and both came out
    // as another token's weights.)  `stage_tokens` is the largest sub-batch that fits, and the sub-batch loop caps
    // itself to it.
    size_t gu_max = 0, dn_max = 0;
    for (int phys = 0; phys < NPHYS; ++phys) {
        // ONE expert's slice: the tensor holds NEXP of them
        gu_max = std::max(gu_max, blocks[(size_t) phys].ex.gu_bytes / (size_t) NEXP);
        dn_max = std::max(dn_max, blocks[(size_t) phys].ex.dn_bytes / (size_t) NEXP);
    }
    stage_tokens = 1;
    if (res.stage(0) != nullptr && gu_max + dn_max > 0) {
        const size_t one = res.staging_bytes() / 2;
        // the largest whole-token sub-batch whose gu and dn halves both fit one buffer
        const size_t fits = one / ((gu_max + dn_max) * (size_t) TOPK);
        stage_tokens = (int) (std::max)((size_t) 1, (std::min)((size_t) max_cols, fits));
    }
    stage_gu_cap = gu_max * (size_t) TOPK * (size_t) stage_tokens;
    stage_dn_cap = dn_max * (size_t) TOPK * (size_t) stage_tokens;
    if (res.stage(0) != nullptr) {
        // one buffer's worth (both staging buffers are the same size); a layer whose routed experts do not fit is read
        // straight from the host arena by the kernel instead
        const size_t one = res.staging_bytes() / 2;
        if (stage_gu_cap + stage_dn_cap <= one) {
            st_gu = res.stage(0);
            st_dn = res.stage(0) + stage_gu_cap;
        } else {
            // the maxima over all layers overshoot this buffer even at one token: fall back to a single token
            stage_tokens = 1;
            stage_gu_cap = gu_max * (size_t) TOPK;
            stage_dn_cap = dn_max * (size_t) TOPK;
            if (stage_gu_cap + stage_dn_cap <= one) {
                st_gu = res.stage(0);
                st_dn = res.stage(0) + stage_gu_cap;
            } else if (res.staging_contiguous() && stage_gu_cap + stage_dn_cap <= res.staging_bytes()) {
                st_gu = res.stage(0);
                st_dn = res.stage(0) + stage_gu_cap;
            }
        }
    }
    CK(cudaMalloc(&d_pos, sizeof(int32_t)));
    CK(cudaMalloc(&d_tok, sizeof(int32_t) * (size_t) max_cols));
    // Pre-allocate `moe_experts_jobs` scratch for verify widths outside any CUDA graph capture.
    moe_scratch_reserve(TOPK * kVerifyMax);
    // MR-7c P7a: the decode/verify q8_1 slot buffer, bought HERE (never inside a capture, where cudaMalloc is illegal).
    // Fixed per-slot stride covers up to `kVerifyMax` columns and the widest input (`2 * NE = 4608`), zero slot overlap.
    q8_slot_stride = 0;
    for (int n_in : {NE, 2 * NE, 64, 3072, KVROW, NHEADS * HD, NHEADS * RELLEN, NEXP, NFF, kPfMaxK}) {
        const size_t s = (q8_1_bytes(n_in, kVerifyMax) + 127) / 128 * 128;
        q8_slot_stride = (std::max)(q8_slot_stride, s);
    }
    q8_bytes_cap = q8_slot_stride * (size_t) kQ8Slots;
    CK(cudaMalloc(&d_q8.p, q8_bytes_cap));
    d_q8.n = q8_bytes_cap;
    d_q8.stream = stream;
    return true;
}

/// MR-7b.2 P1a: the prompt path's persistent tiles and cuBLAS handle.  Allocated at open, after the experts are placed
/// (the placement already took their size off the budget), and never freed or resized inside a step.
bool GpuModel::Impl::prefill_tiles_alloc() {
    pf_bytes = prefill_tile_bytes(max_cols, tile_cfg);
    pf_ws_bytes = (size_t) kPfWsBytes;
    auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~size_t(255u); };
    const size_t w_bytes = align256((size_t) tile_cfg.w_elems * 2);
    const size_t x_bytes = align256((size_t) tile_cfg.x_elems * 2);
    const size_t y_bytes = tile_cfg.alloc_yh ? align256((size_t) max_cols * (size_t) kPfMaxRows * 4) : 0;
    const size_t h_bytes = tile_cfg.alloc_yh ? align256((size_t) max_cols * (size_t) NFF * 2) : 0;
    const size_t ws_bytes = align256(pf_ws_bytes);
    const size_t total = w_bytes + x_bytes + y_bytes + h_bytes + ws_bytes;
    cudaError_t e = cudaMalloc(&pf_arena, total);
    if (e != cudaSuccess) {
        pf_arena = nullptr;
        pf_arena_bytes = 0;
        std::fprintf(stderr,
                     "ink2gpu: the %.1f MiB prefill tiles could not be allocated (%s); every chunk takes the GEMV path\n",
                     total / 1048576.0, cudaGetErrorString(e));
        return false;
    }
    pf_arena_bytes = total;
    uint8_t* p = static_cast<uint8_t*>(pf_arena);
    pf_w = reinterpret_cast<uint16_t*>(p); p += w_bytes;
    pf_x = reinterpret_cast<uint16_t*>(p); p += x_bytes;
    pf_y = y_bytes > 0 ? reinterpret_cast<float*>(p) : nullptr; p += y_bytes;
    pf_h = h_bytes > 0 ? reinterpret_cast<uint16_t*>(p) : nullptr; p += h_bytes;
    pf_ws = static_cast<void*>(p);
    std::string err;
    if (!gemm.init_external(stream, pf_x, tile_cfg.x_elems, pf_ws, pf_ws_bytes, err)) {
        std::fprintf(stderr, "ink2gpu: Gemm::init_external failed (%s); every chunk takes the GEMV path\n", err.c_str());
        cudaFree(pf_arena);
        pf_arena = nullptr;
        pf_arena_bytes = 0;
        pf_w = nullptr;
        pf_x = nullptr;
        pf_y = nullptr;
        pf_h = nullptr;
        pf_ws = nullptr;
        return false;
    }
    return true;
}

void GpuModel::Impl::init_slots() {
    slots.resize((size_t) NLOG);
    n_full_slots = 0;
    for (int il = 0; il < NLOG; ++il) full_layer_of[il] = -1;
    store_slots.clear();
    for (int il = 0; il < NLOG; ++il) {
        Slot& s = slots[(size_t) il];
        const int phys = il < NPHYS ? il : CORE0 + (il - NPHYS) % (CORE1 - CORE0);
        s.phys = phys;
        s.swa = !(phys == 5 || phys == 11 || phys == 17 || phys == 23);
        s.cap = s.swa ? kSwaRing : kFullCapFloor;
        if (!s.swa) {
            const int cap = env_int("SLENDER_INK2_FULL_CAP", kFullCapFloor);
            if (cap > s.cap) s.cap = cap;
        }
        // MR-7c P5: a full-attention slot whose KV lives in the paged store owns no VRAM cache of its own (the store
        // holds the sink, tail and hot tiers), so `ctx` no longer prices its growth at all.
        if (!s.swa && store) {
            full_layer_of[il] = n_full_slots++;
            store_slots.push_back(il);
            s.cap = 0;
        } else {
            CK(cudaMalloc(&s.ck, kv_bytes(kv_mode, KVROW, s.cap)));
            CK(cudaMalloc(&s.cv, kv_bytes(kv_mode, KVROW, s.cap)));
            state_bytes += 2 * kv_bytes(kv_mode, KVROW, s.cap);
        }
        const size_t hkv = (size_t) (NCONV - 1) * KVROW * sizeof(float);
        const size_t hne = (size_t) (NCONV - 1) * NE * sizeof(float);
        CK(cudaMalloc(&s.hk, hkv));
        CK(cudaMalloc(&s.hv, hkv));
        CK(cudaMalloc(&s.hp, hne));
        CK(cudaMalloc(&s.hm, hne));
        CK(cudaMalloc(&s.filled_k, sizeof(int)));
        CK(cudaMalloc(&s.filled_v, sizeof(int)));
        CK(cudaMalloc(&s.filled_p, sizeof(int)));
        CK(cudaMalloc(&s.filled_m, sizeof(int)));
        state_bytes += 2 * hkv + 2 * hne + 4 * sizeof(int);
    }
    CK(cudaMalloc(&bank_ptrs, sizeof(float*) * kMaxBank));
    CK(cudaMemsetAsync(d_pos, 0, sizeof(int32_t), stream));
    reset_state();
}

void GpuModel::Impl::reset_state() {
    sync_dspark_commit();
    CK(cudaStreamSynchronize(stream));
    // MR-7b.2 P3a: the cached graphs are bound to the KV buffers and to the histories this clears, so they go first.
    graphs_invalidate("reset_state");
    pos = 0;
    msg_on = false;
    last_verify_m = 0;
    // MR-7c P5: the store is cleared too (its host pool, index, tiers and counters all go back to a fresh sequence)
    if (store) {
        store->reset(stream);
        store_keys = 0;
    }
    expert_cache.reset_stats(stream);
    if (spec_on) {
        dspark.reset(stream);
        spec_ema_match = 3.0f;
    }
    for (auto& s : slots) {
        if (s.cap > 0) {
            CK(cudaMemsetAsync(s.ck, 0, kv_bytes(kv_mode, KVROW, s.cap), stream));
            CK(cudaMemsetAsync(s.cv, 0, kv_bytes(kv_mode, KVROW, s.cap), stream));
        }
        for (float* h : {s.hk, s.hv})
            CK(cudaMemsetAsync(h, 0, (size_t) (NCONV - 1) * KVROW * sizeof(float), stream));
        for (float* h : {s.hp, s.hm})
            CK(cudaMemsetAsync(h, 0, (size_t) (NCONV - 1) * NE * sizeof(float), stream));
        for (int* f : {s.filled_k, s.filled_v, s.filled_p, s.filled_m}) CK(cudaMemsetAsync(f, 0, sizeof(int), stream));
    }
    CK(cudaStreamSynchronize(stream));
}

void GpuModel::Impl::ensure_work(int ncols) {
    if (work_cols == ncols) return;
    const size_t n = work_floats(ncols, work_cfg);
    if (n * sizeof(float) > d_work.n && expert_cache.arena_loan_cap() > 0) {
        // Defensive: `d_work` is about to reallocate, so reclaim and detach any lent prompt arenas first.
        expert_cache.begin_prefill(stream);
        expert_cache.clear_prompt_arenas(stream);
        res.set_prompt_arena(nullptr, 0);
    }
    float* base = d_work.f(n, "d_work");
    CK(cudaMemsetAsync(base, 0, n * sizeof(float), stream));
    work = split_work(base, ncols, work_cfg);
    work_cols = ncols;
    workspace_bytes = (std::max)(workspace_bytes, n * sizeof(float));
}

void GpuModel::Impl::ensure_bank(int ncols) {
    if ((int) bank_cols >= ncols) return;
    const size_t per = (size_t) ncols * NE;
    float* base = d_bank.f(per * (size_t) kMaxBank, "d_bank");
    CK(cudaMemsetAsync(base, 0, per * (size_t) kMaxBank * sizeof(float), stream));
    bank_cols = (size_t) ncols;
    for (int i = 0; i < kMaxBank; ++i) bank_buf[i] = base + per * (size_t) i;
    CK(cudaMemcpyAsync(bank_ptrs, bank_buf, sizeof(float*) * kMaxBank, cudaMemcpyHostToDevice, stream));
    CK(cudaStreamSynchronize(stream));
    workspace_bytes = std::max(workspace_bytes, per * (size_t) kMaxBank * sizeof(float));
}

void GpuModel::Impl::ensure_cap(Slot& s, int need) {
    if (s.swa || s.cap <= 0 || need < s.cap) return;   // a store-backed full-attention slot owns no cache (cap 0)
    const int want = slender::core::ctx_grow_cap(s.cap, kFullCapFloor, need, ctx);
    if (want <= s.cap) return;   // the cells this run serves are already allocated (or the slot is at the floor)
    // MR-7b.2 P3a: a reallocation moves `s.ck`/`s.cv`, which a cached graph recorded as an argument - so the graphs go
    // before the old buffers are freed.
    graphs_invalidate("full-attention KV growth");
    // Grow K and V sequentially (allocate -> copy -> free) so peak VRAM spike is 1 buffer instead of 2.
    const size_t new_bytes = kv_bytes(kv_mode, KVROW, want);
    const size_t old_bytes = kv_bytes(kv_mode, KVROW, s.cap);
    void* ck = nullptr;
    CK(cudaMalloc(&ck, new_bytes));
    CK(cudaMemsetAsync(ck, 0, new_bytes, stream));
    if (s.ck) {
        CK(cudaMemcpyAsync(ck, s.ck, old_bytes, cudaMemcpyDeviceToDevice, stream));
        CK(cudaStreamSynchronize(stream));
        cudaFree(s.ck);
    }
    s.ck = ck;
    void* cv = nullptr;
    CK(cudaMalloc(&cv, new_bytes));
    CK(cudaMemsetAsync(cv, 0, new_bytes, stream));
    if (s.cv) {
        CK(cudaMemcpyAsync(cv, s.cv, old_bytes, cudaMemcpyDeviceToDevice, stream));
        CK(cudaStreamSynchronize(stream));
        cudaFree(s.cv);
    }
    s.cv = cv;
    state_bytes += (size_t) (want - s.cap) * 2 * kv_row_bytes(kv_mode, KVROW);
    s.cap = want;
}

// ---------------------------------------------------------------------------------------------------------------
// MR-7c P5: the paged-sparse full-attention KV, its two attention forms, and the block-sparse prefill.
//
// Registration is geometry only, as P4 designed it: Inkling's eight full-attention slots are one table row
// (n_full_layers = 8, n_kv_heads = 8, n_q_heads = 16, head_dim = 128, page_size = 64, sink 512, tail 2,048), and the
// 40 x 1,024-token sliding-window slots are untouched in their local VRAM rings.  Nothing in the store knows Inkling:
// the rel-bias, the virtual zero sink and the GGUF tau stay in `ink2_kernels.cu` / this file, which is the module
// boundary P5 must keep.
//
// VRAM at 1M tokens: the page pool is pinned host RAM (8 x 16,384 pages x 139,264 B = 17.0 GiB), and VRAM holds the
// sink (8 pages) + tail (32 pages) + hot LRU (the flag, 512 MiB) + the union's scratch slots + the index.  At the
// default top-K of 256 pages the scratch is 256 x 8 x 139,264 B = 272 MiB, and the index 8 x 16,384 x (2 x 1,024 + 40)
// = 274 MiB: a context that used to need 1M cells x 8 slots of q8_0 cache fits in about a gibibyte of VRAM plus the
// hot cache, whatever `--max-context` says.
// ---------------------------------------------------------------------------------------------------------------
bool GpuModel::Impl::sparse_open() {
    if (!sparse.sparse_kv) return true;
    slender::memory::PagedKvCfg c{};
    c.n_full_layers = 8;
    c.n_kv_heads = NKVH;
    c.n_q_heads = NHEADS;
    c.head_dim = HD;
    c.page_size = sparse.page_size > 0 ? sparse.page_size : 64;
    c.max_tokens = (int) (std::max)(ctx, (int64_t) NLOG * 1024);
    c.kv_fmt_k = (slender::memory::KvFmt) sparse.kv_k;
    c.kv_fmt_v = (slender::memory::KvFmt) sparse.kv_v;
    c.sink_tokens = sparse.sink_tokens;
    c.local_tail_tokens = sparse.local_tail_tokens;
    // `hot_cache_bytes` is PER LAYER in the store (its LRU is one a layer), so the flag's budget is divided across the
    // eight full-attention layers: `--inkling-sparse-hot-mib 512` means 512 MiB of hot cache for the whole store, not
    // 4 GiB, which is what "VRAM stays bounded" has to mean on a 16 GB card.
    const int hot_layers = std::max(1, 8);
    c.hot_cache_bytes = ((size_t) sparse.hot_mib << 20) / (size_t) hot_layers;
    if (c.top_k_pages < 1) c.top_k_pages = 1;
    // The union must hold the mandatory tiers AND the ranked pages.  It must ALSO hold every page a prefill below the
    // sparse threshold can see: the threshold is what bounds that list, so `prefill_threshold / page_size` pages is the
    // worst case (`--inkling-sparse-prefill-threshold` is the user's knob, and the store's VRAM price follows it).
    const int tier_pages = slender::memory::paged_kv_sink_pages(c) + slender::memory::paged_kv_tail_pages(c);
    const int prefill_all_pages = (int) (std::max)((int64_t) 1, (sparse.prefill_threshold + c.page_size - 1) / c.page_size);
    // `--inkling-sparse-topk` names TOKENS (default 16,384 = 256 pages of P=64), so the page count is that over the page
    // size; 0 means "all pages" (the exact-parity gate's form).
    const int ranked = sparse.sparse_topk > 0 ? std::max(1, sparse.sparse_topk / c.page_size) : paged_kv_pages(c);
    // ... but the union's pages are ALSO its scratch slots (one a layer), so its size is VRAM the expert placement loses.
    // The cap keeps a 262K-1M run's store small: below `kPrefillUnionCap` pages a prefill sees every page (exact); above
    // it the page list is capped to the union, which is the block-sparse behaviour the threshold exists for.  256 pages
    // covers an 8-16K all-pages prefill exactly and leaves the hot cache and the index the rest of the budget.
    constexpr int kPrefillUnionCap = 256;
    const int64_t union_pages = (int64_t) std::max(ranked, std::min(prefill_all_pages, kPrefillUnionCap)) + tier_pages;
    const int64_t capped = (std::min)(union_pages, (int64_t) paged_kv_pages(c));
    c.top_k_pages = (int) (std::max)((int64_t) 1, capped);
    c.union_rows = 1;   // a decode is one row; the union and its scratch slots are priced for one
    store_page_size = c.page_size;
    store_channels = (int) slender::memory::paged_kv_channels(c);
    store_page_k_bytes = slender::memory::paged_kv_page_k_bytes(c);
    sparse_kv_host = (int64_t) slender::memory::paged_kv_host_pool_bytes(c);
    sparse_kv_vram = (int64_t) slender::memory::paged_kv_vram_bytes(c);
    const int64_t vram_free = [&] {
        size_t f = 0, t = 0;
        CK(cudaMemGetInfo(&f, &t));
        return (int64_t) f;
    }();
    std::fprintf(stderr,
                 "ink2gpu: paged-sparse KV on: %d full-attention layers, %dx%d heads x %d, page %d, %d pages a layer "
                 "(%lld tokens); K %s / V %s; sink %d + tail %d tokens, hot %zu MiB total, top-K %d pages\n",
                 c.n_full_layers, c.n_kv_heads, c.n_q_heads, c.head_dim, c.page_size,
                 slender::memory::paged_kv_pages(c), (long long) c.max_tokens,
                 slender::memory::kv_fmt_name(c.kv_fmt_k), slender::memory::kv_fmt_name(c.kv_fmt_v), c.sink_tokens,
                 c.local_tail_tokens, (size_t) sparse.hot_mib, c.top_k_pages);
    std::fprintf(stderr,
                 "ink2gpu: paged-sparse KV price: pinned host RAM %.2f GiB, store VRAM %.1f MiB (of %lld MiB free)\n",
                 (double) sparse_kv_host / 1073741824.0, (double) sparse_kv_vram / 1048576.0,
                 (long long) (vram_free >> 20));
    if (sparse_kv_vram > vram_free) {
        std::fprintf(stderr, "ink2gpu: the paged-sparse store needs %.1f MiB of VRAM but %lld MiB is free\n",
                     (double) sparse_kv_vram / 1048576.0, (long long) (vram_free >> 20));
        return false;
    }
    try {
        store = std::make_unique<slender::memory::PagedSparseKv>(c, stream);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ink2gpu: the paged-sparse store could not be opened: %s\n", e.what());
        store.reset();
        return false;
    }
    slender::memory::paged_select_init(sel, c, 1, stream);
    if (sel.max_selected <= 0) {
        std::fprintf(stderr, "ink2gpu: the paged-sparse store selected no union capacity\n");
        store.reset();
        return false;
    }
    CK(cudaMalloc((void**) &d_sel_args, sizeof(slender::memory::PagedSelectArgs)));
    CK(cudaMemsetAsync(d_sel_args, 0, sizeof(slender::memory::PagedSelectArgs), stream));
    CK(cudaMalloc((void**) &d_sel_q, (size_t) NHEADS * HD * sizeof(float)));
    CK(cudaMalloc((void**) &d_sparse_k, (size_t) store_page_size * store_channels * sizeof(float)));
    CK(cudaMalloc((void**) &d_sparse_v, (size_t) store_page_size * store_channels * sizeof(float)));
    CK(cudaMalloc((void**) &d_store_pages, (size_t) std::max(1, c.top_k_pages) * sizeof(int32_t)));
    return true;
}

/// One full-attention slot's chunk of keys into the store: the page's K/V as f32 rows, appended at its fill.
void GpuModel::Impl::sparse_append(int il, const float* d_k, const float* d_v, int pos, cudaStream_t s) {
    if (!sparse_full_slot(il)) return;
    const int page = pos / store_page_size;
    const int within = pos % store_page_size;
    // The kernel wrote this column's K/V row into the store's f32 page staging, then `append_page` quantizes it into the
    // pinned pool at the page's fill offset.  The staging buffers are one column (the caller's K is column-per-token
    // with KVROW rows a column, exactly the page's row layout).
    (void) within;
    try {
        store->append_page(full_layer_of[il], page, d_k, d_v, 1, s);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ink2gpu: paged-sparse append failed at slot %d, position %d: %s\n", il, pos, e.what());
        std::exit(1);
    }
}

/// The decode/prefill attention of one full-attention slot under the store.  Eagerly it selects, then attends; captured
/// (`captured` true) both calls read the step's position from `d_step_args` and neither touches the host.
void GpuModel::Impl::sparse_attention(int il, int ncols, int base, bool captured, float* q, float* r,
                                      const float* sink, float* attn) {
    if (!sparse_full_slot(il)) return;
    const int layer = full_layer_of[il];
    const slender::memory::KvFmt fk = store->cfg().kv_fmt_k, fv = store->cfg().kv_fmt_v;
    const int mk = fk == slender::memory::KvFmt::Q8_0  ? KV_MODE_Q8
                 : fk == slender::memory::KvFmt::Q4_0  ? KV_MODE_Q4
                 : fk == slender::memory::KvFmt::NVFP4 ? KV_MODE_NVFP4
                                                      : KV_MODE_F32;
    const int mv = fv == slender::memory::KvFmt::Q8_0  ? KV_MODE_Q8
                 : fv == slender::memory::KvFmt::Q4_0  ? KV_MODE_Q4
                 : fv == slender::memory::KvFmt::NVFP4 ? KV_MODE_NVFP4
                                                      : KV_MODE_F32;
    // the step's own K/V row (column-0 of this call) is the live key: it is not in the store until `flush_sparse` runs
    const float* live_k = d_kvscratch + (size_t) il * 2 * KVROW;
    const float* live_v = live_k + KVROW;
    for (int c = 0; c < ncols; ++c) {
        // the selector reads [M][n_q_heads][head_dim] f32; this one column's q is exactly one row of that layout
        CK(cudaMemcpyAsync(d_sel_q, q + (size_t) c * (size_t) (NHEADS * HD), (size_t) NHEADS * HD * sizeof(float),
                           cudaMemcpyDeviceToDevice, stream));
        slender::memory::PagedSelectArgs& a = h_sel_args;   // the member: a capture bakes this host address
        a = slender::memory::PagedSelectArgs{};
        a.q = d_sel_q;
        a.seq_len = base + c;   // the positions the store holds (a captured replay ignores it: `args->pos` wins)
        a.m = 1;
        a.top_k = sparse.sparse_topk > 0 ? std::max(1, sparse.sparse_topk / store_page_size)
                                        : store->pages_per_layer();
        a.include_tiers = 1;
        CK(cudaMemcpyAsync(d_sel_args, &a, sizeof(a), cudaMemcpyHostToDevice, stream));
        store->select_and_gather_dev(layer, d_sel_args, sel, stream);
        const int splits = attention_splits((int64_t) base + c + 1);
        // one split needs no partial buffer and no combine kernel: it starts at the sink exactly as a merged single
        // split would, so the common short-context case is one launch and no extra memory traffic
        float* partial = splits > 1 ? d_flash_partial : nullptr;
        if (captured) {
            attention_paged_captured(mk, mv, q + (size_t) c * (size_t) (NHEADS * HD), live_k, live_v,
                                     r + (size_t) c * (size_t) (NHEADS * RELLEN), sink + (size_t) c * NHEADS,
                                     blocks[(size_t) slots[(size_t) il].phys].relbias.f(), sel.d_selected, sel.d_ptrs,
                                     sel.d_n, store_page_size, (int) store_page_k_bytes, store_channels, d_step_args, 1,
                                     splits, partial, attn + (size_t) c * (size_t) (NHEADS * HD), stream);
        } else {
            attention_paged(mk, mv, q + (size_t) c * (size_t) (NHEADS * HD), live_k, live_v,
                            r + (size_t) c * (size_t) (NHEADS * RELLEN), sink + (size_t) c * NHEADS,
                            blocks[(size_t) slots[(size_t) il].phys].relbias.f(), sel.d_selected, sel.d_ptrs, sel.d_n,
                            store_page_size, (int) store_page_k_bytes, store_channels, base + c, (int) store_keys, 1,
                            splits, partial, attn + (size_t) c * (size_t) (NHEADS * HD), stream);
        }
    }
}

/// A prefill chunk over the store: below the sparse threshold every used page is passed, so the numbers are the dense
/// path's; above it the block hook picks `sink + tail + top-K` from the same INT8 index, which is what makes 128K-1M
/// prefill linear in the chunk (times the window count) instead of quadratic in the sequence.
///
/// Causality is monotone in the position, so the LAST column of the chunk can see a superset of every earlier column's
/// keys.  The chunk therefore takes one page list - every page visible at its end, or the block hook's union - and the
/// kernel itself tests `key_pos <= pos` per column.  The list is walked in windows of the union's capacity, so the
/// memory is bounded by the union, not by the sequence.
void GpuModel::Impl::sparse_prefill_attention(int il, int ncols, int base, float* q, float* r, const float* sink,
                                              float* attn) {
    if (!sparse_full_slot(il)) return;
    const int layer = full_layer_of[il];
    const int64_t seq = (int64_t) base + ncols;   // keys visible after this chunk has been appended
    const int used_pages = (int) (std::min)((seq + store_page_size - 1) / store_page_size,
                                            (int64_t) store->pages_per_layer());
    const bool block_sparse = sparse.sparse_topk > 0 && seq > sparse.prefill_threshold;
    const slender::memory::KvFmt fk = store->cfg().kv_fmt_k, fv = store->cfg().kv_fmt_v;
    const int mk = fk == slender::memory::KvFmt::Q8_0  ? KV_MODE_Q8
                 : fk == slender::memory::KvFmt::Q4_0  ? KV_MODE_Q4
                 : fk == slender::memory::KvFmt::NVFP4 ? KV_MODE_NVFP4
                                                      : KV_MODE_F32;
    const int mv = fv == slender::memory::KvFmt::Q8_0  ? KV_MODE_Q8
                 : fv == slender::memory::KvFmt::Q4_0  ? KV_MODE_Q4
                 : fv == slender::memory::KvFmt::NVFP4 ? KV_MODE_NVFP4
                                                      : KV_MODE_F32;
    std::vector<int32_t> pages;
    if (block_sparse) {
        const size_t need = (size_t) ncols * (size_t) (NHEADS * HD);
        if (prefill_q_cap < need) {
            if (d_prefill_q) cudaFree(d_prefill_q);
            CK(cudaMalloc((void**) &d_prefill_q, need * sizeof(float)));
            prefill_q_cap = need;
        }
        // the hook reads [tokens][n_q_heads][head_dim]; this chunk is column-per-token (each column's heads are
        // contiguous), so one contiguous copy is the same bytes and no transpose is needed.
        CK(cudaMemcpyAsync(d_prefill_q, q, need * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        const int topk = sparse.sparse_topk > 0 ? std::max(1, sparse.sparse_topk / store_page_size) : 1;
        const int got = store->select_pages_for_block(layer, d_prefill_q,
                                                      std::min(ncols, slender::memory::PAGED_KV_MAX_BLOCK), (int) seq,
                                                      topk, d_store_pages, stream);
        pages.resize((size_t) std::max(0, got));
        if (!pages.empty())
            CK(cudaMemcpyAsync(pages.data(), d_store_pages, pages.size() * sizeof(int32_t), cudaMemcpyDeviceToHost,
                               stream));
        CK(cudaStreamSynchronize(stream));
    } else {
        pages.resize((size_t) used_pages);
        for (int p = 0; p < used_pages; ++p) pages[(size_t) p] = p;
    }
    // One union, one launch: the store's selection capacity is sized for the largest list this run's prefill can need
    // (`prefill_threshold` pages below the threshold, the block hook's top-K above it), so a chunk never walks the list
    // in windows - which is what keeps the numbers the dense path's and the code one gather plus one kernel.
    if (!pages.empty()) {
        const size_t take = (std::min)((size_t) sel.max_selected, pages.size());
        if (block_sparse && pages.size() > take)
            std::fprintf(stderr, "ink2gpu: prefill page list %zu is above the union's %zu; attending to the first %zu\n",
                         pages.size(), take, take);
        CK(cudaMemcpyAsync(d_store_pages, pages.data(), take * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        const int gathered = store->gather_pages(layer, d_store_pages, (int) take, sel, stream);
        if (gathered > 0) {
            for (int c = 0; c < ncols; ++c) {
                attention_paged_window(mk, mv, q + (size_t) c * (size_t) (NHEADS * HD),
                                       r + (size_t) c * (size_t) (NHEADS * RELLEN), sink + (size_t) c * NHEADS,
                                       blocks[(size_t) slots[(size_t) il].phys].relbias.f(), sel.d_selected,
                                       sel.d_ptrs, sel.d_n, store_page_size, (int) store_page_k_bytes, store_channels,
                                       base + c, (int) seq, nullptr, 1, 0, 3,
                                       attn + (size_t) c * (size_t) (NHEADS * HD), stream);
            }
        }
    }
}

void GpuModel::Impl::flush_sparse(int pos) {
    if (!store) return;
    for (int il : store_slots) {
        const float* ks = d_kvscratch + (size_t) il * 2 * KVROW;
        const float* vs = ks + KVROW;
        sparse_append(il, ks, vs, pos, stream);
    }
    store_keys = (std::max)(store_keys, (int64_t) pos + 1);
}

// ---------------------------------------------------------------------------------------------------------------
// One application (the host's `run_layer`, over `ncols` columns at positions base..base+ncols-1)
// ---------------------------------------------------------------------------------------------------------------
/// `cat` is what the host calls it: `[rmsplain(cur) ; rmsplain(msg)]` stacked on the ROW axis, so a column is
/// `2*NE` values with `cur` first.  `rmsplain`/`rmsnorm` stride a column by `ne0`, so writing the two halves into one
/// `2*NE * ncols` buffer at `0` and `NE*ncols` gives `[2][ncols][NE]`, not `[ncols][2*NE]` - and `gemv_f32` reads the
/// second.  Two strided writes into the interleaved layout are what make the two agree at every chunk width (at
/// ncols == 1 the two layouts coincide, which is why this only showed up on a prompt).
void GpuModel::Impl::control_into(float* dst, const float* cur, const float* msg, const Block& b, int j, int ncols) {
    q8_new_epoch();
    rmsplain_into(work.cat, 0, 2 * NE, cur, NE, ncols, stream);
    rmsplain_into(work.cat, NE, 2 * NE, msg, NE, ncols, stream);
    if (!gemm_rows(b.ctrl_down[j].type, b.ctrl_down[j].p, work.cat, work.g64, 2 * NE, 64, ncols))
        gemv_decode(b.ctrl_down[j].type, b.ctrl_down[j].p, work.cat, work.g64, 2 * NE, 64, ncols);
    if (!gemm_rows(b.ctrl_gain[j].type, b.ctrl_gain[j].p, work.g64, work.gain, 64, NE, ncols))
        gemv_decode(b.ctrl_gain[j].type, b.ctrl_gain[j].p, work.g64, work.gain, 64, NE, ncols);
    if (!gemm_rows(b.ctrl_forget[j].type, b.ctrl_forget[j].p, work.g64, work.forget, 64, NE, ncols))
        gemv_decode(b.ctrl_forget[j].type, b.ctrl_forget[j].p, work.g64, work.forget, 64, NE, ncols);
    control_apply(dst, cur, msg, work.gain, work.forget, NE * ncols, stream);
}

// ---------------------------------------------------------------------------------------------------------------
// MR-7b.2 P1b: the grouped Top-8 Situ MoE of a prompt chunk.
//
// A chunk's routed work is `ncols * 8` (token, expert) jobs, and the per-job path runs each as a whole GEMV: a 16-token
// chunk is 128 jobs, each a 2,304-row gate/up product against one activation column.  That is the tensor cores' worst
// case and it is why P1a's dense speedup did not carry over.
//
// The grouped path turns the same jobs into at most 128 dense FFNs, one a bucket: every token that picked expert `e`
// forms a `m_e`-row problem, and `m_e` is 2-5 at a 16-64 column chunk because the router spreads the picks.  For each
// bucket the seven steps are exactly the per-job arithmetic - the same `row_at` decode, the same Situ expression, the
// same double-precision combine - run as BF16 GEMMs:
//
//   1. gather_rows_f32_to_bf16   `work.cur2` -> `pf_x` [m][NE]
//   2. dequant_bf16_mat(gu)      the expert's gate/up -> `pf_w` [2*NFF][NE], scale nullptr (one expert, one float)
//   3. gemm.bf16                 `pf_x` . `pf_w`^T -> `pf_y` [m][2*NFF]
//   4. situ_f32_to_bf16          `pf_y` -> `pf_h` [m][NFF], the expert's s_gu read on the DEVICE
//   5. dequant_bf16_mat(dn)      the expert's down -> `pf_w` [NE][NFF], scale nullptr
//   6. gemm.bf16                 `pf_h` . `pf_w`^T -> `pf_y` [m][NE]
//   7. scatter_add_weighted_f32  `pf_y` -> `work.moe`, weighted, the expert's s_dn read on the DEVICE
//
// **The per-expert scales never touch the host.**  `b.gu_scale.f()` / `b.dn_scale.f()` are device pointers to 128
// floats (one an expert) and dereferencing one on the CPU is an access violation; passing one as `dequant_bf16_mat`'s
// `scale` would index it per ROW, up to 2,304 entries past the allocation.  Both are therefore passed as `nullptr` to
// the dequantizer, and the address `s_dev + e` is handed to the two kernels that read `*s_dev` on the device.
//
// The float scratch is P1a's, with no extra VRAM: `pf_w` (14.2 MiB) is the weight tile, `pf_x` (4.7 MiB) the bucket's
// activations, `pf_y` (6.3 MiB) the product, and `pf_h` (1.1 MiB) the Situ output.  A bucket is at most `ncols` rows,
// so the largest product is [ncols][NE], which `pf_y`'s [ncols][kPfMaxRows] slice already covers.
//
// **The combine.**  Scattering a bucket's weighted rows straight into `work.moe` is the combine: a token's eight
// experts are distinct, so no two buckets write the same row and a plain `+=` is race-free.  The only difference from
// the per-job path is that the per-job path accumulates the eight products in `double` (`moe_combine_kernel`) and this
// one adds them in FP32 in bucket order - which the gate measures rather than assumes.
// ---------------------------------------------------------------------------------------------------------------
void GpuModel::Impl::moe_expert_rows(int gu_type, int dn_type, const unsigned char* gu, const unsigned char* dn, int m,
                                     const int32_t* tok_idx, const float* tok_w, const float* s_gu_dev,
                                     const float* s_dn_dev, float* dst_moe) {
    // (1) the bucket's activation rows, column-per-token -> BF16 row-major ([m][NE])
    gather_rows_f32_to_bf16(work.cur2, tok_idx, pf_x, m, NE, stream);
    // (2) the expert's gate/up, dequantized once for this bucket, then [m][NE] . [2*NFF][NE]^T
    dequant_bf16_mat(gu_type, gu, 2 * NFF, NE, nullptr, pf_w, stream);
    gemm.bf16(pf_x, pf_w, pf_y, m, 2 * NFF, NE);
    // (3) the exact Situ with the per-expert scale folded in on the device, into BF16 ([m][NFF])
    situ_f32_to_bf16(pf_y, s_gu_dev, pf_h, m, NFF, stream);
    // (4) the expert's down rows, then [m][NFF] . [NE][NFF]^T
    dequant_bf16_mat(dn_type, dn, NE, NFF, nullptr, pf_w, stream);
    gemm.bf16(pf_h, pf_w, pf_y, m, NE, NFF);
    // (5) weighted scatter into the layer's MoE output (distinct token rows, so a plain += is race-free)
    scatter_add_weighted_f32(pf_y, s_dn_dev, tok_idx, tok_w, dst_moe, m, NE, stream);
}

// ---------------------------------------------------------------------------------------------------------------
// MR-7c P7a Part 2b: one layer's routed experts on the fused MMQ.
//
// `moe_grouped` above does the same grouping but through BF16: it buckets the tokens by expert, then walks each bucket as
// a dequantize + cuBLAS pair.  This one keeps the expert in its own blocks and rides ONE `mmq::Context::run` over every
// expert for gate/up and ONE for down - the per-expert row ranges come from `mmq_bounds`, which the host fills from the
// router's read-back (the READ-BACK is unavoidable: an expert's bucket order is a host decision, exactly as the BF16
// path makes it).
//
//   1. `mmq_xq`  the chunk's q8_1 activation image, ONE a layer (`quantize`), every expert's rows gathered from it
//   2. gate/up    ONE `run` over the experts, [rows][2*NFF] FP32
//   3. `scale_gu_rows`  the per-expert {s_gate, s_up} folded in, on the device
//   4. the exact Situ (beta 4, lb 25) into `mmq_h` FP32
//   5. `quantize` of `mmq_h` into `mmq_hq`, one call (the down weight's activation contract)
//   6. down       ONE `run` over the same experts, [rows][NE] FP32
//   7. `scale_down_rows` (s_down on the FP32 output) and a weighted scatter into `work.moe`
// The per-expert scales never touch the host: `tails_gather_kernel` collects them once a layer.  The scatter's `+=` is
// race-free because a token's eight experts are distinct rows, the argument the BF16 path already makes.
// ---------------------------------------------------------------------------------------------------------------
namespace {

/// {s_gate, s_up, s_down, 0} an expert, off the two scale tensors (both DEVICE pointers, either may be null).
/// `scale_gu_rows` reads `tails[4q + 0]` / `[4q + 1]`, `scale_down_rows` `tails[4q + 2]`; the fourth slot is unused.
__global__ void tails_gather_kernel(float* __restrict__ tails, const float* __restrict__ s_gu,
                                    const float* __restrict__ s_dn) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= NEXP) return;
    tails[4 * e + 0] = s_gu != nullptr ? s_gu[e] : 1.0f;
    tails[4 * e + 1] = s_gu != nullptr ? s_gu[e] : 1.0f;
    tails[4 * e + 2] = s_dn != nullptr ? s_dn[e] : 1.0f;
    tails[4 * e + 3] = 0.0f;
}

/// the exact Situ of `situ_kernel` over a FP32 gate/up product, FP32 out (the down product's quantizer reads floats)
__global__ void situ_f32_kernel(const float* __restrict__ gu, float* __restrict__ h, int n_jobs, int n_ff) {
    const int jb = blockIdx.y;
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (jb >= n_jobs || o >= n_ff) return;
    const float gv = gu[(size_t) jb * 2 * n_ff + o];
    const float uv = gu[(size_t) jb * 2 * n_ff + n_ff + o];
    h[(size_t) jb * n_ff + o] = SITU_BETA * tanhf(gv / SITU_BETA) * (1.0f / (1.0f + expf(-gv))) *
                                (SITU_LB * tanhf(uv / SITU_LB));
}

/// `dst[tok][j] += sum_r y[row(r, tok)][j] * w[row(r, tok)]`: the combine, ONE block a (token, j-tile) so the eight
/// experts of a token accumulate in a fixed order inside that block.  A plain `+=` from one block a row would race:
/// a token's eight experts are eight ROWS of `y` that all add into the same `dst[tok]`, and two blocks writing one
/// address is undefined (that race is what made the first version non-deterministic).
///
/// `starts[t]`..`starts[t+1]` are the token's rows in `y`; the kernel walks them in that order, so the sum is the router
/// rank order the per-job path uses.
__global__ void scatter_add_rows_kernel(const float* __restrict__ y, const float* __restrict__ w,
                                        const int32_t* __restrict__ by_tok, float* __restrict__ dst, int ncols,
                                        int n_embd) {
    const int t = blockIdx.y;
    if (t >= ncols) return;
    float* out = dst + (size_t) t * n_embd;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n_embd; j += gridDim.x * blockDim.x) {
        float acc = 0.0f;
        for (int r = 0; r < TOPK; ++r) {
            const int row = by_tok[t * TOPK + r];
            acc += y[(size_t) row * n_embd + j] * w[row];
        }
        out[j] += acc;
    }
}

}  // namespace

bool GpuModel::Impl::moe_mmq_group(const Block& b, int ncols) {
    if (!mmq_prefill || !mmq_ctx || ncols < kPfMoeCols) return false;
    const LayerExperts& L = b.ex;
    if (L.where == Residency::Missing) return false;
    // Both products must be types this build's MMQ has an instance for (L20..23 carry Q5_0 / IQ4_NL / IQ4_XS / Q5_K /
    // Q4_K, and Q5_0 is only built under SLENDER_ORCA_Q4KS_MMQ): the check is asked here, once a layer, and costs no CUDA
    // call - it is the same probe the tile choice makes, so a gate cannot see a tile-less product abort the process
    // (#420).
    if (!slender::prefill::mmq::fits(L.gu_type, 2 * NFF) || !slender::prefill::mmq::fits(L.dn_type, NE)) return false;
    // MMQ reads an expert where it lies, at `expert_bytes` a slice, so the pair has to be ONE contiguous region: a
    // resident layer's buffer.  The pinned arena's UVA alias is NOT taken: `L.devmap` is the mapping of that layer's own
    // pair, and on this model a pinned layer's bytes live in a host arena the product would read at PCIe speed anyway -
    // the staged BF16 batch path (which copies a sub-batch at a time and overlaps it with the previous one) is the
    // pinned layers' faster form, so they keep it.
    if (L.where != Residency::Vram) return false;
    // the same host bucketing `moe_grouped` does, on the same read-back: MMQ's `bounds` IS that bucketing
    const int n_jobs = ncols * TOPK;
    if (n_jobs > mmq_rows_cap) return false;
    read_back(pf_ids_h.data(), work.ids, sizeof(int32_t) * (size_t) n_jobs, stream);
    read_back(pf_wts_h.data(), work.weights, sizeof(float) * (size_t) n_jobs, stream);
    std::fill(pf_counts.begin(), pf_counts.end(), 0);
    for (int t = 0; t < ncols; ++t)
        for (int r = 0; r < TOPK; ++r) {
            const int e = pf_ids_h[(size_t) r * ncols + t];
            if (e < 0 || e >= NEXP) return false;
            ++pf_counts[(size_t) e];
        }
    // MMQ's Product walks experts `0..n-1` and the rows `[bounds[e], bounds[e+1])` of `xq`, so `bounds` is a prefix sum
    // over the ACTIVE experts and `n` counts them - a compact table, not NEXP rows with holes.
    pf_active.clear();
    int at = 0;
    for (int e = 0; e < NEXP; ++e) {
        pf_off[(size_t) e] = at;
        at += pf_counts[(size_t) e];
        if (pf_counts[(size_t) e] > 0) pf_active.push_back(e);
    }
    const int n = (int) pf_active.size();
    if (n <= 0) return true;
    // the row order is expert-major, so a bucket's rows are [bounds[k], bounds[k+1]) for the k-th active expert
    pf_fill.assign((size_t) NEXP, 0);
    for (int e = 0; e < NEXP; ++e) pf_fill[(size_t) e] = pf_off[(size_t) e];
    for (int t = 0; t < ncols; ++t)
        for (int r = 0; r < TOPK; ++r) {
            const int e = pf_ids_h[(size_t) r * ncols + t];
            const int slot = pf_fill[(size_t) e]++;
            pf_tok_h[(size_t) slot] = t;
            pf_tokw_h[(size_t) slot] = pf_wts_h[(size_t) r * ncols + t];
        }
    // The COMBINE walks a token's rows in one block, so it also needs the token's own row list.  The rows are laid out
    // expert-major (MMQ's `bounds` demand it), so a token's eight rows are scattered; `pf_by_tok` is that inverse,
    // `TOPK` slots a token, in the router's rank order.
    pf_by_tok_h.assign((size_t) ncols * TOPK, 0);
    pf_by_tokw.assign((size_t) ncols * TOPK, 0.0f);
    {
        // the slot of (t, r) is where the router's pick r of token t landed; recompute it from the same fill order
        std::vector<int> fill2 = pf_off;
        for (int t = 0; t < ncols; ++t)
            for (int r = 0; r < TOPK; ++r) {
                const int e = pf_ids_h[(size_t) r * ncols + t];
                const int slot = fill2[(size_t) e]++;
                pf_by_tok_h[(size_t) t * TOPK + r] = slot;
                pf_by_tokw[(size_t) t * TOPK + r] = pf_wts_h[(size_t) r * ncols + t];
            }
    }
    // MMQ's Product walks experts `0..n-1` over rows `[bounds[e], bounds[e+1])` of `xq`, contiguous and in order.  An
    // expert with no tokens is a ZERO-ROW range, which costs a launch's tile and reads nothing: so `n` is NEXP and
    // `bounds` is the plain prefix sum over all 128 counts.
    h_bounds.assign((size_t) NEXP + 1, 0);
    for (int e = 0; e < NEXP; ++e) h_bounds[(size_t) e + 1] = h_bounds[(size_t) e] + pf_counts[(size_t) e];
    CK(cudaMemcpyAsync(mmq_bounds, h_bounds.data(), sizeof(int32_t) * (size_t) (NEXP + 1), cudaMemcpyHostToDevice,
                       stream));
    CK(cudaMemcpyAsync(pf_tok, pf_tok_h.data(), sizeof(int32_t) * (size_t) n_jobs, cudaMemcpyHostToDevice, stream));
    CK(cudaMemcpyAsync(pf_tokw, pf_tokw_h.data(), sizeof(float) * (size_t) n_jobs, cudaMemcpyHostToDevice, stream));
    CK(cudaMemcpyAsync(pf_by_tok, pf_by_tok_h.data(), sizeof(int32_t) * (size_t) n_jobs, cudaMemcpyHostToDevice, stream));
    // the activation image: row i is token pf_tok[i]'s column of `work.cur2`, packed into MMQ's row-major form
    gather_cols_kernel<<<dim3(gs_blocks(NE), (unsigned) n_jobs), 256, 0, stream>>>(work.cur2, pf_tok, mmq_src, NE,
                                                                                   ncols);
    slender::prefill::mmq::quantize(mmq_src, nullptr, mmq_xq, L.gu_type, NE, NE, n_jobs, stream);
    CK(cudaMemsetAsync(work.moe, 0, sizeof(float) * (size_t) NE * (size_t) ncols, stream));
    const int max_rows = *std::max_element(pf_counts.begin(), pf_counts.end());   // the most tokens ONE expert has
    if (max_rows <= 0) return true;
    const unsigned char* base = (const unsigned char*) L.dev;
    // {s_gate, s_up, s_down, 0} an expert, on the DEVICE: the offset table `scale_gu_rows` / `scale_down_rows` walk
    const bool scaled = b.gu_scale.present() || b.dn_scale.present();
    if (scaled) tails_gather_kernel<<<(NEXP + 255) / 256, 256, 0, stream>>>(
        mmq_tails, b.gu_scale.present() ? b.gu_scale.f() : nullptr, b.dn_scale.present() ? b.dn_scale.f() : nullptr);
    // ---- gate/up ----
    slender::prefill::mmq::Product gu;
    gu.w = base;
    gu.type = L.gu_type;
    gu.w_rows = 2 * NFF;
    gu.w_cols = NE;
    gu.expert_bytes = L.gu_bytes / (size_t) NEXP;
    gu.n = NEXP;
    gu.xq = mmq_xq;
    gu.bounds = mmq_bounds;
    gu.ids = mmq_ids;
    gu.total_rows = n_jobs;
    gu.max_rows = max_rows;
    gu.dst = mmq_gu;
    gu.ld_dst = 2 * NFF;
    mmq_ctx->run(gu, stream);
    if (scaled)
        slender::prefill::mmq::scale_gu_rows(mmq_gu, 2 * NFF, NFF, mmq_bounds, NEXP, mmq_tails, 0, n_jobs, stream);
    // the exact Situ (beta 4, lb 25), FP32 in and out, over every job's gate/up row pair
    situ_f32_kernel<<<dim3((NFF + 255) / 256, (unsigned) n_jobs), 256, 0, stream>>>(mmq_gu, mmq_h, n_jobs, NFF);
    CK(cudaGetLastError());
    // and its q8_1 image for the down product: the down weight's activation contract
    slender::prefill::mmq::quantize(mmq_h, nullptr, mmq_hq, L.dn_type, NFF, NFF, n_jobs, stream);
    // ---- down ----
    slender::prefill::mmq::Product dn;
    dn.w = base + L.gu_bytes;
    dn.type = L.dn_type;
    dn.w_rows = NE;
    dn.w_cols = NFF;
    dn.expert_bytes = L.dn_bytes / (size_t) NEXP;
    dn.n = NEXP;
    dn.xq = mmq_hq;
    dn.bounds = mmq_bounds;
    dn.ids = mmq_ids;
    dn.total_rows = n_jobs;
    dn.max_rows = max_rows;
    dn.dst = mmq_dn;
    dn.ld_dst = NE;
    mmq_ctx->run(dn, stream);
    if (b.dn_scale.present())
        slender::prefill::mmq::scale_down_rows(mmq_dn, NE, mmq_bounds, NEXP, mmq_tails, n_jobs, stream);
    // ---- the weighted scatter: dst[tok[row]] += y[row] * w[row] (the router's weight; s_down is already in `y`) ----
    scatter_add_rows_kernel<<<dim3(gs_blocks(NE), (unsigned) ncols), 256, 0, stream>>>(mmq_dn, pf_tokw, pf_by_tok,
                                                                                        work.moe, ncols, NE);
    return true;
}

bool GpuModel::Impl::moe_grouped(const Block& b, int ncols) {
    if (!grouped_ok || !moe_grouped_on || gemv_prefill || ncols < kPfMoeCols || !prefill_moe_tiles_ok()) return false;
    if (std::getenv("SLENDER_INK2_PINNED_DIRECT") != nullptr) return false;   // the MR-7b UVA opt-in keeps its path
    const LayerExperts& L = b.ex;
    if (L.where == Residency::Missing) return false;
    const int n_jobs = ncols * TOPK;
    if (n_jobs > stage_jobs) return false;
    // The scale vectors are DEVICE pointers (or absent).  They are handed to the two kernels that read `*s_dev` on the
    // device; nothing here reads through them on the host.
    const float* s_gu_d = b.gu_scale.present() ? b.gu_scale.f() : nullptr;
    const float* s_dn_d = b.dn_scale.present() ? b.dn_scale.f() : nullptr;
    const size_t gu_e = L.gu_bytes / (size_t) NEXP, dn_e = L.dn_bytes / (size_t) NEXP;
    // A pinned layer needs room for at least one expert in one staging buffer; decide that before doing any work.
    const size_t one = res.staging_bytes() / 2;
    const bool resident = L.where == Residency::Vram;
    if (!resident && (res.stage(0) == nullptr || res.stage(1) == nullptr || gu_e + dn_e == 0 ||
                      gu_e + dn_e > one))
        return false;   // no room to stage: the per-job path

    // ---- the router's picks, ONE round trip a layer ----
    // ids/weights are rank-major (`ids[r*ncols + col]`, what router_topk writes), so a bucket entry is
    // ids[col + r*ncols] / weights[col + r*ncols]; the read-back is two buffers and two drains.
    read_back(pf_ids_h.data(), work.ids, sizeof(int32_t) * (size_t) n_jobs, stream);
    read_back(pf_wts_h.data(), work.weights, sizeof(float) * (size_t) n_jobs, stream);

    // ---- host bucketing: expert-major runs, each keeping the router's own rank order ----
    std::fill(pf_counts.begin(), pf_counts.end(), 0);
    for (int t = 0; t < ncols; ++t)
        for (int r = 0; r < TOPK; ++r) {
            const int e = pf_ids_h[(size_t) r * ncols + t];
            if (e < 0 || e >= NEXP) return false;
            ++pf_counts[(size_t) e];
        }
    int at = 0;
    for (int e = 0; e < NEXP; ++e) {
        pf_off[(size_t) e] = at;
        at += pf_counts[(size_t) e];
        pf_fill[(size_t) e] = 0;
    }
    for (int t = 0; t < ncols; ++t)
        for (int r = 0; r < TOPK; ++r) {
            const int e = pf_ids_h[(size_t) r * ncols + t];
            const int slot = pf_off[(size_t) e] + pf_fill[(size_t) e]++;
            pf_tok_h[(size_t) slot] = t;
            pf_tokw_h[(size_t) slot] = pf_wts_h[(size_t) r * ncols + t];
        }
    pf_active.clear();
    for (int e = 0; e < NEXP; ++e)
        if (pf_counts[(size_t) e] > 0) pf_active.push_back(e);
    CK(cudaMemcpyAsync(pf_tok, pf_tok_h.data(), sizeof(int32_t) * (size_t) n_jobs, cudaMemcpyHostToDevice, stream));
    CK(cudaMemcpyAsync(pf_tokw, pf_tokw_h.data(), sizeof(float) * (size_t) n_jobs, cudaMemcpyHostToDevice, stream));
    // the combine is an accumulation, so the layer's output starts at zero
    CK(cudaMemsetAsync(work.moe, 0, sizeof(float) * (size_t) NE * (size_t) ncols, stream));

#if defined(SLENDER_USE_HIP)
    // gfx11: one matrix-core product over every routed expert, NVFP4 decoded inside it (SLENDER_INK2_NO_WMMA=1 off)
    if (resident && L.gu_type == 40 && L.dn_type == 40 && gu_e == (size_t) (2 * NFF) * (NE / 64 * 36) &&
        dn_e == (size_t) NE * (NFF / 64 * 36)) {
        ProfZone zr(PC_MOE_RES);
        const unsigned char* gu0 = (const unsigned char*) L.dev;
        const slender::ink2wmma::MoeLayer ml{gu0, gu0 + L.gu_bytes, gu_e, dn_e, s_gu_d, s_dn_d, work.cur2, work.moe,
                                            pf_counts.data(), pf_off.data(), pf_tok_h.data(), pf_wts_h.data(),
                                            pf_ids_h.data(), ncols, TOPK, NEXP, NE, NFF};
        if (slender::ink2wmma::moe(ml, stream)) return true;
    }
#endif

    if (resident) {
        ProfZone zr(PC_MOE_RES);
        const unsigned char* gu0 = (const unsigned char*) L.dev;
        const unsigned char* dn0 = gu0 + L.gu_bytes;
        for (int e : pf_active) {
            moe_expert_rows(L.gu_type, L.dn_type, gu0 + (size_t) e * gu_e, dn0 + (size_t) e * dn_e,
                            pf_counts[(size_t) e], pf_tok + pf_off[(size_t) e], pf_tokw + pf_off[(size_t) e],
                            s_gu_d ? s_gu_d + e : nullptr, s_dn_d ? s_dn_d + e : nullptr, work.moe);
        }
        return true;
    }

    // ---- pinned: stage the active experts into two buffers on a second stream, ping-ponged, while the compute
    // stream runs the batch before.  One H2D an expert a batch (not per job), and the copy of batch b+1 overlaps the
    // compute of batch b.
    const int by_cap = (int) (std::min)((size_t) kPfMaxBatch,
                                             res.staging_pair_bytes() / (gu_e + dn_e));
    if (by_cap <= 0) return false;
    const int n_active = (int) pf_active.size();
    const uint8_t* dn_host = L.host + L.gu_bytes;

    // Fill one buffer with a batch: every gu slice, then every dn slice, so the runs are contiguous.
    auto fill_buf = [&](int buf, int base, int n_batch, size_t* span_out) {
        if (pf_armed[buf]) CK(cudaStreamWaitEvent(copy_stream, ev_done[buf], 0));
        size_t at = 0;
        for (int i = 0; i < n_batch; ++i) {
            const int e = pf_active[(size_t) (base + i)];
            CK(cudaMemcpyAsync(res.stage(buf) + at, L.host + (size_t) e * gu_e, gu_e, cudaMemcpyHostToDevice,
                               copy_stream));
            at += gu_e;
        }
        const size_t span = at;
        for (int i = 0; i < n_batch; ++i) {
            const int e = pf_active[(size_t) (base + i)];
            CK(cudaMemcpyAsync(res.stage(buf) + span + (size_t) i * dn_e, dn_host + (size_t) e * dn_e, dn_e,
                               cudaMemcpyHostToDevice, copy_stream));
        }
        CK(cudaEventRecord(ev_copied[buf], copy_stream));
        *span_out = span;
    };
    auto run_buf = [&](int buf, int base, int n_batch, size_t span) {
        CK(cudaStreamWaitEvent(stream, ev_copied[buf], 0));
        {
            ProfZone zc(PC_PIN_COMP);
            for (int i = 0; i < n_batch; ++i) {
                const int e = pf_active[(size_t) (base + i)];
                moe_expert_rows(L.gu_type, L.dn_type, res.stage(buf) + (size_t) i * gu_e,
                                res.stage(buf) + span + (size_t) i * dn_e, pf_counts[(size_t) e],
                                pf_tok + pf_off[(size_t) e], pf_tokw + pf_off[(size_t) e],
                                s_gu_d ? s_gu_d + e : nullptr, s_dn_d ? s_dn_d + e : nullptr, work.moe);
            }
        }
        CK(cudaEventRecord(ev_done[buf], stream));
        pf_armed[buf] = true;
    };

    int base = 0, buf = 0;
    int nb = std::min(by_cap, n_active);
    size_t span = 0;
    fill_buf(0, 0, nb, &span);   // the first batch's H2D starts now; nothing to prefetch behind yet
    int next_base = nb;
    while (next_base < n_active) {
        const int nb2 = std::min(by_cap, n_active - next_base);
        size_t span2 = 0;
        fill_buf(buf ^ 1, next_base, nb2, &span2);   // the next batch flies while this one computes
        run_buf(buf, base, nb, span);
        base = next_base;
        nb = nb2;
        span = span2;
        next_base += nb2;
        buf ^= 1;
    }
    run_buf(buf, base, nb, span);
    return true;
}

bool GpuModel::Impl::moe_grouped_alloc() {
    pf_tok_h.resize((size_t) stage_jobs);
    pf_tokw_h.resize((size_t) stage_jobs);
    pf_ids_h.resize((size_t) stage_jobs);
    pf_wts_h.resize((size_t) stage_jobs);
    pf_counts.assign((size_t) NEXP, 0);
    pf_off.assign((size_t) NEXP, 0);
    pf_fill.assign((size_t) NEXP, 0);
    pf_active.reserve((size_t) NEXP);
    if (cudaMalloc((void**) &pf_tok, sizeof(int32_t) * (size_t) stage_jobs) != cudaSuccess) return false;
    if (cudaMalloc((void**) &pf_tokw, sizeof(float) * (size_t) stage_jobs) != cudaSuccess) return false;
    if (cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking) != cudaSuccess) return false;
    for (int i = 0; i < 2; ++i) {
        if (cudaEventCreateWithFlags(&ev_copied[i], cudaEventDisableTiming) != cudaSuccess) return false;
        if (cudaEventCreateWithFlags(&ev_done[i], cudaEventDisableTiming) != cudaSuccess) return false;
        pf_armed[i] = false;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// MR-7b.2 P3b: the pinned layers' CPU doorbell.
//
// One `cudaHostAllocMapped` block holds the request/answer protocol and the I/O of a request (M tokens of `x`, the
// router's picks and weights, M tokens of `out`), and one AVX2 pool (ink2_cpu_moe.cpp) answers it.  The GPU reaches the
// block through `cudaHostGetDevicePointer` rather than assuming UVA: the same discipline the pinned arena uses, and a
// pointer the GPU cannot reach is worse than a refusal.
//
// The pool's per-expert scales are copied out of the DEVICE scale tensors here, once (512 B a layer): they are
// `cudaMalloc` memory, and the CPU cannot dereference a device pointer.  A layer with no scale tensor (L20..L23) keeps
// both vectors empty, which the pool reads as 1.0f.
// ---------------------------------------------------------------------------------------------------------------
bool GpuModel::Impl::cpu_moe_open() {
    if (res.pinned_layers().empty()) return false;
    const char* en = std::getenv("SLENDER_INK2_CPU_MOE");
    const char* no = std::getenv("SLENDER_INK2_NO_CPU_MOE");
    const bool explicit_off = (en != nullptr && en[0] == '0') || (no != nullptr && no[0] == '1');
    const bool explicit_on = (en != nullptr && en[0] == '1');
    if (explicit_off) return false;
    if (!explicit_on) {
        // When fused NVFP4 ExpertCache covers all pinned layers (including 12 GB with 548 MiB staging + multi-region
        // arena lending -> >99% outer hit rate in VRAM at GPU bandwidth), stay on GPU ExpertCache by default;
        // auto-enable CpuMoe only when ExpertCache cannot cover the pinned layers (e.g. mixed-quant GGUFs) or when
        // explicitly requested via SLENDER_INK2_CPU_MOE=1.
        if (fused_decode && expert_cache.covers_all_pinned(res)) {
            return false;
        }
    }
    if (!cpu_moe_have_avx2()) {
        std::fprintf(stderr, "ink2gpu: this CPU has no AVX2/FMA; the pinned layers keep PCIe/ExpertCache\n");
        return false;
    }
    void* host = nullptr;
    if (cudaHostAlloc(&host, sizeof(CpuMoeIo), cudaHostAllocMapped) != cudaSuccess) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "ink2gpu: the CPU MoE doorbell block could not be pinned; the pinned layers keep PCIe "
                             "staging\n");
        return false;
    }
    void* dev = nullptr;
    if (cudaHostGetDevicePointer(&dev, host, 0) != cudaSuccess || dev == nullptr) {
        (void) cudaGetLastError();
        cudaFreeHost(host);
        std::fprintf(stderr, "ink2gpu: the CPU MoE doorbell block is not mapped into the device's address space; the "
                             "pinned layers keep PCIe staging\n");
        return false;
    }
    cpu_io = (CpuMoeIo*) host;
    cpu_io_dev = (CpuMoeIo*) dev;
    std::memset(cpu_io, 0, sizeof(CpuMoeIo));

    // ---- one descriptor a pinned layer ----
    cpu_layers.assign((size_t) NPHYS, CpuMoeLayer{});
    int supported = 0;
    for (int phys = 0; phys < NPHYS; ++phys) {
        const Block& b = blocks[(size_t) phys];
        const LayerExperts& L = b.ex;
        if (L.where != Residency::Pinned || L.host == nullptr) continue;
        CpuMoeLayer& c = cpu_layers[(size_t) phys];
        c.gu = L.host;
        c.dn = L.host + L.gu_bytes;
        const size_t ne = (size_t) NEXP;
        c.gu_expert_bytes = L.gu_bytes / ne;
        c.dn_expert_bytes = L.dn_bytes / ne;
        c.gu_row = row_bytes(L.gu_type, NE);
        c.dn_row = row_bytes(L.dn_type, NFF);
        c.gu_type = L.gu_type;
        c.dn_type = L.dn_type;
        c.gu_rows = L.gu_out;   // 2 * NFF
        c.dn_rows = L.dn_out;   // NE
        c.ok = cpu_moe_type_ok(L.gu_type, NE) && cpu_moe_type_ok(L.dn_type, NFF) &&
               c.gu_expert_bytes > 0 && c.dn_expert_bytes > 0 && c.gu_row > 0 && c.dn_row > 0 &&
               c.gu_rows == 2 * NFF && c.dn_rows == NE;
        // the per-expert scale vectors, copied OUT of the device once: `gu_scale.p` is a `cudaMalloc` the CPU cannot
        // read, and `W::p` is the pointer itself (not a call).  Each return value is checked by hand: `CK` stringifies
        // its whole argument, and a long comma-laden copy call inside its expansion does not parse cleanly under nvcc.
        if (b.gu_scale.present()) {
            c.s_gu.resize((size_t) NEXP);
            float* to = c.s_gu.data();
            const cudaError_t e = cudaMemcpyAsync(to, b.gu_scale.p, sizeof(float) * (size_t) NEXP,
                                                  cudaMemcpyDeviceToHost, stream);
            if (e != cudaSuccess) {
                std::fprintf(stderr, "ink2gpu: the layer %d gate/up scale copy failed: %s\n", phys,
                             cudaGetErrorString(e));
                std::exit(1);
            }
        }
        if (b.dn_scale.present()) {
            c.s_dn.resize((size_t) NEXP);
            float* to = c.s_dn.data();
            const cudaError_t e = cudaMemcpyAsync(to, b.dn_scale.p, sizeof(float) * (size_t) NEXP,
                                                  cudaMemcpyDeviceToHost, stream);
            if (e != cudaSuccess) {
                std::fprintf(stderr, "ink2gpu: the layer %d down scale copy failed: %s\n", phys,
                             cudaGetErrorString(e));
                std::exit(1);
            }
        }
        if (c.ok) ++supported;
    }
    if (supported == 0) {
        cudaFreeHost(cpu_io);
        cpu_io = cpu_io_dev = nullptr;
        cpu_layers.clear();
        std::fprintf(stderr, "ink2gpu: no pinned layer's quant types have a CPU row kernel; they keep PCIe staging\n");
        return false;
    }
    CK(cudaStreamSynchronize(stream));   // the two scale copies above

    const char* thr_env = std::getenv("SLENDER_INK2_CPU_THREADS");
    cpu_threads = (thr_env != nullptr && thr_env[0] != '\0') ? std::atoi(thr_env) : 0;   // 0 = auto P-core topology
    cpu_pool = std::make_unique<CpuMoe>();
    std::string err;
    if (!cpu_pool->open(cpu_io, cpu_layers, cpu_threads, err)) {
        std::fprintf(stderr, "ink2gpu: the CPU MoE pool could not start (%s); the pinned layers keep PCIe staging\n",
                     err.c_str());
        cpu_pool.reset();
        cudaFreeHost(cpu_io);
        cpu_io = cpu_io_dev = nullptr;
        cpu_layers.clear();
        return false;
    }
    cpu_on = true;
    std::fprintf(stderr, "ink2gpu: pinned-layer CPU AVX2/FMA MoE on: %d of %d pinned layer(s), %d thread(s) [%s] "
                         "(SLENDER_INK2_CPU_MOE=0 disables)\n",
                 supported, (int) res.pinned_layers().size(), cpu_pool->threads(),
                 cpu_pool->affinity_note().c_str());
    return true;
}


/// MR-7b: one layer's routed experts.  A resident layer's kernels read the pair where it lies.  A pinned layer's
/// routed experts are gathered into the permanent per-token staging (TOPK experts, not the 546 MiB pair) by one
/// kernel, and the scales are copied with them, so the arithmetic afterwards is identical.  MR-7b.2 P3b adds a third
/// case, taken first: a pinned layer the CPU pool can compute runs over the mapped doorbell (see cpu_moe_open).
void GpuModel::Impl::moe_apply(const Block& b, int ncols, int base, int il) {
    (void) base;
    const LayerExperts& L = b.ex;
    if (L.where == Residency::Missing) {
        std::fprintf(stderr, "ink2gpu: layer %d has no expert weights\n", b.phys);
        std::exit(1);
    }
    // Route low-coverage pinned outer layers to CPU AVX2/FMA MoE BEFORE ExpertCache UVA fallback during decode/verify!
    if (ncols >= 1 && ncols <= kCpuMoeCols && cpu_handles_layer(b.phys)) {
        ProfZone zc(PC_PIN_COMP);
        cpu_moe_apply(cpu_io_dev, work.cur2, work.ids, work.weights, work.moe, b.phys, ncols, ncols, stream);
        if (graph_pos_top < 0) ++cpu_steps;
        return;
    }
    // MR-7c P8 Step 4: a pinned NVFP4 outer layer managed by ExpertCache runs via device pointer tables (VRAM pool +
    // Prompt Loan + UVA cold fallback) even on non-fused-trunk models (e.g. mixed-quant GGUFs) with zero host syncs!
    // Covers both decode (`ncols == 1`) and batched DSpark verify (`verify_mode && ncols <= kVerifyMax`), row-invariant.
    if (fused_decode && (ncols == 1 || (verify_mode && ncols <= kVerifyMax)) &&
        expert_cache.has_layer(b.phys) && L.gu_type == 40 && L.dn_type == 40 &&
        d_moe_xq != nullptr && d_moe_hq != nullptr) {
        ProfZone zc(PC_PIN_COMP);
        const int nj = ncols * TOPK;
        moe_build_jobs(work.ids, work.weights, ncols, TOPK, d_jobs, stream);
        quantize_q8_1(work.cur2, d_moe_xq, NE, ncols, stream);
        const float* s_gu_d = b.gu_scale.present() ? b.gu_scale.f() : nullptr;
        const float* s_dn_d = b.dn_scale.present() ? b.dn_scale.f() : nullptr;
        moe_gu_situ_q8_fused(nullptr, 0, expert_cache.gu_ptrs(b.phys), s_gu_d, d_jobs, nj, d_moe_xq, d_moe_hq, ncols,
                             stream);
        moe_down_finish_q8_fused(nullptr, 0, expert_cache.dn_ptrs(b.phys), s_dn_d, d_jobs, d_moe_hq, nullptr,
                                 nullptr, nullptr, nullptr, work.moe, 0, ncols, stream);
        return;
    }
    // Same fused dp4a NVFP4 path for VRAM-resident NVFP4 layers on non-fused-trunk models (e.g. UD-IQ4_XS),
    // keeping decode (`ncols == 1`) and DSpark verify (`ncols = 2..8`) 100% row-invariant and graph-capturable.
    if (fused_decode && (ncols == 1 || (verify_mode && ncols <= kVerifyMax)) &&
        L.where == Residency::Vram && L.gu_type == 40 && L.dn_type == 40 &&
        d_moe_xq != nullptr && d_moe_hq != nullptr) {
        ProfZone zr(PC_MOE_RES);
        const int nj = ncols * TOPK;
        const size_t gu_e = L.gu_bytes / (size_t) NEXP, dn_e = L.dn_bytes / (size_t) NEXP;
        const unsigned char* gu = (const unsigned char*) L.dev;
        const unsigned char* dn = gu + L.gu_bytes;
        const float* s_gu_d = b.gu_scale.present() ? b.gu_scale.f() : nullptr;
        const float* s_dn_d = b.dn_scale.present() ? b.dn_scale.f() : nullptr;
        moe_build_jobs(work.ids, work.weights, ncols, TOPK, d_jobs, stream);
        quantize_q8_1(work.cur2, d_moe_xq, NE, ncols, stream);
        moe_gu_situ_q8_fused(gu, gu_e, nullptr, s_gu_d, d_jobs, nj, d_moe_xq, d_moe_hq, ncols, stream);
        moe_down_finish_q8_fused(dn, dn_e, nullptr, s_dn_d, d_jobs, d_moe_hq, nullptr,
                                 nullptr, nullptr, nullptr, work.moe, 0, ncols, stream);
        return;
    }
    const int n_jobs = ncols * TOPK;
    const float* s_gu_d = b.gu_scale.present() ? b.gu_scale.f() : nullptr;
    const float* s_dn_d = b.dn_scale.present() ? b.dn_scale.f() : nullptr;
    const size_t gu_e = L.gu_bytes / (size_t) NEXP, dn_e = L.dn_bytes / (size_t) NEXP;

    // MR-7c P8 Step 3 + Stage 2 Prefill + Queue 3 Tasks 3.9/3.10: 2-term NVFP4 grouped MoE prefill (Blackwell
    // sm_120a 256x128 mxf4nvf4 TC / Ada sm_89 128x128 FP16 TC). Handles:
    //   1. VRAM-resident layers (`L.dev`),
    //   2. Pinned NVFP4 layers that fit whole in contiguous `res.stage(0)` via overlapped `copy_stream` (12-16 GB),
    //   3. Pinned NVFP4 layers when `L.gu_bytes + L.dn_bytes > res.staging_bytes()` (8-10 GB): read directly via
    //      `expert_cache.gu_ptrs`/`dn_ptrs` (permanent VRAM pool + UVA `L.devmap`) or `L.devmap` with zero staging overflow!
    const bool can_stage_whole = (L.where == Residency::Pinned && L.host != nullptr && copy_stream != nullptr &&
                                  res.staging_contiguous() && L.gu_bytes + L.dn_bytes <= res.staging_bytes());
    const bool can_uva_direct = (L.where == Residency::Pinned && L.devmap != nullptr);
    if (fp4_prefill_on && !gemv_prefill && ncols >= kPfMoeCols && L.gu_type == 40 && L.dn_type == 40 &&
        pf_ws != nullptr && (L.where == Residency::Vram || can_stage_whole || can_uva_direct)) {
        int slice = std::min(ncols, 2048);
        while (slice > 64 && pf_ws_bytes < fp4pf::scratch_bytes(slice)) slice >>= 1;
        if (pf_ws_bytes >= fp4pf::scratch_bytes(slice)) {
            const unsigned char* gu = nullptr;
            const unsigned char* dn = nullptr;
            const uint8_t* const* gu_ptrs = nullptr;
            const uint8_t* const* dn_ptrs = nullptr;
            const bool is_pinned = (L.where == Residency::Pinned);
            if (!is_pinned) {
                gu = (const unsigned char*) L.dev;
                dn = gu + L.gu_bytes;
            } else if (can_stage_whole) {
                if (staged_phys != b.phys) prefetch_pinned_layer(b.phys);
                if (staged_inflight) {
                    ProfZone zcopy(PC_PIN_COPY);
                    CK(cudaStreamWaitEvent(stream, ev_copied[0], 0));
                    staged_inflight = false;
                }
                gu = (const unsigned char*) res.stage(0);
                dn = gu + L.gu_bytes;
            } else if (expert_cache.has_layer(b.phys)) {
                gu_ptrs = expert_cache.gu_ptrs(b.phys);
                dn_ptrs = expert_cache.dn_ptrs(b.phys);
            } else {
                gu = (const unsigned char*) L.devmap;
                dn = gu + L.gu_bytes;
            }
            {
                ProfZone zr(is_pinned ? PC_PIN_COMP : PC_MOE_RES);
                for (int t0 = 0; t0 < ncols; t0 += slice) {
                    const int sub = std::min(slice, ncols - t0);
                    fp4pf::moe_2term_grouped(gu, gu_e, gu_ptrs, dn, dn_e, dn_ptrs, s_gu_d, s_dn_d,
                                             work.ids + t0, work.weights + t0,
                                             work.cur2 + (size_t) t0 * NE, work.moe + (size_t) t0 * NE,
                                             work.parts, pf_ws, pf_ws_bytes, sub, stream, fp4_prefill_f16, ncols);
                }
            }
            if (can_stage_whole) {
                const int next_p = next_pinned_nvfp4_after(il >= 0 ? il : b.phys);
                if (next_p >= 0) prefetch_pinned_layer(next_p);
            }
            return;
        }
    }
    if (L.where == Residency::Pinned) invalidate_staged_layer();

    // MR-7c P7a Part 2b: a wide chunk's routed experts on the fused MMQ (its own router read-back, bucketing and
    // Combine).  It is taken before the grouped BF16 path, and returns false (nothing launched) wherever MMQ cannot run
    // this layer - a staged pinned layer, a type MMQ has no instance for, or the oracle's switch.
    if (moe_mmq_group(b, ncols)) return;

    // MR-7b.2 P1b: a wide chunk takes the grouped bucket path (it does its own router read-back and combine); every
    // narrower chunk, and the SLENDER_INK2_GEMV_PREFILL=1 oracle, keeps the per-job path below bit for bit.
    if (moe_grouped(b, ncols)) return;

    moe_build_jobs(work.ids, work.weights, ncols, TOPK, d_jobs, stream);

    // MR-7c P7a: a one-column decode of an NVFP4 pair takes the dp4a dot.  The decision is a pure function of the
    // layer's types and the switches, so a capture and every replay of it make the same one - and nothing on the path
    // reads the router back to the host, which is what lets the resident layers stay inside the step's graph.
    const bool dp4a = mmvq_on && ncols == 1 && L.gu_type == 40 && L.dn_type == 40;

    if (L.where == Residency::Vram) {
        ProfZone zr(PC_MOE_RES);   // resident: the three product launches and the combines
        // the pair is resident: the product kernels read it where it lies
        const unsigned char* gu = (const unsigned char*) L.dev;
        const unsigned char* dn = gu + L.gu_bytes;
        if (dp4a)
            moe_experts_jobs_q8(L.gu_type, L.dn_type, gu, dn, gu_e, dn_e, s_gu_d, s_dn_d, d_jobs, n_jobs, work.cur2,
                                ncols, work.parts, d_moe_xq, d_moe_hq, stream);
        else
            moe_experts_jobs(L.gu_type, L.dn_type, gu, dn, gu_e, dn_e, s_gu_d, s_dn_d, d_jobs, n_jobs, work.cur2, ncols,
                             work.parts, stream);
        for (int t = 0; t < ncols; ++t)
            moe_combine_at(work.parts, work.weights + (size_t) t, work.moe + (size_t) t * NE, NE, t * TOPK, TOPK, ncols,
                           stream);
        return;
    } else if (L.devmap != nullptr && (st_gu == nullptr || std::getenv("SLENDER_INK2_PINNED_DIRECT") != nullptr)) {
        ProfZone zr(PC_MOE_RES);   // read in place through the UVA alias: GPU work only, no host round trip
        // MR-7b: the pinned pair, read in place through the UVA alias.  The kernels already take the bytes between two
        // experts and a device pointer, so an arena the device can address needs no gather at all: the same three
        // launches as a resident layer, no host round trip, no staging copy.
        const unsigned char* gu = (const unsigned char*) L.devmap;
        const unsigned char* dn = gu + L.gu_bytes;
        if (dp4a)
            moe_experts_jobs_q8(L.gu_type, L.dn_type, gu, dn, gu_e, dn_e, s_gu_d, s_dn_d, d_jobs, n_jobs, work.cur2,
                                ncols, work.parts, d_moe_xq, d_moe_hq, stream);
        else
            moe_experts_jobs(L.gu_type, L.dn_type, gu, dn, gu_e, dn_e, s_gu_d, s_dn_d, d_jobs, n_jobs, work.cur2, ncols,
                             work.parts, stream);
        for (int t = 0; t < ncols; ++t)
            moe_combine_at(work.parts, work.weights + (size_t) t, work.moe + (size_t) t * NE, NE, t * TOPK, TOPK, ncols,
                           stream);
        return;
    } else {
        if (L.host == nullptr || st_gu == nullptr || st_dn == nullptr) {
            std::fprintf(stderr, "ink2gpu: layer %d spilled without staging buffer or host weights\n", b.phys);
            std::exit(1);
        }
        const int sub = (std::max)(1, (std::min)(ncols, stage_tokens));
        std::vector<ExpertJob> hj((size_t) sub * TOPK), cj((size_t) sub * TOPK);
        std::vector<float> sg((size_t) sub * TOPK), sd((size_t) sub * TOPK);
        // the down region's base in the arena: the pair is stored gate/up first, then down
        const uint8_t* dn_host = L.host + L.gu_bytes;
        for (int t0 = 0; t0 < ncols; t0 += sub) {
            const int nt = std::min(sub, ncols - t0);
            const int nj = nt * TOPK;
            {
            ProfZone zcopy(PC_PIN_COPY);   // the job read-back (a full host round trip) and the H2D staging copies
            read_back(hj.data(), d_jobs + (size_t) t0 * TOPK, sizeof(ExpertJob) * (size_t) nj, stream);
            for (int i = 0; i < nj; ++i) {
                const int e = hj[(size_t) i].expert;
                if (e < 0 || e >= NEXP) {
                    std::fprintf(stderr, "ink2gpu: layer %d's router gave expert %d, outside [0,%d)\n", b.phys, e,
                                 NEXP);
                    std::exit(1);
                }
                // The arena holds ONE layer's pair back to back: gate/up at 0, down at `gu_bytes`.  The down copy has
                // to start from `dn_host`, the down region's base - reading `L.host + e * dn_e` addresses the gate/up
                // region at a different quant's geometry, so every routed expert came out as garbage (and, for a
                // Q5_0 down read out of a Q5_K region, as NaN).
                CK(cudaMemcpyAsync(st_gu + (size_t) i * gu_e, L.host + (size_t) e * gu_e, gu_e,
                                   cudaMemcpyHostToDevice, stream));
                CK(cudaMemcpyAsync(st_dn + (size_t) i * dn_e, dn_host + (size_t) e * dn_e, dn_e,
                                   cudaMemcpyHostToDevice, stream));
                cj[(size_t) i] = hj[(size_t) i];
                cj[(size_t) i].expert = i;      // the compact index in the staging copy
                // `tok` arrives chunk-global (moe_build_jobs_kernel indexes the whole chunk); `x` below is the
                // sub-batch's own base, so the activation column has to be rebased or this sub-batch reads another
                // token's column - past the end of the chunk for the last one.
                cj[(size_t) i].tok = hj[(size_t) i].tok - t0;
                cj[(size_t) i].dst = i;         // its own row in this sub-batch's parts block
                sg[(size_t) i] = 1.0f;
                sd[(size_t) i] = 1.0f;
            }
            // The per-expert scales are 4-byte device reads.  Reading them one at a time costs a stream synchronize
            // each - 16 of them a layer for the NVFP4 layers - so they are gathered on the device straight into the
            // per-job scale arrays the kernels read.  (L20..L23 carry no scale tensor and take the 1.0 path.)
            if (b.gu_scale.present() || b.dn_scale.present()) {
                std::vector<int> which((size_t) nj);
                for (int i = 0; i < nj; ++i) which[(size_t) i] = hj[(size_t) i].expert;
                if (b.gu_scale.present()) gather_scales(st_sgu, b.gu_scale.f(), which, nj, stream);
                if (b.dn_scale.present()) gather_scales(st_sdn, b.dn_scale.f(), which, nj, stream);
            } else {
                CK(cudaMemcpyAsync(st_sgu, sg.data(), sizeof(float) * (size_t) nj, cudaMemcpyHostToDevice, stream));
                CK(cudaMemcpyAsync(st_sdn, sd.data(), sizeof(float) * (size_t) nj, cudaMemcpyHostToDevice, stream));
            }
            CK(cudaMemcpyAsync(d_jobs_c, cj.data(), sizeof(ExpertJob) * (size_t) nj, cudaMemcpyHostToDevice, stream));
            }   // PC_PIN_COPY ends here: everything above is host work, H2D copies and the read-back drain
            {
            ProfZone zcomp(PC_PIN_COMP);   // the GPU work on the staged copies
            // The activations of this sub-batch start at token t0, and the staged jobs' `tok` is relative to that
            // base.  `ncols` stays the chunk width because `moe_combine_kernel` strides the weights by it.
            moe_experts_jobs(L.gu_type, L.dn_type, st_gu, st_dn, gu_e, dn_e, st_sgu, st_sdn, d_jobs_c, nj,
                             work.cur2 + (size_t) t0 * NE, ncols, work.parts + (size_t) t0 * TOPK * NE, stream);
            // the sub-batch's parts start at t0; this token's rows are `t * TOPK` inside them, so `first` is `t*TOPK`
            // relative to that base (which is what the offset pointer already is)
            for (int t = 0; t < nt; ++t)
                moe_combine_at(work.parts + (size_t) t0 * TOPK * NE, work.weights + (size_t) (t0 + t),
                               work.moe + (size_t) (t0 + t) * NE, NE, t * TOPK, TOPK, ncols, stream);
            }
        }
        return;   // the combines are already done
    }
}

void GpuModel::Impl::apply(int il, int ip, int ncols, int base) {
    const int phys = il < NPHYS ? il : CORE0 + (il - NPHYS) % (CORE1 - CORE0);
    const Block& b = blocks[(size_t) phys];
    Slot& slot = slots[(size_t) il];
    Work& w = work;
    const int c = ncols;
    // MR-7c P7b: record target feature taps for DSpark (visits 5, 23, 41 inputs -> il == 5, 29, 47).
    if (spec_on && d_taps[0] != nullptr) {
        const size_t tbytes = sizeof(float) * (size_t) c * NE;
        if (il == 5) CK(cudaMemcpyAsync(d_taps[0], w.cur, tbytes, cudaMemcpyDeviceToDevice, stream));
        else if (il == 29) CK(cudaMemcpyAsync(d_taps[1], w.cur, tbytes, cudaMemcpyDeviceToDevice, stream));
        else if (il == 47) CK(cudaMemcpyAsync(d_taps[2], w.cur, tbytes, cudaMemcpyDeviceToDevice, stream));
    }
    // MR-7c P7a: a new application overwrites every activation buffer the previous one's q8_1 images were taken
    // from, so the cache starts empty here (both single-token decode and batched M=2..8 verify / small prefill!).
    q8_new_epoch();
    // MR-7b.2 P3a: inside a captured decode the position is DATA, so these three consumers read it from
    // `d_step_args` rather than from `base`; `graph_pos_top` is the bucket top the capture was sized for (>= 0 means
    // "captured step").  Every other argument below is a fixed address or a width, which a graph may bake.
    const StepArgs* pa = graph_pos_top >= 0 ? d_step_args : nullptr;

    // MR-7c P8 Step 2 + P7b: fused decode/verify glue + fast NVFP4 MoE fast path (row-invariant for c=1..8).
    // Disabled under SLENDER_INK2_NVFP4_REF=1, SLENDER_INK2_NO_FUSED_DECODE=1, SLENDER_INK2_NO_MMVQ=1, or tensor dump.
    const bool use_fused_step = (fused_decode && (c == 1 || (verify_mode && c <= kVerifyMax)) && mmvq_on &&
                                 b.proj_fused && d_trunk_out != nullptr && d_dec_q8 != nullptr &&
                                 !ink2::dump_enabled());
    if (use_fused_step) {
        const bool defer_hist = verify_mode;
        unsigned char* q8_0 = (unsigned char*) d_dec_q8;
        unsigned char* q8_1 = q8_0 + dec_q8_ne_stride;
        unsigned char* q8_2 = q8_0 + 2 * dec_q8_ne_stride;
        unsigned char* q8_attn = q8_0 + 3 * dec_q8_ne_stride;
        // (1) Attention depth-mix + optional BF16 loop controller + RMSNorm + Q8_1 quantize
        {
            ProfZone zm(PC_MIX);
            if (!msg_on) {
                const float* rq = ip > 0 ? b.resq.f() : nullptr;
                const int nq = b.swa ? 1 : 3;
                const float* nw0 = b.swa ? b.attn_norm.f() : b.qn.f();
                const float* nw1 = b.swa ? nullptr : b.kn.f();
                const float* nw2 = b.swa ? nullptr : b.vn.f();
                mix_norm_fused((const float* const*) bank_ptrs, bank_n, w.cur, rq, nw0, nw1, nw2,
                               nullptr, q8_0, dec_q8_ne_stride, nq, NE, c, stream);
            } else {
                const int nq = b.swa ? 1 : 3;
                mix_norm_fused((const float* const*) bank_ptrs, bank_n, w.cur, b.resq.f(),
                               nullptr, nullptr, nullptr, w.inputs, nullptr, 0, nq, NE, c, stream);
                const float* nw[3] = {b.swa ? b.attn_norm.f() : b.qn.f(),
                                      b.swa ? b.attn_norm.f() : b.kn.f(),
                                      b.swa ? b.attn_norm.f() : b.vn.f()};
                for (int j = 0; j < 3; ++j) {
                    const float* inp_j = b.swa ? w.inputs : (w.inputs + (size_t) j * c * NE);
                    float* ctrl_dst = w.ctrl_scratch != nullptr ? w.ctrl_scratch : (w.xi + (size_t) j * c * NE);
                    control_bf16_fused(ctrl_dst, inp_j, w.msg + (size_t) j * c * NE,
                                       (const uint16_t*) b.ctrl_down[j].p, (const uint16_t*) b.ctrl_gain[j].p,
                                       (const uint16_t*) b.ctrl_forget[j].p, w.g64, nw[j],
                                       q8_0 + (size_t) j * dec_q8_ne_stride, NE, c, stream);
                }
            }
        }
        // (2) Fused Q8_0 attention trunk GEMV (row-invariant for c=1..8; deinterleave into work buffers when c > 1)
        float* q_ptr = (c == 1) ? (d_trunk_out + kTrunkOffQ) : w.proj;
        float* r_ptr = (c == 1) ? (d_trunk_out + kTrunkOffR) : w.proj2;
        float* gate_ptr = (c == 1) ? (d_trunk_out + kTrunkOffGate) : w.gate;
        float* sink_ptr = (c == 1) ? (d_trunk_out + kTrunkOffSink) : w.sink;
        float* xk_ptr = (c == 1) ? (d_trunk_out + (b.swa ? kTrunkOffKSwa : kTrunkOffKFull)) : w.xk;
        float* xv_ptr = (c == 1) ? (d_trunk_out + (b.swa ? kTrunkOffVSwa : kTrunkOffVFull)) : w.xv;
        float* dyn_k_ptr = b.swa ? nullptr : ((c == 1) ? (d_trunk_out + kTrunkOffKTaps) : w.dyn);
        float* dyn_v_ptr = b.swa ? nullptr : ((c == 1) ? (d_trunk_out + kTrunkOffVTaps) : w.r);
        {
            ProfZone zde(PC_DENSE);
            if (c == 1) {
                if (b.swa && !msg_on) {
                    gemv_q8(8, b.proj.p, q8_0, d_trunk_out, NE, kTrunkProjSwa, 1, stream);
                } else if (b.swa) {
                    gemv_q8(8, b.proj.p, q8_0, d_trunk_out, NE, kTrunkProjQ, 1, stream);
                    gemv_q8(8, b.k.p, q8_1, xk_ptr, NE, KVROW, 1, stream);
                    gemv_q8(8, b.v.p, q8_2, xv_ptr, NE, KVROW, 1, stream);
                } else {
                    gemv_q8(8, b.proj.p, q8_0, d_trunk_out, NE, kTrunkProjQ, 1, stream);
                    gemv_q8(8, b.k.p, q8_1, xk_ptr, NE, kTrunkProjKVFull, 1, stream);
                    gemv_q8(8, b.v.p, q8_2, xv_ptr, NE, kTrunkProjKVFull, 1, stream);
                }
            } else {
                if (b.swa && !msg_on) {
                    gemv_q8(8, b.proj.p, q8_0, d_trunk_out, NE, kTrunkProjSwa, c, stream);
                    trunk_deinterleave(d_trunk_out, q_ptr, r_ptr, gate_ptr, sink_ptr, xk_ptr, xv_ptr, 1, c, stream);
                } else if (b.swa) {
                    gemv_q8(8, b.proj.p, q8_0, d_trunk_out, NE, kTrunkProjQ, c, stream);
                    trunk_deinterleave(d_trunk_out, q_ptr, r_ptr, gate_ptr, sink_ptr, nullptr, nullptr, 0, c, stream);
                    gemv_q8(8, b.k.p, q8_1, xk_ptr, NE, KVROW, c, stream);
                    gemv_q8(8, b.v.p, q8_2, xv_ptr, NE, KVROW, c, stream);
                } else {
                    gemv_q8(8, b.proj.p, q8_0, d_trunk_out, NE, kTrunkProjQ, c, stream);
                    trunk_deinterleave(d_trunk_out, q_ptr, r_ptr, gate_ptr, sink_ptr, nullptr, nullptr, 0, c, stream);
                    gemv_q8(8, b.k.p, q8_1, d_trunk_out, NE, kTrunkProjKVFull, c, stream);
                    trunk_kv_deinterleave(d_trunk_out, xk_ptr, dyn_k_ptr, c, stream);
                    gemv_q8(8, b.v.p, q8_2, d_trunk_out, NE, kTrunkProjKVFull, c, stream);
                    trunk_kv_deinterleave(d_trunk_out, xv_ptr, dyn_v_ptr, c, stream);
                }
            }
        }
        // (3) Fused decode_prepare: l2clip(Q,R,K) + tau + sconv(K,V) + vnorm(V) + kv_store/scratch + hist_push(hk,hv)
        const bool is_sparse_full = !b.swa && sparse_full_slot(il);
        if (!is_sparse_full && pa == nullptr) ensure_cap(slot, base + c - 1);
        if (defer_hist) {
            const size_t kvb = sizeof(float) * (size_t) c * KVROW;
            CK(cudaMemcpyAsync(d_vhist_xk + (size_t) il * kVerifyMax * KVROW, xk_ptr, kvb, cudaMemcpyDeviceToDevice, stream));
            CK(cudaMemcpyAsync(d_vhist_xv + (size_t) il * kVerifyMax * KVROW, xv_ptr, kvb, cudaMemcpyDeviceToDevice, stream));
        }
        {
            ProfZone zcv(PC_CONV);
            float* ks = is_sparse_full ? (d_kvscratch + ((size_t) il * 2 + 0) * KVROW) : nullptr;
            float* vs = is_sparse_full ? (d_kvscratch + ((size_t) il * 2 + 1) * KVROW) : nullptr;
            void* ck = is_sparse_full ? nullptr : slot.ck;
            void* cv = is_sparse_full ? nullptr : slot.cv;
            const int hadamard_qk = (is_sparse_full && sparse.kv_k == KV_MODE_NVFP4) ? 1 : 0;
            decode_prepare_fused(q_ptr, r_ptr, xk_ptr, xv_ptr, b.qclip.f(), b.relclip.f(),
                                 b.kconv.f(), b.vconv.f(), dyn_k_ptr, dyn_v_ptr,
                                 slot.hk, slot.filled_k, slot.hv, slot.filled_v, ks, vs,
                                 kv_mode, ck, cv, b.swa ? 1 : 0, slot.cap, base, pa,
                                 tau_alpha, tau_floor, defer_hist ? 0 : 1, c, stream, hadamard_qk);
        }
        // (4) Attention (SWA / Split-K Flash / PagedSparseKV)
        {
            ProfZone za(b.swa ? PC_ATTN_SWA : PC_ATTN_FULL);
            if (is_sparse_full) {
                const int64_t n_k = (int64_t) (pa != nullptr ? graph_pos_top : base + c - 1) + 1;
                const int splits = attention_splits(n_k);
                if (pa == nullptr) ensure_flash_partial(splits);
                sparse_attention(il, c, base, pa != nullptr, q_ptr, r_ptr, sink_ptr, w.attn);
            } else if (pa == nullptr) {
                if (b.swa && swa_gqa3_on && kv_mode == KV_MODE_Q8 && !acc_double()) {
                    ensure_flash_partial(kSwaSplits);
                    attention_swa_gqa3_q8(q_ptr, slot.ck, slot.cv, r_ptr, sink_ptr, b.relbias.f(), base, c,
                                          d_flash_partial, w.attn, stream);
                } else if (!b.swa && flash_attn) {
                    const int splits = attention_splits((int64_t) base + c);
                    ensure_flash_partial(splits);
                    attention_flash(kv_mode, q_ptr, slot.ck, slot.cv, r_ptr, sink_ptr, b.relbias.f(), base, nullptr, c,
                                    0, splits, splits > 1 ? d_flash_partial : nullptr, w.attn, stream);
                } else {
                    attention_n(kv_mode, q_ptr, slot.ck, slot.cv, r_ptr, sink_ptr, b.relbias.f(), base, nullptr, c,
                                b.swa ? 1 : 0, slot.cap, w.attn, stream);
                }
            } else {
                const int key_pos = graph_pos_top;
                const int lo = b.swa ? (key_pos - RELEXT + 1 > 0 ? key_pos - RELEXT + 1 : 0) : 0;
                const int n_k = key_pos - lo + 1;
                if (b.swa && swa_gqa3_on && kv_mode == KV_MODE_Q8 && !acc_double()) {
                    attention_swa_gqa3_q8_captured(q_ptr, slot.ck, slot.cv, r_ptr, sink_ptr, b.relbias.f(),
                                                   d_step_args, c, d_flash_partial, w.attn, stream);
                } else if (!b.swa && flash_attn) {
                    const int splits = attention_splits((int64_t) key_pos + 1);
                    attention_flash_captured(kv_mode, q_ptr, slot.ck, slot.cv, r_ptr, sink_ptr, b.relbias.f(),
                                             d_step_args, c, splits, splits > 1 ? d_flash_partial : nullptr, w.attn,
                                             stream);
                } else {
                    const int tiled = n_k > kAttnSinglePass ? 1 : 0;
                    const size_t smem = tiled ? (size_t) kAttnTile * 2 * sizeof(float) : attention_smem(n_k);
                    attention_captured(kv_mode, q_ptr, slot.ck, slot.cv, r_ptr, sink_ptr, b.relbias.f(), d_step_args,
                                       key_pos, smem, tiled, c, b.swa ? 1 : 0, w.attn, stream);
                }
            }
        }
        // (5) Fused sigmoid_mul + q8_1 -> attn_output GEMV -> fused post_conv + bank/resid + hist_push(hp)
        {
            ProfZone zout(PC_DENSE);
            if (gemv_q8_supported(b.out.type, NHEADS * HD)) {
                sigmoid_mul_q8(w.attn, gate_ptr, q8_attn, NHEADS * HD, c, stream);
                gemv_q8(b.out.type, b.out.p, q8_attn, w.wo, NHEADS * HD, NE, c, stream);
            } else {
                sigmoid_mul(w.attn, gate_ptr, NHEADS * HD * c, stream);
                gemv_decode(b.out.type, b.out.p, w.attn, w.wo, NHEADS * HD, NE, c);
            }
        }
        if (defer_hist) {
            CK(cudaMemcpyAsync(d_vhist_wo + (size_t) il * kVerifyMax * NE, w.wo,
                               sizeof(float) * (size_t) c * NE, cudaMemcpyDeviceToDevice, stream));
        }
        {
            ProfZone zpc(PC_CONV);
            const bool push_bank = (ip % 6 == 0);
            float* bdst = nullptr;
            if (push_bank) {
                if (bank_n >= kMaxBank) {
                    std::fprintf(stderr, "ink2gpu: the depth bank overflowed (%d entries) at slot %d\n", bank_n, il);
                    std::exit(1);
                }
                bdst = bank_buf[bank_n++];
            }
            attn_postconv_resid(w.wo, b.postconv.f(), slot.hp, slot.filled_p, w.cur, w.ffn_inp, bdst,
                                push_bank ? 1 : 0, defer_hist ? 0 : 1, NE, c, stream);
        }
        // (6) Fused FFN depth-mix + optional BF16 controller + RMSNorm + Q8_1 quantize (`d_moe_xq`)
        {
            ProfZone zm(PC_MIX);
            if (!msg_on) {
                mix_norm_fused((const float* const*) bank_ptrs, bank_n, w.ffn_inp, b.ffnresq.f(),
                               b.ffnnorm.f(), nullptr, nullptr, w.cur2, d_moe_xq, dec_q8_ne_stride, 1, NE, c, stream);
            } else {
                mix_norm_fused((const float* const*) bank_ptrs, bank_n, w.ffn_inp, b.ffnresq.f(),
                               nullptr, nullptr, nullptr, w.cur2, nullptr, 0, 1, NE, c, stream);
                control_bf16_fused(w.cur2, w.cur2, w.msg + (size_t) 3 * c * NE,
                                   (const uint16_t*) b.ctrl_down[3].p, (const uint16_t*) b.ctrl_gain[3].p,
                                   (const uint16_t*) b.ctrl_forget[3].p, w.g64, b.ffnnorm.f(), d_moe_xq, NE, c, stream);
            }
        }
        // (7) Fused vectorized router + top-8 + ExpertJob build (+ hit counter for P8 Step 4 expert cache)
        {
            ProfZone zr(PC_DENSE);
            uint32_t* hits_d = (defer_hist || cpu_handles_layer(ip)) ? nullptr : expert_cache.hits_dev(ip);
            if (b.router.type == 0) {
                router_select_plan(b.router.f(), b.bias.f(), w.cur2, w.router, w.ids, w.weights, d_jobs, hits_d,
                                   NE, NEXP, TOPK, c, stream);
            } else {
                gemv_decode(b.router.type, b.router.p, w.cur2, w.router, NE, NEXP, c);
                router_topk(w.router, b.bias.f(), w.ids, w.weights, c, NEXP, TOPK, stream);
                moe_build_jobs(w.ids, w.weights, c, TOPK, d_jobs, stream);
            }
            if (defer_hist && !cpu_handles_layer(ip) && expert_cache.has_layer(ip) && d_vhist_jobs != nullptr) {
                CK(cudaMemcpyAsync(d_vhist_jobs + (size_t) il * kVerifyMax * TOPK, d_jobs,
                                   sizeof(ExpertJob) * (size_t) c * TOPK, cudaMemcpyDeviceToDevice, stream));
            }
        }
        // (8) Fused NVFP4 MoE (gate/up+Situ+q8_1 + down+combine+ffn_post_conv+resid+hist_push(hm))
        const LayerExperts& L = b.ex;
        auto finish_verify_moe = [&]() {
            CK(cudaMemcpyAsync(d_vhist_moe + (size_t) il * kVerifyMax * NE, w.moe,
                               sizeof(float) * (size_t) c * NE, cudaMemcpyDeviceToDevice, stream));
            conv_static_nd(w.moe, b.ffnpostconv.f(), slot.hm, slot.filled_m, NE, c, w.ffn_out, stream);
            CK(cudaMemcpyAsync(w.cur, w.ffn_inp, sizeof(float) * (size_t) NE * c, cudaMemcpyDeviceToDevice, stream));
            add_inplace(w.cur, w.ffn_out, NE * c, stream);
        };
        if (L.where == Residency::Vram && L.gu_type == 40 && L.dn_type == 40) {
            ProfZone zmoe(PC_MOE_RES);
            const size_t gu_e = L.gu_bytes / (size_t) NEXP, dn_e = L.dn_bytes / (size_t) NEXP;
            const unsigned char* gu = (const unsigned char*) L.dev;
            const unsigned char* dn = gu + L.gu_bytes;
            const float* s_gu_d = b.gu_scale.present() ? b.gu_scale.f() : nullptr;
            const float* s_dn_d = b.dn_scale.present() ? b.dn_scale.f() : nullptr;
            if (!defer_hist) {
                moe_gu_situ_q8_fused(gu, gu_e, nullptr, s_gu_d, d_jobs, TOPK, d_moe_xq, d_moe_hq, 1, stream);
                moe_down_finish_q8_fused(dn, dn_e, nullptr, s_dn_d, d_jobs, d_moe_hq, b.ffnpostconv.f(),
                                         slot.hm, slot.filled_m, w.ffn_inp, w.cur, 1, 1, stream);
            } else if (c > 1 && d_vgroups != nullptr) {
                moe_group_verify_jobs(d_jobs, c * TOPK, d_vgroups, d_vn_unique, stream);
                moe_gu_situ_q8_grouped(gu, gu_e, nullptr, s_gu_d, d_vgroups, d_vn_unique, c * TOPK,
                                       d_moe_xq, d_moe_hq, stream);
                moe_down_q8_grouped_finish(dn, dn_e, nullptr, s_dn_d, d_vgroups, d_vn_unique, c * TOPK,
                                           d_jobs, d_moe_hq, d_vparts, b.ffnpostconv.f(), slot.hm, slot.filled_m,
                                           w.ffn_inp, w.cur, d_vhist_moe + (size_t) il * kVerifyMax * NE, c, stream);
            } else {
                moe_gu_situ_q8_fused(gu, gu_e, nullptr, s_gu_d, d_jobs, c * TOPK, d_moe_xq, d_moe_hq, c, stream);
                moe_down_finish_q8_fused(dn, dn_e, nullptr, s_dn_d, d_jobs, d_moe_hq, nullptr,
                                         nullptr, nullptr, nullptr, w.moe, 0, c, stream);
                finish_verify_moe();
            }
            return;
        }
        if (!cpu_handles_layer(ip) && expert_cache.has_layer(ip)) {
            ProfZone zmoe(PC_PIN_COMP);
            const float* s_gu_d = b.gu_scale.present() ? b.gu_scale.f() : nullptr;
            const float* s_dn_d = b.dn_scale.present() ? b.dn_scale.f() : nullptr;
            if (!defer_hist) {
                moe_gu_situ_q8_fused(nullptr, 0, expert_cache.gu_ptrs(ip), s_gu_d, d_jobs, TOPK, d_moe_xq, d_moe_hq, 1,
                                     stream);
                moe_down_finish_q8_fused(nullptr, 0, expert_cache.dn_ptrs(ip), s_dn_d, d_jobs, d_moe_hq,
                                         b.ffnpostconv.f(), slot.hm, slot.filled_m, w.ffn_inp, w.cur, 1, 1, stream);
            } else if (c > 1 && d_vgroups != nullptr) {
                moe_group_verify_jobs(d_jobs, c * TOPK, d_vgroups, d_vn_unique, stream);
                moe_gu_situ_q8_grouped(nullptr, 0, expert_cache.gu_ptrs(ip), s_gu_d, d_vgroups, d_vn_unique, c * TOPK,
                                       d_moe_xq, d_moe_hq, stream);
                moe_down_q8_grouped_finish(nullptr, 0, expert_cache.dn_ptrs(ip), s_dn_d, d_vgroups, d_vn_unique,
                                           c * TOPK, d_jobs, d_moe_hq, d_vparts, b.ffnpostconv.f(), slot.hm,
                                           slot.filled_m, w.ffn_inp, w.cur,
                                           d_vhist_moe + (size_t) il * kVerifyMax * NE, c, stream);
            } else {
                moe_gu_situ_q8_fused(nullptr, 0, expert_cache.gu_ptrs(ip), s_gu_d, d_jobs, c * TOPK, d_moe_xq, d_moe_hq,
                                     c, stream);
                moe_down_finish_q8_fused(nullptr, 0, expert_cache.dn_ptrs(ip), s_dn_d, d_jobs, d_moe_hq, nullptr,
                                         nullptr, nullptr, nullptr, w.moe, 0, c, stream);
                finish_verify_moe();
            }
            return;
        }
        // Fallback for pinned/non-NVFP4 layers
        moe_apply(b, c, base, il);
        if (defer_hist) {
            finish_verify_moe();
            return;
        }
        {
            ProfZone zc2(PC_CONV);
            conv_static_nd(w.moe, b.ffnpostconv.f(), slot.hm, slot.filled_m, NE, c, w.ffn_out, stream);
        }
        {
            ProfZone ze3(PC_ELEM);
            CK(cudaMemcpyAsync(w.res, w.ffn_inp, sizeof(float) * (size_t) NE * c, cudaMemcpyDeviceToDevice, stream));
            add_inplace(w.res, w.ffn_out, NE * c, stream);
            hist_push_n(slot.hm, slot.filled_m, w.moe, NE, c, 0, stream);
            CK(cudaMemcpyAsync(w.cur, w.res, sizeof(float) * (size_t) NE * c, cudaMemcpyDeviceToDevice, stream));
        }
        return;
    }

    const bool prefill_fast = (c > 1 && !verify_mode && !acc_double() && !ink2::dump_enabled());
    const bool q8_gemm_prefill =
        q8_gemm_on && !gemv_prefill && c >= kPfGemmCols && b.proj_fused && pf_x != nullptr &&
        !ink2::dump_enabled() && !acc_double();

    if (!prefill_fast) {
        if (w.inp_sa != w.cur)
            CK(cudaMemcpyAsync(w.inp_sa, w.cur, sizeof(float) * (size_t) NE * c, cudaMemcpyDeviceToDevice, stream));
        for (int j = 0; j < 3; ++j)
            CK(cudaMemcpyAsync(w.inputs + (size_t) j * NE * c, w.cur, sizeof(float) * (size_t) NE * c,
                               cudaMemcpyDeviceToDevice, stream));
    } else if (ip == 0 && (!b.swa || msg_on)) {
        // ip == 0 is always SWA && !msg_on in Inkling 2 (where `inp0` reads `w.cur` directly); guard non-SWA just in case.
        const int ncopy = b.swa ? 1 : 3;
        for (int j = 0; j < ncopy; ++j)
            CK(cudaMemcpyAsync(w.inputs + (size_t) j * NE * c, w.cur, sizeof(float) * (size_t) NE * c,
                               cudaMemcpyDeviceToDevice, stream));
    }

    if (ip > 0) {
        ProfZone zp(PC_MIX);   // the depth-mix of this application
        const int nq = b.swa ? 1 : 3;
        const int nb = bank_n;
        if (fused_decode && !ink2::dump_enabled() && (!msg_on || b.ctrl_down[3].type == 30)) {
            mix_norm_fused((const float* const*) bank_ptrs, nb, w.cur, b.resq.f(),
                           nullptr, nullptr, nullptr, w.inputs, nullptr, 0, nq, NE, c, stream);
        } else {
            for (int k = 0; k < nq; ++k)
                mix_states((const float* const*) bank_ptrs, nb, w.cur, b.resq.f() + (size_t) k * NE,
                           w.inputs + (size_t) k * NE * c, 1, NE, c, stream);
        }
        // On prefill SWA, skip copying w.inputs[0] -> w.inputs[1..2]: !msg_on never reads them, and msg_on reads
        // w.inputs[0] directly in reverse order (j = 2, 1, 0) below!
        if (b.swa && !prefill_fast) {
            for (int j = 1; j < 3; ++j)
                CK(cudaMemcpyAsync(w.inputs + (size_t) j * NE * c, w.inputs, sizeof(float) * (size_t) NE * c,
                                   cudaMemcpyDeviceToDevice, stream));
        }
    }

    if (ink2::dump_enabled() && ink2::dump_wants(il))
        dump_tensor_blocks_col("mix_attn", il, w.inputs, NE, 3, c, base - g_dump_base, stream);

    if (msg_on) {
        ProfZone zc(PC_MIX);   // the control block (its three GEMVs and the apply)
        if (fused_decode && !ink2::dump_enabled() && b.ctrl_down[0].type == 30) {
            for (int step = 0; step < 3; ++step) {
                const int j = (b.swa && prefill_fast) ? (2 - step) : step;
                const float* cur_j = (b.swa && prefill_fast) ? w.inputs : (w.inputs + (size_t) j * NE * c);
                control_bf16_fused(w.inputs + (size_t) j * NE * c, cur_j,
                                   w.msg + (size_t) j * NE * c,
                                   (const uint16_t*) b.ctrl_down[j].p, (const uint16_t*) b.ctrl_gain[j].p,
                                   (const uint16_t*) b.ctrl_forget[j].p, w.g64, nullptr, nullptr, NE, c, stream);
            }
        } else {
            for (int step = 0; step < 3; ++step) {
                const int j = (b.swa && prefill_fast) ? (2 - step) : step;
                const float* cur_j = (b.swa && prefill_fast) ? w.inputs : (w.inputs + (size_t) j * NE * c);
                control_into(w.inputs + (size_t) j * NE * c, cur_j, w.msg + (size_t) j * NE * c, b, j, c);
            }
        }
        if (ink2::dump_enabled() && ink2::dump_wants(il)) {
            dump_tensor_blocks_col("messages", il, w.msg, NE, 4, c, base - g_dump_base, stream);
            dump_tensor_blocks_col("ctrl_attn", il, w.inputs, NE, 3, c, base - g_dump_base, stream);
        }
    }

    const bool shared_xi = (b.swa && !msg_on);
    const float* inp0 = (ip == 0 && prefill_fast && b.swa && !msg_on) ? w.cur : w.inputs;
    if (!q8_gemm_prefill) {
        ProfZone ze(PC_ELEM);   // the attention norms (skipped under q8_gemm_prefill: fused into rmsnorm_quantize_q8_act!)
        auto do_norm = [&](const float* src, const float* nw, float* dst) {
            if (src == dst) rmsnorm_copy_into(dst, nw, NE, c, src, stream);
            else rmsnorm(src, nw, dst, NE, c, stream);
        };
        if (b.swa) {
            if (msg_on) {
                for (int j = 0; j < 3; ++j)
                    do_norm(w.inputs + (size_t) j * NE * c, b.attn_norm.f(), w.xi + (size_t) j * NE * c);
            } else {
                do_norm(inp0, b.attn_norm.f(), w.xi);
                if (ink2::dump_enabled()) {
                    for (int j = 1; j < 3; ++j)
                        CK(cudaMemcpyAsync(w.xi + (size_t) j * NE * c, w.xi, sizeof(float) * (size_t) NE * c,
                                           cudaMemcpyDeviceToDevice, stream));
                }
            }
        } else {
            do_norm(w.inputs, b.qn.f(), w.xi);
            do_norm(w.inputs + (size_t) NE * c, b.kn.f(), w.xi + (size_t) NE * c);
            do_norm(w.inputs + (size_t) 2 * NE * c, b.vn.f(), w.xi + (size_t) 2 * NE * c);
        }
    }   // PC_ELEM: the attention norms

    const bool use_fused_trunk = (c == 1 && mmvq_on && b.proj_fused && d_trunk_out != nullptr);
    float* q_ptr = use_fused_trunk ? (d_trunk_out + kTrunkOffQ) : w.proj;
    float* r_ptr = use_fused_trunk ? (d_trunk_out + kTrunkOffR) : w.proj2;
    float* gate_ptr = use_fused_trunk ? (d_trunk_out + kTrunkOffGate) : w.gate;
    float* sink_ptr = use_fused_trunk ? (d_trunk_out + kTrunkOffSink) : w.sink;
    float* xk_ptr = use_fused_trunk ? (d_trunk_out + (b.swa ? kTrunkOffKSwa : kTrunkOffKFull)) : w.xk;
    float* xv_ptr = use_fused_trunk ? (d_trunk_out + (b.swa ? kTrunkOffVSwa : kTrunkOffVFull)) : w.xv;
    float* dyn_k_ptr = use_fused_trunk ? (d_trunk_out + kTrunkOffKTaps) : w.dyn;
    float* dyn_v_ptr = use_fused_trunk ? (d_trunk_out + kTrunkOffVTaps) : w.dyn;
    const float* xi_k = shared_xi ? w.xi : (w.xi + (size_t) NE * c);
    const float* xi_v = shared_xi ? w.xi : (w.xi + (size_t) 2 * NE * c);

    bool gate_done = use_fused_trunk;
    if (use_fused_trunk) {
        ProfZone zde(PC_DENSE);
        if (b.swa && !msg_on) {
            // Single fused Q8_0 GEMV for all 6 projections: q(3072)|rel(384)|gate(3072)|sink(24)|k(1024)|v(1024) = 8600 rows
            gemv_decode(8, b.proj.p, w.xi, d_trunk_out, NE, kTrunkProjSwa, 1);
        } else if (b.swa) {
            gemv_decode(8, b.proj.p, w.xi, d_trunk_out, NE, kTrunkProjQ, 1);
            gemv_decode(8, b.k.p, xi_k, xk_ptr, NE, KVROW, 1);
            gemv_decode(8, b.v.p, xi_v, xv_ptr, NE, KVROW, 1);
        } else {
            gemv_decode(8, b.proj.p, w.xi, d_trunk_out, NE, kTrunkProjQ, 1);
            gemv_decode(8, b.k.p, xi_k, xk_ptr, NE, kTrunkProjKVFull, 1);
            gemv_decode(8, b.v.p, xi_v, xv_ptr, NE, kTrunkProjKVFull, 1);
        }
        l2clip(q_ptr, 3072, 1, HD, b.qclip.f(), QKCLIP, stream);
        l2clip(r_ptr, NHEADS * RELLEN, 1, RELLEN, b.relclip.f(), RELCLIP, stream);
        if (!b.swa) tau_scale(q_ptr, r_ptr, base, tau_alpha, tau_floor, 1, 1, stream, pa);
    } else if (q8_gemm_prefill) {
        // Stage 2 Prefill: fused RMSNorm + Q8 quantize -> direct INT8 TC Q8_0 GEMM on fused `b.proj`!
        {
        ProfZone zde(PC_DENSE);
        q8pf::rmsnorm_quantize_q8_act(inp0, b.swa ? b.attn_norm.f() : b.qn.f(), EPS, pf_x, c, NE, stream);
        if (b.swa && !msg_on) {
            const q8pf::OutSeg segs[6] = {
                {q_ptr,    kTrunkOffQ,    3072},
                {r_ptr,    kTrunkOffR,    NHEADS * RELLEN},
                {gate_ptr, kTrunkOffGate, NHEADS * HD},
                {sink_ptr, kTrunkOffSink, NHEADS},
                {xk_ptr,   kTrunkOffKSwa, KVROW},
                {xv_ptr,   kTrunkOffVSwa, KVROW},
            };
            q8pf::gemm_q8_0_multi(b.proj.p, pf_x, c, kTrunkProjSwa, NE, segs, 6, stream);
        } else {
            const q8pf::OutSeg segs[4] = {
                {q_ptr,    kTrunkOffQ,    3072},
                {r_ptr,    kTrunkOffR,    NHEADS * RELLEN},
                {gate_ptr, kTrunkOffGate, NHEADS * HD},
                {sink_ptr, kTrunkOffSink, NHEADS},
            };
            q8pf::gemm_q8_0_multi(b.proj.p, pf_x, c, kTrunkProjQ, NE, segs, 4, stream);
            if (b.swa) {
                q8pf::rmsnorm_quantize_q8_act(w.inputs + (size_t) NE * c, b.attn_norm.f(), EPS, pf_x, c, NE, stream);
                q8pf::gemm_q8_0(b.k.p, pf_x, xk_ptr, c, KVROW, NE, stream);
                q8pf::rmsnorm_quantize_q8_act(w.inputs + (size_t) 2 * NE * c, b.attn_norm.f(), EPS, pf_x, c, NE, stream);
                q8pf::gemm_q8_0(b.v.p, pf_x, xv_ptr, c, KVROW, NE, stream);
            } else {
                q8pf::rmsnorm_quantize_q8_act(w.inputs + (size_t) NE * c, b.kn.f(), EPS, pf_x, c, NE, stream);
                const q8pf::OutSeg ksegs[2] = {{xk_ptr, 0, KVROW}, {dyn_k_ptr, KVROW, NCONV * NKVH}};
                q8pf::gemm_q8_0_multi(b.k.p, pf_x, c, kTrunkProjKVFull, NE, ksegs, 2, stream);
            }
        }
        gate_done = true;
        if (prefill_fast) {
            l2clip_qr_tau_n(q_ptr, r_ptr, b.qclip.f(), b.relclip.f(), QKCLIP, RELCLIP,
                            c, NHEADS, HD, RELLEN, (int64_t) base,
                            b.swa ? 0.0f : tau_alpha, (float) tau_floor, stream);
        } else {
            l2clip(q_ptr, 3072, c, HD, b.qclip.f(), QKCLIP, stream);
            l2clip(r_ptr, NHEADS * RELLEN, c, RELLEN, b.relclip.f(), RELCLIP, stream);
            if (!b.swa) tau_scale(q_ptr, r_ptr, base, tau_alpha, tau_floor, 1, c, stream, pa);
        }
        }
    } else {
        {
        ProfZone zde(PC_DENSE);   // q, rel, sink, gate (all share `w.xi` -> single BF16 cast in `pf_x`!)
        const bool q_gemm = gemm_rows(b.q.type, b.q.p, w.xi, q_ptr, NE, 3072, c, false);
        if (!q_gemm) gemv_decode(b.q.type, b.q.p, w.xi, q_ptr, NE, 3072, c);
        if (!gemm_rows(b.rel.type, b.rel.p, w.xi, r_ptr, NE, NHEADS * RELLEN, c, q_gemm))
            gemv_decode(b.rel.type, b.rel.p, w.xi, r_ptr, NE, NHEADS * RELLEN, c);
        if (prefill_fast) {
            l2clip_qr_tau_n(q_ptr, r_ptr, b.qclip.f(), b.relclip.f(), QKCLIP, RELCLIP,
                            c, NHEADS, HD, RELLEN, (int64_t) base,
                            b.swa ? 0.0f : tau_alpha, (float) tau_floor, stream);
        } else {
            l2clip(q_ptr, 3072, c, HD, b.qclip.f(), QKCLIP, stream);
            if (!b.swa) tau_scale(q_ptr, nullptr, base, tau_alpha, tau_floor, 1, c, stream, pa);
            l2clip(r_ptr, NHEADS * RELLEN, c, RELLEN, b.relclip.f(), RELCLIP, stream);
            if (!b.swa) tau_scale(nullptr, r_ptr, base, tau_alpha, tau_floor, 1, c, stream, pa);
        }

        if (!gemm_rows(b.sink.type, b.sink.p, w.xi, sink_ptr, NE, NHEADS, c, q_gemm))
            gemv_decode(b.sink.type, b.sink.p, w.xi, sink_ptr, NE, NHEADS, c);

        if (!gemm_rows(b.gate.type, b.gate.p, w.xi, gate_ptr, NE, NHEADS * HD, c, q_gemm))
            gemv_decode(b.gate.type, b.gate.p, w.xi, gate_ptr, NE, NHEADS * HD, c);
        gate_done = true;

        // K / V projections -> the short conv.  For `shared_xi` (SWA without msg), K and V reuse `pf_x` too!
        if (b.swa) {
            if (!gemm_rows(b.k.type, b.k.p, xi_k, xk_ptr, NE, KVROW, c, shared_xi && q_gemm))
                gemv_decode(b.k.type, b.k.p, xi_k, xk_ptr, NE, KVROW, c);
            if (!gemm_rows(b.v.type, b.v.p, xi_v, xv_ptr, NE, KVROW, c, shared_xi && q_gemm))
                gemv_decode(b.v.type, b.v.p, xi_v, xv_ptr, NE, KVROW, c);
        } else {
            // Full attention: K and `kconvp` share `xi_k`, V and `vconvp` share `xi_v` (`w.dyn` reused sequentially).
            const bool k_gemm = gemm_rows(b.k.type, b.k.p, xi_k, xk_ptr, NE, KVROW, c, false);
            if (!k_gemm) gemv_decode(b.k.type, b.k.p, xi_k, xk_ptr, NE, KVROW, c);
            if (!gemm_rows(b.kconvp.type, b.kconvp.p, xi_k, dyn_k_ptr, NE, NCONV * NKVH, c, k_gemm))
                gemv_decode(b.kconvp.type, b.kconvp.p, xi_k, dyn_k_ptr, NE, NCONV * NKVH, c);
        }
        }
    }

    {
    ProfZone zcv(PC_CONV);    // the short convs on K and V
    const int keep_from = std::max(0, c - (NCONV - 1));
    if (b.swa) {
        conv_static_nd(xk_ptr, b.kconv.f(), slot.hk, slot.filled_k, KVROW, c, w.k, stream);
        conv_static_nd(xv_ptr, b.vconv.f(), slot.hv, slot.filled_v, KVROW, c, w.v, stream);
    } else {
        conv_dynamic_nd(xk_ptr, b.kconv.f(), dyn_k_ptr, slot.hk, slot.filled_k, KVROW, c, w.k, stream);
        if (!use_fused_trunk) {
            if (q8_gemm_prefill) {
                q8pf::rmsnorm_quantize_q8_act(w.inputs + (size_t) 2 * NE * c, b.vn.f(), EPS, pf_x, c, NE, stream);
                const q8pf::OutSeg vsegs[2] = {{xv_ptr, 0, KVROW}, {dyn_v_ptr, KVROW, NCONV * NKVH}};
                q8pf::gemm_q8_0_multi(b.v.p, pf_x, c, kTrunkProjKVFull, NE, vsegs, 2, stream);
            } else {
                const bool v_gemm = gemm_rows(b.v.type, b.v.p, xi_v, xv_ptr, NE, KVROW, c, false);
                if (!v_gemm) gemv_decode(b.v.type, b.v.p, xi_v, xv_ptr, NE, KVROW, c);
                if (!gemm_rows(b.vconvp.type, b.vconvp.p, xi_v, dyn_v_ptr, NE, NCONV * NKVH, c, v_gemm))
                    gemv_decode(b.vconvp.type, b.vconvp.p, xi_v, dyn_v_ptr, NE, NCONV * NKVH, c);
            }
        }
        conv_dynamic_nd(xv_ptr, b.vconv.f(), dyn_v_ptr, slot.hv, slot.filled_v, KVROW, c, w.v, stream);
    }
    // Push K/V conv histories immediately while `xk_ptr`/`xv_ptr` are live (before FFN/MoE aliases the region),
    // EXCEPT in `verify_mode`, where conv histories are deferred to `verify_hist_commit` for accepted tokens only!
    if (verify_mode) {
        const size_t kvb = sizeof(float) * (size_t) c * KVROW;
        CK(cudaMemcpyAsync(d_vhist_xk + (size_t) il * kVerifyMax * KVROW, xk_ptr, kvb, cudaMemcpyDeviceToDevice, stream));
        CK(cudaMemcpyAsync(d_vhist_xv + (size_t) il * kVerifyMax * KVROW, xv_ptr, kvb, cudaMemcpyDeviceToDevice, stream));
    } else {
        hist_push_n(slot.hk, slot.filled_k, xk_ptr, KVROW, c, keep_from, stream);
        hist_push_n(slot.hv, slot.filled_v, xv_ptr, KVROW, c, keep_from, stream);
    }
    }
    {
    ProfZone ze2(PC_ELEM);    // the K/V clips
    l2clip(w.k, KVROW, c, HD, nullptr, QKCLIP, stream);
    vnorm(w.v, c, stream);
    }


    {
    ProfZone za(b.swa ? PC_ATTN_SWA : PC_ATTN_FULL);   // the slot's kv_store and attention
    if (!b.swa && sparse_full_slot(il)) {
        // MR-7c P5: this slot's KV lives in the paged store.
        //   * a DECODE attends first (the step's own key arrives as the live row) and copies its K/V into the slot's
        //     scratch; `forward` appends it to the store after the step, outside any graph - the store's append does
        //     host bookkeeping, and a captured body can only record kernels.
        //   * a PREFILL appends its whole chunk FIRST, so the causal test in the attention has the keys it needs.
        const int64_t n_k = (int64_t) (pa != nullptr ? graph_pos_top : base + c - 1) + 1;
        const int splits = attention_splits(n_k);
        if (pa == nullptr) ensure_flash_partial(splits);
        if (sparse.kv_k == KV_MODE_NVFP4) {
            hadamard128_heads(w.k, c * NKVH, stream);
            hadamard128_heads(q_ptr, c * NHEADS, stream);
        }
        if (c > 1) {
            for (int cc = 0; cc < c; ++cc)
                sparse_append(il, w.k + (size_t) cc * KVROW, w.v + (size_t) cc * KVROW, base + cc, stream);
            store_keys = (std::max)(store_keys, (int64_t) base + c);
            sparse_prefill_attention(il, c, base, q_ptr, r_ptr, sink_ptr, w.attn);
        } else {
            // The step's own K/V is the LIVE key the attention needs (the store holds 0..pos-1), so it goes into the
            // scratch FIRST and the attention reads it from there; `flush_sparse` then appends the same bytes after the
            // step (outside any graph).  Copying it afterwards - the obvious order - makes the step attend to the
            // previous step's row, a one-token drift that 48 layers amplify into a wide logit band.
            float* ks = d_kvscratch + ((size_t) il * 2 + 0) * KVROW;
            float* vs = d_kvscratch + ((size_t) il * 2 + 1) * KVROW;
            CK(cudaMemcpyAsync(ks, w.k, sizeof(float) * KVROW, cudaMemcpyDeviceToDevice, stream));
            CK(cudaMemcpyAsync(vs, w.v, sizeof(float) * KVROW, cudaMemcpyDeviceToDevice, stream));
            sparse_attention(il, c, base, pa != nullptr, q_ptr, r_ptr, sink_ptr, w.attn);
        }
    } else if (pa == nullptr) {
        bool matrix_attn = false;
#if defined(SLENDER_USE_HIP)
        // gfx11: the matrix-core prompt kernel (ink2_wmma_hip.cu), with the same chunk staging as the sm_80 one
        // Every width: the plain path overwrites the sliding-window ring (1,032 rows) once a chunk passes 9 tokens.
        matrix_attn = slender::ink2wmma::available();
#endif
        const auto prompt_attn = [&](const void* k_chunk, const void* v_chunk, int window) {
#if defined(SLENDER_USE_HIP)
            if (matrix_attn) {
                slender::ink2wmma::attention(q_ptr, r_ptr, sink_ptr, b.relbias.f(), slot.ck, slot.cv, slot.cap, k_chunk,
                                            v_chunk, base, c, window, w.attn, stream);
                return;
            }
#endif
            attention_prompt_q8_tc(q_ptr, r_ptr, sink_ptr, b.relbias.f(), slot.ck, slot.cv, slot.cap, k_chunk, v_chunk,
                                   base, c, window, w.attn, stream);
        };
        if (c > 1 && !verify_mode && kv_mode == KV_MODE_Q8 && !acc_double() &&
            (matrix_attn || attn_prompt_tc_available())) {
            // Stage 1 Prefill: Tensor-Core FlashAttention-2 (m16n8k16 FP16 TC, GQA-3, sm_80+ portable) for
            // BOTH Full attention (4-stage cp.async far fast-path) and SWA (chunk-staged so ring never overwrites).
            if (!b.swa) {
                ensure_cap(slot, base + c - 1);
                kv_store_q8_vec(w.k, w.v, slot.ck, slot.cv, c, KVROW, (int64_t) base, (int64_t) slot.cap, false, stream);
                prompt_attn(nullptr, nullptr, 0);
            } else {
                ensure_swa_stage(c);
                kv_store_q8_vec(w.k, w.v, d_swa_stage_k, d_swa_stage_v, c, KVROW, 0, (int64_t) c, false, stream);
                prompt_attn(d_swa_stage_k, d_swa_stage_v, RELEXT);
                kv_stage_to_ring_q8(slot.ck, slot.cv, d_swa_stage_k, d_swa_stage_v, base, c, slot.cap, stream);
            }
        } else {
            ensure_cap(slot, base + c - 1);
            kv_store(kv_mode, slot.ck, slot.cv, w.k, w.v, base, nullptr, c, b.swa ? 1 : 0, slot.cap, stream);
            if (b.swa && swa_gqa3_on && kv_mode == KV_MODE_Q8 && !acc_double() && (c == 1 || verify_mode)) {
                ensure_flash_partial(kSwaSplits);
                attention_swa_gqa3_q8(q_ptr, slot.ck, slot.cv, r_ptr, sink_ptr, b.relbias.f(), base, c,
                                      d_flash_partial, w.attn, stream);
            } else if (!b.swa && flash_attn) {
                // MR-7c P5 (a): the dense Split-K FlashDecoding over this slot's own VRAM cache
                const int64_t n_k = (int64_t) base + c;
                const int splits = attention_splits(n_k);
                ensure_flash_partial(splits);
                for (int cc = 0; cc < c; ++cc)
                    attention_flash(kv_mode, q_ptr + (size_t) cc * (size_t) (NHEADS * HD), slot.ck, slot.cv,
                                    r_ptr + (size_t) cc * (size_t) (NHEADS * RELLEN), sink_ptr + (size_t) cc * NHEADS,
                                    b.relbias.f(), base + cc, nullptr, 1, b.swa ? 1 : 0, splits,
                                    splits > 1 ? d_flash_partial : nullptr, w.attn + (size_t) cc * (size_t) (NHEADS * HD),
                                    stream);
            } else {
                attention_n(kv_mode, q_ptr, slot.ck, slot.cv, r_ptr, sink_ptr, b.relbias.f(), base, nullptr, c,
                            b.swa ? 1 : 0, slot.cap, w.attn, stream);
            }
        }
    } else {
        // P3a: the captured form.  The KV row's position is `d_step_args` (the kernel already read it from `pos_d`; the
        // host base is passed as 0 so a stale argument can never be mistaken for the real position), the growth bound
        // was satisfied at capture (`graph_prepare`), and the attention's shared memory and kernel are the bucket's.
        kv_store(kv_mode, slot.ck, slot.cv, w.k, w.v, 0, &d_step_args->pos, c, b.swa ? 1 : 0, slot.cap, stream);
        const int key_pos = graph_pos_top;
        const int lo = b.swa ? (key_pos - RELEXT + 1 > 0 ? key_pos - RELEXT + 1 : 0) : 0;
        const int n_k = key_pos - lo + 1;
        if (b.swa && swa_gqa3_on && kv_mode == KV_MODE_Q8 && !acc_double()) {
            attention_swa_gqa3_q8_captured(q_ptr, slot.ck, slot.cv, r_ptr, sink_ptr, b.relbias.f(),
                                           d_step_args, c, d_flash_partial, w.attn, stream);
        } else if (!b.swa && flash_attn) {
            // the captured form of the dense Split-K kernel: the position is `d_step_args`, the split count is the
            // bucket's (graph_prepare sized it), and no host value is read at replay
            const int splits = attention_splits((int64_t) key_pos + 1);
            attention_flash_captured(kv_mode, q_ptr, slot.ck, slot.cv, r_ptr, sink_ptr, b.relbias.f(), d_step_args, c,
                                     splits, splits > 1 ? d_flash_partial : nullptr, w.attn, stream);
        } else {
            const int tiled = n_k > kAttnSinglePass ? 1 : 0;
            const size_t smem = tiled ? (size_t) kAttnTile * 2 * sizeof(float) : attention_smem(n_k);
            attention_captured(kv_mode, q_ptr, slot.ck, slot.cv, r_ptr, sink_ptr, b.relbias.f(), d_step_args, key_pos,
                               smem, tiled, c, b.swa ? 1 : 0, w.attn, stream);
        }
    }
    }

    {
    ProfZone zout(PC_DENSE);  // the gate and the output projection
    if (!gate_done) {
        if (!gemm_rows(b.gate.type, b.gate.p, w.xi, gate_ptr, NE, NHEADS * HD, c))
            gemv_decode(b.gate.type, b.gate.p, w.xi, gate_ptr, NE, NHEADS * HD, c);
    }
    if (q8_gemm_prefill && b.out.type == 8) {
        sigmoid_mul_quantize_q8_act(w.attn, gate_ptr, pf_x, c, NHEADS * HD, stream);
        q8pf::gemm_q8_0(b.out.p, pf_x, w.wo, c, NE, NHEADS * HD, stream);
    } else {
        sigmoid_mul(w.attn, gate_ptr, NHEADS * HD * c, stream);
        if (!gemm_rows(b.out.type, b.out.p, w.attn, w.wo, NHEADS * HD, NE, c)) {
            gemv_decode(b.out.type, b.out.p, w.attn, w.wo, NHEADS * HD, NE, c);
        }
    }
    }

    if (prefill_fast) {
        ProfZone zpc(PC_CONV);    // fused post-conv + optional resid + hist_push(hp) in 1 launch
        const bool push_bank = (ip % 6 == 0);
        if (push_bank) {
            if (bank_n >= kMaxBank) {
                std::fprintf(stderr, "ink2gpu: the depth bank overflowed (%d entries) at slot %d\n", bank_n, il);
                std::exit(1);
            }
            CK(cudaMemcpyAsync(bank_buf[bank_n], w.cur, sizeof(float) * (size_t) NE * c, cudaMemcpyDeviceToDevice,
                               stream));
            ++bank_n;
        }
        conv_static_resid_hist_n(w.wo, b.postconv.f(), push_bank ? nullptr : w.cur,
                                 w.ffn_inp, slot.hp, slot.filled_p, c, NE, NCONV, stream);
    } else {
        {
        ProfZone zpc(PC_CONV);    // the post-conv
        const int keep_from = (std::max)(0, c - (NCONV - 1));
        conv_static_nd(w.wo, b.postconv.f(), slot.hp, slot.filled_p, NE, c, w.post, stream);
        // Push post-conv history immediately while `w.wo` is live (unless verify_mode defers to `verify_hist_commit`).
        if (verify_mode) {
            CK(cudaMemcpyAsync(d_vhist_wo + (size_t) il * kVerifyMax * NE, w.wo,
                               sizeof(float) * (size_t) c * NE, cudaMemcpyDeviceToDevice, stream));
        } else {
            hist_push_n(slot.hp, slot.filled_p, w.wo, NE, c, keep_from, stream);
        }
        }

        if (ip % 6 == 0) {
            if (bank_n >= kMaxBank) {
                std::fprintf(stderr, "ink2gpu: the depth bank overflowed (%d entries) at slot %d\n", bank_n, il);
                std::exit(1);
            }
            CK(cudaMemcpyAsync(bank_buf[bank_n], w.inp_sa, sizeof(float) * (size_t) NE * c, cudaMemcpyDeviceToDevice,
                               stream));
            ++bank_n;
        } else {
            add_inplace(w.post, w.inp_sa, NE * c, stream);
        }
        if (w.ffn_inp != w.post)
            CK(cudaMemcpyAsync(w.ffn_inp, w.post, sizeof(float) * (size_t) NE * c, cudaMemcpyDeviceToDevice, stream));
    }

    {
    ProfZone zm(PC_MIX);   // the FFN's depth mix, the control block and its norm
    if (fused_decode && !ink2::dump_enabled() && (!msg_on || b.ctrl_down[3].type == 30)) {
        if (!msg_on) {
            mix_norm_fused((const float* const*) bank_ptrs, bank_n, w.ffn_inp, b.ffnresq.f(),
                           b.ffnnorm.f(), nullptr, nullptr, w.cur2, nullptr, 0, 1, NE, c, stream);
        } else {
            mix_norm_fused((const float* const*) bank_ptrs, bank_n, w.ffn_inp, b.ffnresq.f(),
                           nullptr, nullptr, nullptr, w.cur2, nullptr, 0, 1, NE, c, stream);
            control_bf16_fused(w.cur2, w.cur2, w.msg + (size_t) 3 * NE * c,
                               (const uint16_t*) b.ctrl_down[3].p, (const uint16_t*) b.ctrl_gain[3].p,
                               (const uint16_t*) b.ctrl_forget[3].p, w.g64, b.ffnnorm.f(), nullptr, NE, c, stream);
        }
    } else {
        mix_states((const float* const*) bank_ptrs, bank_n, w.ffn_inp, b.ffnresq.f(), w.cur2, 1, NE, c, stream);
        if (msg_on) {
            CK(cudaMemcpyAsync(w.msg_in, w.msg + (size_t) 3 * NE * c, sizeof(float) * (size_t) NE * c,
                               cudaMemcpyDeviceToDevice, stream));
            control_into(w.tmp, w.cur2, w.msg_in, b, 3, c);
            rmsnorm(w.tmp, b.ffnnorm.f(), w.cur2, NE, c, stream);
        } else {
            // MR-7b.2 P2: `rmsnorm(cur2 -> tmp); copy(tmp -> cur2)` in one launch
            rmsnorm_copy_into(w.cur2, b.ffnnorm.f(), NE, c, w.cur2, stream);
        }
    }
    }

    {
    ProfZone zr(PC_DENSE);   // the router's GEMV and its top-k
    if (!gemm_rows(b.router.type, b.router.p, w.cur2, w.router, NE, NEXP, c))
        gemv_decode(b.router.type, b.router.p, w.cur2, w.router, NE, NEXP, c);
    router_topk(w.router, b.bias.f(), w.ids, w.weights, c, NEXP, TOPK, stream);
    if (c > 1 && !verify_mode && expert_cache.has_layer(ip)) {
        tally_expert_hits(w.ids, c * TOPK, expert_cache.hits_dev(ip), stream);
        expert_cache.mark_prefill_hits();
    } else if (verify_mode && expert_cache.has_layer(ip) && d_vhist_jobs != nullptr) {
        moe_build_jobs(w.ids, w.weights, c, TOPK, d_jobs, stream);
        CK(cudaMemcpyAsync(d_vhist_jobs + (size_t) il * kVerifyMax * TOPK, d_jobs,
                           sizeof(ExpertJob) * (size_t) c * TOPK, cudaMemcpyDeviceToDevice, stream));
    }
    }


    moe_apply(b, c, base, il);   // zones itself: PC_MOE_RES, or PC_PIN_COPY + PC_PIN_COMP


    if (prefill_fast) {
        ProfZone zc2(PC_CONV);   // fused FFN post-conv + resid add + hist_push(hm) -> w.cur in 1 launch
        conv_static_resid_hist_n(w.moe, b.ffnpostconv.f(), w.ffn_inp,
                                 w.cur, slot.hm, slot.filled_m, c, NE, NCONV, stream);
    } else {
        {
        ProfZone zc2(PC_CONV);   // the FFN post-conv
        conv_static_nd(w.moe, b.ffnpostconv.f(), slot.hm, slot.filled_m, NE, c, w.ffn_out, stream);
        }
        {
        ProfZone ze3(PC_ELEM);   // the residual add and the four history pushes
        CK(cudaMemcpyAsync(w.res, w.ffn_inp, sizeof(float) * (size_t) NE * c, cudaMemcpyDeviceToDevice, stream));
        add_inplace(w.res, w.ffn_out, NE * c, stream);

        // Push FFN post-conv history (unless verify_mode defers to `verify_hist_commit`).
        if (verify_mode) {
            CK(cudaMemcpyAsync(d_vhist_moe + (size_t) il * kVerifyMax * NE, w.moe,
                               sizeof(float) * (size_t) c * NE, cudaMemcpyDeviceToDevice, stream));
        } else {
            const int keep_from = (std::max)(0, c - (NCONV - 1));
            hist_push_n(slot.hm, slot.filled_m, w.moe, NE, c, keep_from, stream);
        }
        }

        if (ink2::dump_enabled()) {
            dump_tensor_col("l_in", il, w.inp_sa, NE, c, base - g_dump_base, stream);
            dump_tensor_col("l_out", il, w.res, NE, c, base - g_dump_base, stream);
            if (ink2::dump_wants(il)) {
                dump_tensor_col("Q", il, q_ptr, 3072, c, base - g_dump_base, stream);
                dump_tensor_col("K", il, w.k, KVROW, c, base - g_dump_base, stream);
                dump_tensor_col("V", il, w.v, KVROW, c, base - g_dump_base, stream);
                dump_tensor_col("R", il, r_ptr, NHEADS * RELLEN, c, base - g_dump_base, stream);
                dump_tensor_col("attn", il, w.attn, NHEADS * HD, c, base - g_dump_base, stream);
                dump_tensor_col("router", il, w.router, NEXP, c, base - g_dump_base, stream);
                dump_tensor_i32_col("topk", il, w.ids, TOPK, c, base - g_dump_base, stream);
                dump_tensor_rank_col("weights", il, w.weights, TOPK, c, base - g_dump_base, stream);
                dump_tensor_col("sink", il, sink_ptr, NHEADS, c, base - g_dump_base, stream);
                dump_tensor_col("gate", il, gate_ptr, NHEADS * HD, c, base - g_dump_base, stream);
                dump_tensor_col("moe", il, w.moe, NE, c, base - g_dump_base, stream);
                dump_tensor_col("ffn_inp", il, w.ffn_inp, NE, c, base - g_dump_base, stream);
                dump_tensor_col("ffn_out", il, w.ffn_out, NE, c, base - g_dump_base, stream);
            }
        }

        CK(cudaMemcpyAsync(w.cur, w.res, sizeof(float) * (size_t) NE * c, cudaMemcpyDeviceToDevice, stream));
    }
}

/// copy `rows` rows of a weight tensor starting at `row0` into a contiguous buffer (the message query rows)
void copy_rows_device(float* dst, const W& src, int row0, int rows, cudaStream_t s) {
    const size_t bytes = sizeof(float) * (size_t) rows * (size_t) src.n_in;
    CK(cudaMemcpyAsync(dst, (const float*) src.p + (size_t) row0 * (size_t) src.n_in, bytes,
                       cudaMemcpyDeviceToDevice, s));
}

// ---------------------------------------------------------------------------------------------------------------
// MR-7b.2 P3a: the decode step's CUDA graphs
//
// The mechanics are in `Impl`'s comment; this is the code.  Three pieces:
//
//   1. `graphs_invalidate` / `graph_find` / `graph_run` - a tiny cache keyed by (kind, il0, count, bucket), with the
//      destruction order `graph.cpp` documents (exec before graph, both synchronised first).
//   2. `graph_prepare` / `attn_bucket` - everything a capture must NOT do: allocate, grow a KV cache, or resize the
//      workspace.  All of it is done before the capture, for the bucket's TOP position, so a replay's buffers already
//      exist and no node records an allocation.
//   3. `core_passes` / `bank_ptrs_fill` / `head_body` - the bodies, written once and called from both paths, so the
//      captured and the eager step cannot drift: every launch a graph records is the launch the eager code issues.
// ---------------------------------------------------------------------------------------------------------------

/// The position bucket a graph is captured for: `pos -> round_up(pos + 1, 256)` below `kAttnSinglePass` and
/// `round_up(pos + 1, 1024)` above it.  A capture makes its attention kernels for the bucket's TOP cell (`bucket - 1`),
/// because the single-pass kernel's shared memory is a LAUNCH parameter and cannot be chosen from a device position at
/// replay; finer above 4K because there the tiled kernel's shared memory is constant and the only thing the bucket has
/// to cover is the full-attention KV growth, which `ensure_cap` doubles - a power-of-two bucket there would allocate a
/// doubling ahead of the eager path.  At `pos + 1 == kAttnSinglePass` the bucket is exactly 4,096, which still fits the
/// single-pass kernel, so the eager `n_k > kAttnSinglePass` decision is reproduced exactly.
int GpuModel::Impl::attn_bucket(int64_t pos) {
    const int64_t need = pos + 1;
    const int64_t step = need > kAttnSinglePass ? 1024 : 256;
    const int64_t b = (need + step - 1) / step * step;
    return (int) (std::max)((int64_t) step, (int64_t) b);
}

/// The pointer table a captured `mix_states` body reads.  Eagerly it is an H2D copy of a host array; inside a capture
/// that copy cannot be ordered, and the addresses are a pure function of `base` and `stride`, so a kernel writes them.
/// Same bytes the host array would hold.
__global__ void bank_ptrs_fill_kernel(float** dst, const float* base, size_t stride, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = (float*) (base + (size_t) i * stride);
}

void GpuModel::Impl::bank_ptrs_fill(const float* base, size_t stride, int n, bool graphable) {
    (void) graphable;
    if (n <= 0) return;
    bank_ptrs_fill_kernel<<<1, 32, 0, stream>>>(bank_prev_ptrs, base, stride, n);
}

void GpuModel::Impl::graphs_invalidate(const char* why) {
    if (graphs.empty()) return;
    // A graph exec may still be in flight: sync before destroying it (graph.cpp: a destroy blocks, which would
    // otherwise turn a teardown into the observer that makes a doorbell visible).
    if (stream) CK(cudaStreamSynchronize(stream));
    size_t nodes = 0;
    for (StepGraph& g : graphs) {
        nodes += g.nodes;
        if (g.exec) {
            cudaGraphExecDestroy(g.exec);
            g.exec = nullptr;
        }
        if (g.g) {
            cudaGraphDestroy(g.g);
            g.g = nullptr;
        }
    }
    graphs.clear();
    if (why != nullptr)
        std::fprintf(stderr, "ink2gpu: %zu cached decode graph(s), %zu nodes, dropped (%s)\n", graphs.size(), nodes, why);
}

GpuModel::Impl::StepGraph* GpuModel::Impl::graph_find(int kind, int il0, int count, int bucket) {
    for (StepGraph& g : graphs)
        if (g.kind == kind && g.il0 == il0 && g.count == count && g.bucket == bucket) return &g;
    return nullptr;
}

/// Record `body` for the key if it is not cached, then launch it.  A capture does not execute, so the first call is
/// also the first real run of the body - which is why `body` must be the same code the eager path runs and why the
/// caller pre-sizes everything it touches (`graph_prepare`).
bool GpuModel::Impl::graph_run(int kind, int il0, int count, int bucket, const std::function<void()>& body,
                               std::string& err) {
    StepGraph* g = graph_find(kind, il0, count, bucket);
    if (g == nullptr) {
        graphs.push_back(StepGraph{});
        g = &graphs.back();
        g->kind = kind;
        g->il0 = il0;
        g->count = count;
        g->bucket = bucket;
        const cudaError_t e = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        if (e != cudaSuccess) {
            graphs.pop_back();
            err = std::string("cudaStreamBeginCapture: ") + cudaGetErrorString(e);
            return false;
        }
        const int saved_top = graph_pos_top, saved_bucket = graph_bucket;
        const int saved_bank = bank_n;
        const bool saved_msg = msg_on;
        graph_pos_top = bucket - 1;      // the bucket's TOP position: what the attention kernels are sized for
        graph_bucket = bucket;
        const uint64_t launches_before_body = ink2_launch_total();
        body();
        dec_capture_launches += ink2_launch_total() - launches_before_body;
        graph_pos_top = saved_top;
        graph_bucket = saved_bucket;
        // `bank_n`/`msg_on` are host counters the body advanced; the entry keeps what the body left so a replay can
        // leave the host in the same place without running the host half again
        g->bank_after = bank_n;
        g->msg_after = msg_on;
        bank_n = saved_bank;
        msg_on = saved_msg;
        cudaGraph_t graph = nullptr;
        const cudaError_t e2 = cudaStreamEndCapture(stream, &graph);
        if (e2 != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            graphs.pop_back();
            err = std::string("cudaStreamEndCapture: ") + cudaGetErrorString(e2);
            return false;
        }
        size_t nodes = 0;
        CK(cudaGraphGetNodes(graph, nullptr, &nodes));
        if (nodes == 0) {
            cudaGraphDestroy(graph);
            graphs.pop_back();
            err = "the capture recorded zero nodes";
            return false;
        }
        cudaGraphExec_t exec = nullptr;
        const cudaError_t e3 = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
        if (e3 != cudaSuccess) {
            cudaGraphDestroy(graph);
            graphs.pop_back();
            err = std::string("cudaGraphInstantiate: ") + cudaGetErrorString(e3);
            return false;
        }
        g->g = graph;
        g->exec = exec;
        g->nodes = nodes;
        ++graph_captures;
        if (kind == GK_CORE) graph_nodes_core = nodes;
    }
    const cudaError_t el = cudaGraphLaunch(g->exec, stream);
    if (el != cudaSuccess) {
        err = std::string("cudaGraphLaunch: ") + cudaGetErrorString(el);
        return false;
    }
    bank_n = g->bank_after;
    msg_on = g->msg_after;
    ++graph_launches;
    return true;
}

/// Everything a captured body must never do for itself, done before the capture for the bucket's TOP position: the KV
/// caches already hold the cells (`ensure_cap`, whose reallocation is what `graphs_invalidate` exists for) and the
/// workspace is already the widest a decode uses.  A no-op when the step is eager.
void GpuModel::Impl::graph_prepare(int64_t pos_top) {
    if (pos_top < 0) return;
    for (int il = 0; il < NLOG; ++il) {
        if (sparse_full_slot(il)) continue;   // MR-7c P5: the store's context is bounded, nothing to grow
        ensure_cap(slots[(size_t) il], (int) pos_top);
    }
    // MR-7c P5 + Queue 3 Task 3.1: the Split-K partial buffer for the bucket's top position (and at least
    // `kSwaSplits` when `swa_gqa3_on`), so a replay never allocates.
    if ((flash_attn || swa_gqa3_on) && (store != nullptr || !slots.empty())) {
        int splits = flash_attn ? attention_splits(pos_top + 1) : 0;
        if (swa_gqa3_on && splits < kSwaSplits) splits = kSwaSplits;
        if (splits > 0) ensure_flash_partial(splits);
    }
}

/// The three passes' loop core, exactly as `forward` ran them inline before P3a: the prelude's bank restored per pass,
/// the per-application message mix, and the pass output.  `drain` is the eager path's per-pass synchronize; a captured
/// body passes false because a synchronize cannot be recorded and never ordered anything (every consumer of a pass is a
/// kernel on this same stream, and `prev_n` is host bookkeeping the replay does not need re-derived).
void GpuModel::Impl::core_passes(int n, int base, float* prelude, float* keep_bank, float* prev_bank, float* pass_out,
                                 size_t nke, int prelude_bank, bool drain, bool graphable) {
    Work& w = work;
    int prev_n = 0;
    for (int pass = 0; pass < NPASS; ++pass) {
        if (pass > 0) {
            CK(cudaMemcpyAsync(w.cur, prelude, sizeof(float) * nke, cudaMemcpyDeviceToDevice, stream));
            if (keep_bank != nullptr) {
                for (int i = 0; i < prelude_bank; ++i)
                    CK(cudaMemcpyAsync(bank_buf[i], keep_bank + (size_t) i * nke, sizeof(float) * nke,
                                       cudaMemcpyDeviceToDevice, stream));
            }
            bank_n = prelude_bank;
        }
        for (int ip = CORE0; ip < CORE1; ++ip) {
            const int il = pass == 0 ? ip : NPHYS + (pass - 1) * (CORE1 - CORE0) + (ip - CORE0);
            if (pass > 0) {
                // messages = mix_states(bank_prev, bank_out, msg_query(ip), 4)
                const int k = ip - CORE0;
                if (fused_decode && !ink2::dump_enabled()) {
                    ProfZone zm(PC_MIX);
                    mix_messages_fused((const float* const*) bank_prev_ptrs, prev_n, pass_out,
                                       res_q.f(), res_kv.f(), k, w.msg, NE, n, stream);
                } else {
                    const int rows[4] = {2 * k, 2 * k, 2 * k + 1, 2 * k + 1};
                    for (int j = 0; j < 4; ++j)
                        copy_rows_device(w.q4 + (size_t) j * NE, (j == 0 || j == 3) ? res_q : res_kv, rows[j], 1, stream);
                    mix_states((const float* const*) bank_prev_ptrs, prev_n, pass_out, w.q4, w.msg, 4, NE, n, stream);
                }
                msg_on = true;
            }
            apply(il, ip, n, base);
        }
        CK(cudaMemcpyAsync(pass_out, w.cur, sizeof(float) * nke, cudaMemcpyDeviceToDevice, stream));
        // the host takes `bank_prev = bank[prelude_bank.size() + 1 .. end]`, i.e. this pass's pushes from ip 12 on
        prev_n = 0;
        for (int i = prelude_bank + 1; i < bank_n; ++i, ++prev_n)
            CK(cudaMemcpyAsync(prev_bank + (size_t) prev_n * nke, bank_buf[i], sizeof(float) * nke,
                               cudaMemcpyDeviceToDevice, stream));
        for (int i = 0; i < prev_n; ++i) prev_bank_cols[i] = prev_bank + (size_t) i * nke;
        // the pointer table a captured `mix_states` reads.  Eagerly it is an H2D copy of a host array (fine); inside a
        // capture the addresses are a pure function of `prev_bank` and `nke`, so they are written by a kernel instead -
        // same bytes, no host order, and nothing a replay would have to refresh.
        if (graphable) {
            bank_ptrs_fill(prev_bank, nke, std::max(prev_n, 1), true);
        } else {
            CK(cudaMemcpyAsync(bank_prev_ptrs, prev_bank_cols, sizeof(float*) * (size_t) std::max(prev_n, 1),
                               cudaMemcpyHostToDevice, stream));
        }
        if (drain) sync_counted(stream);   // the pass's drain (counted by the M2 ledger)
    }
    msg_on = false;
}

/// The output head's kernels, without the read-back: what a decode's head graph records.  `head_row` is this plus the
/// logits copy to the host, which must stay outside a capture.
void GpuModel::Impl::head_body(int ncols) {
    q8_new_epoch();
    Work& w = work;
    if (verify_mode) {
        if (fused_decode && mmvq_on && d_dec_q8 != nullptr && gemv_q8_supported(head.type, NE)) {
            mix_norm_fused((const float* const*) bank_ptrs, bank_n, w.cur, out_res_q.f(), out_norm.f(), nullptr, nullptr,
                           w.cur2, d_dec_q8, dec_q8_ne_stride, 1, NE, ncols, stream);
            if (spec_on && d_taps[3] != nullptr)
                CK(cudaMemcpyAsync(d_taps[3], w.cur2, sizeof(float) * (size_t) ncols * NE, cudaMemcpyDeviceToDevice, stream));
            gemv_q8(head.type, head.p, d_dec_q8, d_verify_logits, NE, N_VOCAB_UNPADDED, ncols, stream);
        } else {
            mix_states((const float* const*) bank_ptrs, bank_n, w.cur, out_res_q.f(), w.tmp, 1, NE, ncols, stream);
            rmsnorm_copy_into(w.cur2, out_norm.f(), NE, ncols, w.tmp, stream);
            if (spec_on && d_taps[3] != nullptr)
                CK(cudaMemcpyAsync(d_taps[3], w.cur2, sizeof(float) * (size_t) ncols * NE, cudaMemcpyDeviceToDevice, stream));
            gemv_f32(head.type, head.p, w.cur2, d_verify_logits, NE, N_VOCAB_UNPADDED, ncols, stream);
        }
        softcap(d_verify_logits, ncols * N_VOCAB_UNPADDED, SOFTCAP, stream);
        argmax_rows(d_verify_logits, d_verify_argmax, N_VOCAB_UNPADDED, ncols, stream);
        return;
    }
    if (fused_decode && mmvq_on && d_dec_q8 != nullptr && gemv_q8_supported(head.type, NE) && !ink2::dump_enabled()) {
        mix_norm_fused((const float* const*) bank_ptrs, bank_n, w.cur, out_res_q.f(), out_norm.f(), nullptr, nullptr,
                       w.cur2, ncols == 1 ? d_dec_q8 : nullptr, dec_q8_ne_stride, 1, NE, ncols, stream);
        if (spec_on && d_taps[3] != nullptr)
            CK(cudaMemcpyAsync(d_taps[3], w.cur2, sizeof(float) * (size_t) ncols * NE, cudaMemcpyDeviceToDevice, stream));
        if (ncols > 1) quantize_q8_1(w.cur2 + (size_t) (ncols - 1) * NE, d_dec_q8, NE, 1, stream);
        gemv_q8(head.type, head.p, d_dec_q8, w.logits, NE, N_VOCAB_UNPADDED, 1, stream);
        softcap(w.logits, N_VOCAB_UNPADDED, SOFTCAP, stream);
        return;
    }
    mix_states((const float* const*) bank_ptrs, bank_n, w.cur, out_res_q.f(), w.tmp, 1, NE, ncols, stream);
    rmsnorm_copy_into(w.cur2, out_norm.f(), NE, ncols, w.tmp, stream);
    if (spec_on && d_taps[3] != nullptr)
        CK(cudaMemcpyAsync(d_taps[3], w.cur2, sizeof(float) * (size_t) ncols * NE, cudaMemcpyDeviceToDevice, stream));
    if (!gemm_rows(head.type, head.p, w.cur2 + (size_t) (ncols - 1) * NE, w.logits, NE, N_VOCAB_UNPADDED, 1))
        gemv_decode(head.type, head.p, w.cur2 + (size_t) (ncols - 1) * NE, w.logits, NE, N_VOCAB_UNPADDED, 1);
    softcap(w.logits, N_VOCAB_UNPADDED, SOFTCAP, stream);
}


void GpuModel::Impl::forward(const int32_t* ids, int n, float* logits_host) {
    const int base = (int) pos;
    last_verify_m = 0;
    // Queue 3 Task 3.2: ensure any overlapped side-stream DSpark commit has finished before touching `d_taps` or DSpark KV.
    sync_dspark_commit();
    // Queue 3 Task 3.3: reclaim BOTH stage loan and prompt-arena loan BEFORE `ensure_work(n)` memsets `d_work`!
    if (n > 1) {
        expert_cache.begin_prefill(stream);
    }
    ensure_work(n);
    ensure_bank(n);
    Work& w = work;

    // M2: the step's bracket.  A DECODE step is `n == 1`; a prompt is the same forward run over chunks of up to
    // `max_cols` columns, and a chunk is not a step (a 32K prompt is 64 of them, which would both swamp the mean and
    // overrun the zone pool).  Prefill chunks are counted separately and reported as such.
    static const bool prof_prefill = []() {
        const char* e = std::getenv("SLENDER_INK2_PROFILE");
        return e != nullptr && e[0] == '2';
    }();
    const bool prof_step = g_prof.on && (prof_prefill ? (n > 1) : (n == 1));
    if (g_prof.on && !prof_step && n != 1) ++g_prof.prefill_chunks;
    g_zone = prof_step;
    if (prof_step) g_prof.reset();

    // MR-7b.2 P3a: a DECODE step takes the graph path when graphs are on; everything else (a prompt chunk, the oracle,
    // a profiled or dumped run) is the eager path, unchanged.  `graph_step` is false for any width but 1, which is the
    // whole of P3a's scope - a batch width > 1 is P3b/P7's.
    // MR-7c P8 Step 4: Prompt Loan lifecycle (reclaim staging before prefill above, lend staging/arena during decode).
    if (n == 1) {
        invalidate_staged_layer();
        if (!cpu_covers_all_pinned()) expert_cache.begin_decode(stream);
    }

    const bool graph_step = graph_on && n == 1;
    // MR-7b.2 P3b + P8 Step 4: when every pinned layer is covered by CPU doorbell or the P8 hot/cold expert cache,
    // the entire 48-layer decode step + head captures into ONE single CUDA graph (~1.00 launch/step!).
    const bool full_graph = graph_step && all_pinned_covered_for_graph();

    // The prelude's bank depth: `apply` pushes a bank entry on every application with `ip % 6 == 0`, and a decode's
    // prelude is applications 0..CORE0-1, so this is a constant of the model (one at CORE0 = 6).  It is needed BEFORE
    // the prelude runs, because it sizes the keep buffer - and in the full-graph path the prelude runs inside a capture,
    // where the host must not be asked for anything.  The buffer is sized for the constant; the captured body's own
    // count is asserted against it (`bank_after`), so a geometry change cannot silently under-size it.
    constexpr int kPreludeBank = (CORE0 + 5) / 6;
    static_assert(CORE0 == 6, "the prelude's bank depth below assumes the prelude is applications 0..5");
    constexpr int prev_max = 1;  // core pushes ip=6 and ip=12 -> i = prelude_bank+1 .. bank_n-1 is 1 entry (ip=12)
    // `bank_buf[0]` (pushed at ip=0) is never overwritten during `core_passes` (passes reset `bank_n = prelude_bank`),
    // so no `keep_bank` copy is needed -> 3 slots (`prelude`, `prev_bank`, `pass_out`), saving 18 MiB at c=2048!
    const size_t nke = (size_t) n * NE;
    const size_t keep_n = 1 + (size_t) prev_max + 1;
    float* keep = d_keep.f(keep_n * nke, "d_keep");
    float* prelude = keep;
    float* keep_bank = nullptr;
    float* prev_bank = prelude + nke;
    float* pass_out = prev_bank + (size_t) prev_max * nke;
    if (!bank_prev_ptrs) {
        CK(cudaMalloc(&bank_prev_ptrs, sizeof(float*) * (size_t) prev_max));
    }

    // MR-7b.2 P3a: the decode-side launch accounting starts at the first decode step, on BOTH paths, so a run's
    // "launches/step" is measured over the same window whether or not graphs are on.  Then publish this step's position
    // as DATA before anything that reads it: one 16-byte H2D on the engine's own stream, ordered before the replay and
    // costing no drain, so every consumer below - the pinned coda, the graphs, the head - reads the live position.
    if (n == 1 && !dec_base_set) {
        dec_base_set = true;
        dec_launch_base = ink2_launch_total();
    }
    if (n == 1) ++step_calls;
    if (graph_step) {
        step_args.pos = base;
        step_args.ncols = 1;
        step_args.slot0 = 0;
        step_args.pad = 0;
        CK(cudaMemcpyAsync(d_step_args, &step_args, sizeof(StepArgs), cudaMemcpyHostToDevice, stream));
    }

    // MR-7b.2 P3b: the whole step as ONE graph.  The ids are uploaded and the position published OUTSIDE (both are
    // tiny H2Ds whose host addresses must not be baked into a graph), then the replay records: the embedding, its norm,
    // the prelude, the three loop passes, the coda and the head.  `bank_n`/`msg_on` are host bookkeeping the body
    // advances; the cache entry keeps what it left and restores it, so no host state is asked for at replay.
    if (full_graph) {
        // the token ids arrive on the host: ONE 4-byte H2D, ordered before the replay on this stream
        CK(cudaMemcpyAsync(d_tok, ids, sizeof(int32_t) * (size_t) n, cudaMemcpyHostToDevice, stream));
        const int bucket = attn_bucket(pos);
        graph_prepare(bucket - 1);
        std::string err;
        const bool ok = graph_run(GK_CORE, 0, NPHYS, bucket, [&] {
            bank_n = 0;
            msg_on = false;
            embed_rows(emb.type, emb.p, emb.bytes / (size_t) emb.n_out, d_tok, 1, NE, w.cur, stream);
            rmsnorm_copy_into(w.cur, tok_norm.f(), NE, 1, w.cur, stream);
            for (int il = 0; il < CORE0; ++il) apply(il, il, 1, base);
            const int pb = bank_n;
            if (pb != kPreludeBank)
                std::fprintf(stderr, "ink2gpu: the prelude pushed %d bank entries, the buffers were sized for %d\n", pb,
                             kPreludeBank);
            CK(cudaMemcpyAsync(prelude, w.cur, sizeof(float) * nke, cudaMemcpyDeviceToDevice, stream));
            core_passes(1, base, prelude, keep_bank, prev_bank, pass_out, nke, pb, false, true);
            for (int il = CORE1; il < NPHYS; ++il) apply(il, il, 1, base);
            head_body(1);
        }, err);
        if (!ok) {
            std::fprintf(stderr, "ink2gpu: the full-step graph could not be captured (%s); this step runs eagerly\n",
                         err.c_str());
            bank_n = 0;
            msg_on = false;
            embed_rows(emb.type, emb.p, emb.bytes / (size_t) emb.n_out, d_tok, 1, NE, w.cur, stream);
            rmsnorm_copy_into(w.cur, tok_norm.f(), NE, 1, w.cur, stream);
            for (int il = 0; il < CORE0; ++il) apply(il, il, 1, base);
            const int pb = bank_n;
            CK(cudaMemcpyAsync(prelude, w.cur, sizeof(float) * nke, cudaMemcpyDeviceToDevice, stream));
            core_passes(1, base, prelude, keep_bank, prev_bank, pass_out, nke, pb, true, false);
            for (int il = CORE1; il < NPHYS; ++il) apply(il, il, 1, base);
            head_body(1);
        }
        if (ink2::dump_enabled()) {
            mix_states((const float* const*) bank_ptrs, bank_n, w.cur, out_res_q.f(), w.tmp, 1, NE, 1, stream);
            dump_tensor_plain("out_mixed", w.tmp, NE, 1, base - g_dump_base, stream);
        }
        read_back(logits_host, w.logits, sizeof(float) * (size_t) N_VOCAB_UNPADDED, stream);
        if (ink2::dump_enabled()) {
            std::vector<float> logits((size_t) N_VOCAB_UNPADDED);
            dump_tensor_plain("out_normed", w.cur2, NE, 1, base - g_dump_base, stream);
            std::memcpy(logits.data(), logits_host, sizeof(float) * logits.size());
            ink2::dump_put("logits", N_VOCAB_UNPADDED, 1, logits.data());
        }
        if (prof_step) g_prof.close_step(stream);
        g_zone = false;
        if (spec_on) {
            const float* tp[4] = {d_taps[0], d_taps[1], d_taps[2], d_taps[3]};
            dspark.commit_context(tp, base, n, stream);
        }
        pos += n;
        // MR-7c P5: the step's own key into the store, outside the graph (a store append is host bookkeeping around
        // kernels, and the attention already read the key from the scratch row).  A prefill appended its chunk itself.
        if (n == 1) flush_sparse(base);
        if (n == 1 && !cpu_covers_all_pinned()) expert_cache.on_committed_tokens(1, stream);
        return;
    }

    // the ids arrive on the host: one H2D copy into the model's permanent token buffer (a chunk at most), then the
    // kernel reads them like any other device array
    {
    ProfZone ze(PC_ELEM);   // the embedding, its norm and the H2D of the ids
    CK(cudaMemcpyAsync(d_tok, ids, sizeof(int32_t) * (size_t) n, cudaMemcpyHostToDevice, stream));
    embed_rows(emb.type, emb.p, emb.bytes / (size_t) emb.n_out, d_tok, n, NE, w.cur, stream);
    if (ink2::dump_enabled()) dump_tensor_plain("emb", w.cur, NE, n, base - g_dump_base, stream);
    // MR-7b.2 P2: one launch for `rmsnorm(cur -> tmp); copy(tmp -> cur)`
    rmsnorm_copy_into(w.cur, tok_norm.f(), NE, n, w.cur, stream);
    if (ink2::dump_enabled()) dump_tensor_plain("tok_norm", w.cur, NE, n, base - g_dump_base, stream);
    }

    // Start overlapped PCIe prefetch of the first pinned NVFP4 layer AFTER `embed_rows` (which reads pinned host
    // `token_embd.weight` over PCIe) so the two PCIe transfers never contend!
    if (n >= kPfMoeCols) {
        const int first_p = next_pinned_nvfp4_after(-1);
        if (first_p >= 0) prefetch_pinned_layer(first_p);
    }

    // the prelude, and what every later pass resets to
    bank_n = 0;
    msg_on = false;
    for (int il = 0; il < CORE0; ++il) apply(il, il, n, base);
    const int prelude_bank = bank_n;

    CK(cudaMemcpyAsync(prelude, w.cur, sizeof(float) * nke, cudaMemcpyDeviceToDevice, stream));

    // The loop core: the three passes over applications 6..17.  Eagerly inline; captured, ONE graph (skipped if
    // `!full_graph` and the loop core itself has uncached pinned layers, e.g. non-NVFP4 on 8 GB).
    if (graph_step && !res.has_pinned_core()) {
        const int bucket = attn_bucket(pos);
        graph_prepare(bucket - 1);
        std::string err;
        const bool ok = graph_run(GK_CORE, 0, CORE1 - CORE0, bucket, [&] {
            core_passes(n, base, prelude, keep_bank, prev_bank, pass_out, nke, prelude_bank, false, true);
        }, err);
        if (!ok) {
            std::fprintf(stderr, "ink2gpu: the loop-core graph could not be captured (%s); this step runs eagerly\n",
                         err.c_str());
            core_passes(n, base, prelude, keep_bank, prev_bank, pass_out, nke, prelude_bank, true, false);
        }
    } else {
        core_passes(n, base, prelude, keep_bank, prev_bank, pass_out, nke, prelude_bank, n == 1, false);
    }
    msg_on = false;

    // The coda: the applications after 17.  A pinned layer's routed experts read the host arena through the router's
    // read-back, so those run eagerly; a run of consecutive resident applications is captured, one graph a run.
    for (int il = CORE1; il < NPHYS;) {
        const int run = resident_run(il);
        if (graph_step && run > 0) {
            const int bucket = attn_bucket(pos);
            std::string err;
            const bool ok = graph_run(GK_RUN, il, run, bucket, [&] {
                for (int i = 0; i < run; ++i) apply(il + i, il + i, n, base);
            }, err);
            if (!ok) {
                std::fprintf(stderr, "ink2gpu: the coda graph at %d could not be captured (%s); it runs eagerly\n", il,
                             err.c_str());
                for (int i = 0; i < run; ++i) apply(il + i, il + i, n, base);
            }
            il += run;
        } else {
            apply(il, il, n, base);
            ++il;
        }
    }
    if (ink2::dump_enabled()) {
        mix_states((const float* const*) bank_ptrs, bank_n, w.cur, out_res_q.f(), w.tmp, 1, NE, n, stream);
        dump_tensor_plain("out_mixed", w.tmp, NE, n, base - g_dump_base, stream);
    }
    {
    ProfZone zh(PC_HEAD);   // the output head, including its logits read-back drain
    if (graph_step) {
        // the head's kernels are captured; the logits read-back is the step's one legitimate host round trip and stays
        // outside, after the replay
        const int bucket = attn_bucket(pos);
        std::string err;
        const bool ok = graph_run(GK_HEAD, 0, 1, bucket, [&] { head_body(n); }, err);
        if (!ok) {
            std::fprintf(stderr, "ink2gpu: the head graph could not be captured (%s); it runs eagerly\n", err.c_str());
            head_body(n);
        }
        read_back(logits_host, w.logits, sizeof(float) * (size_t) N_VOCAB_UNPADDED, stream);
    } else {
        head_row(n, logits_host);
    }
    }
    if (ink2::dump_enabled()) {
        std::vector<float> logits((size_t) N_VOCAB_UNPADDED);
        dump_tensor_plain("out_normed", w.cur2, NE, n, base - g_dump_base, stream);
        std::memcpy(logits.data(), logits_host, sizeof(float) * logits.size());
        ink2::dump_put("logits", N_VOCAB_UNPADDED, 1, logits.data());
    }
    if (prof_step) g_prof.close_step(stream);
    g_zone = false;
    if (spec_on) {
        const float* tp[4] = {d_taps[0], d_taps[1], d_taps[2], d_taps[3]};
        dspark.commit_context(tp, base, n, stream);
    }
    pos += n;
    // MR-7c P5: a decode's own key into the store, after the step and outside any captured body
    if (n == 1) flush_sparse(base);
    if (n == 1 && !cpu_covers_all_pinned()) expert_cache.on_committed_tokens(1, stream);
}

/// MR-7b.2 P3a: the maximal run of consecutive VRAM-resident applications from `il` on.  A pinned (or missing) layer
/// ends the run, because its routed experts take a host round trip today; P3b's doorbell is what lets them join one.
int GpuModel::Impl::resident_run(int il) const {
    for (int i = il; i < NPHYS; ++i) {
        const int phys = i < NPHYS ? i : CORE0 + (i - NPHYS) % (CORE1 - CORE0);
        if (!res.resident(phys)) return i - il;
    }
    return NPHYS - il;
}

/// One line a decode's graph accounting, printed at exit beside the M2 ledger: launches (graphs) vs launches (eager),
/// and the core graph's node count (what those launches used to be).
void GpuModel::Impl::print_graph_stats() const {
    if (step_calls == 0) return;
    const double steps = (double) (std::max)((uint64_t) 1, step_calls);
    // steady-state decode launches a step.  Both sides are counted the same way: the always-on launcher counter's
    // delta from the first decode step's start to the end of the run, so a capture's own (never-executed) launches are
    // taken out and the prompt chunk and the model load are outside the window.  A graph side additionally reports the
    // graph launches - one a captured body - and the nodes they replay.
    const uint64_t eager = ink2_launch_total() - dec_launch_base - dec_capture_launches;
    const double per_eager = (double) eager / steps;
    const double per_graph = (double) graph_launches / steps;
    if (!graph_on) {
        std::fprintf(stderr, "ink2gpu GRAPH: off (the eager oracle); %.2f kernel launches/step over %llu decode steps\n",
                     per_eager, (unsigned long long) step_calls);
    } else if (cpu_on) {
        std::fprintf(stderr,
                     "ink2gpu GRAPH: %llu decode steps, %d capture(s), %d cached graph(s); loop core %llu nodes; the "
                     "WHOLE step (48 slots + head) in ONE graph; %.2f graph launch(es)/step + %.2f eager kernel "
                     "launch(es)/step = %.2f launches/step\n",
                     (unsigned long long) step_calls, graph_captures, (int) graphs.size(),
                     (unsigned long long) graph_nodes_core, per_graph, per_eager, per_graph + per_eager);
    } else {
        std::fprintf(stderr,
                     "ink2gpu GRAPH: %llu decode steps, %d capture(s), %d cached graph(s); loop core %llu nodes in ONE "
                     "graph; %.2f graph launch(es)/step + %.2f eager kernel launch(es)/step = %.2f launches/step\n",
                     (unsigned long long) step_calls, graph_captures, (int) graphs.size(),
                     (unsigned long long) graph_nodes_core, per_graph, per_eager, per_graph + per_eager);
    }
    if (cpu_on && cpu_pool) {
        std::fprintf(stderr,
                     "ink2gpu CPU-MOE: %d pinned layer(s) over the mapped doorbell, %d thread(s), %.3f ms a request "
                     "(%llu request(s) served)\n",
                     (int) res.pinned_layers().size(), cpu_pool->threads(), cpu_pool->mean_request_us() / 1000.0,
                     (unsigned long long) cpu_pool->requests());
    }
}

bool GpuModel::Impl::open_dspark(std::string& err) {
    if (sparse.spec_max < 2) return true;
    if (sparse.sparse_kv) {
        std::fprintf(stderr, "ink2gpu DSPARK: --spec %d disabled with --inkling-sparse-kv (dense KV required for M>1 verify)\n",
                     sparse.spec_max);
        return true;
    }
    if (sparse.mtp_path.empty()) {
        err = "DSpark: --spec >= 2 requires mtp.safetensors (not found next to checkpoint)";
        return false;
    }
    const int ds_ctx = (int) (std::max)(ctx, (int64_t) kFullCapFloor);
    const size_t emb_rb = emb.bytes / (size_t) std::max(1, emb.n_out);
    if (!dspark.open(sparse.mtp_path, head.p, head.type, emb.p, emb.type, emb_rb, tok_norm.f(), ds_ctx, stream, err)) {
        return false;
    }
    // Allocate target taps [4][max_cols][NE], verify conv history ring [48][8], and verify logits/argmax.
    const size_t tap_bytes = sizeof(float) * (size_t) max_cols * NE;
    for (int i = 0; i < 4; ++i) CK(cudaMalloc((void**) &d_taps[i], tap_bytes));
    CK(cudaMalloc((void**) &d_vhist_xk, sizeof(float) * (size_t) NLOG * kVerifyMax * KVROW));
    CK(cudaMalloc((void**) &d_vhist_xv, sizeof(float) * (size_t) NLOG * kVerifyMax * KVROW));
    CK(cudaMalloc((void**) &d_vhist_wo, sizeof(float) * (size_t) NLOG * kVerifyMax * NE));
    CK(cudaMalloc((void**) &d_vhist_moe, sizeof(float) * (size_t) NLOG * kVerifyMax * NE));
    CK(cudaMalloc((void**) &d_vhist_jobs, sizeof(ExpertJob) * (size_t) NLOG * kVerifyMax * TOPK));
    CK(cudaMalloc((void**) &d_verify_logits, sizeof(float) * (size_t) kVerifyMax * N_VOCAB_UNPADDED));
    CK(cudaMalloc((void**) &d_verify_argmax, sizeof(int32_t) * (size_t) kVerifyMax));
    CK(cudaMalloc((void**) &d_vgroups, sizeof(VerifyExpertGroup) * (size_t) kVerifyMax * TOPK));
    CK(cudaMalloc((void**) &d_vn_unique, sizeof(int32_t)));
    CK(cudaMalloc((void**) &d_vparts, sizeof(float) * (size_t) kVerifyMax * TOPK * NE));
    CK(cudaStreamCreateWithFlags(&dspark_commit_stream, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&dspark_commit_ev, cudaEventDisableTiming));
    dspark_commit_pending = false;

    spec_on = true;
    spec_max_m = std::min(kVerifyMax, std::max(2, sparse.spec_max));
    const double extra_mib = (double) (4 * tap_bytes +
                                       sizeof(float) * (size_t) NLOG * kVerifyMax * (2 * KVROW + 2 * NE) +
                                       sizeof(float) * (size_t) kVerifyMax * N_VOCAB_UNPADDED) / 1048576.0;
    std::fprintf(stderr, "ink2gpu DSPARK: enabled (--spec %d, max draft K=%d, verify scratch %.1f MiB VRAM)\n",
                 spec_max_m, spec_max_m - 1, extra_mib);
    return true;
}

void GpuModel::Impl::init_verify_tables() {
    if (!spec_on) return;
    std::vector<VerifyHistSlot> hs((size_t) NLOG);
    for (int il = 0; il < NLOG; ++il) {
        const Slot& s = slots[(size_t) il];
        hs[(size_t) il] = VerifyHistSlot{s.hk, s.filled_k, s.hv, s.filled_v, s.hp, s.filled_p, s.hm, s.filled_m};
    }
    CK(cudaMalloc((void**) &d_vhist_slots, sizeof(VerifyHistSlot) * (size_t) NLOG));
    CK(cudaMemcpyAsync(d_vhist_slots, hs.data(), sizeof(VerifyHistSlot) * (size_t) NLOG, cudaMemcpyHostToDevice, stream));
}

void GpuModel::Impl::forward_verify(const int32_t* ids, int M, int32_t* out_argmax_host) {
    const int base = (int) pos;
    ensure_work(M);
    ensure_bank(M);
    Work& w = work;
    if (!cpu_covers_all_pinned()) expert_cache.begin_decode(stream);

    constexpr int prev_max = 1;
    const size_t nke = (size_t) M * NE;
    const size_t keep_n = 1 + (size_t) prev_max + 1;
    float* keep = d_keep.f(keep_n * nke, "d_keep");
    float* prelude = keep;
    float* keep_bank = nullptr;
    float* prev_bank = prelude + nke;
    float* pass_out = prev_bank + (size_t) prev_max * nke;
    if (!bank_prev_ptrs) CK(cudaMalloc(&bank_prev_ptrs, sizeof(float*) * (size_t) prev_max));

    if (!dec_base_set) {
        dec_base_set = true;
        dec_launch_base = ink2_launch_total();
    }
    ++step_calls;

    const bool full_graph = graph_on && fused_decode && all_pinned_covered_for_graph();
    CK(cudaMemcpyAsync(d_tok, ids, sizeof(int32_t) * (size_t) M, cudaMemcpyHostToDevice, stream));

    verify_mode = true;
    auto run_body = [&](bool graphable) {
        bank_n = 0;
        msg_on = false;
        embed_rows(emb.type, emb.p, emb.bytes / (size_t) emb.n_out, d_tok, M, NE, w.cur, stream);
        rmsnorm_copy_into(w.cur, tok_norm.f(), NE, M, w.cur, stream);
        for (int il = 0; il < CORE0; ++il) apply(il, il, M, base);
        const int pb = bank_n;
        CK(cudaMemcpyAsync(prelude, w.cur, sizeof(float) * nke, cudaMemcpyDeviceToDevice, stream));
        core_passes(M, base, prelude, keep_bank, prev_bank, pass_out, nke, pb, false, graphable);
        for (int il = CORE1; il < NPHYS; ++il) apply(il, il, M, base);
        head_body(M);
    };

    if (full_graph) {
        step_args.pos = base;
        step_args.ncols = M;
        step_args.slot0 = 0;
        step_args.pad = 0;
        CK(cudaMemcpyAsync(d_step_args, &step_args, sizeof(StepArgs), cudaMemcpyHostToDevice, stream));
        const int bucket = attn_bucket(pos + M - 1);
        graph_prepare(bucket - 1);
        std::string err;
        const bool ok = graph_run(GK_VERIFY, 0, M, bucket, [&] { run_body(true); }, err);
        if (!ok) {
            std::fprintf(stderr, "ink2gpu DSPARK: verify graph(M=%d) capture failed (%s); running eagerly\n",
                         M, err.c_str());
            run_body(false);
        }
    } else {
        run_body(false);
    }
    verify_mode = false;

    read_back(out_argmax_host, d_verify_argmax, sizeof(int32_t) * (size_t) M, stream);
    last_verify_m = M;
}

void GpuModel::Impl::print_spec_stats() const {
    if (!spec_on || spec_steps == 0) return;
    const double steps = (double) spec_steps;
    const double mean_acc = (double) spec_accepted / steps;
    const double acc_rate = spec_drafted > 0 ? (100.0 * (double) (spec_accepted - spec_steps) / (double) spec_drafted) : 0.0;
    std::fprintf(stderr,
                 "ink2gpu DSPARK: %llu verify steps, %llu drafted, %llu accepted (%.2f tok/step, %.1f%% draft accept); "
                 "draft %.2f ms + verify %.2f ms + commit %.2f ms = %.2f ms/step (%.1f eff tok/s)\n",
                 (unsigned long long) spec_steps, (unsigned long long) spec_drafted, (unsigned long long) spec_accepted,
                 mean_acc, acc_rate, spec_draft_ms / steps, spec_verify_ms / steps, spec_commit_ms / steps,
                 (spec_draft_ms + spec_verify_ms + spec_commit_ms) / steps,
                 (spec_draft_ms + spec_verify_ms + spec_commit_ms) > 1e-6
                     ? (1000.0 * (double) spec_accepted / (spec_draft_ms + spec_verify_ms + spec_commit_ms))
                     : 0.0);
}

// ---------------------------------------------------------------------------------------------------------------
// The output head for the last column
// ---------------------------------------------------------------------------------------------------------------
void GpuModel::Impl::head_row(int ncols, float* logits_host) {
    if (logits_host == nullptr) {
        // Non-final prefill chunk: skip 200K-vocab lm_head + stream drain (only compute DSpark tap[3] if spec is on).
        if (spec_on && d_taps[3] != nullptr) {
            Work& w = work;
            if (fused_decode && !ink2::dump_enabled()) {
                mix_norm_fused((const float* const*) bank_ptrs, bank_n, w.cur, out_res_q.f(), out_norm.f(),
                               nullptr, nullptr, w.cur2, nullptr, 0, 1, NE, ncols, stream);
            } else {
                mix_states((const float* const*) bank_ptrs, bank_n, w.cur, out_res_q.f(), w.tmp, 1, NE, ncols, stream);
                rmsnorm_copy_into(w.cur2, out_norm.f(), NE, ncols, w.tmp, stream);
            }
            CK(cudaMemcpyAsync(d_taps[3], w.cur2, sizeof(float) * (size_t) ncols * NE, cudaMemcpyDeviceToDevice, stream));
        }
        return;
    }
    head_body(ncols);
    read_back(logits_host, work.logits, sizeof(float) * (size_t) N_VOCAB_UNPADDED, stream);
}


// ---------------------------------------------------------------------------------------------------------------
// The public surface
// ---------------------------------------------------------------------------------------------------------------

GpuModel::GpuModel(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

GpuModel::~GpuModel() = default;

std::unique_ptr<GpuModel> GpuModel::open(const slender::GgufModel& gm, int64_t context, const TauParams& tau,
                                         std::string& err) {
    return open(gm, context, tau, SparseCfg{}, err);
}

std::unique_ptr<GpuModel> GpuModel::open_impl(const slender::GgufModel* gm,
                                              const slender::inkling2native::NativeSource* ns,
                                              int64_t context, const TauParams& tau,
                                              const SparseCfg& sparse_cfg, std::string& err) {
#if defined(_WIN32)
    ScopedWin32CrashBreadcrumb win32_crash_guard;
#endif
    open_trace("open_impl:make_impl");
    auto impl = std::make_unique<Impl>();
    impl->gm = gm;
    impl->ns = ns;
    impl->ctx = context > 0 ? context : kDefaultContext;
    impl->tau_floor = tau.floor >= 1 ? tau.floor : 8192;
    impl->tau_alpha = tau.alpha >= 0.0f ? tau.alpha : 0.1f;
    impl->sparse = sparse_cfg;
    // MR-7c P5: SLENDER_INK2_NO_FLASH_ATTN=1 keeps the legacy full-attention kernel on the same binary as the oracle a
    // parity gate compares the Split-K one against (`--inkling-sparse-kv` decides the store, separately).
    impl->flash_attn = [] {
        const char* e = std::getenv("SLENDER_INK2_NO_FLASH_ATTN");
        return !(e != nullptr && e[0] == '1');
    }();
    if (!impl->flash_attn)
        std::fprintf(stderr, "ink2gpu: SLENDER_INK2_NO_FLASH_ATTN=1: the legacy full-attention kernel (the Split-K "
                             "oracle)\n");
    // Initialize device and enable cudaDeviceMapHost BEFORE the CUDA primary context is created by
    // cudaStreamCreateWithFlags so mapped host allocations (token_embd, ResidencyMap, DSpark) never fail or leave a
    // sticky cudaErrorSetOnActiveProcess error on Windows WDDM.
    open_trace("open_impl:cuda_device_init");
    {
        int dev_count = 0;
        const cudaError_t e_cnt = cudaGetDeviceCount(&dev_count);
        if (e_cnt != cudaSuccess || dev_count <= 0) {
            (void) cudaGetLastError();
            err = std::string("ink2gpu: no CUDA device available: ") + cudaGetErrorString(e_cnt);
            return nullptr;
        }
        (void) cudaSetDevice(0);
        (void) cudaGetLastError();
        (void) cudaSetDeviceFlags(cudaDeviceMapHost);
        (void) cudaGetLastError();
    }
    open_trace("open_impl:create_stream");
    const cudaError_t e = cudaStreamCreateWithFlags(&impl->stream, cudaStreamNonBlocking);
    if (e != cudaSuccess) {
        err = std::string("ink2gpu: the CUDA stream could not be created: ") + cudaGetErrorString(e);
        return nullptr;
    }
    g_stream = impl->stream;
    impl->d_work.stream = impl->stream;
    impl->d_bank.stream = impl->stream;
    impl->d_keep.stream = impl->stream;
    impl->kv_mode = kv_mode_from_name(std::getenv("SLENDER_INK2_KV"));
    if (impl->kv_mode < 0) impl->kv_mode = KV_MODE_Q8;
    set_acc_double(env_int("SLENDER_INK2_ACC_DOUBLE", 0) != 0);
    impl->swa_gqa3_on = (std::getenv("SLENDER_INK2_NO_SWA_GQA3") == nullptr) && !acc_double();
    // MR-7c P8: SLENDER_INK2_NVFP4_REF=1 is the unfused FP32 reference oracle (exact parity gate).
    set_nvfp4_ref(env_int("SLENDER_INK2_NVFP4_REF", 0) != 0);
    // MR-7c P7a: the dp4a decode is the default; SLENDER_INK2_NO_MMVQ=1 is the Q-STD oracle (every decode projection and
    // every routed expert back on the exact FP32 unpack on the same binary), and a double accumulator cannot be a dp4a
    // chain, so SLENDER_INK2_ACC_DOUBLE=1 turns it off too.
    impl->mmvq_on = [] {
        const char* e = std::getenv("SLENDER_INK2_NO_MMVQ");
        return !(e != nullptr && e[0] == '1');
    }() && !acc_double() && !nvfp4_ref();
    impl->fused_decode = impl->mmvq_on && (env_int("SLENDER_INK2_NO_FUSED_DECODE", 0) == 0);
    if (nvfp4_ref())
        std::fprintf(stderr, "ink2gpu: SLENDER_INK2_NVFP4_REF=1: unfused FP32 reference decode oracle active\n");
    else if (!impl->mmvq_on)
        std::fprintf(stderr, "ink2gpu: %s=1: the exact FP32 unpack for every decode product (the P7a MMVQ oracle)\n",
                     acc_double() ? "SLENDER_INK2_ACC_DOUBLE" : "SLENDER_INK2_NO_MMVQ");
    else
        std::fprintf(stderr, "ink2gpu: dp4a decode on (%s): q8_1 activations, fused NVFP4 MoE + glue chain "
                             "(SLENDER_INK2_NVFP4_REF=1 is the oracle)\n",
                     impl->fused_decode ? "P8 fused glue+MoE" : "unfused");
    std::fflush(stderr);
    // MR-7b.2 P2: the vectorized per-type decode is the default; this keeps the exact scalar `row_at` loop in the
    // single-token GEMV and the routed-expert kernels as an oracle on the same binary.
    set_scalar_gemv(env_int("SLENDER_INK2_SCALAR_GEMV", 0) != 0);
    if (scalar_gemv())
        std::fprintf(stderr, "ink2gpu: SLENDER_INK2_SCALAR_GEMV=1: the exact scalar row_at GEMV path (the P2 oracle)\n");
    // M2: the decode step ledger, default off.  Both halves read the same switch: the kernel launch counter in
    // ink2_kernels.cu and the event zones here.
    {
        const bool on = env_int("SLENDER_INK2_PROFILE", 0) != 0;
        set_ink2_profile(on);
        g_prof.on = on;
        if (on) {
            if (!g_prof.ensure())
                std::fprintf(stderr, "ink2gpu: SLENDER_INK2_PROFILE=1 but the CUDA events could not be created; the "
                                     "ledger is off\n");
            else
                std::fprintf(stderr, "ink2gpu: SLENDER_INK2_PROFILE=1: the step ledger is on (CUDA events, %d zones, "
                                     "counted launches and drains)\n", Prof::kMaxZones);
        }
    }
    // Stage 2 Prefill + 12 GB unlock: adaptive default chunk width —
    //   2048 on >=14 GiB GPUs, or 12 GB class (>10 GiB total) when free VRAM keeps clean headroom
    //     above dense + state + workspace(2048) + reserve + context + optional DSpark + 7,800 MiB whole-layer staging
    //     floor (plus 200 MiB WDDM safety margin);
    //   1024 on tighter 12 GB class (>10 GiB total, or simulated expert VRAM > 7.5 GiB);
    //   256  on <=10 GiB GPUs (8-10 GB cards or simulated expert VRAM <= 7.5 GiB).
    {
        int def_cols = 256;
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            if (total_b >= (14ULL << 30)) {
                def_cols = 2048;
            } else if (total_b > (10ULL << 30)) {
#if defined(_WIN32)
                const int64_t res_mib = env_int("SLENDER_INK2_VRAM_RESERVE_MIB", 256);
#else
                const int64_t res_mib = env_int("SLENDER_INK2_VRAM_RESERVE_MIB", 128);
#endif
                int64_t ctx_mib = 64;
                if (!impl->sparse.sparse_kv && impl->ctx > kFullCapFloor) {
                    const int64_t growth =
                        8LL * 2LL * (impl->ctx - kFullCapFloor) * (int64_t) kv_row_bytes(impl->kv_mode, KVROW);
                    const int64_t need_mib = (growth >> 20) + 112;
                    if (need_mib > ctx_mib) ctx_mib = need_mib;
                }
                ctx_mib = env_int("SLENDER_INK2_CONTEXT_MIB", (int) ctx_mib);
                const int64_t dspark_mib = (impl->sparse.spec_max >= 2 && !impl->sparse.sparse_kv) ? 420 : 0;
                const uint64_t need_2048_bytes =
                    (uint64_t) (2050 + 160 + 370 + dspark_mib + res_mib + ctx_mib + 8000) << 20;
                def_cols = (free_b >= need_2048_bytes) ? 2048 : 1024;
            } else {
                def_cols = 256;
            }
        }
        if (const char* cap_gib = std::getenv("SLENDER_INK2_EXPERT_VRAM_GIB")) {
            const double gib = std::atof(cap_gib);
            if (gib > 0.0) {
                int sim_cols = 256;
                if (gib >= 8.2) sim_cols = 2048;
                else if (gib > 7.5) sim_cols = 1024;
                if (sim_cols < def_cols) def_cols = sim_cols;
            }
        }
        impl->max_cols = (std::max)(1, (std::min)(kMaxColsCeiling, env_int("SLENDER_INK2_COLS", def_cols)));
    }
    // MR-7b.2 P1a: SLENDER_INK2_GEMV_PREFILL=1 keeps today's exact gemv_f32 prefill for every width - the parity oracle
    // the batched BF16 GEMM path is gated against.  Read once, here, so a chunk's choice cannot change inside a run.
    impl->gemv_prefill = [] {
        const char* e = std::getenv("SLENDER_INK2_GEMV_PREFILL");
        return e != nullptr && e[0] == '1';
    }();
    // MR-7b.2 P1b: an A/B oracle for the grouped MoE ALONE - the dense GEMM path stays on, only the routed experts go
    // back to the per-job kernels, so a difference between the two runs is the grouped arithmetic and nothing else.
    impl->moe_grouped_on = [] {
        const char* e = std::getenv("SLENDER_INK2_MOE_NOGROUP");
        return !(e != nullptr && e[0] == '1');
    }();
    // Read Stage 2 Prefill switches BEFORE `place_experts()` so workspace & tile compaction match exact runtime usage!
    const bool dev_sm80_plus = [] {
#if defined(SLENDER_USE_HIP)
        return false;   // HIP reports the gfx major as the compute capability; the sm_80+ kernels are NVIDIA assembly
#endif
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return slender::cc_major_of(major) >= 8;
    }();
    impl->fp4_prefill_on = dev_sm80_plus && [] {
        const char* e = std::getenv("SLENDER_INK2_NO_FP4_PREFILL");
        return !(e != nullptr && e[0] == '1');
    }();
    impl->fp4_prefill_f16 = [] {
        const char* e = std::getenv("SLENDER_INK2_FP4_PREFILL_F16");
        return e != nullptr && e[0] == '1';
    }();
    impl->q8_gemm_on = dev_sm80_plus && (std::getenv("SLENDER_INK2_NO_Q8_GEMM") == nullptr) && !acc_double() && !ink2::dump_enabled();
    // MR-7c P7a Part 2b: the fused MMQ prefill.  **OPT-IN AND EXPERIMENTAL, and NOT for quality work.**
    //
    // Measured on 5060Ti-Linux-sm120 at a 2,048-column chunk on a 1K prompt: 1.15x the BF16 path's tok/s, and the
    // routed-expert product on its own reproduces the BF16 path (KL 5.8e-6 with the dense products on the exact GEMV).
    // But with the BF16 DENSE products in the same chunk the first token lands at KL 0.26 with argmax still exact - a
    // defect this step did not isolate (the routed product and the aliasing were each cleared byte for byte on their
    // own).  Q-STD therefore HOLDs the path: it is off by default, `SLENDER_INK2_NO_MMQ_PREFILL=1` states that
    // explicitly, and `SLENDER_INK2_MMQ_PREFILL=1` is what turns it on for the benchmark it was measured for.
    impl->mmq_prefill = [] {
        const char* e = std::getenv("SLENDER_INK2_NO_MMQ_PREFILL");
        if (e != nullptr && e[0] == '1') return false;
        const char* on = std::getenv("SLENDER_INK2_MMQ_PREFILL");
        return on != nullptr && on[0] == '1';
    }();
    impl->mmq_dense_on = [] {
        const char* e = std::getenv("SLENDER_INK2_MMQ_DENSE");
        return e != nullptr && e[0] == '1';
    }();
    if (!impl->load_dense(err)) return nullptr;
    // MR-7c P7b: open DSpark BEFORE place_experts() so its exact VRAM footprint (~330 MiB) is deducted automatically.
    if (impl->sparse.spec_max >= 2) {
        open_trace("open_impl:open_dspark");
        if (!impl->open_dspark(err)) return nullptr;
        std::fflush(stderr);
    }
    // MR-7c P5: the paged store must exist before the slots are allocated (a full-attention slot's VRAM cache is the
    // store's job under it) and after the dense weights (its VRAM price is checked against what is still free).
    bool sparse_ok = true;
    if (impl->sparse.sparse_kv) {
        open_trace("open_impl:sparse_open");
        sparse_ok = impl->sparse_open();
        if (!sparse_ok) {
            err = "the paged-sparse KV store could not be opened (see the lines above)";
            return nullptr;
        }
    }
    if (!impl->place_experts(err)) return nullptr;
    open_trace("open_impl:init_slots");
    impl->init_slots();
    impl->init_verify_tables();
    open_trace("open_impl:ensure_work");
    impl->ensure_work(impl->max_cols);
    impl->ensure_bank(impl->max_cols);
    if (impl->store) {
        CK(cudaMalloc((void**) &impl->d_kvscratch, (size_t) NLOG * 2 * KVROW * sizeof(float)));
        CK(cudaMemsetAsync(impl->d_kvscratch, 0, (size_t) NLOG * 2 * KVROW * sizeof(float), impl->stream));
    }
    // the prompt tiles go last: place_experts already held their bytes back out of the expert budget
    open_trace("open_impl:prefill_tiles");
    const bool tiles = !impl->gemv_prefill && impl->prefill_tiles_alloc();
    if (impl->gemv_prefill)
        std::fprintf(stderr, "ink2gpu: SLENDER_INK2_GEMV_PREFILL=1: the exact GEMV path for every width (the parity "
                             "oracle; no prompt tiles allocated)\n");
    else if (!tiles)
        std::fprintf(stderr, "ink2gpu: the prompt GEMM path is off; every chunk takes the exact GEMV path\n");
    else {
        // MR-7b.2 P1b: the grouped MoE's bucket arrays and its copy stream.  Their size is `stage_jobs` (TOPK * the
        // widest chunk), the same bound the per-job path already allocates for `d_ids`/`d_weights`, so this adds two
        // buffers of at most 128 bytes a column - 2 MiB each at the 4,096-column ceiling and 32 KiB at the default.
        impl->grouped_ok = impl->moe_grouped_alloc();
        std::fprintf(stderr, "ink2gpu: prompt GEMM path on: BF16 tiles + cuBLAS workspace %.1f MiB, chunks of %d+ columns"
                             "%s\n", impl->pf_bytes / 1048576.0, kPfGemmCols,
                     impl->grouped_ok ? "; grouped Top-8 Situ MoE from 16 columns (staged, double-buffered)" :
                                       "; the grouped MoE is off (the per-job path)");
        if (impl->fp4_prefill_on) {
            const bool tc = !impl->fp4_prefill_f16 && fp4pf::fp4_tc_available();
            std::fprintf(stderr, "ink2gpu: P8 2-term NVFP4 grouped MoE prefill on (%s, zero host syncs; "
                                 "SLENDER_INK2_NO_FP4_PREFILL=1 is the BF16 oracle)\n",
                         tc ? "Blackwell sm_120a mxf4nvf4 TC" : "portable sm_89 mma.f16 TC");
        }
        if (impl->q8_gemm_on) {
            std::fprintf(stderr, "ink2gpu: Stage 2 direct Q8_0 INT8 TC dense GEMM on (m16n8k32.s8, sm_80+; "
                                 "SLENDER_INK2_NO_Q8_GEMM=1 is the BF16 cuBLAS oracle)\n");
        }
        if (impl->kv_mode == KV_MODE_Q8 && !acc_double() && attn_prompt_tc_available()) {
            std::fprintf(stderr, "ink2gpu: Stage 1 Tensor-Core FlashAttention prefill on (m16n8k16 FP16 TC, Full + SWA, "
                                 "sm_80+; SLENDER_INK2_NO_TC_PREFILL=1 is the scalar oracle)\n");
        }
        // MR-7c P7a Part 2b: the fused MMQ prefill's scratch, and its Context (one a prompt path).  It needs the
        // grouped path's host bucket arrays, so it is opened after them; a failure prints why and leaves the prompt on
        // the BF16 tiles above.  OFF by default (see `mmq_prefill`): its Q-STD drift does not clear the plan's bar, so
        // `SLENDER_INK2_MMQ_PREFILL=1` is the switch and the message says which path is running.
        if (impl->mmq_prefill) {
            if (impl->grouped_ok) impl->mmq_open();
        } else if (std::getenv("SLENDER_INK2_NO_MMQ_PREFILL") == nullptr) {
            std::fprintf(stderr, "ink2gpu: the prompt keeps the BF16 dequant + cuBLAS path; the fused MMQ prefill is "
                                 "opt-in (SLENDER_INK2_MMQ_PREFILL=1), measured 1.15x faster but at KL 0.0567 on 1K "
                                 "against this build's BF16 path (Q-STD HOLD, so it cannot be the default)\n");
        } else {
            std::fprintf(stderr, "ink2gpu: SLENDER_INK2_NO_MMQ_PREFILL=1: the prompt keeps the BF16 dequant + cuBLAS "
                                 "path (the P7a prefill oracle)\n");
        }
    }

    // MR-7b.2 P3a: the decode step's CUDA graphs.  On by default; `SLENDER_INK2_NO_GRAPH=1` is the oracle, and the
    // profile (`SLENDER_INK2_PROFILE=1`) or an active tensor dump force it off - the ledger's events inside a captured
    // body would be recorded once at capture and never elapsed per replay, and a dump's read-backs cannot be recorded
    // at all.  Read once, here, so a step's path cannot change inside a run.
    {
        const char* no = std::getenv("SLENDER_INK2_NO_GRAPH");
        const bool off_env = no != nullptr && no[0] == '1';
        const bool blocked = g_prof.on || ink2::dump_enabled();
        impl->graph_on = !off_env && !blocked;
        if (off_env)
            std::fprintf(stderr, "ink2gpu: SLENDER_INK2_NO_GRAPH=1: decode runs eagerly (the graph oracle)\n");
        else if (blocked)
            std::fprintf(stderr, "ink2gpu: decode graphs are off: %s and a capture cannot record it (the eager path "
                                 "keeps the ledger/dump exact)\n",
                         g_prof.on ? "SLENDER_INK2_PROFILE=1" : "a tensor dump");
        else
            std::fprintf(stderr, "ink2gpu: decode CUDA graphs are on (loop core captured as one graph; "
                                 "SLENDER_INK2_NO_GRAPH=1 disables)\n");
        if (impl->graph_on) {
            if (cudaMalloc((void**) &impl->d_step_args, sizeof(StepArgs)) != cudaSuccess) {
                impl->d_step_args = nullptr;
                impl->graph_on = false;
                std::fprintf(stderr, "ink2gpu: d_step_args could not be allocated; decode runs eagerly\n");
            } else {
                CK(cudaMemsetAsync(impl->d_step_args, 0, sizeof(StepArgs), impl->stream));
            }
        }
    }

    // MR-7c P8 Step 4 + Queue 3 Tasks 3.3 & 3.6 + Fix 5: per-expert hot/cold VRAM cache + Prompt Loan + multi-region
    // Prompt-Arena Lending (both `d_work` decode-idle tail AND `pf_arena`, both cleanly reclaimed in `begin_prefill()`).
    if (impl->fused_decode && !impl->res.pinned_layers().empty()) {
        open_trace("open_impl:expert_cache");
        impl->expert_cache.open(impl->res, impl->stream);
        const char* no_arena = std::getenv("SLENDER_INK2_NO_ARENA_LOAN");
        const bool allow_arena_loan = !(no_arena != nullptr && no_arena[0] == '1');
        if (allow_arena_loan && impl->expert_cache.managed_count() > 0) {
            const size_t decode_work_bytes =
                ((work_floats(Impl::kVerifyMax, impl->work_cfg) * sizeof(float)) + 255u) & ~size_t(255u);
            const size_t d_work_tail_bytes =
                (impl->d_work.p != nullptr && impl->d_work.n > decode_work_bytes)
                    ? (impl->d_work.n - decode_work_bytes)
                    : 0;
            void* d_work_tail_ptr =
                (d_work_tail_bytes > 0) ? (static_cast<uint8_t*>(impl->d_work.p) + decode_work_bytes) : nullptr;

            // Attach the larger decode-idle prefill buffer first, then cleanly lend the second disjoint buffer too.
            void* first_ptr = d_work_tail_bytes >= impl->pf_arena_bytes ? d_work_tail_ptr : impl->pf_arena;
            size_t first_bytes = d_work_tail_bytes >= impl->pf_arena_bytes ? d_work_tail_bytes : impl->pf_arena_bytes;
            void* second_ptr = d_work_tail_bytes >= impl->pf_arena_bytes ? impl->pf_arena : d_work_tail_ptr;
            size_t second_bytes = d_work_tail_bytes >= impl->pf_arena_bytes ? impl->pf_arena_bytes : d_work_tail_bytes;
            if (first_ptr != nullptr && first_bytes > 0) {
                impl->res.set_prompt_arena(first_ptr, first_bytes);
                impl->expert_cache.attach_prompt_arena(first_ptr, first_bytes);
            }
            if (second_ptr != nullptr && second_bytes > 0) {
                impl->expert_cache.add_prompt_arena(second_ptr, second_bytes);
            }
        }
    }

    // MR-7b.2 P3b + Fix 2: pinned-layer CPU AVX2/FMA MoE doorbell (default-ON when ExpertCache coverage < 50%
    // on low-VRAM cards like 12 GB, or when ExpertCache doesn't cover all pinned layers; SLENDER_INK2_CPU_MOE=0 opts out).
    if (!impl->res.pinned_layers().empty()) {
        open_trace("open_impl:cpu_moe");
        impl->cpu_moe_open();
    }

    // When CpuMoe covers all pinned layers AND prefill can stage every pinned layer whole (`can_stage_whole`),
    // close ExpertCache cleanly so decode/prefill pay zero cache-loan, hit-tally, or rebalance overhead!
    if (impl->cpu_covers_all_pinned() && impl->expert_cache.managed_count() > 0) {
        bool all_stage_whole = impl->res.staging_contiguous();
        if (all_stage_whole) {
            for (int phys : impl->res.pinned_layers()) {
                const LayerExperts& L = impl->res.layer(phys);
                if (L.host == nullptr || (L.gu_bytes + L.dn_bytes > impl->res.staging_bytes())) {
                    all_stage_whole = false;
                    break;
                }
            }
        }
        if (all_stage_whole) {
            impl->expert_cache.close();
            impl->res.set_prompt_arena(nullptr, 0);
        }
    }

    if (impl->spec_on && impl->expert_cache.managed_count() > 0 && !impl->cpu_covers_all_pinned()) {
        std::vector<int32_t> slot_midx((size_t) NLOG, -1);
        for (int il = 0; il < NLOG; ++il) {
            slot_midx[(size_t) il] = impl->expert_cache.managed_index(impl->slots[(size_t) il].phys);
        }
        CK(cudaMalloc((void**) &impl->d_slot_managed_idx, sizeof(int32_t) * (size_t) NLOG));
        CK(cudaMemcpyAsync(impl->d_slot_managed_idx, slot_midx.data(), sizeof(int32_t) * (size_t) NLOG,
                           cudaMemcpyHostToDevice, impl->stream));
    }

    // MR-7c P5 + Queue 3 Task 3.1: the Split-K partials for the widest key range this run can take (and at least
    // `kSwaSplits` when `swa_gqa3_on`), sized once at open so no step or captured body ever grows the buffer.
    if (impl->flash_attn || impl->swa_gqa3_on) {
        int need_splits = impl->flash_attn ? attention_splits((std::max)(impl->ctx, (int64_t) kFullCapFloor)) : 0;
        if (impl->swa_gqa3_on && need_splits < kSwaSplits) need_splits = kSwaSplits;
        if (need_splits > 0) impl->ensure_flash_partial(need_splits);
    }

    // Stage 2 Prefill: pre-load lazy CUDA modules and dynamic SMEM attributes at open so the first prefill suffers
    // zero cold `cuLibraryLoadData` stalls (~167 ms saved on first prompt!).
    if (!impl->gemv_prefill) {
        open_trace("open_impl:warmup");
        if (impl->fp4_prefill_on) fp4pf::warmup();
        if (impl->q8_gemm_on) q8pf::warmup();
        if (impl->kv_mode == KV_MODE_Q8 && attn_prompt_tc_available()) attn_prompt_warmup();
        if (impl->prefill_tiles_ok() && impl->max_cols >= kPfGemmCols) {
            float* warm_y = impl->pf_y != nullptr ? impl->pf_y : impl->work.proj;
            impl->gemm.bf16(impl->pf_x, impl->pf_w, warm_y, 32, 128, 128);
        }
        if (impl->mmvq_on && impl->d_dec_q8 != nullptr && gemv_q8_supported(impl->head.type, NE)) {
            CK(cudaMemsetAsync(impl->d_dec_q8, 0, impl->dec_q8_ne_stride, impl->stream));
            gemv_q8(impl->head.type, impl->head.p, impl->d_dec_q8, impl->work.logits, NE, 1, 1, impl->stream);
        }
    }

    // Release references to the model source: `GpuModel` never reads `gm` or `ns` after `open` completes, so the
    // caller can immediately drop any file mapping or synthetic buffers.
    impl->gm = nullptr;
    impl->ns = nullptr;
    std::vector<uint8_t>().swap(impl->load_scratch);

    open_trace("open_impl:device_sync");
    const cudaError_t sync = cudaDeviceSynchronize();
    if (sync != cudaSuccess) {
        err = std::string("ink2gpu: CUDA setup failed: ") + cudaGetErrorString(sync);
        std::fprintf(stderr, "ink2gpu: %s\n", err.c_str());
        std::fflush(stderr);
        return nullptr;
    }
    open_trace("open_impl:done");
    std::fflush(stderr);
    return std::unique_ptr<GpuModel>(new GpuModel(std::move(impl)));
}

std::unique_ptr<GpuModel> GpuModel::open(const slender::GgufModel& gm, int64_t context, const TauParams& tau,
                                         const SparseCfg& sparse_cfg, std::string& err) {
    return open_impl(&gm, nullptr, context, tau, sparse_cfg, err);
}

std::unique_ptr<GpuModel> GpuModel::open_native(const slender::inkling2native::NativeSource& ns, int64_t context,
                                                const TauParams& tau, const SparseCfg& sparse_cfg, std::string& err) {
    return open_impl(nullptr, &ns, context, tau, sparse_cfg, err);
}

bool GpuModel::prefill(const std::vector<int>& ids, std::vector<float>& logits) {
    if (ids.empty()) return false;
    logits.resize((size_t) N_VOCAB_UNPADDED);
    const bool dump = ink2::dump_enabled();
    if (dump) {
        g_dump_base = (int) impl_->pos;
        ink2::dump_begin(impl_->pos, ids);
    }
    // MR-7b: the prompt runs in chunks of up to `max_cols` columns, so a layer's weights are read once a chunk and the
    // attention sees the chunk's whole K/V.  A chunk of 1 is the MR-7a step, so `SLENDER_INK2_COLS=1` reproduces it.
    const int width = std::max(1, impl_->max_cols);
    std::vector<int32_t> buf;
    for (size_t at = 0; at < ids.size();) {
        const int n = (int) (std::min)((size_t) width, ids.size() - at);
        const bool want_logits = dump || (at + (size_t) n >= ids.size());
        buf.assign(ids.begin() + (ptrdiff_t) at, ids.begin() + (ptrdiff_t) (at + (size_t) n));
        impl_->forward(buf.data(), n, want_logits ? logits.data() : nullptr);
        at += (size_t) n;
    }
    CK(cudaStreamSynchronize(impl_->stream));
    if (dump) {
        ink2::dump_flush();
        ink2::dump_end();
    }
    return true;
}

bool GpuModel::step(int token, std::vector<float>& logits) {
    logits.resize((size_t) N_VOCAB_UNPADDED);
    const int32_t tok = token;
    impl_->forward(&tok, 1, logits.data());
    sync_counted(impl_->stream);   // the step's drain (counted by the M2 ledger)
    return true;
}

bool GpuModel::spec_enabled() const { return impl_->spec_on; }
int GpuModel::spec_max() const { return impl_->spec_max_m; }

bool GpuModel::verify_logits(int row, float* dst, int64_t n) const {
    if (!impl_->spec_on || impl_->d_verify_logits == nullptr || dst == nullptr || n <= 0) return false;
    if (row < 0 || row >= impl_->last_verify_m) return false;
    const int64_t m = (std::min)(n, (int64_t) N_VOCAB_UNPADDED);
    CK(cudaMemcpy(dst, impl_->d_verify_logits + (size_t) row * (size_t) N_VOCAB_UNPADDED,
                  (size_t) m * sizeof(float), cudaMemcpyDeviceToHost));
    return m == n;
}

bool GpuModel::spec_step(int anchor_token, std::vector<int>& out_tokens) {
    return spec_step_sampled(anchor_token, out_tokens, nullptr, {}, nullptr);
}

bool GpuModel::spec_step_sampled(int anchor_token, std::vector<int>& out_tokens, int* out_n_drafted,
                                 const std::function<void(const int32_t*, int)>& on_drafts,
                                 const std::function<int(int)>* sample_row) {
    out_tokens.clear();
    if (out_n_drafted != nullptr) *out_n_drafted = 0;
    if (!impl_->spec_on) return false;
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();

    // Respect expert cache window_limit (when ExpertCache drives decode) and adaptive DraftPolicy.
    int max_m = impl_->spec_max_m;
    if (!impl_->cpu_covers_all_pinned()) {
        const int wlim = impl_->expert_cache.window_limit();
        if (wlim > 0 && wlim < max_m) max_m = wlim;
    }
    const int max_k = (std::max)(1, max_m - 1);
    static const bool fixed_k = std::getenv("SLENDER_INK2_SPEC_FIXED") != nullptr;
    int K = max_k;
    if (!fixed_k && max_k >= 3) {
        // Adaptive DraftPolicy: pick K = clamp(round(ema_match) + 1, 2, max_k) to maximize tok/ms!
        const int adapt_k = (int) std::lround(impl_->spec_ema_match) + 1;
        K = (std::max)(2, (std::min)(max_k, adapt_k));
    }
    const int pos0 = (int) impl_->pos;

    // Queue 3 Task 3.2: ensure previous step's overlapped side-stream DSpark commit finished before drafting.
    impl_->sync_dspark_commit();
    int32_t drafts[kDsMaxDrafts] = {};
    float confs[kDsMaxDrafts] = {};
    impl_->dspark.draft_block((int32_t) anchor_token, pos0, K, drafts, confs, impl_->stream);
    const auto t1 = Clock::now();

    // Confidence-gated verify truncation (0-ULP bit-exact): stop verifying past low-confidence drafts so we don't
    // pay target MoE bandwidth for tokens DSpark itself expects to reject. SLENDER_INK2_CONF_THRESH=0 disables.
    static const float conf_thresh = []() -> float {
        const char* e = std::getenv("SLENDER_INK2_CONF_THRESH");
        return (e != nullptr && e[0] != '\0') ? std::strtof(e, nullptr) : 0.25f;
    }();
    int K_ver = K;
    if (!fixed_k && conf_thresh > 0.0f && K > 1) {
        float cum_p = 1.0f;
        int keep = 1;
        for (int i = 0; i < K; ++i) {
            cum_p *= confs[i];
            if (i >= 1 && (confs[i] < conf_thresh || cum_p < conf_thresh * 0.5f)) break;
            keep = i + 1;
        }
        K_ver = keep;
    }
    const int M_ver = K_ver + 1;
    if (out_n_drafted != nullptr) *out_n_drafted = K_ver;
    if (on_drafts) on_drafts(drafts, K_ver);

    int32_t verify_ids[Impl::kVerifyMax] = {};
    verify_ids[0] = (int32_t) anchor_token;
    for (int i = 0; i < K_ver; ++i) verify_ids[i + 1] = drafts[i];

    int32_t target_argmax[Impl::kVerifyMax] = {};
    impl_->forward_verify(verify_ids, M_ver, target_argmax);
    const auto t2 = Clock::now();

    int m_match = 0;
    if (sample_row != nullptr) {
        // Lossless sampled verification: draw row r from softcapped `d_verify_logits[r]`, accept while matching draft.
        out_tokens.reserve((size_t) M_ver);
        for (int r = 0; r < K_ver; ++r) {
            const int32_t tk = (int32_t) (*sample_row)(r);
            out_tokens.push_back((int) tk);
            if (tk != drafts[r]) {
                break;
            }
            ++m_match;
        }
        if (m_match == K_ver) {
            const int32_t bonus = (int32_t) (*sample_row)(K_ver);
            out_tokens.push_back((int) bonus);
        }
    } else {
        // Greedy exact verification: accept consecutive matching drafts + 1 bonus token from target!
        while (m_match < K_ver && drafts[m_match] == target_argmax[m_match]) ++m_match;
        out_tokens.resize((size_t) (m_match + 1));
        for (int i = 0; i < m_match + 1; ++i) out_tokens[(size_t) i] = (int) target_argmax[i];
    }
    const int a = m_match + 1;  // 1 <= a <= M_ver
    if (std::getenv("SLENDER_INK2_DSPARK_DEBUG") != nullptr && impl_->spec_steps < 6) {
        std::fprintf(stderr, "DSPARK_DBG step=%llu pos=%d anchor=%d match=%d/%d | draft=[",
                     (unsigned long long) impl_->spec_steps, pos0, anchor_token, m_match, K_ver);
        for (int i = 0; i < K_ver; ++i) std::fprintf(stderr, "%d%s", drafts[i], i + 1 < K_ver ? "," : "");
        std::fprintf(stderr, "] target=[");
        for (int i = 0; i < a; ++i) std::fprintf(stderr, "%d%s", out_tokens[(size_t) i], i + 1 < a ? "," : "");
        std::fprintf(stderr, "]\n");
    }

    // Queue 3 Task 3.2 + 3.6: launch DSpark context commit concurrently on `dspark_commit_stream` (read_back in
    // `forward_verify` already synchronized `stream`, so `d_taps[0..3]` are ready on device), while `verify_hist_commit`,
    // `verify_commit_expert_hits`, and `expert_cache.on_committed_tokens` run in parallel on `impl_->stream`!
    const float* tp[4] = {impl_->d_taps[0], impl_->d_taps[1], impl_->d_taps[2], impl_->d_taps[3]};
    impl_->dspark.commit_context(tp, pos0, a, impl_->dspark_commit_stream);
    CK(cudaEventRecord(impl_->dspark_commit_ev, impl_->dspark_commit_stream));
    impl_->dspark_commit_pending = true;
    verify_hist_commit(impl_->d_vhist_slots, NLOG, impl_->d_vhist_xk, impl_->d_vhist_xv,
                       impl_->d_vhist_wo, impl_->d_vhist_moe, Impl::kVerifyMax, a, impl_->stream);
    if (!impl_->cpu_covers_all_pinned() && impl_->d_vhist_jobs != nullptr && impl_->d_slot_managed_idx != nullptr &&
        impl_->expert_cache.hits_ptrs_dev() != nullptr) {
        verify_commit_expert_hits(impl_->d_vhist_jobs, impl_->d_slot_managed_idx,
                                  impl_->expert_cache.hits_ptrs_dev(), NLOG, Impl::kVerifyMax, TOPK, a, impl_->stream);
    }
    impl_->pos += a;
    if (!impl_->cpu_covers_all_pinned()) impl_->expert_cache.on_committed_tokens(a, impl_->stream);
    const auto t3 = Clock::now();

    ++impl_->spec_steps;
    impl_->spec_drafted += (uint64_t) K_ver;
    impl_->spec_accepted += (uint64_t) a;
    impl_->spec_ema_match = 0.75f * impl_->spec_ema_match + 0.25f * (float) m_match;
    impl_->spec_draft_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    impl_->spec_verify_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
    impl_->spec_commit_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
    return true;
}

/// M2: the step ledger, printed when the run ends and SLENDER_INK2_PROFILE=1 was set.  One line a category with the mean
/// milliseconds a step, the share, and - for the exactness the plan asks for - the counted kernel launches and stream
/// drains a step, plus the host gap (the wall step time the events do not cover: launch cost, the driver, and the host
/// between two kernels).
static void print_step_ledger() {
    const Prof& p = g_prof;
    if (!p.on || p.steps == 0) return;
    const double n = (double) p.steps;
    std::fprintf(stderr,
                 "ink2gpu PROFILE: %llu steps, wall %.3f ms/step (CUDA events, %.3f ms of it in the zones)\n",
                 (unsigned long long) p.steps, p.wall / n, [&] {
                     double s = 0;
                     for (int c = 0; c < PC_COUNT; ++c) s += p.acc[c];
                     return s / n;
                 }());
    std::fprintf(stderr, "ink2gpu PROFILE: %-14s %10s %8s\n", "category", "ms/step", "share");
    double zoned = 0;
    for (int c = 0; c < PC_COUNT; ++c) zoned += p.acc[c];
    for (int c = 0; c < PC_COUNT; ++c) {
        const double ms = p.acc[c] / n;
        std::fprintf(stderr, "ink2gpu PROFILE: %-14s %10.3f %7.1f%%\n", prof_name(c), ms, zoned > 1e-9 ? 100.0 * p.acc[c] / zoned : 0.0);
    }
    const double wall = p.wall / n;
    const double gap = wall - zoned / n;
    std::fprintf(stderr, "ink2gpu PROFILE: %-14s %10.3f %7.1f%%\n", "host_gap", gap, wall > 1e-9 ? 100.0 * gap / wall : 0.0);
    std::fprintf(stderr, "ink2gpu PROFILE: launches/step %llu, stream drains/step %llu, zones/step %.1f%s\n",
                 (unsigned long long) (p.launches / p.steps), (unsigned long long) (p.drains / p.steps),
                 (double) p.zones_total / n, p.truncated ? " (a step overran the zone pool; that step's tail is in host_gap)" : "");
    if (p.prefill_chunks)
        std::fprintf(stderr, "ink2gpu PROFILE: %llu prefill chunks were run and not timed (a chunk is not a decode step)\n",
                     (unsigned long long) p.prefill_chunks);
}

int64_t GpuModel::position() const { return impl_->pos; }

void GpuModel::reset() { impl_->reset_state(); }

void GpuModel::print_profile() const {
    print_step_ledger();
    impl_->print_graph_stats();
    impl_->print_spec_stats();
    impl_->expert_cache.print_stats(impl_->res, impl_->stream);
}
void GpuModel::vram(size_t& dense, size_t& experts, size_t& state, size_t& staging) const {
    dense = impl_->dense_bytes;
    experts = impl_->res.vram_experts();
    state = impl_->state_bytes;
    staging = impl_->res.staging_bytes();
}

void GpuModel::residency(std::string& note) const { note = impl_->res.note(); }

void GpuModel::sparse_vram(size_t& host_pinned, size_t& vram) const {
    host_pinned = (size_t) impl_->sparse_kv_host;
    vram = (size_t) impl_->sparse_kv_vram;
}

void GpuModel::sparse_note(std::string& note) const {
    note.clear();
    if (!impl_->store) return;
    char buf[512];
    const auto& c = impl_->store->cfg();
    char topk[32];
    if (impl_->sparse.sparse_topk > 0) std::snprintf(topk, sizeof(topk), "%d", impl_->sparse.sparse_topk);
    else std::snprintf(topk, sizeof(topk), "all");
    std::snprintf(buf, sizeof(buf),
                  "paged-sparse KV: %d full-attention layers, page %d, %d pages a layer, K %s / V %s, sink %d + tail %d "
                  "tokens, hot %d slots, top-K %s pages, prefill sparse above %lld tokens, pinned host %.2f GiB, store "
                  "VRAM %.1f MiB",
                  c.n_full_layers, c.page_size, impl_->store->pages_per_layer(), slender::memory::kv_fmt_name(c.kv_fmt_k),
                  slender::memory::kv_fmt_name(c.kv_fmt_v), c.sink_tokens, c.local_tail_tokens, impl_->store->hot_slots(),
                  topk, (long long) impl_->sparse.prefill_threshold, (double) impl_->sparse_kv_host / 1073741824.0,
                  (double) impl_->sparse_kv_vram / 1048576.0);
    note = buf;
}

size_t GpuModel::pinned_experts() const { return impl_->res.pinned_experts(); }

}  // namespace slender::ink2gpu
