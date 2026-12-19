// src/core/mtp.cpp - see include/slender/core/mtp.hpp.
#include "slender/core/mtp.hpp"
#include "slender/core/sm120_series.hpp"
#include "slender/artifact/gguf_reader.hpp"
#include "slender/core/pin_budget.hpp"
#include "slender/kernels/qsa_prompt_attn.hpp"
#include "slender/core/coupled_draft.hpp"
#include "slender/core/spec_prob.hpp"
#include "slender/core/on_device.hpp"
#include "slender/core/p2p.hpp"
#include "slender/core/progress.hpp"

#include "slender/core/native_head.hpp"
#include "slender/core/peer_experts.hpp"
#include "slender/platform/memory.hpp"
#include "slender/kernels/bf16_gemv.hpp"
#include "slender/kernels/cpu/expert.hpp"
#include "slender/kernels/elementwise.hpp"
#include "slender/kernels/fused_gr.hpp"
#include "slender/kernels/gr.hpp"
#include "slender/kernels/kv_q4.hpp"
#include "slender/kernels/kv_nvfp4.hpp"
#include "slender/kernels/kv_q8.hpp"
#include "slender/kernels/native_moe.hpp"
#include "slender/kernels/native_mmvq.hpp"
#include "slender/kernels/q80_bitplane_head.hpp"
#include "slender/kernels/native_qsa.hpp"
#include "slender/kernels/native_rope.hpp"
#include "slender/kernels/native_router.hpp"
#include "slender/kernels/qsa.hpp"
#include "slender/kernels/qsa_decode_attn.hpp"
#include "slender/kernels/quantize_act.hpp"
#include "slender/kernels/rope.hpp"
#include "slender/kernels/router_top10.hpp"
#include "slender/kernels/s2_expert_grouped.hpp"
#include "slender/kernels/iq_kernels.hpp"
#include "slender/kernels/sampler.hpp"
#include "slender/kernels/shared_expert.hpp"
#include "slender/kernels/verify_kernels.hpp"
#include "slender/kernels/ngram.hpp"
#include "slender/kernels/gfx_arch.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <vector>
#include "slender/platform/cpu_relax.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#else
#include <unistd.h>
#endif

#ifdef SLENDER_NATIVE_EXPERTS
#include "ggml.h"   // --mtp-q4: the head rows' and projections' formats, dequantized and requantized at load
#endif

#if defined(SLENDER_GPU_METAL)
// The Metal backend's MTP drafter (metal/src/engine/window.cpp, beside the decode window it reads): load, prefill and
// draft hand over to it; bind has nothing to bind there.
namespace slender::metal_engine {
bool mtp_load(const std::string& rt_dir, int max_t, std::string& err);
void mtp_bind_state(slender::core::QsaState& st);
bool mtp_prefill(const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err);
bool mtp_draft(int T, const int32_t* tokens, int64_t p, int a, int max_steps, int32_t* drafts, float* probs, float min_p,
               int* n_drafts, std::string& err);
}  // namespace slender::metal_engine
#endif

namespace slender::core {
namespace {

constexpr float EPS = 1e-6f;

// #783 PR-i: SLENDER_MTP_CATCHUP_ALL=1 catches the drafter's K/V up for the whole verified window, rejected rows included
bool mtp_catchup_all() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_MTP_CATCHUP_ALL");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}
// SLENDER_MTP_CHAIN_GRAPH (default 1): fuse catch-up + steps 0..max_steps-1 into a single CUDA graph launch for
// greedy unforced MTP chains of 2..6 drafts, eliminating per-step WDDM launch + host-sync roundtrips.
// Set =0 to revert to per-step launches (round_exec_ + step_exec_[j]) for clean A/B comparison.
bool mtp_chain_graph_on() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_MTP_CHAIN_GRAPH");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}
// SLENDER_MTP_ZERO_SYNC (default 1): skip the critical-path cudaStreamSynchronize(cs_) at the end of draft() once
// wait_step(n-1) observes the final draft token via PCIe posted write, syncing cs_ lazily before the next launch
// or idle()/kv_state()/experts_lend(). Set =0 for immediate sync A/B comparison.
bool mtp_zero_sync_on() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_MTP_ZERO_SYNC");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
}
// SLENDER_MTP_HC_Q8 (default 1 on CUDA/HIP): keep MTP's 3 hyper-connection down/up projections in Q8_0 so
// fused_gr_read_multi runs gr_down_q8_v2 / gr_up_q8_v2 (~47% less HC weight traffic per draft step).
// attn_hyper_connection retains its BF16 copy for Prefill::draft_kv; mlp_hyper_connection and hyper_connection_mixer
// live as Q8_0 only. Set =0 to keep BF16 HC weights.
bool mtp_hc_q8_on() {
#if defined(SLENDER_GPU_METAL)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_MTP_HC_Q8");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
#endif
}
// SLENDER_MTP_SCREEN_HEAD (default 1 on CUDA sm_70+): use the 2-bit mapped Q8_0 proxy screener for MTP's pruned
// draft head (2.5 bits/weight proxy + exact Q8_0 Stage-2 rescore directly from the main head, including 4+2+2
// in-place bit-plane layout), cutting head traffic and VRAM while keeping Dynamic OOV vocab active even under
// --mtp-q4 all. Set =0 to fall back to a gathered Q4_0/Q8_0 dhead_ copy.
bool mtp_screen_head_on(int dev) {
#if defined(SLENDER_GPU_METAL)
    (void) dev;
    return false;
#else
    const char* env = std::getenv("SLENDER_MTP_SCREEN_HEAD");
    if (env != nullptr && env[0] != '\0') return std::atoi(env) != 0;
#if defined(SLENDER_USE_HIP) || defined(SLENDER_HIP_GFX906)
    (void) dev;
    return false;
#else
    int cc_major = 0, cc_minor = 0;
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    if (cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return slender::cc_major_of(cc_major) * 10 + slender::cc_minor_of(cc_minor) >= 70;
#endif
#endif
}
int mtp_screen_k() {
    static const int k = [] {
        const char* v = std::getenv("SLENDER_MTP_SCREEN_K");
        if (v != nullptr && v[0] != '\0') return (std::max)(32, (std::min)(512, std::atoi(v)));
        return 256;
    }();
    return k;
}
// SLENDER_MTP_COND_GRAPH (default 1 on CUDA >= 12.4): wrap steps 1..steps-1 in nested cudaGraphNodeTypeConditional
// (If) nodes inside chain_exec_ so early-stopped rounds skip unexecuted draft steps on the GPU. Set =0 for fallback.
bool mtp_cond_graph_on() {
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_MTP_COND_GRAPH");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
#else
    return false;
#endif
}
// SLENDER_MTP_SHARED_MULTI (default 1): use shared_expert_multi (fuses SwiGLU+Q8_1 and reuses pre-quantized Q8_1
// input) instead of legacy 7-launch shared_expert. Set =0 to revert to legacy shared_expert for A/B testing.
bool mtp_shared_multi_on() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_MTP_SHARED_MULTI");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
}
// SLENDER_FUSE_ROUTER_PLAN (default 1 on CUDA, matching verify.cpp): fuse top-K router + all-resident grouped plan
// into one 1-CTA launch (native_router_topk_plan, 0-ULP exact). Set =0 to fall back to router + moe_group_resident.
bool mtp_fuse_router_plan_on() {
#if defined(SLENDER_USE_HIP) || defined(SLENDER_HIP_GFX906) || defined(SLENDER_GPU_METAL)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_FUSE_ROUTER_PLAN");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
#endif
}
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
bool mtp_device_is_sm89_or_sm120() {
    static int per_dev[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) (void) cudaGetLastError();
        const int cc = ok ? 10 * slender::cc_major_of(maj) + slender::cc_minor_of(mnr) : 0;
        const char* nv_off = std::getenv("SLENDER_NV_DEFAULTS");
        const char* sm70_off = std::getenv("SLENDER_SM70_PERF");
        const char* sm89_off = std::getenv("SLENDER_SM89_PERF");
        const bool allow_nv = !(nv_off != nullptr && nv_off[0] == '0');
        const bool allow_70 = allow_nv && !(sm70_off != nullptr && sm70_off[0] == '0');
        const bool allow_89 = allow_nv && !(sm89_off != nullptr && sm89_off[0] == '0');
        const bool is_70 = cc == 70 && allow_70;
        const bool is_89 = cc == 89 && allow_89;
        const bool is_120 = allow_nv && slender::sm120_default(maj, mnr);
        per_dev[dev] = (is_70 || is_89 || is_120) ? 2 : 1;
    }
    return per_dev[dev] == 2;
}
#endif
// SLENDER_FUSE_HEAD_GR (default on sm_89/sm_120 CUDA, matching verify.cpp): fold the MLP gr_write into the final
// hyper-connection mixer read (eliminates gr_write_multi + 40 KB R_ round-trip per step). Set =0 to disable.
bool mtp_fuse_head_gr_on() {
    static const int env = [] {
        const char* v = std::getenv("SLENDER_FUSE_HEAD_GR");
        return v != nullptr && v[0] != '\0' ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0;
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
    return mtp_device_is_sm89_or_sm120();
#else
    return false;
#endif
}
int64_t mtp_plan_words(int64_t capx) {
    const int64_t ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    return ptr_off + 5 * capx + 16;
}
void mtp_plan_unpack(int32_t* plan, int64_t capx, unsigned long long*& ptr, int32_t*& start, int32_t*& counts,
                     int32_t*& dst, int32_t*& tok) {
    counts = plan;
    start = plan + 4;
    dst = start + capx + 1;
    tok = dst + capx;
    const int64_t ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    ptr = reinterpret_cast<unsigned long long*>(plan + ptr_off);
}
// SLENDER_MTP_Q8_SM60=1 (opt-in, with SLENDER_Q8_SM60=1): the drafter's own Q8_0 matrices (the draft head's subset,
// the projections) run on the Pascal GEMV too (the drafts differ in rounding only: the Pascal kernel sums in another
// order; the replies do not depend on the drafts)
bool mtp_q8_sm60() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_MTP_Q8_SM60");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}
constexpr int GGML_Q8_0 = 8;
constexpr int GGML_Q4_0 = 2;
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

#if SLENDER_HAS_CUDA_P2P
int ptr_device(const void* ptr, int fallback_dev) {
    if (ptr == nullptr) return fallback_dev;
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, ptr) == cudaSuccess) {
        if (attr.type == cudaMemoryTypeDevice) return attr.device;
    } else {
        (void) cudaGetLastError();
    }
    return fallback_dev;
}
#endif

cudaError_t copy_peer_or_d2d_async(void* dst, int dst_dev, const void* src, size_t bytes, cudaStream_t cs) {
#if SLENDER_HAS_CUDA_P2P
    const int src_dev = ptr_device(src, dst_dev);
    if (src_dev != dst_dev && p2p_verified(src_dev, dst_dev))
        return cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, bytes, cs);
#else
    (void) dst_dev;
#endif
    return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, cs);
}

struct Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    template <typename T> T* take(uint64_t n) {
        T* p = base ? (T*) (base + used) : nullptr;
        used += (n * sizeof(T) + 255) & ~255ull;
        return p;
    }
};

bool mapped(size_t bytes, void** h, void** d) {
    if (slender::core::host_alloc_guarded(h, bytes, cudaHostAllocMapped | (peer_portable() ? cudaHostAllocPortable : 0)) != cudaSuccess) return false;
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

slender::kernels::QsaShapes shapes_of(const ModelGeometry& g) { return qsa_shapes(g); }

// 64-bit seek/tell on a `FILE*`: `fseek`/`ftell` take a 32-bit `long` on Windows and would wrap past 2 GiB.
#if defined(_WIN32)
#define SLENDER_FILE_SEEK64(f, o, w) _fseeki64((f), (long long) (o), (w))
#define SLENDER_FILE_TELL64(f) _ftelli64(f)
#else
#define SLENDER_FILE_SEEK64(f, o, w) fseeko((f), (off_t) (o), (w))
#define SLENDER_FILE_TELL64(f) ftello(f)
#endif

bool read_file(const std::string& path, std::vector<uint8_t>& out) {
    // Loader fix (0.1.15+loaderfix.2): `ifstream::read` reaches the disk as 4095-byte reads on MSVC - the same
    // split `load_experts_ranges` had - so the drafter's 111 MiB dense blob paid 4 KiB per operation on a cold
    // start.  `fread` passes a request bigger than the stream buffer straight to `ReadFile()`.
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    // A `FILE*` has no destructor and the short-read path below returns early: the guard closes on every path.
    struct Closer {
        FILE* f;
        ~Closer() { if (f != nullptr) std::fclose(f); }
    } closer{f};
    if (SLENDER_FILE_SEEK64(f, 0, SEEK_END) != 0) return false;
    const long long n = (long long) SLENDER_FILE_TELL64(f);
    if (n < 0 || SLENDER_FILE_SEEK64(f, 0, SEEK_SET) != 0) return false;
#if !defined(_WIN32)
    slender::platform::advise_willneed(fileno(f), 0, (uint64_t) n);
#endif
    out.resize((size_t) n);
    return n == 0 || std::fread(out.data(), 1, (size_t) n, f) == (size_t) n;
}

bool is_gguf_path(const std::string& path) {
    if (path.size() < 5) return false;
    const char* ext = path.c_str() + path.size() - 5;
    return ext[0] == '.' &&
           std::tolower((unsigned char) ext[1]) == 'g' &&
           std::tolower((unsigned char) ext[2]) == 'g' &&
           std::tolower((unsigned char) ext[3]) == 'u' &&
           std::tolower((unsigned char) ext[4]) == 'f';
}

uint16_t f32_to_bf16_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t) ((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t) ((u + 0x7FFFu + lsb) >> 16);
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f = 0.f;
    std::memcpy(&f, &u, 4);
    return f;
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t) (h & 0x8000u)) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            u = sign | ((uint32_t) (e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_f16_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp = (u >> 23) & 0xFFu;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp == 0xFFu) return (uint16_t) (sign | 0x7C00u | (mant ? 0x0200u : 0u));
    const int32_t e = (int32_t) exp - 127 + 15;
    if (e >= 31) return (uint16_t) (sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t) sign;
        mant |= 0x800000u;
        const int shift = 14 - e;
        const uint32_t r = (mant >> shift) + (((mant >> (shift - 1)) & 1u) &&
                           (((mant & ((1u << (shift - 1)) - 1u)) != 0u) || ((mant >> shift) & 1u)));
        return (uint16_t) (sign | r);
    }
    const uint32_t round_bit = (mant >> 12) & 1u;
    const uint32_t sticky = (mant & 0xFFFu) != 0u;
    uint32_t h = (uint32_t) (e << 10) | (mant >> 13);
    if (round_bit && (sticky || (h & 1u))) ++h;
    return (uint16_t) (sign | h);
}

void quantize_q8_0_rows(const float* src, int64_t rows, int64_t cols, std::vector<uint8_t>& out) {
    const int64_t nb = rows * (cols / 32);
    out.resize((size_t) nb * 34);
    for (int64_t b = 0; b < nb; ++b) {
        const float* x = src + b * 32;
        float amax = 0.f;
        for (int i = 0; i < 32; ++i) {
            const float a = std::fabs(x[i]);
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        const float inv = d > 0.f ? 1.0f / d : 0.f;
        uint8_t* dst = out.data() + (size_t) b * 34;
        const uint16_t dh = f32_to_f16_bits(d);
        std::memcpy(dst, &dh, 2);
        for (int i = 0; i < 32; ++i) {
            const float v = x[i] * inv;
            const int q = (int) (v >= 0.f ? std::floor(v + 0.5f) : -std::floor(-v + 0.5f));
            dst[2 + i] = (uint8_t) (int8_t) std::max(-127, std::min(127, q));
        }
    }
}

bool dequant_gguf_to_f32(const slender::TensorInfo& t, const uint8_t* raw, int64_t n_elems, std::vector<float>& out,
                         std::string& err) {
    out.resize((size_t) n_elems);
    if (t.type == 0) {   // F32
        std::memcpy(out.data(), raw, (size_t) n_elems * 4);
        return true;
    }
    if (t.type == 30) {  // BF16
        for (int64_t i = 0; i < n_elems; ++i) {
            uint16_t b = 0;
            std::memcpy(&b, raw + (size_t) i * 2, 2);
            out[(size_t) i] = bf16_to_f32(b);
        }
        return true;
    }
    if (t.type == 1) {   // F16
        for (int64_t i = 0; i < n_elems; ++i) {
            uint16_t h = 0;
            std::memcpy(&h, raw + (size_t) i * 2, 2);
            out[(size_t) i] = f16_to_f32(h);
        }
        return true;
    }
    if (t.type == 2) {   // Q4_0
        if (n_elems % 32 != 0) {
            err = "mtp gguf: Q4_0 element count not a multiple of 32 for " + t.name;
            return false;
        }
        const int64_t nb = n_elems / 32;
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* src = raw + (size_t) b * 18;
            uint16_t dh = 0;
            std::memcpy(&dh, src, 2);
            const float d = f16_to_f32(dh);
            for (int i = 0; i < 16; ++i) {
                const uint8_t byte = src[2 + i];
                out[(size_t) (b * 32 + i)] = (float) ((int) (byte & 0x0Fu) - 8) * d;
                out[(size_t) (b * 32 + 16 + i)] = (float) ((int) (byte >> 4) - 8) * d;
            }
        }
        return true;
    }
    if (t.type == 8) {   // Q8_0
        if (n_elems % 32 != 0) {
            err = "mtp gguf: Q8_0 element count not a multiple of 32 for " + t.name;
            return false;
        }
        const int64_t nb = n_elems / 32;
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* src = raw + (size_t) b * 34;
            uint16_t dh = 0;
            std::memcpy(&dh, src, 2);
            const float d = f16_to_f32(dh);
            for (int i = 0; i < 32; ++i) out[(size_t) (b * 32 + i)] = (float) (int8_t) src[2 + i] * d;
        }
        return true;
    }
#ifdef SLENDER_NATIVE_EXPERTS
    if (const auto* tt = ggml_get_type_traits((ggml_type) t.type); tt != nullptr && tt->to_float != nullptr) {
        tt->to_float(raw, out.data(), n_elems);
        return true;
    }
#endif
    err = "mtp gguf: unsupported source tensor type " + std::string(t.type_name()) + " for " + t.name;
    return false;
}

std::string detect_mtp_block_prefix(const slender::GgufModel& gm) {
    auto find_suffix = [&](const char* wanted) -> std::string {
        for (size_t s = 0; s < gm.size(); ++s) {
            for (const auto& t : gm.shard(s).tensors()) {
                if (t.name.rfind("blk.", 0) != 0) continue;
                const size_t dot = t.name.find('.', 4);
                if (dot == std::string::npos || dot == 4) continue;
                bool digits = true;
                for (size_t i = 4; i < dot; ++i) {
                    if (!std::isdigit((unsigned char) t.name[i])) { digits = false; break; }
                }
                if (!digits) continue;
                if (t.name.compare(dot + 1, std::string::npos, wanted) == 0)
                    return t.name.substr(0, dot + 1);
            }
        }
        return {};
    };
    std::string p = find_suffix("nextn.eh_proj.weight");
    if (!p.empty()) return p;
    return find_suffix("nextn.enorm.weight");
}

bool is_unused_dense_tensor(const std::string& name) {
    // Dense attention over every cell: the draft layer never reads any indexer tensor.
    return name.rfind("self_attn.indexer.", 0) == 0;
}

bool is_draft_kv_q8_tensor(const std::string& name) {
    // Prefill::draft_kv (E-9 batched prompt K/V) reads these four projections in Q8_0 (MMQ).
    return name == "fc_embedding.weight" ||
           name == "fc_hidden.weight" ||
           name == "self_attn.k_proj.weight" ||
           name == "self_attn.v_proj.weight";
}

bool is_attn_hc_weight_tensor(const std::string& name) {
    return name == "attn_hyper_connection.input_mix_weight_down.weight" ||
           name == "attn_hyper_connection.input_mix_weight_up.weight";
}

bool is_hc_weight_tensor(const std::string& name) {
    return is_attn_hc_weight_tensor(name) ||
           name == "mlp_hyper_connection.input_mix_weight_down.weight" ||
           name == "mlp_hyper_connection.input_mix_weight_up.weight" ||
           name == "hyper_connection_mixer.input_mix_weight_down.weight" ||
           name == "hyper_connection_mixer.input_mix_weight_up.weight";
}

// Compute conservative per-step and cumulative-product probability lower bounds for GPU conditional chain graphs
// (SLENDER_MTP_COND_GRAPH=1) when `chain_rule_` (SLENDER_SPEC_COST=1 / DraftPolicy::keep_draft) is installed.
// Calling `rule(0, ...)` resets ChainState without mutating DraftPolicy; the real `rule(0, p0)` after wait_step(0)
// overwrites ChainState and chain_rows with the true step-0 outcome.
void compute_chain_rule_thresholds(const std::function<bool(int, float)>& rule, int max_steps,
                                   float* step_thr, float* cum_thr) {
    static constexpr float kGrid[] = {0.0f, 0.25f, 0.499f, 0.699f, 0.799f, 0.899f, 0.949f, 0.979f, 0.994f, 1.0f};
    constexpr int kGridN = (int) (sizeof(kGrid) / sizeof(kGrid[0]));
    const int n_dec = (std::min)(max_steps - 1, 6);
    for (int j = 0; j < 6; ++j) {
        step_thr[j] = 0.0f;
        cum_thr[j] = 0.0f;
    }
    if (n_dec <= 0) return;

    auto find_step0 = [&]() -> float {
        if (rule(0, 0.0f)) return 0.0f;
        int first_pass = -1;
        for (int k = 1; k < kGridN; ++k) {
            if (rule(0, kGrid[k])) { first_pass = k; break; }
        }
        if (first_pass < 0) return 2.0f;
        float lo = kGrid[first_pass - 1], hi = kGrid[first_pass];
        for (int it = 0; it < 6; ++it) {
            const float mid = 0.5f * (lo + hi);
            if (rule(0, mid)) hi = mid;
            else lo = mid;
        }
        return (std::max)(0.0f, lo - 1e-3f);
    };
    step_thr[0] = find_step0();
    cum_thr[0] = step_thr[0];
    if (step_thr[0] > 1.0f) {
        for (int j = 1; j < n_dec; ++j) { step_thr[j] = 2.0f; cum_thr[j] = 2.0f; }
        return;
    }

    for (int j = 1; j < n_dec; ++j) {
        float min_p = 2.0f;
        float min_c = 2.0f;
        for (int pat = 0; pat < 7; ++pat) {
            float pref[6] = {};
            float prod = 1.0f;
            bool pref_ok = true;
            for (int i = 0; i < j; ++i) {
                const float lo_i = (std::min)(1.0f, step_thr[i] + 0.002f);
                float pi = lo_i;
                if (pat == 0) pi = lo_i;
                else if (pat == 1) pi = 0.75f * lo_i + 0.25f * 1.0f;
                else if (pat == 2) pi = 0.50f * lo_i + 0.50f * 1.0f;
                else if (pat == 3) pi = 0.25f * lo_i + 0.75f * 1.0f;
                else if (pat == 4) pi = 1.0f;
                else if (pat == 5) pi = (i == 0) ? lo_i : 1.0f;
                else pi = (i + 1 == j) ? lo_i : 1.0f;
                pref[i] = pi;
                prod *= pi;
                if (!rule(i, pi)) { pref_ok = false; break; }
            }
            if (!pref_ok) continue;
            auto replay_and_test = [&](float pj) -> bool {
                for (int i = 0; i < j; ++i) (void) rule(i, pref[i]);
                return rule(j, pj);
            };
            if (rule(j, 0.0f)) {
                min_p = 0.0f;
                min_c = 0.0f;
                break;
            }
            int first_pass = -1;
            for (int k = 1; k < kGridN; ++k) {
                if (replay_and_test(kGrid[k])) { first_pass = k; break; }
            }
            if (first_pass < 0) continue;
            float lo = kGrid[first_pass - 1], hi = kGrid[first_pass];
            for (int it = 0; it < 4; ++it) {
                const float mid = 0.5f * (lo + hi);
                if (replay_and_test(mid)) hi = mid;
                else lo = mid;
            }
            if (lo < min_p) min_p = lo;
            if (prod * lo < min_c) min_c = prod * lo;
        }
        if (min_p > 1.0f) {
            step_thr[j] = 2.0f;
            cum_thr[j] = 2.0f;
            for (int k = j + 1; k < n_dec; ++k) { step_thr[k] = 2.0f; cum_thr[k] = 2.0f; }
            break;
        }
        step_thr[j] = (std::max)(0.0f, min_p - 0.01f);
        cum_thr[j] = (std::max)(0.0f, min_c - 0.01f);
    }
}

constexpr const char* kRequiredQ8[] = {
    "fc_embedding.weight", "fc_hidden.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
    "self_attn.v_proj.weight", "self_attn.o_proj.weight", "mlp.shared_expert.gate_proj.weight",
    "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.down_proj.weight"};

// Interleaved q8_1 scratch appended inside xq_ (256-byte aligned, depends only on model geometry so shared slot
// drafters compute the exact same offset without changing MtpDrafter's header layout).
size_t mtp_xq_il_offset(const ModelGeometry& g) {
    const uint64_t N = (uint64_t) g.n_embd, NH = (uint64_t) g.n_head, HD = (uint64_t) g.head_dim;
    const uint64_t sh_ff = (uint64_t) (g.n_ff_shexp > 0 ? g.n_ff_shexp : g.n_ff);
    const size_t xq_front = slender::kernels::native_q8_1_bytes((int) N, (int) slender::kernels::kVerifyNarrowT);
    const size_t xq_rest = slender::kernels::native_q8_1_bytes((int) std::max<uint64_t>(NH * HD, sh_ff), 1);
    return (std::max(xq_front, xq_rest) + 255) & ~size_t(255);
}

bool mtp_mmvq_il_on() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_MMVQ_IL");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

// Padded (512, 10) staging buffer for native_route_resident on smaller MoE shapes such as Qwen4 (256 experts, top-8):
// native_route_resident's kernel is fixed at 512 x 10, so slots [n_expert, n_expert + (10 - K)) carry sentinel logits
// (-1e30f -> expf(-1e30f - m) == 0 exact, no NaN/Inf) and resident dummy ids [K..9], while [n_expert + (10 - K), 512)
// are marked non-resident (-1).  All D2D copies are async on cs_ and CUDA-graph-capturable; Flash-Next (512, 10) never
// allocates or touches this path.
struct RrPadBuf {
    uint8_t* base = nullptr;
    float* logits = nullptr;
    int32_t* res = nullptr;
    int32_t* ids = nullptr;
    float* w = nullptr;
};
std::mutex& rr_pad_mu() {
    static std::mutex m;
    return m;
}
std::unordered_map<const MtpDrafter*, RrPadBuf>& rr_pad_map() {
    static std::unordered_map<const MtpDrafter*, RrPadBuf> m;
    return m;
}
void rr_pad_free(const MtpDrafter* self) {
    RrPadBuf b;
    {
        std::lock_guard<std::mutex> lk(rr_pad_mu());
        auto& m = rr_pad_map();
        const auto it = m.find(self);
        if (it == m.end()) return;
        b = it->second;
        m.erase(it);
    }
    if (b.base) cudaFree(b.base);
}
bool rr_pad_init(const MtpDrafter* self, int n_expert, int k) {
    rr_pad_free(self);
    constexpr size_t kLogitsOff = 0;
    constexpr size_t kResOff = 512 * sizeof(float);            // 2048
    constexpr size_t kIdsOff = kResOff + 512 * sizeof(int32_t); // 4096
    constexpr size_t kWOff = kIdsOff + 64;                      // 4160
    constexpr size_t kTotal = kWOff + 64;                       // 4224
    uint8_t* dev = nullptr;
    if (cudaMalloc((void**) &dev, kTotal) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    std::vector<uint8_t> host(kTotal, 0);
    auto* hl = reinterpret_cast<float*>(host.data() + kLogitsOff);
    auto* hr = reinterpret_cast<int32_t*>(host.data() + kResOff);
    auto* hi = reinterpret_cast<int32_t*>(host.data() + kIdsOff);
    for (int i = 0; i < 512; ++i) { hl[i] = -1e30f; hr[i] = -1; }
    for (int j = 0; j < 10 - k; ++j) {
        hr[n_expert + j] = 0;         // resident dummy so route_resident_k never swaps or picks it
        hi[k + j] = n_expert + j;
    }
    if (cudaMemcpy(dev, host.data(), kTotal, cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        cudaFree(dev);
        return false;
    }
    RrPadBuf b{dev, reinterpret_cast<float*>(dev + kLogitsOff), reinterpret_cast<int32_t*>(dev + kResOff),
               reinterpret_cast<int32_t*>(dev + kIdsOff), reinterpret_cast<float*>(dev + kWOff)};
    std::lock_guard<std::mutex> lk(rr_pad_mu());
    rr_pad_map()[self] = b;
    return true;
}
RrPadBuf rr_pad_get(const MtpDrafter* self) {
    std::lock_guard<std::mutex> lk(rr_pad_mu());
    const auto& m = rr_pad_map();
    const auto it = m.find(self);
    return it == m.end() ? RrPadBuf{} : it->second;
}

}  // namespace

MtpDrafter::~MtpDrafter() {
    if (cs_) cudaStreamSynchronize(cs_);
    cs_busy_ = false;
    free_batch_arena();
    rr_pad_free(this);
    for (auto& e : prefill_exec_) if (e) cudaGraphExecDestroy(e);
    for (auto& e : prefill_dev_exec_) if (e) cudaGraphExecDestroy(e);
    if (pf_dev_) cudaFree(pf_dev_);
    if (owns_weights_ && dense4_) cudaFree(dense4_);
    for (auto& e : round_exec_) if (e) cudaGraphExecDestroy(e);
    for (auto& e : step_exec_) if (e) cudaGraphExecDestroy(e);
    for (auto& row : chain_exec_)
        for (auto& e : row) if (e) cudaGraphExecDestroy(e);
    for (auto& row : chain_exec_noprob_)
        for (auto& e : row) if (e) cudaGraphExecDestroy(e);
    for (auto& e : round_exec_c_) if (e) cudaGraphExecDestroy(e);
    for (auto& e : step_exec_c_) if (e) cudaGraphExecDestroy(e);
    if (cparams_) cudaFree(cparams_);
    if (cring_) cudaFree(cring_);
    if (owns_dinv_ && dinv_) cudaFree(dinv_);
    if (cscratch_) cudaFree(cscratch_);
    if (h_cparams_) cudaFreeHost(h_cparams_);
    if (h_chist_) cudaFreeHost(h_chist_);
    if (h_q_) cudaFreeHost(h_q_);
    if (owns_stream_) {
        if (cs_) cudaStreamDestroy(cs_);
        if (side_) cudaStreamDestroy(side_);
        if (sh_fork_) cudaEventDestroy(sh_fork_);
        if (sh_join_) cudaEventDestroy(sh_join_);
    }
    if (owns_weights_ && dense_) {
        for (const auto& t : tensors_)   // the SLENDER_MTP_Q8_SM60 registrations first (a no-op for the rest)
            if (t.kind == "q8_0") slender::kernels::native_q8_0_sm60_release(dense_ + t.off);
        cudaFree(dense_);
    }
    if (owns_weights_ && experts_) cudaFree(experts_);
    if (experts_host_) cudaFreeHost(experts_host_);   // the prompt room's host snapshot (the device copy never left)
    if (state_arena_) cudaFree(state_arena_);
    if (owns_arena_ && arena_) cudaFree(arena_);
    if (owns_head_logits_ && head_logits_) cudaFree(head_logits_);
    if (owns_draft_head_ && dhead_) {
        slender::kernels::native_q6_k_unpack(dhead_);
        slender::kernels::native_q8_0_sm60_release(dhead_);
        cudaFree(dhead_);
    }
    if (owns_draft_head_ && dscreen_) cudaFree(dscreen_);
    if (owns_dscreen_scr_ && dscreen_scr_) cudaFree(dscreen_scr_);
    if (owns_draft_head_ && dvocab_) cudaFree(dvocab_);
    if (owns_draft_head_ && dyn_ids_dev_) cudaFree(dyn_ids_dev_);
    if (ev_chain_) cudaEventDestroy(ev_chain_);
    for (cudaEvent_t e : ev_step_) if (e) cudaEventDestroy(e);
    if (ev_from_cs_) cudaEventDestroy(ev_from_cs_);
    if (ev_to_cs_) cudaEventDestroy(ev_to_cs_);
    void* hosts[] = {h_tok_, h_step_, h_pos_, h_kpos_, h_row_, h_out_, h_prob_, h_min_p_, h_force_, h_floor_};
    for (void* h : hosts) if (h) cudaFreeHost(h);
}

bool MtpDrafter::sync_if_busy(std::string& err) {
    if (!cs_busy_) return true;
    if (cs_) {
        const cudaError_t q = cudaStreamQuery(cs_);
        if (q == cudaSuccess) {
            cs_busy_ = false;
            return true;
        }
        if (q != cudaErrorNotReady) {
            cs_busy_ = false;
            err = std::string("mtp: ") + cudaGetErrorString(q);
            return false;
        }
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            cs_busy_ = false;
            err = std::string("mtp: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    cs_busy_ = false;
    return true;
}

void MtpDrafter::drop_decode_graphs() {
    if (cs_busy_ && cs_) {
        (void) cudaStreamSynchronize(cs_);
        cs_busy_ = false;
    }
    for (cudaGraphExec_t& e : round_exec_) if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    for (cudaGraphExec_t& e : round_exec_c_) if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    for (cudaGraphExec_t& e : step_exec_) if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    for (cudaGraphExec_t& e : step_exec_c_) if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    for (int t = 0; t < 9; ++t) {
        for (int s = 0; s <= kMaxChainGraphSteps; ++s) {
            if (chain_exec_[t][s]) { cudaGraphExecDestroy(chain_exec_[t][s]); chain_exec_[t][s] = nullptr; }
            if (chain_exec_noprob_[t][s]) { cudaGraphExecDestroy(chain_exec_noprob_[t][s]); chain_exec_noprob_[t][s] = nullptr; }
            chain_exec_cond_[t][s] = false;
        }
    }
    head_graphs_valid_ = false;
}

const float* MtpDrafter::f32(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "f32") return (const float*) (dense_ + t.off);
    return nullptr;
}
const uint16_t* MtpDrafter::bf16(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "bf16") return (const uint16_t*) (dense_ + t.off);
    return nullptr;
}
const void* MtpDrafter::q8(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "q8_0") return dense_ + t.off;
    return nullptr;
}
const void* MtpDrafter::wq(const char* name, int& type) const {
    if (dense4_ != nullptr)
        for (const auto& e : q4_off_)
            if (e.first == name) { type = GGML_Q4_0; return dense4_ + e.second; }
    type = GGML_Q8_0;
    return q8(name);
}

// --mtp-q4: every active Q8_0 projection of dense.bin as Q4_0 (ggml's reference quantizer), in one device buffer
bool MtpDrafter::make_q4_dense(const std::vector<uint8_t>& blob, std::string& err) {
#ifdef SLENDER_NATIVE_EXPERTS
    uint64_t total = 0;
    std::vector<std::pair<const Tensor*, uint64_t>> plan;
    for (const auto& t : tensors_) {
        if (t.kind != "q8_0" || t.cols % 32 != 0 || is_unused_dense_tensor(t.name) || is_hc_weight_tensor(t.name)) continue;
        plan.push_back({&t, total});
        total += ((uint64_t) t.rows * (uint64_t) (t.cols / 32) * 18 + 255) & ~255ull;
    }
    std::vector<uint8_t> host((size_t) total);
    std::vector<float> row;
    const auto* q8t = ggml_get_type_traits(GGML_TYPE_Q8_0);
    for (const auto& [t, off] : plan) {
        row.resize((size_t) t->cols);
        const uint64_t in_row = (uint64_t) (t->cols / 32) * 34, out_row = (uint64_t) (t->cols / 32) * 18;
        for (int64_t r = 0; r < t->rows; ++r) {
            q8t->to_float(blob.data() + t->off + (uint64_t) r * in_row, row.data(), t->cols);
            ggml_quantize_chunk(GGML_TYPE_Q4_0, row.data(), host.data() + off + (uint64_t) r * out_row, 0, 1, t->cols,
                                nullptr);
        }
        q4_off_.push_back({t->name, off});
    }
    if (cudaMalloc((void**) &dense4_, (size_t) total) != cudaSuccess) { err = "mtp: the Q4_0 projections do not fit"; return false; }
    cudaMemcpy(dense4_, host.data(), (size_t) total, cudaMemcpyHostToDevice);
    dense4_bytes_ = total;
    vram_ += total;
    std::fprintf(stderr, "slenderengine mtp: --mtp-q4: %zu projections as Q4_0 (%.1f MiB)\n", plan.size(), (double) total / 1048576.0);
    return true;
#else
    (void) blob;
    err = "mtp: --mtp-q4 needs a build with native experts (ggml)";
    return false;
#endif
}

bool MtpDrafter::upload_dense(const std::vector<uint8_t>& blob, std::string& err) {
    for (const auto& t : tensors_) {
        if (t.off > blob.size() || t.bytes > blob.size() - t.off) {
            err = "mtp: dense tensor " + t.name + " exceeds dense.bin size";
            return false;
        }
    }
    for (const char* n : kRequiredQ8) {
        bool found = false;
        for (const auto& t : tensors_)
            if (t.name == n && t.kind == "q8_0") { found = true; break; }
        if (!found) { err = std::string("mtp: ") + n + " is missing (q8_0)"; return false; }
    }
    if (q4_ && !make_q4_dense(blob, err)) return false;

    const bool want_hc_q8 = g_ != nullptr && mtp_hc_q8_on() &&
                            slender::kernels::fused_gr_supported(g_->n_embd, g_->hc, g_->hc_lr) &&
                            (g_->hc * g_->n_embd) % 32 == 0 && g_->hc_lr % 32 == 0;
    auto has_tensor_kind = [&](const std::string& name, const char* kind) -> bool {
        for (const auto& t : tensors_)
            if (t.name == name && t.kind == kind) return true;
        return false;
    };
    bool need_hc_quant = false;
    if (want_hc_q8) {
        for (const auto& t : tensors_) {
            if (t.kind == "bf16" && is_hc_weight_tensor(t.name) && t.cols % 32 == 0 && !has_tensor_kind(t.name, "q8_0")) {
                need_hc_quant = true;
                break;
            }
        }
    }

    auto keep_in_dense = [&](const Tensor& t) -> bool {
        if (is_unused_dense_tensor(t.name)) return false;
        if (dense4_ != nullptr && t.kind == "q8_0" && !is_draft_kv_q8_tensor(t.name) && !is_hc_weight_tensor(t.name)) {
            // Served from dense4_ via wq(); Prefill::draft_kv only reads the four front projections in Q8_0.
            for (const auto& e : q4_off_)
                if (e.first == t.name) return false;
        }
        if (want_hc_q8 && t.kind == "bf16" && is_hc_weight_tensor(t.name) && !is_attn_hc_weight_tensor(t.name) &&
            (need_hc_quant || has_tensor_kind(t.name, "q8_0"))) {
            // mlp_hyper_connection and hyper_connection_mixer live as Q8_0 only (Prefill::draft_kv only reads attn HC).
            return false;
        }
        return true;
    };

    bool any_dropped = need_hc_quant;
    for (const auto& t : tensors_)
        if (!keep_in_dense(t)) { any_dropped = true; break; }

    const uint8_t* src_ptr = blob.data();
    size_t upload_bytes = blob.size();
    std::vector<uint8_t> compact;
    std::vector<Tensor> kept;
    if (any_dropped) {
        kept.reserve(tensors_.size() + 6);
        for (const auto& t : tensors_) {
            if (want_hc_q8 && t.kind == "bf16" && is_hc_weight_tensor(t.name) && t.cols % 32 == 0 &&
                !has_tensor_kind(t.name, "q8_0")) {
                const int64_t n_elems = t.rows * t.cols;
                std::vector<float> f((size_t) n_elems);
                const uint8_t* raw = blob.data() + t.off;
                for (int64_t i = 0; i < n_elems; ++i) {
                    uint16_t b = 0;
                    std::memcpy(&b, raw + (size_t) i * 2, 2);
                    f[(size_t) i] = bf16_to_f32(b);
                }
                std::vector<uint8_t> q;
                quantize_q8_0_rows(f.data(), t.rows, t.cols, q);
                const uint64_t pad = (256ull - (compact.size() & 255ull)) & 255ull;
                if (pad) compact.insert(compact.end(), (size_t) pad, 0);
                Tensor qt = t;
                qt.kind = "q8_0";
                qt.off = (uint64_t) compact.size();
                qt.bytes = (uint64_t) q.size();
                compact.insert(compact.end(), q.begin(), q.end());
                kept.push_back(std::move(qt));
            }
            if (!keep_in_dense(t)) continue;
            const uint64_t pad = (256ull - (compact.size() & 255ull)) & 255ull;
            if (pad) compact.insert(compact.end(), (size_t) pad, 0);
            Tensor nt = t;
            nt.off = (uint64_t) compact.size();
            compact.insert(compact.end(), blob.data() + t.off, blob.data() + t.off + t.bytes);
            kept.push_back(std::move(nt));
        }
        src_ptr = compact.data();
        upload_bytes = compact.size();
    }

    const cudaError_t alloc = cudaMalloc((void**) &dense_, upload_bytes);
    if (alloc != cudaSuccess) {
        size_t free_bytes = 0, total_bytes = 0;
        const cudaError_t info = cudaMemGetInfo(&free_bytes, &total_bytes);
        err = "mtp: dense weights allocation failed (" + std::string(cudaGetErrorString(alloc)) +
              "), requested " + std::to_string(upload_bytes >> 20) + " MiB, CUDA0 free " +
              (info == cudaSuccess ? std::to_string(free_bytes >> 20) + " MiB" : "unknown");
        return false;
    }
    cudaMemcpy(dense_, src_ptr, upload_bytes, cudaMemcpyHostToDevice);
    if (any_dropped) {
        tensors_ = std::move(kept);
        std::fprintf(stderr, "slenderengine mtp: dense weights compacted %.1f -> %.1f MiB (dropped %.1f MiB unused%s)\n",
                     (double) blob.size() / 1048576.0, (double) upload_bytes / 1048576.0,
                     (double) ((int64_t) blob.size() - (int64_t) upload_bytes) / 1048576.0,
                     dense4_ != nullptr ? " Q8_0 decode projections/indexer" : " indexer/BF16 HC");
    }
    if (want_hc_q8) {
        int hc_q8_cnt = 0;
        uint64_t hc_q8_bytes = 0;
        for (const auto& t : tensors_)
            if (t.kind == "q8_0" && is_hc_weight_tensor(t.name)) { ++hc_q8_cnt; hc_q8_bytes += t.bytes; }
        if (hc_q8_cnt == 6) {
            std::fprintf(stderr, "slenderengine mtp: 3 hyper-connections in Q8_0 (%.1f MiB; gr_down_q8_v2/gr_up_q8_v2)\n",
                         (double) hc_q8_bytes / 1048576.0);
        }
    }
    dense_bytes_ = upload_bytes;
    vram_ += upload_bytes;
    return true;
}

void MtpDrafter::copy_arena_from(const MtpDrafter& src) {
    arena_ = src.arena_;
    tok_ = src.tok_; step_ = src.step_; pos_ = src.pos_; kpos_ = src.kpos_; row_ = src.row_; ident_ = src.ident_;
    res_ident_ = src.res_ident_; plan_ = src.plan_;
    Rin_ = src.Rin_; R_ = src.R_; emb_ = src.emb_; en_ = src.en_; e2_ = src.e2_;
    hn_ = src.hn_; h2_ = src.h2_;
    mixed_ = src.mixed_; inj_ = src.inj_; inj2_ = src.inj2_; lo_ = src.lo_; rs_ = src.rs_; bo_ = src.bo_;
    xn_ = src.xn_;
    xq_ = src.xq_;
    qfull_ = src.qfull_; qcur_ = src.qcur_; kcur_ = src.kcur_; vcur_ = src.vcur_;
    attn_ = src.attn_; attn32_ = src.attn32_; attn_scratch_ = src.attn_scratch_;
    logits_ = src.logits_; w_ = src.w_; ids_ = src.ids_;
    shared_ = src.shared_; parts_ = src.parts_; y_ = src.y_; sample_ = src.sample_;
    own_gr_ = src.own_gr_;
    hit_slot_ = src.hit_slot_; hit_dst_ = src.hit_dst_; hit_count_ = src.hit_count_;
    grp_ptr_ = src.grp_ptr_; grp_start_ = src.grp_start_; grp_counts_ = src.grp_counts_;
    hit_xq_ = src.hit_xq_; hit_xs_ = src.hit_xs_; hit_scratch_ = src.hit_scratch_;
    nat_xq_ = src.nat_xq_; nat_scratch_ = src.nat_scratch_;
    sh_scratch_ = src.sh_scratch_;
    x_bf16_ = src.x_bf16_;
    out_ids_ = src.out_ids_; probs_ = src.probs_;
    arg_scratch_ = src.arg_scratch_; top_scratch_ = src.top_scratch_;
    dummy_inj_ = src.dummy_inj_;
}

bool MtpDrafter::load(const std::string& rt_dir, const ModelGeometry& g, SessionState& ss, int max_t, std::string& err,
                      int64_t window, const MtpDrafter* shared) {
#if defined(SLENDER_GPU_METAL)
    (void) window; (void) shared;
    g_ = &g;
    ss_ = &ss;
    max_t_ = max_t;
    if (!slender::metal_engine::mtp_load(rt_dir, max_t, err)) return false;
    slender::metal_engine::mtp_bind_state(st_);   // the parked conversation's draft K/V is the window's own buffers
    return true;
#endif
    cudaGetDevice(&device_);   // a layer split's last stage on another GPU: the drafter lives there
    g_ = &g;
    ss_ = &ss;
    if (ple_ss_ == nullptr) ple_ss_ = &ss;
    max_t_ = max_t;
    rt_dir_ = rt_dir;
    // (the draft layer's kernels - the resident grouping, the grouped experts, the fused reads - are built for the narrow window)
    if (max_t < 1 || max_t > slender::kernels::kVerifyNarrowT) { err = "mtp: max_t out of range"; return false; }
    if (shared != nullptr) {
        if (shared->device_ != device_ || shared->g_ != &g || shared->dense_ == nullptr ||
            shared->experts_ == nullptr || shared->rt_dir_ != rt_dir) {
            err = "mtp: incompatible shared weights";
            return false;
        }
        dense_ = shared->dense_;
        dense4_ = shared->dense4_;
        q4_off_ = shared->q4_off_;
        dense_bytes_ = shared->dense_bytes_;
        dense4_bytes_ = shared->dense4_bytes_;
        q4_ = shared->q4_;
        q4_head_ = shared->q4_head_;
        if (dvocab_path_.empty()) dvocab_path_ = shared->dvocab_path_;
        experts_ = shared->experts_;
        tensors_ = shared->tensors_;
        exp_fmt_ = shared->exp_fmt_;
        blob_bytes_ = shared->blob_bytes_;
        nat_l_ = shared->nat_l_;
        owns_weights_ = false;
        owns_draft_head_ = false;
    }
    uint64_t read_dense_bytes = 0;
    // Loader fix (0.1.15+loaderfix.2): the two reads below are the whole “drafter files” cost; reporting
    // them apart from the rest of the stage is what makes the next regression visible.
    const auto t_files = std::chrono::steady_clock::now();
    // ---- direct GGUF MTP loader (standalone mtp-*.gguf or main model shard containing blk.<id>.nextn.*)
    if (shared == nullptr && is_gguf_path(rt_dir)) {
        try {
            slender::GgufModel gm = slender::GgufModel::open_allow_missing_ple(rt_dir);
            const std::string p = detect_mtp_block_prefix(gm);
            if (p.empty()) {
                err = "mtp gguf: no blk.<id>.nextn.eh_proj.weight tensor found in " + rt_dir +
                      " (run tools/mtp_rt.py for legacy mtp.* GGUFs)";
                return false;
            }
            const int64_t N = g.n_embd, HC = g.hc, LR = g.hc_lr, NH = g.n_head, NKV = g.n_head_kv, HD = g.head_dim;
            const int64_t FF = g.n_ff, FF_SH = g.n_ff_shexp > 0 ? g.n_ff_shexp : g.n_ff;
            const int64_t NE = g.n_expert;

            std::vector<uint8_t> blob;
            auto append_dense = [&](const std::string& name, const std::string& kind, int64_t rows, int64_t cols,
                                    const uint8_t* ptr, size_t nbytes) {
                const uint64_t pad = (256ull - (blob.size() & 255ull)) & 255ull;
                if (pad) blob.insert(blob.end(), (size_t) pad, 0);
                const uint64_t off = (uint64_t) blob.size();
                blob.insert(blob.end(), ptr, ptr + nbytes);
                tensors_.push_back(Tensor{name, kind, rows, cols, off, (uint64_t) nbytes});
            };
            auto find_t = [&](const std::string& suffix, size_t* shard = nullptr) -> const slender::TensorInfo* {
                return gm.find(p + suffix, shard);
            };
            auto need_t = [&](const std::string& suffix, size_t& shard) -> const slender::TensorInfo* {
                const slender::TensorInfo* t = gm.find(p + suffix, &shard);
                if (!t) err = "mtp gguf: missing tensor " + p + suffix;
                return t;
            };
            auto raw_of = [&](const slender::TensorInfo& t, size_t shard) -> const uint8_t* {
                if (!gm.in_bounds(t, shard)) {
                    err = "mtp gguf: tensor " + t.name + " payload is out of bounds or has unknown block geometry";
                    return nullptr;
                }
                return gm.shard(shard).tensor_data(t);
            };
            auto emit_f32 = [&](const std::string& src_sfx, const std::string& dst_name, int64_t expected_elems) -> bool {
                size_t shard = 0;
                const slender::TensorInfo* t = need_t(src_sfx, shard);
                if (!t) return false;
                if ((int64_t) t->elements() != expected_elems) {
                    err = "mtp gguf: " + t->name + " has " + std::to_string(t->elements()) + " elements, expected " +
                          std::to_string(expected_elems);
                    return false;
                }
                const uint8_t* raw = raw_of(*t, shard);
                if (!raw) return false;
                std::vector<float> f;
                if (!dequant_gguf_to_f32(*t, raw, expected_elems, f, err)) return false;
                append_dense(dst_name, "f32", 1, expected_elems, (const uint8_t*) f.data(), (size_t) expected_elems * 4);
                return true;
            };
            auto emit_bf16 = [&](const std::string& src_sfx, const std::string& dst_name, int64_t rows, int64_t cols) -> bool {
                size_t shard = 0;
                const slender::TensorInfo* t = need_t(src_sfx, shard);
                if (!t) return false;
                if ((int64_t) t->elements() != rows * cols ||
                    (t->shape.size() == 2 && ((int64_t) t->shape[0] != cols || (int64_t) t->shape[1] != rows))) {
                    err = "mtp gguf: " + t->name + " shape mismatch (expected " + std::to_string(cols) + "x" +
                          std::to_string(rows) + ")";
                    return false;
                }
                const uint8_t* raw = raw_of(*t, shard);
                if (!raw) return false;
                if (t->type == 30) {
                    append_dense(dst_name, "bf16", rows, cols, raw, (size_t) (rows * cols) * 2);
                    return true;
                }
                std::vector<float> f;
                if (!dequant_gguf_to_f32(*t, raw, rows * cols, f, err)) return false;
                std::vector<uint16_t> bf((size_t) (rows * cols));
                for (int64_t i = 0; i < rows * cols; ++i) bf[(size_t) i] = f32_to_bf16_bits(f[(size_t) i]);
                append_dense(dst_name, "bf16", rows, cols, (const uint8_t*) bf.data(), bf.size() * 2);
                return true;
            };
            auto emit_q8 = [&](const std::string& src_sfx, const std::string& dst_name, int64_t rows, int64_t cols) -> bool {
                size_t shard = 0;
                const slender::TensorInfo* t = need_t(src_sfx, shard);
                if (!t) return false;
                if ((int64_t) t->elements() != rows * cols || cols % 32 != 0 ||
                    (t->shape.size() == 2 && ((int64_t) t->shape[0] != cols || (int64_t) t->shape[1] != rows))) {
                    err = "mtp gguf: " + t->name + " shape mismatch (expected " + std::to_string(cols) + "x" +
                          std::to_string(rows) + ")";
                    return false;
                }
                const uint8_t* raw = raw_of(*t, shard);
                if (!raw) return false;
                if (t->type == GGML_Q8_0) {
                    append_dense(dst_name, "q8_0", rows, cols, raw, (size_t) rows * (size_t) (cols / 32) * 34);
                    return true;
                }
                std::vector<float> f;
                if (!dequant_gguf_to_f32(*t, raw, rows * cols, f, err)) return false;
                std::vector<uint8_t> q;
                quantize_q8_0_rows(f.data(), rows, cols, q);
                append_dense(dst_name, "q8_0", rows, cols, q.data(), q.size());
                return true;
            };

            if (!emit_f32("nextn.enorm.weight", "pre_fc_norm_embedding.weight", N) ||
                !emit_f32("nextn.hnorm.weight", "pre_fc_norm_hidden.weight", HC * N)) return false;
            {
                size_t eh_shard = 0;
                const slender::TensorInfo* eh = need_t("nextn.eh_proj.weight", eh_shard);
                if (!eh) return false;
                if (eh->shape.size() != 2 || (int64_t) eh->shape[0] != 2 * N || (int64_t) eh->shape[1] != N) {
                    err = "mtp gguf: unexpected nextn.eh_proj.weight shape";
                    return false;
                }
                const uint8_t* raw = raw_of(*eh, eh_shard);
                if (!raw) return false;
                const size_t half_b = (size_t) (N / 32) * 34;
                if (eh->type == GGML_Q8_0) {
                    std::vector<uint8_t> fe((size_t) N * half_b), fh((size_t) N * half_b);
                    for (int64_t r = 0; r < N; ++r) {
                        std::memcpy(fe.data() + (size_t) r * half_b, raw + (size_t) r * 2 * half_b, half_b);
                        std::memcpy(fh.data() + (size_t) r * half_b, raw + (size_t) r * 2 * half_b + half_b, half_b);
                    }
                    append_dense("fc_embedding.weight", "q8_0", N, N, fe.data(), fe.size());
                    append_dense("fc_hidden.weight", "q8_0", N, N, fh.data(), fh.size());
                } else {
                    std::vector<float> f, fe_f((size_t) (N * N)), fh_f((size_t) (N * N));
                    if (!dequant_gguf_to_f32(*eh, raw, 2 * N * N, f, err)) return false;
                    for (int64_t r = 0; r < N; ++r) {
                        std::memcpy(fe_f.data() + (size_t) r * N, f.data() + (size_t) r * 2 * N, (size_t) N * 4);
                        std::memcpy(fh_f.data() + (size_t) r * N, f.data() + (size_t) r * 2 * N + N, (size_t) N * 4);
                    }
                    std::vector<uint8_t> fe, fh;
                    quantize_q8_0_rows(fe_f.data(), N, N, fe);
                    quantize_q8_0_rows(fh_f.data(), N, N, fh);
                    append_dense("fc_embedding.weight", "q8_0", N, N, fe.data(), fe.size());
                    append_dense("fc_hidden.weight", "q8_0", N, N, fh.data(), fh.size());
                }
            }
            const bool hc_q8_gguf = mtp_hc_q8_on() && slender::kernels::fused_gr_supported(N, HC, LR) &&
                                    (HC * N) % 32 == 0 && LR % 32 == 0;
            for (const auto& hc_pair : {std::pair<const char*, const char*>{"hc_attn", "attn_hyper_connection"},
                                        std::pair<const char*, const char*>{"hc_ffn", "mlp_hyper_connection"}}) {
                const std::string hs = hc_pair.first, hd = hc_pair.second;
                const bool keep_bf16 = !hc_q8_gguf || (hs == "hc_attn");   // Prefill::draft_kv reads attn HC in BF16
                if (!emit_f32(hs + "_norm.weight", hd + ".hc_norm.weight", HC * N)) return false;
                if (hc_q8_gguf && !emit_q8(hs + "_up.weight", hd + ".input_mix_weight_up.weight", HC * N, LR)) return false;
                if (keep_bf16 && !emit_bf16(hs + "_up.weight", hd + ".input_mix_weight_up.weight", HC * N, LR)) return false;
                size_t di_shard = 0;
                if (find_t(hs + "_down.weight") != nullptr) {
                    if (hc_q8_gguf && !emit_q8(hs + "_down.weight", hd + ".input_mix_weight_down.weight", LR, HC * N)) return false;
                    if (keep_bf16 && !emit_bf16(hs + "_down.weight", hd + ".input_mix_weight_down.weight", LR, HC * N)) return false;
                    if (!emit_bf16(hs + "_inject.weight", hd + ".block_inject_weight.weight", HC, HC * N)) return false;
                } else if (const slender::TensorInfo* di = find_t(hs + "_down_inject.weight", &di_shard)) {
                    if (di->shape.size() != 2 || (int64_t) di->shape[0] != HC * N || (int64_t) di->shape[1] != LR + HC) {
                        err = "mtp gguf: unexpected " + di->name + " shape (expected [" + std::to_string(HC * N) + ", " +
                              std::to_string(LR + HC) + "])";
                        return false;
                    }
                    const uint8_t* raw = raw_of(*di, di_shard);
                    if (!raw) return false;
                    const size_t dn_bytes = (size_t) (LR * HC * N) * 2;
                    const size_t inj_bytes = (size_t) (HC * HC * N) * 2;
                    if (hc_q8_gguf && di->type == GGML_Q8_0) {
                        const size_t q8_row = (size_t) ((HC * N) / 32) * 34;
                        const size_t dn_q8_bytes = (size_t) LR * q8_row;
                        append_dense(hd + ".input_mix_weight_down.weight", "q8_0", LR, HC * N, raw, dn_q8_bytes);
                        if (keep_bf16) {
                            std::vector<float> f;
                            if (!dequant_gguf_to_f32(*di, raw, (LR + HC) * HC * N, f, err)) return false;
                            std::vector<uint16_t> bf(f.size());
                            for (size_t i = 0; i < f.size(); ++i) bf[i] = f32_to_bf16_bits(f[i]);
                            append_dense(hd + ".input_mix_weight_down.weight", "bf16", LR, HC * N,
                                         (const uint8_t*) bf.data(), dn_bytes);
                            append_dense(hd + ".block_inject_weight.weight", "bf16", HC, HC * N,
                                         (const uint8_t*) bf.data() + dn_bytes, inj_bytes);
                        } else {
                            // Dequantize only the HC inject rows (4 * HC * N floats) to BF16.
                            const uint8_t* inj_raw = raw + dn_q8_bytes;
                            const int64_t inj_nb = (HC * HC * N) / 32;
                            std::vector<uint16_t> bf_inj((size_t) (HC * HC * N));
                            for (int64_t b = 0; b < inj_nb; ++b) {
                                const uint8_t* blk = inj_raw + (size_t) b * 34;
                                uint16_t dh = 0;
                                std::memcpy(&dh, blk, 2);
                                const float d = f16_to_f32(dh);
                                for (int i = 0; i < 32; ++i)
                                    bf_inj[(size_t) (b * 32 + i)] = f32_to_bf16_bits((float) (int8_t) blk[2 + i] * d);
                            }
                            append_dense(hd + ".block_inject_weight.weight", "bf16", HC, HC * N,
                                         (const uint8_t*) bf_inj.data(), inj_bytes);
                        }
                    } else if (!hc_q8_gguf && di->type == 30) {
                        append_dense(hd + ".input_mix_weight_down.weight", "bf16", LR, HC * N, raw, dn_bytes);
                        append_dense(hd + ".block_inject_weight.weight", "bf16", HC, HC * N, raw + dn_bytes, inj_bytes);
                    } else {
                        std::vector<float> f;
                        if (!dequant_gguf_to_f32(*di, raw, (LR + HC) * HC * N, f, err)) return false;
                        if (hc_q8_gguf) {
                            std::vector<uint8_t> q;
                            quantize_q8_0_rows(f.data(), LR, HC * N, q);
                            append_dense(hd + ".input_mix_weight_down.weight", "q8_0", LR, HC * N, q.data(), q.size());
                        }
                        if (keep_bf16) {
                            std::vector<uint16_t> bf_dn((size_t) (LR * HC * N));
                            for (size_t i = 0; i < bf_dn.size(); ++i) bf_dn[i] = f32_to_bf16_bits(f[i]);
                            append_dense(hd + ".input_mix_weight_down.weight", "bf16", LR, HC * N,
                                         (const uint8_t*) bf_dn.data(), dn_bytes);
                        }
                        std::vector<uint16_t> bf_inj((size_t) (HC * HC * N));
                        const size_t inj_off = (size_t) (LR * HC * N);
                        for (size_t i = 0; i < bf_inj.size(); ++i) bf_inj[i] = f32_to_bf16_bits(f[inj_off + i]);
                        append_dense(hd + ".block_inject_weight.weight", "bf16", HC, HC * N,
                                     (const uint8_t*) bf_inj.data(), inj_bytes);
                    }
                } else {
                    err = "mtp gguf: missing tensor " + p + hs + "_down.weight / " + p + hs + "_down_inject.weight";
                    return false;
                }
            }
            if (!emit_f32("nextn.hc_head_norm.weight", "hyper_connection_mixer.hc_norm.weight", HC * N)) return false;
            if (hc_q8_gguf) {
                if (!emit_q8("nextn.hc_head_down.weight", "hyper_connection_mixer.input_mix_weight_down.weight", LR, HC * N) ||
                    !emit_q8("nextn.hc_head_up.weight", "hyper_connection_mixer.input_mix_weight_up.weight", HC * N, LR))
                    return false;
            } else {
                if (!emit_bf16("nextn.hc_head_down.weight", "hyper_connection_mixer.input_mix_weight_down.weight", LR, HC * N) ||
                    !emit_bf16("nextn.hc_head_up.weight", "hyper_connection_mixer.input_mix_weight_up.weight", HC * N, LR))
                    return false;
            }
            if (find_t("attn_q.weight") != nullptr) {
                if (!emit_q8("attn_q.weight", "self_attn.q_proj.weight", NH * 2 * HD, N) ||
                    !emit_q8("attn_k.weight", "self_attn.k_proj.weight", NKV * HD, N) ||
                    !emit_q8("attn_v.weight", "self_attn.v_proj.weight", NKV * HD, N)) return false;
            } else {
                size_t qkv_shard = 0;
                const slender::TensorInfo* qkv = need_t("attn_qkv.weight", qkv_shard);
                if (!qkv) return false;
                const int64_t rq = NH * 2 * HD, rk = NKV * HD, rv = NKV * HD;
                if ((int64_t) qkv->elements() != (rq + rk + rv) * N) { err = "mtp gguf: unexpected attn_qkv.weight shape"; return false; }
                const uint8_t* raw = raw_of(*qkv, qkv_shard);
                if (!raw) return false;
                if (qkv->type == GGML_Q8_0) {
                    const size_t rb = (size_t) (N / 32) * 34;
                    append_dense("self_attn.q_proj.weight", "q8_0", rq, N, raw, (size_t) rq * rb);
                    append_dense("self_attn.k_proj.weight", "q8_0", rk, N, raw + (size_t) rq * rb, (size_t) rk * rb);
                    append_dense("self_attn.v_proj.weight", "q8_0", rv, N, raw + (size_t) (rq + rk) * rb, (size_t) rv * rb);
                } else {
                    std::vector<float> f;
                    if (!dequant_gguf_to_f32(*qkv, raw, (rq + rk + rv) * N, f, err)) return false;
                    std::vector<uint8_t> qq, qk, qv;
                    quantize_q8_0_rows(f.data(), rq, N, qq);
                    quantize_q8_0_rows(f.data() + rq * N, rk, N, qk);
                    quantize_q8_0_rows(f.data() + (rq + rk) * N, rv, N, qv);
                    append_dense("self_attn.q_proj.weight", "q8_0", rq, N, qq.data(), qq.size());
                    append_dense("self_attn.k_proj.weight", "q8_0", rk, N, qk.data(), qk.size());
                    append_dense("self_attn.v_proj.weight", "q8_0", rv, N, qv.data(), qv.size());
                }
            }
            if (!emit_q8("attn_output.weight", "self_attn.o_proj.weight", N, NH * HD) ||
                !emit_f32("attn_q_norm.weight", "self_attn.q_norm.weight", HD) ||
                !emit_f32("attn_k_norm.weight", "self_attn.k_norm.weight", HD) ||
                !emit_bf16("ffn_gate_inp.weight", "mlp.gate.weight", NE, N) ||
                !emit_bf16("ffn_gate_inp_shexp.weight", "mlp.shared_expert_gate.weight", 1, N) ||
                !emit_q8("ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight", FF_SH, N) ||
                !emit_q8("ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight", FF_SH, N) ||
                !emit_q8("ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight", N, FF_SH))
                return false;

            read_dense_bytes = blob.size();
            if (!upload_dense(blob, err)) return false;

            size_t g_shard = 0, u_shard = 0, gu_shard = 0, d_shard = 0;
            const slender::TensorInfo* t_g = find_t("ffn_gate_exps.weight", &g_shard);
            const slender::TensorInfo* t_u = find_t("ffn_up_exps.weight", &u_shard);
            const slender::TensorInfo* t_gu = find_t("ffn_gate_up_exps.weight", &gu_shard);
            const slender::TensorInfo* t_d = need_t("ffn_down_exps.weight", d_shard);
            if (!t_d) return false;
            const bool sep_gu = (t_g != nullptr && t_u != nullptr);
            if (!sep_gu && t_gu == nullptr) {
                err = "mtp gguf: missing " + p + "ffn_gate_exps.weight / ffn_up_exps.weight";
                return false;
            }
            if (sep_gu) {
                if (t_g->shape.size() != 3 || (int64_t) t_g->shape[0] != N || (int64_t) t_g->shape[1] != FF ||
                    (int64_t) t_g->shape[2] != NE || t_u->shape != t_g->shape) {
                    err = "mtp gguf: unexpected ffn_gate_exps/ffn_up_exps shape";
                    return false;
                }
                if (t_g->type != t_u->type) {
                    err = "mtp gguf: gate and up expert types differ";
                    return false;
                }
            } else {
                if (t_gu->shape.size() != 3 || (int64_t) t_gu->shape[0] != N || (int64_t) t_gu->shape[1] != 2 * FF ||
                    (int64_t) t_gu->shape[2] != NE) {
                    err = "mtp gguf: unexpected ffn_gate_up_exps shape";
                    return false;
                }
            }
            if (t_d->shape.size() != 3 || (int64_t) t_d->shape[0] != FF || (int64_t) t_d->shape[1] != N ||
                (int64_t) t_d->shape[2] != NE) {
                err = "mtp gguf: unexpected ffn_down_exps shape";
                return false;
            }
            const int gu_t = sep_gu ? (int) t_g->type : (int) t_gu->type;
            const int d_t = (int) t_d->type;
            if (!slender::kernels::native_expert_supported(gu_t, d_t, N, FF)) {
                err = "mtp gguf: expert types " + std::to_string(gu_t) + "/" + std::to_string(d_t) +
                      " are not supported by native_expert_grouped at N=" + std::to_string(N) + ", FF=" + std::to_string(FF);
                return false;
            }
            const uint8_t* g_base = sep_gu ? raw_of(*t_g, g_shard) : nullptr;
            const uint8_t* u_base = sep_gu ? raw_of(*t_u, u_shard) : nullptr;
            const uint8_t* gu_base = !sep_gu ? raw_of(*t_gu, gu_shard) : nullptr;
            const uint8_t* d_base = raw_of(*t_d, d_shard);
            if ((sep_gu && (!g_base || !u_base)) || (!sep_gu && !gu_base) || !d_base) return false;

            const slender::kernels::NativeExpertLayout src_l = slender::kernels::native_expert_layout(gu_t, d_t, N, FF);
            int dst_gu_t = gu_t, dst_d_t = d_t;
            const char* dst_label = nullptr;
#ifdef SLENDER_NATIVE_EXPERTS
            // Opt-in SLENDER_MTP_EXP_Q=q4_0|q4_k|q3_k|q2_k shrinks blk.40's routed experts at load (e.g. 528 MiB Q5_K ->
            // 432/330/252 MiB) for ultra-tight 8 GB GPUs. Kept off by default because requantizing blk.40 reduces MTP
            // draft acceptance enough on 12 GB+ cards to outweigh the extra trunk slots.
            {
                const char* eq = std::getenv("SLENDER_MTP_EXP_Q");
                int want_t = -1;
                if (eq != nullptr && eq[0] != '\0') {
                    if (std::strcmp(eq, "q4_0") == 0) { want_t = (int) GGML_TYPE_Q4_0; dst_label = "Q4_0"; }
                    else if (std::strcmp(eq, "q3_k") == 0) { want_t = (int) GGML_TYPE_Q3_K; dst_label = "Q3_K"; }
                    else if (std::strcmp(eq, "q2_k") == 0) { want_t = (int) GGML_TYPE_Q2_K; dst_label = "Q2_K"; }
                    else if (std::strcmp(eq, "q4_k") == 0) { want_t = (int) GGML_TYPE_Q4_K; dst_label = "Q4_K"; }
                }
                if (want_t >= 0 && slender::kernels::native_expert_supported(want_t, want_t, N, FF)) {
                    const auto cand_l = slender::kernels::native_expert_layout(want_t, want_t, N, FF);
                    const auto* gu_tt = ggml_get_type_traits((ggml_type) gu_t);
                    const auto* d_tt = ggml_get_type_traits((ggml_type) d_t);
                    if (cand_l.bytes > 0 && cand_l.bytes < src_l.bytes &&
                        gu_tt != nullptr && gu_tt->to_float != nullptr &&
                        d_tt != nullptr && d_tt->to_float != nullptr) {
                        dst_gu_t = want_t;
                        dst_d_t = want_t;
                    }
                }
            }
#endif
            nat_l_ = slender::kernels::native_expert_layout(dst_gu_t, dst_d_t, N, FF);
            exp_fmt_ = 8;
            blob_bytes_ = nat_l_.bytes;
            const uint64_t bytes = (uint64_t) NE * blob_bytes_;
            if (cudaMalloc((void**) &experts_, bytes) != cudaSuccess) {
                err = "mtp: the " + std::to_string(NE) + " experts do not fit in VRAM";
                return false;
            }
            const size_t src_gu_e = src_l.up_off;
            const size_t src_dn_e = (size_t) N * src_l.d_row;
#ifdef SLENDER_NATIVE_EXPERTS
            if (dst_gu_t != gu_t || dst_d_t != d_t) {
                const auto qt0 = std::chrono::steady_clock::now();
                const auto* gu_tt = ggml_get_type_traits((ggml_type) gu_t);
                const auto* d_tt = ggml_get_type_traits((ggml_type) d_t);
                std::vector<uint8_t> host_buf((size_t) bytes, 0);
                std::atomic<int64_t> next_e{0};
                const unsigned n_thr = std::min<unsigned>(8u, std::max<unsigned>(1u, std::thread::hardware_concurrency()));
                auto quant_worker = [&]() {
                    std::vector<float> row_gu((size_t) N);
                    std::vector<float> row_d((size_t) FF);
                    for (;;) {
                        const int64_t e = next_e.fetch_add(1, std::memory_order_relaxed);
                        if (e >= NE) break;
                        const uint8_t* sg = sep_gu ? g_base + (size_t) e * src_gu_e
                                                   : gu_base + (size_t) e * 2 * src_gu_e;
                        const uint8_t* su = sep_gu ? u_base + (size_t) e * src_gu_e
                                                   : gu_base + (size_t) e * 2 * src_gu_e + src_gu_e;
                        const uint8_t* sd = d_base + (size_t) e * src_dn_e;
                        uint8_t* de = host_buf.data() + (size_t) e * (size_t) blob_bytes_;
                        for (int64_t r = 0; r < FF; ++r) {
                            gu_tt->to_float(sg + (size_t) r * src_l.gu_row, row_gu.data(), N);
                            ggml_quantize_chunk((ggml_type) dst_gu_t, row_gu.data(),
                                                de + (size_t) r * nat_l_.gu_row, 0, 1, N, nullptr);
                            gu_tt->to_float(su + (size_t) r * src_l.gu_row, row_gu.data(), N);
                            ggml_quantize_chunk((ggml_type) dst_gu_t, row_gu.data(),
                                                de + nat_l_.up_off + (size_t) r * nat_l_.gu_row, 0, 1, N, nullptr);
                        }
                        for (int64_t r = 0; r < N; ++r) {
                            d_tt->to_float(sd + (size_t) r * src_l.d_row, row_d.data(), FF);
                            ggml_quantize_chunk((ggml_type) dst_d_t, row_d.data(),
                                                de + nat_l_.down_off + (size_t) r * nat_l_.d_row, 0, 1, FF, nullptr);
                        }
                    }
                };
                std::vector<std::thread> workers;
                workers.reserve(n_thr > 1 ? n_thr - 1 : 0);
                for (unsigned t = 1; t < n_thr; ++t) workers.emplace_back(quant_worker);
                quant_worker();
                for (auto& w : workers) w.join();
                if (cudaMemcpy(experts_, host_buf.data(), (size_t) bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "mtp gguf: uploading quantized routed experts failed";
                    return false;
                }
                const double qsec = std::chrono::duration<double>(std::chrono::steady_clock::now() - qt0).count();
                std::fprintf(stderr, "slenderengine mtp: --mtp-q4: quantized %lld draft experts (%d/%d -> %s): "
                                     "%.1f MiB VRAM (was %.1f MiB) in %.2f s\n",
                             (long long) NE, gu_t, d_t, dst_label ? dst_label : "Q",
                             (double) bytes / 1048576.0, (double) ((uint64_t) NE * src_l.bytes) / 1048576.0, qsec);
            } else
#endif
            {
                std::vector<uint8_t> stage(blob_bytes_, 0);
                for (int64_t e = 0; e < NE; ++e) {
                    if (sep_gu) {
                        std::memcpy(stage.data(), g_base + (size_t) e * src_gu_e, src_gu_e);
                        std::memcpy(stage.data() + nat_l_.up_off, u_base + (size_t) e * src_gu_e, src_gu_e);
                    } else {
                        std::memcpy(stage.data(), gu_base + (size_t) e * 2 * src_gu_e, 2 * src_gu_e);
                    }
                    std::memcpy(stage.data() + nat_l_.down_off, d_base + (size_t) e * src_dn_e, src_dn_e);
                    if (cudaMemcpy(experts_ + (size_t) e * blob_bytes_, stage.data(), blob_bytes_,
                                   cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "mtp gguf: uploading routed experts failed";
                        return false;
                    }
                }
            }
            vram_ += bytes;
            std::fprintf(stderr, "mtp: loaded GGUF %s (%s, %lld experts, gate/up type %d, down type %d): %llu B/expert\n",
                         rt_dir.c_str(), p.c_str(), (long long) NE, dst_gu_t, dst_d_t, (unsigned long long) blob_bytes_);
        } catch (const std::exception& e) {
            err = std::string("mtp gguf: ") + e.what();
            return false;
        }
    } else if (shared == nullptr) {
        // ---- the index and the dense weights (rt_dir from tools/mtp_rt.py)
        std::ifstream idx(rt_dir + "/dense.txt");
        if (!idx) { err = "mtp: cannot open " + rt_dir + "/dense.txt (run tools/mtp_rt.py)"; return false; }
        std::string line;
        while (std::getline(idx, line)) {
            if (line.empty()) continue;
            std::istringstream is(line);
            Tensor t;
            is >> t.name >> t.kind >> t.rows >> t.cols >> t.off >> t.bytes;
            if (!is) { err = "mtp: malformed dense.txt line: " + line; return false; }
            tensors_.push_back(t);
        }
        std::vector<uint8_t> blob;
        if (!read_file(rt_dir + "/dense.bin", blob)) { err = "mtp: cannot read dense.bin"; return false; }
        read_dense_bytes = blob.size();
        if (!upload_dense(blob, err)) return false;

        // ---- the routed experts, one blob each
        // DRAFT-QUANT: <rt>/experts.fmt "q8_0" (= "native 8 8"), "q4_0" (= "native 2 2"), or "native <gu> <d>"
        // selects native GGUF blobs [gate | up | down], run by native_expert_grouped
        exp_fmt_ = 0; blob_bytes_ = slender::kernels::cpu::BLOB;
        std::ifstream ff(rt_dir + "/experts.fmt");
        std::string fmt;
        int gu_t = -1, d_t = -1;
        if (ff && (ff >> fmt)) {
            if (fmt == "q8_0") { gu_t = 8; d_t = 8; }
            else if (fmt == "q4_0") { gu_t = 2; d_t = 2; }
            else if (fmt == "native" && (ff >> gu_t >> d_t)) {}
            else { err = "mtp: experts.fmt must be \"q8_0\", \"q4_0\", or \"native <gate/up ggml type> <down ggml type>\""; return false; }
        }
        if (gu_t >= 0) {
            if (!slender::kernels::native_expert_supported(gu_t, d_t, g.n_embd, g.n_ff)) { err = "mtp: experts.fmt names types " + std::to_string(gu_t) + "/" + std::to_string(d_t) + " this build has no expert kernels for"; return false; }
            nat_l_ = slender::kernels::native_expert_layout(gu_t, d_t, g.n_embd, g.n_ff);
            exp_fmt_ = 8; blob_bytes_ = nat_l_.bytes;
            std::fprintf(stderr, "mtp: draft experts are native blobs (%s/experts.fmt: gate/up type %d, down type %d): %llu bytes each, up at %llu, down at %llu\n",
                         rt_dir.c_str(), gu_t, d_t, (unsigned long long) nat_l_.bytes, (unsigned long long) nat_l_.up_off, (unsigned long long) nat_l_.down_off);
        }
        const uint64_t bytes = (uint64_t) g.n_expert * blob_bytes_;
        // Loader fix (0.1.15+loaderfix.2): each 64 MiB read below reached the disk as ~16k 4095-byte reads under
        // MSVC's `basic_filebuf::xsgetn`, which is what made 675 MiB of drafter experts take minutes.
        FILE* f = std::fopen((rt_dir + "/experts.bin").c_str(), "rb");
        if (f == nullptr) { err = "mtp: cannot open experts.bin"; return false; }
        struct Closer {
            FILE* f;
            ~Closer() { if (f != nullptr) std::fclose(f); }
        } closer{f};
        if (std::fseek(f, 0, SEEK_END) == 0) {
#if defined(_WIN32)
            const long long fsz = _ftelli64(f);
#else
            const long long fsz = (long long) ftello(f);
#endif
            if (fsz != (long long) bytes) { err = "mtp: experts.bin is " + std::to_string(fsz) + " bytes, the format needs " + std::to_string(bytes); return false; }
            std::fseek(f, 0, SEEK_SET);
        }
        if (cudaMalloc((void**) &experts_, bytes) != cudaSuccess) { err = "mtp: the " + std::to_string(g.n_expert) + " experts do not fit in VRAM"; return false; }
#if !defined(_WIN32)
        slender::platform::advise_willneed(fileno(f), 0, bytes);
#endif
        std::vector<uint8_t> chunk(64u << 20);
        for (uint64_t off = 0; off < bytes;) {
            const uint64_t n = std::min<uint64_t>(chunk.size(), bytes - off);
            if (std::fread(chunk.data(), 1, (size_t) n, f) != (size_t) n) { err = "mtp: experts.bin is truncated"; return false; }
            cudaMemcpy(experts_ + off, chunk.data(), n, cudaMemcpyHostToDevice);
            off += n;
        }
        vram_ += bytes;
    }
    for (const char* n : kRequiredQ8) {
        int wt_dummy = -1;
        if (!wq(n, wt_dummy)) { err = std::string("mtp: ") + n + " is missing"; return false; }
    }
    // SLENDER_MTP_Q8_SM60=1: the projections on the Pascal GEMV (--batch's shared drafters read the same pointers), as
    // packed copies like the main model's: the prompt path's draft_kv reads four of them in the GGUF layout (MMQ);
    // --mtp-q4 reads its Q4_0 copies instead
    if (shared == nullptr && dense4_ == nullptr && mtp_q8_sm60()) {
        int packed = 0;
        uint64_t packed_bytes = 0;
        for (const char* n : kRequiredQ8)
            for (const auto& t : tensors_)
                if (t.name == n && t.kind == "q8_0" &&
                    slender::kernels::native_q8_0_sm60_pack_quiet(dense_ + t.off, (int) t.cols, (int) t.rows,
                                                                 ("MTP " + t.name).c_str())) {
                    ++packed;
                    packed_bytes += t.bytes;   // a copy is the same 34 bytes per 32 values
                }
        vram_ += packed_bytes;
        if (packed > 0)
            std::fprintf(stderr, "slenderengine mtp: %d of %zu projections on the Pascal Q8_0 GEMV (SLENDER_MTP_Q8_SM60=1, %.1f "
                                 "MiB more VRAM)\n", packed, sizeof(kRequiredQ8) / sizeof(kRequiredQ8[0]),
                         (double) packed_bytes / 1048576.0);
    }

    // ---- the layer's own K/V (dense attention: no indexer state is read)
    const slender::kernels::QsaShapes s = shapes_of(g);
    const int64_t max_cells = ss.qsa_states[ss.qsa_primary()].max_cells;
    // KV streaming: the drafter only reads its last `window` cells, so with streaming on its K/V is a ring of the
    // window (plus the cells a round writes ahead of its queries) over a host copy, refilled on a resume. The host copy
    // is pinned after the expert arena has pinned what it could: if it does not fit, the K/V stays whole in VRAM.
    int64_t ring = (window > 0 && window < max_cells) ? window + 4 * (int64_t) max_t + 64 : 0;
    // K8V4 never applies to the drafter: its own attention paths (below, and verify.cpp) handle whole formats
    // only, whatever ring shape it takes (0, a window, or the -1 fully-resident fallback).
    const bool kv_hybrid_was = qsa_kv_hybrid();
    const bool kv_int8_was = qsa_kv_int8();
    qsa_set_kv_hybrid(false);
    if (kv_hybrid_was) qsa_set_kv_int8(true);   // the drafter under --kv k8v4: plain INT8
    uint64_t sb = qsa_state_bytes(g, max_cells, false, ring);
    if (cudaMalloc(&state_arena_, sb) != cudaSuccess) { err = "mtp: the K/V state does not fit"; return false; }
    if (qsa_state_init(g, max_cells, state_arena_, st_, &ss.qsa_states[ss.qsa_primary()], ring) == 0) {
        if (st_.kv_mode == 0) { err = "mtp: state init failed"; return false; }
        std::fprintf(stderr, "slenderengine mtp: no pinned RAM left for the draft layer's K/V copy; keeping it in VRAM\n");
        cudaGetLastError();
        cudaFree(state_arena_);
        st_ = QsaState{};
        ring = -1;   // fully resident
        sb = qsa_state_bytes(g, max_cells, false, ring);
        if (cudaMalloc(&state_arena_, sb) != cudaSuccess) { err = "mtp: the K/V state does not fit"; return false; }
        if (qsa_state_init(g, max_cells, state_arena_, st_, &ss.qsa_states[ss.qsa_primary()], ring) == 0) { err = "mtp: state init failed"; return false; }
    }
    qsa_set_kv_int8(kv_int8_was);
    qsa_set_kv_hybrid(kv_hybrid_was);
    qsa_state_zero(st_, g, nullptr);
    cudaDeviceSynchronize();
    vram_ += sb;

    // ---- buffers
    window_ = (window > 0 && window < max_cells) ? window : 0;
    if (floor_on_ && !mapped(64, (void**) &h_floor_, (void**) &m_floor_)) { err = "mtp: the window floor does not fit"; return false; }
    cap_ = (((window_ > 0 ? window_ : max_cells) + 63) / 64) * 64;
    attn_scratch_floats_ = (int64_t) slender::kernels::qsa_decode_attn_scratch_floats(cap_, s);
    const uint64_t T = (uint64_t) max_t, N = (uint64_t) g.n_embd, HC = (uint64_t) g.hc, K = (uint64_t) ss.k;
    const uint64_t NH = (uint64_t) g.n_head, HD = (uint64_t) g.head_dim, NKV = (uint64_t) g.n_head_kv;
    const uint64_t R2 = 2 * T;   // step/pos rows: T catch-up rows + up to T-2 chain steps
    bool ok = mapped(T * 4 + 64, (void**) &h_tok_, (void**) &m_tok_) &&
              mapped(R2 * 4 * 4 + 64, (void**) &h_step_, (void**) &m_step_) &&
              mapped(R2 * NH * 4 + 64, (void**) &h_pos_, (void**) &m_pos_) &&
              mapped(R2 * NKV * 4 + 64, (void**) &h_kpos_, (void**) &m_kpos_) &&
              mapped(64, (void**) &h_row_, (void**) &m_row_) &&
              mapped(T * 4 + 64, (void**) &h_out_, (void**) &m_out_) &&
              mapped(T * 4 + 64, (void**) &h_prob_, (void**) &m_prob_) &&
              mapped(128, (void**) &h_min_p_, (void**) &m_min_p_) &&
              (!force_on_ || mapped(64, (void**) &h_force_, (void**) &m_force_));
    if (!ok) { err = "mtp: mapped staging failed"; return false; }
    if (h_force_ != nullptr) for (int j = 0; j < 16; ++j) h_force_[j] = -1;
    // Slot drafters in serial --batch-mtp (!force_on_) run sequentially on the solo drafter's stream, so they
    // borrow its transient compute arena and streams and only keep their private K/V cache and host staging.
    const bool this_mutates_ident = window_ > 0 || floor_on_;
    const bool shared_mutates_ident = shared != nullptr && (shared->window_ > 0 || shared->floor_on_);
    const bool can_share_scratch =
        shared != nullptr &&
        shared->arena_ != nullptr &&
        shared->cs_ != nullptr &&
        !force_on_ && !shared->force_on_ &&
        max_t <= shared->max_t_ &&
        cap_ <= shared->cap_ &&
        attn_scratch_floats_ <= shared->attn_scratch_floats_ &&
        ss.k <= shared->ss_->k &&
        exp_fmt_ == shared->exp_fmt_ &&
        !(this_mutates_ident && !shared_mutates_ident);

    if (can_share_scratch) {
        owns_arena_ = false;
        owns_stream_ = false;
        ident_shared_mutable_ = !this_mutates_ident && shared_mutates_ident;
        copy_arena_from(*shared);
        cs_ = shared->cs_;
        side_ = shared->side_;
        sh_fork_ = shared->sh_fork_;
        sh_join_ = shared->sh_join_;
    } else {
        const uint64_t sh_ff = (uint64_t) (g.n_ff_shexp > 0 ? g.n_ff_shexp : g.n_ff);
        auto carve = [&](Bump& b) {
            // Buffers used by record_front(T) / prefill(T) / capture_round(T) keep T rows;
            // buffers used only by record_rest() (which always runs T = 1) are sized for 1 row.
            tok_ = b.take<int32_t>(T); step_ = b.take<int32_t>(R2 * 4); pos_ = b.take<int32_t>(R2 * NH);
            kpos_ = b.take<int32_t>(R2 * NKV); row_ = b.take<int32_t>(4);
            ident_ = b.take<int32_t>((uint64_t) cap_);
            res_ident_ = b.take<int32_t>((uint64_t) g.n_expert);
            plan_ = b.take<int32_t>((uint64_t) mtp_plan_words((int64_t) K));
            Rin_ = b.take<float>(T * HC * N); R_ = b.take<float>(T * HC * N);
            emb_ = b.take<float>(T * N); en_ = b.take<float>(T * N); e2_ = b.take<float>(T * N);
            hn_ = b.take<float>(T * HC * N); h2_ = b.take<float>(T * HC * N);
            mixed_ = b.take<float>(T * N); inj_ = b.take<float>(T * HC); inj2_ = b.take<float>(HC);
            lo_ = b.take<float>(T * (uint64_t) g.hc_lr); rs_ = b.take<float>(T * HC); bo_ = b.take<float>(N);
            xn_ = hn_;   // hn_ is dead after fc_hidden + add_streams_broadcast, before any fused_gr_read_multi
            const size_t xq_base = mtp_xq_il_offset(g);
            const size_t xil_bytes = slender::kernels::native_q8_1_il_bytes((int) N, (int) slender::kernels::kVerifyNarrowT);
            xq_ = b.take<uint8_t>(xq_base + xil_bytes);
            qfull_ = b.take<float>(NH * 2 * HD); qcur_ = b.take<float>(NH * HD);
            kcur_ = b.take<float>(T * NKV * HD); vcur_ = b.take<float>(T * NKV * HD);
            attn_ = b.take<float>(NH * HD); attn32_ = b.take<float>(NH * HD);
            attn_scratch_ = b.take<float>((uint64_t) attn_scratch_floats_);   // the full layer runs one row at a time
            logits_ = b.take<float>((uint64_t) g.n_expert); w_ = b.take<float>(K); ids_ = b.take<int32_t>(K);
            shared_ = b.take<float>(N); parts_ = b.take<float>(K * N); y_ = b.take<float>(N);
            sample_ = b.take<float>(N);
            {
                const slender::kernels::GrShapes gsh{g.n_embd, g.hc, g.hc_lr};
                uint8_t* gr_mem = b.take<uint8_t>(slender::kernels::gr_workspace_bytes(gsh));
                if (gr_mem != nullptr) slender::kernels::gr_workspace_init(gsh, gr_mem, own_gr_);
            }
            hit_slot_ = b.take<int32_t>(K); hit_dst_ = b.take<int32_t>(K); hit_count_ = b.take<int32_t>(4);
            grp_ptr_ = b.take<unsigned long long>(K); grp_start_ = b.take<int32_t>(K + 1);
            grp_counts_ = b.take<int32_t>(4);
            if (exp_fmt_ == 8) {   // DRAFT-QUANT: q8_1 activations (36 bytes a block of 32) and the native kernel's scratch
                nat_xq_ = b.take<uint8_t>((N / 32) * 36);
                nat_scratch_ = b.take<uint8_t>(slender::kernels::native_expert_scratch_bytes((int64_t) K, g.n_ff));
            } else {
                hit_xq_ = b.take<uint8_t>((N / 32) * 34); hit_xs_ = b.take<float>(N / 32);
                hit_scratch_ = b.take<uint8_t>(slender::kernels::moe_hit_grouped_scratch_bytes((int64_t) K, g.n_embd, g.n_ff));
            }
            sh_scratch_ = (float*) b.take<uint8_t>(slender::kernels::shared_expert_scratch_bytes((int64_t) sh_ff));
            x_bf16_ = b.take<uint16_t>(N);
            out_ids_ = b.take<int32_t>(T + 4);
            probs_ = b.take<float>(T + 4);
            arg_scratch_ = b.take<uint8_t>(slender::kernels::argmax_rows_scratch_bytes(1));
            top_scratch_ = b.take<uint8_t>(slender::kernels::row_top_prob_scratch_bytes(1));
            dummy_inj_ = b.take<float>(HC);
        };
        Bump count;
        carve(count);
        if (cudaMalloc(&arena_, count.used) != cudaSuccess) { err = "mtp: buffers do not fit"; return false; }
        cudaMemset(arena_, 0, count.used);
        Bump real;
        real.base = (uint8_t*) arena_;
        carve(real);
        vram_ += count.used;
        {
            std::vector<int32_t> id((size_t) cap_);
            for (int64_t i = 0; i < cap_; ++i) id[(size_t) i] = (int32_t) i;
            cudaMemcpy(ident_, id.data(), id.size() * 4, cudaMemcpyHostToDevice);
            std::vector<int32_t> rid((size_t) g.n_expert);
            for (int64_t e = 0; e < g.n_expert; ++e) rid[(size_t) e] = (int32_t) e;
            cudaMemcpy(res_ident_, rid.data(), rid.size() * 4, cudaMemcpyHostToDevice);
        }
        // --pipeline-windows 2 (the forcing graphs): the chain shares its card with stage 1's windows and the next launch
        // on stage 0 waits for it, so its stream gets the highest priority there (SLENDER_MTP_PRIORITY=0: the default)
        bool prio = false;
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)   // (HIP, Metal: the default priority)
        static const bool hi_prio = [] { const char* v = std::getenv("SLENDER_MTP_PRIORITY"); return v == nullptr || std::atoi(v) != 0; }();
        int prio_lo = 0, prio_hi = 0;
        if (force_on_ && hi_prio && cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi) == cudaSuccess)
            prio = cudaStreamCreateWithPriority(&cs_, cudaStreamNonBlocking, prio_hi) == cudaSuccess;
        cudaGetLastError();
#endif
#if defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906)
        // engine-latency, SLENDER_MTP_HIP_PRIO (default on gfx1200/gfx1201, =1 elsewhere opt-in, =0 off): the draft stream at the
        // highest priority.  ROCm hands out hardware queues per priority (GPU_MAX_HW_QUEUES per level), so the drafter gets a
        // queue of its own: its round no longer waits behind the commit graph that the verifier's stream launched just before
        // it (the commit is only needed by the next window, and now runs beside the draft).  R9700, UD-Q4_K_XL: draft wall
        // 5.8 -> 3.5 ms a window (notes-latency.md).
        {
            static const bool hip_prio = [] {
                if (const char* v = std::getenv("SLENDER_MTP_HIP_PRIO"); v != nullptr && *v != 0) return std::atoi(v) != 0;
                int dev = 0;
                cudaDeviceProp prop{};
                return cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
                       slender::kernels::gfx_arch_is_gfx12(prop.gcnArchName);
            }();
            int lo = 0, hi = 0;
            if (hip_prio && hipDeviceGetStreamPriorityRange(&lo, &hi) == hipSuccess)
                prio = hipStreamCreateWithPriority(&cs_, hipStreamNonBlocking, hi) == hipSuccess;
            (void) cudaGetLastError();
        }
#endif
        if (!prio && cudaStreamCreateWithFlags(&cs_, cudaStreamNonBlocking) != cudaSuccess) { err = "mtp: stream"; return false; }
#if !defined(SLENDER_USE_HIP)
        if (cudaStreamCreateWithFlags(&side_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&sh_fork_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&sh_join_, cudaEventDisableTiming) != cudaSuccess) {
            err = "mtp: streams";
            return false;
        }
#else
        // HIP keeps the shared expert on cs_, so nothing uses this branch stream, and #1240 stopped creating it and its two
        // events (an R9700 lost prompt speed with them after the first request).  On gfx103x the stream's existence alone
        // makes prompts read faster: RX 6800, Windows, SLENDER_HIP_PROMPT_F16=1, a 7.9K-token prompt at 798-808 tok/s
        // with it and 584-596 without, all of it in the prompt path's "wait copy" phase (3,081 -> 75 ms); the two events
        // change nothing.  So gfx103x creates the stream and no other HIP card does.  SLENDER_MTP_SIDE_STREAM=1 / =0 forces
        // either.
        {
            int dev = 0;
            cudaDeviceProp prop{};
            bool on = cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
                      std::strncmp(prop.gcnArchName, "gfx103", 6) == 0;
            if (const char* v = std::getenv("SLENDER_MTP_SIDE_STREAM"); v != nullptr && *v != 0) on = std::atoi(v) != 0;
            if (on && cudaStreamCreateWithFlags(&side_, cudaStreamNonBlocking) != cudaSuccess) {
                err = "mtp: streams";
                return false;
            }
        }
#endif
    }
    if (g.n_expert < 512 && ss.k < 10 &&
        slender::kernels::native_router_topk_supported((int) g.n_expert, (int) ss.k) &&
        g.n_expert + (10 - ss.k) <= 512) {
        (void) rr_pad_init(this, (int) g.n_expert, (int) ss.k);
    }
    const double files_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_files).count();
    if (shared != nullptr) {
        std::fprintf(stderr, "slenderengine mtp: shared draft weights%s, %.1f MiB of private state and buffers\n",
                     owns_arena_ ? "" : " and scratch", (double) vram_ / 1048576.0);
    } else {
        const double dense_vram = (double) (dense_bytes_ + dense4_bytes_);
        const double dense_read = (double) read_dense_bytes;
        std::fprintf(stderr, "slenderengine mtp: draft layer loaded, %.0f MiB of VRAM (experts %.0f, dense %.0f), files read in %.2f s (%.0f MiB/s)\n",
                     (double) vram_ / 1048576.0, (double) g.n_expert * blob_bytes_ / 1048576.0,
                     dense_vram / 1048576.0, files_s,
                     files_s > 0 ? ((double) g.n_expert * blob_bytes_ + dense_read) /
                                       1048576.0 / files_s : 0.0);
    }
    return true;
}

namespace {
// SLENDER_MTP_FULL_HEAD=1 (a diagnostic): draft over the whole vocabulary (the main head itself) instead of
// rt/draft_vocab.bin's subset - the reference head, to measure what the subset costs in acceptance
bool full_head_env() {
    static const bool on = [] { const char* v = std::getenv("SLENDER_MTP_FULL_HEAD"); return v && v[0] == '1'; }();
    return on;
}

// Item D5: SLENDER_MTP_DYNAMIC_VOCAB (default 1 when a pruned draft vocab is active): reserve up to
// kMaxDynamicVocab = 512 dynamic tail rows in the draft head for frequent OOV conversation/prompt tokens.
bool mtp_dynamic_vocab_on() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_MTP_DYNAMIC_VOCAB");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

std::filesystem::path exe_dir() {
#if defined(_WIN32)
    char p[4096] = {};
    const DWORD n = GetModuleFileNameA(nullptr, p, (DWORD) sizeof(p));
    if (n == 0 || n >= sizeof(p)) return {};
    return std::filesystem::path(std::string(p, n)).parent_path();
#elif defined(__APPLE__)
    char p[4096] = {};
    uint32_t sz = (uint32_t) sizeof(p);
    if (_NSGetExecutablePath(p, &sz) != 0) return {};
    std::error_code ec;
    const auto canon = std::filesystem::weakly_canonical(p, ec);
    return (ec ? std::filesystem::path(p) : canon).parent_path();
#else
    char p[4096] = {};
    const ssize_t n = readlink("/proc/self/exe", p, sizeof(p) - 1);
    if (n <= 0) return {};
    p[n] = '\0';
    return std::filesystem::path(std::string(p, (size_t) n)).parent_path();
#endif
}

bool regular_file_exists(const std::filesystem::path& p) {
    std::error_code ec;
    return !p.empty() && std::filesystem::is_regular_file(p, ec) && !ec;
}

std::filesystem::path rt_parent_dir(const std::string& rt_dir) {
    if (rt_dir.empty()) return {};
    std::string s = rt_dir;
    while (s.size() > 1 && (s.back() == '/' || s.back() == '\\')) s.pop_back();
    const std::filesystem::path parent = std::filesystem::path(s).parent_path();
    return parent.empty() ? std::filesystem::path(".") : parent;
}

const char* shorthand_vocab_filename(const std::string& s) {
    if (s == "en") return "draft_vocab_en.bin";
    if (s == "cjk") return "draft_vocab.bin";
    if (s == "cyrillic") return "draft_vocab_cyrillic.bin";
    if (s == "fr") return "draft_vocab_fr.bin";
    return nullptr;
}
}  // namespace

std::string MtpDrafter::resolve_vocab_file(bool log) const {
    if (full_head_env() || dvocab_path_ == "full" || dvocab_path_ == "none") return {};

    // Shorthand ("en", "cjk", "cyrillic", "fr")
    if (const char* fname = shorthand_vocab_filename(dvocab_path_)) {
        std::vector<std::filesystem::path> cands;
        std::error_code ec;
        if (!rt_dir_.empty() && std::filesystem::is_directory(rt_dir_, ec) && !ec)
            cands.push_back(std::filesystem::path(rt_dir_) / fname);
        if (const auto parent = rt_parent_dir(rt_dir_); !parent.empty())
            cands.push_back(parent / fname);
        if (const auto exed = exe_dir(); !exed.empty()) {
            cands.push_back(exed / "data" / fname);
            cands.push_back(exed / ".." / "data" / fname);
        }
        cands.push_back(std::filesystem::path(".") / "data" / fname);
        for (const auto& c : cands) {
            if (regular_file_exists(c)) {
                const std::string found = c.lexically_normal().string();
                if (log) std::fprintf(stderr, "slenderengine mtp: auto-discovered draft vocab %s\n", found.c_str());
                return found;
            }
        }
        if (log)
            std::fprintf(stderr, "slenderengine mtp: WARNING: draft vocab '%s' (%s) not found; falling back to full head\n",
                         dvocab_path_.c_str(), fname);
        return {};
    }

    // Explicit path
    if (!dvocab_path_.empty()) {
        if (regular_file_exists(dvocab_path_)) {
            if (FILE* f = std::fopen(dvocab_path_.c_str(), "rb")) {
                std::fclose(f);
                return dvocab_path_;
            }
        }
        if (log)
            std::fprintf(stderr, "slenderengine mtp: WARNING: cannot open draft vocab '%s'; falling back to full head\n",
                         dvocab_path_.c_str());
        return {};
    }

    // Empty dvocab_path_: directory rt_dir_ or GGUF auto-discovery
    if (rt_dir_.empty()) return {};
    std::error_code ec;
    if (std::filesystem::is_directory(rt_dir_, ec) && !ec) {
        const std::string cand = rt_dir_ + "/draft_vocab.bin";
        return regular_file_exists(cand) ? cand : std::string{};
    }
    if (is_gguf_path(rt_dir_)) {
        const std::filesystem::path parent = rt_parent_dir(rt_dir_);
        const std::filesystem::path exed = exe_dir();
        std::vector<std::filesystem::path> cands;
        if (!parent.empty()) {
            cands.push_back(parent / "draft_vocab.bin");
            cands.push_back(parent / "draft_vocab_en.bin");
        }
        if (!exed.empty()) {
            cands.push_back(exed / "data" / "draft_vocab_en.bin");
            cands.push_back(exed / ".." / "data" / "draft_vocab_en.bin");
        }
        cands.push_back(std::filesystem::path(".") / "data" / "draft_vocab_en.bin");
        for (const auto& c : cands) {
            if (regular_file_exists(c)) {
                const std::string found = c.lexically_normal().string();
                if (log) std::fprintf(stderr, "slenderengine mtp: auto-discovered draft vocab %s\n", found.c_str());
                return found;
            }
        }
    }
    return {};
}

bool MtpDrafter::top2_env() {
    static const bool on = [] { const char* v = std::getenv("SLENDER_MTP_TOP2"); return v && v[0] == '1'; }();
    return on;
}

// SLENDER_MTP_TOP2=1 (a diagnostic for tree drafts): draft j's runner-up under the draft layer, from the head logits
// the step just wrote (row 0), on the host.  Slow; only for measuring what a second branch would have caught.
void MtpDrafter::record_top2(int j) {
    const int64_t nv = dhead_ != nullptr ? n_dvocab_ : n_vocab_;
    if ((int64_t) lg_host_.size() < nv) lg_host_.resize((size_t) nv);
    if ((int) top2_.size() < max_t_) top2_.assign((size_t) max_t_, -1);
    if (j < 0 || j >= max_t_) return;
    if (cudaMemcpy(lg_host_.data(), head_logits_, (size_t) nv * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        top2_[(size_t) j] = -1;
        return;
    }
    int64_t b1 = -1, b2 = -1;
    for (int64_t i = 0; i < nv; ++i) {
        const float v = lg_host_[(size_t) i];
        if (b1 < 0 || v > lg_host_[(size_t) b1]) { b2 = b1; b1 = i; }
        else if (b2 < 0 || v > lg_host_[(size_t) b2]) b2 = i;
    }
    top2_[(size_t) j] = b2 < 0 ? -1 : dvocab_ != nullptr ? dvocab_host_[(size_t) b2] : (int32_t) b2;
}

// ---- the prompt room (see the header): the 512 experts leave the device while a prompt is read, and come back
uint64_t MtpDrafter::experts_bytes() const {
    if (!owns_weights_ || g_ == nullptr || experts_ == nullptr) return 0;   // a shared drafter's experts are the owner's
    return (uint64_t) g_->n_expert * blob_bytes_;
}

bool MtpDrafter::wait_on_stream(cudaStream_t dst_stream, std::string& err) {
    if (cs_ == nullptr || dst_stream == nullptr || cs_ == dst_stream) return true;
    const OnDevice on_device(device_);
    if (!cs_busy_) {
        const cudaError_t q = cudaStreamQuery(cs_);
        if (q == cudaSuccess) return true;
        if (q != cudaErrorNotReady) {
            err = std::string("mtp: its stream failed: ") + cudaGetErrorString(q);
            return false;
        }
    }
    if (ev_from_cs_ == nullptr) {
        if (cudaEventCreateWithFlags(&ev_from_cs_, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            return idle(err);
        }
    }
    if (cudaEventRecord(ev_from_cs_, cs_) != cudaSuccess ||
        cudaStreamWaitEvent(dst_stream, ev_from_cs_, 0) != cudaSuccess) {
        err = std::string("mtp: stream wait event failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

bool MtpDrafter::order_after_stream(cudaStream_t src_stream, std::string& err) {
    if (cs_ == nullptr || src_stream == nullptr || cs_ == src_stream) return true;
    const OnDevice on_device(device_);
    if (ev_to_cs_ == nullptr) {
        if (cudaEventCreateWithFlags(&ev_to_cs_, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            if (cudaStreamSynchronize(src_stream) != cudaSuccess) {
                err = std::string("mtp: stream sync failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            return true;
        }
    }
    if (cudaEventRecord(ev_to_cs_, src_stream) != cudaSuccess ||
        cudaStreamWaitEvent(cs_, ev_to_cs_, 0) != cudaSuccess) {
        err = std::string("mtp: stream order-after event failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    cs_busy_ = true;
    return true;
}

bool MtpDrafter::experts_lend(std::string& err) {
    const uint64_t bytes = experts_bytes();
    const std::string ne_s = std::to_string(g_ ? g_->n_expert : 0);
    if (bytes == 0) { err = "mtp: the " + ne_s + " experts are not this drafter's to lend"; return false; }
    if (experts_lent_) return true;
    const OnDevice on_device(device_);
    if (!idle(err)) return false;
    if (chain_live_) { err = "mtp: a chain is in flight"; return false; }
    if (experts_host_ == nullptr || experts_host_bytes_ != bytes) {
        if (experts_host_ != nullptr) {
            (void) cudaFreeHost(experts_host_);
            experts_host_ = nullptr;
            experts_host_bytes_ = 0;
        }
        // taken once and kept: experts_ is strictly read-only during decode (restored identically by experts_reclaim),
        // so repeat lend() calls reuse this pinned host snapshot without paying another 708 MiB synchronous D2H copy.
        if (cudaMallocHost(&experts_host_, (size_t) bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "mtp: the " + ne_s + " experts have no room in pinned host memory (they stay the decode's)";
            return false;
        }
        // The block stays in VRAM, where it is: the prompt path's room slots ARE these bytes (set_ring_room_base), so
        // this snapshot is what they are worth again once the prompt has read over them.
        if (cudaMemcpy(experts_host_, experts_, (size_t) bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void) cudaGetLastError();
            (void) cudaFreeHost(experts_host_);
            experts_host_ = nullptr;
            experts_host_bytes_ = 0;
            err = "mtp: copying the " + ne_s + " experts to host memory failed (they stay the decode's)";
            return false;
        }
        experts_host_bytes_ = bytes;
    }
    experts_lent_ = true;
    return true;
}

bool MtpDrafter::experts_reclaim(std::string& err) {
    if (!experts_lent_) return true;
    const OnDevice on_device(device_);
    if (!idle(err)) return false;
    // IN PLACE: the address is the one the round and step graphs were captured with, so there is nothing to drop
    if (cudaMemcpy(experts_, experts_host_, (size_t) experts_host_bytes_, cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "mtp: copying the " + std::to_string(g_ ? g_->n_expert : 0) + " experts back failed";
        return false;
    }
    experts_lent_ = false;
    return true;
}

uint64_t MtpDrafter::bind_bytes(uint64_t head_row_bytes, int64_t n_vocab) const {
    int64_t sub_n = 0;
    uint64_t sub_raw_bytes = 0;
    if (dhead_ != nullptr || dscreen_ != nullptr) {
        sub_n = dvocab_ != nullptr ? n_dvocab_ : 0;
    } else {
        const std::string vf = vocab_file();
        if (!vf.empty()) {
            if (FILE* f = std::fopen(vf.c_str(), "rb")) {
                std::fseek(f, 0, SEEK_END);
                const long size = std::ftell(f);
                std::fclose(f);
                if (size >= 4 && size % 4 == 0) {
                    sub_n = (int64_t) (size / 4);
                    sub_raw_bytes = (uint64_t) size;
                }
            }
        }
    }
    const bool will_screen =
#if !defined(SLENDER_GPU_METAL)
        dhead_ == nullptr && dscreen_ == nullptr && owns_draft_head_ && sub_n >= 4096 &&
        g_ != nullptr && g_->n_embd > 0 && head_row_bytes == (uint64_t) (g_->n_embd / 32) * 34ull &&
        mtp_screen_head_on(device_) && slender::kernels::mtp_screen_supported((int) g_->n_embd) &&
        !coupled_draft_env() && !top2_env() && !mtp_q8_sm60();
#else
        false;
#endif
    const int64_t dyn_extra =
        (dhead_ == nullptr && dscreen_ == nullptr && sub_n > 0 && (will_screen || !q4_head_) && mtp_dynamic_vocab_on())
            ? (int64_t) kMaxDynamicVocab
            : 0;
    const int64_t logits_nv = sub_n > 0 ? (sub_n + dyn_extra) : n_vocab;
    // Slot drafters borrowing the solo drafter's transient arena also borrow head_logits_ (0 bytes).
    // 2-bit mapped screen head skips head_logits_ completely (0 bytes).
    uint64_t bytes = (head_logits_ != nullptr || !owns_arena_ || will_screen || dscreen_ != nullptr)
                         ? 0
                         : (uint64_t) logits_nv * sizeof(float);
    if (dhead_ == nullptr && dscreen_ == nullptr && owns_draft_head_) {
        if (will_screen) {
#if !defined(SLENDER_GPU_METAL)
            const int64_t n_tot = sub_n + dyn_extra;
            bytes += (uint64_t) slender::kernels::mtp_screen_bytes((int) g_->n_embd, n_tot) +
                     (uint64_t) slender::kernels::mtp_screen_scratch_bytes(n_tot) +
                     sub_raw_bytes + (uint64_t) dyn_extra * 8ull;
#endif
        } else if (sub_n > 0) {
            uint64_t eff_row_bytes = head_row_bytes;
#ifdef SLENDER_NATIVE_EXPERTS
            if (q4_head_ && g_ != nullptr && g_->n_embd > 0 && g_->n_embd % 32 == 0)
                eff_row_bytes = (uint64_t) (g_->n_embd / 32) * 18;
#endif
            bytes += (uint64_t) (sub_n + dyn_extra) * eff_row_bytes + sub_raw_bytes + (uint64_t) dyn_extra * 8ull;
        }
#ifdef SLENDER_NATIVE_EXPERTS
        else if (q4_head_ && n_vocab > 0 && g_ != nullptr && g_->n_embd > 0 && g_->n_embd % 32 == 0) {
            bytes += (uint64_t) n_vocab * (uint64_t) (g_->n_embd / 32) * 18;
        }
#endif
    }
    // coupled draft sampling (SLENDER_SPEC_COUPLED=1 only): an upper bound - the id -> subset map (shared with
    // solo when !owns_draft_head_), the penalty ring, the split scratch (64 lists of 64 entries at most) and params
    if (coupled_draft_env() && cparams_ == nullptr) {
        if (owns_draft_head_ && sub_n > 0) bytes += (uint64_t) n_vocab * 4;
        bytes += (uint64_t) (kCoupledHistCap + max_t_) * 4 + 64ull * 64ull * 8ull + 4096;
    }
    return bytes;
}

bool MtpDrafter::draft_head_view(const NativeHead* head, const std::string& vocab_path, DraftHeadView& out) const {
    if (head == nullptr || head != head_ || dhead_ == nullptr || dvocab_ == nullptr || !owns_draft_head_ || !dhead_plain_) return false;
    const std::string vf = vocab_file();
    bool same_vocab = (vocab_path == vf);
    if (!same_vocab && !vocab_path.empty() && !vf.empty()) {
        std::error_code ec;
        same_vocab = std::filesystem::equivalent(vocab_path, vf, ec) && !ec;
    }
    if (dhead_type_ != head->type() || !same_vocab) return false;
    if (head->device() >= 0 && head->device() != device_) return false;
    const int64_t base_n = n_dvocab_base_ > 0 ? n_dvocab_base_ : n_dvocab_;
    if (dvocab_host_.size() < (size_t) base_n) return false;
    out.rows = dhead_;
    out.vocab_dev = dvocab_;
    out.vocab_host = &dvocab_host_;
    out.n = base_n;
    out.type = dhead_type_;
    return true;
}

bool MtpDrafter::setup_coupled(std::string& err, const MtpDrafter* shared) {
    const int64_t nv = dhead_ != nullptr ? n_dvocab_ : n_vocab_;
    const size_t scratch = slender::kernels::coupled_draft_scratch_bytes((int) nv);
    if (scratch == 0) {
        std::fprintf(stderr, "slenderengine mtp: SLENDER_SPEC_COUPLED: %lld draft logits are too wide for the coupled sampler; "
                             "argmax drafts\n", (long long) nv);
        return true;
    }
    const size_t ring = (size_t) (kCoupledHistCap + max_t_) * sizeof(int32_t);
    if (cudaMalloc((void**) &cparams_, sizeof(slender::kernels::SamplerParams)) != cudaSuccess ||
        cudaMalloc((void**) &cring_, ring) != cudaSuccess || cudaMalloc(&cscratch_, scratch) != cudaSuccess ||
        !mapped(sizeof(slender::kernels::SamplerParams), (void**) &h_cparams_, (void**) &m_cparams_) ||
        !mapped((size_t) kCoupledHistCap * sizeof(int32_t), (void**) &h_chist_, (void**) &m_chist_)) {
        err = "mtp: the coupled draft sampler's buffers do not fit";
        return false;
    }
    if (spec_prob_env() &&
        !mapped((size_t) max_t_ * (size_t) kSpecQStride * sizeof(int32_t), (void**) &h_q_, (void**) &m_q_)) {
        err = "mtp: the draft distributions' buffer does not fit";
        return false;
    }
    cudaMemset(cring_, 0xff, ring);   // -1: no token
    std::fill(h_chist_, h_chist_ + kCoupledHistCap, -1);
    vram_ += sizeof(slender::kernels::SamplerParams) + ring + scratch;
    if (dvocab_ != nullptr) {   // token id -> subset index (-1: not in the draft head), for the penalties
        if (shared != nullptr && shared->dinv_ != nullptr && shared->dvocab_ == dvocab_ &&
            shared->n_vocab_ == n_vocab_) {
            dinv_ = shared->dinv_;
            owns_dinv_ = false;
        } else {
            std::vector<int32_t> sub((size_t) n_dvocab_), inv((size_t) n_vocab_, -1);
            cudaMemcpy(sub.data(), dvocab_, sub.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < sub.size(); ++i)
                if (sub[i] >= 0 && sub[i] < n_vocab_ && inv[(size_t) sub[i]] < 0) inv[(size_t) sub[i]] = (int32_t) i;
            if (cudaMalloc((void**) &dinv_, inv.size() * sizeof(int32_t)) != cudaSuccess) {
                err = "mtp: the coupled draft sampler's token map does not fit";
                return false;
            }
            cudaMemcpy(dinv_, inv.data(), inv.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
            owns_dinv_ = true;
            vram_ += inv.size() * sizeof(int32_t);
        }
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        err = std::string("mtp: coupled setup: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    coupled_ok_ = true;
    if (spec_prob_env())
        std::fprintf(stderr, "slenderengine mtp: probabilistic draft acceptance on (SLENDER_SPEC_PROB): sampled requests draft by "
                             "sampling the draft head's distribution over %lld tokens; %s\n", (long long) nv,
                     spec_gate_pick()
                         ? "pick gate: masked mu offers, min(1, p/mu) acceptance and (p-mu)+ rejection/NULL residuals"
                         : "top gate (compatibility): q offers, min(1, p/q) acceptance and (p-q)+ rejection residuals");
    else
        std::fprintf(stderr, "slenderengine mtp: coupled draft sampling on (SLENDER_SPEC_COUPLED): sampled requests draft with the "
                             "target's chain and Philox draw over %lld tokens\n", (long long) nv);
    return true;
}

void MtpDrafter::set_draft_sampling(const slender::kernels::SamplerParams& sp) {
    coupled_active_ = coupled_ok_ && !sp.greedy && sp.temperature > 0.0f && sp.temperature >= spec_min_temp();
    if (!coupled_active_) return;
    if (cs_busy_ && cs_) { (void) cudaStreamSynchronize(cs_); cs_busy_ = false; }
    *h_cparams_ = sp;   // read by the next round graph (after the previous one has synced)
    std::fill(h_chist_, h_chist_ + kCoupledHistCap, -1);
}

void MtpDrafter::set_draft_history(const int32_t* tail, int64_t n_tail, int32_t next) {
    if (!coupled_active_) return;
    if (cs_busy_ && cs_) { (void) cudaStreamSynchronize(cs_); cs_busy_ = false; }
    const int h = coupled_hist_len(h_cparams_->penalty_last_n, kCoupledHistCap);
    coupled_hist_base(tail, n_tail, next, h, h_chist_ + (kCoupledHistCap - h));
}

namespace {
// #474: what to change when the draft head's token subset does not fit the VRAM left - a smaller subset that setup
// ships (data/draft_vocab_*.bin; their token counts below), and how to pick it.  The start used to stop at "the draft
// head does not fit" with no hint.  Text only, after the failure: nothing changes for a start that fits.
void draft_head_hint(int64_t n_tokens, int64_t row_bytes) {
    size_t free_b = 0, total_b = 0;
    const bool have_free = cudaMemGetInfo(&free_b, &total_b) == cudaSuccess;
    auto mib = [&](int64_t n) { return (double) (n * row_bytes) / 1048576.0; };
    std::string free_s;
    if (have_free) {
        char b[64];
        std::snprintf(b, sizeof(b), " and %.0f MiB is free", (double) free_b / 1048576.0);
        free_s = b;
    }
    std::fprintf(stderr, "slenderengine mtp: the draft head over %lld tokens needs %.0f MiB of VRAM%s.\n",
                 (long long) n_tokens, mib(n_tokens), free_s.c_str());
    struct Subset { const char* name; int64_t tokens; const char* what; };
    static const Subset smaller[] = {{"cyrillic", 58963, "English, code and the Cyrillic script"},
                                     {"en", 40525, "English and code"}};
    std::string opts;
    for (const Subset& s : smaller)
        if (s.tokens < n_tokens) {
            char b[160];
            std::snprintf(b, sizeof(b), "%s--draft-vocab %s (%s, ~%.0f MiB)", opts.empty() ? "" : " or ", s.name,
                          s.what, mib(s.tokens));
            opts += b;
        }
    if (!opts.empty())
        std::fprintf(stderr, "slenderengine mtp: hint: a smaller draft vocabulary needs less VRAM: %s. Start once with it - "
                             "START-HERE.bat --draft-vocab en (Windows) or ./setup.sh --draft-vocab en - and the model "
                             "keeps it (\"draft_vocab\" in its slender-*.json config); or a smaller --context in "
                             "setup.\n",
                     opts.c_str());
    else
        std::fprintf(stderr, "slenderengine mtp: hint: this is already the smallest shipped draft vocabulary: a smaller "
                             "--context (or closing what else uses the GPU) leaves it room.\n");
}
}  // namespace

// --mtp-q4: gather the draft head's subset rows (or the full main head when `raw` is empty) in chunks and
// quantize straight into a Q4_0-sized dhead_ buffer (no full-size Q8_0/Q6_K copy allocated or kept in VRAM).
bool MtpDrafter::build_q4_head(const NativeHead* head, const std::vector<uint8_t>& raw, std::string& err) {
#ifdef SLENDER_NATIVE_EXPERTS
    const int64_t N = g_->n_embd;
    const auto* tt = ggml_get_type_traits((ggml_type) head->type());
    if (tt == nullptr || tt->to_float == nullptr || N % 32 != 0) {
        err = "mtp: --mtp-q4 cannot read the head's format";
        return false;
    }
    const bool full_head = raw.empty();
    const int64_t n = full_head ? n_vocab_ : (int64_t) (raw.size() / 4);
    if (n <= 0) {
        err = "mtp: --mtp-q4 draft head has empty vocabulary";
        return false;
    }
    const int64_t in_row = (int64_t) head->row_bytes();
    const int64_t out_row = (N / 32) * 18;
    const uint64_t q4_bytes = (uint64_t) n * (uint64_t) out_row;

    if ((!full_head && cudaMalloc((void**) &dvocab_, raw.size()) != cudaSuccess) ||
        cudaMalloc((void**) &dhead_, (size_t) q4_bytes) != cudaSuccess) {
        if (dhead_) { cudaFree(dhead_); dhead_ = nullptr; }
        if (dvocab_) { cudaFree(dvocab_); dvocab_ = nullptr; }
        err = "mtp: the draft head does not fit";
        draft_head_hint(n, out_row);
        return false;
    }
    if (!full_head) {
        cudaMemcpy(dvocab_, raw.data(), raw.size(), cudaMemcpyHostToDevice);
        dvocab_host_.resize((size_t) n);
        std::memcpy(dvocab_host_.data(), raw.data(), raw.size());
    } else {
        dvocab_host_.clear();
    }

    constexpr int64_t kChunk = 4096;
    const int64_t chunk_cap = std::min<int64_t>(n, kChunk);
    const int head_dev = head->device();
    const bool cross_dev = (head_dev >= 0 && head_dev != device_);

    uint8_t* tmp = nullptr;
    int32_t* dv_chunk = nullptr;
    auto cleanup_tmp = [&]() {
        if (cross_dev) {
            const OnDevice on_head(head_dev);
            if (tmp) cudaFree(tmp);
            if (dv_chunk) cudaFree(dv_chunk);
        } else {
            if (tmp) cudaFree(tmp);
        }
        tmp = nullptr;
        dv_chunk = nullptr;
    };
    auto fail = [&](const std::string& msg) -> bool {
        cleanup_tmp();
        if (dhead_) { cudaFree(dhead_); dhead_ = nullptr; }
        if (dvocab_) { cudaFree(dvocab_); dvocab_ = nullptr; }
        dvocab_host_.clear();
        n_dvocab_ = 0;
        err = msg;
        return false;
    };

    if (!full_head) {
        bool tmp_ok = true;
        {
            const OnDevice on_head(cross_dev ? head_dev : -1);
            tmp_ok = cudaMalloc((void**) &tmp, (size_t) (chunk_cap * in_row)) == cudaSuccess &&
                     (!cross_dev || cudaMalloc((void**) &dv_chunk, (size_t) chunk_cap * sizeof(int32_t)) == cudaSuccess);
        }
        if (!tmp_ok) return fail("mtp: --mtp-q4 draft head staging buffer does not fit");
    }

    std::vector<uint8_t> h_src((size_t) (chunk_cap * in_row));
    std::vector<uint8_t> h_dst((size_t) (chunk_cap * out_row));
    std::vector<float> row((size_t) N);

    for (int64_t off = 0; off < n; off += chunk_cap) {
        const int64_t cnt = std::min<int64_t>(chunk_cap, n - off);
        bool ok_c = true;
        {
            const OnDevice on_head(cross_dev ? head_dev : -1);
            if (full_head) {
                const uint8_t* src = (const uint8_t*) head->weights() + (size_t) off * (size_t) in_row;
                ok_c = cudaMemcpy(h_src.data(), src, (size_t) (cnt * in_row), cudaMemcpyDefault) == cudaSuccess;
            } else {
                if (cross_dev) {
                    ok_c = cudaMemcpy(dv_chunk, dvocab_host_.data() + off, (size_t) cnt * sizeof(int32_t),
                                      cudaMemcpyHostToDevice) == cudaSuccess;
                }
                if (ok_c) {
                    slender::kernels::gather_rows((const uint8_t*) head->weights(), in_row,
                                                 cross_dev ? dv_chunk : (dvocab_ + off), cnt, tmp, nullptr);
                    ok_c = cudaMemcpy(h_src.data(), tmp, (size_t) (cnt * in_row), cudaMemcpyDeviceToHost) == cudaSuccess;
                }
            }
        }
        if (!ok_c) return fail("mtp: reading the draft head");
        for (int64_t r = 0; r < cnt; ++r) {
            tt->to_float(h_src.data() + (size_t) r * (size_t) in_row, row.data(), N);
            ggml_quantize_chunk(GGML_TYPE_Q4_0, row.data(), h_dst.data() + (size_t) r * (size_t) out_row, 0, 1, N,
                                nullptr);
        }
        if (cudaMemcpy(dhead_ + (size_t) off * (size_t) out_row, h_dst.data(), (size_t) (cnt * out_row),
                       cudaMemcpyHostToDevice) != cudaSuccess)
            return fail("mtp: writing the draft head");
    }
    cleanup_tmp();
    cudaDeviceSynchronize();

    n_dvocab_ = n;
    n_dvocab_base_ = n;
    n_dvocab_cap_ = 0;
    dhead_type_ = GGML_Q4_0;
    dhead_plain_ = false;
    dhead_bytes_ = q4_bytes;
    vram_ += q4_bytes + raw.size();
    std::fprintf(stderr, "slenderengine mtp: --mtp-q4: %s head over %lld tokens as Q4_0 (%.1f MiB VRAM, was %.1f MiB)\n",
                 full_head ? "full" : "draft", (long long) n_dvocab_, (double) q4_bytes / 1048576.0,
                 (double) (n_dvocab_ * in_row) / 1048576.0);
    return true;
#else
    (void) head; (void) raw;
    err = "mtp: --mtp-q4 needs a build with native experts (ggml)";
    return false;
#endif
}

bool MtpDrafter::bind(const WeightTable& wt, const NativeHead* head, const float* window_R, std::string& err,
                      const MtpDrafter* shared) {
#if defined(SLENDER_GPU_METAL)
    (void) wt; (void) head; (void) window_R; (void) err; (void) shared;
    return true;
#endif
    const OnDevice on_device(device_);
    wt_ = &wt;
    head_ = head;
    window_R_ = window_R;
    const WeightRef* wo = wt.find("output.weight");
    if (!wo) { err = "mtp: output.weight is missing"; return false; }
    n_vocab_ = wo->ne1;
    if (head == nullptr || !head->loaded()) { err = "mtp: the draft layer needs the native head (--native)"; return false; }
    if (shared != nullptr) {
        if (shared->head_ != head || shared->device_ != device_ ||
            shared->n_vocab_ != n_vocab_) {
            err = "mtp: incompatible shared draft head";
            return false;
        }
        dhead_ = shared->dhead_;
        dhead_type_ = shared->dhead_type_;   // the subset's type (the main head's, or Q4_0): -1 failed every --batch-mtp step
        dscreen_ = shared->dscreen_;
        dscreen_bytes_ = shared->dscreen_bytes_;
        dscreen_k_ = shared->dscreen_k_;
#if !defined(SLENDER_GPU_METAL)
        if (dscreen_ != nullptr) {
            if (!owns_stream_ && shared->dscreen_scr_ != nullptr) {
                dscreen_scr_ = shared->dscreen_scr_;
                owns_dscreen_scr_ = false;
            } else {
                const size_t sb = slender::kernels::mtp_screen_scratch_bytes(shared->n_dvocab_);
                if (cudaMalloc(&dscreen_scr_, sb) != cudaSuccess) {
                    err = "mtp: shared draft screen scratch does not fit";
                    return false;
                }
                owns_dscreen_scr_ = true;
                vram_ += sb;
            }
        }
#endif
        dvocab_ = shared->dvocab_;
        n_dvocab_ = shared->n_dvocab_;
        n_dvocab_base_ = shared->n_dvocab_base_;
        n_dvocab_cap_ = shared->n_dvocab_cap_;
        dvocab_host_ = shared->dvocab_host_;
        in_base_vocab_ = shared->in_base_vocab_;
        owns_draft_head_ = false;
    }
    // the draft head's token subset (resolved from --mtp-draft-vocab, rt_dir, or GGUF auto-discovery),
    // the 2-bit mapped Q8_0 screen head (SLENDER_MTP_SCREEN_HEAD=1), and --mtp-q4 head fallback
    if (dhead_ == nullptr && dscreen_ == nullptr && shared == nullptr) {
        bool have_subset = false;
        std::vector<uint8_t> raw;
        const std::string vf = resolve_vocab_file(true);
        if (!vf.empty()) {
            if (!read_file(vf, raw)) {
                std::fprintf(stderr, "slenderengine mtp: WARNING: failed to read draft vocab '%s'; falling back to full head\n",
                             vf.c_str());
                raw.clear();
            } else if (raw.size() < 4 || raw.size() % 4 != 0) {
                std::fprintf(stderr,
                             "slenderengine mtp: WARNING: draft vocab '%s' has invalid size %zu bytes; falling back to full head\n",
                             vf.c_str(), raw.size());
                raw.clear();
            } else {
                const size_t count = raw.size() / 4;
                int64_t bad_idx = -1;
                int32_t bad_id = 0;
                for (size_t i = 0; i < count; ++i) {
                    int32_t id = 0;
                    std::memcpy(&id, raw.data() + i * 4, sizeof(int32_t));
                    if (id < 0 || (int64_t) id >= n_vocab_) {
                        bad_idx = (int64_t) i;
                        bad_id = id;
                        break;
                    }
                }
                if (bad_idx >= 0) {
                    std::fprintf(stderr,
                                 "slenderengine mtp: WARNING: draft vocab '%s' has out-of-bounds token id %d at index %lld "
                                 "(n_vocab=%lld); rejecting draft vocab and falling back to full head\n",
                                 vf.c_str(), bad_id, (long long) bad_idx, (long long) n_vocab_);
                    raw.clear();
                } else {
                    have_subset = true;
                }
            }
        }
        bool built_screen = false;
#if !defined(SLENDER_GPU_METAL)
        const bool can_screen =
            have_subset &&
            mtp_screen_head_on(device_) &&
            head->type() == GGML_Q8_0 &&
            head->weights() != nullptr &&
            !head->on_host() &&
            (head->device() < 0 || head->device() == device_) &&
            slender::kernels::mtp_screen_supported((int) g_->n_embd) &&
            !coupled_draft_env() &&
            !top2_env() &&
            !mtp_q8_sm60() &&
            (int64_t) (raw.size() / 4) >= 4096;
        if (can_screen) {
            const int64_t n_base = (int64_t) (raw.size() / 4);
            const int64_t n_cap = mtp_dynamic_vocab_on() ? (int64_t) kMaxDynamicVocab : 0;
            const int64_t n_tot = n_base + n_cap;
            const size_t dvocab_bytes = (size_t) n_tot * sizeof(int32_t);
            const size_t s_bytes = slender::kernels::mtp_screen_bytes((int) g_->n_embd, n_tot);
            const size_t scr_bytes = slender::kernels::mtp_screen_scratch_bytes(n_tot);
            if (s_bytes > 0 && scr_bytes > 0 &&
                cudaMalloc((void**) &dvocab_, dvocab_bytes) == cudaSuccess &&
                cudaMalloc(&dscreen_, s_bytes) == cudaSuccess &&
                cudaMalloc(&dscreen_scr_, scr_bytes) == cudaSuccess &&
                (n_cap == 0 || cudaMalloc((void**) &dyn_ids_dev_, (size_t) n_cap * sizeof(int32_t)) == cudaSuccess)) {
                dvocab_host_.resize((size_t) n_tot);
                std::memcpy(dvocab_host_.data(), raw.data(), raw.size());
                // Unused dynamic OOV tail slots carry id -1: masked to -inf in Stage 1 and zeroed in dscreen_.
                for (int64_t i = n_base; i < n_tot; ++i) dvocab_host_[(size_t) i] = -1;
                cudaMemcpy(dvocab_, dvocab_host_.data(), dvocab_bytes, cudaMemcpyHostToDevice);
                slender::kernels::mtp_screen_pack_mapped(head->weights(), dvocab_, 0, n_tot, n_tot, (int) g_->n_embd,
                                                        n_vocab_, head->bitplane_inplace(), dscreen_, nullptr);
                if (cudaDeviceSynchronize() == cudaSuccess) {
                    n_dvocab_base_ = n_base;
                    n_dvocab_cap_ = n_cap;
                    n_dvocab_ = n_tot;
                    dhead_type_ = GGML_Q8_0;
                    dhead_plain_ = false;
                    dhead_bytes_ = 0;
                    dscreen_bytes_ = (uint64_t) (s_bytes + scr_bytes);
                    dscreen_k_ = mtp_screen_k();
                    owns_dscreen_scr_ = true;
                    vram_ += dscreen_bytes_ + dvocab_bytes + (uint64_t) n_cap * sizeof(int32_t);
                    in_base_vocab_.assign((size_t) n_vocab_, 0u);
                    for (int64_t i = 0; i < n_base; ++i) {
                        const int32_t id = dvocab_host_[(size_t) i];
                        if (id >= 0 && (int64_t) id < n_vocab_) in_base_vocab_[(size_t) id] = 1u;
                    }
                    in_dyn_vocab_.assign((size_t) n_vocab_, 0u);
                    dyn_oov_tokens_.clear();
                    dyn_pending_.clear();
                    dyn_flushed_ = 0;
                    built_screen = true;
                    std::fprintf(stderr,
                                 "slenderengine mtp: 2-bit mapped Q8_0 draft head over %lld base + %lld dynamic OOV tokens "
                                 "(%.1f MiB proxy, K=%d, zero head copy%s)\n",
                                 (long long) n_base, (long long) n_cap, (double) dscreen_bytes_ / 1048576.0,
                                 dscreen_k_, q4_head_ ? ", replaces --mtp-q4 head" : "");
                }
            }
            if (!built_screen) {
                (void) cudaGetLastError();
                if (dscreen_) { cudaFree(dscreen_); dscreen_ = nullptr; }
                if (dscreen_scr_) { cudaFree(dscreen_scr_); dscreen_scr_ = nullptr; }
                if (dvocab_) { cudaFree(dvocab_); dvocab_ = nullptr; }
                if (dyn_ids_dev_) { cudaFree(dyn_ids_dev_); dyn_ids_dev_ = nullptr; }
                dvocab_host_.clear();
                owns_dscreen_scr_ = false;
                std::fprintf(stderr, "slenderengine mtp: 2-bit mapped draft head unavailable; falling back to gathered draft head\n");
            }
        }
#endif
        if (built_screen) {
            // 2-bit mapped Q8_0 draft head active
        } else if (q4_head_) {
            if (!build_q4_head(head, have_subset ? raw : std::vector<uint8_t>{}, err)) return false;
        } else if (have_subset) {
                const int64_t n_base = (int64_t) (raw.size() / 4);
                const int64_t row_bytes = (int64_t) head->row_bytes();   // a vocabulary row of the native head
                const int head_dev = head->device();
                const bool cross_dev = (head_dev >= 0 && head_dev != device_);
                const bool repacked_sub =
                    (head->type() == 14 && slender::kernels::native_q6_k_packed_enabled()) ||
                    (head->type() == GGML_Q8_0 && mtp_q8_sm60() && row_bytes == g_->n_embd / 32 * 34);
                const bool want_dyn = mtp_dynamic_vocab_on() && !cross_dev && !repacked_sub && !head->bitplane_inplace();
                const int64_t n_cap = want_dyn ? (int64_t) kMaxDynamicVocab : 0;
                n_dvocab_base_ = n_base;
                n_dvocab_cap_ = n_cap;
                n_dvocab_ = n_base + n_cap;
                const size_t dvocab_bytes = (size_t) n_dvocab_ * sizeof(int32_t);
                if (cudaMalloc((void**) &dvocab_, dvocab_bytes) != cudaSuccess ||
                    cudaMalloc((void**) &dhead_, (size_t) (n_dvocab_ * row_bytes)) != cudaSuccess ||
                    (n_cap > 0 && cudaMalloc((void**) &dyn_ids_dev_, (size_t) n_cap * sizeof(int32_t)) != cudaSuccess)) {
                    if (dhead_) { cudaFree(dhead_); dhead_ = nullptr; }
                    if (dvocab_) { cudaFree(dvocab_); dvocab_ = nullptr; }
                    if (dyn_ids_dev_) { cudaFree(dyn_ids_dev_); dyn_ids_dev_ = nullptr; }
                    err = "mtp: the draft head does not fit";
                    draft_head_hint(n_dvocab_, row_bytes);
                    n_dvocab_ = 0;
                    n_dvocab_base_ = 0;
                    n_dvocab_cap_ = 0;
                    return false;
                }
                dvocab_host_.resize((size_t) n_dvocab_);
                std::memcpy(dvocab_host_.data(), raw.data(), raw.size());
                // Initialize unused dynamic tail slots to base token 0 with zero weights (scores exact 0.0f;
                // never produces -1 or out-of-bounds IDs and keeps CUDA graph dimensions fixed).
                const int32_t fill_tok = n_base > 0 ? dvocab_host_[0] : 0;
                for (int64_t i = n_base; i < n_dvocab_; ++i) dvocab_host_[(size_t) i] = fill_tok;
                cudaMemcpy(dvocab_, dvocab_host_.data(), dvocab_bytes, cudaMemcpyHostToDevice);
                if (cross_dev) {
                    // the main head is on another card (the drafter on the first stage of a layer split, 0.1.44): the rows are
                    // gathered where the head is and the subset copied over once
                    void* tmp = nullptr;
                    int32_t* dv = nullptr;
                    bool ok_x = true;
                    {
                        const OnDevice on_head(head_dev);
                        ok_x = cudaMalloc((void**) &tmp, (size_t) (n_base * row_bytes)) == cudaSuccess &&
                               cudaMalloc((void**) &dv, raw.size()) == cudaSuccess &&
                               cudaMemcpy(dv, raw.data(), raw.size(), cudaMemcpyHostToDevice) == cudaSuccess;
                        if (ok_x) {
                            slender::kernels::gather_rows((const uint8_t*) head->weights(), row_bytes, dv, n_base,
                                                         (uint8_t*) tmp, nullptr);
                            ok_x = cudaDeviceSynchronize() == cudaSuccess;
                        }
                    }
                    const size_t copy_bytes = (size_t) (n_base * row_bytes);
#if SLENDER_HAS_CUDA_P2P
                    if (ok_x && p2p_verified(head_dev, device_)) {
                        ok_x = cudaMemcpyPeerAsync(dhead_, device_, tmp, head_dev, copy_bytes, cs_) == cudaSuccess &&
                               cudaStreamSynchronize(cs_) == cudaSuccess;
                    } else
#endif
                    {
                        ok_x = ok_x && cudaMemcpy(dhead_, tmp, copy_bytes, cudaMemcpyDeviceToDevice) == cudaSuccess;
                    }
                    {
                        const OnDevice on_head(head_dev);
                        if (tmp) cudaFree(tmp);
                        if (dv) cudaFree(dv);
                    }
                    if (!ok_x) { err = "mtp: the draft head's rows could not be copied from the head's card"; return false; }
                } else {
                    slender::kernels::gather_rows((const uint8_t*) head->weights(), row_bytes, dvocab_, n_base, dhead_, nullptr);
                }
                if (n_cap > 0) {
                    cudaMemset(dhead_ + (size_t) (n_base * row_bytes), 0, (size_t) (n_cap * row_bytes));
                }
                cudaDeviceSynchronize();
                dhead_bytes_ = (uint64_t) (n_dvocab_ * row_bytes);
                vram_ += dhead_bytes_ + dvocab_bytes + (uint64_t) n_cap * sizeof(int32_t);
                in_base_vocab_.assign((size_t) n_vocab_, 0u);
                for (int64_t i = 0; i < n_base; ++i) {
                    const int32_t id = dvocab_host_[(size_t) i];
                    if (id >= 0 && (int64_t) id < n_vocab_) in_base_vocab_[(size_t) id] = 1u;
                }
                in_dyn_vocab_.assign((size_t) n_vocab_, 0u);
                dyn_oov_tokens_.clear();
                dyn_pending_.clear();
                dyn_flushed_ = 0;
                if (n_cap > 0) {
                    std::fprintf(stderr, "slenderengine mtp: draft head over %lld base + %lld dynamic OOV tokens (%.1f MiB)\n",
                                 (long long) n_base, (long long) n_cap, (double) dhead_bytes_ / 1048576.0);
                } else {
                    std::fprintf(stderr, "slenderengine mtp: draft head over %lld tokens (%.1f MiB)\n", (long long) n_dvocab_,
                                 (double) dhead_bytes_ / 1048576.0);
                }
                dhead_type_ = head->type();
                dhead_plain_ = true;
                if (dhead_type_ == 14 && slender::kernels::native_q6_k_packed_enabled()) {   // SLENDER_Q6_PACKED=1
                    dhead_plain_ = false;
                    slender::kernels::native_q6_k_pack(dhead_, (int) (row_bytes / 210) * 256, (int) n_dvocab_,
                                                      "MTP draft head");
                }
                // SLENDER_MTP_Q8_SM60=1: the subset on the Pascal GEMV like the main head, but packed in place - nothing but
                // record_rest's native_mmvq reads it (the prompt path never does), and a copy would cost its size again
                if (dhead_type_ == GGML_Q8_0 && owns_draft_head_ && mtp_q8_sm60() && row_bytes == g_->n_embd / 32 * 34 &&
                    slender::kernels::native_q8_0_sm60_pack_in_place(dhead_, (int) g_->n_embd, (int) n_dvocab_,
                                                                    "MTP draft head"))
                {
                    dhead_plain_ = false;
                    std::fprintf(stderr, "slenderengine mtp: the draft head on the Pascal Q8_0 GEMV (SLENDER_MTP_Q8_SM60=1)\n");
                }
        }
    }
    // Allocate or share head_logits_ after dhead_/dscreen_ is resolved: record_rest() skips head_logits_ when dscreen_ is active.
    const int64_t nv = (dhead_ != nullptr || dscreen_ != nullptr) ? n_dvocab_ : n_vocab_;
    if (head_logits_ == nullptr && dscreen_ == nullptr) {
        if (shared != nullptr && !owns_arena_ && shared->head_logits_ != nullptr && shared->head_logits_nv_ >= nv) {
            head_logits_ = shared->head_logits_;
            head_logits_nv_ = shared->head_logits_nv_;
            owns_head_logits_ = false;
        } else {
            const size_t logits_bytes = (size_t) nv * sizeof(float);
            if (cudaMalloc((void**) &head_logits_, logits_bytes) != cudaSuccess) {
                err = "mtp: the draft logits do not fit";
                return false;
            }
            head_logits_nv_ = nv;
            owns_head_logits_ = true;
            vram_ += logits_bytes;
        }
    }
    if (coupled_draft_env() && cparams_ == nullptr && !setup_coupled(err, shared)) return false;
    return true;
}

// SLENDER_MTP_PROFILE=1 (measurement only): GPU stamps between the draft layer's stages in the round graph and in every
// step graph (each stamp is one more node, so the totals run a little high); the per-stage averages are printed every
// 300 rounds with SLENDER_DRAFT_TIMING's line.  Off: no stamp is recorded and nothing changes.
namespace {
constexpr int kMpSlots = 24;
constexpr int kMpGraphs = 17;   // the round graph (0) and the steps 1..16
const char* const kMpNames[kMpSlots] = {"-", "embed+fc_emb", "hnorm+fc_hidden+add", "hc-read attn", "k/v+append",
                                        "q+norm-rope", "attention", "gate+o_proj", "hc-read mlp", "router",
                                        "experts", "shared", "combine+write", "hc-read mixer", "head gemv",
                                        "argmax+prob", "select", "", "", "", "", "", "", ""};
struct MtpProf {
    bool on = false;
    unsigned long long* d = nullptr;
    std::vector<unsigned long long> h;
    int base = -1;   // the graph being captured (-1: none, no stamps)
    double sum[2][kMpSlots] = {};
    int64_t n[2] = {0, 0};
    MtpProf() {
        const char* e = std::getenv("SLENDER_MTP_PROFILE");
        on = e != nullptr && e[0] == '1';
    }
    void init() {
        if (!on || d != nullptr) return;
        if (cudaMalloc((void**) &d, (size_t) kMpSlots * kMpGraphs * 8) != cudaSuccess) { on = false; d = nullptr; (void) cudaGetLastError(); return; }
        cudaMemset(d, 0, (size_t) kMpSlots * kMpGraphs * 8);
        h.assign((size_t) kMpSlots * kMpGraphs, 0);
    }
    void stamp(int i, cudaStream_t cs) const {
        if (on && d != nullptr && base >= 0) slender::kernels::gpu_stamp(d, base * kMpSlots + i, cs);
    }
    void collect(int n_steps_run) {   // after the round's sync: the round graph and steps 1..n_steps_run-1
        if (!on || d == nullptr) return;
        cudaMemcpy(h.data(), d, h.size() * 8, cudaMemcpyDeviceToHost);
        for (int gi = 0; gi < n_steps_run && gi < kMpGraphs; ++gi) {
            const unsigned long long* s = h.data() + (size_t) gi * kMpSlots;
            const int k = gi == 0 ? 0 : 1;
            unsigned long long prev = s[0];
            if (prev == 0) continue;
            for (int i = 1; i < kMpSlots; ++i) {
                if (s[i] == 0 || s[i] < prev) continue;
                sum[k][i] += (double) (s[i] - prev);
                prev = s[i];
            }
            ++n[k];
        }
    }
    void report() {
        for (int k = 0; k < 2; ++k) {
            if (n[k] == 0) continue;
            std::string out;
            char b[96];
            double tot = 0;
            for (int i = 1; i < kMpSlots; ++i) {
                if (sum[k][i] <= 0) continue;
                tot += sum[k][i];
                std::snprintf(b, sizeof b, " %s %.3f", kMpNames[i], sum[k][i] / 1e6 / (double) n[k]);
                out += b;
            }
            std::fprintf(stderr, "slender mtp profile (%s, ms per graph over %lld):%s | total %.3f\n", k == 0 ? "round" : "step",
                         (long long) n[k], out.c_str(), tot / 1e6 / (double) n[k]);
            for (double& x : sum[k]) x = 0;
            n[k] = 0;
        }
    }
};
MtpProf g_mp;

// SLENDER_VERIFY_NODES=1 also lists the draft graphs' nodes (kernel names on HIP; counts on CUDA)
void mtp_list_nodes(cudaGraph_t graph, const char* what) {
    if (std::getenv("SLENDER_VERIFY_NODES") == nullptr || graph == nullptr) return;
#if defined(SLENDER_GPU_METAL)
    (void) what;    // Metal has no graph nodes to list
#else
#if defined(SLENDER_USE_HIP)
    using NodeT = hipGraphNode_t;
    using NodeTypeT = hipGraphNodeType;
#define MTP_GET_NODES hipGraphGetNodes
#define MTP_NODE_TYPE hipGraphNodeGetType
#else
    using NodeT = cudaGraphNode_t;
    using NodeTypeT = cudaGraphNodeType;
#define MTP_GET_NODES cudaGraphGetNodes
#define MTP_NODE_TYPE cudaGraphNodeGetType
#endif
    size_t nn = 0;
    MTP_GET_NODES(graph, nullptr, &nn);
    std::vector<NodeT> nodes(nn);
    MTP_GET_NODES(graph, nodes.data(), &nn);
    std::vector<std::pair<std::string, int>> kinds;
    for (NodeT nd : nodes) {
        NodeTypeT ty;
        MTP_NODE_TYPE(nd, &ty);
        std::string name = "type" + std::to_string((int) ty);
#if defined(SLENDER_USE_HIP)
        if (ty == hipGraphNodeTypeKernel) {
            hipKernelNodeParams kp{};
            if (hipGraphKernelNodeGetParams(nd, &kp) == hipSuccess && kp.func != nullptr) {
                const char* fn = hipKernelNameRefByPtr(kp.func, nullptr);
                if (fn != nullptr) name = fn;
            }
        }
#else
        if (ty == cudaGraphNodeTypeKernel) name = "kernel";
#endif
        bool found = false;
        for (auto& k : kinds)
            if (k.first == name) { ++k.second; found = true; break; }
        if (!found) kinds.push_back({name, 1});
    }
#undef MTP_GET_NODES
#undef MTP_NODE_TYPE
    std::fprintf(stderr, "slenderengine mtp: the %s graph has %zu nodes:", what, nn);
    for (auto& k : kinds) std::fprintf(stderr, "\n %4d x %.110s", k.second, k.first.c_str());
    std::fprintf(stderr, "\n");
#endif
}

bool mtp_qfuse_hc_on() {
    static const int env = [] {
        // only SLENDER_QFUSE_HC (not SLENDER_QFUSE, which the gfx1151 table sets): the draft layer's q8_1 images from the hyper-connection
        // read were run on gfx1201 only (#3264), so every other target keeps the separate quantize unless asked
        if (const char* v = std::getenv("SLENDER_QFUSE_HC")) return std::atoi(v) != 0 ? 1 : 0;
        return -1;
    }();
    if (env >= 0) return env != 0;
#if defined(SLENDER_USE_HIP)
    static int per_dev[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        cudaDeviceProp p;
        per_dev[dev] = cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                       slender::kernels::gfx_arch_is_gfx12(p.gcnArchName) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#else
    return false;
#endif
}

bool mtp_head_mix_multi_on() {
#if defined(SLENDER_USE_HIP)
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_HEAD_MIX_MULTI");   // HIP: opt-in (=1); the gfx12 table sets it
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
#else
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_HEAD_MIX_MULTI");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
#endif
}
}  // namespace

// The layer for T rows.  full = false stops after the K/V append (the prompt only needs the cache).
bool MtpDrafter::record_forward(int T, int step_row0, cudaStream_t cs, std::string& err) {
    // step_row0 >= 0: the full layer on step rows [step_row0, +T); step_row0 < 0: K/V only on rows [-1 - step_row0, +T)
    const bool full = step_row0 >= 0;
    if (full && T != 1) { err = "mtp: the full layer runs one row at a time (its attention scratch is sized for one)"; return false; }
    if (!record_front(T, full ? step_row0 : -1 - step_row0, cs, err)) return false;
    return !full || record_rest(step_row0, cs, err);
}

bool MtpDrafter::record_front(int T, int row0, cudaStream_t cs, std::string& err) {
    using namespace slender::kernels;
    const ModelGeometry& g = *g_;
    const int64_t N = g.n_embd, HC = g.hc, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const QsaShapes s = shapes_of(g);
    const int32_t* step = step_ + row0 * 4;
    const int32_t* pos = pos_ + row0 * NH;
    // --mtp-q4: each projection's format and weights for this pass (Q8_0 unless the Q4_0 copies exist)
    int wt_fc_embedding, wt_fc_hidden, wt_k_proj, wt_v_proj;
    const void* wp_fc_embedding = wq("fc_embedding.weight", wt_fc_embedding);
    const void* wp_fc_hidden = wq("fc_hidden.weight", wt_fc_hidden);
    const void* wp_k_proj = wq("self_attn.k_proj.weight", wt_k_proj);
    const void* wp_v_proj = wq("self_attn.v_proj.weight", wt_v_proj);
    try {
        // ---- the two input branches
        const WeightRef* we = wt_->find("token_embd.weight");
        if (!we) { err = "mtp: token_embd.weight is missing"; return false; }
        g_mp.stamp(0, cs);
        if (const NativeEmbed* ne = native_embed()) {   // plan v0.3 P6: the GGUF-form table
            ne->gather_dev(tok_, T, emb_, cs);
        } else {
            const auto* codes = (const uint8_t*) we->data;
            const auto* scales = (const float*) (codes + we->codes_bytes);
            const auto* offsets = we->has_offset ? (const float*) (codes + we->codes_bytes + we->scales_bytes) : nullptr;
            embedding_gather_dev(codes, scales, offsets, tok_, T, we->ne0, we->code_bits, we->code_bias, we->group_elems,
                                 (uint64_t) (we->ne0 / (8 / we->code_bits)), (uint64_t) (we->ne0 / we->group_elems), emb_, cs);
        }
        uint8_t* const xil = xq_ + mtp_xq_il_offset(g);
        const bool mmvq_il = mtp_mmvq_il_on();
        auto mm_front = [&](int wtype, const void* wptr, float* out, int n_in, int n_out, int nc, bool& il_ready) {
            if (mmvq_il && native_mmvq_il_supported(wtype, nc, n_out)) {
                if (!il_ready && nc >= 2) {
                    native_q8_1_interleave(xq_, xil, n_in, nc, cs);
                    il_ready = true;
                }
                native_mmvq_il(wtype, wptr, xq_, xil, out, n_in, n_out, nc, cs);
            } else {
                native_mmvq(wtype, wptr, xq_, out, n_in, n_out, nc, cs);
            }
        };
        native_qsa_rms_norm_weighted(emb_, f32("pre_fc_norm_embedding.weight"), en_, (int) N, T, EPS, cs);
        native_quantize_q8_1(en_, xq_, (int) N, T, cs);
        {
            bool il_emb = false;
            mm_front(wt_fc_embedding, wp_fc_embedding, e2_, (int) N, (int) N, T, il_emb);
        }
        g_mp.stamp(1, cs);
        if (hnorm_stream_)   // --mtp-hnorm stream: one RMS per stream, each scaled by its slice of the weight
            native_qsa_rms_norm_grouped(Rin_, f32("pre_fc_norm_hidden.weight"), hn_, (int) N, (int) HC, (int) (T * HC), EPS, cs);
        else
            native_qsa_rms_norm_weighted(Rin_, f32("pre_fc_norm_hidden.weight"), hn_, (int) (HC * N), T, EPS, cs);
        for (int c0 = 0; c0 < T * HC; c0 += 8) {
            const int nc = (int) std::min<int64_t>(8, T * HC - c0);
            native_quantize_q8_1(hn_ + (size_t) c0 * N, xq_, (int) N, nc, cs);
            bool il_hid = false;
            mm_front(wt_fc_hidden, wp_fc_hidden, h2_ + (size_t) c0 * N, (int) N, (int) N, nc, il_hid);
        }
        add_streams_broadcast(h2_, e2_, R_, N, (int) HC, T, cs);
        g_mp.stamp(2, cs);
        // ---- the attention hyper-connection
        const bool qfuse_hc = mtp_qfuse_hc_on();
        const bool fused_gr_ok = fused_gr_supported(g.n_embd, g.hc, g.hc_lr);
        bool q8_attn = false;
        if (fused_gr_ok) {
            const uint8_t* const q8_dn = (const uint8_t*) q8("attn_hyper_connection.input_mix_weight_down.weight");
            const uint8_t* const q8_up = (const uint8_t*) q8("attn_hyper_connection.input_mix_weight_up.weight");
            const bool use_q8 = q8_dn != nullptr && q8_up != nullptr;
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = false;
                fa[t].w_norm = f32("attn_hyper_connection.hc_norm.weight");
                if (use_q8) {
                    fa[t].q8_down = q8_dn;
                    fa[t].q8_up = q8_up;
                } else {
                    fa[t].w_down = bf16("attn_hyper_connection.input_mix_weight_down.weight");
                    fa[t].w_up = bf16("attn_hyper_connection.input_mix_weight_up.weight");
                }
                fa[t].w_inject = bf16("attn_hyper_connection.block_inject_weight.weight");
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
                fa[t].inject_out = inj_ + t * HC; fa[t].mixed = mixed_ + t * N;
                fa[t].n_embd = (int) g.n_embd; fa[t].hc_lr = (int) g.hc_lr;
                if (qfuse_hc) fa[t].q8_mixed = xq_ + (size_t) t * (N / 32) * 36;
            }
            q8_attn = fused_gr_read_multi(fa, T, xn_, cs);
        } else {
            const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
            for (int t = 0; t < T; ++t)
                gr_read(R_ + (size_t) t * HC * N, f32("attn_hyper_connection.hc_norm.weight"),
                        bf16("attn_hyper_connection.input_mix_weight_down.weight"),
                        bf16("attn_hyper_connection.input_mix_weight_up.weight"),
                        bf16("attn_hyper_connection.block_inject_weight.weight"), EPS, gs, own_gr_,
                        mixed_ + t * N, inj_ + t * HC, cs);
        }
        g_mp.stamp(3, cs);
        // ---- attention: K/V into the layer's own cache
        if (!q8_attn) native_quantize_q8_1(mixed_, xq_, (int) N, T, cs);
        {
            bool il_kv = false;
            mm_front(wt_k_proj, wp_k_proj, kcur_, (int) N, (int) (NKV * HD), T, il_kv);
            mm_front(wt_v_proj, wp_v_proj, vcur_, (int) N, (int) (NKV * HD), T, il_kv);
        }
        // #783 PR-d (stuchapin909): the T tokens' K norm, K/V rotation and K/V append each run once over all T rows
        // (every row is independent; the rope keeps its per-token positions). SLENDER_NO_BATCH_KV_STEP=1 appends per token.
        static const bool no_batch_kv = [] {
            const char* v = std::getenv("SLENDER_NO_BATCH_KV_STEP");
            return v != nullptr && v[0] != '\0' && v[0] != '0';
        }();
        // #783 PR-f (stuchapin909): the per-head RMSNorm and the rope fused (bit-identical to the pair, rope_parity
        // check 6; SLENDER_NO_NORM_ROPE=1 keeps the two; off on HIP until its parity check passes). K rows of one token
        // are consecutive in `pos`, tokens are NH apart, so a one-token window is the fusable case.
        const bool fuse_nr = native_rope_enabled() && native_norm_rope_usable((int) HD, (int) s.n_rot);
        const int32_t* kpos = kpos_ + row0 * NKV;
        if (fuse_nr) {
            native_qsa_rms_norm_rope(kcur_, (int) HD, f32("self_attn.k_norm.weight"), kcur_, (int) (T * NKV), (int) HD,
                                     (int) s.n_rot, EPS, rope_scaling(), T == 1 ? pos : kpos, cs);
        } else {
            native_qsa_rms_norm_weighted(kcur_, f32("self_attn.k_norm.weight"), kcur_, (int) HD, (int) (T * NKV), EPS, cs);
            for (int t = 0; t < T; ++t) {
                float* kc = kcur_ + t * NKV * HD;
                if (native_rope_enabled()) native_rope_apply(kc, kc, (int) NKV, (int) HD, (int) s.n_rot, rope_scaling(), pos + t * NH, cs);
                else rope_neox_apply(kc, kc, (int) NKV, (int) HD, (int) s.n_rot, st_.cos_tab, st_.sin_tab, pos + t * NH, cs);
            }
        }
        if (st_.kv_rot) {   // rotated K and V (kv_q4.hpp): Q4_0, and INT8 with SLENDER_KV_ROT=1
            fwht256_inplace_cuda(kcur_, (int64_t) T * NKV, cs);
            fwht256_inplace_cuda(vcur_, (int64_t) T * NKV, cs);
        }
        // stored in the state's own format (#293 appended rotated INT8 K/V as Q4_0, into pools INT8 never has)
        if (!no_batch_kv && st_.kv_nvfp4)
            kv_append_nvfp4_steps(st_.k_nvfp4, st_.v_nvfp4, st_.page_table, step, 4, T, kcur_, vcur_, s, cs, &st_.host);
        else if (!no_batch_kv && st_.kv_q4)
            kv_append_q4_steps(st_.k_q4, st_.v_q4, st_.page_table, step, 4, T, kcur_, vcur_, s, cs, &st_.host);
        else if (!no_batch_kv && st_.kv_int8)
            kv_append_q8_steps(st_.k_q, st_.v_q, st_.k_scale, st_.v_scale, st_.page_table, step, 4, kcur_, vcur_,
                               (int) (NKV * HD), T, s, cs, &st_.host);
        else
            for (int t = 0; t < T; ++t) {
                if (st_.kv_nvfp4)
                    kv_append_nvfp4_step(st_.k_nvfp4, st_.v_nvfp4, st_.page_table, step + t * 4, kcur_ + t * NKV * HD,
                                         vcur_ + t * NKV * HD, s, cs, &st_.host);
                else if (st_.kv_q4)
                    kv_append_q4_step(st_.k_q4, st_.v_q4, st_.page_table, step + t * 4, kcur_ + t * NKV * HD,
                                      vcur_ + t * NKV * HD, s, cs, &st_.host);
                else if (st_.kv_int8)
                    kv_append_q8_step(st_.k_q, st_.v_q, st_.k_scale, st_.v_scale, st_.page_table, step + t * 4,
                                      kcur_ + t * NKV * HD, vcur_ + t * NKV * HD, s, cs, &st_.host);
                else
                    kv_append_step(st_.k_pool, st_.v_pool, st_.page_table, step + t * 4, kcur_ + t * NKV * HD,
                                   vcur_ + t * NKV * HD, s, cs, &st_.host);
            }
        g_mp.stamp(4, cs);
    } catch (const std::exception& e) {
        err = std::string("mtp: ") + e.what();
        return false;
    }
    return true;
}

void MtpDrafter::norm_rope(float* data, const float* gamma, int rows, int cols, const int32_t* p, cudaStream_t cs) {
    using namespace slender::kernels;
    const QsaShapes s = shapes_of(*g_);
    native_qsa_rms_norm_weighted(data, gamma, data, cols, rows, EPS, cs);
    if (native_rope_enabled()) native_rope_apply(data, data, rows, cols, (int) s.n_rot, rope_scaling(), p, cs);
    else rope_neox_apply(data, data, rows, cols, (int) s.n_rot, st_.cos_tab, st_.sin_tab, p, cs);
}

bool MtpDrafter::record_rest(int step_row, cudaStream_t cs, std::string& err) {
    using namespace slender::kernels;
    if (!decode_ready(err)) return false;   // this is the 512 experts' only reader
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const int T = 1;
    const int64_t N = g.n_embd, HC = g.hc, K = ss.k, NH = g.n_head, HD = g.head_dim;
    const QsaShapes s = shapes_of(g);
    const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    const int32_t* step = step_ + step_row * 4;
    const int32_t* pos = pos_ + step_row * NH;
    // --mtp-q4: the q and o projections' format and weights (Q8_0 unless the Q4_0 copies exist)
    int wt_q_proj, wt_o_proj;
    const void* wp_q_proj = wq("self_attn.q_proj.weight", wt_q_proj);
    const void* wp_o_proj = wq("self_attn.o_proj.weight", wt_o_proj);
    const bool fuse_nr = native_rope_enabled() && native_norm_rope_usable((int) HD, (int) s.n_rot);   // #783 PR-f
    try {
        // ---- dense attention over every cell
        if (mtp_mmvq_il_on() && native_mmvq_il_supported(wt_q_proj, T, (int) (NH * 2 * HD)))
            native_mmvq_il(wt_q_proj, wp_q_proj, xq_, xq_, qfull_, (int) N, (int) (NH * 2 * HD), T, cs);
        else
            native_mmvq(wt_q_proj, wp_q_proj, xq_, qfull_, (int) N, (int) (NH * 2 * HD), T, cs);
        // all T tokens' q rows at once (the rows of token t sit at pos[t * NH ..], so row r reads pos[r])
        if (fuse_nr) {
            native_qsa_rms_norm_rope(qfull_, (int) (2 * HD), f32("self_attn.q_norm.weight"), qcur_, (int) (T * NH),
                                     (int) HD, (int) s.n_rot, EPS, rope_scaling(), pos, cs);
        } else {
            if (cudaMemcpy2DAsync(qcur_, (size_t) HD * 4, qfull_, (size_t) HD * 2 * 4, (size_t) HD * 4,
                                  (size_t) (T * NH), cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                err = "mtp: q split failed";
                return false;
            }
            norm_rope(qcur_, f32("self_attn.q_norm.weight"), (int) (T * NH), (int) HD, pos, cs);
        }
        if (st_.kv_rot) fwht256_inplace_cuda(qcur_, (int64_t) T * NH, cs);
        g_mp.stamp(5, cs);
        const QsaAttnPools pools = qsa_attn_pools(st_);
        if (floor_on_ && m_floor_ != nullptr)   // KVA: the window (or every cell) from the first real draft cell on
            window_ids_floor(const_cast<int32_t*>(step), T, window_ > 0 ? (int) window_ : 0x7fffffff, ident_, cap_, m_floor_, cs);
        else if (window_ > 0) window_ids(const_cast<int32_t*>(step), T, (int) window_, ident_, cap_, cs);
        else if (ident_shared_mutable_) window_ids(const_cast<int32_t*>(step), T, (int) cap_, ident_, cap_, cs);
        // SLENDER_QSA_SPLIT_ATTN=1: the draft layer's attention over its window, split the same way
        static const bool split_attn = [] { const char* v = std::getenv("SLENDER_QSA_SPLIT_ATTN"); return v != nullptr && std::atoi(v) != 0; }();
        if (!(split_attn && qsa_decode_attn_split(qcur_, pools, ident_, step, cap_, s, attn_scratch_, (uint64_t) attn_scratch_floats_, attn_, T, cs)))
        qsa_decode_attn_batch(qcur_, pools, ident_, step, cap_, s, attn_scratch_, attn_, T, cs);
        if (st_.kv_rot) fwht256_inplace_cuda(attn_, (int64_t) T * NH, cs);
        g_mp.stamp(6, cs);
        native_qsa_gate_apply(attn_, qfull_, attn32_, (int) (T * NH), (int) HD, cs);
        native_quantize_q8_1(attn32_, xq_, (int) (NH * HD), T, cs);
        if (mtp_mmvq_il_on() && native_mmvq_il_supported(wt_o_proj, T, (int) N))
            native_mmvq_il(wt_o_proj, wp_o_proj, xq_, xq_, bo_, (int) (NH * HD), (int) N, T, cs);
        else
            native_mmvq(wt_o_proj, wp_o_proj, xq_, bo_, (int) (NH * HD), (int) N, T, cs);
        g_mp.stamp(7, cs);
        // ---- the MLP hyper-connection (the attention write folded in)
        const bool qfuse_hc = mtp_qfuse_hc_on();
        const bool fused_gr_ok = fused_gr_supported(g.n_embd, g.hc, g.hc_lr);
        bool q8_mlp = false;
        if (fused_gr_ok) {
            const uint8_t* const q8_dn = (const uint8_t*) q8("mlp_hyper_connection.input_mix_weight_down.weight");
            const uint8_t* const q8_up = (const uint8_t*) q8("mlp_hyper_connection.input_mix_weight_up.weight");
            const bool use_q8 = q8_dn != nullptr && q8_up != nullptr;
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = true;
                fa[t].bo_prev = bo_ + t * N; fa[t].inj_prev = inj_ + t * HC;
                fa[t].w_norm = f32("mlp_hyper_connection.hc_norm.weight");
                if (use_q8) {
                    fa[t].q8_down = q8_dn;
                    fa[t].q8_up = q8_up;
                } else {
                    fa[t].w_down = bf16("mlp_hyper_connection.input_mix_weight_down.weight");
                    fa[t].w_up = bf16("mlp_hyper_connection.input_mix_weight_up.weight");
                }
                fa[t].w_inject = bf16("mlp_hyper_connection.block_inject_weight.weight");
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
                fa[t].inject_out = inj2_ + t * HC; fa[t].mixed = mixed_ + t * N;
                fa[t].n_embd = (int) g.n_embd; fa[t].hc_lr = (int) g.hc_lr;
                if (qfuse_hc) fa[t].q8_mixed = (exp_fmt_ == 8 ? (uint8_t*) nat_xq_ : xq_) + (size_t) t * (N / 32) * 36;
            }
            q8_mlp = fused_gr_read_multi(fa, T, xn_, cs);
        } else {
            for (int t = 0; t < T; ++t) {
                gr_write(R_ + (size_t) t * HC * N, bo_ + t * N, inj_ + t * HC, gs, R_ + (size_t) t * HC * N, cs);
                gr_read(R_ + (size_t) t * HC * N, f32("mlp_hyper_connection.hc_norm.weight"),
                        bf16("mlp_hyper_connection.input_mix_weight_down.weight"),
                        bf16("mlp_hyper_connection.input_mix_weight_up.weight"),
                        bf16("mlp_hyper_connection.block_inject_weight.weight"), EPS, gs, own_gr_,
                        mixed_ + t * N, inj2_ + t * HC, cs);
            }
        }
        g_mp.stamp(8, cs);
        // ---- MoE: router, the resident experts, the shared expert (on a branch beside them on CUDA), the
        // combine, the write.  For native routed experts (exp_fmt_ == 8), quantize mixed_ ONCE into nat_xq_
        // before sh_fork_ so BOTH shared_expert_multi (read-only x_q8_1_ready; writes SwiGLU q8_1 into disjoint xq_)
        // and native_expert_grouped share the exact same Q8_1 image with zero data race and zero duplicate quantize.
        if (exp_fmt_ == 8 && !q8_mlp) native_quantize_q8_1(mixed_, nat_xq_, (int) N, T, cs);
        NativeSharedWeights nsw;
        nsw.gate_data = wq("mlp.shared_expert.gate_proj.weight", nsw.gate_type);
        nsw.up_data = wq("mlp.shared_expert.up_proj.weight", nsw.up_type);
        nsw.down_data = wq("mlp.shared_expert.down_proj.weight", nsw.down_type);
        nsw.q8_1 = xq_;   // disjoint from nat_xq_ / hit_xq_; written only on sh_cs before sh_join_
        const void* const sh_x_q8_1 = exp_fmt_ == 8 ? (const void*) nat_xq_
                                                    : ((q8_mlp && T == 1) ? (const void*) xq_ : nullptr);
        nsw.x_q8_1 = sh_x_q8_1;
        const SForm none{};
        const bool need_bf16_x = !shared_expert_native_bf16_enabled();
        const bool fuse_head_gr = mtp_fuse_head_gr_on() && fused_gr_ok;
        const bool head_mix_multi_on = mtp_head_mix_multi_on() && fused_gr_ok;
        // the shared expert only reads mixed_ / sh_x_q8_1 and writes shared_: a branch beside the router and the routed
        // experts, joined before the combine (CUDA; HIP keeps one stream: SLENDER_MTP_SHARED_BRANCH=0 does too)
        static const bool branch_on = [] {
#if defined(SLENDER_USE_HIP)
            return false;
#else
            const char* v = std::getenv("SLENDER_MTP_SHARED_BRANCH");
            return v == nullptr || std::atoi(v) != 0;
#endif
        }();
        cudaStream_t sh_cs = cs;
        if (branch_on) {
            if (cudaEventRecord(sh_fork_, cs) != cudaSuccess || cudaStreamWaitEvent(side_, sh_fork_, 0) != cudaSuccess) {
                err = "mtp: the shared expert's branch";
                return false;
            }
            sh_cs = side_;
        }
        const int64_t sh_ff = g.n_ff_shexp > 0 ? g.n_ff_shexp : g.n_ff;
        uint8_t* const sh_p = (uint8_t*) sh_scratch_;
        const uint64_t sh_a = ((uint64_t) sh_ff * 4 + 15) & ~15ull;
        const uint64_t sh_q0 = ((uint64_t) (sh_ff / 32) * 34 + 15) & ~15ull;
        const uint64_t sh_qk = ((uint64_t) (sh_ff / 256) * 292 + 15) & ~15ull;
        float* const sh_gate = (float*) sh_p;
        float* const sh_up = (float*) (sh_p + sh_a);
        float* const sh_g = (float*) (sh_p + sh_a * 2 + sh_q0 + sh_qk);
        const bool use_sh_multi = mtp_shared_multi_on();
        const bool defer_sh_gate =
            use_sh_multi && native_moe_combine_enabled() && shared_expert_native_bf16_enabled() && K >= 1 && K <= 15;
        auto shared_rows = [&]() {
            if (use_sh_multi) {
                if (need_bf16_x) f32_to_bf16_bulk(mixed_, x_bf16_, (int64_t) T * N, sh_cs);
                if (defer_sh_gate)
                    bf16_gemv_fp32_mmvf(mixed_, bf16("mlp.shared_expert_gate.weight"), sh_g, (int) N, 1, sh_cs);
                shared_expert_multi(T, mixed_, x_bf16_, nsw, bf16("mlp.shared_expert_gate.weight"), sh_gate, sh_up,
                                    sh_g, shared_, N, sh_ff, sh_cs, sh_x_q8_1, (defer_sh_gate ? 1 : 0) | 2);
            } else {
                for (int t = 0; t < T; ++t) {
                    if (need_bf16_x) f32_to_bf16_bulk(mixed_ + t * N, x_bf16_, N, sh_cs);
                    shared_expert(nullptr, nullptr, x_bf16_, none, nullptr, nullptr, nullptr, none, nullptr, nullptr,
                                  nullptr, none, nullptr, nullptr, nullptr, bf16("mlp.shared_expert_gate.weight"),
                                  sh_scratch_, shared_ + t * N, N, sh_ff, 32, sh_cs, mixed_ + t * N, &nsw);
                }
            }
        };
        if (branch_on) {
            shared_rows();
            if (cudaEventRecord(sh_join_, side_) != cudaSuccess) { err = "mtp: the shared expert's branch"; return false; }
        }
        // #783 PR-c (stuchapin909): a multi-token window routes in two launches (one router GEMV reading the weight once,
        // one top-k over all rows - each row bitwise the single-token call) and combines in one.
        // Uses native_router_topk_plan on CUDA when all experts are resident (always true for MTP) and no residency
        // override is active, collapsing topk + moe_group_resident into one 0-ULP 1-CTA launch.
        const bool has_rr = (rr_res_ != nullptr && rr_margin_ > 0.0f);
        const bool fast_router = native_router_enabled() && native_router_topk_supported((int) g.n_expert, (int) K);
        const bool use_fused_router_plan =
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
            mtp_fuse_router_plan_on() && !has_rr && native_router_enabled() &&
            native_router_topk_plan_supported((int) g.n_expert, (int) K) &&
            res_ident_ != nullptr && plan_ != nullptr;
#else
            false;
#endif
        unsigned long long* e_ptr = grp_ptr_;
        int32_t* e_start = grp_start_;
        int32_t* e_counts = grp_counts_;
        int32_t* e_dst = hit_dst_;
        int32_t* e_tok = hit_slot_;
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
        if (use_fused_router_plan) {
            if (T > 1)
                bf16_gemv_fp32_mmvf_multi(mixed_, N, bf16("mlp.gate.weight"), logits_, g.n_expert, (int) N,
                                          (int) g.n_expert, T, cs);
            else
                bf16_gemv_fp32_mmvf(mixed_, bf16("mlp.gate.weight"), logits_, (int) N, (int) g.n_expert, cs);
            native_router_topk_plan(logits_, ids_, w_, (int) g.n_expert, (int) K, T, res_ident_, experts_, nullptr,
                                    (long long) blob_bytes_, plan_, (long long) (T * K), cs, nullptr);
            mtp_plan_unpack(plan_, (int64_t) (T * K), e_ptr, e_start, e_counts, e_dst, e_tok);
            g_mp.stamp(9, cs);
        } else
#endif
        {
            if (T > 1 && fast_router) {
                bf16_gemv_fp32_mmvf_multi(mixed_, N, bf16("mlp.gate.weight"), logits_, g.n_expert, (int) N,
                                          (int) g.n_expert, T, cs);
                native_router_topk(logits_, ids_, w_, (int) g.n_expert, (int) K, T, cs);
            } else {
                for (int t = 0; t < T; ++t) {
                    bf16_gemv_fp32_mmvf(mixed_ + t * N, bf16("mlp.gate.weight"), logits_ + t * g.n_expert, (int) N,
                                        (int) g.n_expert, cs);
                    if (fast_router)
                        native_router_topk(logits_ + t * g.n_expert, ids_ + t * K, w_ + t * K, (int) g.n_expert,
                                           (int) K, 1, cs);
                    else
                        router_top10(logits_ + t * g.n_expert, 1, (int) g.n_expert, (int) K, ids_ + t * K, w_ + t * K,
                                     cs);
                }
            }
            if (has_rr) {
                if (g.n_expert == 512 && K == 10) {
                    try {
                        native_route_resident(logits_, ids_, w_, rr_res_, T, rr_margin_, rr_lo_, rr_hi_, nullptr, cs);
                    } catch (const std::exception& e) { err = std::string("mtp route-resident: ") + e.what(); return false; }
                } else if (T == 1 && native_router_topk_supported((int) g.n_expert, (int) K) &&
                           g.n_expert < 512 && K < 10 && g.n_expert + (10 - K) <= 512) {
                    const int eff_lo = std::max(0, rr_lo_);
                    const int eff_hi = std::min(rr_hi_, (int) K - 1);
                    if (eff_lo <= eff_hi) {
                        const RrPadBuf pad = rr_pad_get(this);
                        if (pad.base != nullptr) {
                            try {
                                if (cudaMemcpyAsync(pad.logits, logits_, (size_t) g.n_expert * sizeof(float), cudaMemcpyDeviceToDevice, cs) != cudaSuccess ||
                                    cudaMemcpyAsync(pad.res, rr_res_, (size_t) g.n_expert * sizeof(int32_t), cudaMemcpyDeviceToDevice, cs) != cudaSuccess ||
                                    cudaMemcpyAsync(pad.ids, ids_, (size_t) K * sizeof(int32_t), cudaMemcpyDeviceToDevice, cs) != cudaSuccess ||
                                    cudaMemcpyAsync(pad.w, w_, (size_t) K * sizeof(float), cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                                    err = "mtp route-resident: staging copy failed";
                                    return false;
                                }
                                native_route_resident(pad.logits, pad.ids, pad.w, pad.res, T, rr_margin_, eff_lo, eff_hi, nullptr, cs);
                                if (cudaMemcpyAsync(ids_, pad.ids, (size_t) K * sizeof(int32_t), cudaMemcpyDeviceToDevice, cs) != cudaSuccess ||
                                    cudaMemcpyAsync(w_, pad.w, (size_t) K * sizeof(float), cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                                    err = "mtp route-resident: writeback copy failed";
                                    return false;
                                }
                            } catch (const std::exception& e) { err = std::string("mtp route-resident: ") + e.what(); return false; }
                        }
                    }
                }
            }
            g_mp.stamp(9, cs);
            moe_group_resident(ids_, (int) (T * K), (int) K, experts_, (int64_t) blob_bytes_, grp_ptr_,
                               grp_start_, grp_counts_, hit_dst_, hit_slot_, cs);
        }
        if (exp_fmt_ == 8) {   // DRAFT-QUANT: native draft experts (reuses nat_xq_ quantized once before sh_fork_)
            const slender::kernels::NativeExpertLayout& nl = nat_l_;
            slender::kernels::native_expert_grouped(nl, e_ptr, e_start, e_counts, e_dst, e_tok, (int64_t) T * K,
                                                   (int64_t) T * K, nat_xq_, nat_scratch_, parts_, cs);
        } else {
            quantize_q8_0_scaled(mixed_, hit_xq_, hit_xs_, (int64_t) T * N, cs);
            moe_grouped_s2(e_ptr, e_start, e_counts, e_dst, e_tok, (int64_t) T * K, (int64_t) T * K, hit_xq_,
                           hit_xs_, hit_scratch_, parts_, cs);
        }
        g_mp.stamp(10, cs);
        if (branch_on) {
            if (cudaStreamWaitEvent(cs, sh_join_, 0) != cudaSuccess) { err = "mtp: the shared expert's join"; return false; }
        } else {
            shared_rows();
        }
        g_mp.stamp(11, cs);
        static const bool no_multi_gr = [] {   // #783 PR-g: SLENDER_NO_MULTI_GR=1 keeps the per-token GR calls
            const char* v = std::getenv("SLENDER_NO_MULTI_GR");
            return v != nullptr && v[0] != '\0' && v[0] != '0';
        }();
        if (defer_sh_gate) {
            native_moe_combine_multi_hits_gated(parts_, w_, shared_, sh_g, y_, N, K, T, cs);
            if (!fuse_head_gr && no_multi_gr)
                for (int t = 0; t < T; ++t)
                    gr_write(R_ + (size_t) t * HC * N, y_ + t * N, inj2_ + t * HC, gs, R_ + (size_t) t * HC * N, cs);
        } else {
            for (int t = 0; t < T; ++t) {
                if (!(T > 1 && native_moe_combine_enabled())) {
                    if (native_moe_combine_enabled())
                        native_moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, shared_ + t * N, y_ + t * N, N, K, cs);
                    else
                        moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, shared_ + t * N, y_ + t * N, N, K, cs);
                }
                if (!fuse_head_gr && no_multi_gr)
                    gr_write(R_ + (size_t) t * HC * N, y_ + t * N, inj2_ + t * HC, gs, R_ + (size_t) t * HC * N, cs);
            }
            if (T > 1 && native_moe_combine_enabled())
                native_moe_combine_multi(parts_, w_, shared_, y_, N, K, T, cs);
        }
        // #783 PR-g (stuchapin909): the T residual writes in one launch (each token's R, block output and injection are
        // its own, so doing them after the loop changes nothing)
        if (!fuse_head_gr && !no_multi_gr)
            gr_write_multi(R_, y_, inj2_, gs, R_, T, cs);
        g_mp.stamp(12, cs);
        // ---- the final mixer and the main model's head
        bool q8_head = false;
        const uint8_t* const mix_q8_dn = (const uint8_t*) q8("hyper_connection_mixer.input_mix_weight_down.weight");
        const uint8_t* const mix_q8_up = (const uint8_t*) q8("hyper_connection_mixer.input_mix_weight_up.weight");
        const bool mix_use_q8 = mix_q8_dn != nullptr && mix_q8_up != nullptr;
        if (fuse_head_gr) {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = true;
                fa[t].bo_prev = y_ + t * N; fa[t].inj_prev = inj2_ + t * HC;
                fa[t].w_norm = f32("hyper_connection_mixer.hc_norm.weight");
                if (mix_use_q8) {
                    fa[t].q8_down = mix_q8_dn;
                    fa[t].q8_up = mix_q8_up;
                } else {
                    fa[t].w_down = bf16("hyper_connection_mixer.input_mix_weight_down.weight");
                    fa[t].w_up = bf16("hyper_connection_mixer.input_mix_weight_up.weight");
                }
                fa[t].w_inject = nullptr;
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
                fa[t].inject_out = dummy_inj_; fa[t].mixed = sample_ + t * N;
                fa[t].n_embd = (int) g.n_embd; fa[t].hc_lr = (int) g.hc_lr;
                if (qfuse_hc) fa[t].q8_mixed = xq_ + (size_t) t * (N / 32) * 36;
            }
            q8_head = fused_gr_read_multi(fa, T, xn_, cs);
        } else if (head_mix_multi_on || (fused_gr_ok && mix_use_q8)) {
            // the window's rows in one read (SLENDER_HEAD_MIX_MULTI=0 keeps gr_read per row when BF16): bitwise the same sums
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = false;
                fa[t].w_norm = f32("hyper_connection_mixer.hc_norm.weight");
                if (mix_use_q8) {
                    fa[t].q8_down = mix_q8_dn;
                    fa[t].q8_up = mix_q8_up;
                } else {
                    fa[t].w_down = bf16("hyper_connection_mixer.input_mix_weight_down.weight");
                    fa[t].w_up = bf16("hyper_connection_mixer.input_mix_weight_up.weight");
                }
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC; fa[t].mixed = sample_ + t * N;
                fa[t].n_embd = (int) g.n_embd; fa[t].hc_lr = (int) g.hc_lr;
                if (qfuse_hc) fa[t].q8_mixed = xq_ + (size_t) t * (N / 32) * 36;
            }
            q8_head = fused_gr_read_multi(fa, T, xn_, cs);
        } else {
            for (int t = 0; t < T; ++t)
                gr_read(R_ + (size_t) t * HC * N, f32("hyper_connection_mixer.hc_norm.weight"),
                        bf16("hyper_connection_mixer.input_mix_weight_down.weight"),
                        bf16("hyper_connection_mixer.input_mix_weight_up.weight"), nullptr, EPS, gs, own_gr_,
                        sample_ + t * N, dummy_inj_, cs);
        }
        g_mp.stamp(13, cs);
        if (!q8_head) native_quantize_q8_1(sample_, xq_, (int) N, T, cs);
#if !defined(SLENDER_GPU_METAL)
        if (dscreen_ != nullptr && !coupled_rec_) {
            mtp_screen_top1_mapped(dscreen_, head_->weights(), xq_, (int) N, n_dvocab_, n_vocab_, dscreen_k_, dvocab_,
                                   head_->bitplane_inplace(), !map_in_select_rec_, dscreen_scr_, out_ids_,
                                   skip_prob_rec_ ? nullptr : probs_, cs);
            g_mp.stamp(14, cs);
            g_mp.stamp(15, cs);
            return true;
        }
#endif
        const bool has_dhead = dhead_ != nullptr;
        const bool has_dvocab = dvocab_ != nullptr;
        const int64_t nv = has_dhead ? n_dvocab_ : n_vocab_;
        const int htype = has_dhead ? dhead_type_ : head_->type();
        const void* const hweights = has_dhead ? dhead_ : head_->weights();
        if (!has_dhead && head_->bitplane_inplace()) {
            q80_bp_mmvq_inplace(hweights, xq_, head_logits_, (int) N, (int) nv, T, cs);
        } else if (mtp_mmvq_il_on() && native_mmvq_il_supported(htype, T, (int) nv)) {
            uint8_t* const xil = xq_ + mtp_xq_il_offset(g);
            if (T >= 2) native_q8_1_interleave(xq_, xil, (int) N, T, cs);
            native_mmvq_il(htype, hweights, xq_, T >= 2 ? xil : xq_, head_logits_, (int) N, (int) nv, T, cs);
        } else {
            native_mmvq(htype, hweights, xq_, head_logits_, (int) N, (int) nv, T, cs);
        }
        g_mp.stamp(14, cs);
        if (coupled_rec_) {
            // coupled draft sampling: the target's chain and Philox draw for the row that will verify this draft
            // (counter = this cell + 1, from its step record), penalties over the ring; T == 1 (full layer)
            if (m_q_ != nullptr)   // SLENDER_SPEC_PROB: a draw from q with its own stream, and q's list for the verifier
                spec_draft_sample(head_logits_, (int) nv, has_dvocab ? dvocab_ : nullptr, has_dvocab ? dinv_ : nullptr, (int) n_vocab_,
                                  cparams_, cring_, kCoupledHistCap, coupled_j_, step, cscratch_, out_ids_, probs_, m_q_,
                                  spec_gate_pick(), spec_draft_temp_scale(), cs);
            else
                coupled_draft_sample(head_logits_, (int) nv, has_dvocab ? dvocab_ : nullptr, has_dvocab ? dinv_ : nullptr, (int) n_vocab_,
                                     cparams_, cring_, kCoupledHistCap, coupled_j_, step, cscratch_, out_ids_, probs_, cs);
            return true;
        }
        if (argmax_rows_wanted()) {
            argmax_rows(head_logits_, T, (int) nv, arg_scratch_, out_ids_, cs);
        } else {
            SamplerParams sp;
            sp.greedy = true;
            sp.temperature = 0.0f;
            sample_tokens(head_logits_, T, (int) nv, nullptr, 0, sp, out_ids_, cs);
        }
        if (!skip_prob_rec_) {
            if (multi_block_head_ops()) row_top_prob_split(head_logits_, T, (int) nv, out_ids_, probs_, top_scratch_, cs);
            else row_top_prob(head_logits_, T, (int) nv, out_ids_, probs_, cs);
        }
        if (has_dvocab && !map_in_select_rec_) map_ids(out_ids_, dvocab_, T, cs);
        g_mp.stamp(15, cs);
    } catch (const std::exception& e) {
        err = std::string("mtp: ") + e.what();
        return false;
    }
    return true;
}

namespace {
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
bool graph_leaf_nodes(cudaGraph_t g, std::vector<cudaGraphNode_t>& leaves) {
    leaves.clear();
    size_t nn = 0;
    if (cudaGraphGetNodes(g, nullptr, &nn) != cudaSuccess) return false;
    if (nn == 0) return true;
    std::vector<cudaGraphNode_t> nodes(nn);
    if (cudaGraphGetNodes(g, nodes.data(), &nn) != cudaSuccess) return false;
    for (size_t i = 0; i < nn; ++i) {
        size_t ndep = 0;
#if CUDART_VERSION >= 13000
        if (cudaGraphNodeGetDependentNodes(nodes[i], nullptr, nullptr, &ndep) != cudaSuccess) return false;
#else
        if (cudaGraphNodeGetDependentNodes(nodes[i], nullptr, &ndep) != cudaSuccess) return false;
#endif
        if (ndep == 0) leaves.push_back(nodes[i]);
    }
    return true;
}
#endif

bool finish_capture(cudaStream_t cs, bool ok, cudaGraphExec_t& exec, const char* what, std::string& err) {
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    cudaGraphExec_t got = nullptr;   // (a failed instantiate leaves nothing in the member)
    const cudaError_t ie = ce != cudaSuccess ? ce : cudaGraphInstantiate(&got, graph, 0);
    if (ie != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("mtp: ") + what + " capture: " + cudaGetErrorString(ie);   // the status that failed
        return false;
    }
    exec = got;
    mtp_list_nodes(graph, what);
    cudaGraphDestroy(graph);
    // an explicit upload: the first launch's implicit one blocked behind a device-side spin (verify.cpp); only a warm-up,
    // so a failure (no VRAM left) is cleared and the first launch uploads it
    if (cudaGraphUpload(exec, cs) != cudaSuccess || cudaStreamSynchronize(cs) != cudaSuccess) (void) cudaGetLastError();
    return true;
}
}  // namespace

bool MtpDrafter::capture_prefill(int T, std::string& err) {
    if (prefill_exec_[T]) return true;
    if (!sync_if_busy(err)) return false;
    using namespace slender::kernels;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp: begin capture"; return false; }
    const MappedCopy in[4] = {{tok_, m_tok_, T}, {step_, m_step_, (int64_t) T * 4},
                              {pos_, m_pos_, (int64_t) T * g_->n_head},
                              {kpos_, m_kpos_, (int64_t) T * g_->n_head_kv}};
    copy_from_mapped_multi(in, 4, cs_);
    const bool ok = record_forward(T, -1, cs_, err);   // K/V only, rows [0, T)
    const bool done = finish_capture(cs_, ok, prefill_exec_[T], "prefill", err);
    cs_busy_ = false;
    return done;
}

bool MtpDrafter::capture_prefill_dev(int T, std::string& err) {
    if (prefill_dev_exec_[T]) return true;
    if (!sync_if_busy(err)) return false;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp: begin capture"; return false; }
    const bool ok = record_forward(T, -1, cs_, err);   // K/V only, rows [0, T); tok_/step_/pos_ filled before launch
    const bool done = finish_capture(cs_, ok, prefill_dev_exec_[T], "prefill (device inputs)", err);
    cs_busy_ = false;
    return done;
}

bool MtpDrafter::capture_round(int T, bool coupled, std::string& err) {
    cudaGraphExec_t& exec = coupled ? round_exec_c_[T] : round_exec_[T];
    if (exec) return true;
    if (!sync_if_busy(err)) return false;
    using namespace slender::kernels;
    const int64_t HCN = g_->hc * g_->n_embd;
    g_mp.init();   // (its allocation before the capture)
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp: begin capture"; return false; }
    g_mp.base = 0;
    bool ok = true;
    // coupled: the request's chain and the penalty history's base, for this round's drafts
    if (coupled) coupled_draft_stage(m_cparams_, m_chist_, cparams_, cring_, kCoupledHistCap, cs_);
    // the catch-up: the layer's front for the window's T cells (their K/V), then its rest for row a only, on row
    // a's intermediates copied to row 0, at the cell the host staged in step row 2*max_t - 1; the draft chain is
    // one graph per step (`capture_step`) so the host can stop it when a draft is unlikely
    const int ra = 2 * max_t_ - 1;
    const int64_t N = g_->n_embd, NH = g_->n_head, NKV = g_->n_head_kv;
    // the draft round's eight inputs in one launch (SLENDER_MTP_MULTI_COPY=0 keeps the separate copies)
    const MappedCopy in[8] = {{tok_, m_tok_, T}, {step_, m_step_, (int64_t) 2 * T * 4}, {pos_, m_pos_, 2 * T * NH},
                              {kpos_, m_kpos_, (int64_t) 2 * T * NKV}, {row_, m_row_, 2}, {Rin_, window_R_, T * HCN},
                              {step_ + ra * 4, m_step_ + ra * 4, 4}, {pos_ + ra * NH, m_pos_ + ra * NH, NH}};
    copy_from_mapped_multi(in, 8, cs_);
    ok = record_front(T, 0, cs_, err);
    const bool fold_map =
#if !defined(SLENDER_GPU_METAL)
        !coupled;
#else
        false;
#endif
    if (ok) {
        if (T > 1) {
            copy_row_to_first(row_, R_, HCN, inj_, g_->hc, mixed_, N, cs_);
            native_quantize_q8_1(mixed_, xq_, (int) N, 1, cs_);
        }
        coupled_rec_ = coupled;
        coupled_j_ = 0;
        skip_prob_rec_ = false;
        map_in_select_rec_ = fold_map;
        ok = record_rest(ra, cs_, err);
        coupled_rec_ = false;
        map_in_select_rec_ = false;
    }
    if (ok) {
#if !defined(SLENDER_GPU_METAL)
        if (fold_map)
            mtp_select(R_, HCN, out_ids_, row_ + 1, Rin_, tok_, m_out_, 0, cs_, probs_, m_prob_, dvocab_);
        else
#endif
            mtp_select(R_, HCN, out_ids_, row_ + 1, Rin_, tok_, m_out_, 0, cs_, probs_, m_prob_);
    }
    if (ok) g_mp.stamp(16, cs_);
    g_mp.base = -1;
    if (ok && force_on_ && !coupled) force_token(tok_, m_force_, 0, cs_);   // chain_launch: step 1's input
    const bool done = finish_capture(cs_, ok, exec, coupled ? "round (coupled)" : "round", err);
    cs_busy_ = false;
    if (done && head_ != nullptr) {
        head_bp_captured_ = head_->bitplane_inplace();
        head_graphs_valid_ = true;
    }
    return done;
}

// Chain step j (1..max_t-2): one row at the cell staged in step row `max_t + j - 1`, from the previous step's
// residual and token (left in Rin_[0] / tok_[0] by mtp_select); draft j and its probability to the mapped outputs.
bool MtpDrafter::capture_step(int j, bool coupled, std::string& err) {
    cudaGraphExec_t& exec = coupled ? step_exec_c_[j] : step_exec_[j];
    if (exec) return true;
    if (!sync_if_busy(err)) return false;
    using namespace slender::kernels;
    const int64_t HCN = g_->hc * g_->n_embd;
    const int row = max_t_ + j - 1;
    g_mp.init();
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp: begin capture"; return false; }
    const MappedCopy in[2] = {{step_ + row * 4, m_step_ + row * 4, 4},
                              {pos_ + row * g_->n_head, m_pos_ + row * g_->n_head, g_->n_head}};
    copy_from_mapped_multi(in, 2, cs_);
    const bool fold_map =
#if !defined(SLENDER_GPU_METAL)
        !coupled;
#else
        false;
#endif
    coupled_rec_ = coupled;
    coupled_j_ = j;
    skip_prob_rec_ = false;
    map_in_select_rec_ = fold_map;
    g_mp.base = j < kMpGraphs ? j : -1;
    bool ok = record_forward(1, row, cs_, err);
    coupled_rec_ = false;
    map_in_select_rec_ = false;
    if (ok) {
#if !defined(SLENDER_GPU_METAL)
        if (fold_map)
            mtp_select(R_, HCN, out_ids_, row_ + 1, Rin_, tok_, m_out_, j, cs_, probs_, m_prob_, dvocab_);
        else
#endif
            mtp_select(R_, HCN, out_ids_, row_ + 1, Rin_, tok_, m_out_, j, cs_, probs_, m_prob_);
    }
    if (ok) g_mp.stamp(16, cs_);
    g_mp.base = -1;
    if (ok && force_on_ && !coupled) force_token(tok_, m_force_, j, cs_);   // chain_launch: step j+1's input
    const bool done = finish_capture(cs_, ok, exec, coupled ? "step (coupled)" : "step", err);
    cs_busy_ = false;
    if (done && head_ != nullptr) {
        head_bp_captured_ = head_->bitplane_inplace();
        head_graphs_valid_ = true;
    }
    return done;
}

// Single-launch chained graph (SLENDER_MTP_CHAIN_GRAPH=1): catch-up over T rows + `steps` greedy draft steps
// (0..steps-1) captured back-to-back in ONE CUDA graph.  All step/pos/kpos rows (0..T-1 catch-up, ra = 2*max_t_-1
// draft 0, and max_t_+j-1 steps 1..steps-1) are disjoint and staged in a single 6-entry copy_from_mapped_multi.
// When `need_prob == false` (!has_gate && probs == nullptr), omits row_top_prob_split completely; when `need_prob == true`
// on CUDA >= 12.4 (SLENDER_MTP_COND_GRAPH=1), wraps steps 1..steps-1 in nested cudaGraphNodeTypeConditional (If) nodes
// keyed on `m_min_p_` (either scalar min_p or per-step/cumulative chain_rule_ thresholds) so early-stopped rounds skip
// unused draft steps on the GPU.
bool MtpDrafter::capture_chain(int T, int steps, bool need_prob, std::string& err) {
    if (T < 1 || T > max_t_ || steps < 2 || steps > kMaxChainGraphSteps) {
        err = "mtp: chain graph arguments out of range";
        return false;
    }
    cudaGraphExec_t& exec = need_prob ? chain_exec_[T][steps] : chain_exec_noprob_[T][steps];
    if (exec) return true;
    if (!sync_if_busy(err)) return false;
    using namespace slender::kernels;
    const int64_t HCN = g_->hc * g_->n_embd;
    const int64_t N = g_->n_embd, NH = g_->n_head, NKV = g_->n_head_kv;
    const int ra = 2 * max_t_ - 1;
    g_mp.init();   // (its allocation before the capture)
    const MappedCopy in[6] = {
        {tok_, m_tok_, T},
        {step_, m_step_, (int64_t) 2 * max_t_ * 4},
        {pos_, m_pos_, (int64_t) 2 * max_t_ * NH},
        {kpos_, m_kpos_, (int64_t) 2 * max_t_ * NKV},
        {row_, m_row_, 2},
        {Rin_, window_R_, T * HCN},
    };
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    if (need_prob && mtp_cond_graph_on() && cond_graph_ok_ && m_min_p_ != nullptr) {
        cudaGraph_t root_graph = nullptr;
        cudaGraphConditionalHandle cond_h[kMaxChainGraphSteps] = {};
        bool cond_setup_ok = cudaGraphCreate(&root_graph, 0) == cudaSuccess;
        for (int j = 1; cond_setup_ok && j < steps; ++j) {
            if (cudaGraphConditionalHandleCreate(&cond_h[j], root_graph, 0u, cudaGraphCondAssignDefault) != cudaSuccess)
                cond_setup_ok = false;
        }
        if (cond_setup_ok) {
            bool rec_ok = true;
            cudaGraph_t captured = nullptr;
            if (cudaStreamBeginCaptureToGraph(cs_, root_graph, nullptr, nullptr, 0,
                                              cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                cond_setup_ok = false;
            } else {
                g_mp.base = 0;
                copy_from_mapped_multi(in, 6, cs_);
                rec_ok = record_front(T, 0, cs_, err);
                if (rec_ok) {
                    if (T > 1) {
                        copy_row_to_first(row_, R_, HCN, inj_, g_->hc, mixed_, N, cs_);
                        native_quantize_q8_1(mixed_, xq_, (int) N, 1, cs_);
                    }
                    coupled_rec_ = false;
                    coupled_j_ = 0;
                    skip_prob_rec_ = false;
                    map_in_select_rec_ = true;
                    rec_ok = record_rest(ra, cs_, err);
                    map_in_select_rec_ = false;
                }
                if (rec_ok)
                    mtp_select(R_, HCN, out_ids_, row_ + 1, Rin_, tok_, m_out_, 0, cs_, probs_, m_prob_, dvocab_,
                               (unsigned long long) cond_h[1], m_min_p_);
                if (rec_ok) g_mp.stamp(16, cs_);
                if (cudaStreamEndCapture(cs_, &captured) != cudaSuccess) cond_setup_ok = false;
                g_mp.base = -1;
            }
            if (!rec_ok) {
                if (root_graph) cudaGraphDestroy(root_graph);
                return false;
            }
            cudaGraph_t parent_graph = root_graph;
            std::vector<cudaGraphNode_t> leaves;
            for (int j = 1; cond_setup_ok && j < steps; ++j) {
                if (!graph_leaf_nodes(parent_graph, leaves)) { cond_setup_ok = false; break; }
                cudaGraphNodeParams np{};
                np.type = cudaGraphNodeTypeConditional;
                np.conditional.handle = cond_h[j];
                np.conditional.type = cudaGraphCondTypeIf;
                np.conditional.size = 1;
                cudaGraphNode_t cnode = nullptr;
#if CUDART_VERSION >= 13000
                const cudaError_t add_e = cudaGraphAddNode(&cnode, parent_graph, leaves.empty() ? nullptr : leaves.data(),
                                                           nullptr, leaves.size(), &np);
#else
                const cudaError_t add_e = cudaGraphAddNode(&cnode, parent_graph, leaves.empty() ? nullptr : leaves.data(),
                                                           leaves.size(), &np);
#endif
                if (add_e != cudaSuccess ||
                    np.conditional.phGraph_out == nullptr || np.conditional.phGraph_out[0] == nullptr) {
                    cond_setup_ok = false;
                    break;
                }
                cudaGraph_t body = np.conditional.phGraph_out[0];
                if (cudaStreamBeginCaptureToGraph(cs_, body, nullptr, nullptr, 0,
                                                  cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                    cond_setup_ok = false;
                    break;
                }
                const int row = max_t_ + j - 1;
                coupled_rec_ = false;
                coupled_j_ = j;
                skip_prob_rec_ = false;
                map_in_select_rec_ = true;
                g_mp.base = j < kMpGraphs ? j : -1;
                rec_ok = record_forward(1, row, cs_, err);
                map_in_select_rec_ = false;
                if (rec_ok) {
                    const bool last = (j + 1 == steps);
                    mtp_select(last ? nullptr : R_, last ? 0 : HCN, out_ids_, row_ + 1, last ? nullptr : Rin_,
                               last ? nullptr : tok_, m_out_, j, cs_, probs_, m_prob_, dvocab_,
                               last ? 0ull : (unsigned long long) cond_h[j + 1], last ? nullptr : m_min_p_);
                }
                if (rec_ok) g_mp.stamp(16, cs_);
                if (cudaStreamEndCapture(cs_, &captured) != cudaSuccess) cond_setup_ok = false;
                g_mp.base = -1;
                if (!rec_ok) {
                    if (root_graph) cudaGraphDestroy(root_graph);
                    return false;
                }
                parent_graph = body;
            }
            if (cond_setup_ok) {
                cudaGraphExec_t got = nullptr;
                const cudaError_t ie = cudaGraphInstantiate(&got, root_graph, 0);
                if (ie == cudaSuccess) {
                    exec = got;
                    chain_exec_cond_[T][steps] = true;
                    char what[64];
                    std::snprintf(what, sizeof(what), "chain-cond (T=%d, steps=%d)", T, steps);
                    mtp_list_nodes(root_graph, what);
                    cudaGraphDestroy(root_graph);
                    if (cudaGraphUpload(exec, cs_) != cudaSuccess || cudaStreamSynchronize(cs_) != cudaSuccess)
                        (void) cudaGetLastError();
                    cs_busy_ = false;
                    if (head_ != nullptr) {
                        head_bp_captured_ = head_->bitplane_inplace();
                        head_graphs_valid_ = true;
                    }
                    return true;
                }
            }
        }
        if (root_graph) cudaGraphDestroy(root_graph);
        const cudaError_t ce = cudaGetLastError();
        cond_graph_ok_ = false;
        std::fprintf(stderr, "slenderengine mtp: conditional chain graph unavailable (%s); falling back to unconditional chain\n",
                     ce != cudaSuccess ? cudaGetErrorString(ce) : "unsupported");
    }
#endif
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "mtp: begin capture";
        return false;
    }
    g_mp.base = 0;
    copy_from_mapped_multi(in, 6, cs_);
    const bool fold_map =
#if !defined(SLENDER_GPU_METAL)
        true;
#else
        false;
#endif
    bool ok = record_front(T, 0, cs_, err);
    if (ok) {
        if (T > 1) {
            copy_row_to_first(row_, R_, HCN, inj_, g_->hc, mixed_, N, cs_);
            native_quantize_q8_1(mixed_, xq_, (int) N, 1, cs_);
        }
        coupled_rec_ = false;
        coupled_j_ = 0;
        skip_prob_rec_ = !need_prob;
        map_in_select_rec_ = fold_map;
        ok = record_rest(ra, cs_, err);
        skip_prob_rec_ = false;
        map_in_select_rec_ = false;
    }
    if (ok) {
        const float* const p_src = need_prob ? probs_ : nullptr;
        float* const p_dst = need_prob ? m_prob_ : nullptr;
#if !defined(SLENDER_GPU_METAL)
        mtp_select(R_, HCN, out_ids_, row_ + 1, Rin_, tok_, m_out_, 0, cs_, p_src, p_dst, dvocab_);
#else
        mtp_select(R_, HCN, out_ids_, row_ + 1, Rin_, tok_, m_out_, 0, cs_, p_src, p_dst);
#endif
    }
    if (ok) g_mp.stamp(16, cs_);
    for (int j = 1; ok && j < steps; ++j) {
        const int row = max_t_ + j - 1;
        coupled_rec_ = false;
        coupled_j_ = j;
        skip_prob_rec_ = !need_prob;
        map_in_select_rec_ = fold_map;
        g_mp.base = j < kMpGraphs ? j : -1;
        ok = record_forward(1, row, cs_, err);
        skip_prob_rec_ = false;
        map_in_select_rec_ = false;
        if (ok) {
            const bool last = (j + 1 == steps);
            const float* const p_src = need_prob ? probs_ : nullptr;
            float* const p_dst = need_prob ? m_prob_ : nullptr;
#if !defined(SLENDER_GPU_METAL)
            mtp_select(last ? nullptr : R_, last ? 0 : HCN, out_ids_, row_ + 1, last ? nullptr : Rin_,
                       last ? nullptr : tok_, m_out_, j, cs_, p_src, p_dst, dvocab_);
#else
            mtp_select(last ? nullptr : R_, last ? 0 : HCN, out_ids_, row_ + 1, last ? nullptr : Rin_,
                       last ? nullptr : tok_, m_out_, j, cs_, p_src, p_dst);
#endif
        }
        if (ok) g_mp.stamp(16, cs_);
    }
    g_mp.base = -1;
    char what[56];
    std::snprintf(what, sizeof(what), "chain%s (T=%d, steps=%d)", need_prob ? "" : "-noprob", T, steps);
    const bool done = finish_capture(cs_, ok, exec, what, err);
    cs_busy_ = false;
    if (done && head_ != nullptr) {
        head_bp_captured_ = head_->bitplane_inplace();
        head_graphs_valid_ = true;
    }
    return done;
}

void MtpDrafter::kv_restore(int64_t upto) {
    const OnDevice on_device(device_);
    if (st_.kv_mode != 2 || upto <= 0) return;
    // the ring's blocks below `upto`, from the host copy: a checkpoint resume may have left later cells in them
    const slender::kernels::QsaShapes s = shapes_of(*g_);
    const int64_t b1 = (upto + s.page_size - 1) / s.page_size, b0 = (std::max)(int64_t{0}, b1 - st_.n_slots);
    slender::kernels::kv_ring_restore(qsa_attn_pools(st_), st_.host, qsa_kv_format(st_), b0, b1, st_.n_slots, s, cs_);
    cudaStreamSynchronize(cs_);
    cs_busy_ = false;
}

bool MtpDrafter::prepare_prefill(std::string& err) {
    const OnDevice on_device(device_);
    if (!sync_if_busy(err)) return false;
    const int64_t per_row = 1 + 4 + g_->n_head + g_->n_head_kv;
    if (pf_cap_ < (int64_t) max_t_ * per_row) {
        if (pf_dev_) cudaFree(pf_dev_);
        pf_dev_ = nullptr;
        pf_cap_ = 0;
        if (cudaMalloc((void**) &pf_dev_, (size_t) (max_t_ * per_row) * sizeof(int32_t)) != cudaSuccess) {
            err = "mtp prefill: the input records do not fit";
            return false;
        }
        pf_cap_ = max_t_ * per_row;
    }
    for (int T = 1; T <= max_t_; ++T)
        if (!capture_prefill_dev(T, err)) return false;   // (SLENDER_MTP_PREFILL_SYNC's loop syncs anyway)
    return true;
}

// SLENDER_MTP_PREFILL_SYNC: the prompt pass's per-group loop (see MtpDrafter::prefill); HIP's default
static bool prefill_per_group_sync() {
    static const bool v = [] {
        if (const char* e = std::getenv("SLENDER_MTP_PREFILL_SYNC")) return std::atoi(e) != 0;
#if defined(SLENDER_USE_HIP)
        return true;
#else
        return false;
#endif
    }();
    return v;
}

bool MtpDrafter::reserve_prefill(int64_t n, std::string& err) {
    const OnDevice on_device(device_);
    if (!sync_if_busy(err)) return false;
    if (prefill_per_group_sync()) {
        for (int T = 1; T <= max_t_; ++T)
            if (!capture_prefill(T, err)) return false;
        return true;
    }
    if (!prepare_prefill(err)) return false;
    const int64_t per_row = 1 + 4 + g_->n_head + g_->n_head_kv;
    if (n <= 0) return true;
    // the records' pinned upload slots too (#1996's ring grows a slot at its first larger upload: a pinned free and
    // allocation, which take the driver's lock)
    if (!pf_ring_.reserve((size_t) (n * per_row) * sizeof(int32_t)))
        std::fprintf(stderr, "slenderengine mtp: the prompt records' pinned upload slots could not be reserved (they grow at "
                             "first use)\n");
    if (pf_cap_ >= n * per_row) return true;
    if (pf_dev_) cudaFree(pf_dev_);
    pf_dev_ = nullptr;
    pf_cap_ = 0;
    if (cudaMalloc((void**) &pf_dev_, (size_t) (n * per_row) * sizeof(int32_t)) != cudaSuccess) {
        err = "mtp prefill: the input records do not fit";
        return false;
    }
    pf_cap_ = n * per_row;
    return true;
}

bool MtpDrafter::prefill(const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err,
                         bool sync) {
#if defined(SLENDER_GPU_METAL)
    (void) R_rows; (void) sync;   // the rows are the decode window's own (the Metal drafter reads them in place)
    return slender::metal_engine::mtp_prefill(next_tokens, n, cell0, err);
#endif
    const OnDevice on_device(device_);
    if (!sync_if_busy(err)) return false;
    const Clock::time_point t0 = Clock::now();
    const int64_t HCN = g_->hc * g_->n_embd;
    // cells the window can never reach again need no K/V
    const int64_t first_needed = this->first_needed();
    // E-4: every group's token / step / position records uploaded at once; each group is then device copies and a
    // graph on the one stream, with a single sync at the end (a group of <= max_t rows used to be staged in mapped
    // memory and synced before the next: ~5,500 host round trips on a 32K prompt).  The same work in the same
    // order.  SLENDER_MTP_PREFILL_SYNC=1 keeps the old loop, =0 forces E-4.
    // HIP defaults to the old loop.  This pass runs whenever E-9 (Prefill::draft_kv) declines, which it does for the
    // drafter's ring (KV streaming, --kv-resident), and on gfx1201 / ROCm 7.2.4 the E-4 queue (a graph launch and four
    // device copies per group, ~2,000 groups per 8192-token chunk, no sync) sometimes never completes: the prompt hangs
    // in hipGraphLaunch or the final sync until the watchdog ends the engine.  R9700, full IQ3_XXS, --kv-resident
    // 32768, mixed load (chats, 32K and 7K prompts, deep follow-ups): E-4 hung in the first round on 2 of 2 tries,
    // the old loop ran 30 of 30 rounds clean, prompt speed unchanged.
    const bool per_group_sync = prefill_per_group_sync();
    const int64_t NHp = g_->n_head, NKVp = g_->n_head_kv, per_row = 1 + 4 + NHp + NKVp;
    if (!per_group_sync && n > 0) {
        if (pf_cap_ < n * per_row) {
            if (pf_dev_) cudaFree(pf_dev_);
            pf_dev_ = nullptr;
            pf_cap_ = 0;
            if (cudaMalloc((void**) &pf_dev_, (size_t) (n * per_row) * sizeof(int32_t)) != cudaSuccess) {
                err = "mtp prefill: the input records do not fit";
                return false;
            }
            pf_cap_ = n * per_row;
        }
        std::vector<int32_t> rec((size_t) (n * per_row));
        int32_t* tk = rec.data();
        int32_t* stp = tk + n;
        int32_t* ps = stp + 4 * n;
        int32_t* kps = ps + NHp * n;
        const int64_t idx_blk = g_->idx_block > 0 ? g_->idx_block : 4;
        for (int64_t i = 0; i < n; ++i) {
            const int64_t cell = cell0 + i;
            tk[i] = next_tokens[i];
            stp[i * 4 + 0] = (int32_t) cell;
            stp[i * 4 + 1] = (int32_t) (cell + 1);
            stp[i * 4 + 2] = (int32_t) ((cell + 1) / idx_blk);
            stp[i * 4 + 3] = (int32_t) (cell + 1);
            for (int64_t h = 0; h < NHp; ++h) ps[i * NHp + h] = (int32_t) cell;
            for (int64_t h = 0; h < NKVp; ++h) kps[i * NKVp + h] = (int32_t) cell;
        }
        if (pf_ring_.h2d(pf_dev_, rec.data(), rec.size() * sizeof(int32_t), cs_) != cudaSuccess) {
            err = "mtp prefill: the input records upload failed";
            return false;
        }
        const int32_t* d_tk = pf_dev_;
        const int32_t* d_stp = d_tk + n;
        const int32_t* d_ps = d_stp + 4 * n;
        const int32_t* d_kps = d_ps + NHp * n;
        for (int64_t c = 0; c < n; c += max_t_) {
            const int T = (int) std::min<int64_t>(max_t_, n - c);
            if (cell0 + c + T <= first_needed) continue;
            if (!capture_prefill_dev(T, err)) return false;
            if (cudaMemcpyAsync(tok_, d_tk + c, (size_t) T * 4, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
                cudaMemcpyAsync(step_, d_stp + c * 4, (size_t) T * 16, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
                cudaMemcpyAsync(pos_, d_ps + c * NHp, (size_t) (T * NHp) * 4, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
                cudaMemcpyAsync(kpos_, d_kps + c * NKVp, (size_t) (T * NKVp) * 4, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
                copy_peer_or_d2d_async(Rin_, device_, R_rows + (size_t) c * HCN, (size_t) T * HCN * sizeof(float), cs_) != cudaSuccess ||
                cudaGraphLaunch(prefill_dev_exec_[T], cs_) != cudaSuccess) {
                err = std::string("mtp prefill: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        if (!sync) {   // the caller orders on stream(); the records are staged (a pageable copy returns once taken)
            (void) cudaStreamQuery(cs_);
            cs_busy_ = true;
            ms_prefill += ms_since(t0);
            return true;
        }
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            cs_busy_ = false;
            err = std::string("mtp prefill: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        cs_busy_ = false;
        ms_prefill += ms_since(t0);
        return true;
    }
    for (int64_t c = 0; c < n; c += max_t_) {
        const int T = (int) (std::min)((int64_t) max_t_, n - c);
        if (cell0 + c + T <= first_needed) continue;
        if (!capture_prefill(T, err)) return false;
        const int64_t idx_blk = g_->idx_block > 0 ? g_->idx_block : 4;
        for (int t = 0; t < T; ++t) {
            const int64_t cell = cell0 + c + t;
            h_tok_[t] = next_tokens[c + t];
            h_step_[t * 4 + 0] = (int32_t) cell;
            h_step_[t * 4 + 1] = (int32_t) (cell + 1);
            h_step_[t * 4 + 2] = (int32_t) ((cell + 1) / idx_blk);
            h_step_[t * 4 + 3] = (int32_t) (cell + 1);
            for (int64_t h = 0; h < g_->n_head; ++h) h_pos_[t * g_->n_head + h] = (int32_t) cell;
            for (int64_t h = 0; h < NKVp; ++h) h_kpos_[t * NKVp + h] = (int32_t) cell;
        }
        if (copy_peer_or_d2d_async(Rin_, device_, R_rows + (size_t) c * HCN, (size_t) T * HCN * sizeof(float), cs_) != cudaSuccess ||
            cudaGraphLaunch(prefill_exec_[T], cs_) != cudaSuccess ||
            cudaStreamSynchronize(cs_) != cudaSuccess) {
            cs_busy_ = false;
            err = std::string("mtp prefill: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        cs_busy_ = false;
    }
    ms_prefill += ms_since(t0);
    return true;
}

// SLENDER_DRAFT_TIMING=1: where a draft round's time goes, from cudaEvent pairs around each graph launch (GPU time of the round
// graph and of each step, and the idle gap the host's decision leaves between two steps) and the host's own wall time.
namespace {
struct DraftTiming {
    bool on = false;
    cudaEvent_t eb[16] = {}, ea[16] = {};
    double round_ms = 0, step_ms = 0, gap_ms = 0, wall_ms = 0, tail_ms = 0;
    double pre_ms = 0, launch_ms = 0, ple_ms = 0, wait0_ms = 0, waitj_ms = 0;   // host: staging, graph launch calls, PLE prefetch, spins
    int64_t rounds = 0, steps = 0;
    DraftTiming() {
        const char* e = std::getenv("SLENDER_DRAFT_TIMING");
        on = e != nullptr && e[0] == '1';
    }
    void init() {
        if (!on || eb[0] != nullptr) return;
        for (int i = 0; i < 16; ++i)
            if (cudaEventCreate(&eb[i]) != cudaSuccess || cudaEventCreate(&ea[i]) != cudaSuccess) { on = false; (void) cudaGetLastError(); return; }
    }
    void report() const {
        if (rounds == 0) return;
        const double r = (double) rounds;
        std::fprintf(stderr, "slender mtp draft timing: %lld rounds, %.2f steps/round: wall %.3f ms = round graph %.3f + steps %.3f GPU "
                             "(%.3f per step) + host gaps between graphs %.3f + tail %.3f (per round)\n",
                     (long long) rounds, (double) steps / r, wall_ms / r, round_ms / r, step_ms / r,
                     steps > 0 ? step_ms / (double) steps : 0.0, gap_ms / r, tail_ms / r);
        std::fprintf(stderr, "slender mtp draft timing (host, per round): staging %.3f, graph launch calls %.3f, PLE prefetch %.3f, "
                             "wait for draft 0 %.3f, waits for the steps %.3f\n",
                     pre_ms / r, launch_ms / r, ple_ms / r, wait0_ms / r, waitj_ms / r);
    }
};
DraftTiming g_dt;
}  // namespace

bool MtpDrafter::draft(int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts, std::string& err,
                       float* probs, float min_p, int* n_drafts, DraftResult* result) {
    if (result) { *result = {}; if (n_drafts) *n_drafts = 0; }
    if (!decode_ready(err)) return false;   // the steps read the 512 experts (record_rest)
#if defined(SLENDER_GPU_METAL)
    {
        if (T < 1 || T > max_t_ || a < 0 || a >= T) { err = "mtp: draft arguments out of range"; return false; }
        const int max_steps = (int) std::min<int64_t>(std::min(max_t_ - 1, max_drafts_), (int64_t) 1 << 30);
        const Clock::time_point t0 = Clock::now();
        int n = 0;
        if (!slender::metal_engine::mtp_draft(T, tokens, p, a, max_steps, drafts, probs, min_p, &n, err)) return false;
        for (int j = n; j < max_t_ - 1; ++j) { drafts[j] = 0; if (probs) probs[j] = 0.0f; }
        if (n_drafts) *n_drafts = n;
        if (result) *result = {n, max_steps};
        ms_draft += ms_since(t0);
        ++rounds;
        return true;
    }
#endif
    const OnDevice on_device(device_);
    if (T < 1 || T > max_t_ || a < 0 || a >= T) { err = "mtp: draft arguments out of range"; return false; }
    if (chain_live_) { err = "mtp: a pipelined chain is still in flight"; return false; }
    // #783 PR-i (stuchapin909): the round runs for the cells up to the accepted row a (T = a + 1): the K/V of the rejected
    // rows is not caught up - no later read reaches a cell past the one being drafted and the next round writes it first
    if (!mtp_catchup_all()) T = a + 1;
    const bool cp = coupled_active_;   // coupled draft sampling for this request: its own graphs
    // Draft j writes its K/V at cell p + a + j, and the K/V ends at max_cells (its page table has no page past it):
    // near the context's end the round drafts only the cells that exist
    const int max_steps = (int) std::min<int64_t>(std::min(max_t_ - 1, max_drafts_), st_.max_cells - (p + a));
    const bool has_gate = (min_p > 0.0f) || (bool) chain_rule_;
    const bool need_prob = has_gate || (probs != nullptr);
    const bool use_chain_graph = mtp_chain_graph_on() && !cp && !force_on_ && !top2_env() &&
                                 max_steps >= 2 && max_steps <= kMaxChainGraphSteps;
    if (head_ != nullptr && head_graphs_valid_ && head_bp_captured_ != head_->bitplane_inplace()) {
        drop_decode_graphs();
    }
    if (use_chain_graph) {
        if (!capture_chain(T, max_steps, need_prob, err)) return false;
    } else {
        if (!capture_round(T, cp, err)) return false;
        for (int j = 1; j < max_steps; ++j)
            if (!capture_step(j, cp, err)) return false;
    }
    const Clock::time_point t0 = Clock::now();
    // Lazy sync from the prior round's zero-sync exit (typically already idle while the verifier ran -> ~0.3 us query).
    if (!sync_if_busy(err)) return false;
    const int64_t NH = g_->n_head, NKV = g_->n_head_kv;
    const int64_t idx_blk = g_->idx_block > 0 ? g_->idx_block : 4;
    auto put = [&](int row, int64_t cell) {
        h_step_[row * 4 + 0] = (int32_t) cell;
        h_step_[row * 4 + 1] = (int32_t) (cell + 1);
        h_step_[row * 4 + 2] = (int32_t) ((cell + 1) / idx_blk);
        h_step_[row * 4 + 3] = (int32_t) (cell + 1);
        for (int64_t h = 0; h < NH; ++h) h_pos_[row * NH + h] = (int32_t) cell;
        for (int64_t h = 0; h < NKV; ++h) h_kpos_[row * NKV + h] = (int32_t) cell;
    };
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        put(t, p + t);
    }
    put(2 * max_t_ - 1, coupled_draft_cell(p, a, 0));   // p + a: draft 0's cell
    for (int j = 1; j < max_steps; ++j)
        put(max_t_ + j - 1, coupled_draft_cell(p, a, j));
    for (int j = 0; j < max_steps; ++j) ((volatile int32_t*) h_out_)[j] = -1;
    h_row_[0] = a;
    h_row_[1] = 0;
    // GPU conditional early-exit rule for chain_exec_cond_:
    //   - When SLENDER_SPEC_COST=1 installs chain_rule_, probe its exact per-step and cumulative lower bounds into
    //     h_min_p_[1..6] / h_min_p_[8..13] with sentinel h_min_p_[0] = -1.0f so GPU conditional nodes skip unused
    //     trailing steps instead of staying permanently open (h_min_p_[0] = 0.0f).
    //   - Otherwise use the scalar min_p floor in h_min_p_[0].
    if (h_min_p_ != nullptr) {
        volatile float* mp = (volatile float*) h_min_p_;
        if (use_chain_graph && need_prob && chain_exec_cond_[T][max_steps] && chain_rule_) {
            float step_thr[6] = {}, cum_thr[6] = {};
            compute_chain_rule_thresholds(chain_rule_, max_steps, step_thr, cum_thr);
            mp[0] = -1.0f;
            for (int j = 0; j < 6; ++j) {
                mp[1 + j] = step_thr[j];
                mp[8 + j] = cum_thr[j];
            }
        } else {
            mp[0] = (!chain_rule_ && min_p > 0.0f) ? min_p : 0.0f;
        }
    }
    if (h_force_ != nullptr) for (int j = 0; j < 16; ++j) h_force_[j] = -1;   // the forcing kernels: no-ops here
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (n_dvocab_cap_ > 0) {
        note_context_tokens(tokens, a + 1);
        flush_dynamic_vocab(cs_);
    }
    if (!stage_source_R(T, err)) return false;

    SessionState* const pss = ple_ss_ ? ple_ss_ : ss_;
    const bool do_ple = pss != nullptr && pss->ple.ready() && pss->ple.table != nullptr;
    int32_t ple_prev[2] = {do_ple ? pss->ple_prev[0] : 0, do_ple ? pss->ple_prev[1] : 0};
    const bool dth = g_dt.on;
    auto hms = [](Clock::time_point a0) { return std::chrono::duration<double, std::milli>(Clock::now() - a0).count(); };
    auto prefetch_ple = [&](int32_t tok) {
        if (tok < 0) return;
        if (ple_prefetch_cb_) ple_prefetch_cb_(tok);
        if (!do_ple) return;
        const Clock::time_point tp = Clock::now();
        struct PleT { bool on; double& acc; Clock::time_point t; ~PleT() { if (on) acc += std::chrono::duration<double, std::milli>(Clock::now() - t).count(); } } ple_t{dth, g_dt.ple_ms, tp};
        uint32_t rows16[slender::kernels::PLE_N_HEADS];
        slender::kernels::ngram_rows(&tok, ple_prev, 1, pss->ple.consts, rows16);
        ple_prev[0] = ple_prev[1];
        ple_prev[1] = tok;
        pss->ple.table->prefetch_rows(rows16);
    };

    const bool can_zero_sync = mtp_zero_sync_on() && owns_stream_ && batch_slots_.empty() && !cp;
    int n = 0;
    auto wait_step = [&](int j) {
        uint32_t spins = 0;
        while (((volatile int32_t*) h_out_)[j] < 0) {
#if defined(_WIN32) || defined(__x86_64__)
            slender_cpu_pause();
#endif
            if ((++spins & 1023u) == 0 && cudaStreamQuery(cs_) != cudaErrorNotReady) break;
        }
        slender_load_fence();   // the token was seen: its probability is read after it (a no-op on x86)
    };
    if (use_chain_graph) {
        // Single-launch chained graph: 1 cudaGraphLaunch + 1 WDDM flush (cudaStreamQuery) + zero-sync exit once
        // the final draft token lands via PCIe posted write.  When need_prob == false, uses chain_exec_noprob_
        // (omits row_top_prob_split); when need_prob == true on CUDA >= 12.4 (SLENDER_MTP_COND_GRAPH=1), conditional
        // graph nodes skip unused steps on the GPU under both min_p and SLENDER_SPEC_COST=1 chain_rule_.
        g_dt.init();
        const bool dt = has_gate && g_dt.on;
        if (dt) g_dt.pre_ms += hms(t0);
        if (dt) cudaEventRecord(g_dt.eb[0], cs_);
        Clock::time_point tl = Clock::now();
        cudaGraphExec_t chain_exec = need_prob ? chain_exec_[T][max_steps] : chain_exec_noprob_[T][max_steps];
        if (cudaGraphLaunch(chain_exec, cs_) != cudaSuccess) {
            err = std::string("mtp draft chain: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (dt) g_dt.launch_ms += hms(tl);
        if (dt) cudaEventRecord(g_dt.ea[0], cs_);
        (void) cudaStreamQuery(cs_);
        prefetch_ple(tokens[a]);
        progress_at("mtp draft: waiting for the GPU");   // #2065
        if (!has_gate) {
            bool arrived = true;
            for (int j = 0; j < max_steps; ++j) {
                wait_step(j);
                drafts[j] = ((volatile int32_t*) h_out_)[j];
                if (drafts[j] < 0) arrived = false;
                if (probs) probs[j] = ((volatile float*) h_prob_)[j];
                prefetch_ple(drafts[j]);
            }
            if (can_zero_sync && arrived && !g_mp.on) {
                cs_busy_ = true;
            } else {
                if (cudaStreamSynchronize(cs_) != cudaSuccess) {
                    cs_busy_ = false;
                    err = std::string("mtp draft: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                cs_busy_ = false;
                if (!arrived) {
                    for (int j = 0; j < max_steps; ++j) {
                        drafts[j] = ((volatile int32_t*) h_out_)[j];
                        if (probs) probs[j] = ((volatile float*) h_prob_)[j];
                    }
                }
            }
            n = max_steps;
        } else {
            tl = Clock::now();
            wait_step(0);
            if (dt) g_dt.wait0_ms += hms(tl);
            drafts[0] = ((volatile int32_t*) h_out_)[0];
            float pj = ((volatile float*) h_prob_)[0];
            if (probs) probs[0] = pj;
            n = 1;
            bool arrived = (drafts[0] >= 0);
            if (drafts[0] >= 0) {
                for (int j = 1; j < max_steps && (chain_rule_ ? chain_rule_(j - 1, pj) : pj >= min_p); ++j) {
                    prefetch_ple(drafts[j - 1]);
                    tl = Clock::now();
                    wait_step(j);
                    if (dt) g_dt.waitj_ms += hms(tl);
                    drafts[j] = ((volatile int32_t*) h_out_)[j];
                    if (drafts[j] < 0) { arrived = false; break; }
                    pj = ((volatile float*) h_prob_)[j];
                    if (probs) probs[j] = pj;
                    ++n;
                }
                if (chain_rule_ && n >= max_steps) (void) chain_rule_(n - 1, pj);   // the last step of a full chain
                prefetch_ple(drafts[n - 1]);
            }
            // Only skip cudaStreamSynchronize(cs_) when all max_steps completed (n == max_steps); on early cutoff
            // trailing steps on cs_ may still run persistent hc_v2/hc_v4 and collide with ver.stream() (#879).
            if (can_zero_sync && arrived && n == max_steps && !dt && !g_mp.on) {
                cs_busy_ = true;
            } else {
                const Clock::time_point t_pre_sync = Clock::now();
                if (cudaStreamSynchronize(cs_) != cudaSuccess) {
                    cs_busy_ = false;
                    err = std::string("mtp draft: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                cs_busy_ = false;
                if (dt) {
                    float ms = 0;
                    double r = 0;
                    if (cudaEventElapsedTime(&ms, g_dt.eb[0], g_dt.ea[0]) == cudaSuccess) r = ms;
                    g_dt.round_ms += r;
                    g_dt.steps += n - 1;
                    ++g_dt.rounds;
                    g_dt.wall_ms += ms_since(t0);
                    g_dt.tail_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_pre_sync).count();
                    if (g_dt.rounds % 300 == 0) g_dt.report();
                }
                if (g_mp.on) {
                    g_mp.collect(chain_exec_cond_[T][max_steps] ? n : max_steps);
                    if (g_mp.n[0] % 300 == 0) g_mp.report();
                }
            }
        }
    } else if (min_p <= 0.0f && !chain_rule_ && max_steps > 0) {
        if (cudaGraphLaunch(cp ? round_exec_c_[T] : round_exec_[T], cs_) != cudaSuccess) {
            err = std::string("mtp draft: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        for (int j = 1; j < max_steps; ++j) {
            if (cudaGraphLaunch(cp ? step_exec_c_[j] : step_exec_[j], cs_) != cudaSuccess) {
                err = std::string("mtp draft step: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        (void) cudaStreamQuery(cs_);
        prefetch_ple(tokens[a]);
        progress_at("mtp draft: waiting for the GPU");   // #2065
        bool arrived = true;
        for (int j = 0; j < max_steps; ++j) {
            wait_step(j);
            drafts[j] = ((volatile int32_t*) h_out_)[j];
            if (drafts[j] < 0) arrived = false;
            if (probs) probs[j] = ((volatile float*) h_prob_)[j];
            prefetch_ple(drafts[j]);
        }
        if (can_zero_sync && arrived && !g_mp.on && !top2_env()) {
            cs_busy_ = true;
        } else {
            if (cudaStreamSynchronize(cs_) != cudaSuccess) {
                cs_busy_ = false;
                err = std::string("mtp draft: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            cs_busy_ = false;
            if (!arrived) {
                for (int j = 0; j < max_steps; ++j) {
                    drafts[j] = ((volatile int32_t*) h_out_)[j];
                    if (probs) probs[j] = ((volatile float*) h_prob_)[j];
                }
            }
        }
        n = max_steps;
    } else if (max_steps > 0) {
        g_dt.init();
        const bool dt = g_dt.on;
        if (dt) g_dt.pre_ms += hms(t0);
        if (dt) cudaEventRecord(g_dt.eb[0], cs_);
        Clock::time_point tl = Clock::now();
        if (cudaGraphLaunch(cp ? round_exec_c_[T] : round_exec_[T], cs_) != cudaSuccess) {
            err = std::string("mtp draft: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (dt) g_dt.launch_ms += hms(tl);
        if (dt) cudaEventRecord(g_dt.ea[0], cs_);
        (void) cudaStreamQuery(cs_);
        prefetch_ple(tokens[a]);
        progress_at("mtp draft: waiting for the GPU");   // #2065: a stall here read as "decode", the verify window before it
        tl = Clock::now();
        wait_step(0);
        if (dt) g_dt.wait0_ms += hms(tl);
        if (top2_env()) record_top2(0);
        drafts[0] = ((volatile int32_t*) h_out_)[0];
        float pj = ((volatile float*) h_prob_)[0];
        if (probs) probs[0] = pj;
        n = 1;
        bool arrived = (drafts[0] >= 0);
        for (int j = 1; j < max_steps && (chain_rule_ ? chain_rule_(j - 1, pj) : pj >= min_p); ++j) {
            if (dt) cudaEventRecord(g_dt.eb[j], cs_);
            tl = Clock::now();
            if (cudaGraphLaunch(cp ? step_exec_c_[j] : step_exec_[j], cs_) != cudaSuccess) {
                err = std::string("mtp draft step: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            if (dt) g_dt.launch_ms += hms(tl);
            if (dt) cudaEventRecord(g_dt.ea[j], cs_);
            (void) cudaStreamQuery(cs_);
            prefetch_ple(drafts[j - 1]);
            tl = Clock::now();
            wait_step(j);
            if (dt) g_dt.waitj_ms += hms(tl);
            if (top2_env()) record_top2(j);
            drafts[j] = ((volatile int32_t*) h_out_)[j];
            if (drafts[j] < 0) arrived = false;
            pj = ((volatile float*) h_prob_)[j];
            if (probs) probs[j] = pj;
            ++n;
        }
        if (chain_rule_ && n >= max_steps) (void) chain_rule_(n - 1, pj);   // the last step of a full chain
        prefetch_ple(drafts[n - 1]);
        if (can_zero_sync && arrived && !dt && !g_mp.on && !top2_env()) {
            cs_busy_ = true;
        } else {
            const Clock::time_point t_pre_sync = Clock::now();
            if (cudaStreamSynchronize(cs_) != cudaSuccess) {
                cs_busy_ = false;
                err = std::string("mtp draft: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            cs_busy_ = false;
            if (dt) {
                float ms = 0;
                double r = 0, s = 0, gp = 0;
                if (cudaEventElapsedTime(&ms, g_dt.eb[0], g_dt.ea[0]) == cudaSuccess) r = ms;
                for (int j = 1; j < n; ++j) {
                    if (cudaEventElapsedTime(&ms, g_dt.eb[j], g_dt.ea[j]) == cudaSuccess) s += ms;
                    if (cudaEventElapsedTime(&ms, g_dt.ea[j - 1], g_dt.eb[j]) == cudaSuccess) gp += ms;
                }
                g_dt.round_ms += r; g_dt.step_ms += s; g_dt.gap_ms += gp;
                g_dt.steps += n - 1; ++g_dt.rounds;
                g_dt.wall_ms += ms_since(t0);
                g_dt.tail_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_pre_sync).count();
                if (g_dt.rounds % 300 == 0) g_dt.report();
            }
            if (g_mp.on) {
                g_mp.collect(n);
                if (g_mp.n[0] % 300 == 0) g_mp.report();
            }
        }
    }
    for (int j = n; j < max_t_ - 1; ++j) { drafts[j] = 0; if (probs) probs[j] = 0.0f; }
    if (n_drafts) *n_drafts = n;
    if (result) *result = {n, max_steps};
    ms_draft += ms_since(t0);
    ++rounds;
    return true;
}

bool MtpDrafter::draft_long(int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts, std::string& err,
                            float* probs, float min_p, int* n_drafts, DraftResult* result) {
    if (T < 1 || T > slender::kernels::kVerifyLongT || a < 0 || a >= T) {
        err = "mtp: draft arguments out of range";
        return false;
    }
    if (a < max_t_) return draft(std::min(T, max_t_), tokens, p, a, drafts, err, probs, min_p, n_drafts, result);
    if (n_dvocab_cap_ > 0) note_context_tokens(tokens, a);
    // the window's rows: the bound buffer, or the rows draft() would stage from
    const float* rows = (src_R_ != nullptr && src_R_ != window_R_) ? src_R_ : window_R_;
    if (rows == nullptr) { err = "mtp: no window rows bound"; return false; }
    // rows 0..a-1 at cells p..p+a-1 (what the round's catch-up writes), queued on the drafter's stream
    if (!prefill(rows, tokens, a, p, err, false)) return false;
    // row a as a one-row round: stage_source_R copies its residual row into the bound buffer's row 0 (row a >= max_t
    // of the same buffer: the two never overlap), after the catch-up above has read row 0 on the same stream
    const float* saved = src_R_;
    src_R_ = rows + (size_t) a * (size_t) (g_->hc * g_->n_embd);
    const bool ok = draft(1, tokens + a, p + a, 0, drafts, err, probs, min_p, n_drafts, result);
    src_R_ = saved;
    return ok;
}

bool MtpDrafter::stage_source_R(int T, std::string& err) {
    if (src_R_ == nullptr || src_R_ == window_R_) return true;
    const Clock::time_point t_src = Clock::now();
    struct SrcTime { MtpDrafter& d; Clock::time_point t; ~SrcTime() { d.ms_src += ms_since(t); ++d.n_src; } } src_time{*this, t_src};
    const size_t bytes = (size_t) T * (size_t) (g_->hc * g_->n_embd) * sizeof(float);
    if (copy_peer_or_d2d_async((void*) window_R_, device_, src_R_, bytes, cs_) != cudaSuccess) {
        err = "mtp: staging the window's residual rows failed";
        return false;
    }
    return true;
}

bool MtpDrafter::prepare_chain(std::string& err) {
    const OnDevice on_device(device_);
    if (!force_on_ || h_force_ == nullptr) { err = "mtp: chains need set_force_capture before load"; return false; }
    for (int T = 1; T <= max_t_; ++T)
        if (!capture_round(T, false, err)) return false;
    for (int j = 1; j <= max_t_ - 2; ++j)
        if (!capture_step(j, false, err)) return false;
    if (ev_chain_ == nullptr && cudaEventCreateWithFlags(&ev_chain_, cudaEventDisableTiming) != cudaSuccess) {
        err = "mtp: event creation failed";
        return false;
    }
    for (cudaEvent_t& e : ev_step_)
        if (e == nullptr && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "mtp: event creation failed";
            return false;
        }
    return true;
}

bool MtpDrafter::chain_launch(int T, const int32_t* tokens, int64_t p, int a, const int32_t* force, int n_force,
                              int n_out, int n_early, std::string& err) {
    const OnDevice on_device(device_);
    if (!decode_ready(err)) return false;   // the chain's step graphs read the 512 experts
    if (chain_live_) { err = "mtp: a chain is already in flight"; return false; }
    if (!force_on_ || ev_chain_ == nullptr) { err = "mtp: chains need prepare_chain"; return false; }
    if (T < 1 || T > max_t_ || a < 0 || a >= T || n_out < 1 || n_out > max_t_ - 1 || n_force < 0 || n_force > n_out ||
        n_force > 16) {
        err = "mtp: chain arguments out of range";
        return false;
    }
    if (head_ != nullptr && head_graphs_valid_ && head_bp_captured_ != head_->bitplane_inplace()) {
        drop_decode_graphs();
        if (!prepare_chain(err)) return false;
    }
    if (round_exec_[T] == nullptr) { err = "mtp: chain graphs not prepared"; return false; }
    for (int j = 1; j < n_out; ++j)
        if (step_exec_[j] == nullptr) { err = "mtp: chain graphs not prepared"; return false; }
    if (!sync_if_busy(err)) return false;
    const Clock::time_point t0 = Clock::now();
    const int64_t NH = g_->n_head, NKV = g_->n_head_kv;
    const int64_t idx_blk = g_->idx_block > 0 ? g_->idx_block : 4;
    auto put = [&](int row, int64_t cell) {
        h_step_[row * 4 + 0] = (int32_t) cell;
        h_step_[row * 4 + 1] = (int32_t) (cell + 1);
        h_step_[row * 4 + 2] = (int32_t) ((cell + 1) / idx_blk);
        h_step_[row * 4 + 3] = (int32_t) (cell + 1);
        for (int64_t h = 0; h < NH; ++h) h_pos_[row * NH + h] = (int32_t) cell;
        for (int64_t h = 0; h < NKV; ++h) h_kpos_[row * NKV + h] = (int32_t) cell;
    };
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        put(t, p + t);
    }
    put(2 * max_t_ - 1, p + a);                                      // output 0's cell
    for (int j = 1; j < n_out; ++j) put(max_t_ + j - 1, p + a + j);  // every step's cell, staged at once
    for (int j = 0; j < 16; ++j) h_force_[j] = j < n_force ? force[j] : -1;
    h_row_[0] = a;
    h_row_[1] = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!stage_source_R(T, err)) return false;
    chain_early_ = std::max(0, std::min(n_early, n_out));
    bool ok = cudaGraphLaunch(round_exec_[T], cs_) == cudaSuccess;
    if (ok && chain_early_ >= 1) ok = cudaEventRecord(ev_step_[0], cs_) == cudaSuccess;
    for (int j = 1; ok && j < n_out; ++j) {
        ok = cudaGraphLaunch(step_exec_[j], cs_) == cudaSuccess;
        if (ok && j < chain_early_) ok = cudaEventRecord(ev_step_[j], cs_) == cudaSuccess;
    }
    if (!ok || cudaEventRecord(ev_chain_, cs_) != cudaSuccess) {
        err = std::string("mtp chain: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    (void) cudaStreamQuery(cs_);   // WDDM: submit now
    cs_busy_ = true;
    steps_seen_ = 0;
    chain_live_ = true;
    chain_n_ = n_out;
    ms_draft += ms_since(t0);
    ++rounds;
    return true;
}

int MtpDrafter::chain_outputs_ready(std::string& err) {
    if (!chain_live_) return chain_n_;
    const OnDevice on_device(device_);
    while (steps_seen_ < chain_early_) {
        const cudaError_t q = cudaEventQuery(ev_step_[steps_seen_]);
        if (q == cudaErrorNotReady) break;
        if (q != cudaSuccess) { err = std::string("mtp chain: ") + cudaGetErrorString(q); return -1; }
        chain_tok_[steps_seen_] = ((volatile int32_t*) h_out_)[steps_seen_];
        chain_prob_[steps_seen_] = ((volatile float*) h_prob_)[steps_seen_];
        ++steps_seen_;
    }
    return steps_seen_;
}

int MtpDrafter::chain_poll(std::string& err) {
    if (!chain_live_) return 1;
    const OnDevice on_device(device_);
    const cudaError_t q = cudaEventQuery(ev_chain_);
    if (q == cudaErrorNotReady) return 0;
    chain_live_ = false;
    cs_busy_ = false;
    if (q != cudaSuccess) { err = std::string("mtp chain: ") + cudaGetErrorString(q); return -1; }
    for (int j = 0; j < chain_n_; ++j) {
        chain_tok_[j] = ((volatile int32_t*) h_out_)[j];
        chain_prob_[j] = ((volatile float*) h_prob_)[j];
    }
    for (int j = chain_n_; j < 8; ++j) { chain_tok_[j] = 0; chain_prob_[j] = 0.0f; }
    return 1;
}

bool MtpDrafter::draft_first(int T, const float* R_row, int32_t token, int64_t cell, int32_t* drafts, std::string& err,
                             float* probs, float min_p, int* n_drafts, DraftResult* result) {
    if (result) { *result = {}; if (n_drafts) *n_drafts = 0; }
    if (!decode_ready(err)) return false;   // the first round's steps read the 512 experts
#if defined(SLENDER_GPU_METAL)
    {   // the decode window's row 0 is the residual (the window that just ran)
        (void) R_row;
        std::vector<int32_t> toks((size_t) T, token);
        return draft(1, toks.data(), cell, 0, drafts, err, probs, min_p, n_drafts, result);
    }
#endif
    const OnDevice on_device(device_);
    // row 0 is the real pair; rows 1.. repeat it and only write cells the next round overwrites
    const int64_t HCN = g_->hc * g_->n_embd;
    if (T > 0) {
        const size_t row_bytes = (size_t) HCN * sizeof(float);
        if (copy_peer_or_d2d_async((void*) window_R_, device_, R_row, row_bytes, cs_) != cudaSuccess) {
            err = "mtp: staging the first residual failed";
            return false;
        }
        for (int t = 1; t < T; ++t)
            if (cudaMemcpyAsync((void*) (window_R_ + (size_t) t * HCN), window_R_, row_bytes,
                                cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
                err = "mtp: staging the first residual failed";
                return false;
            }
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            cs_busy_ = false;
            err = "mtp: staging the first residual failed";
            return false;
        }
        cs_busy_ = false;
    }
    std::vector<int32_t> toks((size_t) T, token);
    return draft(T, toks.data(), cell, 0, drafts, err, probs, min_p, n_drafts, result);
}

// ================================ Item D5: Dynamic OOV Draft Vocab ================================

void MtpDrafter::note_context_tokens(const int32_t* tokens, int n) {
    if (tokens == nullptr || n <= 0 || in_base_vocab_.empty() || n_vocab_ <= 0) return;
    const int cap = n_dvocab_cap_ > 0 ? (int) n_dvocab_cap_ : kMaxDynamicVocab;
    const int rem = cap - (int) dyn_oov_tokens_.size();
    if (rem <= 0) return;
    if (in_dyn_vocab_.size() < (size_t) n_vocab_) in_dyn_vocab_.assign((size_t) n_vocab_, 0u);

    // Fast path: most decode rounds emit only in-vocab tokens; skip hash map allocation when nothing is new.
    bool any_new = false;
    for (int i = 0; i < n; ++i) {
        const int32_t tok = tokens[i];
        if (tok >= 0 && (int64_t) tok < n_vocab_ && !in_base_vocab_[(size_t) tok] && !in_dyn_vocab_[(size_t) tok]) {
            any_new = true;
            break;
        }
    }
    if (!any_new) return;

    // Count distinct new OOV tokens in `tokens[0..n)`. If more than `rem` appear (e.g. a long prompt),
    // prioritize by (frequency DESC, recency DESC) so frequent/recent conversation tokens win the tail slots.
    std::unordered_map<int32_t, std::pair<int, int>> counts;
    counts.reserve((size_t) std::min(n, cap * 2));
    for (int i = 0; i < n; ++i) {
        const int32_t tok = tokens[i];
        if (tok < 0 || (int64_t) tok >= n_vocab_) continue;
        if (in_base_vocab_[(size_t) tok] || in_dyn_vocab_[(size_t) tok]) continue;
        auto& entry = counts[tok];
        ++entry.first;
        entry.second = i;
    }
    if (counts.empty()) return;

    std::vector<int32_t> chosen;
    chosen.reserve(counts.size());
    if ((int) counts.size() <= rem) {
        // Preserve prompt/conversation order when all distinct OOV tokens fit.
        for (int i = 0; i < n; ++i) {
            const int32_t tok = tokens[i];
            if (tok < 0 || (int64_t) tok >= n_vocab_) continue;
            if (in_base_vocab_[(size_t) tok] || in_dyn_vocab_[(size_t) tok]) continue;
            in_dyn_vocab_[(size_t) tok] = 1u;
            chosen.push_back(tok);
        }
    } else {
        struct Cand { int32_t tok; int freq; int last_pos; };
        std::vector<Cand> cands;
        cands.reserve(counts.size());
        for (const auto& kv : counts) cands.push_back({kv.first, kv.second.first, kv.second.second});
        std::partial_sort(cands.begin(), cands.begin() + rem, cands.end(), [](const Cand& a, const Cand& b) {
            if (a.freq != b.freq) return a.freq > b.freq;
            return a.last_pos > b.last_pos;
        });
        for (int i = 0; i < rem; ++i) {
            in_dyn_vocab_[(size_t) cands[(size_t) i].tok] = 1u;
            chosen.push_back(cands[(size_t) i].tok);
        }
    }
    for (int32_t tok : chosen) {
        dyn_oov_tokens_.push_back(tok);
        dyn_pending_.push_back(tok);
    }
}

void MtpDrafter::reset_context_tokens() {
    for (int32_t tok : dyn_oov_tokens_) {
        if (tok >= 0 && (size_t) tok < in_dyn_vocab_.size()) in_dyn_vocab_[(size_t) tok] = 0u;
    }
    dyn_oov_tokens_.clear();
    dyn_pending_.clear();
#if !defined(SLENDER_GPU_METAL)
    if (owns_draft_head_ && n_dvocab_cap_ > 0 && dyn_flushed_ > 0 &&
        (dhead_ != nullptr || dscreen_ != nullptr) && dvocab_ != nullptr && head_ != nullptr) {
        const OnDevice on_device(device_);
        if (cs_busy_ && cs_) {
            (void) cudaStreamSynchronize(cs_);
            cs_busy_ = false;
        }
        if (coupled_ok_ && owns_dinv_ && dinv_ != nullptr) {
            const int32_t neg1 = -1;
            for (int64_t i = 0; i < dyn_flushed_; ++i) {
                const int32_t old_tok = dvocab_host_[(size_t) (n_dvocab_base_ + i)];
                if (old_tok >= 0 && old_tok < n_vocab_ && !in_base_vocab_[(size_t) old_tok]) {
                    cudaMemcpyAsync(dinv_ + old_tok, &neg1, sizeof(int32_t), cudaMemcpyHostToDevice, cs_);
                }
            }
        }
        if (dscreen_ != nullptr) {
            // Unused dynamic OOV tail slots carry id -1: masked to -inf in Stage 1 and zeroed in dscreen_.
            for (int64_t i = 0; i < dyn_flushed_; ++i) dvocab_host_[(size_t) (n_dvocab_base_ + i)] = -1;
            cudaMemcpyAsync(dvocab_ + n_dvocab_base_, dvocab_host_.data() + n_dvocab_base_,
                            (size_t) dyn_flushed_ * sizeof(int32_t), cudaMemcpyHostToDevice, cs_);
            slender::kernels::mtp_screen_pack_mapped(head_->weights(), dvocab_, n_dvocab_base_, dyn_flushed_,
                                                    n_dvocab_, (int) g_->n_embd, n_vocab_, head_->bitplane_inplace(),
                                                    dscreen_, cs_);
            cs_busy_ = true;
        } else {
            const int64_t row_bytes = (int64_t) head_->row_bytes();
            const int32_t fill_tok = (!dvocab_host_.empty()) ? dvocab_host_[0] : 0;
            for (int64_t i = 0; i < dyn_flushed_; ++i) dvocab_host_[(size_t) (n_dvocab_base_ + i)] = fill_tok;
            cudaMemsetAsync(dhead_ + (size_t) (n_dvocab_base_ * row_bytes), 0, (size_t) (dyn_flushed_ * row_bytes), cs_);
            cudaMemcpyAsync(dvocab_ + n_dvocab_base_, dvocab_host_.data() + n_dvocab_base_,
                            (size_t) dyn_flushed_ * sizeof(int32_t), cudaMemcpyHostToDevice, cs_);
            cs_busy_ = true;
        }
        dyn_flushed_ = 0;
    }
#endif
}

void MtpDrafter::flush_dynamic_vocab(cudaStream_t cs) {
#if defined(SLENDER_GPU_METAL)
    (void) cs;
    return;
#else
    if (dyn_pending_.empty() || !owns_draft_head_ || n_dvocab_cap_ <= 0 ||
        (dhead_ == nullptr && dscreen_ == nullptr) || dvocab_ == nullptr || dyn_ids_dev_ == nullptr ||
        head_ == nullptr || (dscreen_ == nullptr && head_->bitplane_inplace())) {
        return;
    }
    const int64_t rem = n_dvocab_cap_ - dyn_flushed_;
    const int64_t m = (std::min)((int64_t) dyn_pending_.size(), rem);
    if (m <= 0) {
        dyn_pending_.clear();
        return;
    }
    const int64_t at = n_dvocab_base_ + dyn_flushed_;
    cudaMemcpyAsync(dyn_ids_dev_, dyn_pending_.data(), (size_t) m * sizeof(int32_t), cudaMemcpyHostToDevice, cs);
    cudaMemcpyAsync(dvocab_ + at, dyn_ids_dev_, (size_t) m * sizeof(int32_t), cudaMemcpyDeviceToDevice, cs);
    if (dscreen_ != nullptr) {
        slender::kernels::mtp_screen_pack_mapped(head_->weights(), dvocab_, at, m, n_dvocab_, (int) g_->n_embd,
                                                n_vocab_, head_->bitplane_inplace(), dscreen_, cs);
    } else {
        const int64_t row_bytes = (int64_t) head_->row_bytes();
        slender::kernels::gather_rows((const uint8_t*) head_->weights(), row_bytes, dyn_ids_dev_, m,
                                     dhead_ + (size_t) (at * row_bytes), cs);
    }
    for (int64_t i = 0; i < m; ++i) {
        const int32_t tok = dyn_pending_[(size_t) i];
        dvocab_host_[(size_t) (at + i)] = tok;
        if (coupled_ok_ && owns_dinv_ && dinv_ != nullptr && tok >= 0 && tok < n_vocab_) {
            const int32_t idx = (int32_t) (at + i);
            cudaMemcpyAsync(dinv_ + tok, &idx, sizeof(int32_t), cudaMemcpyHostToDevice, cs);
        }
    }
    dyn_flushed_ += m;
    dyn_pending_.clear();
#endif
}

// ================================ Item D4: Batched draft_batch(c) ================================

void MtpDrafter::set_batch_slots(MtpDrafter* const* slots, int n_slots) {
    if (cs_busy_ && cs_) {
        (void) cudaStreamSynchronize(cs_);
        cs_busy_ = false;
    }
    batch_slots_.clear();
    if (slots != nullptr && n_slots > 0) {
        batch_slots_.assign(slots, slots + n_slots);
    }
}

void MtpDrafter::free_batch_arena() {
#if !defined(SLENDER_GPU_METAL)
    if (ba_.ev_h2d) cudaEventDestroy(ba_.ev_h2d);
    if (ba_.mem) cudaFree(ba_.mem);
    if (ba_.h_tok) cudaFreeHost(ba_.h_tok);
    if (ba_.h_step) cudaFreeHost(ba_.h_step);
    if (ba_.h_pos) cudaFreeHost(ba_.h_pos);
    if (ba_.h_kpos) cudaFreeHost(ba_.h_kpos);
    if (ba_.h_out) cudaFreeHost(ba_.h_out);
    if (ba_.h_prob) cudaFreeHost(ba_.h_prob);
#endif
    ba_ = BatchArena{};
}

bool MtpDrafter::ensure_batch_arena(std::string& err) {
#if defined(SLENDER_GPU_METAL)
    err = "mtp draft_batch: not implemented on Metal";
    return false;
#else
    if (g_ == nullptr || ss_ == nullptr || head_ == nullptr) {
        err = "mtp draft_batch: drafter must be loaded and bound first";
        return false;
    }
    const int64_t nv = (dhead_ != nullptr || dscreen_ != nullptr) ? n_dvocab_ : n_vocab_;
    if (ba_.mem != nullptr && ba_.head_nv >= nv) return true;
    free_batch_arena();

    const ModelGeometry& g = *g_;
    const uint64_t B = (uint64_t) BatchArena::kMaxB;
    const uint64_t N = (uint64_t) g.n_embd;
    const uint64_t HC = (uint64_t) g.hc;
    const uint64_t K = (uint64_t) ss_->k;
    const uint64_t NH = (uint64_t) g.n_head;
    const uint64_t HD = (uint64_t) g.head_dim;
    const uint64_t NKV = (uint64_t) g.n_head_kv;
    const uint64_t sh_ff = (uint64_t) (g.n_ff_shexp > 0 ? g.n_ff_shexp : g.n_ff);
    const int xq_cols = (int) std::max<uint64_t>(N, std::max<uint64_t>(NH * HD, sh_ff));

    auto carve = [&](Bump& b) {
        ba_.tok = b.take<int32_t>(B);
        ba_.step = b.take<int32_t>(B * 4);
        ba_.pos = b.take<int32_t>(B * NH);
        ba_.kpos = b.take<int32_t>(B * NKV);
        ba_.out_ids = b.take<int32_t>(B + 4);
        ba_.Rin = b.take<float>(B * HC * N);
        ba_.R = b.take<float>(B * HC * N);
        ba_.emb = b.take<float>(B * N);
        ba_.en = b.take<float>(B * N);
        ba_.e2 = b.take<float>(B * N);
        ba_.hn = b.take<float>(B * HC * N);
        ba_.h2 = b.take<float>(B * HC * N);
        ba_.xn = ba_.hn;
        ba_.mixed = b.take<float>(B * N);
        ba_.inj = b.take<float>(B * HC);
        ba_.inj2 = b.take<float>(B * HC);
        ba_.lo = b.take<float>(B * (uint64_t) g.hc_lr);
        ba_.rs = b.take<float>(B * HC);
        ba_.bo = b.take<float>(B * N);
        ba_.xq = b.take<uint8_t>(slender::kernels::native_q8_1_bytes(xq_cols, (int) B));
        ba_.xil = b.take<uint8_t>(slender::kernels::native_q8_1_il_bytes(xq_cols, (int) B));
        ba_.sh_xq = b.take<uint8_t>(slender::kernels::native_q8_1_bytes((int) std::max<uint64_t>(N, sh_ff), (int) B));
        ba_.qfull = b.take<float>(B * NH * 2 * HD);
        ba_.qcur = b.take<float>(B * NH * HD);
        ba_.kcur = b.take<float>(B * NKV * HD);
        ba_.vcur = b.take<float>(B * NKV * HD);
        ba_.attn = b.take<float>(B * NH * HD);
        ba_.attn32 = b.take<float>(B * NH * HD);
        ba_.logits = b.take<float>(B * (uint64_t) g.n_expert);
        ba_.w = b.take<float>(B * K);
        ba_.ids = b.take<int32_t>(B * K);
        ba_.shared = b.take<float>(B * N);
        ba_.parts = b.take<float>(B * K * N);
        ba_.y = b.take<float>(B * N);
        ba_.sample = b.take<float>(B * N);
        ba_.probs = b.take<float>(B + 4);
        ba_.sh_gate = b.take<float>(B * sh_ff);
        ba_.sh_up = b.take<float>(B * sh_ff);
        ba_.sh_g = b.take<float>(B);
        ba_.x_bf16 = b.take<uint16_t>(B * N);
        ba_.hit_slot = b.take<int32_t>(B * K);
        ba_.hit_dst = b.take<int32_t>(B * K);
        ba_.grp_ptr = b.take<unsigned long long>(B * K);
        ba_.grp_start = b.take<int32_t>(B * K + 1);
        ba_.grp_counts = b.take<int32_t>(4);
        ba_.plan = b.take<int32_t>((uint64_t) mtp_plan_words((int64_t) (B * K)));
        if (exp_fmt_ == 8) {
            ba_.nat_xq = b.take<uint8_t>(B * (N / 32) * 36);
            ba_.nat_scratch = b.take<uint8_t>(slender::kernels::native_expert_scratch_bytes((int64_t) (B * K), g.n_ff));
        } else {
            ba_.hit_xq = b.take<uint8_t>(B * (N / 32) * 34);
            ba_.hit_xs = b.take<float>(B * (N / 32));
            ba_.hit_scratch = b.take<uint8_t>(slender::kernels::moe_hit_grouped_scratch_bytes((int64_t) (B * K), g.n_embd, g.n_ff));
        }
        ba_.head_logits = dscreen_ != nullptr ? nullptr : b.take<float>(B * (uint64_t) nv);
        ba_.arg_scratch = b.take<uint8_t>(slender::kernels::argmax_rows_scratch_bytes((int) B));
        ba_.top_scratch = b.take<uint8_t>(slender::kernels::row_top_prob_scratch_bytes((int) B));
        ba_.dummy_inj = b.take<float>(B * HC);
        ba_.ident = b.take<int32_t>((uint64_t) cap_);
    };

    Bump count;
    carve(count);
    if (cudaMalloc(&ba_.mem, (size_t) count.used) != cudaSuccess) {
        err = "mtp draft_batch: transient batch arena does not fit in VRAM";
        free_batch_arena();
        return false;
    }
    cudaMemset(ba_.mem, 0, (size_t) count.used);
    Bump real;
    real.base = (uint8_t*) ba_.mem;
    carve(real);
    {
        std::vector<int32_t> id((size_t) cap_);
        for (int64_t i = 0; i < cap_; ++i) id[(size_t) i] = (int32_t) i;
        cudaMemcpy(ba_.ident, id.data(), id.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    }
    ba_.bytes = count.used;
    ba_.head_nv = nv;

    const unsigned hflags = cudaHostAllocDefault;
    if (cudaEventCreateWithFlags(&ba_.ev_h2d, cudaEventDisableTiming) != cudaSuccess ||
        cudaHostAlloc((void**) &ba_.h_tok, (size_t) B * sizeof(int32_t), hflags) != cudaSuccess ||
        cudaHostAlloc((void**) &ba_.h_step, (size_t) (B * 4) * sizeof(int32_t), hflags) != cudaSuccess ||
        cudaHostAlloc((void**) &ba_.h_pos, (size_t) (B * NH) * sizeof(int32_t), hflags) != cudaSuccess ||
        cudaHostAlloc((void**) &ba_.h_kpos, (size_t) (B * NKV) * sizeof(int32_t), hflags) != cudaSuccess ||
        cudaHostAlloc((void**) &ba_.h_out, (size_t) (B + 4) * sizeof(int32_t), hflags) != cudaSuccess ||
        cudaHostAlloc((void**) &ba_.h_prob, (size_t) (B + 4) * sizeof(float), hflags) != cudaSuccess) {
        err = "mtp draft_batch: pinned host staging allocation failed";
        free_batch_arena();
        return false;
    }
    return true;
#endif
}

bool MtpDrafter::batch_front_kv(int B, MtpDrafter* const* slot_ptrs, const float* const* R_ptrs,
                                const int32_t* tokens, const int64_t* pos, bool with_q, std::string& err) {
#if defined(SLENDER_GPU_METAL)
    (void) B; (void) slot_ptrs; (void) R_ptrs; (void) tokens; (void) pos; (void) with_q;
    err = "mtp draft_batch: not implemented on Metal";
    return false;
#else
    using namespace slender::kernels;
    const ModelGeometry& g = *g_;
    const int64_t N = g.n_embd, HC = g.hc, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const int64_t HCN = HC * N;
    const QsaShapes s = shapes_of(g);
    const int64_t idx_blk = g.idx_block > 0 ? g.idx_block : 4;

    // Wait only for the prior metadata H2D copies (not GPU compute) before overwriting pinned host buffers.
    if (ba_.ev_h2d_armed) {
        if (cudaEventSynchronize(ba_.ev_h2d) != cudaSuccess) {
            err = std::string("mtp draft_batch: H2D event wait failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        ba_.ev_h2d_armed = false;
    }
    // Stage B residual rows and B token/step/position records
    for (int i = 0; i < B; ++i) {
        if (copy_peer_or_d2d_async(ba_.Rin + (size_t) i * HCN, device_, R_ptrs[i],
                                   (size_t) HCN * sizeof(float), cs_) != cudaSuccess) {
            err = "mtp draft_batch: copying input residuals failed";
            return false;
        }
        const int64_t cell = pos[i];
        ba_.h_tok[i] = tokens[i];
        ba_.h_step[i * 4 + 0] = (int32_t) cell;
        ba_.h_step[i * 4 + 1] = (int32_t) (cell + 1);
        ba_.h_step[i * 4 + 2] = (int32_t) ((cell + 1) / idx_blk);
        ba_.h_step[i * 4 + 3] = (int32_t) (cell + 1);
        for (int64_t h = 0; h < NH; ++h) ba_.h_pos[i * NH + h] = (int32_t) cell;
        for (int64_t h = 0; h < NKV; ++h) ba_.h_kpos[i * NKV + h] = (int32_t) cell;
    }
    if (cudaMemcpyAsync(ba_.tok, ba_.h_tok, (size_t) B * sizeof(int32_t), cudaMemcpyHostToDevice, cs_) != cudaSuccess ||
        cudaMemcpyAsync(ba_.step, ba_.h_step, (size_t) (B * 4) * sizeof(int32_t), cudaMemcpyHostToDevice, cs_) != cudaSuccess ||
        cudaMemcpyAsync(ba_.pos, ba_.h_pos, (size_t) (B * NH) * sizeof(int32_t), cudaMemcpyHostToDevice, cs_) != cudaSuccess ||
        cudaMemcpyAsync(ba_.kpos, ba_.h_kpos, (size_t) (B * NKV) * sizeof(int32_t), cudaMemcpyHostToDevice, cs_) != cudaSuccess ||
        cudaEventRecord(ba_.ev_h2d, cs_) != cudaSuccess) {
        err = "mtp draft_batch: H2D metadata upload failed";
        return false;
    }
    ba_.ev_h2d_armed = true;

    int wt_fc_embedding, wt_fc_hidden, wt_k_proj, wt_v_proj, wt_q_proj;
    const void* wp_fc_embedding = wq("fc_embedding.weight", wt_fc_embedding);
    const void* wp_fc_hidden = wq("fc_hidden.weight", wt_fc_hidden);
    const void* wp_k_proj = wq("self_attn.k_proj.weight", wt_k_proj);
    const void* wp_v_proj = wq("self_attn.v_proj.weight", wt_v_proj);
    const void* wp_q_proj = wq("self_attn.q_proj.weight", wt_q_proj);

    const bool mmvq_il = mtp_mmvq_il_on();
    auto mm_b = [&](int wtype, const void* wptr, float* out, int n_in, int n_out, int nc, bool& il_ready) {
        if (mmvq_il && native_mmvq_il_supported(wtype, nc, n_out)) {
            if (!il_ready && nc >= 2) {
                native_q8_1_interleave(ba_.xq, ba_.xil, n_in, nc, cs_);
                il_ready = true;
            }
            native_mmvq_il(wtype, wptr, ba_.xq, nc >= 2 ? ba_.xil : ba_.xq, out, n_in, n_out, nc, cs_);
        } else {
            native_mmvq(wtype, wptr, ba_.xq, out, n_in, n_out, nc, cs_);
        }
    };

    try {
        // ---- input branches (batched across all B slots)
        const WeightRef* we = wt_->find("token_embd.weight");
        if (!we) { err = "mtp draft_batch: token_embd.weight is missing"; return false; }
        if (const NativeEmbed* ne = native_embed()) {
            ne->gather_dev(ba_.tok, B, ba_.emb, cs_);
        } else {
            const auto* codes = (const uint8_t*) we->data;
            const auto* scales = (const float*) (codes + we->codes_bytes);
            const auto* offsets = we->has_offset ? (const float*) (codes + we->codes_bytes + we->scales_bytes) : nullptr;
            embedding_gather_dev(codes, scales, offsets, ba_.tok, B, we->ne0, we->code_bits, we->code_bias, we->group_elems,
                                 (uint64_t) (we->ne0 / (8 / we->code_bits)), (uint64_t) (we->ne0 / we->group_elems), ba_.emb, cs_);
        }
        native_qsa_rms_norm_weighted(ba_.emb, f32("pre_fc_norm_embedding.weight"), ba_.en, (int) N, B, EPS, cs_);
        native_quantize_q8_1(ba_.en, ba_.xq, (int) N, B, cs_);
        {
            bool il_emb = false;
            mm_b(wt_fc_embedding, wp_fc_embedding, ba_.e2, (int) N, (int) N, B, il_emb);
        }

        if (hnorm_stream_)
            native_qsa_rms_norm_grouped(ba_.Rin, f32("pre_fc_norm_hidden.weight"), ba_.hn, (int) N, (int) HC, (int) (B * HC), EPS, cs_);
        else
            native_qsa_rms_norm_weighted(ba_.Rin, f32("pre_fc_norm_hidden.weight"), ba_.hn, (int) (HC * N), B, EPS, cs_);
        for (int c0 = 0; c0 < B * HC; c0 += 8) {
            const int nc = (int) std::min<int64_t>(8, B * HC - c0);
            native_quantize_q8_1(ba_.hn + (size_t) c0 * N, ba_.xq, (int) N, nc, cs_);
            bool il_hid = false;
            mm_b(wt_fc_hidden, wp_fc_hidden, ba_.h2 + (size_t) c0 * N, (int) N, (int) N, nc, il_hid);
        }
        add_streams_broadcast(ba_.h2, ba_.e2, ba_.R, N, (int) HC, B, cs_);

        // ---- attention hyper-connection (batched across all B slots)
        const bool qfuse_hc = mtp_qfuse_hc_on();
        const bool fused_gr_ok = fused_gr_supported(g.n_embd, g.hc, g.hc_lr);
        const uint8_t* const attn_q8_down = (const uint8_t*) q8("attn_hyper_connection.input_mix_weight_down.weight");
        const uint8_t* const attn_q8_up = (const uint8_t*) q8("attn_hyper_connection.input_mix_weight_up.weight");
        const bool attn_use_q8 = attn_q8_down != nullptr && attn_q8_up != nullptr;
        bool q8_attn = false;
        if (fused_gr_ok) {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < B; ++t) {
                fa[t].R = ba_.R + (size_t) t * HCN; fa[t].R_out = ba_.R + (size_t) t * HCN; fa[t].apply = false;
                fa[t].w_norm = f32("attn_hyper_connection.hc_norm.weight");
                if (attn_use_q8) {
                    fa[t].q8_down = attn_q8_down;
                    fa[t].q8_up = attn_q8_up;
                } else {
                    fa[t].w_down = bf16("attn_hyper_connection.input_mix_weight_down.weight");
                    fa[t].w_up = bf16("attn_hyper_connection.input_mix_weight_up.weight");
                }
                fa[t].w_inject = bf16("attn_hyper_connection.block_inject_weight.weight");
                fa[t].eps = EPS; fa[t].lo = ba_.lo + t * g.hc_lr; fa[t].rs = ba_.rs + t * HC;
                fa[t].inject_out = ba_.inj + t * HC; fa[t].mixed = ba_.mixed + t * N;
                fa[t].n_embd = (int) g.n_embd; fa[t].hc_lr = (int) g.hc_lr;
                if (qfuse_hc) fa[t].q8_mixed = ba_.xq + (size_t) t * (N / 32) * 36;
            }
            q8_attn = fused_gr_read_multi(fa, B, ba_.xn, cs_);
        } else {
            const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
            for (int t = 0; t < B; ++t)
                gr_read(ba_.R + (size_t) t * HCN, f32("attn_hyper_connection.hc_norm.weight"),
                        bf16("attn_hyper_connection.input_mix_weight_down.weight"),
                        bf16("attn_hyper_connection.input_mix_weight_up.weight"),
                        bf16("attn_hyper_connection.block_inject_weight.weight"), EPS, gs, own_gr_,
                        ba_.mixed + t * N, ba_.inj + t * HC, cs_);
        }

        // ---- K, V (and Q when full layer) batched over all B slots in ONE multi-column projection each
        if (!q8_attn) native_quantize_q8_1(ba_.mixed, ba_.xq, (int) N, B, cs_);
        {
            bool il_qkv = false;
            mm_b(wt_k_proj, wp_k_proj, ba_.kcur, (int) N, (int) (NKV * HD), B, il_qkv);
            mm_b(wt_v_proj, wp_v_proj, ba_.vcur, (int) N, (int) (NKV * HD), B, il_qkv);
            if (with_q) mm_b(wt_q_proj, wp_q_proj, ba_.qfull, (int) N, (int) (NH * 2 * HD), B, il_qkv);
        }

        // ---- K norm + RoPE + batched per-slot KV append
        const bool fuse_nr = native_rope_enabled() && native_norm_rope_usable((int) HD, (int) s.n_rot);
        if (fuse_nr) {
            native_qsa_rms_norm_rope(ba_.kcur, (int) HD, f32("self_attn.k_norm.weight"), ba_.kcur, (int) (B * NKV), (int) HD,
                                     (int) s.n_rot, EPS, rope_scaling(), B == 1 ? ba_.pos : ba_.kpos, cs_);
        } else {
            native_qsa_rms_norm_weighted(ba_.kcur, f32("self_attn.k_norm.weight"), ba_.kcur, (int) HD, (int) (B * NKV), EPS, cs_);
            for (int t = 0; t < B; ++t) {
                float* kc = ba_.kcur + t * NKV * HD;
                if (native_rope_enabled())
                    native_rope_apply(kc, kc, (int) NKV, (int) HD, (int) s.n_rot, rope_scaling(), ba_.pos + t * NH, cs_);
                else
                    rope_neox_apply(kc, kc, (int) NKV, (int) HD, (int) s.n_rot, slot_ptrs[t]->st_.cos_tab,
                                    slot_ptrs[t]->st_.sin_tab, ba_.pos + t * NH, cs_);
            }
        }
        bool all_rot = true, any_rot = false;
        bool all_nvfp4 = true, all_q4 = true, all_q8 = true, all_f16 = true;
        for (int t = 0; t < B; ++t) {
            const QsaState& sx = slot_ptrs[t]->st_;
            all_rot = all_rot && sx.kv_rot;
            any_rot = any_rot || sx.kv_rot;
            all_nvfp4 = all_nvfp4 && sx.kv_nvfp4;
            all_q4 = all_q4 && !sx.kv_nvfp4 && sx.kv_q4;
            all_q8 = all_q8 && (!sx.kv_nvfp4 && !sx.kv_q4 && sx.kv_int8);
            all_f16 = all_f16 && (!sx.kv_nvfp4 && !sx.kv_q4 && !sx.kv_int8);
        }
        if (all_rot) {
            fwht256_inplace_cuda(ba_.kcur, (int64_t) B * NKV, cs_);
            fwht256_inplace_cuda(ba_.vcur, (int64_t) B * NKV, cs_);
        } else if (any_rot) {
            for (int t = 0; t < B; ++t) {
                if (slot_ptrs[t]->st_.kv_rot) {
                    fwht256_inplace_cuda(ba_.kcur + t * NKV * HD, NKV, cs_);
                    fwht256_inplace_cuda(ba_.vcur + t * NKV * HD, NKV, cs_);
                }
            }
        }
        if (all_nvfp4) {
            KvAppendNvfp4BatchArgs na;
            na.n = B;
            for (int t = 0; t < B; ++t) {
                const QsaState& sx = slot_ptrs[t]->st_;
                na.k_nvfp4[t] = sx.k_nvfp4; na.v_nvfp4[t] = sx.v_nvfp4;
                na.page_table[t] = sx.page_table;
                na.host_k_nvfp4[t] = sx.host.k_nvfp4; na.host_v_nvfp4[t] = sx.host.v_nvfp4;
            }
            kv_append_nvfp4_batch(na, ba_.step, 4, ba_.kcur, ba_.vcur, s, 2, cs_);
        } else if (all_q4) {
            KvAppendQ4BatchArgs qa;
            qa.n = B;
            for (int t = 0; t < B; ++t) {
                const QsaState& sx = slot_ptrs[t]->st_;
                qa.k_q4[t] = sx.k_q4; qa.v_q4[t] = sx.v_q4;
                qa.page_table[t] = sx.page_table;
                qa.host_k_q4[t] = sx.host.k_q4; qa.host_v_q4[t] = sx.host.v_q4;
            }
            kv_append_q4_batch(qa, ba_.step, 4, ba_.kcur, ba_.vcur, s, 2, cs_);
        } else if (all_q8) {
            KvAppendQ8BatchArgs qa;
            qa.n = B;
            for (int t = 0; t < B; ++t) {
                const QsaState& sx = slot_ptrs[t]->st_;
                qa.k_q[t] = sx.k_q; qa.v_q[t] = sx.v_q;
                qa.k_scale[t] = sx.k_scale; qa.v_scale[t] = sx.v_scale;
                qa.page_table[t] = sx.page_table;
                qa.host_k_q[t] = sx.host.k_q; qa.host_v_q[t] = sx.host.v_q;
                qa.host_k_scale[t] = sx.host.k_scale; qa.host_v_scale[t] = sx.host.v_scale;
            }
            kv_append_q8_batch(qa, ba_.step, 4, ba_.kcur, ba_.vcur, (int) (NKV * HD), s, 2, cs_);
        } else if (all_f16) {
            KvAppendF16BatchArgs fa;
            fa.n = B;
            for (int t = 0; t < B; ++t) {
                const QsaState& sx = slot_ptrs[t]->st_;
                fa.k_pool[t] = sx.k_pool; fa.v_pool[t] = sx.v_pool;
                fa.page_table[t] = sx.page_table;
                fa.host_k_pool[t] = sx.host.k_pool; fa.host_v_pool[t] = sx.host.v_pool;
            }
            kv_append_f16_batch(fa, ba_.step, 4, ba_.kcur, ba_.vcur, s, cs_);
        } else {
            for (int t = 0; t < B; ++t) {
                QsaState& sx = slot_ptrs[t]->st_;
                if (sx.kv_nvfp4)
                    kv_append_nvfp4_step(sx.k_nvfp4, sx.v_nvfp4, sx.page_table, ba_.step + t * 4,
                                         ba_.kcur + t * NKV * HD, ba_.vcur + t * NKV * HD, s, cs_, &sx.host);
                else if (sx.kv_q4)
                    kv_append_q4_step(sx.k_q4, sx.v_q4, sx.page_table, ba_.step + t * 4,
                                      ba_.kcur + t * NKV * HD, ba_.vcur + t * NKV * HD, s, cs_, &sx.host);
                else if (sx.kv_int8)
                    kv_append_q8_step(sx.k_q, sx.v_q, sx.k_scale, sx.v_scale, sx.page_table, ba_.step + t * 4,
                                      ba_.kcur + t * NKV * HD, ba_.vcur + t * NKV * HD, s, cs_, &sx.host);
                else
                    kv_append_step(sx.k_pool, sx.v_pool, sx.page_table, ba_.step + t * 4,
                                   ba_.kcur + t * NKV * HD, ba_.vcur + t * NKV * HD, s, cs_, &sx.host);
            }
        }
    } catch (const std::exception& e) {
        err = std::string("mtp draft_batch front: ") + e.what();
        return false;
    }
    return true;
#endif
}

bool MtpDrafter::draft_batch(int n_slots, const int* slot_ids, const int32_t* last_tokens,
                             const float* const* last_R_dev, const int64_t* pos, int32_t* out_drafts,
                             std::string& err, float* out_probs) {
    if (!decode_ready(err)) return false;
    if (n_slots <= 0) return true;
    if (last_tokens == nullptr || last_R_dev == nullptr || pos == nullptr || out_drafts == nullptr) {
        err = "mtp draft_batch: null input/output pointer";
        return false;
    }
#if defined(SLENDER_GPU_METAL)
    err = "mtp draft_batch: not implemented on Metal";
    return false;
#else
    const OnDevice on_device(device_);
    if (chain_live_) { err = "mtp draft_batch: a pipelined chain is still in flight"; return false; }
    if (!sync_if_busy(err)) return false;

    std::vector<MtpDrafter*> slot_ptrs((size_t) n_slots, nullptr);
    for (int i = 0; i < n_slots; ++i) {
        const int sid = slot_ids != nullptr ? slot_ids[i] : 0;
        if (!batch_slots_.empty()) {
            if (sid < 0 || sid >= (int) batch_slots_.size() || batch_slots_[(size_t) sid] == nullptr) {
                err = "mtp draft_batch: slot_id " + std::to_string(sid) + " out of range";
                return false;
            }
            slot_ptrs[(size_t) i] = batch_slots_[(size_t) sid];
        } else if (sid == 0) {
            slot_ptrs[(size_t) i] = this;
        } else {
            err = "mtp draft_batch: slot_id " + std::to_string(sid) + " requires set_batch_slots()";
            return false;
        }
        if (last_R_dev[i] == nullptr) {
            err = "mtp draft_batch: null residual row for slot " + std::to_string(sid);
            return false;
        }
    }

    if (!ensure_batch_arena(err)) return false;

    const Clock::time_point t0 = Clock::now();
    if (n_dvocab_cap_ > 0) {
        note_context_tokens(last_tokens, n_slots);
        flush_dynamic_vocab(cs_);
    }

    using namespace slender::kernels;
    const ModelGeometry& g = *g_;
    const SessionState& ss = *ss_;
    const int64_t N = g.n_embd, HC = g.hc, K = ss.k, NH = g.n_head, HD = g.head_dim;
    const int64_t HCN = HC * N;
    const QsaShapes s = shapes_of(g);
    const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    const int64_t sh_ff = g.n_ff_shexp > 0 ? g.n_ff_shexp : g.n_ff;
    const bool fuse_nr = native_rope_enabled() && native_norm_rope_usable((int) HD, (int) s.n_rot);
    const bool mmvq_il = mtp_mmvq_il_on();
    const bool fused_gr_ok = fused_gr_supported(g.n_embd, g.hc, g.hc_lr);
    const bool qfuse_hc = mtp_qfuse_hc_on();
    const bool head_mix_multi_on = mtp_head_mix_multi_on() && fused_gr_ok;
    const bool need_bf16_x = !shared_expert_native_bf16_enabled();
    const bool fast_router = native_router_enabled() && native_router_topk_supported((int) g.n_expert, (int) K);
    static const bool branch_on = [] {
#if defined(SLENDER_USE_HIP)
        return false;
#else
        const char* v = std::getenv("SLENDER_MTP_SHARED_BRANCH");
        return v == nullptr || std::atoi(v) != 0;
#endif
    }();
    static const bool split_attn = [] {
        const char* v = std::getenv("SLENDER_QSA_SPLIT_ATTN");
        return v != nullptr && std::atoi(v) != 0;
    }();

    int wt_o_proj;
    const void* wp_o_proj = wq("self_attn.o_proj.weight", wt_o_proj);
    NativeSharedWeights nsw;
    nsw.gate_data = wq("mlp.shared_expert.gate_proj.weight", nsw.gate_type);
    nsw.up_data = wq("mlp.shared_expert.up_proj.weight", nsw.up_type);
    nsw.down_data = wq("mlp.shared_expert.down_proj.weight", nsw.down_type);
    nsw.q8_1 = ba_.sh_xq;

    auto mm_b = [&](int wtype, const void* wptr, float* out, int n_in, int n_out, int nc, bool& il_ready) {
        if (mmvq_il && native_mmvq_il_supported(wtype, nc, n_out)) {
            if (!il_ready && nc >= 2) {
                native_q8_1_interleave(ba_.xq, ba_.xil, n_in, nc, cs_);
                il_ready = true;
            }
            native_mmvq_il(wtype, wptr, ba_.xq, nc >= 2 ? ba_.xil : ba_.xq, out, n_in, n_out, nc, cs_);
        } else {
            native_mmvq(wtype, wptr, ba_.xq, out, n_in, n_out, nc, cs_);
        }
    };

    const int max_chunk = std::min(BatchArena::kMaxB, kFusedGrMaxT);

    for (int off = 0; off < n_slots; off += max_chunk) {
        const int B = std::min(max_chunk, n_slots - off);
        MtpDrafter* const* sp = slot_ptrs.data() + off;

        if (!batch_front_kv(B, sp, last_R_dev + off, last_tokens + off, pos + off, /*with_q=*/true, err)) {
            return false;
        }

        try {
            // ---- Q norm + RoPE (all B slots in one launch)
            if (fuse_nr) {
                native_qsa_rms_norm_rope(ba_.qfull, (int) (2 * HD), f32("self_attn.q_norm.weight"), ba_.qcur,
                                         (int) (B * NH), (int) HD, (int) s.n_rot, EPS, rope_scaling(), ba_.pos, cs_);
            } else {
                if (cudaMemcpy2DAsync(ba_.qcur, (size_t) HD * 4, ba_.qfull, (size_t) HD * 2 * 4, (size_t) HD * 4,
                                      (size_t) (B * NH), cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
                    err = "mtp draft_batch: q split failed";
                    return false;
                }
                norm_rope(ba_.qcur, f32("self_attn.q_norm.weight"), (int) (B * NH), (int) HD, ba_.pos, cs_);
            }

            // ---- per-slot dense attention over each slot's private KV cache (reuses single attn_scratch_ / ba_.ident)
            for (int t = 0; t < B; ++t) {
                MtpDrafter* sd = sp[t];
                const QsaAttnPools pools = qsa_attn_pools(sd->st_);
                float* q_t = ba_.qcur + (size_t) t * NH * HD;
                float* a_t = ba_.attn + (size_t) t * NH * HD;
                int32_t* step_t = ba_.step + t * 4;
                if (sd->st_.kv_rot) fwht256_inplace_cuda(q_t, NH, cs_);
                if (sd->floor_on_ && sd->m_floor_ != nullptr) {
                    window_ids_floor(step_t, 1, sd->window_ > 0 ? (int) sd->window_ : 0x7fffffff, ba_.ident, cap_, sd->m_floor_, cs_);
                    ba_.ident_dirty = true;
                } else if (sd->window_ > 0) {
                    window_ids(step_t, 1, (int) sd->window_, ba_.ident, cap_, cs_);
                    ba_.ident_dirty = true;
                } else if (ba_.ident_dirty) {
                    window_ids(step_t, 1, (int) cap_, ba_.ident, cap_, cs_);
                    ba_.ident_dirty = true;
                }
                if (!(split_attn && qsa_decode_attn_split(q_t, pools, ba_.ident, step_t, cap_, s, attn_scratch_,
                                                          (uint64_t) attn_scratch_floats_, a_t, 1, cs_))) {
                    qsa_decode_attn_batch(q_t, pools, ba_.ident, step_t, cap_, s, attn_scratch_, a_t, 1, cs_);
                }
                if (sd->st_.kv_rot) fwht256_inplace_cuda(a_t, NH, cs_);
            }

            // ---- Gate + O projection (batched over all B slots in ONE multi-column launch)
            native_qsa_gate_apply(ba_.attn, ba_.qfull, ba_.attn32, (int) (B * NH), (int) HD, cs_);
            native_quantize_q8_1(ba_.attn32, ba_.xq, (int) (NH * HD), B, cs_);
            {
                bool il_o = false;
                mm_b(wt_o_proj, wp_o_proj, ba_.bo, (int) (NH * HD), (int) N, B, il_o);
            }

            // ---- MLP hyper-connection (batched over all B slots)
            const uint8_t* const mlp_q8_down = (const uint8_t*) q8("mlp_hyper_connection.input_mix_weight_down.weight");
            const uint8_t* const mlp_q8_up = (const uint8_t*) q8("mlp_hyper_connection.input_mix_weight_up.weight");
            const bool mlp_use_q8 = mlp_q8_down != nullptr && mlp_q8_up != nullptr;
            bool q8_mlp_b = false;
            if (fused_gr_ok) {
                FusedGrArgs fa[kFusedGrMaxT];
                for (int t = 0; t < B; ++t) {
                    fa[t].R = ba_.R + (size_t) t * HCN; fa[t].R_out = ba_.R + (size_t) t * HCN; fa[t].apply = true;
                    fa[t].bo_prev = ba_.bo + t * N; fa[t].inj_prev = ba_.inj + t * HC;
                    fa[t].w_norm = f32("mlp_hyper_connection.hc_norm.weight");
                    if (mlp_use_q8) {
                        fa[t].q8_down = mlp_q8_down;
                        fa[t].q8_up = mlp_q8_up;
                    } else {
                        fa[t].w_down = bf16("mlp_hyper_connection.input_mix_weight_down.weight");
                        fa[t].w_up = bf16("mlp_hyper_connection.input_mix_weight_up.weight");
                    }
                    fa[t].w_inject = bf16("mlp_hyper_connection.block_inject_weight.weight");
                    fa[t].eps = EPS; fa[t].lo = ba_.lo + t * g.hc_lr; fa[t].rs = ba_.rs + t * HC;
                    fa[t].inject_out = ba_.inj2 + t * HC; fa[t].mixed = ba_.mixed + t * N;
                    fa[t].n_embd = (int) g.n_embd; fa[t].hc_lr = (int) g.hc_lr;
                    if (qfuse_hc && exp_fmt_ == 8) fa[t].q8_mixed = ba_.nat_xq + (size_t) t * (N / 32) * 36;
                }
                q8_mlp_b = fused_gr_read_multi(fa, B, ba_.xn, cs_);
            } else {
                for (int t = 0; t < B; ++t) {
                    gr_write(ba_.R + (size_t) t * HCN, ba_.bo + t * N, ba_.inj + t * HC, gs, ba_.R + (size_t) t * HCN, cs_);
                    gr_read(ba_.R + (size_t) t * HCN, f32("mlp_hyper_connection.hc_norm.weight"),
                            bf16("mlp_hyper_connection.input_mix_weight_down.weight"),
                            bf16("mlp_hyper_connection.input_mix_weight_up.weight"),
                            bf16("mlp_hyper_connection.block_inject_weight.weight"), EPS, gs, own_gr_,
                            ba_.mixed + t * N, ba_.inj2 + t * HC, cs_);
                }
            }
            if (exp_fmt_ == 8 && !q8_mlp_b) native_quantize_q8_1(ba_.mixed, ba_.nat_xq, (int) N, B, cs_);

            // ---- Shared expert (batched multi-column, reading weights ONCE, overlapped on side_ stream on CUDA)
            cudaStream_t sh_cs = cs_;
            if (branch_on && side_ != nullptr && sh_fork_ != nullptr && sh_join_ != nullptr) {
                if (cudaEventRecord(sh_fork_, cs_) != cudaSuccess || cudaStreamWaitEvent(side_, sh_fork_, 0) != cudaSuccess) {
                    err = "mtp draft_batch: shared expert stream fork failed";
                    return false;
                }
                sh_cs = side_;
            }
            auto launch_shared_b = [&]() {
                if (need_bf16_x) f32_to_bf16_bulk(ba_.mixed, ba_.x_bf16, (int64_t) B * N, sh_cs);
                shared_expert_multi(B, ba_.mixed, ba_.x_bf16, nsw, bf16("mlp.shared_expert_gate.weight"),
                                    ba_.sh_gate, ba_.sh_up, ba_.sh_g, ba_.shared, N, sh_ff, sh_cs,
                                    exp_fmt_ == 8 ? (const void*) ba_.nat_xq : nullptr,
                                    (B > 1 && shared_expert_native_bf16_enabled()) ? 2 : 0);
            };
            if (sh_cs != cs_) {
                launch_shared_b();
                if (cudaEventRecord(sh_join_, side_) != cudaSuccess) {
                    err = "mtp draft_batch: shared expert stream join record failed";
                    return false;
                }
            }

            // ---- Router + grouped plan (fused 1-CTA native_router_topk_plan on CUDA when supported)
            const bool use_fused_rp_b =
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
                mtp_fuse_router_plan_on() && native_router_enabled() &&
                native_router_topk_plan_supported((int) g.n_expert, (int) K) &&
                res_ident_ != nullptr && ba_.plan != nullptr;
#else
                false;
#endif
            unsigned long long* eb_ptr = ba_.grp_ptr;
            int32_t* eb_start = ba_.grp_start;
            int32_t* eb_counts = ba_.grp_counts;
            int32_t* eb_dst = ba_.hit_dst;
            int32_t* eb_tok = ba_.hit_slot;
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
            if (use_fused_rp_b) {
                if (B > 1)
                    bf16_gemv_fp32_mmvf_multi(ba_.mixed, N, bf16("mlp.gate.weight"), ba_.logits, g.n_expert,
                                              (int) N, (int) g.n_expert, B, cs_);
                else
                    bf16_gemv_fp32_mmvf(ba_.mixed, bf16("mlp.gate.weight"), ba_.logits, (int) N, (int) g.n_expert, cs_);
                native_router_topk_plan(ba_.logits, ba_.ids, ba_.w, (int) g.n_expert, (int) K, B, res_ident_,
                                        experts_, nullptr, (long long) blob_bytes_, ba_.plan, (long long) (B * K),
                                        cs_, nullptr);
                mtp_plan_unpack(ba_.plan, (int64_t) (B * K), eb_ptr, eb_start, eb_counts, eb_dst, eb_tok);
            } else
#endif
            {
                if (B > 1 && fast_router) {
                    bf16_gemv_fp32_mmvf_multi(ba_.mixed, N, bf16("mlp.gate.weight"), ba_.logits, g.n_expert,
                                              (int) N, (int) g.n_expert, B, cs_);
                    native_router_topk(ba_.logits, ba_.ids, ba_.w, (int) g.n_expert, (int) K, B, cs_);
                } else {
                    for (int t = 0; t < B; ++t) {
                        bf16_gemv_fp32_mmvf(ba_.mixed + t * N, bf16("mlp.gate.weight"), ba_.logits + t * g.n_expert,
                                            (int) N, (int) g.n_expert, cs_);
                        if (fast_router)
                            native_router_topk(ba_.logits + t * g.n_expert, ba_.ids + t * K, ba_.w + t * K,
                                               (int) g.n_expert, (int) K, 1, cs_);
                        else
                            router_top10(ba_.logits + t * g.n_expert, 1, (int) g.n_expert, (int) K,
                                         ba_.ids + t * K, ba_.w + t * K, cs_);
                    }
                }
                moe_group_resident(ba_.ids, (int) (B * K), (int) K, experts_, (int64_t) blob_bytes_,
                                   ba_.grp_ptr, ba_.grp_start, ba_.grp_counts, ba_.hit_dst, ba_.hit_slot, cs_);
            }

            // ---- Routed MoE (all B*K experts grouped in ONE launch, deduplicating shared experts across slots)
            if (exp_fmt_ == 8) {
                native_expert_grouped(nat_l_, eb_ptr, eb_start, eb_counts, eb_dst, eb_tok,
                                      (int64_t) B * K, (int64_t) B * K, ba_.nat_xq, ba_.nat_scratch, ba_.parts, cs_);
            } else {
                quantize_q8_0_scaled(ba_.mixed, ba_.hit_xq, ba_.hit_xs, (int64_t) B * N, cs_);
                moe_grouped_s2(eb_ptr, eb_start, eb_counts, eb_dst, eb_tok,
                               (int64_t) B * K, (int64_t) B * K, ba_.hit_xq, ba_.hit_xs, ba_.hit_scratch, ba_.parts, cs_);
            }

            if (sh_cs != cs_) {
                if (cudaStreamWaitEvent(cs_, sh_join_, 0) != cudaSuccess) {
                    err = "mtp draft_batch: shared expert join failed";
                    return false;
                }
            } else {
                launch_shared_b();
            }

            // ---- Combine + residual write (batched over all B slots)
            if (B > 1 && native_moe_combine_enabled()) {
                native_moe_combine_multi(ba_.parts, ba_.w, ba_.shared, ba_.y, N, K, B, cs_);
            } else {
                for (int t = 0; t < B; ++t) {
                    if (native_moe_combine_enabled())
                        native_moe_combine(ba_.parts + (size_t) t * K * N, ba_.w + t * K, ba_.shared + t * N,
                                           ba_.y + t * N, N, K, cs_);
                    else
                        moe_combine(ba_.parts + (size_t) t * K * N, ba_.w + t * K, ba_.shared + t * N,
                                    ba_.y + t * N, N, K, cs_);
                }
            }
            const bool fuse_head_gr_b = mtp_fuse_head_gr_on() && fused_gr_ok;
            if (!fuse_head_gr_b) gr_write_multi(ba_.R, ba_.y, ba_.inj2, gs, ba_.R, B, cs_);

            // ---- Final mixer (batched over all B slots)
            const uint8_t* const mix_q8_down = (const uint8_t*) q8("hyper_connection_mixer.input_mix_weight_down.weight");
            const uint8_t* const mix_q8_up = (const uint8_t*) q8("hyper_connection_mixer.input_mix_weight_up.weight");
            const bool mix_use_q8 = mix_q8_down != nullptr && mix_q8_up != nullptr;
            bool q8_head = false;
            if (fuse_head_gr_b) {
                FusedGrArgs fa[kFusedGrMaxT];
                for (int t = 0; t < B; ++t) {
                    fa[t].R = ba_.R + (size_t) t * HCN; fa[t].R_out = ba_.R + (size_t) t * HCN; fa[t].apply = true;
                    fa[t].bo_prev = ba_.y + t * N; fa[t].inj_prev = ba_.inj2 + t * HC;
                    fa[t].w_norm = f32("hyper_connection_mixer.hc_norm.weight");
                    if (mix_use_q8) {
                        fa[t].q8_down = mix_q8_down;
                        fa[t].q8_up = mix_q8_up;
                    } else {
                        fa[t].w_down = bf16("hyper_connection_mixer.input_mix_weight_down.weight");
                        fa[t].w_up = bf16("hyper_connection_mixer.input_mix_weight_up.weight");
                    }
                    fa[t].w_inject = nullptr;
                    fa[t].eps = EPS; fa[t].lo = ba_.lo + t * g.hc_lr; fa[t].rs = ba_.rs + t * HC;
                    fa[t].inject_out = ba_.dummy_inj + t * HC; fa[t].mixed = ba_.sample + t * N;
                    fa[t].n_embd = (int) g.n_embd; fa[t].hc_lr = (int) g.hc_lr;
                    if (qfuse_hc) fa[t].q8_mixed = ba_.xq + (size_t) t * (N / 32) * 36;
                }
                q8_head = fused_gr_read_multi(fa, B, ba_.xn, cs_);
            } else if (head_mix_multi_on || (fused_gr_ok && mix_use_q8)) {
                FusedGrArgs fa[kFusedGrMaxT];
                for (int t = 0; t < B; ++t) {
                    fa[t].R = ba_.R + (size_t) t * HCN; fa[t].R_out = ba_.R + (size_t) t * HCN; fa[t].apply = false;
                    fa[t].w_norm = f32("hyper_connection_mixer.hc_norm.weight");
                    if (mix_use_q8) {
                        fa[t].q8_down = mix_q8_down;
                        fa[t].q8_up = mix_q8_up;
                    } else {
                        fa[t].w_down = bf16("hyper_connection_mixer.input_mix_weight_down.weight");
                        fa[t].w_up = bf16("hyper_connection_mixer.input_mix_weight_up.weight");
                    }
                    fa[t].eps = EPS; fa[t].lo = ba_.lo + t * g.hc_lr; fa[t].rs = ba_.rs + t * HC;
                    fa[t].mixed = ba_.sample + t * N;
                    fa[t].n_embd = (int) g.n_embd; fa[t].hc_lr = (int) g.hc_lr;
                    if (qfuse_hc) fa[t].q8_mixed = ba_.xq + (size_t) t * (N / 32) * 36;
                }
                q8_head = fused_gr_read_multi(fa, B, ba_.xn, cs_);
            } else {
                for (int t = 0; t < B; ++t)
                    gr_read(ba_.R + (size_t) t * HCN, f32("hyper_connection_mixer.hc_norm.weight"),
                            bf16("hyper_connection_mixer.input_mix_weight_down.weight"),
                            bf16("hyper_connection_mixer.input_mix_weight_up.weight"), nullptr, EPS, gs, own_gr_,
                            ba_.sample + t * N, ba_.dummy_inj + t * HC, cs_);
            }

            // ---- LM head + greedy argmax (batched over all B slots in ONE launch)
            if (!q8_head) native_quantize_q8_1(ba_.sample, ba_.xq, (int) N, B, cs_);
            const bool has_dscreen = dscreen_ != nullptr;
            const bool has_dhead = dhead_ != nullptr;
            const bool has_dvocab = dvocab_ != nullptr;
            if (has_dscreen) {
                const bool bp = head_->bitplane_inplace();
                const size_t xq_row_bytes = (size_t) (N / 32) * 36;
                for (int t = 0; t < B; ++t) {
                    mtp_screen_top1_mapped(dscreen_, head_->weights(), ba_.xq + (size_t) t * xq_row_bytes,
                                           (int) N, n_dvocab_, n_vocab_, dscreen_k_, dvocab_, bp,
                                           /*map_out=*/true, dscreen_scr_, ba_.out_ids + t,
                                           out_probs != nullptr ? (ba_.probs + t) : nullptr, cs_);
                }
            } else if (!has_dhead && head_->bitplane_ready() && out_probs == nullptr) {
                // Item D2 + D4 synergy: 2-stage 0-ULP exact bit-plane Q8_0 LM head for full vocab
                if (!head_->run_argmax_bitplane_q8_1(ba_.xq, B, ba_.out_ids, nullptr, cs_, err)) return false;
            } else {
                const int64_t nv = has_dhead ? n_dvocab_ : n_vocab_;
                const int htype = has_dhead ? dhead_type_ : head_->type();
                const void* const hweights = has_dhead ? dhead_ : head_->weights();
                if (!has_dhead && head_->bitplane_inplace()) {
                    q80_bp_mmvq_inplace(hweights, ba_.xq, ba_.head_logits, (int) N, (int) nv, B, cs_);
                } else {
                    bool il_h = false;
                    mm_b(htype, hweights, ba_.head_logits, (int) N, (int) nv, B, il_h);
                }
                if (argmax_rows_wanted()) {
                    argmax_rows(ba_.head_logits, B, (int) nv, ba_.arg_scratch, ba_.out_ids, cs_);
                } else {
                    SamplerParams sp_g;
                    sp_g.greedy = true;
                    sp_g.temperature = 0.0f;
                    sample_tokens(ba_.head_logits, B, (int) nv, nullptr, 0, sp_g, ba_.out_ids, cs_);
                }
                if (out_probs != nullptr) {
                    if (multi_block_head_ops())
                        row_top_prob_split(ba_.head_logits, B, (int) nv, ba_.out_ids, ba_.probs, ba_.top_scratch, cs_);
                    else
                        row_top_prob(ba_.head_logits, B, (int) nv, ba_.out_ids, ba_.probs, cs_);
                }
                if (has_dvocab) map_ids(ba_.out_ids, dvocab_, B, cs_);
            }

            if (cudaMemcpyAsync(ba_.h_out, ba_.out_ids, (size_t) B * sizeof(int32_t), cudaMemcpyDeviceToHost, cs_) != cudaSuccess ||
                (out_probs != nullptr &&
                 cudaMemcpyAsync(ba_.h_prob, ba_.probs, (size_t) B * sizeof(float), cudaMemcpyDeviceToHost, cs_) != cudaSuccess) ||
                cudaStreamSynchronize(cs_) != cudaSuccess) {
                cs_busy_ = false;
                err = std::string("mtp draft_batch sync: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            cs_busy_ = false;
            ba_.ev_h2d_armed = false;
            for (int t = 0; t < B; ++t) {
                out_drafts[off + t] = ba_.h_out[t];
                if (out_probs != nullptr) out_probs[off + t] = ba_.h_prob[t];
                if (ple_prefetch_cb_ && ba_.h_out[t] >= 0) ple_prefetch_cb_(ba_.h_out[t]);
            }
        } catch (const std::exception& e) {
            err = std::string("mtp draft_batch: ") + e.what();
            return false;
        }
    }

    ms_draft += ms_since(t0);
    ++rounds;
    return true;
#endif
}

bool MtpDrafter::draft_batch_windows(const BatchDraftSlot* slots, int n_slots, int32_t* out_drafts,
                                     std::string& err, float* out_probs) {
    if (!decode_ready(err)) return false;
    if (n_slots <= 0) return true;
    if (slots == nullptr || out_drafts == nullptr) {
        err = "mtp draft_batch_windows: null pointer";
        return false;
    }
#if defined(SLENDER_GPU_METAL)
    (void) out_probs;
    err = "mtp draft_batch_windows: not implemented on Metal";
    return false;
#else
    const OnDevice on_device(device_);
    if (!sync_if_busy(err)) return false;
    if (!ensure_batch_arena(err)) return false;

    const int64_t HCN = g_->hc * g_->n_embd;
    std::vector<MtpDrafter*> cu_slots;
    std::vector<const float*> cu_R;
    std::vector<int32_t> cu_tok;
    std::vector<int64_t> cu_pos;

    std::vector<int> dr_ids((size_t) n_slots);
    std::vector<int32_t> dr_tok((size_t) n_slots);
    std::vector<const float*> dr_R((size_t) n_slots);
    std::vector<int64_t> dr_pos((size_t) n_slots);

    for (int i = 0; i < n_slots; ++i) {
        const BatchDraftSlot& bs = slots[i];
        if (bs.R_rows == nullptr || bs.tokens == nullptr || bs.n_rows < 1) {
            err = "mtp draft_batch_windows: invalid slot entry";
            return false;
        }
        MtpDrafter* sd = nullptr;
        if (!batch_slots_.empty()) {
            if (bs.slot_id < 0 || bs.slot_id >= (int) batch_slots_.size() || batch_slots_[(size_t) bs.slot_id] == nullptr) {
                err = "mtp draft_batch_windows: slot_id out of range";
                return false;
            }
            sd = batch_slots_[(size_t) bs.slot_id];
        } else if (bs.slot_id == 0) {
            sd = this;
        } else {
            err = "mtp draft_batch_windows: slot_id requires set_batch_slots()";
            return false;
        }
        for (int r = 0; r + 1 < bs.n_rows; ++r) {
            cu_slots.push_back(sd);
            cu_R.push_back(bs.R_rows + (size_t) r * HCN);
            cu_tok.push_back(bs.tokens[r]);
            cu_pos.push_back(bs.pos0 + r);
        }
        const int last = bs.n_rows - 1;
        dr_ids[(size_t) i] = bs.slot_id;
        dr_tok[(size_t) i] = bs.tokens[last];
        dr_R[(size_t) i] = bs.R_rows + (size_t) last * HCN;
        dr_pos[(size_t) i] = bs.pos0 + last;
    }

    if (!cu_slots.empty()) {
        if (n_dvocab_cap_ > 0) note_context_tokens(cu_tok.data(), (int) cu_tok.size());
        const int max_chunk = std::min(BatchArena::kMaxB, slender::kernels::kFusedGrMaxT);
        for (size_t off = 0; off < cu_slots.size(); off += (size_t) max_chunk) {
            const int B = (int) std::min<size_t>((size_t) max_chunk, cu_slots.size() - off);
            if (!batch_front_kv(B, cu_slots.data() + off, cu_R.data() + off,
                                cu_tok.data() + off, cu_pos.data() + off, /*with_q=*/false, err)) {
                return false;
            }
        }
    }
    return draft_batch(n_slots, dr_ids.data(), dr_tok.data(), dr_R.data(), dr_pos.data(), out_drafts, err, out_probs);
#endif
}

}  // namespace slender::core
