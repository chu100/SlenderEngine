// MG12: Zero-Critical-Path GPU/P2P PLE & Embedding Pipeline (100% 0-ULP lossless).
// Strictly guarded behind FNX_CUDA_PEER && !FNX_HIP and runtime peer_on (opt-out: FNX_PLE_P2P=0).
// Compiled once per NCARD TU via #define FNX_PLE_P2P_IMPL in engine.cu; declarations shared by engine_common.cu & prefill.cu.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "engine.hpp"
#include "engine_impl.hpp"
#include "env.hpp"
#include "split_lora.hpp"

#include "fnx_ns.hpp"
namespace FNX_NS {
namespace ple_p2p {

#if defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP

inline bool env_on() {
    static const bool on = env_int("FNX_PLE_P2P", 1) != 0;
    return on;
}

inline int env_mask() {
    static const int m = (int) env_int("FNX_PLE_P2P_MASK", 127);
    return m;
}

inline bool active_for(const std::vector<CardBuf*>& cb) {
    return env_on() && !cb.empty() && cb[0] != nullptr && cb[0]->ring.peer;
}

inline bool cpu_embed_on(const std::vector<CardBuf*>& cb) {
    return active_for(cb) && ((env_mask() & 1) != 0);
}

inline bool post_decode_on(const std::vector<CardBuf*>& cb) {
    return active_for(cb) && ((env_mask() & 4) != 0);
}

inline bool prefill_emb_on(const std::vector<CardBuf*>& cb, bool pf_peer) {
    return pf_peer && active_for(cb) && ((env_mask() & 8) != 0);
}

inline bool post_batch_on(const std::vector<CardBuf*>& cb, bool pf_peer) {
    return pf_peer && active_for(cb) && ((env_mask() & 16) != 0);
}

inline bool prefill_ple_on(const std::vector<CardBuf*>& cb, bool pf_peer) {
    return pf_peer && active_for(cb) && ((env_mask() & 32) != 0);
}

inline bool prefill_draft_on(const std::vector<CardBuf*>& cb, bool pf_peer) {
    return pf_peer && active_for(cb) && ((env_mask() & 64) != 0);
}

// Fast 0-ULP CPU dequantization & parallel PLE gather (AVX2+F16C + 16-head prefetch + thread pool for prefill).
void dequant_q8_0_row(const uint8_t* row, float* out, int n);
void embed_rows_fast(const Model& m, const std::vector<Engine::Image>& images, const SplitLoraSet* lora,
                     int p0, int T, const std::function<int(int)>& tok_at_cell, float* emb, float* ple);
void embed_ple_from_ctx(const Model& m, int T, const int64_t (*ctx)[PLE_ORDERS], float* ple);

// Lifecycle & topology setup
bool decode_on(const Engine* eng, const std::vector<CardBuf*>& cb);
bool prefill_on(const Engine* eng, const std::vector<CardBuf*>& cb, bool pf_peer);
void set_topo(const Engine* eng, const std::vector<CardBuf*>& cb,
              bool is_2x2_pix, const int pix_peer[4], const int pxb_peer[4]);
void clear_flags(const Engine* eng);
void destroy(const Engine* eng);

// Decode pipeline:
//   Phase 1 (pre-Layer-0): CPU writes ONLY emb[T*N] + ctl[2] into pinned h_emb_ctl[tag&1],
//                          1x H2D to Card 0, then in-graph k_emb_p2p_bcast/recv pushes to peers & unpacks HC=4.
//   Phase 2 (overlapped behind Layer 0): CPU writes ple[T*N] into pinned h_ple_buf[tag&1],
//                          Card 0 ple_st does 1x H2D + k_ple_p2p_bcast to peers & sets d_ple_flag[c][0..T-1] = tag;
//                          in-graph k_ple_wait at l == PLE_LAYER hits on iter 0 (< 0.5 us).
float* decode_emb_host_buf(const Engine* eng, const std::vector<CardBuf*>& cb, unsigned tag);
float* decode_ple_host_buf(const Engine* eng, const std::vector<CardBuf*>& cb, unsigned tag);
void decode_upload_emb_card0(const Engine* eng, CardBuf& b0, int T, unsigned tag);
void emit_decode_emb_ingest(const Engine* eng, const std::vector<CardBuf*>& cb, int T);
void emit_decode_ple_wait(const Engine* eng, CardBuf& b, int c, int T);
void decode_launch_ple_async(const Engine* eng, const std::vector<CardBuf*>& cb, int T, unsigned tag);

// Fused 0-ULP PLE post-ops (decode & prefill)
void ple_post_decode(float* R, const float* key, const float* value, const float* nk, const float* nq,
                     const float* nc, const float* convw, float* hist, float* hsnap,
                     int T, float eps, cudaStream_t s, float* scratch);
void ple_postops_batch(float* R, const float* key, const float* value, const float* nk, const float* nq,
                       const float* nc, const float* convw, float* hist,
                       int C, float eps, cudaStream_t s, float* scratch);

// Prefill single-uplink H2D + 2-step PLX P2P binomial tree broadcast (zero extra VRAM via bofk[j] / boak[j])
void prefill_launch_emb_bcast(const Engine* eng, const std::vector<CardBuf*>& cb,
                              float* const dst_ptrs[NCARD], const float* host_emb,
                              int C, int j);
void prefill_wait_emb_ready(const Engine* eng, CardBuf& b, int c, int j);
void prefill_wait_emb_src_done(const Engine* eng, CardBuf& b, int c, int j);

void prefill_record_boak_free(const Engine* eng, CardBuf& b, int c, int j);
void prefill_launch_ple_bcast(const Engine* eng, const std::vector<CardBuf*>& cb,
                              float* const dst_ptrs[NCARD], const float* host_ple,
                              int C, int j);
void prefill_wait_ple_ready(const Engine* eng, CardBuf& b, int c, int j);
void prefill_wait_ple_src_done(const Engine* eng, CardBuf& b, int c, int j);

void prefill_bcast_draft_emb(const Engine* eng, const std::vector<CardBuf*>& cb,
                             float* const dst_ptrs[NCARD], const float* host_emb_plus1,
                             const float* host_after, int C);
void prefill_flush_streams(const Engine* eng);

#else

inline bool env_on() { return false; }
inline bool active_for(const std::vector<CardBuf*>&) { return false; }
inline bool decode_on(const Engine*, const std::vector<CardBuf*>&) { return false; }
inline bool prefill_on(const Engine*, const std::vector<CardBuf*>&, bool) { return false; }
inline void set_topo(const Engine*, const std::vector<CardBuf*>&, bool, const int[4], const int[4]) {}
inline void clear_flags(const Engine*) {}
inline void destroy(const Engine*) {}

#endif  // FNX_CUDA_PEER && !FNX_HIP

}  // namespace ple_p2p
}  // namespace FNX_NS

#if defined(FNX_PLE_P2P_IMPL) && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#include "engine_parts.hpp"
#include "split_pdl.cuh"
#include "slender/kernels/split_cuda_peer.hpp"

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#include <immintrin.h>
#define FNX_PLE_X86_SIMD 1
#else
#define FNX_PLE_X86_SIMD 0
#endif

namespace FNX_NS {

// Defined in engine.cu
bool split_p2p_argmax_on(const Engine* eng, const std::vector<CardBuf*>& cb);

namespace ple_p2p {
namespace {

// =================================================================================================
// 1. CPU 0-ULP Fast Embedding & PLE Dequantization (AVX2 + F16C + 16-head Prefetch + Thread Pool)
// =================================================================================================

inline const float* f16_to_f32_lut() {
    static const std::vector<float> lut = [] {
        std::vector<float> t(65536);
        for (int i = 0; i < 65536; ++i) t[(size_t) i] = h2f((uint16_t) i);
        return t;
    }();
    return lut.data();
}

#if FNX_PLE_X86_SIMD
inline bool cpu_has_avx2_f16c() {
    static const bool ok = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
    }();
    return ok;
}

__attribute__((target("avx2,f16c")))
inline float f16c_h2f(uint16_t dh) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) dh)));
}

__attribute__((target("avx2,f16c")))
void dequant_q8_0_avx2(const uint8_t* __restrict__ row, float* __restrict__ out, int n) {
    const int nb = n / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + (size_t) b * 34;
        uint16_t dh;
        std::memcpy(&dh, p, 2);
        const __m256 vd = _mm256_set1_ps(f16c_h2f(dh));
        const uint8_t* qs = p + 2;
        float* dst = out + (size_t) b * 32;

        const __m128i q0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 0));
        const __m128i q1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 8));
        const __m128i q2 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 16));
        const __m128i q3 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 24));

        _mm256_storeu_ps(dst + 0,  _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0))));
        _mm256_storeu_ps(dst + 8,  _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1))));
        _mm256_storeu_ps(dst + 16, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q2))));
        _mm256_storeu_ps(dst + 24, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q3))));
    }
}

__attribute__((target("avx2,f16c")))
void dequant_iq4_nl_ple_avx2(const uint8_t* __restrict__ src, float* __restrict__ dst_row) {
    alignas(16) static const int8_t kv4[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    const __m128i vkv = _mm_load_si128(reinterpret_cast<const __m128i*>(kv4));
    const __m128i mask = _mm_set1_epi8(0x0f);
    for (int b = 0; b < PLE_DIM / 32; ++b) {
        const uint8_t* p_blk = src + (size_t) b * 18;
        uint16_t dh;
        std::memcpy(&dh, p_blk, 2);
        const __m256 vd = _mm256_set1_ps(f16c_h2f(dh));
        const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p_blk + 2));
        const __m128i lo_idx = _mm_and_si128(q, mask);
        const __m128i hi_idx = _mm_and_si128(_mm_srli_epi16(q, 4), mask);
        const __m128i lo_i8 = _mm_shuffle_epi8(vkv, lo_idx);
        const __m128i hi_i8 = _mm_shuffle_epi8(vkv, hi_idx);

        float* dst = dst_row + (size_t) b * 32;
        _mm256_storeu_ps(dst + 0,  _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8))));
        _mm256_storeu_ps(dst + 8,  _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_i8, 8)))));
        _mm256_storeu_ps(dst + 16, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8))));
        _mm256_storeu_ps(dst + 24, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_i8, 8)))));
    }
}

__attribute__((target("avx2,f16c")))
void dequant_f16_ple_avx2(const uint8_t* __restrict__ src, float* __restrict__ dst_row) {
    for (int j = 0; j < PLE_DIM; j += 8) {
        const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (size_t) j * 2));
        _mm256_storeu_ps(dst_row + j, _mm256_cvtph_ps(h));
    }
}

__attribute__((target("avx2,f16c")))
void dequant_bf16_ple_avx2(const uint8_t* __restrict__ src, float* __restrict__ dst_row) {
    for (int j = 0; j < PLE_DIM; j += 8) {
        const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (size_t) j * 2));
        const __m256i u = _mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16);
        _mm256_storeu_ps(dst_row + j, _mm256_castsi256_ps(u));
    }
}

__attribute__((target("avx2,f16c")))
void dequant_q4_0_ple_avx2(const uint8_t* __restrict__ src, float* __restrict__ dst_row) {
    const __m128i mask = _mm_set1_epi8(0x0f);
    const __m128i bias = _mm_set1_epi8(8);
    for (int b = 0; b < PLE_DIM / 32; ++b) {
        const uint8_t* p_blk = src + (size_t) b * 18;
        uint16_t dh;
        std::memcpy(&dh, p_blk, 2);
        const __m256 vd = _mm256_set1_ps(f16c_h2f(dh));
        const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p_blk + 2));
        const __m128i lo_i8 = _mm_sub_epi8(_mm_and_si128(q, mask), bias);
        const __m128i hi_i8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), mask), bias);
        float* dst = dst_row + (size_t) b * 32;
        _mm256_storeu_ps(dst + 0,  _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8))));
        _mm256_storeu_ps(dst + 8,  _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_i8, 8)))));
        _mm256_storeu_ps(dst + 16, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8))));
        _mm256_storeu_ps(dst + 24, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_i8, 8)))));
    }
}
#endif

inline void dequant_q8_0_scalar(const uint8_t* __restrict__ row, float* __restrict__ out, int n) {
    const float* lut = f16_to_f32_lut();
    for (int b = 0; b < n / 32; ++b) {
        uint16_t dh;
        std::memcpy(&dh, row + (size_t) b * 34, 2);
        const float d = lut[dh];
        for (int j = 0; j < 32; ++j) out[b * 32 + j] = d * (float) (int8_t) row[(size_t) b * 34 + 2 + j];
    }
}

inline void dequant_ple_head(const uint8_t* __restrict__ src, uint32_t type, float* __restrict__ dst_row, bool use_avx2) {
    static const int8_t kv4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
#if FNX_PLE_X86_SIMD
    if (use_avx2) {
        switch (type) {
            case T_F32:    std::memcpy(dst_row, src, (size_t) PLE_DIM * sizeof(float)); return;
            case T_IQ4_NL: dequant_iq4_nl_ple_avx2(src, dst_row); return;
            case T_Q8_0:   dequant_q8_0_avx2(src, dst_row, PLE_DIM); return;
            case T_F16:    dequant_f16_ple_avx2(src, dst_row); return;
            case T_BF16:   dequant_bf16_ple_avx2(src, dst_row); return;
            case T_Q4_0:   dequant_q4_0_ple_avx2(src, dst_row); return;
            default: break;
        }
    }
#else
    (void) use_avx2;
#endif
    const float* lut = f16_to_f32_lut();
    switch (type) {
        case T_F32:
            std::memcpy(dst_row, src, (size_t) PLE_DIM * sizeof(float));
            break;
        case T_F16:
            for (int j = 0; j < PLE_DIM; ++j) {
                uint16_t u;
                std::memcpy(&u, src + (size_t) j * 2, 2);
                dst_row[j] = lut[u];
            }
            break;
        case T_BF16:
            for (int j = 0; j < PLE_DIM; ++j) {
                uint16_t u16;
                std::memcpy(&u16, src + (size_t) j * 2, 2);
                const uint32_t u32 = (uint32_t) u16 << 16;
                std::memcpy(&dst_row[j], &u32, 4);
            }
            break;
        case T_Q8_0:
            dequant_q8_0_scalar(src, dst_row, PLE_DIM);
            break;
        case T_IQ4_NL:
            for (int b = 0; b < PLE_DIM / 32; ++b) {
                const uint8_t* p_blk = src + (size_t) b * 18;
                uint16_t dh;
                std::memcpy(&dh, p_blk, 2);
                const float d = lut[dh];
                const uint8_t* qs = p_blk + 2;
                float* dst = dst_row + b * 32;
                for (int j = 0; j < 16; ++j) {
                    dst[j] = d * kv4[qs[j] & 15];
                    dst[j + 16] = d * kv4[qs[j] >> 4];
                }
            }
            break;
        case T_Q4_0:
            for (int b = 0; b < PLE_DIM / 32; ++b) {
                const uint8_t* p_blk = src + (size_t) b * 18;
                uint16_t dh;
                std::memcpy(&dh, p_blk, 2);
                const float d = lut[dh];
                const uint8_t* qs = p_blk + 2;
                float* dst = dst_row + b * 32;
                for (int j = 0; j < 16; ++j) {
                    dst[j] = d * (float) ((int) (qs[j] & 15) - 8);
                    dst[j + 16] = d * (float) ((int) (qs[j] >> 4) - 8);
                }
            }
            break;
        case T_Q4_1:
            for (int b = 0; b < PLE_DIM / 32; ++b) {
                const uint8_t* p_blk = src + (size_t) b * 20;
                uint16_t dh, mh;
                std::memcpy(&dh, p_blk, 2);
                std::memcpy(&mh, p_blk + 2, 2);
                const float d = lut[dh], mv = lut[mh];
                const uint8_t* qs = p_blk + 4;
                float* dst = dst_row + b * 32;
                for (int j = 0; j < 16; ++j) {
                    dst[j] = d * (float) (qs[j] & 15) + mv;
                    dst[j + 16] = d * (float) (qs[j] >> 4) + mv;
                }
            }
            break;
        case T_Q5_0:
            for (int b = 0; b < PLE_DIM / 32; ++b) {
                const uint8_t* p_blk = src + (size_t) b * 22;
                uint16_t dh;
                uint32_t qh;
                std::memcpy(&dh, p_blk, 2);
                std::memcpy(&qh, p_blk + 2, 4);
                const float d = lut[dh];
                const uint8_t* qs = p_blk + 6;
                float* dst = dst_row + b * 32;
                for (int j = 0; j < 16; ++j) {
                    const int x0 = (int) (qs[j] & 15) | (int) (((qh >> j) & 1u) << 4);
                    const int x1 = (int) (qs[j] >> 4) | (int) (((qh >> (j + 16)) & 1u) << 4);
                    dst[j] = d * (float) (x0 - 16);
                    dst[j + 16] = d * (float) (x1 - 16);
                }
            }
            break;
        case T_Q5_1:
            for (int b = 0; b < PLE_DIM / 32; ++b) {
                const uint8_t* p_blk = src + (size_t) b * 24;
                uint16_t dh, mh;
                uint32_t qh;
                std::memcpy(&dh, p_blk, 2);
                std::memcpy(&mh, p_blk + 2, 2);
                std::memcpy(&qh, p_blk + 4, 4);
                const float d = lut[dh], mv = lut[mh];
                const uint8_t* qs = p_blk + 8;
                float* dst = dst_row + b * 32;
                for (int j = 0; j < 16; ++j) {
                    const int x0 = (int) (qs[j] & 15) | (int) (((qh >> j) & 1u) << 4);
                    const int x1 = (int) (qs[j] >> 4) | (int) (((qh >> (j + 16)) & 1u) << 4);
                    dst[j] = d * (float) x0 + mv;
                    dst[j + 16] = d * (float) x1 + mv;
                }
            }
            break;
        default:
            throw std::runtime_error("slenderengine: unsupported PLE table type " + std::to_string(type));
    }
}

inline void gather_ple_row_prefetched(const Model& m, const int64_t ctx[PLE_ORDERS], float* __restrict__ ple_row, bool use_avx2) {
    const Tensor& pt = *m.ple_table;
    const size_t prb = pt.row_bytes();
    const uint8_t* ptrs[PLE_HEADS];
    for (int n = 2; n <= PLE_ORDERS; ++n) {
        uint64_t mixed = (uint64_t) ctx[0] * m.ple_mult[0];
        for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * m.ple_mult[j];
        for (int gi = 0; gi < 8; ++gi) {
            const int h = (n - 2) * 8 + gi;
            const uint64_t r = mixed % m.ple_vocab[h] + m.ple_off[h];
            const uint8_t* p = pt.data + r * prb;
            ptrs[h] = p;
#if defined(__GNUC__) || defined(__clang__)
            __builtin_prefetch(p, 0, 0);
            if (prb > 64) __builtin_prefetch(p + 64, 0, 0);
#endif
        }
    }
    for (int h = 0; h < PLE_HEADS; ++h) {
        dequant_ple_head(ptrs[h], pt.type, ple_row + (size_t) h * PLE_DIM, use_avx2);
    }
}

// Lightweight persistent CPU thread pool for parallel prefill embedding + PLE gather (T >= 128).
struct PleCpuPool {
    int nworkers = 0;
    std::vector<std::thread> threads;
    std::mutex mu;
    std::condition_variable cv_go, cv_done;
    std::function<void(int, int)> fn;
    uint64_t gen = 0;
    int active = 0;
    bool quit = false;

    PleCpuPool() {
        const unsigned hc = std::thread::hardware_concurrency();
        const int want = (int) env_int("FNX_PLE_CPU_THREADS", 0);
        int nt = want > 0 ? want : (int) std::min(12u, std::max(1u, hc / 2u));
        if (nt < 1) nt = 1;
        nworkers = nt - 1;  // caller thread runs shard 0
        for (int i = 0; i < nworkers; ++i) {
            threads.emplace_back([this, id = i + 1, total = nt] {
                uint64_t seen = 0;
                for (;;) {
                    std::unique_lock<std::mutex> lk(mu);
                    cv_go.wait(lk, [&] { return quit || gen != seen; });
                    if (quit) return;
                    seen = gen;
                    auto job = fn;
                    lk.unlock();
                    job(id, total);
                    lk.lock();
                    if (--active == 0) cv_done.notify_one();
                }
            });
        }
    }

    ~PleCpuPool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            quit = true;
        }
        cv_go.notify_all();
        for (std::thread& t : threads)
            if (t.joinable()) t.join();
    }

    void run(const std::function<void(int, int)>& job) {
        if (nworkers <= 0) {
            job(0, 1);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            fn = job;
            active = nworkers;
            ++gen;
        }
        cv_go.notify_all();
        job(0, nworkers + 1);
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&] { return active == 0; });
        fn = nullptr;
    }
};

inline PleCpuPool& ple_cpu_pool() {
    static PleCpuPool pool;
    return pool;
}

// =================================================================================================
// 2. Zero-Spill GPU Kernels (STACK:0 LOCAL:0)
// =================================================================================================

struct PeerPtrs {
    float* ptr[NCARD];
    unsigned* flag[NCARD];
};

__device__ __forceinline__ uint4 ple_ld_cv_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

__device__ __forceinline__ int ple_ld_cv_s32(const int* p) {
    int v;
    asm volatile("ld.global.cv.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ unsigned ple_ld_cv_u32(const unsigned* p) {
    unsigned v;
    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ float ple_wsum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float ple_block_sum(float v, float* sh) {
    v = ple_wsum(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = (blockDim.x + 31) >> 5;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float s = 0.f;
    for (int i = 0; i < nw; ++i) s += sh[i];
    return s;
}

__device__ __forceinline__ float ple_sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float ple_silu(float x) { return x / (1.0f + __expf(-x)); }

// Card 0 decode pre-Layer-0 ingest: unpacks emb -> b0.R (HC=4) + b0.ctl AND pushes emb+ctl via PLX P2P to cards 1..NCARD-1.
__global__ void __launch_bounds__(256)
k_emb_p2p_bcast(const float* d_emb0, float* __restrict__ d_R0, int* __restrict__ d_ctl0,
                PeerPtrs peers, int T) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= T) return;
    constexpr int N4 = N / 4;
    if (t == 0 && tid < 2) {
        const int cv = ple_ld_cv_s32(reinterpret_cast<const int*>(d_emb0 + (size_t) T * N) + tid);
        d_ctl0[tid] = cv;
#pragma unroll
        for (int p = 1; p < NCARD; ++p) {
            int* pctl = reinterpret_cast<int*>(peers.ptr[p] + (size_t) T * N) + tid;
            asm volatile("st.global.s32 [%0], %1;" :: "l"(pctl), "r"(cv) : "memory");
        }
    }
    const uint4* src = reinterpret_cast<const uint4*>(d_emb0 + (size_t) t * N);
    for (int i = tid; i < N4; i += 256) {
        const uint4 v = ple_ld_cv_u4(src + i);
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            reinterpret_cast<uint4*>(d_R0 + (size_t) t * D + (size_t) s * N)[i] = v;
        }
#pragma unroll
        for (int p = 1; p < NCARD; ++p) {
            uint4* pdst = reinterpret_cast<uint4*>(peers.ptr[p] + (size_t) t * N) + i;
            asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
                         :: "l"(pdst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        }
    }
    __syncthreads();
    if (tid == 0) {
        const unsigned tag = ple_ld_cv_u32(reinterpret_cast<const unsigned*>(d_emb0 + (size_t) T * N) + 1);
        asm volatile("fence.acq_rel.sys;" ::: "memory");
#pragma unroll
        for (int p = 1; p < NCARD; ++p) {
            asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(peers.flag[p] + t), "r"(tag) : "memory");
        }
    }
    __syncthreads();
    fnx_pdl::pdl_trigger();
}

// Peer cards 1..NCARD-1 decode pre-Layer-0 ingest: waits for Card 0 P2P doorbell, unpacks emb -> b.R (HC=4) + b.ctl.
__global__ void __launch_bounds__(256)
k_emb_p2p_recv(const float* d_emb_in, const unsigned* d_flag,
               unsigned* __restrict__ d_seen, float* __restrict__ d_R, int* __restrict__ d_ctl,
               unsigned* __restrict__ err_dev, int T) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= T) return;
    if (tid == 0) {
        const unsigned prev = d_seen[t];
        unsigned v = prev;
        int spin = 0;
        const long long t0 = clock64();
        for (;;) {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(d_flag + t) : "memory");
            if (v != prev) break;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            if (++spin >= 64) __nanosleep(32);
#endif
            if (clock64() - t0 > 4000000000LL) {
                atomicOr(err_dev, 32u);
                break;
            }
        }
        d_seen[t] = v;
    }
    __syncthreads();
    if (t == 0 && tid < 2) {
        d_ctl[tid] = ple_ld_cv_s32(reinterpret_cast<const int*>(d_emb_in + (size_t) T * N) + tid);
    }
    constexpr int N4 = N / 4;
    const uint4* src = reinterpret_cast<const uint4*>(d_emb_in + (size_t) t * N);
    for (int i = tid; i < N4; i += 256) {
        const uint4 v = ple_ld_cv_u4(src + i);
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            reinterpret_cast<uint4*>(d_R + (size_t) t * D + (size_t) s * N)[i] = v;
        }
    }
    __syncthreads();
    fnx_pdl::pdl_trigger();
}

// In-graph wait + L1-bypass copy right before Layer 1 (PLE_LAYER) quantize_q8_1(b.ple_emb):
// Copy Engine writes d_ple_peer[c] then d_ple_flag[c] = tag (0 SM kernels on ple_st -> 100% deadlock-free!).
// Every block executes ld.acquire.sys + ld.global.cv.v4.u32 from d_ple_peer[c] and writes b.ple_emb on b.st,
// guaranteeing 100% L1/L2 coherence on all SMs for quantize_q8_1 and LoRA (zero stale L1 reads across tokens!).
__global__ void __launch_bounds__(256)
k_ple_wait_copy(const float* d_ple_in, float* __restrict__ d_ple_out,
                const unsigned* d_flag, const unsigned* tagp,
                unsigned* __restrict__ err_dev, int T) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= T) return;
    if (tid == 0) {
        const unsigned tag = ple_ld_cv_u32(tagp);
        int spin = 0;
        const long long t0 = clock64();
        for (;;) {
            unsigned v;
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(d_flag) : "memory");
            if (v == tag) break;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            if (++spin >= 64) __nanosleep(32);
#endif
            if (clock64() - t0 > 4000000000LL) {
                atomicOr(err_dev, 64u);
                break;
            }
        }
    }
    __syncthreads();
    constexpr int N4 = N / 4;
    const uint4* src = reinterpret_cast<const uint4*>(d_ple_in + (size_t) t * N);
    uint4* dst = reinterpret_cast<uint4*>(d_ple_out + (size_t) t * N);
    for (int i = tid; i < N4; i += 256) {
        dst[i] = ple_ld_cv_u4(src + i);
    }
}

// Single-launch 0-ULP fused PLE gate + norm + dilated causal conv + residual add + hist shift for T == 1 decode.
// Zero local arrays (STACK:0 LOCAL:0), zero intermediate gated/normd VRAM traffic, zero re-read of R.
__global__ void __launch_bounds__(1024)
k_ple_fused_t1(float* R, const float* key, const float* value,
               const float* __restrict__ nk, const float* __restrict__ nq, const float* __restrict__ nc,
               const float* __restrict__ convw, float* hist, float eps) {
    fnx_pdl::pdl_wait();
    fnx_pdl::pdl_barrier_ptr(R);
    fnx_pdl::pdl_barrier_ptr(key);
    fnx_pdl::pdl_barrier_ptr(value);
    fnx_pdl::pdl_barrier_ptr(hist);
    const int c = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float sh[32];

    const int i0 = tid;
    const int i1 = tid + 1024;
    const int i2 = tid + 2048;

    const float kk0 = i0 < N ? key[c * N + i0] : 0.f;
    const float kk1 = i1 < N ? key[c * N + i1] : 0.f;
    const float kk2 = i2 < N ? key[c * N + i2] : 0.f;

    const float qq0 = i0 < N ? R[c * N + i0] : 0.f;
    const float qq1 = i1 < N ? R[c * N + i1] : 0.f;
    const float qq2 = i2 < N ? R[c * N + i2] : 0.f;

    float vv0 = i0 < N ? value[i0] : 0.f;
    float vv1 = i1 < N ? value[i1] : 0.f;
    float vv2 = i2 < N ? value[i2] : 0.f;

    // Lock exact FMA accumulation order to match k_ple_gate's r=0,1,2 loop to 0 ULP!
    float sk = fmaf(kk1, kk1, __fmul_rn(kk0, kk0));
    float sq = fmaf(qq1, qq1, __fmul_rn(qq0, qq0));
    if constexpr (N > 2048) {
        sk = fmaf(kk2, kk2, sk);
        sq = fmaf(qq2, qq2, sq);
    }
    const float rk = rsqrtf(ple_block_sum(sk, sh) / (float) N + eps);
    const float rq = rsqrtf(ple_block_sum(sq, sh) / (float) N + eps);

    float dot = 0.f;
    if (i0 < N) dot = __fmul_rn(__fmul_rn(__fmul_rn(kk0, rk), nk[c * N + i0]), __fmul_rn(__fmul_rn(qq0, rq), nq[c * N + i0]));
    if (i1 < N) dot = fmaf(__fmul_rn(__fmul_rn(kk1, rk), nk[c * N + i1]), __fmul_rn(__fmul_rn(qq1, rq), nq[c * N + i1]), dot);
    if constexpr (N > 2048) {
        if (i2 < N) dot = fmaf(__fmul_rn(__fmul_rn(kk2, rk), nk[c * N + i2]), __fmul_rn(__fmul_rn(qq2, rq), nq[c * N + i2]), dot);
    }

    const float sc = ple_block_sum(dot, sh) / sqrtf((float) N);
    const float gate = ple_sigm((sc > 0.f ? 1.f : (sc < 0.f ? -1.f : 0.f)) * sqrtf(fmaxf(fabsf(sc), 1e-6f)));

    vv0 = __fmul_rn(vv0, gate);
    vv1 = __fmul_rn(vv1, gate);
    vv2 = __fmul_rn(vv2, gate);
    float sg = fmaf(vv1, vv1, __fmul_rn(vv0, vv0));
    if constexpr (N > 2048) sg = fmaf(vv2, vv2, sg);
    const float rg = rsqrtf(ple_block_sum(sg, sh) / (float) N + eps);

    auto apply_ch = [&](int i, float qv, float gv) {
        if (i >= N) return;
        const int ch = c * N + i;
        const float xt = __fmul_rn(__fmul_rn(gv, rg), nc[ch]);
        const float h0 = hist[0 * D + ch];
        const float h1 = hist[1 * D + ch];
        const float h2 = hist[2 * D + ch];
        const float h3 = hist[3 * D + ch];
        const float h4 = hist[4 * D + ch];
        const float h5 = hist[5 * D + ch];
        const float h6 = hist[6 * D + ch];
        const float h7 = hist[7 * D + ch];
        const float h8 = hist[8 * D + ch];
        const float w0 = convw[ch * 4 + 0];
        const float w1 = convw[ch * 4 + 1];
        const float w2 = convw[ch * 4 + 2];
        const float w3 = convw[ch * 4 + 3];
        // Lock exact FMA order to match k_ple_conv SASS (w1*h3 first, then +w0*h0, +w2*h6, +w3*xt) to 0 ULP!
        const float s = fmaf(w3, xt, fmaf(w2, h6, fmaf(w0, h0, __fmul_rn(w1, h3))));
        R[ch] = __fadd_rn(qv, __fadd_rn(gv, ple_silu(s)));
        hist[0 * D + ch] = h1;
        hist[1 * D + ch] = h2;
        hist[2 * D + ch] = h3;
        hist[3 * D + ch] = h4;
        hist[4 * D + ch] = h5;
        hist[5 * D + ch] = h6;
        hist[6 * D + ch] = h7;
        hist[7 * D + ch] = h8;
        hist[8 * D + ch] = xt;
    };
    apply_ch(i0, qq0, vv0);
    apply_ch(i1, qq1, vv1);
    apply_ch(i2, qq2, vv2);
    __syncthreads();
    fnx_pdl::pdl_trigger();
}

// Phase 1 of batched/prefill PLE post-op: emits ONLY 2 floats (gate, rg) per (row, stream) — 0-ULP identical to k_ple_gate.
// Cuts intermediate VRAM traffic from 2*C*D*4 (256 MB at C=4096) down to 2*C*HC*4 (128 KB, fits in L2!).
__global__ void __launch_bounds__(1024)
k_ple_gate_scalars(const float* R, const float* key, const float* value,
                   const float* __restrict__ nk, const float* __restrict__ nq,
                   float2* __restrict__ out_scalars, float eps) {
    fnx_pdl::pdl_wait();
    fnx_pdl::pdl_barrier_ptr(R);
    fnx_pdl::pdl_barrier_ptr(key);
    fnx_pdl::pdl_barrier_ptr(value);
    const int t = blockIdx.y;
    const int c = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float sh[32];

    const int i0 = tid;
    const int i1 = tid + 1024;
    const int i2 = tid + 2048;
    const size_t base = (size_t) t * D + (size_t) c * N;
    const size_t vbase = (size_t) t * N;

    const float kk0 = i0 < N ? key[base + i0] : 0.f;
    const float kk1 = i1 < N ? key[base + i1] : 0.f;
    const float kk2 = i2 < N ? key[base + i2] : 0.f;

    const float qq0 = i0 < N ? R[base + i0] : 0.f;
    const float qq1 = i1 < N ? R[base + i1] : 0.f;
    const float qq2 = i2 < N ? R[base + i2] : 0.f;

    float vv0 = i0 < N ? value[vbase + i0] : 0.f;
    float vv1 = i1 < N ? value[vbase + i1] : 0.f;
    float vv2 = i2 < N ? value[vbase + i2] : 0.f;

    float sk = fmaf(kk1, kk1, __fmul_rn(kk0, kk0));
    float sq = fmaf(qq1, qq1, __fmul_rn(qq0, qq0));
    if constexpr (N > 2048) {
        sk = fmaf(kk2, kk2, sk);
        sq = fmaf(qq2, qq2, sq);
    }
    const float rk = rsqrtf(ple_block_sum(sk, sh) / (float) N + eps);
    const float rq = rsqrtf(ple_block_sum(sq, sh) / (float) N + eps);

    float dot = 0.f;
    if (i0 < N) dot = __fmul_rn(__fmul_rn(__fmul_rn(kk0, rk), nk[c * N + i0]), __fmul_rn(__fmul_rn(qq0, rq), nq[c * N + i0]));
    if (i1 < N) dot = fmaf(__fmul_rn(__fmul_rn(kk1, rk), nk[c * N + i1]), __fmul_rn(__fmul_rn(qq1, rq), nq[c * N + i1]), dot);
    if constexpr (N > 2048) {
        if (i2 < N) dot = fmaf(__fmul_rn(__fmul_rn(kk2, rk), nk[c * N + i2]), __fmul_rn(__fmul_rn(qq2, rq), nq[c * N + i2]), dot);
    }

    const float sc = ple_block_sum(dot, sh) / sqrtf((float) N);
    const float gate = ple_sigm((sc > 0.f ? 1.f : (sc < 0.f ? -1.f : 0.f)) * sqrtf(fmaxf(fabsf(sc), 1e-6f)));

    vv0 = __fmul_rn(vv0, gate);
    vv1 = __fmul_rn(vv1, gate);
    vv2 = __fmul_rn(vv2, gate);
    float sg = fmaf(vv1, vv1, __fmul_rn(vv0, vv0));
    if constexpr (N > 2048) sg = fmaf(vv2, vv2, sg);
    const float rg = rsqrtf(ple_block_sum(sg, sh) / (float) N + eps);

    if (tid == 0) {
        out_scalars[(size_t) t * HC + c] = make_float2(gate, rg);
    }
    __syncthreads();
    fnx_pdl::pdl_trigger();
}

// Phase 2 (Decode T = 2..16): dilated causal conv + hsnap + hist update directly from (value, scalars). Zero local arrays.
__global__ void __launch_bounds__(256)
k_ple_conv_decode(float* R, const float* value, const float2* scalars,
                  const float* __restrict__ nc, const float* __restrict__ w,
                  float* hist, float* hsnap, int T) {
    fnx_pdl::pdl_wait();
    fnx_pdl::pdl_barrier_ptr(scalars);
    fnx_pdl::pdl_barrier_ptr(value);
    fnx_pdl::pdl_barrier_ptr(R);
    fnx_pdl::pdl_barrier_ptr(hist);
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= D) return;
    constexpr int H = 9;
    const int c = ch / N;
    const int i = ch - c * N;
    const float ncv = nc[ch];
    float h0 = hist[0 * D + ch], h1 = hist[1 * D + ch], h2 = hist[2 * D + ch];
    float h3 = hist[3 * D + ch], h4 = hist[4 * D + ch], h5 = hist[5 * D + ch];
    float h6 = hist[6 * D + ch], h7 = hist[7 * D + ch], h8 = hist[8 * D + ch];
    const float w0 = w[ch * 4 + 0], w1 = w[ch * 4 + 1], w2 = w[ch * 4 + 2], w3 = w[ch * 4 + 3];
    for (int t = 0; t < T; ++t) {
        const float2 sc = scalars[(size_t) t * HC + c];
        const float gv = __fmul_rn(value[(size_t) t * N + i], sc.x);
        const float xt = __fmul_rn(__fmul_rn(gv, sc.y), ncv);
        const float s = fmaf(w3, xt, fmaf(w2, h6, fmaf(w0, h0, __fmul_rn(w1, h3))));
        R[(size_t) t * D + ch] = __fadd_rn(R[(size_t) t * D + ch], __fadd_rn(gv, ple_silu(s)));
        h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = h5; h5 = h6; h6 = h7; h7 = h8; h8 = xt;
        if (t + 1 < T) {
            const size_t base = (size_t) t * H * D + ch;
            hsnap[base + 0 * D] = h0; hsnap[base + 1 * D] = h1; hsnap[base + 2 * D] = h2;
            hsnap[base + 3 * D] = h3; hsnap[base + 4 * D] = h4; hsnap[base + 5 * D] = h5;
            hsnap[base + 6 * D] = h6; hsnap[base + 7 * D] = h7; hsnap[base + 8 * D] = h8;
        }
    }
    hist[0 * D + ch] = h0; hist[1 * D + ch] = h1; hist[2 * D + ch] = h2;
    hist[3 * D + ch] = h3; hist[4 * D + ch] = h4; hist[5 * D + ch] = h5;
    hist[6 * D + ch] = h6; hist[7 * D + ch] = h7; hist[8 * D + ch] = h8;
    __syncthreads();
    fnx_pdl::pdl_trigger();
}

// Phase 2 (Prefill C rows): tile-parallel (TILE_T = 64) dilated causal conv + residual add directly from (value, scalars).
// Zero hsnap writes (eliminates 1.12 GB dead writes at C=4096), zero gated/normd scratch traffic, STACK:0 LOCAL:0, 0-ULP exact!
constexpr int PLE_PF_TILE_T = 64;

__global__ void __launch_bounds__(256)
k_ple_conv_batch(float* R, const float* value, const float2* scalars,
                 const float* __restrict__ nc, const float* __restrict__ w,
                 float* hist_in, float* hist_out, int C) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= D) return;
    const int t0 = blockIdx.y * PLE_PF_TILE_T;
    if (t0 >= C) return;
    const int t1 = (t0 + PLE_PF_TILE_T < C) ? (t0 + PLE_PF_TILE_T) : C;

    const int c = ch / N;
    const int i = ch - c * N;
    const float ncv = nc[ch];
    const float w0 = w[ch * 4 + 0], w1 = w[ch * 4 + 1], w2 = w[ch * 4 + 2], w3 = w[ch * 4 + 3];

    auto load_normd = [&](int t) -> float {
        if (t < 0) return hist_in[(t + 9) * D + ch];
        const float2 sc = scalars[(size_t) t * HC + c];
        return __fmul_rn(__fmul_rn(__fmul_rn(value[(size_t) t * N + i], sc.x), sc.y), ncv);
    };

    float h0 = load_normd(t0 - 9), h1 = load_normd(t0 - 8), h2 = load_normd(t0 - 7);
    float h3 = load_normd(t0 - 6), h4 = load_normd(t0 - 5), h5 = load_normd(t0 - 4);
    float h6 = load_normd(t0 - 3), h7 = load_normd(t0 - 2), h8 = load_normd(t0 - 1);

    for (int t = t0; t < t1; ++t) {
        const float2 sc = scalars[(size_t) t * HC + c];
        const float gv = __fmul_rn(value[(size_t) t * N + i], sc.x);
        const float xt = __fmul_rn(__fmul_rn(gv, sc.y), ncv);
        const float s = fmaf(w3, xt, fmaf(w2, h6, fmaf(w0, h0, __fmul_rn(w1, h3))));
        R[(size_t) t * D + ch] = __fadd_rn(R[(size_t) t * D + ch], __fadd_rn(gv, ple_silu(s)));
        h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = h5; h5 = h6; h6 = h7; h7 = h8; h8 = xt;
    }

    if (t1 == C) {
        float* hdst = (t0 == 0) ? hist_in : hist_out;
        hdst[0 * D + ch] = h0; hdst[1 * D + ch] = h1; hdst[2 * D + ch] = h2;
        hdst[3 * D + ch] = h3; hdst[4 * D + ch] = h4; hdst[5 * D + ch] = h5;
        hdst[6 * D + ch] = h6; hdst[7 * D + ch] = h7; hdst[8 * D + ch] = h8;
    }
}

// =================================================================================================
// 3. Per-Engine PleP2pState Manager
// =================================================================================================

constexpr int PLE_PF_PASS = 8;  // matches Engine::PF_PASS

struct PleP2pState {
    int devs[NCARD] = {};
    int p0 = 1, q0 = 2, q1 = 3;  // 2x2-PIX binomial tree routing for TP4 (p0=1 for TP2)
    bool ok = false;

    // Dedicated high-priority non-blocking side streams (zero conflict with b.st2!)
    cudaStream_t ple_st[NCARD] = {};

    // Decode emb+ctl single-uplink + P2P buffers
    float* h_emb_ctl[2] = {};
    float* d_emb_peer[NCARD] = {};
    unsigned* d_emb_flag[NCARD] = {};
    unsigned* d_emb_seen[NCARD] = {};

    // Decode async PLE overlap buffers (pure Copy-Engine H2D + P2P into d_ple_peer + 4B tag DMA, zero SM kernels!)
    float* h_ple_buf[2] = {};
    unsigned* h_ple_tag[2] = {};
    float* d_ple_peer[NCARD] = {};
    unsigned* d_ple_flag[NCARD] = {};
    cudaEvent_t ev_dec_ple_h2d[2] = {};
    cudaEvent_t ev_dec_ple_s1[2] = {};

    // Prefill single-uplink + 2-step P2P binomial tree events
    cudaEvent_t ev_emb_h2d[PLE_PF_PASS] = {};
    cudaEvent_t ev_emb_s1[PLE_PF_PASS] = {};
    cudaEvent_t ev_emb_done[NCARD][PLE_PF_PASS] = {};

    cudaEvent_t ev_boak_free[NCARD][PLE_PF_PASS] = {};
    cudaEvent_t ev_ple_h2d[PLE_PF_PASS] = {};
    cudaEvent_t ev_ple_s1[PLE_PF_PASS] = {};
    cudaEvent_t ev_ple_done[NCARD][PLE_PF_PASS] = {};

    cudaEvent_t ev_draft_h2d = nullptr;
    cudaEvent_t ev_draft_s1 = nullptr;
    cudaEvent_t ev_draft_done[NCARD] = {};
};

std::mutex g_ple_mu;
std::unordered_map<const Engine*, std::shared_ptr<PleP2pState>> g_ple_map;

inline std::shared_ptr<PleP2pState> ple_find(const Engine* eng) {
    std::lock_guard<std::mutex> lk(g_ple_mu);
    auto it = g_ple_map.find(eng);
    return it == g_ple_map.end() ? nullptr : it->second;
}

std::shared_ptr<PleP2pState> ple_ensure(const Engine* eng, const std::vector<CardBuf*>& cb) {
    if (!active_for(cb)) return nullptr;
    {
        std::lock_guard<std::mutex> lk(g_ple_mu);
        auto it = g_ple_map.find(eng);
        if (it != g_ple_map.end()) return it->second->ok ? it->second : nullptr;
    }

    auto st = std::make_shared<PleP2pState>();
    for (int c = 0; c < NCARD; ++c) st->devs[c] = cb[(size_t) c]->dev;
    if constexpr (NCARD == 4) {
        st->p0 = 1;
        st->q0 = 2;
        st->q1 = 3;
    } else if constexpr (NCARD == 2) {
        st->p0 = 1;
    }

    const size_t emb_bytes = ((size_t) MAXT * N + 4u) * sizeof(float);
    const size_t ple_bytes = (size_t) MAXT * N * sizeof(float);
    const size_t flag_bytes = (size_t) MAXT * sizeof(unsigned);

    ck(cudaSetDevice(st->devs[0]), "ple_p2p set dev0");
    for (int s = 0; s < 2; ++s) {
        void* pe = nullptr;
        void* pp = nullptr;
        void* pt = nullptr;
        ck(cudaHostAlloc(&pe, emb_bytes, cudaHostAllocPortable), "ple_p2p h_emb_ctl");
        ck(cudaHostAlloc(&pp, ple_bytes, cudaHostAllocPortable), "ple_p2p h_ple_buf");
        ck(cudaHostAlloc(&pt, sizeof(unsigned), cudaHostAllocPortable), "ple_p2p h_ple_tag");
        std::memset(pe, 0, emb_bytes);
        std::memset(pp, 0, ple_bytes);
        std::memset(pt, 0, sizeof(unsigned));
        st->h_emb_ctl[s] = static_cast<float*>(pe);
        st->h_ple_buf[s] = static_cast<float*>(pp);
        st->h_ple_tag[s] = static_cast<unsigned*>(pt);
        ck(cudaEventCreateWithFlags(&st->ev_dec_ple_h2d[s], cudaEventDisableTiming), "ple_p2p dec ev");
    }

    for (int c = 0; c < NCARD; ++c) {
        ck(cudaSetDevice(st->devs[c]), "ple_p2p set dev");
        int lo_prio = 0, hi_prio = 0;
        if (cudaDeviceGetStreamPriorityRange(&lo_prio, &hi_prio) == cudaSuccess && hi_prio != lo_prio) {
            ck(cudaStreamCreateWithPriority(&st->ple_st[c], cudaStreamNonBlocking, hi_prio), "ple_p2p hi stream");
        } else {
            cudaGetLastError();
            ck(cudaStreamCreateWithFlags(&st->ple_st[c], cudaStreamNonBlocking), "ple_p2p stream");
        }
        st->d_emb_peer[c] = static_cast<float*>(slender::kernels::slender_cuda_peer_alloc(emb_bytes));
        st->d_emb_flag[c] = static_cast<unsigned*>(slender::kernels::slender_cuda_peer_alloc(flag_bytes));
        st->d_ple_peer[c] = static_cast<float*>(slender::kernels::slender_cuda_peer_alloc(ple_bytes));
        st->d_ple_flag[c] = static_cast<unsigned*>(slender::kernels::slender_cuda_peer_alloc(flag_bytes));
        ck(cudaMalloc(&st->d_emb_seen[c], flag_bytes), "ple_p2p d_emb_seen");
        ck(cudaMemset(st->d_emb_seen[c], 0, flag_bytes), "ple_p2p d_emb_seen zero");
        if (!st->d_emb_peer[c] || !st->d_emb_flag[c] || !st->d_ple_peer[c] || !st->d_ple_flag[c]) {
            throw std::runtime_error("ple_p2p: peer buffer allocation failed");
        }
        for (int j = 0; j < PLE_PF_PASS; ++j) {
            ck(cudaEventCreateWithFlags(&st->ev_emb_done[c][j], cudaEventDisableTiming), "ple_p2p ev");
            ck(cudaEventCreateWithFlags(&st->ev_boak_free[c][j], cudaEventDisableTiming), "ple_p2p ev");
            ck(cudaEventCreateWithFlags(&st->ev_ple_done[c][j], cudaEventDisableTiming), "ple_p2p ev");
        }
        ck(cudaEventCreateWithFlags(&st->ev_draft_done[c], cudaEventDisableTiming), "ple_p2p ev");
    }

    ck(cudaSetDevice(st->devs[0]), "ple_p2p set dev0");
    for (int j = 0; j < PLE_PF_PASS; ++j) {
        ck(cudaEventCreateWithFlags(&st->ev_emb_h2d[j], cudaEventDisableTiming), "ple_p2p ev");
        ck(cudaEventCreateWithFlags(&st->ev_ple_h2d[j], cudaEventDisableTiming), "ple_p2p ev");
    }
    ck(cudaEventCreateWithFlags(&st->ev_draft_h2d, cudaEventDisableTiming), "ple_p2p ev");
    if constexpr (NCARD == 4) {
        // ev_*_s1 are recorded on q0's stream (re-created on topology change if q0 != 2, or created on q0 below).
        ck(cudaSetDevice(st->devs[st->q0]), "ple_p2p set q0");
        for (int s = 0; s < 2; ++s) {
            ck(cudaEventCreateWithFlags(&st->ev_dec_ple_s1[s], cudaEventDisableTiming), "ple_p2p dec s1 ev");
        }
        for (int j = 0; j < PLE_PF_PASS; ++j) {
            ck(cudaEventCreateWithFlags(&st->ev_emb_s1[j], cudaEventDisableTiming), "ple_p2p ev");
            ck(cudaEventCreateWithFlags(&st->ev_ple_s1[j], cudaEventDisableTiming), "ple_p2p ev");
        }
        ck(cudaEventCreateWithFlags(&st->ev_draft_s1, cudaEventDisableTiming), "ple_p2p ev");
    }
    ck(cudaSetDevice(st->devs[0]), "ple_p2p set dev0");
    st->ok = true;

    {
        std::lock_guard<std::mutex> lk(g_ple_mu);
        auto it = g_ple_map.find(eng);
        if (it == g_ple_map.end()) {
            g_ple_map[eng] = st;
            return st;
        }
        return it->second->ok ? it->second : nullptr;
    }
}

void recreate_s1_events_on_q0(PleP2pState& st) {
    if constexpr (NCARD == 4) {
        for (int s = 0; s < 2; ++s) {
            if (st.ev_dec_ple_s1[s]) { cudaEventDestroy(st.ev_dec_ple_s1[s]); st.ev_dec_ple_s1[s] = nullptr; }
        }
        for (int j = 0; j < PLE_PF_PASS; ++j) {
            if (st.ev_emb_s1[j]) { cudaEventDestroy(st.ev_emb_s1[j]); st.ev_emb_s1[j] = nullptr; }
            if (st.ev_ple_s1[j]) { cudaEventDestroy(st.ev_ple_s1[j]); st.ev_ple_s1[j] = nullptr; }
        }
        if (st.ev_draft_s1) { cudaEventDestroy(st.ev_draft_s1); st.ev_draft_s1 = nullptr; }
        ck(cudaSetDevice(st.devs[st.q0]), "ple_p2p set q0");
        for (int s = 0; s < 2; ++s) {
            ck(cudaEventCreateWithFlags(&st.ev_dec_ple_s1[s], cudaEventDisableTiming), "ple_p2p dec s1 ev");
        }
        for (int j = 0; j < PLE_PF_PASS; ++j) {
            ck(cudaEventCreateWithFlags(&st.ev_emb_s1[j], cudaEventDisableTiming), "ple_p2p ev");
            ck(cudaEventCreateWithFlags(&st.ev_ple_s1[j], cudaEventDisableTiming), "ple_p2p ev");
        }
        ck(cudaEventCreateWithFlags(&st.ev_draft_s1, cudaEventDisableTiming), "ple_p2p ev");
    }
}

// Generic single-uplink H2D (Card 0) + 2-step PLX P2P binomial tree broadcast helper for prefill.
void bcast_host_to_cards(PleP2pState& st, float* const dst_ptrs[NCARD], const float* host_src, size_t bytes,
                         cudaEvent_t ev_h2d, cudaEvent_t ev_s1, cudaEvent_t ev_done[NCARD],
                         const cudaEvent_t* wait_free) {
    if (bytes == 0) return;
    // Step 0: Single-uplink H2D to Card 0
    ck(cudaSetDevice(st.devs[0]), "ple_p2p set dev0");
    if (wait_free && wait_free[0]) ck(cudaStreamWaitEvent(st.ple_st[0], wait_free[0], 0), "ple_p2p wait free0");
    ck(cudaMemcpyAsync(dst_ptrs[0], host_src, bytes, cudaMemcpyHostToDevice, st.ple_st[0]), "ple_p2p h2d0");
    ck(cudaEventRecord(ev_h2d, st.ple_st[0]), "ple_p2p rec h2d");
    ck(cudaEventRecord(ev_done[0], st.ple_st[0]), "ple_p2p rec done0");

    if constexpr (NCARD == 2) {
        const int p0 = st.p0;
        ck(cudaSetDevice(st.devs[p0]), "ple_p2p set p0");
        ck(cudaStreamWaitEvent(st.ple_st[p0], ev_h2d, 0), "ple_p2p wait h2d");
        if (wait_free && wait_free[p0]) ck(cudaStreamWaitEvent(st.ple_st[p0], wait_free[p0], 0), "ple_p2p wait free1");
        ck(cudaMemcpyPeerAsync(dst_ptrs[p0], st.devs[p0], dst_ptrs[0], st.devs[0], bytes, st.ple_st[p0]), "ple_p2p peer 0->1");
        ck(cudaEventRecord(ev_done[p0], st.ple_st[p0]), "ple_p2p rec done1");
    } else if constexpr (NCARD == 4) {
        const int p0 = st.p0, q0 = st.q0, q1 = st.q1;
        // Step 1a: 0 -> p0 (dedicated PIX link, in parallel with Step 1b 0 -> q0!)
        ck(cudaSetDevice(st.devs[p0]), "ple_p2p set p0");
        ck(cudaStreamWaitEvent(st.ple_st[p0], ev_h2d, 0), "ple_p2p wait h2d p0");
        if (wait_free && wait_free[p0]) ck(cudaStreamWaitEvent(st.ple_st[p0], wait_free[p0], 0), "ple_p2p wait free p0");
        ck(cudaMemcpyPeerAsync(dst_ptrs[p0], st.devs[p0], dst_ptrs[0], st.devs[0], bytes, st.ple_st[p0]), "ple_p2p peer 0->p0");
        ck(cudaEventRecord(ev_done[p0], st.ple_st[p0]), "ple_p2p rec done p0");

        // Step 1b: 0 -> q0 (dedicated PXB link, in parallel with Step 1a 0 -> p0!)
        ck(cudaSetDevice(st.devs[q0]), "ple_p2p set q0");
        ck(cudaStreamWaitEvent(st.ple_st[q0], ev_h2d, 0), "ple_p2p wait h2d q0");
        if (wait_free && wait_free[q0]) ck(cudaStreamWaitEvent(st.ple_st[q0], wait_free[q0], 0), "ple_p2p wait free q0");
        ck(cudaMemcpyPeerAsync(dst_ptrs[q0], st.devs[q0], dst_ptrs[0], st.devs[0], bytes, st.ple_st[q0]), "ple_p2p peer 0->q0");
        ck(cudaEventRecord(ev_s1, st.ple_st[q0]), "ple_p2p rec s1");
        ck(cudaEventRecord(ev_done[q0], st.ple_st[q0]), "ple_p2p rec done q0");

        // Step 2: q0 -> q1 (dedicated PIX link after 0 -> q0 finishes)
        ck(cudaSetDevice(st.devs[q1]), "ple_p2p set q1");
        ck(cudaStreamWaitEvent(st.ple_st[q1], ev_s1, 0), "ple_p2p wait s1 q1");
        if (wait_free && wait_free[q1]) ck(cudaStreamWaitEvent(st.ple_st[q1], wait_free[q1], 0), "ple_p2p wait free q1");
        ck(cudaMemcpyPeerAsync(dst_ptrs[q1], st.devs[q1], dst_ptrs[q0], st.devs[q0], bytes, st.ple_st[q1]), "ple_p2p peer q0->q1");
        ck(cudaEventRecord(ev_done[q1], st.ple_st[q1]), "ple_p2p rec done q1");
    } else {
        for (int c = 1; c < NCARD; ++c) {
            ck(cudaSetDevice(st.devs[c]), "ple_p2p set c");
            ck(cudaStreamWaitEvent(st.ple_st[c], ev_h2d, 0), "ple_p2p wait h2d");
            if (wait_free && wait_free[c]) ck(cudaStreamWaitEvent(st.ple_st[c], wait_free[c], 0), "ple_p2p wait free c");
            ck(cudaMemcpyPeerAsync(dst_ptrs[c], st.devs[c], dst_ptrs[0], st.devs[0], bytes, st.ple_st[c]), "ple_p2p peer 0->c");
            ck(cudaEventRecord(ev_done[c], st.ple_st[c]), "ple_p2p rec done c");
        }
    }
}

}  // namespace

// =================================================================================================
// 4. Public API Implementations
// =================================================================================================

void dequant_q8_0_row(const uint8_t* row, float* out, int n) {
#if FNX_PLE_X86_SIMD
    if (cpu_has_avx2_f16c()) {
        dequant_q8_0_avx2(row, out, n);
        return;
    }
#endif
    dequant_q8_0_scalar(row, out, n);
}

void embed_ple_from_ctx(const Model& m, int T, const int64_t (*ctx)[PLE_ORDERS], float* ple) {
    if constexpr (PLE_HEADS * PLE_DIM != N) {
        std::memset(ple, 0, (size_t) T * N * sizeof(float));
    }
#if FNX_PLE_X86_SIMD
    const bool use_avx2 = cpu_has_avx2_f16c();
#else
    const bool use_avx2 = false;
#endif
    for (int t = 0; t < T; ++t) {
        gather_ple_row_prefetched(m, ctx[t], ple + (size_t) t * N, use_avx2);
    }
}

void embed_rows_fast(const Model& m, const std::vector<Engine::Image>& images, const SplitLoraSet* lora,
                     int p0, int T, const std::function<int(int)>& tok_at_cell, float* emb, float* ple) {
    if constexpr (PLE_HEADS * PLE_DIM != N) {
        std::memset(ple, 0, (size_t) T * N * sizeof(float));
    }
    if (T <= 0) return;

    // Pre-extract tokens [p0 - (PLE_ORDERS - 1), p0 + T) on caller thread so workers never touch std::function.
    const int pad = PLE_ORDERS - 1;
    std::vector<int> toks((size_t) (T + pad), -1);
    for (int idx = 0; idx < T + pad; ++idx) {
        const int q = p0 - pad + idx;
        toks[(size_t) idx] = (q >= 0) ? tok_at_cell(q) : -1;
    }

    // Validate token bounds upfront (100% identical error behavior to scalar embed_token).
    const bool has_images = !images.empty();
    for (int t = 0; t < T; ++t) {
        const int tok = toks[(size_t) (t + pad)];
        if (tok >= Engine::IMAGE_TOK) {
            const int cell = p0 + t;
            bool found = false;
            if (has_images) {
                for (const Engine::Image& im : images) {
                    if (cell >= im.cell && cell < im.cell + im.n) {
                        if (im.rows) found = true;
                        break;
                    }
                }
            }
            if (!found) throw std::runtime_error("embed: image cell " + std::to_string(cell) + " without its embedding row");
        } else if (tok < 0 || tok >= m.vocab) {
            throw std::runtime_error("embed: token " + std::to_string(tok) + " outside the vocabulary");
        }
    }

    const Tensor& te = *m.tok_embd;
    const size_t te_rb = te.row_bytes();
    const bool has_tok_lora = lora && lora->has_token_embd();
#if FNX_PLE_X86_SIMD
    const bool use_avx2 = cpu_has_avx2_f16c();
#else
    const bool use_avx2 = false;
#endif

    auto do_range = [&](int t_begin, int t_end) {
        for (int t = t_begin; t < t_end; ++t) {
            const int cell = p0 + t;
            const int tok = toks[(size_t) (t + pad)];
            float* emb_out = emb + (size_t) t * N;
            if (tok >= Engine::IMAGE_TOK) {
                for (const Engine::Image& im : images) {
                    if (cell >= im.cell && cell < im.cell + im.n) {
                        std::memcpy(emb_out, im.rows + (size_t) (cell - im.cell) * N, (size_t) N * sizeof(float));
                        break;
                    }
                }
            } else {
                const uint8_t* row = te.data + (size_t) tok * te_rb;
                dequant_q8_0_row(row, emb_out, N);
                if (has_tok_lora) lora->add_token_embd(tok, emb_out, N);
            }

            int64_t ctx[PLE_ORDERS];
            ctx[0] = (tok >= Engine::IMAGE_TOK) ? m.ple_image : (int64_t) tok;
            bool cut = false;
            for (int s = 1; s < PLE_ORDERS; ++s) {
                const int raw_tk = toks[(size_t) (t + pad - s)];
                const int64_t tk = (raw_tk >= Engine::IMAGE_TOK) ? m.ple_image : (int64_t) raw_tk;
                cut = cut || tk < 0 || tk == m.ple_eos;
                ctx[s] = cut ? m.ple_eos : tk;
            }
            gather_ple_row_prefetched(m, ctx, ple + (size_t) t * N, use_avx2);
        }
    };

    if (T < 128) {
        do_range(0, T);
    } else {
        ple_cpu_pool().run([&](int tid, int nt) {
            const int a = (int) ((int64_t) T * tid / nt);
            const int b = (int) ((int64_t) T * (tid + 1) / nt);
            if (a < b) do_range(a, b);
        });
    }
}

bool decode_on(const Engine* eng, const std::vector<CardBuf*>& cb) {
    return active_for(cb) && ((env_mask() & 2) != 0) && split_p2p_argmax_on(eng, cb);
}

bool prefill_on(const Engine*, const std::vector<CardBuf*>& cb, bool pf_peer) {
    return pf_peer && active_for(cb) && ((env_mask() & 8) != 0);
}

void set_topo(const Engine* eng, const std::vector<CardBuf*>& cb,
              bool is_2x2_pix, const int pix_peer[4], const int pxb_peer[4]) {
    auto st = ple_ensure(eng, cb);
    if (!st) return;
    if constexpr (NCARD == 4) {
        const int new_p0 = is_2x2_pix ? pix_peer[0] : 1;
        const int new_q0 = is_2x2_pix ? pxb_peer[0] : 2;
        const int new_q1 = is_2x2_pix ? pix_peer[new_q0] : 3;
        if (new_p0 != st->p0 || new_q0 != st->q0 || new_q1 != st->q1) {
            st->p0 = new_p0;
            st->q0 = new_q0;
            st->q1 = new_q1;
            recreate_s1_events_on_q0(*st);
        }
    } else {
        (void) is_2x2_pix; (void) pix_peer; (void) pxb_peer;
    }
}

void clear_flags(const Engine* eng) {
    auto st = ple_find(eng);
    if (!st || !st->ok) return;
    const size_t flag_bytes = (size_t) MAXT * sizeof(unsigned);
    for (int c = 0; c < NCARD; ++c) {
        ck(cudaSetDevice(st->devs[c]), "ple_p2p clear dev");
        ck(cudaStreamSynchronize(st->ple_st[c]), "ple_p2p clear sync");
        ck(cudaMemset(st->d_emb_flag[c], 0, flag_bytes), "ple_p2p clear emb_flag");
        ck(cudaMemset(st->d_emb_seen[c], 0, flag_bytes), "ple_p2p clear emb_seen");
        ck(cudaMemset(st->d_ple_flag[c], 0, flag_bytes), "ple_p2p clear ple_flag");
    }
    ck(cudaSetDevice(st->devs[0]), "ple_p2p set dev0");
}

void destroy(const Engine* eng) {
    std::shared_ptr<PleP2pState> st;
    {
        std::lock_guard<std::mutex> lk(g_ple_mu);
        auto it = g_ple_map.find(eng);
        if (it == g_ple_map.end()) return;
        st = std::move(it->second);
        g_ple_map.erase(it);
    }
    if (!st) return;
    for (int c = 0; c < NCARD; ++c) {
        cudaSetDevice(st->devs[c]);
        if (st->ple_st[c]) {
            cudaStreamSynchronize(st->ple_st[c]);
            cudaStreamDestroy(st->ple_st[c]);
        }
        if (st->d_emb_peer[c]) slender::kernels::slender_cuda_peer_free(st->d_emb_peer[c]);
        if (st->d_emb_flag[c]) slender::kernels::slender_cuda_peer_free(st->d_emb_flag[c]);
        if (st->d_ple_peer[c]) slender::kernels::slender_cuda_peer_free(st->d_ple_peer[c]);
        if (st->d_ple_flag[c]) slender::kernels::slender_cuda_peer_free(st->d_ple_flag[c]);
        if (st->d_emb_seen[c]) cudaFree(st->d_emb_seen[c]);
        for (int j = 0; j < PLE_PF_PASS; ++j) {
            if (st->ev_emb_done[c][j]) cudaEventDestroy(st->ev_emb_done[c][j]);
            if (st->ev_boak_free[c][j]) cudaEventDestroy(st->ev_boak_free[c][j]);
            if (st->ev_ple_done[c][j]) cudaEventDestroy(st->ev_ple_done[c][j]);
        }
        if (st->ev_draft_done[c]) cudaEventDestroy(st->ev_draft_done[c]);
    }
    cudaSetDevice(st->devs[0]);
    for (int j = 0; j < PLE_PF_PASS; ++j) {
        if (st->ev_emb_h2d[j]) cudaEventDestroy(st->ev_emb_h2d[j]);
        if (st->ev_ple_h2d[j]) cudaEventDestroy(st->ev_ple_h2d[j]);
    }
    if (st->ev_draft_h2d) cudaEventDestroy(st->ev_draft_h2d);
    if constexpr (NCARD == 4) {
        cudaSetDevice(st->devs[st->q0]);
        for (int s = 0; s < 2; ++s) {
            if (st->ev_dec_ple_s1[s]) cudaEventDestroy(st->ev_dec_ple_s1[s]);
        }
        for (int j = 0; j < PLE_PF_PASS; ++j) {
            if (st->ev_emb_s1[j]) cudaEventDestroy(st->ev_emb_s1[j]);
            if (st->ev_ple_s1[j]) cudaEventDestroy(st->ev_ple_s1[j]);
        }
        if (st->ev_draft_s1) cudaEventDestroy(st->ev_draft_s1);
    }
    cudaSetDevice(st->devs[0]);
    for (int s = 0; s < 2; ++s) {
        if (st->ev_dec_ple_h2d[s]) cudaEventDestroy(st->ev_dec_ple_h2d[s]);
        if (st->h_emb_ctl[s]) cudaFreeHost(st->h_emb_ctl[s]);
        if (st->h_ple_buf[s]) cudaFreeHost(st->h_ple_buf[s]);
        if (st->h_ple_tag[s]) cudaFreeHost(st->h_ple_tag[s]);
    }
    cudaGetLastError();
}

float* decode_emb_host_buf(const Engine* eng, const std::vector<CardBuf*>& cb, unsigned tag) {
    auto st = ple_ensure(eng, cb);
    return st ? st->h_emb_ctl[tag & 1u] : nullptr;
}

float* decode_ple_host_buf(const Engine* eng, const std::vector<CardBuf*>& cb, unsigned tag) {
    auto st = ple_ensure(eng, cb);
    return st ? st->h_ple_buf[tag & 1u] : nullptr;
}

void decode_upload_emb_card0(const Engine* eng, CardBuf& b0, int T, unsigned tag) {
    auto st = ple_find(eng);
    if (!st || !st->ok) return;
    const size_t bytes = ((size_t) T * N + 2u) * sizeof(float);
    ck(cudaMemcpyAsync(st->d_emb_peer[0], st->h_emb_ctl[tag & 1u], bytes, cudaMemcpyHostToDevice, b0.st), "ple_p2p emb h2d0");
}

void emit_decode_emb_ingest(const Engine* eng, const std::vector<CardBuf*>& cb, int T) {
    auto st = ple_ensure(eng, cb);
    if (!st || !st->ok) return;
    PeerPtrs peers{};
    for (int c = 0; c < NCARD; ++c) {
        peers.ptr[c] = st->d_emb_peer[c];
        peers.flag[c] = st->d_emb_flag[c];
    }
    // Card 0: unpack + P2P broadcast to peers
    ck(cudaSetDevice(cb[0]->dev), "ple_p2p set 0");
    k_emb_p2p_bcast<<<T, 256, 0, cb[0]->st>>>(st->d_emb_peer[0], cb[0]->R, cb[0]->ctl, peers, T);
    ck(cudaGetLastError(), "k_emb_p2p_bcast");
    // Peer cards 1..NCARD-1: wait doorbell + unpack
    for (int c = 1; c < NCARD; ++c) {
        CardBuf& b = *cb[(size_t) c];
        ck(cudaSetDevice(b.dev), "ple_p2p set c");
        k_emb_p2p_recv<<<T, 256, 0, b.st>>>(st->d_emb_peer[c], st->d_emb_flag[c], st->d_emb_seen[c],
                                            b.R, b.ctl, err_word(b), T);
        ck(cudaGetLastError(), "k_emb_p2p_recv");
    }
}

void emit_decode_ple_wait(const Engine* eng, CardBuf& b, int c, int T) {
    auto st = ple_find(eng);
    if (!st || !st->ok) return;
    k_ple_wait_copy<<<T, 256, 0, b.st>>>(st->d_ple_peer[c], b.ple_emb, st->d_ple_flag[c],
                                         reinterpret_cast<const unsigned*>(b.ctl + 1), err_word(b), T);
    ck(cudaGetLastError(), "k_ple_wait_copy");
}

void decode_launch_ple_async(const Engine* eng, const std::vector<CardBuf*>& cb, int T, unsigned tag) {
    (void) cb;
    auto st = ple_find(eng);
    if (!st || !st->ok) return;
    const int set = (int) (tag & 1u);
    *st->h_ple_tag[set] = tag;
    const size_t bytes = (size_t) T * N * sizeof(float);

    // Pure Hardware Copy Engine pipeline (ZERO SM kernels on ple_st -> zero SM contention & 100% deadlock-free with CUDA Graphs!).
    ck(cudaSetDevice(st->devs[0]), "ple_p2p set 0");
    ck(cudaMemcpyAsync(st->d_ple_peer[0], st->h_ple_buf[set], bytes, cudaMemcpyHostToDevice, st->ple_st[0]), "ple_p2p ple h2d0");
    ck(cudaEventRecord(st->ev_dec_ple_h2d[set], st->ple_st[0]), "ple_p2p dec h2d ev");
    ck(cudaMemcpyAsync(st->d_ple_flag[0], st->h_ple_tag[set], sizeof(unsigned), cudaMemcpyHostToDevice, st->ple_st[0]), "ple_p2p flag0");

    if constexpr (NCARD == 2) {
        const int p0 = st->p0;
        ck(cudaSetDevice(st->devs[p0]), "ple_p2p set p0");
        ck(cudaStreamWaitEvent(st->ple_st[p0], st->ev_dec_ple_h2d[set], 0), "ple_p2p dec wait h2d");
        ck(cudaMemcpyPeerAsync(st->d_ple_peer[p0], st->devs[p0], st->d_ple_peer[0], st->devs[0], bytes, st->ple_st[p0]), "ple_p2p dec peer 0->1");
        ck(cudaMemcpyAsync(st->d_ple_flag[p0], st->h_ple_tag[set], sizeof(unsigned), cudaMemcpyHostToDevice, st->ple_st[p0]), "ple_p2p flag1");
    } else if constexpr (NCARD == 4) {
        const int p0 = st->p0, q0 = st->q0, q1 = st->q1;
        // Step 1a: 0 -> p0 (PIX, parallel with Step 1b 0 -> q0)
        ck(cudaSetDevice(st->devs[p0]), "ple_p2p set p0");
        ck(cudaStreamWaitEvent(st->ple_st[p0], st->ev_dec_ple_h2d[set], 0), "ple_p2p dec wait h2d p0");
        ck(cudaMemcpyPeerAsync(st->d_ple_peer[p0], st->devs[p0], st->d_ple_peer[0], st->devs[0], bytes, st->ple_st[p0]), "ple_p2p dec peer 0->p0");
        ck(cudaMemcpyAsync(st->d_ple_flag[p0], st->h_ple_tag[set], sizeof(unsigned), cudaMemcpyHostToDevice, st->ple_st[p0]), "ple_p2p flag p0");

        // Step 1b: 0 -> q0 (PXB, parallel with Step 1a 0 -> p0)
        ck(cudaSetDevice(st->devs[q0]), "ple_p2p set q0");
        ck(cudaStreamWaitEvent(st->ple_st[q0], st->ev_dec_ple_h2d[set], 0), "ple_p2p dec wait h2d q0");
        ck(cudaMemcpyPeerAsync(st->d_ple_peer[q0], st->devs[q0], st->d_ple_peer[0], st->devs[0], bytes, st->ple_st[q0]), "ple_p2p dec peer 0->q0");
        ck(cudaEventRecord(st->ev_dec_ple_s1[set], st->ple_st[q0]), "ple_p2p dec rec s1");
        ck(cudaMemcpyAsync(st->d_ple_flag[q0], st->h_ple_tag[set], sizeof(unsigned), cudaMemcpyHostToDevice, st->ple_st[q0]), "ple_p2p flag q0");

        // Step 2: q0 -> q1 (PIX, after 0 -> q0 finishes)
        ck(cudaSetDevice(st->devs[q1]), "ple_p2p set q1");
        ck(cudaStreamWaitEvent(st->ple_st[q1], st->ev_dec_ple_s1[set], 0), "ple_p2p dec wait s1 q1");
        ck(cudaMemcpyPeerAsync(st->d_ple_peer[q1], st->devs[q1], st->d_ple_peer[q0], st->devs[q0], bytes, st->ple_st[q1]), "ple_p2p dec peer q0->q1");
        ck(cudaMemcpyAsync(st->d_ple_flag[q1], st->h_ple_tag[set], sizeof(unsigned), cudaMemcpyHostToDevice, st->ple_st[q1]), "ple_p2p flag q1");
    } else {
        for (int c = 1; c < NCARD; ++c) {
            ck(cudaSetDevice(st->devs[c]), "ple_p2p set c");
            ck(cudaStreamWaitEvent(st->ple_st[c], st->ev_dec_ple_h2d[set], 0), "ple_p2p dec wait h2d c");
            ck(cudaMemcpyPeerAsync(st->d_ple_peer[c], st->devs[c], st->d_ple_peer[0], st->devs[0], bytes, st->ple_st[c]), "ple_p2p dec peer 0->c");
            ck(cudaMemcpyAsync(st->d_ple_flag[c], st->h_ple_tag[set], sizeof(unsigned), cudaMemcpyHostToDevice, st->ple_st[c]), "ple_p2p flag c");
        }
    }
}

void ple_post_decode(float* R, const float* key, const float* value, const float* nk, const float* nq,
                     const float* nc, const float* convw, float* hist, float* hsnap,
                     int T, float eps, cudaStream_t s, float* scratch) {
    if (T == 1) {
        fnx_pdl::launch_pdl(k_ple_fused_t1, dim3(HC), dim3(1024), 0, s,
                            R, key, value, nk, nq, nc, convw, hist, eps);
        ck(cudaGetLastError(), "k_ple_fused_t1");
        return;
    }
    float2* scalars = reinterpret_cast<float2*>(scratch);
    fnx_pdl::launch_pdl(k_ple_gate_scalars, dim3(HC, T), dim3(1024), 0, s,
                        R, key, value, nk, nq, scalars, eps);
    fnx_pdl::launch_pdl(k_ple_conv_decode, dim3((D + 255) / 256), dim3(256), 0, s,
                        R, value, scalars, nc, convw, hist, hsnap, T);
    ck(cudaGetLastError(), "ple_post_decode");
}

void ple_postops_batch(float* R, const float* key, const float* value, const float* nk, const float* nq,
                       const float* nc, const float* convw, float* hist,
                       int C, float eps, cudaStream_t s, float* scratch) {
    if (C <= 0) return;
    // Layout inside p.ple_tmp (size 2 * MAXT * D = 32 * D floats = 1 MB):
    //   [0 .. 9*D - 1]: hist_out (only needed when C > PLE_PF_TILE_T)
    //   [9*D .. 9*D + 2*C*HC - 1]: scalars (float2[C * HC], up to 65,536 floats at C=8192 -> total 139,264 < 262,144)
    float* hist_out = scratch;
    float2* scalars = reinterpret_cast<float2*>(scratch + (size_t) 9 * D);
    k_ple_gate_scalars<<<dim3(HC, C), 1024, 0, s>>>(R, key, value, nk, nq, scalars, eps);
    const int ntiles = (C + PLE_PF_TILE_T - 1) / PLE_PF_TILE_T;
    k_ple_conv_batch<<<dim3((D + 255) / 256, ntiles), 256, 0, s>>>(R, value, scalars, nc, convw, hist, hist_out, C);
    if (C > PLE_PF_TILE_T) {
        ck(cudaMemcpyAsync(hist, hist_out, (size_t) 9 * D * sizeof(float), cudaMemcpyDeviceToDevice, s), "ple_postops_batch hist");
    }
    ck(cudaGetLastError(), "ple_postops_batch");
}

void prefill_launch_emb_bcast(const Engine* eng, const std::vector<CardBuf*>& cb,
                              float* const dst_ptrs[NCARD], const float* host_emb,
                              int C, int j) {
    auto st = ple_ensure(eng, cb);
    if (!st || !st->ok) return;
    cudaEvent_t done_arr[NCARD];
    for (int c = 0; c < NCARD; ++c) done_arr[c] = st->ev_emb_done[c][j];
    bcast_host_to_cards(*st, dst_ptrs, host_emb, (size_t) C * N * sizeof(float),
                        st->ev_emb_h2d[j], st->ev_emb_s1[j], done_arr, nullptr);
}

void prefill_wait_emb_ready(const Engine* eng, CardBuf& b, int c, int j) {
    auto st = ple_find(eng);
    if (!st || !st->ok) return;
    ck(cudaStreamWaitEvent(b.st, st->ev_emb_done[c][j], 0), "ple_p2p wait emb ready");
}

void prefill_wait_emb_src_done(const Engine* eng, CardBuf& b, int c, int j) {
    auto st = ple_find(eng);
    if (!st || !st->ok) return;
    if constexpr (NCARD == 2) {
        if (c == 0) ck(cudaStreamWaitEvent(b.st, st->ev_emb_done[st->p0][j], 0), "ple_p2p emb src0 wait");
    } else if constexpr (NCARD == 4) {
        if (c == 0) {
            ck(cudaStreamWaitEvent(b.st, st->ev_emb_done[st->q0][j], 0), "ple_p2p emb src0 wait q0");
            ck(cudaStreamWaitEvent(b.st, st->ev_emb_done[st->p0][j], 0), "ple_p2p emb src0 wait p0");
        } else if (c == st->q0) {
            ck(cudaStreamWaitEvent(b.st, st->ev_emb_done[st->q1][j], 0), "ple_p2p emb srcq0 wait q1");
        }
    } else {
        if (c == 0) {
            for (int d = 1; d < NCARD; ++d) ck(cudaStreamWaitEvent(b.st, st->ev_emb_done[d][j], 0), "ple_p2p emb src0 wait d");
        }
    }
}

void prefill_record_boak_free(const Engine* eng, CardBuf& b, int c, int j) {
    auto st = ple_find(eng);
    if (!st || !st->ok) return;
    ck(cudaEventRecord(st->ev_boak_free[c][j], b.st), "ple_p2p rec boak free");
}

void prefill_launch_ple_bcast(const Engine* eng, const std::vector<CardBuf*>& cb,
                              float* const dst_ptrs[NCARD], const float* host_ple,
                              int C, int j) {
    auto st = ple_ensure(eng, cb);
    if (!st || !st->ok) return;
    cudaEvent_t done_arr[NCARD], free_arr[NCARD];
    for (int c = 0; c < NCARD; ++c) {
        done_arr[c] = st->ev_ple_done[c][j];
        free_arr[c] = st->ev_boak_free[c][j];
    }
    bcast_host_to_cards(*st, dst_ptrs, host_ple, (size_t) C * N * sizeof(float),
                        st->ev_ple_h2d[j], st->ev_ple_s1[j], done_arr, free_arr);
}

void prefill_wait_ple_ready(const Engine* eng, CardBuf& b, int c, int j) {
    auto st = ple_find(eng);
    if (!st || !st->ok) return;
    ck(cudaStreamWaitEvent(b.st, st->ev_ple_done[c][j], 0), "ple_p2p wait ple ready");
}

void prefill_wait_ple_src_done(const Engine* eng, CardBuf& b, int c, int j) {
    auto st = ple_find(eng);
    if (!st || !st->ok) return;
    if constexpr (NCARD == 2) {
        if (c == 0) ck(cudaStreamWaitEvent(b.st, st->ev_ple_done[st->p0][j], 0), "ple_p2p ple src0 wait");
    } else if constexpr (NCARD == 4) {
        if (c == 0) {
            ck(cudaStreamWaitEvent(b.st, st->ev_ple_done[st->q0][j], 0), "ple_p2p ple src0 wait q0");
            ck(cudaStreamWaitEvent(b.st, st->ev_ple_done[st->p0][j], 0), "ple_p2p ple src0 wait p0");
        } else if (c == st->q0) {
            ck(cudaStreamWaitEvent(b.st, st->ev_ple_done[st->q1][j], 0), "ple_p2p ple srcq0 wait q1");
        }
    } else {
        if (c == 0) {
            for (int d = 1; d < NCARD; ++d) ck(cudaStreamWaitEvent(b.st, st->ev_ple_done[d][j], 0), "ple_p2p ple src0 wait d");
        }
    }
}

void prefill_bcast_draft_emb(const Engine* eng, const std::vector<CardBuf*>& cb,
                             float* const dst_ptrs[NCARD], const float* host_emb_plus1,
                             const float* host_after, int C) {
    auto st = ple_ensure(eng, cb);
    if (!st || !st->ok) return;
    // Wait for every card's b.st to reach this point before writing dst_ptrs (p.ple_emb aliases region!)
    for (int c = 0; c < NCARD; ++c) {
        ck(cudaSetDevice(st->devs[c]), "ple_p2p draft set");
        ck(cudaEventRecord(st->ev_boak_free[c][0], cb[(size_t) c]->st), "ple_p2p draft free");
    }
    cudaEvent_t free_arr[NCARD], done_arr[NCARD];
    for (int c = 0; c < NCARD; ++c) {
        free_arr[c] = st->ev_boak_free[c][0];
        done_arr[c] = st->ev_draft_done[c];
    }
    // Single-uplink H2D of both pieces to Card 0, then 1 contiguous 2-step P2P broadcast of all C rows!
    ck(cudaSetDevice(st->devs[0]), "ple_p2p draft dev0");
    ck(cudaStreamWaitEvent(st->ple_st[0], free_arr[0], 0), "ple_p2p draft wait0");
    if (C > 1) {
        ck(cudaMemcpyAsync(dst_ptrs[0], host_emb_plus1, (size_t) (C - 1) * N * sizeof(float),
                           cudaMemcpyHostToDevice, st->ple_st[0]), "ple_p2p draft h2d0");
    }
    ck(cudaMemcpyAsync(dst_ptrs[0] + (size_t) (C - 1) * N, host_after, (size_t) N * sizeof(float),
                       cudaMemcpyHostToDevice, st->ple_st[0]), "ple_p2p draft after h2d0");
    ck(cudaEventRecord(st->ev_draft_h2d, st->ple_st[0]), "ple_p2p draft rec h2d");
    ck(cudaEventRecord(done_arr[0], st->ple_st[0]), "ple_p2p draft rec done0");

    const size_t total_bytes = (size_t) C * N * sizeof(float);
    if constexpr (NCARD == 2) {
        const int p0 = st->p0;
        ck(cudaSetDevice(st->devs[p0]), "ple_p2p draft set p0");
        ck(cudaStreamWaitEvent(st->ple_st[p0], st->ev_draft_h2d, 0), "ple_p2p draft wait h2d");
        ck(cudaStreamWaitEvent(st->ple_st[p0], free_arr[p0], 0), "ple_p2p draft wait free1");
        ck(cudaMemcpyPeerAsync(dst_ptrs[p0], st->devs[p0], dst_ptrs[0], st->devs[0], total_bytes, st->ple_st[p0]), "ple_p2p draft peer 0->1");
        ck(cudaEventRecord(done_arr[p0], st->ple_st[p0]), "ple_p2p draft rec done1");
    } else if constexpr (NCARD == 4) {
        const int p0 = st->p0, q0 = st->q0, q1 = st->q1;
        // Step 1a: 0 -> p0 (PIX, parallel with 0 -> q0)
        ck(cudaSetDevice(st->devs[p0]), "ple_p2p draft set p0");
        ck(cudaStreamWaitEvent(st->ple_st[p0], st->ev_draft_h2d, 0), "ple_p2p draft wait h2d p0");
        ck(cudaStreamWaitEvent(st->ple_st[p0], free_arr[p0], 0), "ple_p2p draft wait free p0");
        ck(cudaMemcpyPeerAsync(dst_ptrs[p0], st->devs[p0], dst_ptrs[0], st->devs[0], total_bytes, st->ple_st[p0]), "ple_p2p draft peer 0->p0");
        ck(cudaEventRecord(done_arr[p0], st->ple_st[p0]), "ple_p2p draft rec done p0");

        // Step 1b: 0 -> q0 (PXB, parallel with 0 -> p0)
        ck(cudaSetDevice(st->devs[q0]), "ple_p2p draft set q0");
        ck(cudaStreamWaitEvent(st->ple_st[q0], st->ev_draft_h2d, 0), "ple_p2p draft wait h2d q0");
        ck(cudaStreamWaitEvent(st->ple_st[q0], free_arr[q0], 0), "ple_p2p draft wait free q0");
        ck(cudaMemcpyPeerAsync(dst_ptrs[q0], st->devs[q0], dst_ptrs[0], st->devs[0], total_bytes, st->ple_st[q0]), "ple_p2p draft peer 0->q0");
        ck(cudaEventRecord(st->ev_draft_s1, st->ple_st[q0]), "ple_p2p draft rec s1");
        ck(cudaEventRecord(done_arr[q0], st->ple_st[q0]), "ple_p2p draft rec done q0");

        // Step 2: q0 -> q1 (PIX, after 0 -> q0 finishes)
        ck(cudaSetDevice(st->devs[q1]), "ple_p2p draft set q1");
        ck(cudaStreamWaitEvent(st->ple_st[q1], st->ev_draft_s1, 0), "ple_p2p draft wait s1 q1");
        ck(cudaStreamWaitEvent(st->ple_st[q1], free_arr[q1], 0), "ple_p2p draft wait free q1");
        ck(cudaMemcpyPeerAsync(dst_ptrs[q1], st->devs[q1], dst_ptrs[q0], st->devs[q0], total_bytes, st->ple_st[q1]), "ple_p2p draft peer q0->q1");
        ck(cudaEventRecord(done_arr[q1], st->ple_st[q1]), "ple_p2p draft rec done q1");
    } else {
        for (int c = 1; c < NCARD; ++c) {
            ck(cudaSetDevice(st->devs[c]), "ple_p2p draft set c");
            ck(cudaStreamWaitEvent(st->ple_st[c], st->ev_draft_h2d, 0), "ple_p2p draft wait h2d");
            ck(cudaStreamWaitEvent(st->ple_st[c], free_arr[c], 0), "ple_p2p draft wait free c");
            ck(cudaMemcpyPeerAsync(dst_ptrs[c], st->devs[c], dst_ptrs[0], st->devs[0], total_bytes, st->ple_st[c]), "ple_p2p draft peer 0->c");
            ck(cudaEventRecord(done_arr[c], st->ple_st[c]), "ple_p2p draft rec done c");
        }
    }
    // Each card waits for its own copy AND source cards wait for downstream peers before b.st can reuse region!
    for (int c = 0; c < NCARD; ++c) {
        ck(cudaSetDevice(st->devs[c]), "ple_p2p draft join");
        ck(cudaStreamWaitEvent(cb[(size_t) c]->st, done_arr[c], 0), "ple_p2p draft wait done");
        if constexpr (NCARD == 2) {
            if (c == 0) ck(cudaStreamWaitEvent(cb[0]->st, done_arr[st->p0], 0), "ple_p2p draft src0 wait");
        } else if constexpr (NCARD == 4) {
            if (c == 0) {
                ck(cudaStreamWaitEvent(cb[0]->st, done_arr[st->q0], 0), "ple_p2p draft src0 wait q0");
                ck(cudaStreamWaitEvent(cb[0]->st, done_arr[st->p0], 0), "ple_p2p draft src0 wait p0");
            } else if (c == st->q0) {
                ck(cudaStreamWaitEvent(cb[(size_t) c]->st, done_arr[st->q1], 0), "ple_p2p draft srcq0 wait q1");
            }
        } else {
            if (c == 0) {
                for (int d = 1; d < NCARD; ++d) ck(cudaStreamWaitEvent(cb[0]->st, done_arr[d], 0), "ple_p2p draft src0 wait d");
            }
        }
    }
}

void prefill_flush_streams(const Engine* eng) {
    auto st = ple_find(eng);
    if (!st || !st->ok) return;
    for (int c = 0; c < NCARD; ++c) {
        if (st->ple_st[c]) {
            cudaSetDevice(st->devs[c]);
            (void) cudaStreamQuery(st->ple_st[c]);
        }
    }
}

}  // namespace ple_p2p
}  // namespace FNX_NS

#endif  // FNX_PLE_P2P_IMPL && FNX_CUDA_PEER && !FNX_HIP
