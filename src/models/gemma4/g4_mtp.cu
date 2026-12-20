// src/models/gemma4/g4_mtp.cu - Standalone Gemma 4 Assistant MTP Drafter (`gemma4-assistant` GGUF).
//
// Self-contained CUDA implementation:
//   - Coalesced warp-per-row FP32-activation GEMV (Q8_0 primary + F32/F16/BF16/Q4_K/Q5_1/Q6_K)
//   - Fused pair GEMV + tanh-GeGLU (`ffn_gate` + `ffn_up` -> `gelu_tanh(g) * u` in one kernel)
//   - Fused post-attn RMSNorm + residual + ffn_norm, and fused post-ffw RMSNorm + residual + layer_output_scale + next norm
//   - Coalesced GQA Split-K FlashDecoding cross-attention over target's shared `kv_swa` (hd=256) and `kv_full` (hd=512, k_eq_v)
//   - Single-pass 2-stage online-softmax greedy argmax + exact confidence probability `conf[j] = P(tok[j])`
//   - Full `n_steps`-step CUDA Graph capture keyed by `(n_steps, full_splits, pointers/types)` with automatic fallback
//     for `stream == nullptr` via an internal stream synchronized to stream 0.
#include "g4_mtp.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "slender/artifact/gguf_reader.hpp"
#include "slender/runtime/gguf_eos.hpp"

namespace slender::models::gemma4 {

namespace {

using gpu::W;

constexpr int kMtpMaxSteps = 16;
constexpr int kMtpDefaultMaxDraft = 8;
constexpr int kMtpSwaSplits = 8;
constexpr int kMtpMaxSplits = 64;
constexpr int kMtpRedBlocks = 256;
constexpr size_t kMtpMaxGraphs = 32;

inline void mtp_ck(cudaError_t e, const char* what, int line) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "g4_mtp: %s failed: %s (%s:%d)\n", what, cudaGetErrorString(e), __FILE__, line);
        std::exit(1);
    }
}
#define MTPCK(x) mtp_ck((x), #x, __LINE__)

inline size_t mtp_row_bytes(int type, int64_t n) {
    int be = 0, bb = 0;
    if (!slender::block_geometry((uint32_t) type, be, bb)) return 0;
    if (n % be != 0) return 0;
    return (size_t) (n / be) * (size_t) bb;
}

inline void mtp_trim_pages(const uint8_t* p, size_t n) {
#if defined(__linux__)
    const uintptr_t pg = (uintptr_t) sysconf(_SC_PAGESIZE);
    const uintptr_t a = ((uintptr_t) p + pg - 1u) & ~(pg - 1u);
    const uintptr_t b = ((uintptr_t) p + n) & ~(pg - 1u);
    if (b > a) (void) madvise((void*) a, (size_t) (b - a), MADV_DONTNEED);
#else
    (void) p;
    (void) n;
#endif
}

// ---- Host IEEE-754 FP16 <-> FP32 + GGML Q4_0 quantizer/dequantizer (self-contained, zero external deps) ------------

inline float f16_to_f32_host(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) << 31;
    uint32_t exp = (uint32_t) ((h >> 10) & 0x1Fu);
    uint32_t mant = (uint32_t) (h & 0x3FFu);
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 127u - 14u;
            while ((mant & 0x400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

inline uint16_t f32_to_f16_host(float f) {
    uint32_t x = 0u;
    std::memcpy(&x, &f, sizeof(float));
    const uint16_t sign = (uint16_t) ((x >> 16) & 0x8000u);
    const uint32_t exp = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x7FFFFFu;
    if (exp == 0xFFu) {
        if (mant != 0u) return (uint16_t) (sign | 0x7E00u | (uint16_t) (mant >> 13));
        return (uint16_t) (sign | 0x7C00u);
    }
    const int e = (int) exp - 127 + 15;
    if (e >= 31) return (uint16_t) (sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return sign;
        const uint32_t m = mant | 0x800000u;
        const int shift = 14 - e;
        const uint32_t round_bit = 1u << (shift - 1);
        const uint32_t rem = m & ((1u << shift) - 1u);
        uint32_t h = m >> shift;
        if (rem > round_bit || (rem == round_bit && (h & 1u) != 0u)) ++h;
        return (uint16_t) (sign | (uint16_t) h);
    }
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t h = ((uint32_t) e << 10) | (mant >> 13);
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u) != 0u)) ++h;
    return (uint16_t) (sign | (uint16_t) h);
}

inline float host_ld_f16(const uint8_t* p) {
    uint16_t h = 0u;
    std::memcpy(&h, p, sizeof(uint16_t));
    return f16_to_f32_host(h);
}

inline void quantize_row_q4_0_host(const float* src, uint8_t* dst, int n_in) {
    const int nb = n_in >> 5;
    for (int b = 0; b < nb; ++b) {
        const float* xb = src + (size_t) b * 32u;
        float amax = 0.0f;
        float maxv = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float v = xb[i];
            const float av = std::fabs(v);
            if (av > amax) {
                amax = av;
                maxv = v;
            }
        }
        const float d = maxv / -8.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        const uint16_t dh = f32_to_f16_host(d);
        uint8_t* bp = dst + (size_t) b * 18u;
        bp[0] = (uint8_t) (dh & 0xFFu);
        bp[1] = (uint8_t) (dh >> 8);
        for (int i = 0; i < 16; ++i) {
            const int q0 = (std::min)(15, (std::max)(0, (int) (xb[i] * id + 8.5f)));
            const int q1 = (std::min)(15, (std::max)(0, (int) (xb[i + 16] * id + 8.5f)));
            bp[2 + i] = (uint8_t) (q0 | (q1 << 4));
        }
    }
}

inline void dequantize_row_q4_0_host(const uint8_t* src, float* dst, int n_in) {
    const int nb = n_in >> 5;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + (size_t) b * 18u;
        const float d = host_ld_f16(bp);
        float* ob = dst + (size_t) b * 32u;
        for (int i = 0; i < 16; ++i) {
            const uint8_t q = bp[2 + i];
            ob[i] = d * (float) ((int) (q & 0x0Fu) - 8);
            ob[i + 16] = d * (float) ((int) (q >> 4) - 8);
        }
    }
}

inline bool can_dequant_host_for_q4(int type) {
    return type == gpu::T_Q8_0 || type == gpu::T_F16 || type == gpu::T_BF16 || type == gpu::T_F32 ||
           type == gpu::T_Q5_1 || type == gpu::T_Q6_K;
}

inline void dequant_row_f32_host(int type, const uint8_t* src, float* dst, int n_in) {
    if (type == gpu::T_Q8_0) {
        const int nb = n_in >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t) b * 34u;
            const float d = host_ld_f16(bp);
            const int8_t* qp = reinterpret_cast<const int8_t*>(bp + 2);
            float* ob = dst + (size_t) b * 32u;
            for (int i = 0; i < 32; ++i) ob[i] = d * (float) qp[i];
        }
    } else if (type == gpu::T_F16) {
        for (int i = 0; i < n_in; ++i) dst[i] = host_ld_f16(src + (size_t) i * 2u);
    } else if (type == gpu::T_BF16) {
        for (int i = 0; i < n_in; ++i) {
            uint16_t h = 0u;
            std::memcpy(&h, src + (size_t) i * 2u, sizeof(uint16_t));
            const uint32_t bits = (uint32_t) h << 16;
            std::memcpy(&dst[i], &bits, sizeof(float));
        }
    } else if (type == gpu::T_F32) {
        std::memcpy(dst, src, (size_t) n_in * sizeof(float));
    } else if (type == gpu::T_Q5_1) {
        const int nb = n_in >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + (size_t) b * 24u;
            const float d = host_ld_f16(bp);
            const float m = host_ld_f16(bp + 2);
            uint32_t qh = 0u;
            std::memcpy(&qh, bp + 4, sizeof(uint32_t));
            float* ob = dst + (size_t) b * 32u;
            for (int j = 0; j < 16; ++j) {
                const uint8_t qs = bp[8 + j];
                const int q0 = (int) ((qs & 0x0Fu) | (((qh >> j) << 4) & 0x10u));
                const int q1 = (int) ((qs >> 4) | ((qh >> (j + 12)) & 0x10u));
                ob[j] = (float) q0 * d + m;
                ob[j + 16] = (float) q1 * d + m;
            }
        }
    } else if (type == gpu::T_Q6_K) {
        const int nsb = n_in >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* bp = src + (size_t) sb * 210u;
            const float d = host_ld_f16(bp + 208);
            float* ob = dst + (size_t) sb * 256u;
            for (int n2 = 0; n2 < 2; ++n2) {
                const uint8_t* ql = bp + 64 * n2;
                const uint8_t* qh = bp + 128 + 32 * n2;
                const int8_t* sc = reinterpret_cast<const int8_t*>(bp + 192) + 8 * n2;
                for (int l = 0; l < 32; ++l) {
                    const int is = l >> 4;
                    const int q0 = (int) ((ql[l] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                    const int q1 = (int) ((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                    const int q2 = (int) ((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                    const int q3 = (int) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                    ob[128 * n2 + l + 0] = d * (float) sc[is + 0] * (float) q0;
                    ob[128 * n2 + l + 32] = d * (float) sc[is + 2] * (float) q1;
                    ob[128 * n2 + l + 64] = d * (float) sc[is + 4] * (float) q2;
                    ob[128 * n2 + l + 96] = d * (float) sc[is + 6] * (float) q3;
                }
            }
        }
    }
}

inline void requantize_rows_to_q4_0_host(int src_type, const uint8_t* src, size_t src_rb, uint8_t* dst, size_t dst_rb,
                                         int n_in, int n_rows) {
    const int hw = (int) std::thread::hardware_concurrency();
    const int n_thr = (n_rows >= 512 && hw > 1) ? (std::min)(8, (std::min)(hw, (n_rows + 255) / 256)) : 1;
    auto worker = [&](int r0, int r1) {
        std::vector<float> tmp((size_t) n_in);
        for (int r = r0; r < r1; ++r) {
            dequant_row_f32_host(src_type, src + (size_t) r * src_rb, tmp.data(), n_in);
            quantize_row_q4_0_host(tmp.data(), dst + (size_t) r * dst_rb, n_in);
        }
    };
    if (n_thr <= 1) {
        worker(0, n_rows);
        return;
    }
    std::vector<std::thread> ts;
    ts.reserve((size_t) n_thr);
    const int chunk = (n_rows + n_thr - 1) / n_thr;
    for (int t = 0; t < n_thr; ++t) {
        const int r0 = t * chunk;
        const int r1 = (std::min)(n_rows, r0 + chunk);
        if (r0 < r1) ts.emplace_back(worker, r0, r1);
    }
    for (auto& th : ts) th.join();
}

/// Scans `tokenizer.ggml.tokens` in a Gemma 4 GGUF to locate the start of the single-character Unicode alphabet block
/// (`"▁"` at index >= 100000; 236743 on Gemma 4 26B).  Returns -1 if not present.
int find_gemma4_single_char_start(const std::string& path, int vocab) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return -1;
    slender::runtime::detail::GgufBufReader r(f);
    char magic[4] = {};
    uint32_t ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!r.read_bytes(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 ||
        !r.read(ver) || (ver != 2u && ver != 3u) ||
        !r.read(n_tensors) || !r.read(n_kv)) {
        std::fclose(f);
        return -1;
    }
    int found = -1;
    std::string key, tok;
    for (uint64_t i = 0; i < n_kv; ++i) {
        uint32_t vtype = 0;
        if (!r.read_string(key) || !r.read(vtype)) break;
        if (key == "tokenizer.ggml.tokens" && vtype == 9u) {
            uint32_t elem = 0;
            uint64_t cnt = 0;
            if (!r.read(elem) || !r.read(cnt) || elem != 8u || (int64_t) cnt != (int64_t) vocab) break;
            for (int64_t idx = 0; idx < (int64_t) cnt; ++idx) {
                if (!r.read_string(tok, 4096)) break;
                if (idx >= 100000 && tok == "\xe2\x96\x81") {
                    found = (int) idx;
                    break;
                }
            }
            break;
        }
        if (!r.skip_value(vtype)) break;
    }
    std::fclose(f);
    return found;
}

// ====================================================================================================================
// Device helpers
// ====================================================================================================================

__device__ __forceinline__ float mtp_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float mtp_ld_f16(const uint8_t* p) {
    return __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(p)));
}

__device__ __forceinline__ void mtp_scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __forceinline__ void mtp_rope_cs(const float2* __restrict__ lo, const float2* __restrict__ hi,
                                            int n_pairs, int pos, int pair_idx, float& cs, float& sn) {
    const float2 a = lo[(pos & 255) * n_pairs + pair_idx];
    const float2 b = hi[(pos >> 8) * n_pairs + pair_idx];
    cs = fmaf(a.x, b.x, -a.y * b.y);
    sn = fmaf(a.x, b.y,  a.y * b.x);
}

// ====================================================================================================================
// Kernel 1: Target embedding row gather (reads tok = d_io[2 + step_idx] on device, scales by sqrt(E))
// ====================================================================================================================

__global__ void k_mtp_embed_row_bp422(const uint8_t* __restrict__ w, int n_in, int n_out,
                                      const int32_t* __restrict__ d_tok, float scale, float* __restrict__ out) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= n_in) return;
    const int nb = n_in >> 5;
    const int blk = i >> 5;
    const int l = i & 31;
    const int sub = l >> 2;
    const int j = l & 3;
    const size_t total_blk = (size_t) n_out * (size_t) nb;
    const size_t rb = (size_t) (*d_tok) * (size_t) nb + (size_t) blk;
    const uint8_t* p0 = w + rb * 26u;
    const uint16_t d_u16 = *reinterpret_cast<const uint16_t*>(p0);
    const uint16_t hi = *reinterpret_cast<const uint16_t*>(p0 + 2 + sub * 2);
    const uint8_t mid = p0[18 + sub];
    const uint8_t lo = (w + total_blk * 26u)[rb * 8u + (size_t) sub];
    const uint8_t q_u8 = (uint8_t) ((((hi >> (4 * j)) & 0xFu) << 4) | (((mid >> (2 * j)) & 0x3u) << 2) |
                                    ((lo >> (2 * j)) & 0x3u));
    out[i] = __half2float(__ushort_as_half(d_u16)) * (float) (int8_t) q_u8 * scale;
}

template <int T>
__global__ void k_mtp_embed_row(const uint8_t* __restrict__ w, size_t row_bytes, const int32_t* __restrict__ d_tok,
                                int n, float scale, float* __restrict__ out) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= n) return;
    const uint8_t* r = w + (size_t) (*d_tok) * row_bytes;
    float val = 0.f;
    if constexpr (T == gpu::T_F32) {
        val = reinterpret_cast<const float*>(r)[i];
    } else if constexpr (T == gpu::T_F16) {
        val = mtp_ld_f16(r + (size_t) i * 2u);
    } else if constexpr (T == gpu::T_BF16) {
        const uint16_t h = *reinterpret_cast<const uint16_t*>(r + (size_t) i * 2u);
        val = __uint_as_float((uint32_t) h << 16);
    } else if constexpr (T == gpu::T_Q8_0) {
        const int blk = i >> 5;
        const int l = i & 31;
        const uint8_t* bp = r + (size_t) blk * 34u;
        val = mtp_ld_f16(bp) * (float) reinterpret_cast<const int8_t*>(bp + 2)[l];
    } else if constexpr (T == gpu::T_Q4_0) {
        const int blk = i >> 5;
        const int l = i & 31;
        const uint8_t* bp = r + (size_t) blk * 18u;
        const uint8_t q = bp[2 + (l & 15)];
        const int nib = (l < 16) ? (int) (q & 0x0Fu) : (int) (q >> 4);
        val = mtp_ld_f16(bp) * (float) (nib - 8);
    } else if constexpr (T == gpu::T_Q5_1) {
        const int blk = i >> 5;
        const int l = i & 31;
        const uint8_t* bp = r + (size_t) blk * 24u;
        const float d = mtp_ld_f16(bp);
        const float m = mtp_ld_f16(bp + 2);
        const uint32_t qh = *reinterpret_cast<const uint32_t*>(bp + 4);
        const int j = l & 15;
        const uint8_t qs = bp[8 + j];
        const int q = (l < 16) ? ((qs & 0x0F) | (((qh >> j) << 4) & 0x10))
                               : ((qs >> 4) | ((qh >> (j + 12)) & 0x10));
        val = (float) q * d + m;
    } else if constexpr (T == gpu::T_Q4_K) {
        const int sb = i >> 8;
        const int rem = i & 255;
        const int j = rem >> 5;
        const int l = rem & 31;
        const uint8_t* bp = r + (size_t) sb * 144u;
        const float d = mtp_ld_f16(bp);
        const float dmin = mtp_ld_f16(bp + 2);
        int sc, m;
        mtp_scale_min_k4(j, bp + 4, sc, m);
        const uint8_t qs = bp[16 + 32 * (j >> 1) + l];
        const int q = (j & 1) ? (qs >> 4) : (qs & 0xF);
        val = (d * (float) sc) * (float) q - (dmin * (float) m);
    } else if constexpr (T == gpu::T_Q6_K) {
        const int sb = i >> 8;
        const int rem = i & 255;
        const int j = rem >> 5;
        const int l = rem & 31;
        const int n2 = j >> 2;
        const int r4 = j & 3;
        const uint8_t* bp = r + (size_t) sb * 210u;
        const uint8_t* ql = bp + 64 * n2;
        const uint8_t* qh = bp + 128 + 32 * n2;
        const int8_t* sc = reinterpret_cast<const int8_t*>(bp + 192) + 8 * n2;
        const float d = mtp_ld_f16(bp + 208);
        const int is = l >> 4;
        int q;
        if (r4 == 0) q = (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
        else if (r4 == 1) q = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
        else if (r4 == 2) q = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
        else q = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
        val = d * (float) sc[is + 2 * r4] * (float) (q - 32);
    }
    out[i] = val * scale;
}

void launch_mtp_embed(const W& w, const int32_t* d_tok, float scale, float* out, cudaStream_t s) {
    const unsigned grid = (unsigned) ((w.n_in + 255) / 256);
    switch (w.type) {
    case gpu::T_F32:  k_mtp_embed_row<gpu::T_F32><<<grid, 256, 0, s>>>(w.d, w.row_bytes, d_tok, w.n_in, scale, out); break;
    case gpu::T_F16:  k_mtp_embed_row<gpu::T_F16><<<grid, 256, 0, s>>>(w.d, w.row_bytes, d_tok, w.n_in, scale, out); break;
    case gpu::T_BF16: k_mtp_embed_row<gpu::T_BF16><<<grid, 256, 0, s>>>(w.d, w.row_bytes, d_tok, w.n_in, scale, out); break;
    case gpu::T_Q8_0: k_mtp_embed_row<gpu::T_Q8_0><<<grid, 256, 0, s>>>(w.d, w.row_bytes, d_tok, w.n_in, scale, out); break;
    case gpu::T_Q4_0: k_mtp_embed_row<gpu::T_Q4_0><<<grid, 256, 0, s>>>(w.d, w.row_bytes, d_tok, w.n_in, scale, out); break;
    case gpu::T_Q5_1: k_mtp_embed_row<gpu::T_Q5_1><<<grid, 256, 0, s>>>(w.d, w.row_bytes, d_tok, w.n_in, scale, out); break;
    case gpu::T_Q4_K: k_mtp_embed_row<gpu::T_Q4_K><<<grid, 256, 0, s>>>(w.d, w.row_bytes, d_tok, w.n_in, scale, out); break;
    case gpu::T_Q6_K: k_mtp_embed_row<gpu::T_Q6_K><<<grid, 256, 0, s>>>(w.d, w.row_bytes, d_tok, w.n_in, scale, out); break;
    case gpu::T_Q8_0_BP422: k_mtp_embed_row_bp422<<<grid, 256, 0, s>>>(w.d, w.n_in, w.n_out, d_tok, scale, out); break;
    default:
        std::fprintf(stderr, "g4_mtp: embed: unsupported ggml type %d\n", w.type);
        std::exit(1);
    }
    MTPCK(cudaGetLastError());
}

// ====================================================================================================================
// Kernel 2: Coalesced warp-per-row FP32-activation GEMV + optional fused pair GeGLU
// ====================================================================================================================

template <bool Pair, bool FuseGeGLU>
__device__ __forceinline__ void mtp_gemv_store(int lane, int row, float acc0, float acc1, float* y0, float* y1) {
    acc0 = mtp_warp_sum(acc0);
    if constexpr (Pair) {
        acc1 = mtp_warp_sum(acc1);
        if (lane == 0) {
            if constexpr (FuseGeGLU) {
                y0[row] = gelu_tanh(acc0) * acc1;
            } else {
                y0[row] = acc0;
                y1[row] = acc1;
            }
        }
    } else {
        (void) acc1;
        (void) y1;
        if (lane == 0) y0[row] = acc0;
    }
}

template <bool Pair, bool FuseGeGLU>
__global__ __launch_bounds__(128) void k_mtp_gemv_q8_0(const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
                                                       size_t row_bytes, const float* __restrict__ x,
                                                       float* __restrict__ y0, float* __restrict__ y1,
                                                       int n_in, int n_out) {
    const int lane = (int) threadIdx.x;
    const int row = (int) blockIdx.x * 4 + (int) threadIdx.y;
    if (row >= n_out) return;
    const uint8_t* r0 = w0 + (size_t) row * row_bytes;
    const uint8_t* r1 = Pair ? (w1 + (size_t) row * row_bytes) : nullptr;
    const int nb = n_in >> 5;
    const int sub = lane & 7;
    const int blk0 = lane >> 3;
    float acc0 = 0.f, acc1 = 0.f;
    for (int b = blk0; b < nb; b += 4) {
        const float4 xv = reinterpret_cast<const float4*>(x + (b << 5))[sub];
        {
            const uint8_t* bp = r0 + (size_t) b * 34u;
            const float d = mtp_ld_f16(bp);
            const uint16_t* qp = reinterpret_cast<const uint16_t*>(bp + 2 + sub * 4);
            const uint16_t q01 = qp[0];
            const uint16_t q23 = qp[1];
            float dot4 = (float) (int8_t) (q01 & 0xFFu) * xv.x;
            dot4 = fmaf((float) (int8_t) (q01 >> 8), xv.y, dot4);
            dot4 = fmaf((float) (int8_t) (q23 & 0xFFu), xv.z, dot4);
            dot4 = fmaf((float) (int8_t) (q23 >> 8), xv.w, dot4);
            acc0 = fmaf(d, dot4, acc0);
        }
        if constexpr (Pair) {
            const uint8_t* bp = r1 + (size_t) b * 34u;
            const float d = mtp_ld_f16(bp);
            const uint16_t* qp = reinterpret_cast<const uint16_t*>(bp + 2 + sub * 4);
            const uint16_t q01 = qp[0];
            const uint16_t q23 = qp[1];
            float dot4 = (float) (int8_t) (q01 & 0xFFu) * xv.x;
            dot4 = fmaf((float) (int8_t) (q01 >> 8), xv.y, dot4);
            dot4 = fmaf((float) (int8_t) (q23 & 0xFFu), xv.z, dot4);
            dot4 = fmaf((float) (int8_t) (q23 >> 8), xv.w, dot4);
            acc1 = fmaf(d, dot4, acc1);
        }
    }
    mtp_gemv_store<Pair, FuseGeGLU>(lane, row, acc0, acc1, y0, y1);
}

template <bool Pair, bool FuseGeGLU>
__global__ __launch_bounds__(128) void k_mtp_gemv_q4_0(const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
                                                       size_t row_bytes, const float* __restrict__ x,
                                                       float* __restrict__ y0, float* __restrict__ y1,
                                                       int n_in, int n_out) {
    const int lane = (int) threadIdx.x;
    const int row = (int) blockIdx.x * 4 + (int) threadIdx.y;
    if (row >= n_out) return;
    const uint8_t* r0 = w0 + (size_t) row * row_bytes;
    const uint8_t* r1 = Pair ? (w1 + (size_t) row * row_bytes) : nullptr;
    const int nb = n_in >> 5;
    const int sub = lane & 3;
    const int blk0 = lane >> 2;
    float acc0 = 0.f, acc1 = 0.f;
    for (int b = blk0; b < nb; b += 8) {
        const float4 xl = reinterpret_cast<const float4*>(x + (b << 5))[sub];
        const float4 xh = reinterpret_cast<const float4*>(x + (b << 5) + 16)[sub];
        auto accum = [&](const uint8_t* bp, float& acc) {
            const float d = mtp_ld_f16(bp);
            // 18-byte blocks are 2-byte aligned, so load qs via two uint16_t reads (100% alignment-safe on CUDA & HIP)
            const uint16_t* qp = reinterpret_cast<const uint16_t*>(bp + 2 + sub * 4);
            const uint32_t q01 = (uint32_t) qp[0];
            const uint32_t q23 = (uint32_t) qp[1];
            float dot = (float) ((int) (q01 & 0x0Fu) - 8) * xl.x;
            dot = fmaf((float) ((int) ((q01 >> 8) & 0x0Fu) - 8), xl.y, dot);
            dot = fmaf((float) ((int) (q23 & 0x0Fu) - 8), xl.z, dot);
            dot = fmaf((float) ((int) ((q23 >> 8) & 0x0Fu) - 8), xl.w, dot);
            dot = fmaf((float) ((int) ((q01 >> 4) & 0x0Fu) - 8), xh.x, dot);
            dot = fmaf((float) ((int) ((q01 >> 12) & 0x0Fu) - 8), xh.y, dot);
            dot = fmaf((float) ((int) ((q23 >> 4) & 0x0Fu) - 8), xh.z, dot);
            dot = fmaf((float) ((int) ((q23 >> 12) & 0x0Fu) - 8), xh.w, dot);
            acc = fmaf(d, dot, acc);
        };
        accum(r0 + (size_t) b * 18u, acc0);
        if constexpr (Pair) accum(r1 + (size_t) b * 18u, acc1);
    }
    mtp_gemv_store<Pair, FuseGeGLU>(lane, row, acc0, acc1, y0, y1);
}

template <bool Pair, bool FuseGeGLU>
__global__ __launch_bounds__(128) void k_mtp_gemv_q4_k(const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
                                                       size_t row_bytes, const float* __restrict__ x,
                                                       float* __restrict__ y0, float* __restrict__ y1,
                                                       int n_in, int n_out) {
    const int lane = (int) threadIdx.x;
    const int row = (int) blockIdx.x * 4 + (int) threadIdx.y;
    if (row >= n_out) return;
    const uint8_t* r0 = w0 + (size_t) row * row_bytes;
    const uint8_t* r1 = Pair ? (w1 + (size_t) row * row_bytes) : nullptr;
    const int nsb = n_in >> 8;
    const int j = lane >> 3;
    const int q = lane & 7;
    const int qs_off = 16 + 32 * j + 4 * q;
    float acc0 = 0.f, acc1 = 0.f;
    for (int sb = 0; sb < nsb; ++sb) {
        const float4 xl = reinterpret_cast<const float4*>(x + sb * 256 + 64 * j)[q];
        const float4 xh = reinterpret_cast<const float4*>(x + sb * 256 + 64 * j + 32)[q];
        const float sum_l = (xl.x + xl.y) + (xl.z + xl.w);
        const float sum_h = (xh.x + xh.y) + (xh.z + xh.w);
        auto accum = [&](const uint8_t* bp, float& acc) {
            const float d = mtp_ld_f16(bp);
            const float dmin = mtp_ld_f16(bp + 2);
            int sc0, m0, sc1, m1;
            mtp_scale_min_k4(2 * j, bp + 4, sc0, m0);
            mtp_scale_min_k4(2 * j + 1, bp + 4, sc1, m1);
            const uint32_t qs4 = *reinterpret_cast<const uint32_t*>(bp + qs_off);
            float dot_l = (float) (qs4 & 0xFu) * xl.x;
            dot_l = fmaf((float) ((qs4 >> 8) & 0xFu), xl.y, dot_l);
            dot_l = fmaf((float) ((qs4 >> 16) & 0xFu), xl.z, dot_l);
            dot_l = fmaf((float) ((qs4 >> 24) & 0xFu), xl.w, dot_l);
            float dot_h = (float) ((qs4 >> 4) & 0xFu) * xh.x;
            dot_h = fmaf((float) ((qs4 >> 12) & 0xFu), xh.y, dot_h);
            dot_h = fmaf((float) ((qs4 >> 20) & 0xFu), xh.z, dot_h);
            dot_h = fmaf((float) ((qs4 >> 28) & 0xFu), xh.w, dot_h);
            acc = fmaf(d * (float) sc0, dot_l, acc);
            acc = fmaf(-dmin * (float) m0, sum_l, acc);
            acc = fmaf(d * (float) sc1, dot_h, acc);
            acc = fmaf(-dmin * (float) m1, sum_h, acc);
        };
        accum(r0 + (size_t) sb * 144u, acc0);
        if constexpr (Pair) accum(r1 + (size_t) sb * 144u, acc1);
    }
    mtp_gemv_store<Pair, FuseGeGLU>(lane, row, acc0, acc1, y0, y1);
}

template <bool Pair, bool FuseGeGLU>
__global__ __launch_bounds__(128) void k_mtp_gemv_q5_1(const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
                                                       size_t row_bytes, const float* __restrict__ x,
                                                       float* __restrict__ y0, float* __restrict__ y1,
                                                       int n_in, int n_out) {
    const int lane = (int) threadIdx.x;
    const int row = (int) blockIdx.x * 4 + (int) threadIdx.y;
    if (row >= n_out) return;
    const uint8_t* r0 = w0 + (size_t) row * row_bytes;
    const uint8_t* r1 = Pair ? (w1 + (size_t) row * row_bytes) : nullptr;
    const int nb = n_in >> 5;
    const int sub = lane & 3;
    const int blk0 = lane >> 2;
    float acc0 = 0.f, acc1 = 0.f;
    for (int b = blk0; b < nb; b += 8) {
        const float4 xl = reinterpret_cast<const float4*>(x + b * 32)[sub];
        const float4 xh = reinterpret_cast<const float4*>(x + b * 32 + 16)[sub];
        const float sum = ((xl.x + xl.y) + (xl.z + xl.w)) + ((xh.x + xh.y) + (xh.z + xh.w));
        auto accum = [&](const uint8_t* bp, float& acc) {
            const float d = mtp_ld_f16(bp);
            const float m = mtp_ld_f16(bp + 2);
            const uint32_t qh = *reinterpret_cast<const uint32_t*>(bp + 4);
            const uint32_t qs4 = *reinterpret_cast<const uint32_t*>(bp + 8 + sub * 4);
            const uint32_t qh_lo = qh >> (sub * 4);
            const uint32_t qh_hi = qh >> (16 + sub * 4);
            const uint32_t l0 = (qs4 & 0x0Fu) | ((qh_lo << 4) & 0x10u);
            const uint32_t l1 = ((qs4 >> 8) & 0x0Fu) | ((qh_lo << 3) & 0x10u);
            const uint32_t l2 = ((qs4 >> 16) & 0x0Fu) | ((qh_lo << 2) & 0x10u);
            const uint32_t l3 = ((qs4 >> 24) & 0x0Fu) | ((qh_lo << 1) & 0x10u);
            const uint32_t h0 = ((qs4 >> 4) & 0x0Fu) | ((qh_hi << 4) & 0x10u);
            const uint32_t h1 = ((qs4 >> 12) & 0x0Fu) | ((qh_hi << 3) & 0x10u);
            const uint32_t h2 = ((qs4 >> 20) & 0x0Fu) | ((qh_hi << 2) & 0x10u);
            const uint32_t h3 = ((qs4 >> 28) & 0x0Fu) | ((qh_hi << 1) & 0x10u);
            float dot = (float) l0 * xl.x;
            dot = fmaf((float) l1, xl.y, dot);
            dot = fmaf((float) l2, xl.z, dot);
            dot = fmaf((float) l3, xl.w, dot);
            dot = fmaf((float) h0, xh.x, dot);
            dot = fmaf((float) h1, xh.y, dot);
            dot = fmaf((float) h2, xh.z, dot);
            dot = fmaf((float) h3, xh.w, dot);
            acc = fmaf(d, dot, fmaf(m, sum, acc));
        };
        accum(r0 + (size_t) b * 24u, acc0);
        if constexpr (Pair) accum(r1 + (size_t) b * 24u, acc1);
    }
    mtp_gemv_store<Pair, FuseGeGLU>(lane, row, acc0, acc1, y0, y1);
}

template <bool Pair, bool FuseGeGLU>
__global__ __launch_bounds__(128) void k_mtp_gemv_q6_k(const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
                                                       size_t row_bytes, const float* __restrict__ x,
                                                       float* __restrict__ y0, float* __restrict__ y1,
                                                       int n_in, int n_out) {
    const int lane = (int) threadIdx.x;
    const int row = (int) blockIdx.x * 4 + (int) threadIdx.y;
    if (row >= n_out) return;
    const uint8_t* r0 = w0 + (size_t) row * row_bytes;
    const uint8_t* r1 = Pair ? (w1 + (size_t) row * row_bytes) : nullptr;
    const int nsb = n_in >> 8;
    const int n = lane >> 4;
    const int l = lane & 15;
    float acc0 = 0.f, acc1 = 0.f;
    for (int sb = 0; sb < nsb; ++sb) {
        const float* xs = x + sb * 256 + 128 * n + l;
        const float x0 = xs[0], x1 = xs[16], x2 = xs[32], x3 = xs[48];
        const float x4 = xs[64], x5 = xs[80], x6 = xs[96], x7 = xs[112];
        auto accum = [&](const uint8_t* bp, float& acc) {
            const uint8_t* ql = bp + 64 * n;
            const uint8_t* qh = bp + 128 + 32 * n;
            const int8_t* sc = reinterpret_cast<const int8_t*>(bp + 192) + 8 * n;
            const float d = mtp_ld_f16(bp + 208);
            const uint8_t ql0 = ql[l], ql1 = ql[l + 16], ql2 = ql[l + 32], ql3 = ql[l + 48];
            const uint8_t qh0 = qh[l], qh1 = qh[l + 16];
            const int q00 = (int) ((ql0 & 0xFu) | (((qh0 >> 0) & 3u) << 4)) - 32;
            const int q01 = (int) ((ql1 & 0xFu) | (((qh1 >> 0) & 3u) << 4)) - 32;
            const int q10 = (int) ((ql2 & 0xFu) | (((qh0 >> 2) & 3u) << 4)) - 32;
            const int q11 = (int) ((ql3 & 0xFu) | (((qh1 >> 2) & 3u) << 4)) - 32;
            const int q20 = (int) ((ql0 >> 4) | (((qh0 >> 4) & 3u) << 4)) - 32;
            const int q21 = (int) ((ql1 >> 4) | (((qh1 >> 4) & 3u) << 4)) - 32;
            const int q30 = (int) ((ql2 >> 4) | (((qh0 >> 6) & 3u) << 4)) - 32;
            const int q31 = (int) ((ql3 >> 4) | (((qh1 >> 6) & 3u) << 4)) - 32;
            float s = (float) (sc[0] * q00) * x0;
            s = fmaf((float) (sc[1] * q01), x1, s);
            s = fmaf((float) (sc[2] * q10), x2, s);
            s = fmaf((float) (sc[3] * q11), x3, s);
            s = fmaf((float) (sc[4] * q20), x4, s);
            s = fmaf((float) (sc[5] * q21), x5, s);
            s = fmaf((float) (sc[6] * q30), x6, s);
            s = fmaf((float) (sc[7] * q31), x7, s);
            acc = fmaf(d, s, acc);
        };
        accum(r0 + (size_t) sb * 210u, acc0);
        if constexpr (Pair) accum(r1 + (size_t) sb * 210u, acc1);
    }
    mtp_gemv_store<Pair, FuseGeGLU>(lane, row, acc0, acc1, y0, y1);
}

template <bool Pair, bool FuseGeGLU>
__global__ __launch_bounds__(128) void k_mtp_gemv_f16(const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
                                                      size_t row_bytes, const float* __restrict__ x,
                                                      float* __restrict__ y0, float* __restrict__ y1,
                                                      int n_in, int n_out) {
    const int lane = (int) threadIdx.x;
    const int row = (int) blockIdx.x * 4 + (int) threadIdx.y;
    if (row >= n_out) return;
    const uint8_t* r0 = w0 + (size_t) row * row_bytes;
    const uint8_t* r1 = Pair ? (w1 + (size_t) row * row_bytes) : nullptr;
    const uint16_t* h0 = reinterpret_cast<const uint16_t*>(r0);
    const uint16_t* h1 = Pair ? reinterpret_cast<const uint16_t*>(r1) : nullptr;
    float acc0 = 0.f, acc1 = 0.f;
    const bool aligned16 = ((((uintptr_t) r0 | (uintptr_t) x | (Pair ? (uintptr_t) r1 : 0u)) & 15u) == 0u);
    if (aligned16) {
        const int n8 = n_in >> 3;
        const uint4* u0 = reinterpret_cast<const uint4*>(r0);
        const uint4* u1 = Pair ? reinterpret_cast<const uint4*>(r1) : nullptr;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (int i = lane; i < n8; i += 32) {
            const float4 xa = x4[2 * i];
            const float4 xb = x4[2 * i + 1];
            auto accum_u4 = [&](const uint4 u, float& acc) {
                acc = fmaf(__half2float(__ushort_as_half((uint16_t) (u.x & 0xFFFFu))), xa.x, acc);
                acc = fmaf(__half2float(__ushort_as_half((uint16_t) (u.x >> 16))), xa.y, acc);
                acc = fmaf(__half2float(__ushort_as_half((uint16_t) (u.y & 0xFFFFu))), xa.z, acc);
                acc = fmaf(__half2float(__ushort_as_half((uint16_t) (u.y >> 16))), xa.w, acc);
                acc = fmaf(__half2float(__ushort_as_half((uint16_t) (u.z & 0xFFFFu))), xb.x, acc);
                acc = fmaf(__half2float(__ushort_as_half((uint16_t) (u.z >> 16))), xb.y, acc);
                acc = fmaf(__half2float(__ushort_as_half((uint16_t) (u.w & 0xFFFFu))), xb.z, acc);
                acc = fmaf(__half2float(__ushort_as_half((uint16_t) (u.w >> 16))), xb.w, acc);
            };
            accum_u4(u0[i], acc0);
            if constexpr (Pair) accum_u4(u1[i], acc1);
        }
        for (int i = n8 * 8 + lane; i < n_in; i += 32) {
            const float xv = x[i];
            acc0 = fmaf(__half2float(__ushort_as_half(h0[i])), xv, acc0);
            if constexpr (Pair) acc1 = fmaf(__half2float(__ushort_as_half(h1[i])), xv, acc1);
        }
    } else {
        for (int i = lane; i < n_in; i += 32) {
            const float xv = x[i];
            acc0 = fmaf(__half2float(__ushort_as_half(h0[i])), xv, acc0);
            if constexpr (Pair) acc1 = fmaf(__half2float(__ushort_as_half(h1[i])), xv, acc1);
        }
    }
    mtp_gemv_store<Pair, FuseGeGLU>(lane, row, acc0, acc1, y0, y1);
}

template <bool Pair, bool FuseGeGLU>
__global__ __launch_bounds__(128) void k_mtp_gemv_bf16(const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
                                                       size_t row_bytes, const float* __restrict__ x,
                                                       float* __restrict__ y0, float* __restrict__ y1,
                                                       int n_in, int n_out) {
    const int lane = (int) threadIdx.x;
    const int row = (int) blockIdx.x * 4 + (int) threadIdx.y;
    if (row >= n_out) return;
    const uint8_t* r0 = w0 + (size_t) row * row_bytes;
    const uint8_t* r1 = Pair ? (w1 + (size_t) row * row_bytes) : nullptr;
    const uint16_t* h0 = reinterpret_cast<const uint16_t*>(r0);
    const uint16_t* h1 = Pair ? reinterpret_cast<const uint16_t*>(r1) : nullptr;
    float acc0 = 0.f, acc1 = 0.f;
    const bool aligned16 = ((((uintptr_t) r0 | (uintptr_t) x | (Pair ? (uintptr_t) r1 : 0u)) & 15u) == 0u);
    if (aligned16) {
        const int n8 = n_in >> 3;
        const uint4* u0 = reinterpret_cast<const uint4*>(r0);
        const uint4* u1 = Pair ? reinterpret_cast<const uint4*>(r1) : nullptr;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (int i = lane; i < n8; i += 32) {
            const float4 xa = x4[2 * i];
            const float4 xb = x4[2 * i + 1];
            auto accum_u4 = [&](const uint4 u, float& acc) {
                acc = fmaf(__uint_as_float((u.x & 0xFFFFu) << 16), xa.x, acc);
                acc = fmaf(__uint_as_float(u.x & 0xFFFF0000u), xa.y, acc);
                acc = fmaf(__uint_as_float((u.y & 0xFFFFu) << 16), xa.z, acc);
                acc = fmaf(__uint_as_float(u.y & 0xFFFF0000u), xa.w, acc);
                acc = fmaf(__uint_as_float((u.z & 0xFFFFu) << 16), xb.x, acc);
                acc = fmaf(__uint_as_float(u.z & 0xFFFF0000u), xb.y, acc);
                acc = fmaf(__uint_as_float((u.w & 0xFFFFu) << 16), xb.z, acc);
                acc = fmaf(__uint_as_float(u.w & 0xFFFF0000u), xb.w, acc);
            };
            accum_u4(u0[i], acc0);
            if constexpr (Pair) accum_u4(u1[i], acc1);
        }
        for (int i = n8 * 8 + lane; i < n_in; i += 32) {
            const float xv = x[i];
            acc0 = fmaf(__uint_as_float((uint32_t) h0[i] << 16), xv, acc0);
            if constexpr (Pair) acc1 = fmaf(__uint_as_float((uint32_t) h1[i] << 16), xv, acc1);
        }
    } else {
        for (int i = lane; i < n_in; i += 32) {
            const float xv = x[i];
            acc0 = fmaf(__uint_as_float((uint32_t) h0[i] << 16), xv, acc0);
            if constexpr (Pair) acc1 = fmaf(__uint_as_float((uint32_t) h1[i] << 16), xv, acc1);
        }
    }
    mtp_gemv_store<Pair, FuseGeGLU>(lane, row, acc0, acc1, y0, y1);
}

template <bool Pair, bool FuseGeGLU>
__global__ __launch_bounds__(128) void k_mtp_gemv_f32(const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
                                                      size_t row_bytes, const float* __restrict__ x,
                                                      float* __restrict__ y0, float* __restrict__ y1,
                                                      int n_in, int n_out) {
    const int lane = (int) threadIdx.x;
    const int row = (int) blockIdx.x * 4 + (int) threadIdx.y;
    if (row >= n_out) return;
    const uint8_t* r0 = w0 + (size_t) row * row_bytes;
    const uint8_t* r1 = Pair ? (w1 + (size_t) row * row_bytes) : nullptr;
    const float* f0 = reinterpret_cast<const float*>(r0);
    const float* f1 = Pair ? reinterpret_cast<const float*>(r1) : nullptr;
    float acc0 = 0.f, acc1 = 0.f;
    const bool aligned16 = ((((uintptr_t) r0 | (uintptr_t) x | (Pair ? (uintptr_t) r1 : 0u)) & 15u) == 0u);
    if (aligned16) {
        const int n4 = n_in >> 2;
        const float4* v0 = reinterpret_cast<const float4*>(r0);
        const float4* v1 = Pair ? reinterpret_cast<const float4*>(r1) : nullptr;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (int i = lane; i < n4; i += 32) {
            const float4 xv = x4[i];
            const float4 a = v0[i];
            acc0 = fmaf(a.x, xv.x, acc0);
            acc0 = fmaf(a.y, xv.y, acc0);
            acc0 = fmaf(a.z, xv.z, acc0);
            acc0 = fmaf(a.w, xv.w, acc0);
            if constexpr (Pair) {
                const float4 b = v1[i];
                acc1 = fmaf(b.x, xv.x, acc1);
                acc1 = fmaf(b.y, xv.y, acc1);
                acc1 = fmaf(b.z, xv.z, acc1);
                acc1 = fmaf(b.w, xv.w, acc1);
            }
        }
        for (int i = n4 * 4 + lane; i < n_in; i += 32) {
            const float xv = x[i];
            acc0 = fmaf(f0[i], xv, acc0);
            if constexpr (Pair) acc1 = fmaf(f1[i], xv, acc1);
        }
    } else {
        for (int i = lane; i < n_in; i += 32) {
            const float xv = x[i];
            acc0 = fmaf(f0[i], xv, acc0);
            if constexpr (Pair) acc1 = fmaf(f1[i], xv, acc1);
        }
    }
    mtp_gemv_store<Pair, FuseGeGLU>(lane, row, acc0, acc1, y0, y1);
}

template <bool Pair, bool FuseGeGLU>
void launch_mtp_gemv_impl(int type, const uint8_t* w0, const uint8_t* w1, size_t row_bytes, const float* x,
                          float* y0, float* y1, int n_in, int n_out, cudaStream_t s) {
    if (n_out <= 0) return;
    const dim3 block(32, 4);
    const dim3 grid((unsigned) ((n_out + 3) / 4));
    switch (type) {
    case gpu::T_Q8_0: k_mtp_gemv_q8_0<Pair, FuseGeGLU><<<grid, block, 0, s>>>(w0, w1, row_bytes, x, y0, y1, n_in, n_out); break;
    case gpu::T_Q4_0: k_mtp_gemv_q4_0<Pair, FuseGeGLU><<<grid, block, 0, s>>>(w0, w1, row_bytes, x, y0, y1, n_in, n_out); break;
    case gpu::T_Q4_K: k_mtp_gemv_q4_k<Pair, FuseGeGLU><<<grid, block, 0, s>>>(w0, w1, row_bytes, x, y0, y1, n_in, n_out); break;
    case gpu::T_Q5_1: k_mtp_gemv_q5_1<Pair, FuseGeGLU><<<grid, block, 0, s>>>(w0, w1, row_bytes, x, y0, y1, n_in, n_out); break;
    case gpu::T_Q6_K: k_mtp_gemv_q6_k<Pair, FuseGeGLU><<<grid, block, 0, s>>>(w0, w1, row_bytes, x, y0, y1, n_in, n_out); break;
    case gpu::T_F16:  k_mtp_gemv_f16<Pair, FuseGeGLU><<<grid, block, 0, s>>>(w0, w1, row_bytes, x, y0, y1, n_in, n_out); break;
    case gpu::T_BF16: k_mtp_gemv_bf16<Pair, FuseGeGLU><<<grid, block, 0, s>>>(w0, w1, row_bytes, x, y0, y1, n_in, n_out); break;
    case gpu::T_F32:  k_mtp_gemv_f32<Pair, FuseGeGLU><<<grid, block, 0, s>>>(w0, w1, row_bytes, x, y0, y1, n_in, n_out); break;
    default:
        std::fprintf(stderr, "g4_mtp: gemv: unsupported ggml type %d\n", type);
        std::exit(1);
    }
    MTPCK(cudaGetLastError());
}

inline void launch_mtp_gemv(const W& w, const float* x, float* y, cudaStream_t s) {
    launch_mtp_gemv_impl<false, false>(w.type, w.d, nullptr, w.row_bytes, x, y, nullptr, w.n_in, w.n_out, s);
}

__global__ void k_mtp_gelu_mul(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ h, int n) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i < n) h[i] = gelu_tanh(g[i]) * u[i];
}

inline void launch_mtp_gate_up_geglu(const W& wg, const W& wu, const float* x, float* h, float* tmp_g, float* tmp_u,
                                     cudaStream_t s) {
    if (wg.type == wu.type && wg.row_bytes == wu.row_bytes) {
        launch_mtp_gemv_impl<true, true>(wg.type, wg.d, wu.d, wg.row_bytes, x, h, nullptr, wg.n_in, wg.n_out, s);
    } else {
        launch_mtp_gemv(wg, x, tmp_g, s);
        launch_mtp_gemv(wu, x, tmp_u, s);
        k_mtp_gelu_mul<<<(unsigned) ((wg.n_out + 255) / 256), 256, 0, s>>>(tmp_g, tmp_u, h, wg.n_out);
        MTPCK(cudaGetLastError());
    }
}

// ====================================================================================================================
// Kernel 3: Fused RMSNorm / Residual / Layer-Scale kernels (1 CTA x 256 threads)
// ====================================================================================================================

__global__ __launch_bounds__(256) void k_mtp_rms(const float* __restrict__ x, const float* __restrict__ w,
                                                 float* __restrict__ y, int n, float eps) {
    __shared__ float sh[8];
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float s = 0.f;
    for (int i = tid; i < n; i += 256) {
        const float v = x[i];
        s = fmaf(v, v, s);
    }
    s = mtp_warp_sum(s);
    if (lane == 0) sh[warp] = s;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 8 ? sh[lane] : 0.f;
        tot = mtp_warp_sum(tot);
        if (lane == 0) sh[0] = rsqrtf(tot / (float) n + eps);
    }
    __syncthreads();
    const float inv = sh[0];
    for (int i = tid; i < n; i += 256) y[i] = x[i] * inv * w[i];
}

// hs[i] += RMSNorm(att_out, post_attn_norm)[i];  h[i] = RMSNorm(hs, ffn_norm)[i];
__global__ __launch_bounds__(256) void k_mtp_post_attn_and_pre_ffn(
    float* __restrict__ hs, const float* __restrict__ att_out,
    const float* __restrict__ post_attn_norm, const float* __restrict__ ffn_norm,
    float* __restrict__ h, int DE, float eps) {
    extern __shared__ float sm[];  // [DE]
    __shared__ float sh[8];
    __shared__ float s_inv;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float sa = 0.f;
    for (int i = tid; i < DE; i += 256) {
        const float v = att_out[i];
        sa = fmaf(v, v, sa);
    }
    sa = mtp_warp_sum(sa);
    if (lane == 0) sh[warp] = sa;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 8 ? sh[lane] : 0.f;
        tot = mtp_warp_sum(tot);
        if (lane == 0) s_inv = rsqrtf(tot / (float) DE + eps);
    }
    __syncthreads();
    const float r_att = s_inv;

    float sx = 0.f;
    for (int i = tid; i < DE; i += 256) {
        const float v = hs[i] + att_out[i] * r_att * post_attn_norm[i];
        hs[i] = v;
        sm[i] = v;
        sx = fmaf(v, v, sx);
    }
    sx = mtp_warp_sum(sx);
    if (lane == 0) sh[warp] = sx;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 8 ? sh[lane] : 0.f;
        tot = mtp_warp_sum(tot);
        if (lane == 0) s_inv = rsqrtf(tot / (float) DE + eps);
    }
    __syncthreads();
    const float r_hs = s_inv;
    for (int i = tid; i < DE; i += 256) h[i] = sm[i] * r_hs * ffn_norm[i];
}

// hs[i] = (hs[i] + RMSNorm(mlp, post_ffw_norm)[i]) * layer_scale[0];  next_h[i] = RMSNorm(hs, next_norm)[i];
__global__ __launch_bounds__(256) void k_mtp_post_ffn_and_next_norm(
    float* __restrict__ hs, const float* __restrict__ mlp,
    const float* __restrict__ post_ffw_norm, const float* __restrict__ layer_scale,
    const float* __restrict__ next_norm, float* __restrict__ next_h, int DE, float eps) {
    extern __shared__ float sm[];  // [DE]
    __shared__ float sh[8];
    __shared__ float s_inv;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float sm_sq = 0.f;
    for (int i = tid; i < DE; i += 256) {
        const float v = mlp[i];
        sm_sq = fmaf(v, v, sm_sq);
    }
    sm_sq = mtp_warp_sum(sm_sq);
    if (lane == 0) sh[warp] = sm_sq;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 8 ? sh[lane] : 0.f;
        tot = mtp_warp_sum(tot);
        if (lane == 0) s_inv = rsqrtf(tot / (float) DE + eps);
    }
    __syncthreads();
    const float r_mlp = s_inv;
    const float sc = layer_scale[0];

    float sx = 0.f;
    for (int i = tid; i < DE; i += 256) {
        const float v = (hs[i] + mlp[i] * r_mlp * post_ffw_norm[i]) * sc;
        hs[i] = v;
        sm[i] = v;
        sx = fmaf(v, v, sx);
    }
    sx = mtp_warp_sum(sx);
    if (lane == 0) sh[warp] = sx;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 8 ? sh[lane] : 0.f;
        tot = mtp_warp_sum(tot);
        if (lane == 0) s_inv = rsqrtf(tot / (float) DE + eps);
    }
    __syncthreads();
    const float r_hs = s_inv;
    for (int i = tid; i < DE; i += 256) next_h[i] = sm[i] * r_hs * next_norm[i];
}

// ====================================================================================================================
// Kernel 4: Per-head Q RMSNorm + NEOX RoPE at anchor position `pos = d_io[0]`
// ====================================================================================================================

__global__ __launch_bounds__(256) void k_mtp_q_norm_rope(
    float* __restrict__ q, const float* __restrict__ q_norm, int D, int n_rot, float base,
    const float* __restrict__ rope_freqs, int n_freqs,
    const float2* __restrict__ rope_lo, const float2* __restrict__ rope_hi, int n_pairs,
    const int32_t* __restrict__ d_pos, float eps) {
    __shared__ float sq[kMaxHead];
    __shared__ float sh[8];
    __shared__ float s_inv;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float* qh = q + (size_t) blockIdx.x * (size_t) D;

    float s = 0.f;
    for (int i = tid; i < D; i += 256) {
        const float v = qh[i];
        sq[i] = v;
        s = fmaf(v, v, s);
    }
    s = mtp_warp_sum(s);
    if (lane == 0) sh[warp] = s;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 8 ? sh[lane] : 0.f;
        tot = mtp_warp_sum(tot);
        if (lane == 0) s_inv = rsqrtf(tot / (float) D + eps);
    }
    __syncthreads();
    const float inv = s_inv;
    for (int i = tid; i < D; i += 256) sq[i] = sq[i] * inv * q_norm[i];
    __syncthreads();

    const int pos = *d_pos;
    const int half = n_rot >> 1;
    if (rope_lo != nullptr) {
        for (int i = tid; i < half; i += 256) {
            const float a = sq[i];
            const float b = sq[i + half];
            if (i < n_pairs) {
                float cs, sn;
                mtp_rope_cs(rope_lo, rope_hi, n_pairs, pos, i, cs, sn);
                qh[i]        = fmaf(a, cs, -b * sn);
                qh[i + half] = fmaf(a, sn,  b * cs);
            } else {
                qh[i]        = a;
                qh[i + half] = b;
            }
        }
    } else {
        const float theta_scale = powf(base, -2.0f / (float) n_rot);
        for (int i = tid; i < half; i += 256) {
            const float a = sq[i];
            const float b = sq[i + half];
            const float f = (rope_freqs && i < n_freqs) ? rope_freqs[i] : 1.0f;
            if (f > 1e20f) {
                qh[i]        = a;
                qh[i + half] = b;
            } else {
                const float theta = (float) pos * powf(theta_scale, (float) i) / f;
                float sn, cs;
                sincosf(theta, &sn, &cs);
                qh[i]        = fmaf(a, cs, -b * sn);
                qh[i + half] = fmaf(a, sn,  b * cs);
            }
        }
    }
    for (int i = n_rot + tid; i < D; i += 256) qh[i] = sq[i];
}

// ====================================================================================================================
// Kernel 5: Coalesced GQA Split-K FlashDecoding over target's shared KV caches (SWA hd=256 & Global k_eq_v hd=512)
// ====================================================================================================================

template <KvType T>
__device__ __forceinline__ constexpr size_t mtp_kv_slice256_bytes() {
    if constexpr (T == KvType::F32) return 256u * 4u;
    else if constexpr (T == KvType::F16) return 256u * 2u;
    else if constexpr (T == KvType::Fp8) return 256u * 1u;
    else return 8u * kQ8BlockBytes;
}

template <KvType T>
__device__ __forceinline__ void mtp_kv_load_slice256(const uint8_t* __restrict__ slice_ptr, int lane, float out[8]) {
    if constexpr (T == KvType::F32) {
        const float4* p4 = reinterpret_cast<const float4*>(slice_ptr + (size_t) lane * 32u);
        const float4 a = p4[0];
        const float4 b = p4[1];
        out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
        out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
    } else if constexpr (T == KvType::F16) {
        const uint4 raw = *reinterpret_cast<const uint4*>(slice_ptr + (size_t) lane * 16u);
        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        const float2 f45 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
        const float2 f67 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
        out[0] = f01.x; out[1] = f01.y;
        out[2] = f23.x; out[3] = f23.y;
        out[4] = f45.x; out[5] = f45.y;
        out[6] = f67.x; out[7] = f67.y;
    } else if constexpr (T == KvType::Fp8) {
        const uint2 raw = *reinterpret_cast<const uint2*>(slice_ptr + (size_t) lane * 8u);
        const __half2_raw h01 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (raw.x & 0xffffu), __NV_E4M3);
        const __half2_raw h23 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (raw.x >> 16), __NV_E4M3);
        const __half2_raw h45 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (raw.y & 0xffffu), __NV_E4M3);
        const __half2_raw h67 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (raw.y >> 16), __NV_E4M3);
        const float2 f01 = __half22float2(__half2(h01));
        const float2 f23 = __half22float2(__half2(h23));
        const float2 f45 = __half22float2(__half2(h45));
        const float2 f67 = __half22float2(__half2(h67));
        out[0] = f01.x; out[1] = f01.y;
        out[2] = f23.x; out[3] = f23.y;
        out[4] = f45.x; out[5] = f45.y;
        out[6] = f67.x; out[7] = f67.y;
    } else {
        const int blk = lane >> 2;
        const int sub = lane & 3;
        const uint8_t* bp = slice_ptr + (size_t) blk * kQ8BlockBytes;
        const float d = mtp_ld_f16(bp);
        const uint16_t* qp = reinterpret_cast<const uint16_t*>(bp + 2u + (size_t) sub * 8u);
        const uint16_t q01 = qp[0], q23 = qp[1], q45 = qp[2], q67 = qp[3];
        out[0] = d * (float) (int8_t) (q01 & 0xffu);
        out[1] = d * (float) (int8_t) (q01 >> 8);
        out[2] = d * (float) (int8_t) (q23 & 0xffu);
        out[3] = d * (float) (int8_t) (q23 >> 8);
        out[4] = d * (float) (int8_t) (q45 & 0xffu);
        out[5] = d * (float) (int8_t) (q45 >> 8);
        out[6] = d * (float) (int8_t) (q67 & 0xffu);
        out[7] = d * (float) (int8_t) (q67 >> 8);
    }
}

template <KvType T>
__device__ __forceinline__ void mtp_kv_load_256(const void* __restrict__ base, size_t row_idx, int lane, float out[8]) {
    constexpr size_t kRowBytes = mtp_kv_slice256_bytes<T>();
    mtp_kv_load_slice256<T>(reinterpret_cast<const uint8_t*>(base) + row_idx * kRowBytes, lane, out);
}

template <KvType T>
__device__ __forceinline__ void mtp_kv_load_512_halves(const void* __restrict__ base, size_t row_idx, int lane,
                                                       float vlo[8], float vhi[8]) {
    constexpr size_t kHalfBytes = mtp_kv_slice256_bytes<T>();
    const uint8_t* row_ptr = reinterpret_cast<const uint8_t*>(base) + row_idx * (2u * kHalfBytes);
    mtp_kv_load_slice256<T>(row_ptr, lane, vlo);
    mtp_kv_load_slice256<T>(row_ptr + kHalfBytes, lane, vhi);
}

// SWA Cross-Attention: reads target's `kv_swa` for keys `[max(0, pos - eff_win + 1) .. pos - 1]`.
template <KvType T>
__global__ __launch_bounds__(256, 2) void k_mtp_flash_swa(const G4KvLayer kv, const float* __restrict__ q,
                                                          float* __restrict__ part, int n_head, int window,
                                                          int n_splits, const int32_t* __restrict__ d_io) {
    constexpr int D = 256;
    constexpr size_t kPartStride = (size_t) (D + 2);

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int gqa = n_head / kv.n_kv;
    const int groups_per_kv = (gqa + 1) >> 1;
    const int kvh = (int) blockIdx.x / groups_per_kv;
    const int grp = (int) blockIdx.x % groups_per_kv;
    const int h0 = kvh * gqa + grp * 2;
    const int h1 = h0 + 1;
    const bool has_h1 = (grp * 2 + 1) < gqa;
    const int split = (int) blockIdx.y;

    const int pos = d_io[0];
    const int seen = d_io[1];  // pos - 1
    const int eff_win = (window < kv.cap) ? window : kv.cap;
    const int p0 = (pos - eff_win + 1 > 0) ? (pos - eff_win + 1) : 0;
    const int n = (seen >= p0) ? (seen - p0 + 1) : 0;
    const int j_beg = (int) (((int64_t) n * split) / n_splits);
    const int j_end = (int) (((int64_t) n * (split + 1)) / n_splits);

    if (j_beg >= j_end) {
        if (tid == 0) {
            float* p_h0 = part + ((size_t) h0 * (size_t) n_splits + (size_t) split) * kPartStride;
            p_h0[0] = -INFINITY;
            p_h0[1] = 0.0f;
            if (has_h1) {
                float* p_h1 = part + ((size_t) h1 * (size_t) n_splits + (size_t) split) * kPartStride;
                p_h1[0] = -INFINITY;
                p_h1[1] = 0.0f;
            }
        }
        return;
    }

    float q0[8], q1[8];
    {
        const float4* pq0 = reinterpret_cast<const float4*>(q + (size_t) h0 * D + (size_t) lane * 8u);
        const float4 a0 = pq0[0], b0 = pq0[1];
        q0[0] = a0.x; q0[1] = a0.y; q0[2] = a0.z; q0[3] = a0.w;
        q0[4] = b0.x; q0[5] = b0.y; q0[6] = b0.z; q0[7] = b0.w;
        if (has_h1) {
            const float4* pq1 = reinterpret_cast<const float4*>(q + (size_t) h1 * D + (size_t) lane * 8u);
            const float4 a1 = pq1[0], b1 = pq1[1];
            q1[0] = a1.x; q1[1] = a1.y; q1[2] = a1.z; q1[3] = a1.w;
            q1[4] = b1.x; q1[5] = b1.y; q1[6] = b1.z; q1[7] = b1.w;
        }
    }

    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;
    float o0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float o1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const size_t head_base = (size_t) kvh * (size_t) kv.cap;
    for (int j = j_beg + warp; j < j_end; j += 8) {
        const int key_pos = p0 + j;
        const int cell = kv.ring ? (key_pos % kv.cap) : key_pos;
        const size_t row_idx = head_base + (size_t) cell;
        float kr[8];
        mtp_kv_load_256<T>(kv.k, row_idx, lane, kr);
        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            s0 = fmaf(q0[k], kr[k], s0);
            if (has_h1) s1 = fmaf(q1[k], kr[k], s1);
        }
        s0 = mtp_warp_sum(s0);
        if (has_h1) s1 = mtp_warp_sum(s1);

        float vr[8];
        mtp_kv_load_256<T>(kv.v, row_idx, lane, vr);

        {
            const float m_new = fmaxf(m0, s0);
            const float alpha = (l0 > 0.0f) ? expf(m0 - m_new) : 0.0f;
            const float p = expf(s0 - m_new);
            l0 = fmaf(l0, alpha, p);
            m0 = m_new;
#pragma unroll
            for (int k = 0; k < 8; ++k) o0[k] = fmaf(o0[k], alpha, p * vr[k]);
        }
        if (has_h1) {
            const float m_new = fmaxf(m1, s1);
            const float alpha = (l1 > 0.0f) ? expf(m1 - m_new) : 0.0f;
            const float p = expf(s1 - m_new);
            l1 = fmaf(l1, alpha, p);
            m1 = m_new;
#pragma unroll
            for (int k = 0; k < 8; ++k) o1[k] = fmaf(o1[k], alpha, p * vr[k]);
        }
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_alpha[8];
    __shared__ float sm_o[8][D];

    {
        if (lane == 0) {
            sm_m[warp] = m0;
            sm_l[warp] = l0;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) sm_o[warp][lane * 8 + k] = o0[k];
        __syncthreads();
        float* p_h0 = part + ((size_t) h0 * (size_t) n_splits + (size_t) split) * kPartStride;
        if (tid == 0) {
            float M = -INFINITY;
#pragma unroll
            for (int w = 0; w < 8; ++w)
                if (sm_l[w] > 0.0f) M = fmaxf(M, sm_m[w]);
            float L = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (sm_l[w] > 0.0f) {
                    const float a = expf(sm_m[w] - M);
                    sm_alpha[w] = a;
                    L += a * sm_l[w];
                } else {
                    sm_alpha[w] = 0.0f;
                }
            }
            p_h0[0] = M;
            p_h0[1] = L;
        }
        __syncthreads();
        float acc = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) acc = fmaf(sm_alpha[w], sm_o[w][tid], acc);
        p_h0[2 + tid] = acc;
    }

    if (has_h1) {
        __syncthreads();
        if (lane == 0) {
            sm_m[warp] = m1;
            sm_l[warp] = l1;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) sm_o[warp][lane * 8 + k] = o1[k];
        __syncthreads();
        float* p_h1 = part + ((size_t) h1 * (size_t) n_splits + (size_t) split) * kPartStride;
        if (tid == 0) {
            float M = -INFINITY;
#pragma unroll
            for (int w = 0; w < 8; ++w)
                if (sm_l[w] > 0.0f) M = fmaxf(M, sm_m[w]);
            float L = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (sm_l[w] > 0.0f) {
                    const float a = expf(sm_m[w] - M);
                    sm_alpha[w] = a;
                    L += a * sm_l[w];
                } else {
                    sm_alpha[w] = 0.0f;
                }
            }
            p_h1[0] = M;
            p_h1[1] = L;
        }
        __syncthreads();
        float acc = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) acc = fmaf(sm_alpha[w], sm_o[w][tid], acc);
        p_h1[2 + tid] = acc;
    }
}

// Global k_eq_v Cross-Attention: reads target's `kv_full` (V-only, hd=512) for keys `[0 .. min(pos-1, cap-1)]`,
// deriving `K[t] = rope(V[t] * k_norm_full, t)` in registers from one single coalesced read of V.
template <KvType T>
__global__ __launch_bounds__(256, 2) void k_mtp_flash_global_keqv(
    const G4KvLayer kv, const float* __restrict__ q, const float* __restrict__ k_norm,
    const float2* __restrict__ rope_lo, const float2* __restrict__ rope_hi, int n_pairs,
    float base_full, const float* __restrict__ rope_freqs, int n_freqs,
    float* __restrict__ part, int n_head, int n_splits, const int32_t* __restrict__ d_io) {
    constexpr int D = 512;
    constexpr size_t kPartStride = (size_t) (D + 2);

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int gqa = n_head / kv.n_kv;
    const int groups_per_kv = (gqa + 1) >> 1;
    const int kvh = (int) blockIdx.x / groups_per_kv;
    const int grp = (int) blockIdx.x % groups_per_kv;
    const int h0 = kvh * gqa + grp * 2;
    const int h1 = h0 + 1;
    const bool has_h1 = (grp * 2 + 1) < gqa;
    const int split = (int) blockIdx.y;

    int seen = d_io[1];  // pos - 1
    if (seen >= kv.cap) seen = kv.cap - 1;
    const int n = (seen >= 0) ? (seen + 1) : 0;
    const int j_beg = (int) (((int64_t) n * split) / n_splits);
    const int j_end = (int) (((int64_t) n * (split + 1)) / n_splits);

    if (j_beg >= j_end) {
        if (tid == 0) {
            float* p_h0 = part + ((size_t) h0 * (size_t) n_splits + (size_t) split) * kPartStride;
            p_h0[0] = -INFINITY;
            p_h0[1] = 0.0f;
            if (has_h1) {
                float* p_h1 = part + ((size_t) h1 * (size_t) n_splits + (size_t) split) * kPartStride;
                p_h1[0] = -INFINITY;
                p_h1[1] = 0.0f;
            }
        }
        return;
    }

    __shared__ union {
        struct {
            float q_lo[2][256];
            float q_hi[2][256];
            float kn_lo[256];
            float kn_hi[256];
        } prep;
        struct {
            float m[8];
            float l[8];
            float o[8][D];
        } merge;
    } smem;
    __shared__ float sm_alpha[8];

    {
        const int dst = (tid & 7) * 32 + (tid >> 3);
        const float kn0 = k_norm[tid];
        const float kn1 = k_norm[tid + 256];
        const float q0_a = q[(size_t) h0 * D + (size_t) tid];
        const float q0_b = q[(size_t) h0 * D + (size_t) (tid + 256)];
        const float q1_a = has_h1 ? q[(size_t) h1 * D + (size_t) tid] : 0.0f;
        const float q1_b = has_h1 ? q[(size_t) h1 * D + (size_t) (tid + 256)] : 0.0f;
        if (tid < n_pairs) {
            smem.prep.kn_lo[dst] = kn0;
            smem.prep.kn_hi[dst] = kn1;
            smem.prep.q_lo[0][dst] = q0_a;
            smem.prep.q_hi[0][dst] = q0_b;
            if (has_h1) {
                smem.prep.q_lo[1][dst] = q1_a;
                smem.prep.q_hi[1][dst] = q1_b;
            }
        } else {
            smem.prep.q_lo[0][dst] = q0_a * kn0;
            smem.prep.q_hi[0][dst] = q0_b * kn1;
            if (has_h1) {
                smem.prep.q_lo[1][dst] = q1_a * kn0;
                smem.prep.q_hi[1][dst] = q1_b * kn1;
            }
        }
    }
    __syncthreads();

    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;
    float o0_lo[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float o0_hi[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float o1_lo[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float o1_hi[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const bool use_tab = (rope_lo != nullptr);
    const float theta_scale = use_tab ? 0.0f : powf(base_full, -2.0f / (float) D);
    const bool all_turn = (lane * 8 + 7) < n_pairs;
    const bool part_turn = !all_turn && (lane * 8 < n_pairs);
    const void* v_base = kv.v ? kv.v : kv.k;
    const size_t head_base = (size_t) kvh * (size_t) kv.cap;

    for (int j = j_beg + warp; j < j_end; j += 8) {
        const int cell = kv.ring ? (j % kv.cap) : j;
        const size_t row_idx = head_base + (size_t) cell;

        float vlo[8], vhi[8];
        mtp_kv_load_512_halves<T>(v_base, row_idx, lane, vlo, vhi);

        float s0 = 0.0f, s1 = 0.0f;
        if (all_turn) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int d = lane * 8 + k;
                float cs, sn;
                if (use_tab) {
                    mtp_rope_cs(rope_lo, rope_hi, n_pairs, j, d, cs, sn);
                } else {
                    const float ff = (rope_freqs && d < n_freqs) ? rope_freqs[d] : 1.0f;
                    const float theta = (float) j * powf(theta_scale, (float) d) / ff;
                    sincosf(theta, &sn, &cs);
                }
                const int idx = k * 32 + lane;
                const float a = vlo[k] * smem.prep.kn_lo[idx];
                const float b = vhi[k] * smem.prep.kn_hi[idx];
                const float ka = fmaf(a, cs, -b * sn);
                const float kb = fmaf(a, sn,  b * cs);
                s0 = fmaf(smem.prep.q_lo[0][idx], ka, s0);
                s0 = fmaf(smem.prep.q_hi[0][idx], kb, s0);
                if (has_h1) {
                    s1 = fmaf(smem.prep.q_lo[1][idx], ka, s1);
                    s1 = fmaf(smem.prep.q_hi[1][idx], kb, s1);
                }
            }
        } else if (part_turn) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int d = lane * 8 + k;
                const int idx = k * 32 + lane;
                if (d < n_pairs) {
                    float cs, sn;
                    if (use_tab) {
                        mtp_rope_cs(rope_lo, rope_hi, n_pairs, j, d, cs, sn);
                    } else {
                        const float ff = (rope_freqs && d < n_freqs) ? rope_freqs[d] : 1.0f;
                        const float theta = (float) j * powf(theta_scale, (float) d) / ff;
                        sincosf(theta, &sn, &cs);
                    }
                    const float a = vlo[k] * smem.prep.kn_lo[idx];
                    const float b = vhi[k] * smem.prep.kn_hi[idx];
                    const float ka = fmaf(a, cs, -b * sn);
                    const float kb = fmaf(a, sn,  b * cs);
                    s0 = fmaf(smem.prep.q_lo[0][idx], ka, s0);
                    s0 = fmaf(smem.prep.q_hi[0][idx], kb, s0);
                    if (has_h1) {
                        s1 = fmaf(smem.prep.q_lo[1][idx], ka, s1);
                        s1 = fmaf(smem.prep.q_hi[1][idx], kb, s1);
                    }
                } else {
                    s0 = fmaf(smem.prep.q_lo[0][idx], vlo[k], s0);
                    s0 = fmaf(smem.prep.q_hi[0][idx], vhi[k], s0);
                    if (has_h1) {
                        s1 = fmaf(smem.prep.q_lo[1][idx], vlo[k], s1);
                        s1 = fmaf(smem.prep.q_hi[1][idx], vhi[k], s1);
                    }
                }
            }
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int idx = k * 32 + lane;
                s0 = fmaf(smem.prep.q_lo[0][idx], vlo[k], s0);
                s0 = fmaf(smem.prep.q_hi[0][idx], vhi[k], s0);
                if (has_h1) {
                    s1 = fmaf(smem.prep.q_lo[1][idx], vlo[k], s1);
                    s1 = fmaf(smem.prep.q_hi[1][idx], vhi[k], s1);
                }
            }
        }

        s0 = mtp_warp_sum(s0);
        if (has_h1) s1 = mtp_warp_sum(s1);

        {
            const float m_new = fmaxf(m0, s0);
            const float alpha = (l0 > 0.0f) ? expf(m0 - m_new) : 0.0f;
            const float p = expf(s0 - m_new);
            l0 = fmaf(l0, alpha, p);
            m0 = m_new;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                o0_lo[k] = fmaf(o0_lo[k], alpha, p * vlo[k]);
                o0_hi[k] = fmaf(o0_hi[k], alpha, p * vhi[k]);
            }
        }
        if (has_h1) {
            const float m_new = fmaxf(m1, s1);
            const float alpha = (l1 > 0.0f) ? expf(m1 - m_new) : 0.0f;
            const float p = expf(s1 - m_new);
            l1 = fmaf(l1, alpha, p);
            m1 = m_new;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                o1_lo[k] = fmaf(o1_lo[k], alpha, p * vlo[k]);
                o1_hi[k] = fmaf(o1_hi[k], alpha, p * vhi[k]);
            }
        }
    }

    __syncthreads();

    {
        if (lane == 0) {
            smem.merge.m[warp] = m0;
            smem.merge.l[warp] = l0;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            smem.merge.o[warp][lane * 8 + k] = o0_lo[k];
            smem.merge.o[warp][256 + lane * 8 + k] = o0_hi[k];
        }
        __syncthreads();
        float* p_h0 = part + ((size_t) h0 * (size_t) n_splits + (size_t) split) * kPartStride;
        if (tid == 0) {
            float M = -INFINITY;
#pragma unroll
            for (int w = 0; w < 8; ++w)
                if (smem.merge.l[w] > 0.0f) M = fmaxf(M, smem.merge.m[w]);
            float L = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (smem.merge.l[w] > 0.0f) {
                    const float a = expf(smem.merge.m[w] - M);
                    sm_alpha[w] = a;
                    L += a * smem.merge.l[w];
                } else {
                    sm_alpha[w] = 0.0f;
                }
            }
            p_h0[0] = M;
            p_h0[1] = L;
        }
        __syncthreads();
        float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float a = sm_alpha[w];
            acc0 = fmaf(a, smem.merge.o[w][tid], acc0);
            acc1 = fmaf(a, smem.merge.o[w][256 + tid], acc1);
        }
        p_h0[2 + tid] = acc0;
        p_h0[2 + 256 + tid] = acc1;
    }

    if (has_h1) {
        __syncthreads();
        if (lane == 0) {
            smem.merge.m[warp] = m1;
            smem.merge.l[warp] = l1;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            smem.merge.o[warp][lane * 8 + k] = o1_lo[k];
            smem.merge.o[warp][256 + lane * 8 + k] = o1_hi[k];
        }
        __syncthreads();
        float* p_h1 = part + ((size_t) h1 * (size_t) n_splits + (size_t) split) * kPartStride;
        if (tid == 0) {
            float M = -INFINITY;
#pragma unroll
            for (int w = 0; w < 8; ++w)
                if (smem.merge.l[w] > 0.0f) M = fmaxf(M, smem.merge.m[w]);
            float L = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (smem.merge.l[w] > 0.0f) {
                    const float a = expf(smem.merge.m[w] - M);
                    sm_alpha[w] = a;
                    L += a * smem.merge.l[w];
                } else {
                    sm_alpha[w] = 0.0f;
                }
            }
            p_h1[0] = M;
            p_h1[1] = L;
        }
        __syncthreads();
        float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float a = sm_alpha[w];
            acc0 = fmaf(a, smem.merge.o[w][tid], acc0);
            acc1 = fmaf(a, smem.merge.o[w][256 + tid], acc1);
        }
        p_h1[2 + tid] = acc0;
        p_h1[2 + 256 + tid] = acc1;
    }
}

__global__ __launch_bounds__(256, 4) void k_mtp_flash_combine(const float* __restrict__ part,
                                                              float* __restrict__ out, int n_splits, int D) {
    __shared__ float sm_alpha[kMtpMaxSplits];
    __shared__ float sm_inv_L;

    const int h = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const size_t stride = (size_t) (D + 2);
    const float* part_h = part + (size_t) h * (size_t) n_splits * stride;

    if (tid == 0) {
        float M = -INFINITY;
        for (int s = 0; s < n_splits; ++s) {
            const float ls = part_h[(size_t) s * stride + 1];
            if (ls > 0.0f) M = fmaxf(M, part_h[(size_t) s * stride + 0]);
        }
        float L = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            const float ls = part_h[(size_t) s * stride + 1];
            if (ls > 0.0f) {
                const float a = expf(part_h[(size_t) s * stride + 0] - M);
                sm_alpha[s] = a;
                L += a * ls;
            } else {
                sm_alpha[s] = 0.0f;
            }
        }
        sm_inv_L = (L > 0.0f) ? (1.0f / L) : 0.0f;
    }
    __syncthreads();

    const float inv_L = sm_inv_L;
    for (int d = tid; d < D; d += 256) {
        float acc = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            const float a = sm_alpha[s];
            if (a != 0.0f) acc = fmaf(a, part_h[(size_t) s * stride + 2 + (size_t) d], acc);
        }
        out[(size_t) h * (size_t) D + (size_t) d] = acc * inv_L;
    }
}

void launch_mtp_flash_swa(const G4KvLayer& kv, const float* q, float* out, float* part, int n_head, int window,
                          const int32_t* d_io, cudaStream_t s) {
    const int gqa = n_head / kv.n_kv;
    const int groups_per_kv = (gqa + 1) >> 1;
    const dim3 grid((unsigned) (kv.n_kv * groups_per_kv), (unsigned) kMtpSwaSplits);
    switch (kv.type) {
    case KvType::F32:  k_mtp_flash_swa<KvType::F32><<<grid, 256, 0, s>>>(kv, q, part, n_head, window, kMtpSwaSplits, d_io); break;
    case KvType::F16:  k_mtp_flash_swa<KvType::F16><<<grid, 256, 0, s>>>(kv, q, part, n_head, window, kMtpSwaSplits, d_io); break;
    case KvType::Fp8:  k_mtp_flash_swa<KvType::Fp8><<<grid, 256, 0, s>>>(kv, q, part, n_head, window, kMtpSwaSplits, d_io); break;
    case KvType::Q8_0: k_mtp_flash_swa<KvType::Q8_0><<<grid, 256, 0, s>>>(kv, q, part, n_head, window, kMtpSwaSplits, d_io); break;
    }
    MTPCK(cudaGetLastError());
    k_mtp_flash_combine<<<(unsigned) n_head, 256, 0, s>>>(part, out, kMtpSwaSplits, 256);
    MTPCK(cudaGetLastError());
}

void launch_mtp_flash_global(const G4KvLayer& kv, const float* q, const float* k_norm,
                             const float2* rope_lo, const float2* rope_hi, int n_pairs,
                             float base_full, const float* rope_freqs, int n_freqs,
                             float* out, float* part, int n_head, int n_splits,
                             const int32_t* d_io, cudaStream_t s) {
    const int gqa = n_head / kv.n_kv;
    const int groups_per_kv = (gqa + 1) >> 1;
    const dim3 grid((unsigned) (kv.n_kv * groups_per_kv), (unsigned) n_splits);
    switch (kv.type) {
    case KvType::F32:
        k_mtp_flash_global_keqv<KvType::F32><<<grid, 256, 0, s>>>(
            kv, q, k_norm, rope_lo, rope_hi, n_pairs, base_full, rope_freqs, n_freqs, part, n_head, n_splits, d_io);
        break;
    case KvType::F16:
        k_mtp_flash_global_keqv<KvType::F16><<<grid, 256, 0, s>>>(
            kv, q, k_norm, rope_lo, rope_hi, n_pairs, base_full, rope_freqs, n_freqs, part, n_head, n_splits, d_io);
        break;
    case KvType::Fp8:
        k_mtp_flash_global_keqv<KvType::Fp8><<<grid, 256, 0, s>>>(
            kv, q, k_norm, rope_lo, rope_hi, n_pairs, base_full, rope_freqs, n_freqs, part, n_head, n_splits, d_io);
        break;
    case KvType::Q8_0:
        k_mtp_flash_global_keqv<KvType::Q8_0><<<grid, 256, 0, s>>>(
            kv, q, k_norm, rope_lo, rope_hi, n_pairs, base_full, rope_freqs, n_freqs, part, n_head, n_splits, d_io);
        break;
    }
    MTPCK(cudaGetLastError());
    k_mtp_flash_combine<<<(unsigned) n_head, 256, 0, s>>>(part, out, n_splits, 512);
    MTPCK(cudaGetLastError());
}

// ====================================================================================================================
// Kernel 6: Single-pass 2-stage online-softmax greedy argmax + exact softmax confidence `conf = P(argmax)`
// ====================================================================================================================

__device__ __forceinline__ void mtp_online_merge(float& m, float& l, int32_t& bi, float om, float ol, int32_t obi) {
    if (ol > 0.0f) {
        if (l == 0.0f) {
            m = om;
            l = ol;
            bi = obi;
        } else if (om > m) {
            l = fmaf(l, expf(m - om), ol);
            m = om;
            bi = obi;
        } else {
            l = fmaf(ol, expf(om - m), l);
            if (om == m && obi < bi) bi = obi;
        }
    }
}

__global__ __launch_bounds__(256) void k_mtp_argmax_conf_stage1(
    const float* __restrict__ logits, float cap, int n_vocab,
    float* __restrict__ blk_m, float* __restrict__ blk_l, int32_t* __restrict__ blk_i) {
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int stride = (int) gridDim.x * 256;
    const bool do_cap = cap > 0.0f;
    const float inv_cap = do_cap ? (1.0f / cap) : 0.0f;

    float m = -INFINITY;
    float l = 0.0f;
    int32_t bi = n_vocab;

    for (int i = (int) blockIdx.x * 256 + tid; i < n_vocab; i += stride) {
        float v = logits[i];
        if (do_cap) v = cap * tanhf(v * inv_cap);
        if (l == 0.0f) {
            m = v;
            l = 1.0f;
            bi = i;
        } else if (v > m) {
            l = fmaf(l, expf(m - v), 1.0f);
            m = v;
            bi = i;
        } else {
            l += expf(v - m);
            if (v == m && i < bi) bi = i;
        }
    }

#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m, o);
        const float ol = __shfl_xor_sync(0xffffffffu, l, o);
        const int32_t obi = __shfl_xor_sync(0xffffffffu, bi, o);
        mtp_online_merge(m, l, bi, om, ol, obi);
    }

    __shared__ float sh_m[8];
    __shared__ float sh_l[8];
    __shared__ int32_t sh_i[8];
    if (lane == 0) {
        sh_m[warp] = m;
        sh_l[warp] = l;
        sh_i[warp] = bi;
    }
    __syncthreads();

    if (warp == 0) {
        float rm = lane < 8 ? sh_m[lane] : -INFINITY;
        float rl = lane < 8 ? sh_l[lane] : 0.0f;
        int32_t ri = lane < 8 ? sh_i[lane] : n_vocab;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, rm, o);
            const float ol = __shfl_xor_sync(0xffffffffu, rl, o);
            const int32_t obi = __shfl_xor_sync(0xffffffffu, ri, o);
            mtp_online_merge(rm, rl, ri, om, ol, obi);
        }
        if (lane == 0) {
            blk_m[blockIdx.x] = rm;
            blk_l[blockIdx.x] = rl;
            blk_i[blockIdx.x] = ri;
        }
    }
}

__global__ __launch_bounds__(256) void k_mtp_argmax_conf_stage2(
    const float* __restrict__ blk_m, const float* __restrict__ blk_l, const int32_t* __restrict__ blk_i,
    const int32_t* __restrict__ draft_to_full, int32_t* __restrict__ out_tok, float* __restrict__ out_conf) {
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float m = blk_m[tid];
    float l = blk_l[tid];
    int32_t bi = blk_i[tid];

#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m, o);
        const float ol = __shfl_xor_sync(0xffffffffu, l, o);
        const int32_t obi = __shfl_xor_sync(0xffffffffu, bi, o);
        mtp_online_merge(m, l, bi, om, ol, obi);
    }

    __shared__ float sh_m[8];
    __shared__ float sh_l[8];
    __shared__ int32_t sh_i[8];
    if (lane == 0) {
        sh_m[warp] = m;
        sh_l[warp] = l;
        sh_i[warp] = bi;
    }
    __syncthreads();

    if (warp == 0) {
        float rm = lane < 8 ? sh_m[lane] : -INFINITY;
        float rl = lane < 8 ? sh_l[lane] : 0.0f;
        int32_t ri = lane < 8 ? sh_i[lane] : 0x7fffffff;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, rm, o);
            const float ol = __shfl_xor_sync(0xffffffffu, rl, o);
            const int32_t obi = __shfl_xor_sync(0xffffffffu, ri, o);
            mtp_online_merge(rm, rl, ri, om, ol, obi);
        }
        if (lane == 0) {
            *out_tok = draft_to_full ? draft_to_full[ri] : ri;
            *out_conf = (rl > 0.0f) ? (1.0f / rl) : 0.0f;
        }
    }
}

// ====================================================================================================================
// Graph cache key
// ====================================================================================================================

struct MtpGraphKey {
    int n_steps = 0;
    int full_splits = 0;
    const void* embd_d = nullptr;
    int embd_type = -1;
    const void* swa_k = nullptr;
    const void* swa_v = nullptr;
    int swa_cap = 0;
    int swa_type = 0;
    const void* full_v = nullptr;
    int full_cap = 0;
    int full_type = 0;
    const void* k_norm_full = nullptr;
    const void* rope_swa_lo = nullptr;
    const void* rope_swa_hi = nullptr;
    int rope_swa_pairs = 0;
    const void* rope_full_lo = nullptr;
    const void* rope_full_hi = nullptr;
    int rope_full_pairs = 0;

    bool operator<(const MtpGraphKey& o) const {
        return std::tie(n_steps, full_splits, embd_d, embd_type, swa_k, swa_v, swa_cap, swa_type,
                        full_v, full_cap, full_type, k_norm_full,
                        rope_swa_lo, rope_swa_hi, rope_swa_pairs,
                        rope_full_lo, rope_full_hi, rope_full_pairs) <
               std::tie(o.n_steps, o.full_splits, o.embd_d, o.embd_type, o.swa_k, o.swa_v, o.swa_cap, o.swa_type,
                        o.full_v, o.full_cap, o.full_type, o.k_norm_full,
                        o.rope_swa_lo, o.rope_swa_hi, o.rope_swa_pairs,
                        o.rope_full_lo, o.rope_full_hi, o.rope_full_pairs);
    }
};

struct MtpLayer {
    bool is_swa = true;
    int n_kv = 0;
    int hd = 0;
    W wq, wo, ffn_gate, ffn_up, ffn_down;
    const float* attn_norm = nullptr;
    const float* q_norm = nullptr;
    const float* post_attn_norm = nullptr;
    const float* ffn_norm = nullptr;
    const float* post_ffw_norm = nullptr;
    const float* layer_scale = nullptr;
};

}  // namespace

// ====================================================================================================================
// G4MtpDrafter::Impl
// ====================================================================================================================

struct G4MtpDrafter::Impl {
    bool loaded = false;
    int n_layers = 0;
    int DE = 0;         // drafter embedding_length (1024)
    int E = 0;          // target embedding_length_out (2816)
    int DFF = 0;        // feed_forward_length (8192)
    int n_head = 0;     // 16
    int V = 0;          // target full vocab (262144)
    int draft_V = 0;    // active drafter head rows (65536 subset or full V)
    int window = 1024;
    int hd_swa = 256;
    int hd_full = 512;
    int rot_swa = 256;
    int rot_full = 512;
    int full_turned_pairs = 64;
    float eps = kRmsEps;
    float base_swa = 1e4f;
    float base_full = 1e6f;
    float embed_scale = 1.0f;
    float self_softcap = 0.0f;  // 0 for gemma4-assistant (verified in llama.cpp & basalt)

    // Weights on GPU
    W pre_proj, post_proj, lm_head;
    const float* out_norm = nullptr;
    const float* rope_freqs = nullptr;
    int32_t* d_draft_to_full = nullptr;  // [draft_V] -> full target vocab id (null when draft_V == V)
    int n_rope_freqs = 0;
    std::vector<MtpLayer> layers;

    // Scratch buffers on GPU
    float* d_in = nullptr;         // [2 * E] = [embed(tok)*sqrt(E) | h_state]
    float* d_hs = nullptr;         // [DE]
    float* d_h = nullptr;          // [DE]
    float* d_q = nullptr;          // [max_qdim]
    float* d_att = nullptr;        // [max_qdim]
    float* d_tmp = nullptr;        // [DE]
    float* d_ff = nullptr;         // [DFF]
    float* d_ff_g = nullptr;       // [DFF] (only allocated if gate/up types ever differ)
    float* d_ff_u = nullptr;       // [DFF]
    float* d_mlp = nullptr;        // [DE]
    float* d_xn = nullptr;         // [DE]
    float* d_logits = nullptr;     // [V]
    float* d_attn_part = nullptr;  // [n_head * kMtpMaxSplits * (max_hd + 2)]
    float* d_red_m = nullptr;      // [kMtpRedBlocks]
    float* d_red_l = nullptr;      // [kMtpRedBlocks]
    int32_t* d_red_i = nullptr;    // [kMtpRedBlocks]
    int32_t* d_io = nullptr;       // [3 + kMtpMaxSteps]: [pos, seen, first_tok, draft_0, ..., draft_{k-1}]
    float* d_conf = nullptr;       // [kMtpMaxSteps]

    // Pinned host staging
    int32_t* h_io = nullptr;
    float* h_conf = nullptr;

    // Fallback stream/event used only when caller passes `stream == nullptr`
    cudaStream_t internal_stream = nullptr;
    cudaEvent_t sync_ev = nullptr;

    // Ownership & graph cache
    std::vector<void*> owned_dev;
    size_t vram_bytes = 0;
    size_t q4_saved_bytes = 0;
    bool q4_active = false;
    std::map<MtpGraphKey, cudaGraphExec_t> graphs;
    std::set<MtpGraphKey> warmed;

    void clear_graphs() {
        for (auto& kv : graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        graphs.clear();
        warmed.clear();
    }

    void reset() {
        clear_graphs();
        if (sync_ev) {
            cudaEventDestroy(sync_ev);
            sync_ev = nullptr;
        }
        if (internal_stream) {
            cudaStreamDestroy(internal_stream);
            internal_stream = nullptr;
        }
        if (h_io) {
            cudaFreeHost(h_io);
            h_io = nullptr;
        }
        if (h_conf) {
            cudaFreeHost(h_conf);
            h_conf = nullptr;
        }
        for (void* p : owned_dev) {
            if (p) cudaFree(p);
        }
        owned_dev.clear();
        layers.clear();
        d_in = d_hs = d_h = d_q = d_att = d_tmp = d_ff = d_ff_g = d_ff_u = d_mlp = d_xn = nullptr;
        d_logits = d_attn_part = d_red_m = d_red_l = d_conf = nullptr;
        d_red_i = d_io = d_draft_to_full = nullptr;
        out_norm = rope_freqs = nullptr;
        draft_V = 0;
        vram_bytes = 0;
        q4_saved_bytes = 0;
        q4_active = false;
        loaded = false;
    }

    ~Impl() { reset(); }

    void* dev_alloc(size_t bytes, std::string& err, bool zero = false) {
        void* p = nullptr;
        const size_t sz = std::max<size_t>(bytes, 16u);
        const cudaError_t e = cudaMalloc(&p, sz);
        if (e != cudaSuccess) {
            err = std::string("g4_mtp: cudaMalloc(") + std::to_string(sz) + ") failed: " + cudaGetErrorString(e);
            return nullptr;
        }
        if (zero) {
            const cudaError_t ez = cudaMemset(p, 0, sz);
            if (ez != cudaSuccess) {
                cudaFree(p);
                err = std::string("g4_mtp: cudaMemset failed: ") + cudaGetErrorString(ez);
                return nullptr;
            }
        }
        owned_dev.push_back(p);
        vram_bytes += sz;
        return p;
    }

    void run_chain(int n_steps, int full_splits,
                   const W& target_embd,
                   const G4KvLayer& kv_swa, const G4KvLayer& kv_full, const float* k_norm_full,
                   const float2* rope_swa_lo, const float2* rope_swa_hi, int rope_swa_pairs,
                   const float2* rope_full_lo, const float2* rope_full_hi, int rope_full_pairs,
                   cudaStream_t s) {
        const size_t smem_de = (size_t) DE * sizeof(float);
        const int eff_swa_pairs = rope_swa_lo ? rope_swa_pairs : (rot_swa >> 1);
        const int eff_full_pairs = rope_full_lo ? rope_full_pairs : full_turned_pairs;

        for (int j = 0; j < n_steps; ++j) {
            // 1. Target embedding lookup into d_in[0 .. E-1]; d_in[E .. 2*E-1] already holds tap (j=0) or post_proj (j>0)
            launch_mtp_embed(target_embd, d_io + 2 + j, embed_scale, d_in, s);

            // 2. Pre-projection: [embed(tok_j)*sqrt(E) | h_state] -> hs ([2*E -> DE])
            launch_mtp_gemv(pre_proj, d_in, d_hs, s);

            // 3. Layer 0 pre-attention norm (subsequent layers fuse attn_norm into previous layer's post-FFN kernel)
            k_mtp_rms<<<1, 256, 0, s>>>(d_hs, layers[0].attn_norm, d_h, DE, eps);
            MTPCK(cudaGetLastError());

            // 4. Drafter transformer layers (0..2 SWA, 3 Global k_eq_v)
            for (int l = 0; l < n_layers; ++l) {
                const MtpLayer& L = layers[(size_t) l];

                // Q projection ([DE -> n_head * hd])
                launch_mtp_gemv(L.wq, d_h, d_q, s);

                // Per-head Q RMSNorm + NEOX RoPE at anchor pos = d_io[0]
                if (L.is_swa) {
                    k_mtp_q_norm_rope<<<(unsigned) n_head, 256, 0, s>>>(
                        d_q, L.q_norm, L.hd, rot_swa, base_swa, nullptr, 0,
                        rope_swa_lo, rope_swa_hi, eff_swa_pairs, d_io, eps);
                } else {
                    k_mtp_q_norm_rope<<<(unsigned) n_head, 256, 0, s>>>(
                        d_q, L.q_norm, L.hd, rot_full, base_full, rope_freqs, n_rope_freqs,
                        rope_full_lo, rope_full_hi, eff_full_pairs, d_io, eps);
                }
                MTPCK(cudaGetLastError());

                // Cross-attention over target's shared KV cache (keys [0 .. pos-1], scale = 1.0)
                if (L.is_swa) {
                    launch_mtp_flash_swa(kv_swa, d_q, d_att, d_attn_part, n_head, window, d_io, s);
                } else {
                    launch_mtp_flash_global(kv_full, d_q, k_norm_full,
                                            rope_full_lo, rope_full_hi, eff_full_pairs,
                                            base_full, rope_freqs, n_rope_freqs,
                                            d_att, d_attn_part, n_head, full_splits, d_io, s);
                }

                // Attention output projection ([n_head * hd -> DE])
                launch_mtp_gemv(L.wo, d_att, d_tmp, s);

                // Fused post_attention_norm + residual + ffn_norm
                k_mtp_post_attn_and_pre_ffn<<<1, 256, smem_de, s>>>(
                    d_hs, d_tmp, L.post_attn_norm, L.ffn_norm, d_h, DE, eps);
                MTPCK(cudaGetLastError());

                // Fused gate + up GEMV + tanh-GeGLU ([DE -> DFF])
                launch_mtp_gate_up_geglu(L.ffn_gate, L.ffn_up, d_h, d_ff, d_ff_g, d_ff_u, s);

                // FFN down projection ([DFF -> DE])
                launch_mtp_gemv(L.ffn_down, d_ff, d_mlp, s);

                // Fused post_ffw_norm + residual + layer_output_scale + next layer attn_norm (or final output_norm)
                const float* next_nw = (l + 1 < n_layers) ? layers[(size_t) (l + 1)].attn_norm : out_norm;
                float* next_dst = (l + 1 < n_layers) ? d_h : d_xn;
                k_mtp_post_ffn_and_next_norm<<<1, 256, smem_de, s>>>(
                    d_hs, d_mlp, L.post_ffw_norm, L.layer_scale, next_nw, next_dst, DE, eps);
                MTPCK(cudaGetLastError());
            }

            // 5. Tied LM head: token_embd.weight @ d_xn -> d_logits ([DE -> draft_V])
            launch_mtp_gemv(lm_head, d_xn, d_logits, s);

            // 6. Single-pass 2-stage online-softmax greedy argmax + exact confidence `conf[j]`
            //    Note: NO final logit softcap applied (verified against llama.cpp gemma4-assistant.cpp & basalt draft_chain)
            k_mtp_argmax_conf_stage1<<<kMtpRedBlocks, 256, 0, s>>>(
                d_logits, self_softcap, draft_V, d_red_m, d_red_l, d_red_i);
            MTPCK(cudaGetLastError());
            k_mtp_argmax_conf_stage2<<<1, 256, 0, s>>>(
                d_red_m, d_red_l, d_red_i, d_draft_to_full, d_io + 3 + j, d_conf + j);
            MTPCK(cudaGetLastError());

            // 7. Post-projection for next step's h_state: d_in[E .. 2*E-1] = post_proj @ d_xn ([DE -> E])
            if (j + 1 < n_steps) {
                launch_mtp_gemv(post_proj, d_xn, d_in + E, s);
            }
        }
    }
};

// ====================================================================================================================
// G4MtpDrafter public methods
// ====================================================================================================================

G4MtpDrafter::G4MtpDrafter() : impl_(new Impl()) {}

G4MtpDrafter::~G4MtpDrafter() {
    delete impl_;
    impl_ = nullptr;
}

size_t G4MtpDrafter::vram_bytes() const { return impl_ ? impl_->vram_bytes : 0u; }

size_t G4MtpDrafter::q4_saved_bytes() const { return impl_ ? impl_->q4_saved_bytes : 0u; }

bool G4MtpDrafter::q4_active() const { return impl_ ? impl_->q4_active : false; }

int G4MtpDrafter::max_draft() const { return kMtpDefaultMaxDraft; }

bool G4MtpDrafter::load(const std::string& path, int target_N, int target_vocab, std::string& err,
                        G4MtpQ4Mode q4_mode) {
    impl_->reset();
    auto fail = [&](const std::string& msg) {
        impl_->reset();
        err = msg;
        return false;
    };

    std::unique_ptr<slender::GgufModel> file;
    try {
        file = std::make_unique<slender::GgufModel>(slender::GgufModel::open(path));
    } catch (const std::exception& e) {
        return fail(std::string("g4_mtp: open failed: ") + e.what());
    }

    const slender::GgufFile& meta = file->meta();
    const slender::MetaValue* arch = meta.get("general.architecture");
    if (!arch || arch->s != "gemma4-assistant") {
        return fail("g4_mtp: expected general.architecture == \"gemma4-assistant\", got \"" +
                    (arch ? arch->s : std::string("<missing>")) + "\"");
    }

    const std::string pfx = "gemma4-assistant.";
    auto num = [&](const char* k, double dflt) {
        const slender::MetaValue* v = meta.get(pfx + k);
        return (v && v->is_num()) ? v->num() : dflt;
    };
    auto arr = [&](const char* k, int n, std::vector<int>& out) -> bool {
        const slender::MetaValue* v = meta.get(pfx + k);
        if (!v) return false;
        out.assign((size_t) n, 0);
        if (v->type == slender::MetaType::ARRAY) {
            if ((int) v->items.size() < n) return false;
            for (int i = 0; i < n; ++i) out[(size_t) i] = (int) v->items[(size_t) i].u;
        } else {
            for (int i = 0; i < n; ++i) out[(size_t) i] = (int) v->u;
        }
        return true;
    };

    Impl& m = *impl_;
    m.n_layers = (int) num("block_count", 0);
    m.DE = (int) num("embedding_length", 0);
    m.E = (int) num("embedding_length_out", 0);
    m.DFF = (int) num("feed_forward_length", 0);
    m.n_head = (int) num("attention.head_count", 0);
    m.window = (int) num("attention.sliding_window", 1024);
    m.eps = (float) num("attention.layer_norm_rms_epsilon", kRmsEps);
    m.base_full = (float) num("rope.freq_base", 1e6);
    m.base_swa = (float) num("rope.freq_base_swa", 1e4);
    m.rot_full = (int) num("rope.dimension_count", 512);
    m.rot_swa = (int) num("rope.dimension_count_swa", 256);
    m.hd_full = (int) num("attention.key_length", m.rot_full);
    m.hd_swa = (int) num("attention.key_length_swa", m.rot_swa);
    m.self_softcap = (float) num("final_logit_softcapping", 0.0);

    if (m.n_layers <= 0 || m.DE <= 0 || m.E <= 0 || m.DFF <= 0 || m.n_head <= 0 || m.window <= 0) {
        return fail("g4_mtp: invalid or incomplete gemma4-assistant metadata");
    }
    if (m.E != target_N) {
        return fail("g4_mtp: embedding_length_out (" + std::to_string(m.E) + ") != target_N (" +
                    std::to_string(target_N) + ")");
    }
    if (m.DE % 32 != 0 || m.E % 32 != 0 || m.DFF % 32 != 0) {
        return fail("g4_mtp: DE/E/DFF must be multiples of 32");
    }

    std::vector<int> n_kv, pat;
    if (!arr("attention.head_count_kv", m.n_layers, n_kv) ||
        !arr("attention.sliding_window_pattern", m.n_layers, pat)) {
        return fail("g4_mtp: missing attention.head_count_kv or attention.sliding_window_pattern");
    }

    m.embed_scale = std::sqrt((float) m.E);
    m.V = target_vocab;
    m.draft_V = target_vocab;

    // Smart Gemma 4 draft vocabulary subset: Gemma 4's 262,144 vocab places special tokens + BPE merges by frequency
    // at [0 .. char_start) and single-character Unicode tokens (ASCII digits, punctuation, letters, CJK) by frequency
    // at [char_start .. char_start + ~19K) (char_start = 236,743).  Keeping [0..61440) U [char_start..char_start+4096)
    // = 65,536 rows covers ~96.3% of real English/code tokens while reclaiming 204 MiB VRAM and cutting MTP head BW 4x!
    int sub_n_lo = 0, sub_char_start = -1, sub_n_hi = 0;
    {
        const char* env_full = std::getenv("SLENDER_G4_MTP_FULL_VOCAB");
        const bool force_full = (env_full && env_full[0] == '1');
        int want_dv = 65536;
        if (const char* env_dv = std::getenv("SLENDER_G4_MTP_DRAFT_VOCAB"); env_dv && env_dv[0] != '\0') {
            want_dv = std::atoi(env_dv);
        }
        if (!force_full && want_dv >= 4096 && want_dv < m.V) {
            const int cs = find_gemma4_single_char_start(path, m.V);
            if (cs >= 100000 && cs < m.V) {
                const int nhi = (std::min)(4096, m.V - cs);
                const int nlo = want_dv - nhi;
                if (nlo > 256 && nlo < cs) {
                    sub_n_lo = nlo;
                    sub_char_start = cs;
                    sub_n_hi = nhi;
                    m.draft_V = want_dv;
                    std::vector<int32_t> h_map((size_t) m.draft_V);
                    for (int i = 0; i < sub_n_lo; ++i) h_map[(size_t) i] = i;
                    for (int i = 0; i < sub_n_hi; ++i) h_map[(size_t) (sub_n_lo + i)] = sub_char_start + i;
                    void* dm = m.dev_alloc(h_map.size() * sizeof(int32_t), err);
                    if (!dm) return fail(err);
                    const cudaError_t ec = cudaMemcpy(dm, h_map.data(), h_map.size() * sizeof(int32_t),
                                                      cudaMemcpyHostToDevice);
                    if (ec != cudaSuccess) {
                        return fail(std::string("g4_mtp: cudaMemcpy(draft_to_full) failed: ") + cudaGetErrorString(ec));
                    }
                    m.d_draft_to_full = static_cast<int32_t*>(dm);
                }
            }
        }
    }

    // Resolve Q4_0 MTP quantization mode (explicit --mtp-q4 > SLENDER_G4_MTP_Q4 > auto-ON on <= 16 GiB GPUs).
    G4MtpQ4Mode eff_q4 = q4_mode;
    bool q4_auto_triggered = false;
    if (eff_q4 == G4MtpQ4Mode::Auto) {
        if (const char* env_q4 = std::getenv("SLENDER_G4_MTP_Q4"); env_q4 && env_q4[0] != '\0') {
            if (std::strcmp(env_q4, "0") == 0 || std::strcmp(env_q4, "off") == 0 || std::strcmp(env_q4, "none") == 0) {
                eff_q4 = G4MtpQ4Mode::Off;
            } else if (std::strcmp(env_q4, "proj") == 0) {
                eff_q4 = G4MtpQ4Mode::Proj;
            } else if (std::strcmp(env_q4, "head") == 0) {
                eff_q4 = G4MtpQ4Mode::Head;
            } else {
                eff_q4 = G4MtpQ4Mode::All;
            }
        } else {
            const char* env_auto = std::getenv("SLENDER_MTP_Q4_AUTO");
            const bool auto_ok = !(env_auto && env_auto[0] == '0' && env_auto[1] == '\0');
            if (auto_ok) {
                size_t fr = 0, tot = 0;
                if (cudaMemGetInfo(&fr, &tot) == cudaSuccess && tot > 0 && tot <= (17ull << 30)) {
                    eff_q4 = G4MtpQ4Mode::All;
                    q4_auto_triggered = true;
                } else {
                    (void) cudaGetLastError();
                    eff_q4 = G4MtpQ4Mode::Off;
                }
            } else {
                eff_q4 = G4MtpQ4Mode::Off;
            }
        }
    }
    const bool want_q4_proj = (eff_q4 == G4MtpQ4Mode::All || eff_q4 == G4MtpQ4Mode::Proj);
    const bool want_q4_head = (eff_q4 == G4MtpQ4Mode::All || eff_q4 == G4MtpQ4Mode::Head);
    size_t q4_orig_bytes = 0;
    size_t q4_new_bytes = 0;
    int q4_tensors = 0;

    // Upload all tensors from GGUF to GPU VRAM
    std::map<std::string, W> t2d;
    std::map<std::string, const float*> t1d;
    std::map<std::string, uint64_t> t1d_len;
    std::vector<float> host_rope_freqs;

    for (size_t sh = 0; sh < file->size(); ++sh) {
        const slender::GgufFile& f = file->shard(sh);
        for (const slender::TensorInfo& ti : f.tensors()) {
            const uint64_t nb = slender::tensor_payload_bytes(ti);
            const uint8_t* src = f.tensor_data(ti);
            if (!src || nb == 0) {
                return fail("g4_mtp: empty tensor payload for " + ti.name);
            }
            if (ti.shape.size() == 1) {
                if (ti.type != gpu::T_F32) {
                    return fail("g4_mtp: 1-D tensor " + ti.name + " has unsupported type " + ti.type_name());
                }
                if (ti.name == "rope_freqs.weight" || ti.name.find(".rope_freqs.weight") != std::string::npos) {
                    host_rope_freqs.resize((size_t) ti.shape[0]);
                    std::memcpy(host_rope_freqs.data(), src, (size_t) nb);
                }
                void* d = m.dev_alloc((size_t) nb, err);
                if (!d) return fail(err);
                const cudaError_t ec = cudaMemcpy(d, src, (size_t) nb, cudaMemcpyHostToDevice);
                if (ec != cudaSuccess) {
                    return fail("g4_mtp: cudaMemcpy failed for " + ti.name + ": " + cudaGetErrorString(ec));
                }
                mtp_trim_pages(src, (size_t) nb);
                t1d[ti.name] = static_cast<const float*>(d);
                t1d_len[ti.name] = ti.shape[0];
            } else if (ti.shape.size() == 2) {
                const size_t rb = mtp_row_bytes((int) ti.type, (int64_t) ti.shape[0]);
                if (rb == 0) {
                    return fail("g4_mtp: unsupported 2-D tensor type/shape for " + ti.name + " (" + ti.type_name() + ")");
                }
                const int n_in = (int) ti.shape[0];
                const int n_out_full = (int) ti.shape[1];
                const bool is_head = (ti.name == "token_embd.weight" || ti.name == "output.weight");
                const size_t q4_rb = (n_in % 32 == 0) ? ((size_t) (n_in / 32) * 18u) : 0u;
                const bool do_q4 = (is_head ? want_q4_head : want_q4_proj) && q4_rb > 0u && rb > q4_rb &&
                                   can_dequant_host_for_q4((int) ti.type);
                if (is_head && m.d_draft_to_full != nullptr && n_out_full == m.V) {
                    const size_t orig_sub_bytes = (size_t) m.draft_V * rb;
                    if (do_q4) {
                        const size_t sub_bytes = (size_t) m.draft_V * q4_rb;
                        std::vector<uint8_t> q4_buf(sub_bytes);
                        requantize_rows_to_q4_0_host((int) ti.type, src, rb, q4_buf.data(), q4_rb, n_in, sub_n_lo);
                        requantize_rows_to_q4_0_host((int) ti.type, src + (size_t) sub_char_start * rb, rb,
                                                     q4_buf.data() + (size_t) sub_n_lo * q4_rb, q4_rb, n_in, sub_n_hi);
                        void* d = m.dev_alloc(sub_bytes, err);
                        if (!d) return fail(err);
                        const cudaError_t ec = cudaMemcpy(d, q4_buf.data(), sub_bytes, cudaMemcpyHostToDevice);
                        if (ec != cudaSuccess) {
                            return fail("g4_mtp: cudaMemcpy(q4 subset head) failed for " + ti.name + ": " +
                                        cudaGetErrorString(ec));
                        }
                        mtp_trim_pages(src, (size_t) nb);
                        q4_orig_bytes += orig_sub_bytes;
                        q4_new_bytes += sub_bytes;
                        ++q4_tensors;
                        std::fprintf(stderr,
                                     "g4_mtp: smart vocab head %d/%d Q4_0 ([0..%d) U [%d..%d), %.1f MiB vs %.1f MiB; "
                                     "SLENDER_G4_MTP_FULL_VOCAB=1 for full)\n",
                                     m.draft_V, m.V, sub_n_lo, sub_char_start, sub_char_start + sub_n_hi,
                                     (double) sub_bytes / 1048576.0, (double) orig_sub_bytes / 1048576.0);
                        W w;
                        w.d = static_cast<const uint8_t*>(d);
                        w.type = gpu::T_Q4_0;
                        w.n_in = n_in;
                        w.n_out = m.draft_V;
                        w.row_bytes = q4_rb;
                        w.expert_bytes = 0;
                        t2d[ti.name] = w;
                    } else {
                        void* d = m.dev_alloc(orig_sub_bytes, err);
                        if (!d) return fail(err);
                        const size_t lo_bytes = (size_t) sub_n_lo * rb;
                        const size_t hi_bytes = (size_t) sub_n_hi * rb;
                        cudaError_t ec = cudaMemcpy(d, src, lo_bytes, cudaMemcpyHostToDevice);
                        if (ec == cudaSuccess) {
                            ec = cudaMemcpy(static_cast<uint8_t*>(d) + lo_bytes,
                                            src + (size_t) sub_char_start * rb, hi_bytes, cudaMemcpyHostToDevice);
                        }
                        if (ec != cudaSuccess) {
                            return fail("g4_mtp: cudaMemcpy(subset head) failed for " + ti.name + ": " +
                                        cudaGetErrorString(ec));
                        }
                        mtp_trim_pages(src, (size_t) nb);
                        std::fprintf(stderr,
                                     "g4_mtp: smart vocab head %d/%d ([0..%d) U [%d..%d), %.1f MiB vs %.1f MiB; "
                                     "SLENDER_G4_MTP_FULL_VOCAB=1 for full)\n",
                                     m.draft_V, m.V, sub_n_lo, sub_char_start, sub_char_start + sub_n_hi,
                                     (double) orig_sub_bytes / 1048576.0, (double) nb / 1048576.0);
                        W w;
                        w.d = static_cast<const uint8_t*>(d);
                        w.type = (int) ti.type;
                        w.n_in = n_in;
                        w.n_out = m.draft_V;
                        w.row_bytes = rb;
                        w.expert_bytes = 0;
                        t2d[ti.name] = w;
                    }
                } else if (do_q4) {
                    const size_t q4_bytes = (size_t) n_out_full * q4_rb;
                    std::vector<uint8_t> q4_buf(q4_bytes);
                    requantize_rows_to_q4_0_host((int) ti.type, src, rb, q4_buf.data(), q4_rb, n_in, n_out_full);
                    void* d = m.dev_alloc(q4_bytes, err);
                    if (!d) return fail(err);
                    const cudaError_t ec = cudaMemcpy(d, q4_buf.data(), q4_bytes, cudaMemcpyHostToDevice);
                    if (ec != cudaSuccess) {
                        return fail("g4_mtp: cudaMemcpy(q4) failed for " + ti.name + ": " + cudaGetErrorString(ec));
                    }
                    mtp_trim_pages(src, (size_t) nb);
                    q4_orig_bytes += (size_t) nb;
                    q4_new_bytes += q4_bytes;
                    ++q4_tensors;
                    W w;
                    w.d = static_cast<const uint8_t*>(d);
                    w.type = gpu::T_Q4_0;
                    w.n_in = n_in;
                    w.n_out = n_out_full;
                    w.row_bytes = q4_rb;
                    w.expert_bytes = 0;
                    t2d[ti.name] = w;
                } else {
                    void* d = m.dev_alloc((size_t) nb, err);
                    if (!d) return fail(err);
                    const cudaError_t ec = cudaMemcpy(d, src, (size_t) nb, cudaMemcpyHostToDevice);
                    if (ec != cudaSuccess) {
                        return fail("g4_mtp: cudaMemcpy failed for " + ti.name + ": " + cudaGetErrorString(ec));
                    }
                    mtp_trim_pages(src, (size_t) nb);
                    W w;
                    w.d = static_cast<const uint8_t*>(d);
                    w.type = (int) ti.type;
                    w.n_in = n_in;
                    w.n_out = n_out_full;
                    w.row_bytes = rb;
                    w.expert_bytes = 0;
                    t2d[ti.name] = w;
                }
            }
        }
    }

    if (q4_tensors > 0) {
        m.q4_active = true;
        m.q4_saved_bytes = (q4_orig_bytes > q4_new_bytes) ? (q4_orig_bytes - q4_new_bytes) : 0u;
        const char* mode_name = (eff_q4 == G4MtpQ4Mode::Proj) ? "proj"
                              : (eff_q4 == G4MtpQ4Mode::Head) ? "head"
                              : (q4_auto_triggered ? "auto <=16GiB all" : "all");
        std::fprintf(stderr,
                     "g4_mtp: Q4_0 (%s): %d tensors quantized (%.1f MiB vs %.1f MiB, saved %.1f MiB VRAM; "
                     "SLENDER_G4_MTP_Q4=0 opts out)\n",
                     mode_name, q4_tensors, (double) q4_new_bytes / 1048576.0,
                     (double) q4_orig_bytes / 1048576.0, (double) m.q4_saved_bytes / 1048576.0);
    }

    // Release mmap now that all weights reside in VRAM
    file.reset();

    auto need2d = [&](const std::string& name, int expect_in, int expect_out, W& dst) -> bool {
        auto it = t2d.find(name);
        if (it == t2d.end()) {
            err = "g4_mtp: missing 2-D tensor " + name;
            return false;
        }
        if (it->second.n_in != expect_in || it->second.n_out != expect_out) {
            err = "g4_mtp: shape mismatch for " + name + ": got [" + std::to_string(it->second.n_in) + ", " +
                  std::to_string(it->second.n_out) + "], expected [" + std::to_string(expect_in) + ", " +
                  std::to_string(expect_out) + "]";
            return false;
        }
        dst = it->second;
        return true;
    };
    auto need1d = [&](const std::string& name, uint64_t expect_len, const float*& dst) -> bool {
        auto it = t1d.find(name);
        if (it == t1d.end()) {
            err = "g4_mtp: missing 1-D tensor " + name;
            return false;
        }
        if (t1d_len[name] != expect_len) {
            err = "g4_mtp: length mismatch for " + name + ": got " + std::to_string(t1d_len[name]) +
                  ", expected " + std::to_string(expect_len);
            return false;
        }
        dst = it->second;
        return true;
    };

    // Global tensors
    if (!need2d("nextn.pre_projection.weight", 2 * m.E, m.DE, m.pre_proj)) return fail(err);
    if (!need2d("nextn.post_projection.weight", m.DE, m.E, m.post_proj)) return fail(err);
    if (!need1d("output_norm.weight", (uint64_t) m.DE, m.out_norm)) return fail(err);

    // Tied LM head (`token_embd.weight`, or `output.weight` fallback if untied)
    if (t2d.count("token_embd.weight")) {
        if (!need2d("token_embd.weight", m.DE, m.draft_V, m.lm_head)) return fail(err);
    } else if (t2d.count("output.weight")) {
        if (!need2d("output.weight", m.DE, m.draft_V, m.lm_head)) return fail(err);
    } else {
        return fail("g4_mtp: missing token_embd.weight (or output.weight)");
    }

    // Optional rope_freqs.weight for fallback trig RoPE on global layers
    if (auto it = t1d.find("rope_freqs.weight"); it != t1d.end()) {
        m.rope_freqs = it->second;
        m.n_rope_freqs = (int) t1d_len["rope_freqs.weight"];
    }
    if (!host_rope_freqs.empty()) {
        int turned = 0;
        const int lim = std::min((int) host_rope_freqs.size(), m.rot_full / 2);
        for (int i = 0; i < lim; ++i) turned += (host_rope_freqs[(size_t) i] < 1e20f) ? 1 : 0;
        m.full_turned_pairs = turned;
    } else {
        m.full_turned_pairs = m.rot_full / 2;
    }

    // Per-layer tensors
    m.layers.resize((size_t) m.n_layers);
    int max_qdim = 0;
    int max_hd = 0;
    bool need_split_ff = false;

    for (int l = 0; l < m.n_layers; ++l) {
        MtpLayer& L = m.layers[(size_t) l];
        L.is_swa = pat[(size_t) l] != 0;
        L.n_kv = n_kv[(size_t) l];
        L.hd = L.is_swa ? m.hd_swa : m.hd_full;

        if (L.n_kv <= 0 || m.n_head % L.n_kv != 0) {
            return fail("g4_mtp: layer " + std::to_string(l) + " invalid n_head/n_kv");
        }
        if (L.is_swa && L.hd != 256) {
            return fail("g4_mtp: SWA layer " + std::to_string(l) + " expects hd=256, got " + std::to_string(L.hd));
        }
        if (!L.is_swa && L.hd != 512) {
            return fail("g4_mtp: global layer " + std::to_string(l) + " expects hd=512, got " + std::to_string(L.hd));
        }

        const int qdim = m.n_head * L.hd;
        max_qdim = std::max(max_qdim, qdim);
        max_hd = std::max(max_hd, L.hd);

        const std::string b = "blk." + std::to_string(l) + ".";
        if (!need1d(b + "attn_norm.weight", (uint64_t) m.DE, L.attn_norm)) return fail(err);
        if (!need2d(b + "attn_q.weight", m.DE, qdim, L.wq)) return fail(err);
        if (!need1d(b + "attn_q_norm.weight", (uint64_t) L.hd, L.q_norm)) return fail(err);
        if (!need2d(b + "attn_output.weight", qdim, m.DE, L.wo)) return fail(err);
        if (!need1d(b + "post_attention_norm.weight", (uint64_t) m.DE, L.post_attn_norm)) return fail(err);
        if (!need1d(b + "ffn_norm.weight", (uint64_t) m.DE, L.ffn_norm)) return fail(err);
        if (!need2d(b + "ffn_gate.weight", m.DE, m.DFF, L.ffn_gate)) return fail(err);
        if (!need2d(b + "ffn_up.weight", m.DE, m.DFF, L.ffn_up)) return fail(err);
        if (!need2d(b + "ffn_down.weight", m.DFF, m.DE, L.ffn_down)) return fail(err);
        if (!need1d(b + "post_ffw_norm.weight", (uint64_t) m.DE, L.post_ffw_norm)) return fail(err);
        if (!need1d(b + "layer_output_scale.weight", 1u, L.layer_scale)) return fail(err);

        if (L.ffn_gate.type != L.ffn_up.type) need_split_ff = true;
        if (!L.is_swa && !m.rope_freqs) {
            if (auto it = t1d.find(b + "rope_freqs.weight"); it != t1d.end()) {
                m.rope_freqs = it->second;
                m.n_rope_freqs = (int) t1d_len[b + "rope_freqs.weight"];
            }
        }
    }

    // Allocate device scratch buffers
    auto alloc_f32 = [&](size_t count, float*& ptr) -> bool {
        void* p = m.dev_alloc(count * sizeof(float), err, true);
        if (!p) return false;
        ptr = static_cast<float*>(p);
        return true;
    };
    auto alloc_i32 = [&](size_t count, int32_t*& ptr) -> bool {
        void* p = m.dev_alloc(count * sizeof(int32_t), err, true);
        if (!p) return false;
        ptr = static_cast<int32_t*>(p);
        return true;
    };

    const size_t part_floats = (size_t) m.n_head * (size_t) kMtpMaxSplits * (size_t) (max_hd + 2);
    if (!alloc_f32((size_t) (2 * m.E), m.d_in) ||
        !alloc_f32((size_t) m.DE, m.d_hs) ||
        !alloc_f32((size_t) m.DE, m.d_h) ||
        !alloc_f32((size_t) max_qdim, m.d_q) ||
        !alloc_f32((size_t) max_qdim, m.d_att) ||
        !alloc_f32((size_t) m.DE, m.d_tmp) ||
        !alloc_f32((size_t) m.DFF, m.d_ff) ||
        !alloc_f32((size_t) m.DE, m.d_mlp) ||
        !alloc_f32((size_t) m.DE, m.d_xn) ||
        !alloc_f32((size_t) m.draft_V, m.d_logits) ||
        !alloc_f32(part_floats, m.d_attn_part) ||
        !alloc_f32((size_t) kMtpRedBlocks, m.d_red_m) ||
        !alloc_f32((size_t) kMtpRedBlocks, m.d_red_l) ||
        !alloc_i32((size_t) kMtpRedBlocks, m.d_red_i) ||
        !alloc_i32((size_t) (3 + kMtpMaxSteps), m.d_io) ||
        !alloc_f32((size_t) kMtpMaxSteps, m.d_conf)) {
        return fail(err);
    }
    if (need_split_ff) {
        if (!alloc_f32((size_t) m.DFF, m.d_ff_g) || !alloc_f32((size_t) m.DFF, m.d_ff_u)) {
            return fail(err);
        }
    }

    // Pinned host staging for zero-overhead H2D/D2H transfers
    if (cudaError_t e = cudaMallocHost(&m.h_io, (size_t) (3 + kMtpMaxSteps) * sizeof(int32_t)); e != cudaSuccess) {
        return fail(std::string("g4_mtp: cudaMallocHost(h_io) failed: ") + cudaGetErrorString(e));
    }
    if (cudaError_t e = cudaMallocHost(&m.h_conf, (size_t) kMtpMaxSteps * sizeof(float)); e != cudaSuccess) {
        return fail(std::string("g4_mtp: cudaMallocHost(h_conf) failed: ") + cudaGetErrorString(e));
    }

    // Internal non-blocking stream + event for CUDA Graph capture when caller passes `stream == nullptr`
    if (cudaError_t e = cudaStreamCreateWithFlags(&m.internal_stream, cudaStreamNonBlocking); e != cudaSuccess) {
        return fail(std::string("g4_mtp: cudaStreamCreateWithFlags failed: ") + cudaGetErrorString(e));
    }
    if (cudaError_t e = cudaEventCreateWithFlags(&m.sync_ev, cudaEventDisableTiming); e != cudaSuccess) {
        return fail(std::string("g4_mtp: cudaEventCreateWithFlags failed: ") + cudaGetErrorString(e));
    }

    m.loaded = true;
    return true;
}

void G4MtpDrafter::draft(int first_tok, int pos, int n_steps,
                         const gpu::W& target_embd, const float* target_tap,
                         const G4KvLayer& kv_swa, const G4KvLayer& kv_full, const float* k_norm_full,
                         const float2* rope_swa_lo, const float2* rope_swa_hi, int rope_swa_pairs,
                         const float2* rope_full_lo, const float2* rope_full_hi, int rope_full_pairs,
                         float softcap, G4MtpDraftOut& out, void* stream) {
    // Verified against BOTH llama.cpp (`gemma4-assistant.cpp`) and basalt (`session.cpp:draft_chain`):
    // Gemma 4 Assistant does NOT apply the target model's final_logit_softcapping to drafter logits.
    (void) softcap;

    out.n_draft = 0;
    if (!impl_ || !impl_->loaded || n_steps <= 0 || !target_tap || !target_embd.d) return;

    Impl& m = *impl_;
    if (n_steps > kMtpMaxSteps) n_steps = kMtpMaxSteps;

    // Choose stream: if caller passed nullptr (legacy default stream 0), bridge into our internal non-blocking
    // stream via an event so CUDA Graph capture always works while preserving strict ordering with stream 0.
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (s == nullptr) {
        MTPCK(cudaEventRecord(m.sync_ev, nullptr));
        MTPCK(cudaStreamWaitEvent(m.internal_stream, m.sync_ev, 0));
        s = m.internal_stream;
    }

    // Stage dynamic scalars [pos, seen = pos - 1, first_tok] and copy target's tap hidden state into d_in[E .. 2*E-1]
    m.h_io[0] = (int32_t) pos;
    m.h_io[1] = (int32_t) (pos - 1);
    m.h_io[2] = (int32_t) first_tok;
    MTPCK(cudaMemcpyAsync(m.d_io, m.h_io, 3u * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    MTPCK(cudaMemcpyAsync(m.d_in + m.E, target_tap, (size_t) m.E * sizeof(float), cudaMemcpyDeviceToDevice, s));

    // Bucket global attention splits by context length so captured graphs reuse cleanly across positions
    const int full_splits = (pos <= 2048) ? 16 : ((pos <= 16384) ? 32 : 64);

    MtpGraphKey key;
    key.n_steps = n_steps;
    key.full_splits = full_splits;
    key.embd_d = target_embd.d;
    key.embd_type = target_embd.type;
    key.swa_k = kv_swa.k;
    key.swa_v = kv_swa.v;
    key.swa_cap = kv_swa.cap;
    key.swa_type = (int) kv_swa.type;
    key.full_v = kv_full.v ? kv_full.v : kv_full.k;
    key.full_cap = kv_full.cap;
    key.full_type = (int) kv_full.type;
    key.k_norm_full = k_norm_full;
    key.rope_swa_lo = rope_swa_lo;
    key.rope_swa_hi = rope_swa_hi;
    key.rope_swa_pairs = rope_swa_pairs;
    key.rope_full_lo = rope_full_lo;
    key.rope_full_hi = rope_full_hi;
    key.rope_full_pairs = rope_full_pairs;

    auto git = m.graphs.find(key);
    if (git != m.graphs.end()) {
        MTPCK(cudaGraphLaunch(git->second, s));
    } else if (m.warmed.insert(key).second) {
        // First call for this shape runs directly (warmup)
        m.run_chain(n_steps, full_splits, target_embd, kv_swa, kv_full, k_norm_full,
                    rope_swa_lo, rope_swa_hi, rope_swa_pairs,
                    rope_full_lo, rope_full_hi, rope_full_pairs, s);
    } else {
        if (m.graphs.size() >= kMtpMaxGraphs) m.clear_graphs();
        cudaGraph_t graph = nullptr;
        const cudaError_t cb = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
        if (cb == cudaSuccess) {
            m.run_chain(n_steps, full_splits, target_embd, kv_swa, kv_full, k_norm_full,
                        rope_swa_lo, rope_swa_hi, rope_swa_pairs,
                        rope_full_lo, rope_full_hi, rope_full_pairs, s);
            const cudaError_t ce = cudaStreamEndCapture(s, &graph);
            if (ce == cudaSuccess && graph != nullptr) {
                cudaGraphExec_t exec = nullptr;
#if CUDART_VERSION >= 12000
                const cudaError_t ci = cudaGraphInstantiate(&exec, graph, 0);
#else
                const cudaError_t ci = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
#endif
                cudaGraphDestroy(graph);
                if (ci == cudaSuccess && exec != nullptr) {
                    m.graphs.emplace(key, exec);
                    MTPCK(cudaGraphLaunch(exec, s));
                } else {
                    // Fallback to direct execution if instantiation fails
                    m.run_chain(n_steps, full_splits, target_embd, kv_swa, kv_full, k_norm_full,
                                rope_swa_lo, rope_swa_hi, rope_swa_pairs,
                                rope_full_lo, rope_full_hi, rope_full_pairs, s);
                }
            } else {
                if (graph) cudaGraphDestroy(graph);
                m.run_chain(n_steps, full_splits, target_embd, kv_swa, kv_full, k_norm_full,
                            rope_swa_lo, rope_swa_hi, rope_swa_pairs,
                            rope_full_lo, rope_full_hi, rope_full_pairs, s);
            }
        } else {
            m.run_chain(n_steps, full_splits, target_embd, kv_swa, kv_full, k_norm_full,
                        rope_swa_lo, rope_swa_hi, rope_swa_pairs,
                        rope_full_lo, rope_full_hi, rope_full_pairs, s);
        }
    }

    // Read back drafted tokens and softmax confidences synchronously
    MTPCK(cudaMemcpyAsync(m.h_io + 3, m.d_io + 3, (size_t) n_steps * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
    MTPCK(cudaMemcpyAsync(m.h_conf, m.d_conf, (size_t) n_steps * sizeof(float), cudaMemcpyDeviceToHost, s));
    MTPCK(cudaStreamSynchronize(s));

    for (int j = 0; j < n_steps; ++j) {
        out.tok[j] = m.h_io[3 + j];
        out.conf[j] = m.h_conf[j];
    }
    out.n_draft = n_steps;
}

void g4_mtp_quantize_q4_0(const float* src, uint8_t* dst, int n_in, int n_out) {
    if (!src || !dst || n_in <= 0 || (n_in % 32) != 0 || n_out <= 0) return;
    const size_t q4_rb = (size_t) (n_in / 32) * 18u;
    for (int r = 0; r < n_out; ++r) {
        quantize_row_q4_0_host(src + (size_t) r * (size_t) n_in, dst + (size_t) r * q4_rb, n_in);
    }
}

void g4_mtp_dequantize_q4_0(const uint8_t* src, float* dst, int n_in, int n_out) {
    if (!src || !dst || n_in <= 0 || (n_in % 32) != 0 || n_out <= 0) return;
    const size_t q4_rb = (size_t) (n_in / 32) * 18u;
    for (int r = 0; r < n_out; ++r) {
        dequantize_row_q4_0_host(src + (size_t) r * q4_rb, dst + (size_t) r * (size_t) n_in, n_in);
    }
}

void g4_mtp_gemv_q4_0(const uint8_t* w0, const uint8_t* w1, size_t row_bytes, const float* x,
                      float* y0, float* y1, int n_in, int n_out, bool pair, bool fuse_geglu, void* stream) {
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (pair) {
        if (fuse_geglu) {
            launch_mtp_gemv_impl<true, true>(gpu::T_Q4_0, w0, w1, row_bytes, x, y0, y1, n_in, n_out, s);
        } else {
            launch_mtp_gemv_impl<true, false>(gpu::T_Q4_0, w0, w1, row_bytes, x, y0, y1, n_in, n_out, s);
        }
    } else {
        launch_mtp_gemv_impl<false, false>(gpu::T_Q4_0, w0, nullptr, row_bytes, x, y0, nullptr, n_in, n_out, s);
    }
}

}  // namespace slender::models::gemma4
