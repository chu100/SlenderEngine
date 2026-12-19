// src/models/inkling2/ink2_wmma_hip.cu - Inkling 2's prompt kernels for gfx11 matrix cores (HIP builds only).
//
// The portable prompt path unpacks every routed expert from NVFP4 to BF16 in memory and then launches one hipBLAS
// product a expert.  Here one launch covers every expert of a layer and unpacks the weights on the way into the
// workgroup's shared memory.  The weights stay exact: an E2M1 value times a UE4M3 block scale fits FP16 without
// rounding.  The activations are FP16 (clamped to its range), and the products accumulate in FP32.

#include "ink2_wmma_hip.hpp"

#include <hip/hip_runtime.h>
#include <hip/hip_version.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "slender/kernels/gfx_arch.hpp"

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
#define INK2_GFX11 1
#else
#define INK2_GFX11 0
#endif

namespace slender::ink2wmma {
namespace {

typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef float f8 __attribute__((ext_vector_type(8)));

constexpr int BN = 256, BK = 64, LDK = BK + 8, NT = 256;

__device__ __forceinline__ void wave_sync() {
#if HIP_VERSION_MAJOR < 7
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
#else
    __syncwarp();
#endif
}

__device__ __forceinline__ h16 frag(const _Float16* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p), b = *reinterpret_cast<const uint4*>(p + 8);
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(h16, w);
}

/// UE4M3 block scale (with the engine's 0.5) as FP16 bits, exactly `ue4m3f` of ink2_kernels.cu
__device__ __forceinline__ uint16_t scale_f16(unsigned x) {
    if (x == 0u || x == 0x7Fu) return 0;
    const unsigned e = (x >> 3) & 0xFu, m = x & 7u;
    if (e == 0u) return __builtin_bit_cast(uint16_t, (_Float16) ((float) m * 0.0009765625f));
    return (uint16_t) (((x & 0x7Fu) << 7) + 0x1C00u);
}

/// four E2M1 codes (one nibble a byte, 0..15) -> four scaled FP16 values in two words.  The FP16 forms of
/// {0,1,2,3,4,6,8,12} have a zero low byte, so one byte permute is the whole table.
__device__ __forceinline__ void decode4(uint32_t nib, h2 s, uint32_t& d0, uint32_t& d1) {
    const uint32_t hi = __builtin_amdgcn_perm(0x4A484644u, 0x42403C00u, nib & 0x07070707u) | ((nib & 0x08080808u) << 4);
    const uint32_t a = __builtin_amdgcn_perm(hi, hi, 0x010C000Cu);
    const uint32_t b = __builtin_amdgcn_perm(hi, hi, 0x030C020Cu);
    d0 = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, a) * s);
    d1 = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, b) * s);
}

/// Y[row][n] = sum_k W_e[n][k] X[row][k].  grid.x = row tiles, grid.y = N / 256.  tile = {expert, first row, rows}.
template <int BM>
__global__ void __launch_bounds__(NT) moe_gemm_kernel(const int4* __restrict__ tiles, const _Float16* __restrict__ X,
                                                      const unsigned char* __restrict__ W, size_t stride,
                                                      float* __restrict__ Y, int N, int K) {
#if INK2_GFX11
    constexpr int TM = BM / 32;                 // 16-row fragments a wave
    constexpr int NA = BM * 8 / NT;             // 16-byte activation pieces a thread
    __shared__ __align__(16) _Float16 sA[BM][LDK];
    __shared__ __align__(16) _Float16 sB[BN][LDK];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 1, wn = wave >> 1;
    const int4 tile = tiles[blockIdx.x];
    const int m0 = tile.y, M = tile.z, n0 = blockIdx.y * BN;
    const unsigned char* we = W + (size_t) tile.x * stride;
    const size_t row_bytes = (size_t) (K / BK) * 36u;

    uint4 ra[NA];
    uint32_t rc0[4], rc1[4], rs[4];
    auto load = [&](int k0) {
#pragma unroll
        for (int i = 0; i < NA; ++i) {
            const int idx = tid + NT * i, r = idx >> 3, q = idx & 7;
            ra[i] = r < M ? *reinterpret_cast<const uint4*>(X + (size_t) (m0 + r) * K + k0 + 8 * q) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + NT * i, r = idx >> 2, s = idx & 3;
            const unsigned char* blk = we + (size_t) (n0 + r) * row_bytes + (size_t) (k0 / BK) * 36u;
            const uint32_t* codes = reinterpret_cast<const uint32_t*>(blk + 4 + s * 8);
            rc0[i] = codes[0];
            rc1[i] = codes[1];
            rs[i] = blk[s];
        }
    };
    auto store = [&]() {
#pragma unroll
        for (int i = 0; i < NA; ++i) {
            const int idx = tid + NT * i, r = idx >> 3, q = idx & 7;
            *reinterpret_cast<uint4*>(&sA[r][8 * q]) = ra[i];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + NT * i, r = idx >> 2, s = idx & 3;
            const uint16_t sc = scale_f16(rs[i]);
            const h2 sv = __builtin_bit_cast(h2, (uint32_t) sc | ((uint32_t) sc << 16));
            // values 0..7 are the low nibbles of the 8 code bytes, 8..15 the high nibbles
            uint32_t o[8];
            decode4(rc0[i] & 0x0F0F0F0Fu, sv, o[0], o[1]);
            decode4(rc1[i] & 0x0F0F0F0Fu, sv, o[2], o[3]);
            decode4((rc0[i] >> 4) & 0x0F0F0F0Fu, sv, o[4], o[5]);
            decode4((rc1[i] >> 4) & 0x0F0F0F0Fu, sv, o[6], o[7]);
            _Float16* dst = &sB[r][16 * s];
            *reinterpret_cast<uint4*>(dst) = make_uint4(o[0], o[1], o[2], o[3]);
            *reinterpret_cast<uint4*>(dst + 8) = make_uint4(o[4], o[5], o[6], o[7]);
        }
    };

    f8 acc[TM][4];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    load(0);
    store();
    __syncthreads();
    const int ar = (BM / 2) * wm + l16, br = 64 * wn + l16;
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = k0 + BK < K;
        if (more) load(k0 + BK);
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const h16 b0 = frag(&sB[br][ks]), b1 = frag(&sB[br + 16][ks]), b2 = frag(&sB[br + 32][ks]),
                      b3 = frag(&sB[br + 48][ks]);
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const h16 a = frag(&sA[ar + 16 * i][ks]);
                acc[i][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, acc[i][0]);
                acc[i][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, acc[i][1]);
                acc[i][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b2, acc[i][2]);
                acc[i][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b3, acc[i][3]);
            }
        }
        if (more) {
            __syncthreads();
            store();
            __syncthreads();
        }
    }
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + 64 * wn + 16 * j + l16;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = (BM / 2) * wm + 16 * i + 2 * e + hi;
                if (m < M) Y[(size_t) (m0 + m) * N + n] = acc[i][j][e];
            }
        }
#else
    (void) tiles; (void) X; (void) W; (void) stride; (void) Y; (void) N; (void) K; (void) LDK;
    __builtin_trap();
#endif
}

__device__ __forceinline__ _Float16 to_f16(float v) { return (_Float16) fminf(fmaxf(v, -65504.0f), 65504.0f); }

/// `dst[j] = x[job_tok[j]]`, FP16
__global__ void gather_kernel(const float* __restrict__ x, const int* __restrict__ job_tok, _Float16* __restrict__ dst,
                              int K) {
    const int j = blockIdx.y;
    const float* s = x + (size_t) job_tok[j] * K;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i * 4 < K) {
        const float4 v = *reinterpret_cast<const float4*>(s + 4 * i);
        const _Float16 out[4] = {to_f16(v.x), to_f16(v.y), to_f16(v.z), to_f16(v.w)};
        *reinterpret_cast<uint2*>(dst + (size_t) j * K + 4 * i) = *reinterpret_cast<const uint2*>(out);
    }
}

/// the exact Situ of `situ_bf16_kernel`, FP16 out
__global__ void situ_kernel(const float* __restrict__ y, const int* __restrict__ job_exp, const float* __restrict__ s_gu,
                            _Float16* __restrict__ h, int n_ff) {
    constexpr float kBeta = 4.0f, kLb = 25.0f;
    const int j = blockIdx.y;
    const float s = s_gu ? s_gu[job_exp[j]] : 1.0f;
    const float* g2 = y + (size_t) j * 2 * n_ff;
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o < n_ff) {
        const float gv = g2[o] * s, uv = g2[n_ff + o] * s;
        h[(size_t) j * n_ff + o] =
            to_f16(kBeta * tanhf(gv / kBeta) * (1.0f / (1.0f + expf(-gv))) * (kLb * tanhf(uv / kLb)));
    }
}

/// `out[t] = sum_r w[t][r] * s_dn[e] * y[slot(t, r)]`
__global__ void __launch_bounds__(256) combine_kernel(const float* __restrict__ y, const int4* __restrict__ by_tok,
                                                      const float* __restrict__ s_dn, float* __restrict__ out,
                                                      int n_embd, int top_k) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i * 4 >= n_embd) return;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int r = 0; r < top_k; ++r) {
        const int4 e = by_tok[(size_t) t * top_k + r];   // {slot, expert, weight bits, 0}
        const float a = __int_as_float(e.z) * (s_dn ? s_dn[e.y] : 1.0f);
        const float4 v = *reinterpret_cast<const float4*>(y + (size_t) e.x * n_embd + 4 * i);
        acc.x += a * v.x; acc.y += a * v.y; acc.z += a * v.z; acc.w += a * v.w;
    }
    *reinterpret_cast<float4*>(out + (size_t) t * n_embd + 4 * i) = acc;
}

// ---------------------------------------------------------------------------------------------------------------
// Prompt attention.  A block is one KV head and 32 queries: 6 waves = 3 query heads x 2 query tiles of 16, sharing
// 32 keys and values in shared memory.  Each wave runs the online softmax over its 16 queries; Q.K^T and P.V are
// FP16 matrix-core products with FP32 accumulators.  The sink starts the running max at 0 and the sum at 1.
// ---------------------------------------------------------------------------------------------------------------
constexpr int AH = 24, AKVH = 8, AHD = 128, ARL = 16, AEXT = 1024, AQ = 32, AKT = 32, AWAVES = 6;
constexpr int AKVROW_BYTES = AKVH * AHD / 32 * 34;

struct AttnArgs {
    const float *q, *r, *sink, *relbias;
    const unsigned char *kc, *vc, *kn, *vn;   // cache (ring or linear) and the chunk's staging
    float* out;
    int cap, pos0, rows, window;
};

__global__ void __launch_bounds__(AWAVES * 32) attention_kernel(const AttnArgs a) {
#if INK2_GFX11
    __shared__ __align__(16) _Float16 sK[AKT][AHD + 8];
    __shared__ __align__(16) _Float16 sV[AHD][AKT + 8];            // transposed: [dim][key]
    __shared__ __align__(16) _Float16 sQ[AWAVES][16][AHD + 8];
    __shared__ __align__(16) _Float16 sP[AWAVES][16][AKT + 8];
    __shared__ float sR[AWAVES][16][ARL];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int kvh = blockIdx.y, h = 3 * kvh + wave % 3, qt = wave / 3;
    const int q0 = blockIdx.x * AQ + 16 * qt;                      // this wave's first query column
    const int blk_q0 = blockIdx.x * AQ;
    const int blk_last = min(blk_q0 + AQ, a.rows) - 1;
    const int first_pos = a.pos0 + blk_q0, last_pos = a.pos0 + blk_last;
    const int k_lo = a.window > 0 ? max(first_pos - a.window + 1, 0) : 0;

    // this wave's queries and their relative-position vectors
    for (int i = lane; i < 16 * AHD; i += 32) {
        const int row = i / AHD, d = i % AHD, col = min(q0 + row, a.rows - 1);
        sQ[wave][row][d] = to_f16(a.q[((size_t) col * AH + h) * AHD + d]);
    }
    for (int i = lane; i < 16 * ARL; i += 32) {
        const int row = i / ARL, t = i % ARL, col = min(q0 + row, a.rows - 1);
        sR[wave][row][t] = a.r[((size_t) col * AH + h) * ARL + t];
    }
    __syncthreads();

    // per row of the 16x16 output tile this lane holds: query row 2*e + hi
    float m_run[8], l_run[8], sk[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int col = min(q0 + 2 * e + hi, a.rows - 1);
        m_run[e] = 0.0f;
        l_run[e] = 1.0f;
        sk[e] = a.sink[(size_t) col * AH + h];
    }
    f8 o[AHD / 16];
#pragma unroll
    for (int j = 0; j < AHD / 16; ++j) o[j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    const float inv_sqrt_d = 0.08838834764831845f;                 // 1 / sqrt(128)

    for (int k0 = k_lo; k0 <= last_pos; k0 += AKT) {
        // 32 keys and values of this KV head, Q8_0 -> FP16 (8 values an item)
        for (int it = tid; it < AKT * (AHD / 8); it += AWAVES * 32) {
            const int key = it / (AHD / 8), c8 = it % (AHD / 8);
            const int j = k0 + key;
            const int d0 = c8 * 8;
            const size_t blk = (size_t) (kvh * 4 + (c8 >> 2)) * 34;
            const bool live = j <= last_pos;
            const bool fresh = a.kn != nullptr && j >= a.pos0;
            const size_t at = live ? (fresh ? (size_t) (j - a.pos0) : (size_t) (j % a.cap)) * AKVROW_BYTES + blk : 0;
#pragma unroll
            for (int side = 0; side < 2; ++side) {
                const unsigned char* base = side == 0 ? (fresh ? a.kn : a.kc) : (fresh ? a.vn : a.vc);
                float scale = 0.0f;
                uint16_t w[4] = {0, 0, 0, 0};
                if (live) {
                    const unsigned char* p = base + at;
                    scale = (float) *reinterpret_cast<const _Float16*>(p);
                    const uint16_t* q2 = reinterpret_cast<const uint16_t*>(p + 2 + (c8 & 3) * 8);
#pragma unroll
                    for (int u = 0; u < 4; ++u) w[u] = q2[u];
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const _Float16 v0 = (_Float16) (scale * (float) (int8_t) (w[u] & 0xFFu));
                    const _Float16 v1 = (_Float16) (scale * (float) (int8_t) (w[u] >> 8));
                    if (side == 0) {
                        sK[key][d0 + 2 * u] = v0;
                        sK[key][d0 + 2 * u + 1] = v1;
                    } else {
                        sV[d0 + 2 * u][key] = v0;
                        sV[d0 + 2 * u + 1][key] = v1;
                    }
                }
            }
        }
        __syncthreads();

        // scores of the 16 queries against 32 keys, two 16-key tiles
        f8 s[AKT / 16];
#pragma unroll
        for (int t = 0; t < AKT / 16; ++t) s[t] = f8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 2
        for (int kk = 0; kk < AHD; kk += 16) {
            const h16 qa = frag(&sQ[wave][l16][kk]);
#pragma unroll
            for (int t = 0; t < AKT / 16; ++t) {
                const h16 kb = frag(&sK[16 * t + l16][kk]);
                s[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa, kb, s[t]);
            }
        }
        // scale, relative bias and sink; keys outside a query's range become -inf
        float m_new[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) m_new[e] = m_run[e];
#pragma unroll
        for (int t = 0; t < AKT / 16; ++t) {
            const int j = k0 + 16 * t + l16;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = 2 * e + hi, col = q0 + row;
                const int pos = a.pos0 + col;
                const int lo = a.window > 0 ? max(pos - a.window + 1, 0) : 0;
                float v = -1e30f;
                if (col < a.rows && j >= lo && j <= pos) {
                    const int dist = pos - j;
                    const float4* rb = reinterpret_cast<const float4*>(a.relbias + (size_t) min(dist, AEXT) * ARL);
                    const float4* rr = reinterpret_cast<const float4*>(&sR[wave][row][0]);
                    float bias = 0.0f;
#pragma unroll
                    for (int u = 0; u < ARL / 4; ++u) {
                        const float4 x = rb[u], y = rr[u];
                        bias += x.x * y.x + x.y * y.y + x.z * y.z + x.w * y.w;
                    }
                    v = s[t][e] * inv_sqrt_d + bias - sk[e];
                }
                s[t][e] = v;
                m_new[e] = fmaxf(m_new[e], v);
            }
        }
        // the 16 lanes of a half-wave hold the 16 keys of a tile for the same rows
#pragma unroll
        for (int e = 0; e < 8; ++e)
#pragma unroll
            for (int off = 8; off; off >>= 1) m_new[e] = fmaxf(m_new[e], __shfl_xor(m_new[e], off));
        float part[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int t = 0; t < AKT / 16; ++t)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float p = s[t][e] > -1e29f ? expf(s[t][e] - m_new[e]) : 0.0f;
                part[e] += p;
                sP[wave][2 * e + hi][16 * t + l16] = (_Float16) p;
            }
        float corr[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
#pragma unroll
            for (int off = 8; off; off >>= 1) part[e] += __shfl_xor(part[e], off);
            corr[e] = expf(m_run[e] - m_new[e]);
            l_run[e] = l_run[e] * corr[e] + part[e];
            m_run[e] = m_new[e];
        }
#pragma unroll
        for (int j = 0; j < AHD / 16; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) o[j][e] *= corr[e];
        wave_sync();
        // O += P.V
#pragma unroll
        for (int kt = 0; kt < AKT; kt += 16) {
            const h16 pa = frag(&sP[wave][l16][kt]);
#pragma unroll
            for (int j = 0; j < AHD / 16; ++j) {
                const h16 vb = frag(&sV[16 * j + l16][kt]);
                o[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, vb, o[j]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < AHD / 16; ++j) {
        const int d = 16 * j + l16;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int col = q0 + 2 * e + hi;
            if (col < a.rows) a.out[((size_t) col * AH + h) * AHD + d] = o[j][e] / l_run[e];
        }
    }
#else
    (void) a;
    __builtin_trap();
#endif
}

struct Scratch {
    int jobs = 0, n_embd = 0, n_ff = 0, top_k = 0;
    _Float16* xg = nullptr;       // [jobs][n_embd]
    float* gu = nullptr;          // [jobs][2 n_ff]
    _Float16* h = nullptr;        // [jobs][n_ff]
    float* dn = nullptr;          // [jobs][n_embd]
    int* job_tok = nullptr;
    int* job_exp = nullptr;
    int4* by_tok = nullptr;       // [ncols * top_k]
    int4* tiles = nullptr;
    int tiles_cap = 0;
    std::vector<int> h_job_tok, h_job_exp, h_fill;
    std::vector<int4> h_by_tok, h_big, h_small;
    bool failed = false;
} g;

void free_all() {
    for (void* p : {(void*) g.xg, (void*) g.gu, (void*) g.h, (void*) g.dn, (void*) g.job_tok, (void*) g.job_exp,
                    (void*) g.by_tok, (void*) g.tiles})
        if (p) (void) hipFree(p);
    g.xg = nullptr; g.gu = nullptr; g.h = nullptr; g.dn = nullptr;
    g.job_tok = nullptr; g.job_exp = nullptr; g.by_tok = nullptr; g.tiles = nullptr;
    g.jobs = 0;
}

bool reserve(int jobs, int n_embd, int n_ff, int top_k, int n_expert) {
    if (jobs <= g.jobs && n_embd == g.n_embd && n_ff == g.n_ff && top_k == g.top_k) return true;
    if (g.failed) return false;
    (void) hipDeviceSynchronize();
    free_all();
    const int tiles = jobs / 64 + n_expert + 1;
    bool ok = hipMalloc(&g.xg, (size_t) jobs * n_embd * 2) == hipSuccess &&
              hipMalloc(&g.gu, (size_t) jobs * 2 * n_ff * 4) == hipSuccess &&
              hipMalloc(&g.h, (size_t) jobs * n_ff * 2) == hipSuccess &&
              hipMalloc(&g.dn, (size_t) jobs * n_embd * 4) == hipSuccess &&
              hipMalloc(&g.job_tok, (size_t) jobs * 4) == hipSuccess &&
              hipMalloc(&g.job_exp, (size_t) jobs * 4) == hipSuccess &&
              hipMalloc(&g.by_tok, (size_t) jobs * sizeof(int4)) == hipSuccess &&
              hipMalloc(&g.tiles, (size_t) tiles * sizeof(int4)) == hipSuccess;
    if (!ok) {
        std::fprintf(stderr, "ink2gpu: no memory for the matrix-core expert scratch (%d jobs); keeping the BF16 path\n", jobs);
        free_all();
        g.failed = true;
        return false;
    }
    g.jobs = jobs; g.n_embd = n_embd; g.n_ff = n_ff; g.top_k = top_k; g.tiles_cap = tiles;
    return true;
}

}  // namespace

bool available() {
    static const bool on = [] {
        const char* off = std::getenv("SLENDER_INK2_NO_WMMA");
        if (off && off[0] == '1') return false;
        int dev = 0;
        hipDeviceProp_t prop{};
        return hipGetDevice(&dev) == hipSuccess && hipGetDeviceProperties(&prop, dev) == hipSuccess &&
               slender::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName);
    }();
    return on;
}

bool moe(const MoeLayer& m, void* stream) {
    if (!available() || m.n_embd % 256 || m.n_ff % 128 || m.top_k < 1 || m.ncols < 1) return false;
    const int jobs = m.ncols * m.top_k;
    // sized once for the widest chunk seen
    if (!reserve((std::max)(jobs, g.jobs), m.n_embd, m.n_ff, m.top_k, m.n_expert)) return false;
    const hipStream_t s = static_cast<hipStream_t>(stream);

    g.h_job_tok.assign(m.job_tok, m.job_tok + jobs);
    g.h_job_exp.resize((size_t) jobs);
    g.h_by_tok.resize((size_t) jobs);
    g.h_fill.assign((size_t) m.n_expert, 0);
    for (int t = 0; t < m.ncols; ++t)
        for (int r = 0; r < m.top_k; ++r) {
            const int e = m.ids[(size_t) r * m.ncols + t];
            const int slot = m.off[e] + g.h_fill[(size_t) e]++;
            int bits;
            std::memcpy(&bits, &m.wts[(size_t) r * m.ncols + t], 4);
            g.h_by_tok[(size_t) t * m.top_k + r] = make_int4(slot, e, bits, 0);
            g.h_job_exp[(size_t) slot] = e;
        }
    // an expert's rows in tiles of 128; a remainder of 64 or fewer takes the half-height kernel
    g.h_big.clear();
    g.h_small.clear();
    for (int e = 0; e < m.n_expert; ++e)
        for (int at = 0; at < m.count[e]; at += 128) {
            const int rows = (std::min)(128, m.count[e] - at);
            (rows > 64 ? g.h_big : g.h_small).push_back(make_int4(e, m.off[e] + at, rows, 0));
        }
    const int n_big = (int) g.h_big.size(), n_small = (int) g.h_small.size();
    if (n_big + n_small > g.tiles_cap) return false;
    g.h_big.insert(g.h_big.end(), g.h_small.begin(), g.h_small.end());

    auto up = [&](void* dst, const void* src, size_t bytes) {
        return hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, s) == hipSuccess;
    };
    bool ok = up(g.job_tok, g.h_job_tok.data(), (size_t) jobs * 4) && up(g.job_exp, g.h_job_exp.data(), (size_t) jobs * 4) &&
              up(g.by_tok, g.h_by_tok.data(), (size_t) jobs * sizeof(int4)) &&
              up(g.tiles, g.h_big.data(), g.h_big.size() * sizeof(int4));
    if (!ok) return false;

    gather_kernel<<<dim3((m.n_embd / 4 + 255) / 256, jobs), 256, 0, s>>>(m.x, g.job_tok, g.xg, m.n_embd);
    auto product = [&](const _Float16* X, const unsigned char* W, size_t stride, float* Y, int N, int K) {
        if (n_big) moe_gemm_kernel<128><<<dim3(n_big, N / BN), NT, 0, s>>>(g.tiles, X, W, stride, Y, N, K);
        if (n_small) moe_gemm_kernel<64><<<dim3(n_small, N / BN), NT, 0, s>>>(g.tiles + n_big, X, W, stride, Y, N, K);
    };
    product(g.xg, m.gu, m.gu_stride, g.gu, 2 * m.n_ff, m.n_embd);
    situ_kernel<<<dim3((m.n_ff + 255) / 256, jobs), 256, 0, s>>>(g.gu, g.job_exp, m.s_gu, g.h, m.n_ff);
    product(g.h, m.dn, m.dn_stride, g.dn, m.n_embd, m.n_ff);
    combine_kernel<<<dim3((m.n_embd / 4 + 255) / 256, m.ncols), 256, 0, s>>>(g.dn, g.by_tok, m.s_dn, m.out, m.n_embd,
                                                                              m.top_k);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        std::fprintf(stderr, "ink2gpu: matrix-core expert launch failed: %s\n", hipGetErrorString(err));
        std::exit(1);
    }
    // the host copies above must be consumed before the next layer rewrites them
    return hipStreamSynchronize(s) == hipSuccess;
}

void attention(const float* q, const float* r, const float* sink, const float* relbias, const void* k_cache,
               const void* v_cache, int cache_cap, const void* k_chunk, const void* v_chunk, int pos0, int rows,
               int window, float* out, void* stream) {
    const AttnArgs a{q, r, sink, relbias, (const unsigned char*) k_cache, (const unsigned char*) v_cache,
                     (const unsigned char*) k_chunk, (const unsigned char*) v_chunk, out, cache_cap, pos0, rows, window};
    attention_kernel<<<dim3((rows + AQ - 1) / AQ, AKVH), AWAVES * 32, 0, static_cast<hipStream_t>(stream)>>>(a);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        std::fprintf(stderr, "ink2gpu: matrix-core attention launch failed: %s\n", hipGetErrorString(err));
        std::exit(1);
    }
}

}  // namespace slender::ink2wmma
