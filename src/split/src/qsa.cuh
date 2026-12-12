// QSA: the attention layers' block selection (included by kernels.cu), as llama.cpp's qwen4exp graph builds it.
// Blocks of QSA_POOL positions in order; a block's key is the mean of its members' raw indexer keys, RMS-normed and
// rotated to its first member's position, kept in f16 (the cache type). A row at position p sees the complete
// blocks [0, (p + 1) / 4) and always attends its tail, the last (p + 1) % 4 positions; it scores the visible blocks
// with its indexer query (4 heads, each RMS-normed and rotated to p): sum over heads of relu(q_h . k) / sqrt(128),
// and keeps the QSA_TOP highest (the lower block on a tie). With QSA_TOP or fewer visible blocks every block is kept
// (dense, n_cells[t] = -1).
namespace {

constexpr int QSA_POOL = 4, QSA_TOP = QSA_TOP_K / QSA_POOL, QSA_DIM = QSA_KEY, QSA_ROT = NROT;
static_assert(QSA_DIM % 16 == 0 && QSA_ROT <= QSA_DIM && QSA_TOP_K % QSA_POOL == 0,
              "the score tiles take QSA_DIM in sixteens, the rotary must fit a key, and top_k must divide into whole pools");
constexpr int QSA_ROWS = QSA_HEADS * QSA_DIM + QSA_DIM;   // the projection's rows: q (QSA_HEADS heads), then k

constexpr int QSA_MAXSEL = QSA_TOP * QSA_POOL + QSA_POOL - 1;

__device__ __forceinline__ float bf16f(uint16_t h) { return __uint_as_float((unsigned) h << 16); }

// Vectorized 16-B uint4 indexer projection: y[t][r] = W_r . x[t] (bf16 weights, f32 activations, 1 warp/row).
template <int T>
__global__ void __launch_bounds__(256) k_idx_proj(const uint16_t* __restrict__ wq, const uint16_t* __restrict__ wk,
                                                 const float* __restrict__ x, float* __restrict__ y) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r = blockIdx.x * 8 + warp;
    if (r >= QSA_ROWS) return;
    const uint16_t* w = r < QSA_HEADS * QSA_DIM ? wq + (size_t) r * N : wk + (size_t) (r - QSA_HEADS * QSA_DIM) * N;
    float acc[T] = {};
    if constexpr (N % 256 == 0) {
#pragma unroll 4
        for (int c = lane * 8; c < N; c += 256) {
            const uint4 wv = *reinterpret_cast<const uint4*>(w + c);
            const float w0 = bf16f((uint16_t) (wv.x & 0xffffu)), w1 = bf16f((uint16_t) (wv.x >> 16));
            const float w2 = bf16f((uint16_t) (wv.y & 0xffffu)), w3 = bf16f((uint16_t) (wv.y >> 16));
            const float w4 = bf16f((uint16_t) (wv.z & 0xffffu)), w5 = bf16f((uint16_t) (wv.z >> 16));
            const float w6 = bf16f((uint16_t) (wv.w & 0xffffu)), w7 = bf16f((uint16_t) (wv.w >> 16));
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float4 x0 = *reinterpret_cast<const float4*>(x + (size_t) t * N + c);
                const float4 x1 = *reinterpret_cast<const float4*>(x + (size_t) t * N + c + 4);
                acc[t] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w, acc[t]))));
                acc[t] = fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, acc[t]))));
            }
        }
    } else {
#pragma unroll 4
        for (int c = lane * 2; c < N; c += 64) {
            const unsigned wv = *reinterpret_cast<const unsigned*>(w + c);
            const float w0 = bf16f((uint16_t) (wv & 0xffffu)), w1 = bf16f((uint16_t) (wv >> 16));
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float2 xv = *reinterpret_cast<const float2*>(x + (size_t) t * N + c);
                acc[t] = fmaf(w0, xv.x, fmaf(w1, xv.y, acc[t]));
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float v = wsum(acc[t]);
        if (lane == 0) y[(size_t) t * QSA_ROWS + r] = v;
    }
}

// x (QSA_DIM values, one per thread): RMS norm with w, then NEOX rotary on the first QSA_ROT dims at pos
__device__ __forceinline__ float idx_norm_rope(float v, const float* w, int pos, float eps, const Rope& base, float* sh, float* buf) {
    const int i = threadIdx.x;
    const float ms = block_sum(v * v, sh) / (float) QSA_DIM;
    const float y = v * rsqrtf(ms + eps) * w[i];
    buf[i] = y;
    __syncthreads();
    float out = y;
    if (i < QSA_ROT) {
        const int k = i % (QSA_ROT / 2);
        const float theta = (float) rope_pos(base, pos, k) * rope_unit_freq(base, k, QSA_ROT);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        sn *= base.mscale; cs *= base.mscale;
        const float x0 = buf[k], x1 = buf[k + QSA_ROT / 2];
        out = i < QSA_ROT / 2 ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
    }
    __syncthreads();
    return out;
}

// block (row t, part): part < 4: indexer query head `part` normed and rotated into q; part 4: the raw key into the ring
__global__ void __launch_bounds__(QSA_DIM) k_idx_prep(const float* __restrict__ y, const float* __restrict__ qn, __half* ring, int ring_rows,
                                                      float* __restrict__ q, const int* pos0p, float eps, Rope base) {
    const int t = blockIdx.x, part = blockIdx.y, i = threadIdx.x, p = *pos0p + t;
    __shared__ float sh[32];
    __shared__ float buf[QSA_DIM];
    const float* yt = y + (size_t) t * QSA_ROWS;
    if (part < QSA_HEADS) {
        q[(size_t) t * QSA_HEADS * QSA_DIM + part * QSA_DIM + i] =
            idx_norm_rope(yt[part * QSA_DIM + i], qn, p, eps, base, sh, buf);
    } else {
        ring[(size_t) (p % ring_rows) * QSA_DIM + i] = __float2half_rn(yt[QSA_HEADS * QSA_DIM + i]);
    }
}

// a row whose position completes a block pools it: the mean of the members' raw keys (f16), normed, rotated to the
// first member, stored f16
__global__ void __launch_bounds__(QSA_DIM) k_idx_pool(const __half* ring, int ring_rows, const float* __restrict__ kn, __half* pooled, KvPages g,
                                                      const int* pos0p, float eps, Rope base) {
    const int t = blockIdx.x, i = threadIdx.x, p = *pos0p + t;
    if ((p + 1) % QSA_POOL != 0) return;
    __shared__ float sh[32];
    __shared__ float buf[QSA_DIM];
    float v = 0.f;
#pragma unroll
    for (int m = 0; m < QSA_POOL; ++m) v += __half2float(ring[(size_t) ((p - (QSA_POOL - 1) + m) % ring_rows) * QSA_DIM + i]);
    v *= 1.0f / (float) QSA_POOL;
    const int j = (p + 1) / QSA_POOL - 1;
    pooled[kvp_block(g, j) + i] = __float2half_rn(idx_norm_rope(v, kn, p - (QSA_POOL - 1), eps, base, sh, buf));
}

// k_idx_prep and k_idx_pool in one launch
__global__ void __launch_bounds__(QSA_DIM) k_idx_prep_pool(const float* __restrict__ y, const float* __restrict__ qn,
                                                           const float* __restrict__ kn, __half* ring, int ring_rows, float* __restrict__ q,
                                                           __half* pooled, KvPages g, const int* pos0p, float eps, Rope base) {
    const int t = blockIdx.x, part = blockIdx.y, i = threadIdx.x, pos0 = *pos0p, p = pos0 + t;
    __shared__ float sh[32];
    __shared__ float buf[QSA_DIM];
    const float* yt = y + (size_t) t * QSA_ROWS;
    if (part < QSA_HEADS) {
        q[(size_t) t * QSA_HEADS * QSA_DIM + part * QSA_DIM + i] = idx_norm_rope(yt[part * QSA_DIM + i], qn, p, eps, base, sh, buf);
    } else if (part == QSA_HEADS) {
        ring[(size_t) (p % ring_rows) * QSA_DIM + i] = __float2half_rn(yt[QSA_HEADS * QSA_DIM + i]);
    } else {
        if ((p + 1) % QSA_POOL != 0) return;
        float v = 0.f;
#pragma unroll
        for (int m = 0; m < QSA_POOL; ++m) {
            const int pm = p - (QSA_POOL - 1) + m;
            v += __half2float(pm >= pos0 ? __float2half_rn(y[(size_t) (pm - pos0) * QSA_ROWS + QSA_HEADS * QSA_DIM + i])
                                         : ring[(size_t) (pm % ring_rows) * QSA_DIM + i]);
        }
        v *= 1.0f / (float) QSA_POOL;
        const int j = (p + 1) / QSA_POOL - 1;
        pooled[kvp_block(g, j) + i] = __float2half_rn(idx_norm_rope(v, kn, p - (QSA_POOL - 1), eps, base, sh, buf));
    }
}

// 1-scan SMEM indexer scoring with dynamic grid-stride support (supports capped gridDim.x in CUDA graphs!)
constexpr int QSA_SC_MAXG = 8;
constexpr int QSA_SC_QLD  = QSA_DIM + 2;
constexpr int QSA_SC_KT   = 32;
constexpr int QSA_SC_KT1  = 64;
constexpr int QSA_SC_K4   = QSA_DIM / 8;
static_assert(QSA_DIM == 128 && QSA_HEADS == 4 && QSA_SC_QLD % 2 == 0,
              "k_idx_score assumes QSA_DIM == 128, QSA_HEADS == 4, and even SMEM query stride");

struct QsaScoreMulti {
    float qs[QSA_SC_MAXG * QSA_HEADS][QSA_SC_QLD];
    unsigned ks[QSA_SC_KT][QSA_SC_K4 * 4];
};
struct QsaScoreSingle {
    float qs[QSA_HEADS][QSA_SC_QLD];
    unsigned ks[QSA_SC_KT1][QSA_SC_K4 * 4];
};
union QsaScoreSmem {
    QsaScoreMulti multi;
    QsaScoreSingle single;
};
static_assert(sizeof(QsaScoreSmem) + QSA_SC_MAXG * sizeof(int) <= 48 * 1024,
              "k_idx_score static SMEM must fit within 48 KB");

template <int NR>
__device__ __forceinline__ void qsa_dot_nr(const uint4* __restrict__ ks_row, int kid,
                                           const float qs[][QSA_SC_QLD], int slot, int h, int G, float d[4]) {
    const int qr0 = slot * QSA_HEADS + h;
    const int qr_last = (slot + 2 * (NR - 1) < G) ? (qr0 + 2 * (NR - 1) * QSA_HEADS) : h;
    const int swz = kid & 7;
#pragma unroll 4
    for (int c = 0; c < QSA_SC_K4; ++c) {
        const uint4 u = ks_row[c ^ swz];
        const __half2* h2 = reinterpret_cast<const __half2*>(&u);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 kv = __half22float2(h2[k]);
            const int dim = c * 8 + 2 * k;
#pragma unroll
            for (int i = 0; i < NR; ++i) {
                const int qr = (i < NR - 1) ? (qr0 + 2 * i * QSA_HEADS) : qr_last;
                const float2 qv = *reinterpret_cast<const float2*>(&qs[qr][dim]);
                d[i] = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, d[i]));
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_idx_score(const float* __restrict__ q, const __half* __restrict__ pooled, KvPages g,
                                                   float* __restrict__ scores, int max_pools, const int* pos0p, LaneRows lr) {
    const int T = (int) gridDim.y;
    const int t_blk = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;

    int g0 = 0, g1 = T;
    if (lr.pt) {
        const int* my_pt = lr.pt[t_blk];
        g0 = t_blk;
        while (g0 > 0 && lr.pt[g0 - 1] == my_pt) --g0;
        g1 = t_blk + 1;
        while (g1 < T && lr.pt[g1] == my_pt) ++g1;
    }
    const int chunk = (t_blk - g0) / QSA_SC_MAXG;
    const int c0 = g0 + chunk * QSA_SC_MAXG;
    const int c1 = min(g1, c0 + QSA_SC_MAXG);
    const int G = c1 - c0;
    const int rank = t_blk - c0;

    int nv_max = 0;
    if (!lr.pos) {
        const int nv_last = (*pos0p + c0 + G) / QSA_POOL;
        nv_max = nv_last > QSA_TOP ? nv_last : 0;
    } else {
        for (int r = 0; r < G; ++r) {
            const int nv = (*lr.pos[c0 + r] + 1) / QSA_POOL;
            if (nv > QSA_TOP && nv > nv_max) nv_max = nv;
        }
    }
    if (nv_max == 0 || (int) blockIdx.x * 256 >= nv_max) return;

    g = row_pages(g, lr, c0);

    __shared__ __align__(16) QsaScoreSmem smem;
    __shared__ int nv_s[QSA_SC_MAXG];

    const float w = rsqrtf((float) QSA_DIM);
    const int kc = tid & 15;
    const int k0 = tid >> 4;
    const int step_j = (int) gridDim.x * 256;

    if (G == 1) {
        const float4* q4 = reinterpret_cast<const float4*>(q + (size_t) c0 * QSA_HEADS * QSA_DIM);
        if (tid < QSA_HEADS * (QSA_DIM / 4)) {
            const int qr = tid / (QSA_DIM / 4);
            const int q4c = tid % (QSA_DIM / 4);
            const float4 v = q4[tid];
            float* dst = &smem.single.qs[qr][q4c * 4];
            dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
        }
        __syncthreads();

        const int kid = tid >> 2;
        const int h = tid & 3;
        const int swz = kid & 7;
        for (int base_j = (int) blockIdx.x * 256; base_j < nv_max; base_j += step_j) {
            for (int tile = 0; tile < 256 / QSA_SC_KT1; ++tile) {
                const int j_tile = base_j + tile * QSA_SC_KT1;
                if (j_tile >= nv_max) break;
#pragma unroll
                for (int kp = 0; kp < QSA_SC_KT1 / 16; ++kp) {
                    const int kl = k0 + kp * 16;
                    const int jk = j_tile + kl;
                    if (jk < nv_max) {
                        const uint4* kr = reinterpret_cast<const uint4*>(pooled + kvp_block(g, jk));
                        reinterpret_cast<uint4*>(smem.single.ks[kl])[kc ^ (kl & 7)] = kr[kc];
                    }
                }
                __syncthreads();

                const int j = j_tile + kid;
                float d = 0.f;
                if (j < nv_max) {
                    const uint4* ks_row = reinterpret_cast<const uint4*>(smem.single.ks[kid]);
                    const float* qp = smem.single.qs[h];
#pragma unroll 4
                    for (int c = 0; c < QSA_SC_K4; ++c) {
                        const uint4 u = ks_row[c ^ swz];
                        const __half2* h2 = reinterpret_cast<const __half2*>(&u);
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const float2 kv = __half22float2(h2[k]);
                            const int dim = c * 8 + 2 * k;
                            const float2 qv = *reinterpret_cast<const float2*>(qp + dim);
                            d = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, d));
                        }
                    }
                }
                const float d1 = __shfl_xor_sync(0xffffffffu, d, 1);
                const float d2 = __shfl_xor_sync(0xffffffffu, d, 2);
                const float d3 = __shfl_xor_sync(0xffffffffu, d, 3);
                if (h == 0 && j < nv_max) {
                    float s = 0.f;
                    s += fmaxf(d,  0.f) * w;
                    s += fmaxf(d1, 0.f) * w;
                    s += fmaxf(d2, 0.f) * w;
                    s += fmaxf(d3, 0.f) * w;
                    scores[(size_t) c0 * max_pools + j] = s;
                }
                __syncthreads();
            }
        }
        return;
    }

    const int tile_lo = (rank * (256 / QSA_SC_KT)) / G;
    const int tile_hi = ((rank + 1) * (256 / QSA_SC_KT)) / G;
    if ((int) blockIdx.x * 256 + tile_lo * QSA_SC_KT >= nv_max) return;

    if (tid < G) {
        const int nv = (row_pos(lr, pos0p, c0 + tid) + 1) / QSA_POOL;
        nv_s[tid] = nv > QSA_TOP ? nv : 0;
    }
    const int n_q4 = G * QSA_HEADS * (QSA_DIM / 4);
    const float4* q4 = reinterpret_cast<const float4*>(q + (size_t) c0 * QSA_HEADS * QSA_DIM);
    for (int idx = tid; idx < n_q4; idx += 256) {
        const int qr = idx / (QSA_DIM / 4);
        const int q4c = idx % (QSA_DIM / 4);
        const float4 v = q4[idx];
        float* dst = &smem.multi.qs[qr][q4c * 4];
        dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
    }
    __syncthreads();

    const int kid = tid >> 3;
    const int sub = tid & 7;
    const int h = sub & 3;
    const int slot = sub >> 2;
    const int n_iter = (G + 1) >> 1;

    for (int base_j = (int) blockIdx.x * 256; base_j + tile_lo * QSA_SC_KT < nv_max; base_j += step_j) {
        for (int tile = tile_lo; tile < tile_hi; ++tile) {
            const int j_tile = base_j + tile * QSA_SC_KT;
            if (j_tile >= nv_max) break;
#pragma unroll
            for (int kp = 0; kp < QSA_SC_KT / 16; ++kp) {
                const int kl = k0 + kp * 16;
                const int jk = j_tile + kl;
                if (jk < nv_max) {
                    const uint4* kr = reinterpret_cast<const uint4*>(pooled + kvp_block(g, jk));
                    reinterpret_cast<uint4*>(smem.multi.ks[kl])[kc ^ (kl & 7)] = kr[kc];
                }
            }
            __syncthreads();

            const int j = j_tile + kid;
            float d[4] = {0.f, 0.f, 0.f, 0.f};
            if (j < nv_max) {
                const uint4* ks_row = reinterpret_cast<const uint4*>(smem.multi.ks[kid]);
                switch (n_iter) {
                    case 1: qsa_dot_nr<1>(ks_row, kid, smem.multi.qs, slot, h, G, d); break;
                    case 2: qsa_dot_nr<2>(ks_row, kid, smem.multi.qs, slot, h, G, d); break;
                    case 3: qsa_dot_nr<3>(ks_row, kid, smem.multi.qs, slot, h, G, d); break;
                    default: qsa_dot_nr<4>(ks_row, kid, smem.multi.qs, slot, h, G, d); break;
                }
            }

#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (i < n_iter) {
                    const float di = d[i];
                    const float d1 = __shfl_xor_sync(0xffffffffu, di, 1);
                    const float d2 = __shfl_xor_sync(0xffffffffu, di, 2);
                    const float d3 = __shfl_xor_sync(0xffffffffu, di, 3);
                    const int r = slot + 2 * i;
                    if (h == 0 && r < G && j < nv_s[r]) {
                        float s = 0.f;
                        s += fmaxf(di, 0.f) * w;
                        s += fmaxf(d1, 0.f) * w;
                        s += fmaxf(d2, 0.f) * w;
                        s += fmaxf(d3, 0.f) * w;
                        scores[(size_t) (c0 + r) * max_pools + j] = s;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// Prompt-chunk WMMA scorer (retained for fallback / FNX_QSA_1PASS=0 A/B comparison)
constexpr int QSC_ROWS = 16, QSC_KEYS = 64, QSC_LD = QSA_DIM + 8, QSC_SLD = 16 + 4;
__global__ void __launch_bounds__(256) k_idx_score_tc(const float* __restrict__ q, const __half* __restrict__ pooled, KvPages g,
                                                      float* __restrict__ scores, int max_pools, const int* pos0p, int T) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    const int t0 = blockIdx.y * QSC_ROWS, j0 = blockIdx.x * QSC_KEYS, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int tl = min(T, t0 + QSC_ROWS) - 1;
    const int nv_max = (*pos0p + tl + 1) / QSA_POOL;
    if (nv_max <= QSA_TOP || j0 >= nv_max) return;
    __shared__ __align__(32) __half qh[QSC_ROWS * QSA_HEADS][QSC_LD];
    __shared__ __align__(32) __half ql[QSC_ROWS * QSA_HEADS][QSC_LD];
    __shared__ __align__(32) float st[8][16][QSC_SLD];
    for (int e = tid; e < QSC_ROWS * QSA_HEADS * QSA_DIM; e += 256) {
        const int r = e / QSA_DIM, d = e % QSA_DIM;
        const float x = t0 + r / QSA_HEADS < T ? q[(size_t) t0 * QSA_HEADS * QSA_DIM + e] : 0.f;
        const __half h = __float2half_rn(x);
        qh[r][d] = h;
        ql[r][d] = __float2half_rn(x - __half2float(h));
    }
    __syncthreads();
    const float w = rsqrtf((float) QSA_DIM);
    const int rt = warp / 2;
    for (int kk = 0; kk < 2; ++kk) {
        const int kt = (warp % 2) * 2 + kk, jt = j0 + kt * 16;
        if (jt >= nv_max) break;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fs;
        wmma::fill_fragment(fs, 0.f);
#pragma unroll
        for (int d0 = 0; d0 < QSA_DIM; d0 += 16) {
            wmma::load_matrix_sync(fb, pooled + kvp_block(g, jt) + d0, QSA_DIM);
            wmma::load_matrix_sync(fa, &qh[rt * 16][d0], QSC_LD);
            wmma::mma_sync(fs, fa, fb, fs);
            wmma::load_matrix_sync(fa, &ql[rt * 16][d0], QSC_LD);
            wmma::mma_sync(fs, fa, fb, fs);
        }
        wmma::store_matrix_sync(&st[warp][0][0], fs, QSC_SLD, wmma::mem_row_major);
        __syncwarp();
        for (int e = lane; e < 4 * 16; e += 32) {
            const int r = e / 16, c = e % 16, t = t0 + rt * 4 + r, j = jt + c;
            if (t >= T || j >= max_pools) continue;
            float s = 0.f;
#pragma unroll
            for (int h = 0; h < QSA_HEADS; ++h) s += fmaxf(st[warp][r * QSA_HEADS + h][c], 0.f) * w;
            scores[(size_t) t * max_pools + j] = s;
        }
        __syncwarp();
    }
#else
    (void) q; (void) pooled; (void) g; (void) scores; (void) max_pools; (void) pos0p; (void) T;
#endif
}

// ========================================================================================================
// Fast 1-Pass Radix-Partition Select (Pillar 09 rpart_select_fast) + 0-ULP 1-Pass QSA Prefill Select
// ========================================================================================================
#if FNX_HIP
constexpr int QSA_SEL_THREADS = 1024;
__global__ void __launch_bounds__(QSA_SEL_THREADS) k_idx_select(const float* __restrict__ scores, int* __restrict__ cells,
                                                                int* __restrict__ n_cells, int max_pools, const int* pos0p,
                                                                int card, int hshard, LaneRows lr) {
    const int t = blockIdx.x, tid = threadIdx.x, p = row_pos(lr, pos0p, t), nv = (p + 1) / QSA_POOL, n_tail = (p + 1) % QSA_POOL;
    if (nv <= QSA_TOP) {
        if (tid == 0) n_cells[t] = -1;
        return;
    }
    const unsigned* key = reinterpret_cast<const unsigned*>(scores + (size_t) t * max_pools);
    __shared__ unsigned hist[256];
    __shared__ unsigned prefix_s, want_s;
    unsigned prefix = 0, mask = 0, want = QSA_TOP;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = tid; b < 256; b += QSA_SEL_THREADS) hist[b] = 0;
        __syncthreads();
        for (int j0 = 0; j0 < nv; j0 += QSA_SEL_THREADS) {
            const int j = j0 + tid;
            const unsigned k = j < nv ? key[j] : 0u;
            const bool in = j < nv && (k & mask) == prefix;
            const unsigned bin = in ? (k >> shift) & 255u : 256u;
            const unsigned peers = (unsigned) __match_any_sync(0xffffffffull, bin);
            if (in && (tid & 31) == __ffs(peers) - 1) atomicAdd(&hist[bin], (unsigned) __popc(peers));
        }
        __syncthreads();
        if (tid < 32) {
            const int lane = tid, hi = 255 - 8 * lane;
            unsigned own = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) own += hist[hi - i];
            unsigned before = own;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned v = __shfl_up_sync(0xffffffffu, before, o);
                if (lane >= o) before += v;
            }
            before -= own;
            const unsigned hit = __ballot_sync(0xffffffffu, before + own >= want);
            const int first = hit ? __ffs(hit) - 1 : 31;
            if (lane == first) {
                unsigned acc = before;
                int b = hi - 7;
                for (int i = 0; i < 8; ++i) {
                    const int bb = hi - i;
                    if (bb == 0 || acc + hist[bb] >= want) { b = bb; break; }
                    acc += hist[bb];
                }
                prefix_s = prefix | ((unsigned) b << shift);
                want_s = want - acc;
            }
        }
        __syncthreads();
        prefix = prefix_s; want = want_s; mask |= 255u << shift;
        __syncthreads();
    }
    const unsigned thr = prefix;
    const int chunk = (nv + QSA_SEL_THREADS - 1) / QSA_SEL_THREADS, j0 = min(nv, tid * chunk), j1 = min(nv, j0 + chunk);
    int n_gt = 0, n_eq = 0;
    for (int j = j0; j < j1; ++j) {
        const unsigned k = key[j];
        n_gt += k > thr; n_eq += k == thr;
    }
    __shared__ int s_gt[QSA_SEL_THREADS], s_eq[QSA_SEL_THREADS];
    s_gt[tid] = n_gt; s_eq[tid] = n_eq;
    __syncthreads();
    for (int o = 1; o < QSA_SEL_THREADS; o <<= 1) {
        const int a = tid >= o ? s_gt[tid - o] : 0, e = tid >= o ? s_eq[tid - o] : 0;
        __syncthreads();
        s_gt[tid] += a; s_eq[tid] += e;
        __syncthreads();
    }
    const int eq_start = s_eq[tid] - n_eq;
    int own = 0;
    {
        int eq_before = eq_start;
        for (int j = j0; j < j1; ++j) {
            const unsigned k = key[j];
            bool take = k > thr;
            if (k == thr) take = eq_before++ < (int) want;
            own += take && (hshard || kv_card(j) == card);
        }
    }
    __syncthreads();
    s_gt[tid] = own;
    __syncthreads();
    for (int o = 1; o < QSA_SEL_THREADS; o <<= 1) {
        const int a = tid >= o ? s_gt[tid - o] : 0;
        __syncthreads();
        s_gt[tid] += a;
        __syncthreads();
    }
    int out = s_gt[tid] - own;
    int* row = cells + (size_t) t * QSA_MAXSEL;
    {
        int eq_before = eq_start;
        for (int j = j0; j < j1; ++j) {
            const unsigned k = key[j];
            bool take = k > thr;
            if (k == thr) take = eq_before++ < (int) want;
            if (take && (hshard || kv_card(j) == card)) {
                const int lblk = hshard ? j : kv_local_block(j);
#pragma unroll
                for (int m = 0; m < QSA_POOL; ++m) row[out * QSA_POOL + m] = lblk * QSA_POOL + m;
                ++out;
            }
        }
    }
    if (tid == QSA_SEL_THREADS - 1) {
        int n = out * QSA_POOL;
        const int jt = p / QSA_POOL;
        if (hshard || kv_card(jt) == card) {
            const int ljt = hshard ? jt : kv_local_block(jt);
            for (int m = 0; m < n_tail; ++m) row[n++] = ljt * QSA_POOL + (p - n_tail + 1 + m) % QSA_POOL;
        }
        n_cells[t] = n;
    }
}

#else  // !FNX_HIP: CUDA Pillar 09 1-Pass Radix-Partition Select + 0-ULP 1-Pass Prefill QSA Select!

constexpr int QSA_SEL_THREADS = 256;
constexpr int QRP_T = 256;
constexpr int QRP_ITEMS = 8;
constexpr int QRP_PART = QRP_T * QRP_ITEMS;    // 2048 blocks/partition
constexpr int QRP_KMAX = QSA_TOP + 1;          // 513
constexpr int QRP_CAND = 1024;
constexpr int QRP_WIN_WORDS = 512;
constexpr int QRP_WIN_BLOCKS = QRP_WIN_WORDS * 32;  // 16,384 blocks/window

__device__ __forceinline__ uint32_t qsa_order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
__device__ __forceinline__ uint64_t qsa_rpart_key(float s, int blk) {
    return ((uint64_t) qsa_order_key(s) << 32) | (uint32_t) (0xffffffffu - (uint32_t) blk);
}
__device__ __forceinline__ int qsa_rpart_id(uint64_t k) {
    return (int) (0xffffffffu - (uint32_t) k);
}
__device__ __forceinline__ uint32_t qsa_warp_or(uint32_t v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v |= __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ uint32_t qsa_warp_max_u32(uint32_t v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const uint32_t y = __shfl_xor_sync(0xffffffffu, v, o);
        if (y > v) v = y;
    }
    return v;
}

struct QsaRpartStorage {
    union {
        int hist[4][256];
        uint32_t diff[16];
        uint64_t ties[256];
    } temp;
    int scan_w[9];
    uint64_t prefix, anchor, mask;
    int shift, remaining, selected_count;
};

__device__ __forceinline__ int qsa_excl_scan(int v, int* wsum_a, int& total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) wsum_a[warp] = x;
    __syncthreads();
    if (warp == 0) {
        const int w = lane < 8 ? wsum_a[lane] : 0;
        int z = w;
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += y;
        }
        if (lane < 8) wsum_a[lane] = z - w;
        if (lane == 7) wsum_a[8] = z;
    }
    __syncthreads();
    const int r = wsum_a[warp] + x - v;
    total = wsum_a[8];
    __syncthreads();
    return r;
}

template <int Items, class Store>
__device__ void qsa_rpart_select_exact(const uint64_t (&keys)[Items], int count, int K, QsaRpartStorage& s, Store store) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (count <= K) {
        int kept = 0;
#pragma unroll
        for (int j = 0; j < Items; ++j) kept += (keys[j] != 0ull);
        int total_k = 0;
        int rank = qsa_excl_scan(kept, s.scan_w, total_k);
#pragma unroll
        for (int j = 0; j < Items; ++j)
            if (keys[j] != 0ull) store(rank++, keys[j]);
        return;
    }
    if (tid == 0) {
        uint64_t a = 0ull;
        for (int j = 0; j < Items && a == 0ull; ++j) a = keys[j];
        s.anchor = a;
    }
    __syncthreads();
    if (s.anchor == 0ull) {
        __syncthreads();
        uint64_t mine = 0ull;
#pragma unroll
        for (int j = 0; j < Items; ++j)
            if (mine == 0ull && keys[j] != 0ull) mine = keys[j];
        if (mine != 0ull) atomicMax((unsigned long long*) &s.anchor, (unsigned long long) mine);
        __syncthreads();
    }
    const uint64_t anchor = s.anchor;
    uint64_t diff = 0ull;
#pragma unroll
    for (int j = 0; j < Items; ++j)
        if (keys[j] != 0ull) diff |= (keys[j] ^ anchor);
    const uint32_t low = qsa_warp_or((uint32_t) diff);
    const uint32_t high = qsa_warp_or((uint32_t) (diff >> 32));
    __syncthreads();
    if (lane == 0) { s.temp.diff[warp] = low; s.temp.diff[8 + warp] = high; }
    __syncthreads();
    if (warp == 0) {
        const uint32_t lo = qsa_warp_or(lane < 8 ? s.temp.diff[lane] : 0u);
        const uint32_t hi = qsa_warp_or(lane < 8 ? s.temp.diff[8 + lane] : 0u);
        if (lane == 0) {
            const int bit = hi ? (63 - __clz(hi)) : (lo ? (31 - __clz(lo)) : 0);
            s.shift = (bit / 8) * 8;
            s.mask = s.shift >= 56 ? 0ull : (~uint64_t(0) << (s.shift + 8));
            s.prefix = anchor & s.mask;
            s.remaining = K;
            s.selected_count = -1;
        }
    }
    __syncthreads();
    for (int shift = s.shift; shift >= 0; shift -= 8) {
#pragma unroll
        for (int c = 0; c < 4; ++c) s.temp.hist[c][tid] = 0;
        __syncthreads();
        const uint64_t mask = s.mask, prefix = s.prefix;
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            const uint64_t key = keys[j];
            if (key != 0ull && (key & mask) == prefix)
                atomicAdd(&s.temp.hist[warp & 3][(int) ((key >> shift) & 255u)], 1);
        }
        __syncthreads();
        const int h = s.temp.hist[0][tid] + s.temp.hist[1][tid] + s.temp.hist[2][tid] + s.temp.hist[3][tid];
        __syncthreads();
        int total = 0;
        const int below = qsa_excl_scan(h, s.scan_w, total);
        const int above = total - below - h;
        const int rem = s.remaining;
        __syncthreads();
        if (above < rem && above + h >= rem) {
            s.prefix |= ((uint64_t) tid << shift);
            s.mask |= (uint64_t(255u) << shift);
            s.remaining = rem - above;
            s.selected_count = h;
        }
        __syncthreads();
        if (s.selected_count == s.remaining) break;
    }
    const uint64_t thr = s.prefix;
    int kept = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) kept += (keys[j] != 0ull && keys[j] >= thr);
    int total_k = 0;
    int rank = qsa_excl_scan(kept, s.scan_w, total_k);
#pragma unroll
    for (int j = 0; j < Items; ++j)
        if (keys[j] != 0ull && keys[j] >= thr) store(rank++, keys[j]);
}

template <int Items, class Store>
__device__ void qsa_rpart_select_fast(const uint64_t (&keys)[Items], int count, int K, QsaRpartStorage& s, Store store) {
    static_assert(Items <= 16, "bitmask fits 16 bits");
    if (count <= K) { qsa_rpart_select_exact(keys, count, K, s, store); return; }
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    uint32_t highest = 0u;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const uint32_t hi = (uint32_t) (keys[j] >> 32);
        if (keys[j] != 0ull && hi > highest) highest = hi;
    }
    highest = qsa_warp_max_u32(highest);
    if (lane == 0) s.temp.diff[warp] = highest;
    __syncthreads();
    if (warp == 0) {
        highest = qsa_warp_max_u32(lane < 8 ? s.temp.diff[lane] : 0u);
        if (lane == 0) s.anchor = highest > (4u << 23) ? (uint64_t) (highest - (4u << 23)) : 0ull;
    }
    __syncthreads();
    const uint32_t base = (uint32_t) s.anchor;
    auto bin_for = [&](uint64_t key) -> uint32_t {
        const uint32_t sc = (uint32_t) (key >> 32);
        const uint32_t d = (sc > base ? sc - base : 0u) >> 17;
        return d < 255u ? d : 255u;
    };
#pragma unroll
    for (int c = 0; c < 4; ++c) s.temp.hist[c][tid] = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Items; ++j)
        if (keys[j] != 0ull) atomicAdd(&s.temp.hist[warp & 3][(int) bin_for(keys[j])], 1);
    __syncthreads();
    const int n = s.temp.hist[0][tid] + s.temp.hist[1][tid] + s.temp.hist[2][tid] + s.temp.hist[3][tid];
    __syncthreads();
    int total = 0;
    const int below = qsa_excl_scan(n, s.scan_w, total);
    const int above = count - below - n;
    if (above < K && above + n >= K) {
        s.shift = tid; s.remaining = K - above; s.selected_count = n;
    }
    __syncthreads();
    const uint32_t cutoff = (uint32_t) s.shift;
    const int boundary = s.selected_count, keep = s.remaining;
    __syncthreads();
    if (boundary > 128 && keep != boundary) { qsa_rpart_select_exact(keys, count, K, s, store); return; }
    uint32_t in_mask = 0u, eq_mask = 0u;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (keys[j] == 0ull) continue;
        const uint32_t bin = bin_for(keys[j]);
        if (bin > cutoff || (keep == boundary && bin == cutoff)) in_mask |= (1u << j);
        else if (bin == cutoff) eq_mask |= (1u << j);
    }
    int total_packed = 0;
    const int rank = qsa_excl_scan((__popc(in_mask) << 16) + __popc(eq_mask), s.scan_w, total_packed);
    uint64_t* ties = s.temp.ties;
    int pos_i = rank >> 16, pos_t = rank & 65535;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (in_mask & (1u << j)) store(pos_i++, keys[j]);
        if (eq_mask & (1u << j)) ties[pos_t++] = keys[j];
    }
    if (keep == boundary) return;
    __syncthreads();
    if (tid < boundary) {
        const uint64_t key = ties[tid];
        int better = 0;
        for (int p = 0; p < boundary; ++p) better += (int) (ties[p] > key);
        if (better < keep) store(K - keep + better, key);
    }
}

__device__ __forceinline__ bool qsa_card_owns(int blk, int card, int hshard) {
    if (hshard == 1) return true;
    if (hshard == 2) return (blk & 1) == (card & 1);
    return kv_card(blk) == card;
}
__device__ __forceinline__ int qsa_card_local_blk(int blk, int hshard) {
    if (hshard == 1) return blk;
    if (hshard == 2) return blk >> 1;
    return kv_local_block(blk);
}

struct SmemQsaSel {
    QsaRpartStorage rp;
    uint64_t sel[QRP_KMAX];
    union {
        uint64_t cand[QRP_CAND];
        uint32_t bits[QRP_WIN_WORDS];
    } u;
    uint64_t wmin[8];
};

// 1-pass streaming radix-partition select for decode & fallback (0-ULP memcmp==0 with exact tie-breaking, supports hshard 0/1/2)
__global__ void __launch_bounds__(QSA_SEL_THREADS, 3) k_idx_select(const float* __restrict__ scores, int* __restrict__ cells,
                                                                   int* __restrict__ n_cells, int max_pools, const int* pos0p,
                                                                   int card, int hshard, LaneRows lr) {
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int p = row_pos(lr, pos0p, t), nv = (p + 1) / QSA_POOL, n_tail = (p + 1) % QSA_POOL;
    if (nv <= QSA_TOP) {
        if (tid == 0) n_cells[t] = -1;
        return;
    }
    __shared__ SmemQsaSel m;
    const float* sc = scores + (size_t) t * max_pools;

    auto min_sel = [&]() -> uint64_t {
        uint64_t mn = ~0ull;
        for (int i = tid; i < QSA_TOP; i += QRP_T) {
            const uint64_t v = m.sel[i];
            if (v < mn) mn = v;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const uint64_t y = __shfl_xor_sync(0xffffffffu, mn, o);
            if (y < mn) mn = y;
        }
        if (lane == 0) m.wmin[warp] = mn;
        __syncthreads();
        uint64_t gmn = ~0ull;
#pragma unroll
        for (int w = 0; w < 8; ++w) if (m.wmin[w] < gmn) gmn = m.wmin[w];
        __syncthreads();
        return gmn;
    };

    // Partition 0: [0, min(QRP_PART, nv))
    {
        const int p0 = nv < QRP_PART ? nv : QRP_PART;
        uint64_t keys[QRP_ITEMS];
#pragma unroll
        for (int j = 0; j < QRP_ITEMS; ++j) {
            const int i = j * QRP_T + tid;
            keys[j] = i < p0 ? qsa_rpart_key(__ldg(sc + i), i) : 0ull;
        }
        qsa_rpart_select_fast(keys, p0, QSA_TOP, m.rp, [&](int r, uint64_t k) { m.sel[r] = k; });
        __syncthreads();
    }

    if (nv > QRP_PART) {
        uint64_t kth_min = min_sel();
        int cand_cnt = 0;
        auto flush_cand = [&]() {
            if (cand_cnt == 0) return;
            const int total_m = QSA_TOP + cand_cnt;
            uint64_t mkeys[7];
#pragma unroll
            for (int j = 0; j < 7; ++j) {
                const int idx = j * QRP_T + tid;
                if (idx < QSA_TOP) mkeys[j] = m.sel[idx];
                else if (idx < total_m) mkeys[j] = m.u.cand[idx - QSA_TOP];
                else mkeys[j] = 0ull;
            }
            __syncthreads();
            qsa_rpart_select_fast(mkeys, total_m, QSA_TOP, m.rp, [&](int r, uint64_t k) { m.sel[r] = k; });
            __syncthreads();
            kth_min = min_sel();
            cand_cnt = 0;
        };
        for (int base_b = QRP_PART; base_b < nv; base_b += QRP_PART) {
            const int pcnt = (nv - base_b) < QRP_PART ? (nv - base_b) : QRP_PART;
            uint64_t keys[QRP_ITEMS];
            uint32_t surv_mask = 0u;
#pragma unroll
            for (int j = 0; j < QRP_ITEMS; ++j) {
                const int i = j * QRP_T + tid;
                if (i < pcnt) {
                    const uint64_t k = qsa_rpart_key(__ldg(sc + base_b + i), base_b + i);
                    keys[j] = k;
                    if (k > kth_min) surv_mask |= (1u << j);
                } else {
                    keys[j] = 0ull;
                }
            }
            int n_surv = 0;
            const int pos = qsa_excl_scan(__popc(surv_mask), m.rp.scan_w, n_surv);
            if (n_surv == 0) continue;
            if (n_surv <= QRP_CAND) {
                if (cand_cnt + n_surv > QRP_CAND) flush_cand();
                int wp = cand_cnt + pos;
#pragma unroll
                for (int j = 0; j < QRP_ITEMS; ++j)
                    if (surv_mask & (1u << j)) m.u.cand[wp++] = keys[j];
                cand_cnt += n_surv;
                __syncthreads();
                if (cand_cnt >= QSA_TOP) flush_cand();
            } else {
                flush_cand();
                qsa_rpart_select_fast(keys, pcnt, QSA_TOP, m.rp, [&](int r, uint64_t k) { m.u.cand[r] = k; });
                cand_cnt = QSA_TOP;
                __syncthreads();
                flush_cand();
            }
        }
        flush_cand();
    }

    // Emit owned blocks in ascending index order via SMEM bitmap
    int* row = cells + (size_t) t * QSA_MAXSEL;
    int run_base = 0;
    for (int wb0 = 0; wb0 < nv; wb0 += QRP_WIN_BLOCKS) {
        const int wlim = (nv - wb0) < QRP_WIN_BLOCKS ? (nv - wb0) : QRP_WIN_BLOCKS;
        const int words = (wlim + 31) / 32;
        for (int i = tid; i < words; i += QRP_T) m.u.bits[i] = 0u;
        __syncthreads();
        for (int i = tid; i < QSA_TOP; i += QRP_T) {
            const int blk = qsa_rpart_id(m.sel[i]);
            if (qsa_card_owns(blk, card, hshard)) {
                const int b = blk - wb0;
                if (b >= 0 && b < wlim) atomicOr(&m.u.bits[b >> 5], 1u << (b & 31));
            }
        }
        __syncthreads();
        const int per = (words + QRP_T - 1) / QRP_T;
        const int w0 = tid * per, w1 = min(words, w0 + per);
        int c = 0;
        for (int w = w0; w < w1; ++w) c += __popc(m.u.bits[w]);
        int win_tot = 0;
        int run = run_base + qsa_excl_scan(c, m.rp.scan_w, win_tot);
        for (int w = w0; w < w1; ++w) {
            uint32_t bm = m.u.bits[w];
            while (bm != 0u) {
                const int bit = __ffs((int) bm) - 1;
                bm &= bm - 1u;
                const int lblk = qsa_card_local_blk(wb0 + w * 32 + bit, hshard);
#pragma unroll
                for (int mm = 0; mm < QSA_POOL; ++mm) row[run * QSA_POOL + mm] = lblk * QSA_POOL + mm;
                ++run;
            }
        }
        run_base += win_tot;
        if (wb0 + QRP_WIN_BLOCKS < nv) __syncthreads();
    }
    if (tid == 0) {
        int n = run_base * QSA_POOL;
        const int jt = p / QSA_POOL;
        if (qsa_card_owns(jt, card, hshard)) {
            const int ljt = qsa_card_local_blk(jt, hshard);
            for (int mm = 0; mm < n_tail; ++mm) row[n++] = ljt * QSA_POOL + (p - n_tail + 1 + mm) % QSA_POOL;
        }
        n_cells[t] = n;
    }
}

// ========================================================================================================
// PILLAR 09: 0-ULP 1-Pass QSA Prefill Selection + uint16_t Block-ID Expansion for Sequence-Sharded AllGather
// ========================================================================================================
#if FNX_ARCH >= 80

constexpr int QP9_QT = 32;
constexpr int QP9_NB = 32;
constexpr int QP9_CAND_CAP = 1152;
constexpr float QP9_G_MMA = 0x1p-15f;
constexpr float QP9_G_FP32 = 0x1p-20f;
constexpr float QP9_SLACK = 1.0f + 0x1p-10f;
constexpr float QP9_W_IDX_RU = 0x1.6a09e8p-4f;   // 1/sqrt(128) rounded UP in FP32
constexpr float QP9_ABS = 1e-5f;
constexpr float QP9_MAX_EPS = 1e6f;

__device__ __forceinline__ void qp9_pow2_scale(float amax, float& scale, float& inv) {
    if (!(amax > 0.0f) || !(amax <= 3.4028234e38f)) { scale = 1.0f; inv = 1.0f; return; }
    uint32_t eb = __float_as_uint(amax) & 0x7f800000u;
    if (eb < 0x06800000u) eb = 0x06800000u;
    else if (eb > 0x79000000u) eb = 0x79000000u;
    scale = __uint_as_float(eb);
    inv = __uint_as_float((254u << 23) - eb);
}
__device__ __forceinline__ uint32_t qp9_pack_f16x2(float a, float b) {
    uint32_t r;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ void qp9_mma_f16_k16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Pre-pack paged FP16 pooled keys into contiguous k_f16[n_blocks][64] (256 B/block) + exact round-up ||k||_2!
// Because pooled keys are ALREADY FP16 in split, residual r_k == 0 identically!
__global__ void __launch_bounds__(256) k_qsa_p9_pack_keys(const __half* __restrict__ pooled, KvPages g,
                                                          int n_blocks, uint32_t* __restrict__ k_f16,
                                                          float* __restrict__ k_norm) {
    const int b = (int) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (b >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    const uint2 u = *reinterpret_cast<const uint2*>(pooled + kvp_block(g, b) + lane * 4);
    *reinterpret_cast<uint2*>(k_f16 + (size_t) b * 64 + lane * 2) = u;
    const __half2* h2 = reinterpret_cast<const __half2*>(&u);
    const float2 f0 = __half22float2(h2[0]), f1 = __half22float2(h2[1]);
    const bool fin = isfinite(f0.x) && isfinite(f0.y) && isfinite(f1.x) && isfinite(f1.y);
    if (!__all_sync(0xffffffffu, fin)) {
        if (lane == 0) k_norm[b] = INFINITY;
        return;
    }
    float sk2 = __fadd_ru(__fadd_ru(__fmul_ru(f0.x, f0.x), __fmul_ru(f0.y, f0.y)),
                          __fadd_ru(__fmul_ru(f1.x, f1.x), __fmul_ru(f1.y, f1.y)));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sk2 = __fadd_ru(sk2, __shfl_xor_sync(0xffffffffu, sk2, o));
    if (lane == 0) k_norm[b] = __fsqrt_ru(sk2);
}

struct SmemQp9Score1 {
    uint32_t sK[2][QP9_NB][QSA_DIM / 2];          // 16,384 B
    union {
        float sRed[2][QP9_QT][QP9_NB + 8];        // 10,240 B
        float qnorm[QSA_HEADS][QP9_QT][3];        //  1,536 B
    } u;
    int sNbid[QP9_QT];
    uint8_t sFall[QP9_QT];
};
static_assert(sizeof(SmemQp9Score1) <= 28672, "SmemQp9Score1 <= 28 KiB -> 3 CTAs/SM");

// Pass 1: 2D-parallel double-buffered cp.async.cg FP16 MMA scorer over pre-packed k_f16 into L2-resident s1_out
__global__ void __launch_bounds__(128, 3)
k_qsa_p9_score1(const uint32_t* __restrict__ k_f16, const float* __restrict__ q_idx, const int* __restrict__ pos0p,
                int t_base, int nq, int stride, int reach, int iter_per_cta,
                float* __restrict__ s1_out, float* __restrict__ qc_out, int* __restrict__ qbad_out) {
    __shared__ __align__(16) SmemQp9Score1 M;
    const int t = threadIdx.x, lane = t & 31, h = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int q0 = (int) blockIdx.x * QP9_QT;
    const int b_first = (int) blockIdx.y * iter_per_cta * QP9_NB;
    const bool compute_qc = (blockIdx.y == 0);
    const int pos0 = *pos0p;

    const int my_nv = (q0 + lane < nq) ? ((pos0 + t_base + q0 + lane + 1) / QSA_POOL) : 0;
    const int sparse_nv = (my_nv > QSA_TOP) ? my_nv : 0;
    int hi_nv = sparse_nv;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) hi_nv = max(hi_nv, __shfl_xor_sync(0xffffffffu, hi_nv, o));
    if (!compute_qc && (b_first >= reach || b_first >= hi_nv)) return;
    if (t < QP9_QT) { M.sNbid[t] = sparse_nv; M.sFall[t] = 0; }
    __syncthreads();

    const int b_lim = min(hi_nv, reach);
    if (b_lim <= 0) {
        if (compute_qc && t < QP9_QT && q0 + t < nq) { qc_out[q0 + t] = 0.0f; qbad_out[q0 + t] = 0; }
        return;
    }

    float scale_q[2][2];
    uint32_t aq[2][8][4];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int r_a = m * 16 + gid, r_b = r_a + 8;
        const int row_a = q0 + r_a, row_b = q0 + r_b;
        const bool ra = row_a < nq, rb = row_b < nq;
        const float2* qa2 = reinterpret_cast<const float2*>(q_idx + (size_t) (ra ? (t_base + row_a) : 0) * (QSA_HEADS * QSA_DIM) + h * QSA_DIM);
        const float2* qb2 = reinterpret_cast<const float2*>(q_idx + (size_t) (rb ? (t_base + row_b) : 0) * (QSA_HEADS * QSA_DIM) + h * QSA_DIM);
        float ma = 0.0f, mb = 0.0f;
        int fin_a = 1, fin_b = 1;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (ra) {
                const float2 va0 = qa2[8 * s + tig], va1 = qa2[8 * s + 4 + tig];
                if (compute_qc) fin_a &= (int) (isfinite(va0.x) && isfinite(va0.y) && isfinite(va1.x) && isfinite(va1.y));
                ma = fmaxf(ma, fmaxf(fmaxf(fabsf(va0.x), fabsf(va0.y)), fmaxf(fabsf(va1.x), fabsf(va1.y))));
            }
            if (rb) {
                const float2 vb0 = qb2[8 * s + tig], vb1 = qb2[8 * s + 4 + tig];
                if (compute_qc) fin_b &= (int) (isfinite(vb0.x) && isfinite(vb0.y) && isfinite(vb1.x) && isfinite(vb1.y));
                mb = fmaxf(mb, fmaxf(fmaxf(fabsf(vb0.x), fabsf(vb0.y)), fmaxf(fabsf(vb1.x), fabsf(vb1.y))));
            }
        }
        ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, 2)); ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, 1));
        mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, 2)); mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, 1));
        if (compute_qc) {
            fin_a &= __shfl_xor_sync(0xffffffffu, fin_a, 2); fin_a &= __shfl_xor_sync(0xffffffffu, fin_a, 1);
            fin_b &= __shfl_xor_sync(0xffffffffu, fin_b, 2); fin_b &= __shfl_xor_sync(0xffffffffu, fin_b, 1);
        }
        float ia = 1.0f, ib = 1.0f;
        qp9_pow2_scale(fin_a ? ma : 0.0f, scale_q[m][0], ia);
        qp9_pow2_scale(fin_b ? mb : 0.0f, scale_q[m][1], ib);
        const float sa = scale_q[m][0], sb = scale_q[m][1];
        float qa_n2 = 0.0f, qa_h2 = 0.0f, qa_r2 = 0.0f;
        float qb_n2 = 0.0f, qb_h2 = 0.0f, qb_r2 = 0.0f;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const float2 va0 = (ra && fin_a) ? qa2[8 * s + tig]     : make_float2(0.f, 0.f);
            const float2 vb0 = (rb && fin_b) ? qb2[8 * s + tig]     : make_float2(0.f, 0.f);
            const float2 va1 = (ra && fin_a) ? qa2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
            const float2 vb1 = (rb && fin_b) ? qb2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
            const uint32_t pa0 = qp9_pack_f16x2(va0.x * ia, va0.y * ia);
            const uint32_t pb0 = qp9_pack_f16x2(vb0.x * ib, vb0.y * ib);
            const uint32_t pa1 = qp9_pack_f16x2(va1.x * ia, va1.y * ia);
            const uint32_t pb1 = qp9_pack_f16x2(vb1.x * ib, vb1.y * ib);
            aq[m][s][0] = pa0; aq[m][s][1] = pb0; aq[m][s][2] = pa1; aq[m][s][3] = pb1;
            if (compute_qc) {
                auto acc_f = [](const float2 v, uint32_t pk, float sc, float& n2, float& h2, float& r2) {
                    const float2 fh = __half22float2(*reinterpret_cast<const __half2*>(&pk));
                    const float h0 = sc * fh.x, h1 = sc * fh.y;
                    const float r0 = v.x - h0, r1 = v.y - h1;
                    n2 = __fadd_ru(n2, __fadd_ru(__fmul_ru(v.x, v.x), __fmul_ru(v.y, v.y)));
                    h2 = __fadd_ru(h2, __fadd_ru(__fmul_ru(h0, h0), __fmul_ru(h1, h1)));
                    r2 = __fadd_ru(r2, __fadd_ru(__fmul_ru(r0, r0), __fmul_ru(r1, r1)));
                };
                if (ra && fin_a) { acc_f(va0, pa0, sa, qa_n2, qa_h2, qa_r2); acc_f(va1, pa1, sa, qa_n2, qa_h2, qa_r2); }
                if (rb && fin_b) { acc_f(vb0, pb0, sb, qb_n2, qb_h2, qb_r2); acc_f(vb1, pb1, sb, qb_n2, qb_h2, qb_r2); }
            }
        }
        if (compute_qc) {
            auto red4 = [](float x) -> float {
                x = __fadd_ru(x, __shfl_xor_sync(0xffffffffu, x, 2));
                x = __fadd_ru(x, __shfl_xor_sync(0xffffffffu, x, 1));
                return x;
            };
            qa_n2 = red4(qa_n2); qa_h2 = red4(qa_h2); qa_r2 = red4(qa_r2);
            qb_n2 = red4(qb_n2); qb_h2 = red4(qb_h2); qb_r2 = red4(qb_r2);
            if (tig == 0) {
                M.u.qnorm[h][r_a][0] = __fsqrt_ru(qa_n2); M.u.qnorm[h][r_a][1] = __fsqrt_ru(qa_h2); M.u.qnorm[h][r_a][2] = __fsqrt_ru(qa_r2);
                M.u.qnorm[h][r_b][0] = __fsqrt_ru(qb_n2); M.u.qnorm[h][r_b][1] = __fsqrt_ru(qb_h2); M.u.qnorm[h][r_b][2] = __fsqrt_ru(qb_r2);
                if (ra && !fin_a) M.sFall[r_a] = 1;
                if (rb && !fin_b) M.sFall[r_b] = 1;
            }
        }
    }
    if (compute_qc) {
        __syncthreads();
        if (t < QP9_QT && q0 + t < nq) {
            float n_q = 0.0f, a_q = 0.0f, c_q = 0.0f;
#pragma unroll
            for (int hh = 0; hh < QSA_HEADS; ++hh) {
                n_q = __fadd_ru(n_q, M.u.qnorm[hh][t][0]);
                a_q = __fadd_ru(a_q, M.u.qnorm[hh][t][1]);
                c_q = __fadd_ru(c_q, M.u.qnorm[hh][t][2]);
            }
            const float Qf = __fmul_ru(__fmul_ru(__fadd_ru(__fadd_ru(c_q, __fmul_ru(QP9_G_MMA, a_q)),
                                                           __fmul_ru(QP9_G_FP32, n_q)),
                                                 QP9_SLACK),
                                       QP9_W_IDX_RU);
            const int bad = (M.sFall[t] != 0 || !(Qf <= QP9_MAX_EPS)) ? 1 : 0;
            qc_out[q0 + t] = Qf;
            qbad_out[q0 + t] = bad;
        }
        __syncthreads();
    }
    if (b_first >= b_lim) return;

    const int b_end = b_first + iter_per_cta * QP9_NB;
    const int n_tiles = ((min(b_end, b_lim) - b_first) + QP9_NB - 1) / QP9_NB;
    if (n_tiles <= 0) return;

    const float w_idx = rsqrtf((float) QSA_DIM);
    auto issue_tile = [&](int stage, int b0) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx = u * 128 + t;
            const int r = idx >> 4, c16 = idx & 15;
            const int c_swz = (c16 ^ (r & 7)) * 4;
            const uint32_t smem_ptr = (uint32_t) __cvta_generic_to_shared(&M.sK[stage][r][c_swz]);
            const bool valid = (b0 + r < b_lim);
            const void* gptr = k_f16 + (size_t) (valid ? (b0 + r) : 0) * 64 + c16 * 4;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem_ptr), "l"(gptr), "r"(valid ? 16 : 0) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    issue_tile(0, b_first);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    for (int it = 0; it < n_tiles; ++it) {
        const int b0 = b_first + it * QP9_NB;
        const int cur = it & 1, nxt = cur ^ 1;
        if (it + 1 < n_tiles) issue_tile(nxt, b0 + QP9_NB);

        float acc0[4][4], acc1[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            acc0[n][0] = acc0[n][1] = acc0[n][2] = acc0[n][3] = 0.0f;
            acc1[n][0] = acc1[n][1] = acc1[n][2] = acc1[n][3] = 0.0f;
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int c0 = (((2 * s) ^ gid) << 2) + tig;
            const int c1 = (((2 * s + 1) ^ gid) << 2) + tig;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const uint32_t* kr = &M.sK[cur][n * 8 + gid][0];
                const uint32_t k0 = kr[c0], k1 = kr[c1];
                qp9_mma_f16_k16(acc0[n], aq[0][s][0], aq[0][s][1], aq[0][s][2], aq[0][s][3], k0, k1);
                qp9_mma_f16_k16(acc1[n], aq[1][s][0], aq[1][s][1], aq[1][s][2], aq[1][s][3], k0, k1);
            }
        }

        const float sq00 = scale_q[0][0] * w_idx, sq01 = scale_q[0][1] * w_idx;
        const float sq10 = scale_q[1][0] * w_idx, sq11 = scale_q[1][1] * w_idx;
        if (h < 2) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int c = n * 8 + 2 * tig;
                *reinterpret_cast<float2*>(&M.u.sRed[h][gid][c])          = make_float2(fmaxf(acc0[n][0] * sq00, 0.f), fmaxf(acc0[n][1] * sq00, 0.f));
                *reinterpret_cast<float2*>(&M.u.sRed[h][gid + 8][c])      = make_float2(fmaxf(acc0[n][2] * sq01, 0.f), fmaxf(acc0[n][3] * sq01, 0.f));
                *reinterpret_cast<float2*>(&M.u.sRed[h][16 + gid][c])     = make_float2(fmaxf(acc1[n][0] * sq10, 0.f), fmaxf(acc1[n][1] * sq10, 0.f));
                *reinterpret_cast<float2*>(&M.u.sRed[h][16 + gid + 8][c]) = make_float2(fmaxf(acc1[n][2] * sq11, 0.f), fmaxf(acc1[n][3] * sq11, 0.f));
            }
        }
        __syncthreads();
        if (h >= 2) {
            const int hh = h - 2;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int c = n * 8 + 2 * tig;
                float2 p0 = *reinterpret_cast<float2*>(&M.u.sRed[hh][gid][c]);
                float2 p1 = *reinterpret_cast<float2*>(&M.u.sRed[hh][gid + 8][c]);
                float2 p2 = *reinterpret_cast<float2*>(&M.u.sRed[hh][16 + gid][c]);
                float2 p3 = *reinterpret_cast<float2*>(&M.u.sRed[hh][16 + gid + 8][c]);
                p0.x += fmaxf(acc0[n][0] * sq00, 0.f); p0.y += fmaxf(acc0[n][1] * sq00, 0.f);
                p1.x += fmaxf(acc0[n][2] * sq01, 0.f); p1.y += fmaxf(acc0[n][3] * sq01, 0.f);
                p2.x += fmaxf(acc1[n][0] * sq10, 0.f); p2.y += fmaxf(acc1[n][1] * sq10, 0.f);
                p3.x += fmaxf(acc1[n][2] * sq11, 0.f); p3.y += fmaxf(acc1[n][3] * sq11, 0.f);
                *reinterpret_cast<float2*>(&M.u.sRed[hh][gid][c]) = p0;
                *reinterpret_cast<float2*>(&M.u.sRed[hh][gid + 8][c]) = p1;
                *reinterpret_cast<float2*>(&M.u.sRed[hh][16 + gid][c]) = p2;
                *reinterpret_cast<float2*>(&M.u.sRed[hh][16 + gid + 8][c]) = p3;
            }
        }
        __syncthreads();

        for (int e = t; e < (QP9_QT * QP9_NB) / 4; e += 128) {
            const int r = e >> 3, c4 = (e & 7) << 2;
            const int qi = q0 + r, b = b0 + c4;
            const int nv_r = M.sNbid[r];
            if (qi >= nq || b >= nv_r || b >= b_lim) continue;
            const float v0 = M.u.sRed[0][r][c4 + 0] + M.u.sRed[1][r][c4 + 0];
            const float v1 = M.u.sRed[0][r][c4 + 1] + M.u.sRed[1][r][c4 + 1];
            const float v2 = M.u.sRed[0][r][c4 + 2] + M.u.sRed[1][r][c4 + 2];
            const float v3 = M.u.sRed[0][r][c4 + 3] + M.u.sRed[1][r][c4 + 3];
            float* dst = s1_out + (size_t) qi * stride + b;
            if (b + 4 <= nv_r && b + 4 <= b_lim) {
                *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
            } else {
                dst[0] = v0;
                if (b + 1 < nv_r && b + 1 < b_lim) dst[1] = v1;
                if (b + 2 < nv_r && b + 2 < b_lim) dst[2] = v2;
                if (b + 3 < nv_r && b + 3 < b_lim) dst[3] = v3;
            }
        }
        if (it + 1 < n_tiles) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
    }
}

// Exact 0-ULP sequential FP32 dot product matching k_idx_score bit-for-bit (1 thread per (block, head))!
__device__ __forceinline__ float qp9_exact_dot_1h(const uint32_t* __restrict__ k_f16_blk, const float* __restrict__ qp) {
    float d = 0.0f;
    const uint4* k4 = reinterpret_cast<const uint4*>(k_f16_blk);
#pragma unroll 4
    for (int c = 0; c < QSA_DIM / 8; ++c) {
        const uint4 u = k4[c];
        const __half2* h2 = reinterpret_cast<const __half2*>(&u);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 kv = __half22float2(h2[k]);
            const float2 qv = *reinterpret_cast<const float2*>(qp + c * 8 + 2 * k);
            d = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, d));
        }
    }
    return d;
}

struct SmemQp9Emit {
    QsaRpartStorage rp;
    uint64_t sel[QRP_KMAX];
    int32_t cert_in[QRP_KMAX];
    union {
        uint64_t cand[QRP_CAND];
        struct {
            int32_t blk[QP9_CAND_CAP];
            uint32_t lo_k[QP9_CAND_CAP];
            uint32_t hi_k[QP9_CAND_CAP];
        } sc;
        struct {
            float sQ[QSA_HEADS][QSA_DIM + 2];
            int32_t border_blk[QP9_CAND_CAP];
            uint64_t border_key[QP9_CAND_CAP];
        } res;
        struct {
            float sQ[QSA_HEADS][QSA_DIM + 2];
            uint64_t chunk[512];
        } fb;
        uint32_t bits[QRP_WIN_WORDS];
    } u;
    uint64_t wmin[8];
    int misc[4];
};
static_assert(sizeof(SmemQp9Emit) <= 32768, "SmemQp9Emit <= 32 KiB -> 3 CTAs/SM");

// Pass 2: Fused 1-pass rpart_select_fast + 0-ULP exact borderline FP32 rescore + ascending emit
// Emits sorted uint16_t sel_blks[t_global][512] when sel_blks != nullptr, else directly writes cells/n_cells!
__global__ void __launch_bounds__(QRP_T, 3)
k_qsa_p9_fused_emit(const uint32_t* __restrict__ k_f16, const float* __restrict__ k_norm,
                    const float* __restrict__ q_idx, const int* __restrict__ pos0p, int t_base,
                    const float* __restrict__ s1_buf, const float* __restrict__ qc, const int* __restrict__ qbad,
                    int stride, uint16_t* __restrict__ sel_blks, int* __restrict__ cells, int* __restrict__ n_cells,
                    int card, int hshard) {
    __shared__ SmemQp9Emit m;
    const int qi = blockIdx.x, t_global = t_base + qi;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int p = *pos0p + t_global, nv = (p + 1) / QSA_POOL, n_tail = (p + 1) % QSA_POOL;

    if (nv <= QSA_TOP) {
        if (tid == 0) {
            if (sel_blks) sel_blks[(size_t) t_global * QSA_TOP] = 0xFFFFu;
            if (n_cells) n_cells[t_global] = -1;
        }
        return;
    }

    const float* sc = s1_buf + (size_t) qi * stride;
    const float Q = qc[qi];
    const float w_idx = rsqrtf((float) QSA_DIM);

    auto min_sel = [&](int K_n) -> uint64_t {
        uint64_t mn = ~0ull;
        for (int i = tid; i < K_n; i += QRP_T) {
            const uint64_t v = m.sel[i];
            if (v < mn) mn = v;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const uint64_t y = __shfl_xor_sync(0xffffffffu, mn, o);
            if (y < mn) mn = y;
        }
        if (lane == 0) m.wmin[warp] = mn;
        __syncthreads();
        uint64_t gmn = ~0ull;
#pragma unroll
        for (int w = 0; w < 8; ++w) if (m.wmin[w] < gmn) gmn = m.wmin[w];
        __syncthreads();
        return gmn;
    };

    auto emit_final = [&](int n_cert_in, int K_have) {
        int run_base = 0;
        uint16_t* dst16 = sel_blks ? (sel_blks + (size_t) t_global * QSA_TOP) : nullptr;
        int* dst_c = cells ? (cells + (size_t) t_global * QSA_MAXSEL) : nullptr;
        for (int wb0 = 0; wb0 < nv; wb0 += QRP_WIN_BLOCKS) {
            const int wlim = min(QRP_WIN_BLOCKS, nv - wb0);
            const int words = (wlim + 31) / 32;
            for (int i = tid; i < words; i += QRP_T) m.u.bits[i] = 0u;
            __syncthreads();
            for (int i = tid; i < n_cert_in; i += QRP_T) {
                const int blk = m.cert_in[i];
                if (dst16 || qsa_card_owns(blk, card, hshard)) {
                    const int b = blk - wb0;
                    if (b >= 0 && b < wlim) atomicOr(&m.u.bits[b >> 5], 1u << (b & 31));
                }
            }
            for (int i = tid; i < K_have; i += QRP_T) {
                const int blk = qsa_rpart_id(m.sel[i]);
                if (dst16 || qsa_card_owns(blk, card, hshard)) {
                    const int b = blk - wb0;
                    if (b >= 0 && b < wlim) atomicOr(&m.u.bits[b >> 5], 1u << (b & 31));
                }
            }
            __syncthreads();
            const int per = (words + QRP_T - 1) / QRP_T;
            const int w0 = tid * per, w1 = min(words, w0 + per);
            int c = 0;
            for (int w = w0; w < w1; ++w) c += __popc(m.u.bits[w]);
            int win_tot = 0;
            int run = run_base + qsa_excl_scan(c, m.rp.scan_w, win_tot);
            for (int w = w0; w < w1; ++w) {
                uint32_t bm = m.u.bits[w];
                while (bm != 0u) {
                    const int bit = __ffs((int) bm) - 1;
                    bm &= bm - 1u;
                    const int blk = wb0 + w * 32 + bit;
                    if (dst16) {
                        dst16[run++] = (uint16_t) blk;
                    } else {
                        const int lblk = qsa_card_local_blk(blk, hshard);
#pragma unroll
                        for (int mm = 0; mm < QSA_POOL; ++mm) dst_c[run * QSA_POOL + mm] = lblk * QSA_POOL + mm;
                        ++run;
                    }
                }
            }
            run_base += win_tot;
            if (wb0 + QRP_WIN_BLOCKS < nv) __syncthreads();
        }
        if (!dst16 && tid == 0) {
            int n = run_base * QSA_POOL;
            const int jt = p / QSA_POOL;
            if (qsa_card_owns(jt, card, hshard)) {
                const int ljt = qsa_card_local_blk(jt, hshard);
                for (int mm = 0; mm < n_tail; ++mm) dst_c[n++] = ljt * QSA_POOL + (p - n_tail + 1 + mm) % QSA_POOL;
            }
            n_cells[t_global] = n;
        }
    };

    if (tid == 0) m.misc[0] = qbad[qi];
    __syncthreads();

    bool any_bad = (m.misc[0] != 0);
    uint32_t p0_lo[QRP_ITEMS], p0_hi[QRP_ITEMS];
    if (!any_bad) {
        // Phase A: 1-pass streaming select on lo = S1 - e
        {
            const int p0 = min(nv, QRP_PART);
            uint64_t keys[QRP_ITEMS];
#pragma unroll
            for (int j = 0; j < QRP_ITEMS; ++j) {
                const int i = j * QRP_T + tid;
                if (i < p0) {
                    const float s1 = __ldg(sc + i);
                    const float kn = __ldg(k_norm + i);
                    const float e = __fmaf_ru(Q, kn, QP9_ABS);
                    if (!(e <= QP9_MAX_EPS) || !(fabsf(s1) <= 3.4028234e38f)) {
                        any_bad = true; keys[j] = 0ull; p0_lo[j] = 0u; p0_hi[j] = 0u;
                    } else {
                        const uint32_t lk = qsa_order_key(__fsub_rd(s1, e));
                        keys[j] = ((uint64_t) lk << 32) | (uint32_t) (0xffffffffu - (uint32_t) i);
                        if (nv <= QRP_PART) { p0_lo[j] = lk; p0_hi[j] = qsa_order_key(__fadd_ru(s1, e)); }
                    }
                } else {
                    keys[j] = 0ull; p0_lo[j] = 0u; p0_hi[j] = 0u;
                }
            }
            if (__any_sync(0xffffffffu, any_bad) && lane == 0) atomicOr(&m.misc[0], 1);
            __syncthreads();
            if (m.misc[0] == 0) {
                qsa_rpart_select_fast(keys, p0, QSA_TOP, m.rp, [&](int r, uint64_t k) { m.sel[r] = k; });
                __syncthreads();
            }
        }
        if (m.misc[0] == 0 && nv > QRP_PART) {
            uint64_t kth_min = min_sel(QSA_TOP);
            int cand_cnt = 0;
            auto flush_cand = [&]() {
                if (cand_cnt == 0) return;
                const int total_m = QSA_TOP + cand_cnt;
                uint64_t mkeys[7];
#pragma unroll
                for (int j = 0; j < 7; ++j) {
                    const int idx = j * QRP_T + tid;
                    if (idx < QSA_TOP) mkeys[j] = m.sel[idx];
                    else if (idx < total_m) mkeys[j] = m.u.cand[idx - QSA_TOP];
                    else mkeys[j] = 0ull;
                }
                __syncthreads();
                qsa_rpart_select_fast(mkeys, total_m, QSA_TOP, m.rp, [&](int r, uint64_t k) { m.sel[r] = k; });
                __syncthreads();
                kth_min = min_sel(QSA_TOP);
                cand_cnt = 0;
            };
            for (int base_b = QRP_PART; base_b < nv; base_b += QRP_PART) {
                const int pcnt = min(QRP_PART, nv - base_b);
                uint64_t keys[QRP_ITEMS];
                uint32_t surv_mask = 0u;
#pragma unroll
                for (int j = 0; j < QRP_ITEMS; ++j) {
                    const int i = j * QRP_T + tid;
                    if (i < pcnt) {
                        const int b = base_b + i;
                        const float s1 = __ldg(sc + b);
                        const float kn = __ldg(k_norm + b);
                        const float e = __fmaf_ru(Q, kn, QP9_ABS);
                        if (!(e <= QP9_MAX_EPS) || !(fabsf(s1) <= 3.4028234e38f)) {
                            any_bad = true; keys[j] = 0ull;
                        } else {
                            const uint64_t k = qsa_rpart_key(__fsub_rd(s1, e), b);
                            keys[j] = k;
                            if (k > kth_min) surv_mask |= (1u << j);
                        }
                    } else {
                        keys[j] = 0ull;
                    }
                }
                if (__any_sync(0xffffffffu, any_bad) && lane == 0) atomicOr(&m.misc[0], 1);
                __syncthreads();
                if (m.misc[0] != 0) break;
                int n_surv = 0;
                const int pos = qsa_excl_scan(__popc(surv_mask), m.rp.scan_w, n_surv);
                if (n_surv == 0) continue;
                if (n_surv <= QRP_CAND) {
                    if (cand_cnt + n_surv > QRP_CAND) flush_cand();
                    int wp = cand_cnt + pos;
#pragma unroll
                    for (int j = 0; j < QRP_ITEMS; ++j)
                        if (surv_mask & (1u << j)) m.u.cand[wp++] = keys[j];
                    cand_cnt += n_surv;
                    __syncthreads();
                    if (cand_cnt >= QSA_TOP) flush_cand();
                } else {
                    flush_cand();
                    qsa_rpart_select_fast(keys, pcnt, QSA_TOP, m.rp, [&](int r, uint64_t k) { m.u.cand[r] = k; });
                    cand_cnt = QSA_TOP;
                    __syncthreads();
                    flush_cand();
                }
            }
            if (m.misc[0] == 0) flush_cand();
        }
    }

    int n_cand = 0;
    uint32_t T_lo_key = 0u;
    if (m.misc[0] == 0) {
        T_lo_key = (uint32_t) (min_sel(QSA_TOP) >> 32);
        if (nv <= QRP_PART) {
            uint32_t kmask = 0u;
#pragma unroll
            for (int j = 0; j < QRP_ITEMS; ++j) {
                const int b = j * QRP_T + tid;
                if (b < nv && p0_hi[j] >= T_lo_key) kmask |= (1u << j);
            }
            int add = 0;
            int wp = qsa_excl_scan(__popc(kmask), m.rp.scan_w, add);
            if (add > QP9_CAND_CAP) {
                if (tid == 0) m.misc[0] = 1;
            } else {
#pragma unroll
                for (int j = 0; j < QRP_ITEMS; ++j) {
                    if (kmask & (1u << j)) {
                        m.u.sc.blk[wp] = j * QRP_T + tid;
                        m.u.sc.lo_k[wp] = p0_lo[j];
                        m.u.sc.hi_k[wp] = p0_hi[j];
                        ++wp;
                    }
                }
                n_cand = add;
            }
            __syncthreads();
        } else {
            for (int b0 = 0; b0 < nv; b0 += QRP_PART) {
                const int pcnt = min(QRP_PART, nv - b0);
                uint32_t kmask = 0u;
                uint32_t lk_loc[QRP_ITEMS], hk_loc[QRP_ITEMS];
#pragma unroll
                for (int j = 0; j < QRP_ITEMS; ++j) {
                    const int i = j * QRP_T + tid;
                    if (i < pcnt) {
                        const int b = b0 + i;
                        const float s1 = __ldg(sc + b);
                        const float kn = __ldg(k_norm + b);
                        const float e = __fmaf_ru(Q, kn, QP9_ABS);
                        const uint32_t hk = qsa_order_key(__fadd_ru(s1, e));
                        if (hk >= T_lo_key) {
                            kmask |= (1u << j);
                            lk_loc[j] = qsa_order_key(__fsub_rd(s1, e));
                            hk_loc[j] = hk;
                        }
                    }
                }
                int add = 0;
                const int pos = qsa_excl_scan(__popc(kmask), m.rp.scan_w, add);
                if (n_cand + add > QP9_CAND_CAP) {
                    if (tid == 0) m.misc[0] = 1;
                    __syncthreads();
                    break;
                }
                if (kmask != 0u) {
                    int wp = n_cand + pos;
#pragma unroll
                    for (int j = 0; j < QRP_ITEMS; ++j) {
                        if (kmask & (1u << j)) {
                            m.u.sc.blk[wp] = b0 + j * QRP_T + tid;
                            m.u.sc.lo_k[wp] = lk_loc[j];
                            m.u.sc.hi_k[wp] = hk_loc[j];
                            ++wp;
                        }
                    }
                }
                n_cand += add;
            }
            __syncthreads();
        }
    }

    if (m.misc[0] != 0) {
        // Rare exact 0-ULP FP32 fallback (non-finite / >1152 survivors)
        const float* qsrc = q_idx + (size_t) t_global * QSA_HEADS * QSA_DIM;
        for (int i = tid; i < QSA_HEADS * QSA_DIM; i += QRP_T) m.u.fb.sQ[i / QSA_DIM][i % QSA_DIM] = qsrc[i];
        __syncthreads();
        int cur_k = 0;
        const int bid = tid >> 2, h = tid & 3;
        for (int b0 = 0; b0 < nv; b0 += 512) {
            const int cnt = min(512, nv - b0);
            for (int off = 0; off < cnt; off += 64) {
                const int j = off + bid;
                float d = (j < cnt) ? qp9_exact_dot_1h(k_f16 + (size_t) (b0 + j) * 64, m.u.fb.sQ[h]) : 0.f;
                const float d1 = __shfl_xor_sync(0xffffffffu, d, 1);
                const float d2 = __shfl_xor_sync(0xffffffffu, d, 2);
                const float d3 = __shfl_xor_sync(0xffffffffu, d, 3);
                if (h == 0 && j < cnt) {
                    float s = 0.f;
                    s += fmaxf(d, 0.f) * w_idx; s += fmaxf(d1, 0.f) * w_idx;
                    s += fmaxf(d2, 0.f) * w_idx; s += fmaxf(d3, 0.f) * w_idx;
                    m.u.fb.chunk[j] = qsa_rpart_key(s, b0 + j);
                }
            }
            __syncthreads();
            const int total_m = cur_k + cnt;
            uint64_t mkeys[5];
#pragma unroll
            for (int j = 0; j < 5; ++j) {
                const int idx = j * QRP_T + tid;
                if (idx < cur_k) mkeys[j] = m.sel[idx];
                else if (idx < total_m) mkeys[j] = m.u.fb.chunk[idx - cur_k];
                else mkeys[j] = 0ull;
            }
            __syncthreads();
            const int take = min(total_m, QSA_TOP);
            qsa_rpart_select_fast(mkeys, total_m, take, m.rp, [&](int r, uint64_t k) { m.sel[r] = k; });
            cur_k = take;
            __syncthreads();
        }
        emit_final(0, cur_k);
        return;
    }

    // Phase C: exact T_hi_key (QSA_TOP-th largest hi among survivors)
    uint32_t lo_r[5], hi_r[5];
    int32_t blk_r[5];
    uint64_t hkeys[5];
#pragma unroll
    for (int j = 0; j < 5; ++j) {
        const int idx = j * QRP_T + tid;
        if (idx < n_cand) {
            blk_r[j] = m.u.sc.blk[idx];
            lo_r[j] = m.u.sc.lo_k[idx];
            hi_r[j] = m.u.sc.hi_k[idx];
            hkeys[j] = ((uint64_t) hi_r[j] << 32) | (uint32_t) (0xffffffffu - (uint32_t) blk_r[j]);
        } else {
            blk_r[j] = -1; lo_r[j] = 0u; hi_r[j] = 0u; hkeys[j] = 0ull;
        }
    }
    __syncthreads();
    qsa_rpart_select_fast(hkeys, n_cand, QSA_TOP, m.rp, [&](int r, uint64_t k) { m.sel[r] = k; });
    __syncthreads();
    const uint32_t T_hi_key = (uint32_t) (min_sel(QSA_TOP) >> 32);

    // Phase D: split into cert_in (lo > T_hi) and border (lo <= T_hi, typically ~10-25 blocks!)
    uint32_t in_mask = 0u, bd_mask = 0u;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
        if (blk_r[j] < 0) continue;
        if (lo_r[j] > T_hi_key) in_mask |= (1u << j);
        else bd_mask |= (1u << j);
    }
    int tot_packed = 0;
    const int rank = qsa_excl_scan((__popc(in_mask) << 16) + __popc(bd_mask), m.rp.scan_w, tot_packed);
    const int n_cert_in = tot_packed >> 16;
    const int n_border = tot_packed & 65535;
    int pi = rank >> 16, pb = rank & 65535;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
        if (in_mask & (1u << j)) m.cert_in[pi++] = blk_r[j];
        if (bd_mask & (1u << j)) m.u.res.border_blk[pb++] = blk_r[j];
    }
    const float* qsrc = q_idx + (size_t) t_global * QSA_HEADS * QSA_DIM;
    for (int i = tid; i < QSA_HEADS * QSA_DIM; i += QRP_T) m.u.res.sQ[i / QSA_DIM][i % QSA_DIM] = qsrc[i];
    __syncthreads();

    // Phase E: 0-ULP exact sequential FP32 rescore of ONLY the ~10-25 borderline blocks (64 blocks/wave!)
    {
        const int bid = tid >> 2, h = tid & 3;
        for (int off = 0; off < n_border; off += 64) {
            const int j = off + bid;
            const int blk = (j < n_border) ? m.u.res.border_blk[j] : 0;
            const float d = (j < n_border) ? qp9_exact_dot_1h(k_f16 + (size_t) blk * 64, m.u.res.sQ[h]) : 0.f;
            const float d1 = __shfl_xor_sync(0xffffffffu, d, 1);
            const float d2 = __shfl_xor_sync(0xffffffffu, d, 2);
            const float d3 = __shfl_xor_sync(0xffffffffu, d, 3);
            if (h == 0 && j < n_border) {
                float s = 0.f;
                s += fmaxf(d, 0.f) * w_idx; s += fmaxf(d1, 0.f) * w_idx;
                s += fmaxf(d2, 0.f) * w_idx; s += fmaxf(d3, 0.f) * w_idx;
                m.u.res.border_key[j] = qsa_rpart_key(s, blk);
            }
        }
    }
    __syncthreads();

    // Phase F: top-(QSA_TOP - n_cert_in) among borderline blocks + ascending emit
    const int K_rem = QSA_TOP - n_cert_in;
    const int K_have = min(n_border, K_rem);
    if (K_have > 0) {
        uint64_t bkeys[5];
#pragma unroll
        for (int j = 0; j < 5; ++j) {
            const int idx = j * QRP_T + tid;
            bkeys[j] = idx < n_border ? m.u.res.border_key[idx] : 0ull;
        }
        __syncthreads();
        qsa_rpart_select_fast(bkeys, n_border, K_have, m.rp, [&](int r, uint64_t k) { m.sel[r] = k; });
        __syncthreads();
    }
    emit_final(n_cert_in, K_have);
}

// Expand AllGathered sorted uint16_t sel_blks[C][512] into this card's local cells/n_cells (1 warp/token -> <5 us!)
__global__ void __launch_bounds__(256) k_qsa_expand_blks(const uint16_t* __restrict__ sel_blks, int* __restrict__ cells,
                                                         int* __restrict__ n_cells, const int* __restrict__ pos0p,
                                                         int C, int card, int hshard) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int t = (int) blockIdx.x * 8 + warp;
    if (t >= C) return;
    const int p = *pos0p + t, nv = (p + 1) / QSA_POOL, n_tail = (p + 1) % QSA_POOL;
    const uint16_t* src = sel_blks + (size_t) t * QSA_TOP;
    if (nv <= QSA_TOP || src[0] == 0xFFFFu) {
        if (lane == 0) n_cells[t] = -1;
        return;
    }
    int* dst = cells + (size_t) t * QSA_MAXSEL;
    int out_blk = 0;
#pragma unroll
    for (int step = 0; step < QSA_TOP / 32; ++step) {
        const int blk = (int) src[step * 32 + lane];
        const bool own = qsa_card_owns(blk, card, hshard);
        const uint32_t bm = __ballot_sync(0xffffffffu, own);
        if (own) {
            const int pos = out_blk + __popc(bm & ((1u << lane) - 1u));
            const int lblk = qsa_card_local_blk(blk, hshard);
#pragma unroll
            for (int mm = 0; mm < QSA_POOL; ++mm) dst[pos * QSA_POOL + mm] = lblk * QSA_POOL + mm;
        }
        out_blk += __popc(bm);
    }
    if (lane == 0) {
        int n = out_blk * QSA_POOL;
        const int jt = p / QSA_POOL;
        if (qsa_card_owns(jt, card, hshard)) {
            const int ljt = qsa_card_local_blk(jt, hshard);
            for (int mm = 0; mm < n_tail; ++mm) dst[n++] = ljt * QSA_POOL + (p - n_tail + 1 + mm) % QSA_POOL;
        }
        n_cells[t] = n;
    }
}
#endif  // FNX_ARCH >= 80
#endif  // !FNX_HIP

}  // namespace (qsa.cuh)
}  // namespace (kernels.cu outer anon)

// ---- Exported host wrappers in namespace FNX_NS (callable from prefill.cu / engine.cu with zero header changes) ----
#if !FNX_HIP && FNX_ARCH >= 80
void qsa_decode_fast(const uint16_t* wq, const uint16_t* wk, const float* x, float* y, const float* qn, const float* kn, uint16_t* ring,
                     uint16_t* pooled, const KvPages& g, float* q, float* scores, int* cells, int* n_cells, int max_pools, int ring_n,
                     const int* pos0, int T, float eps, Rope base, int card, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    if (wq) {
        const int grid = (QSA_ROWS + 7) / 8;
        switch (T) {
            case 1: k_idx_proj<1><<<grid, 256, 0, s>>>(wq, wk, x, y); break;
            case 2: k_idx_proj<2><<<grid, 256, 0, s>>>(wq, wk, x, y); break;
            case 3: k_idx_proj<3><<<grid, 256, 0, s>>>(wq, wk, x, y); break;
            case 4: k_idx_proj<4><<<grid, 256, 0, s>>>(wq, wk, x, y); break;
            case 5: k_idx_proj<5><<<grid, 256, 0, s>>>(wq, wk, x, y); break;
            case 6: k_idx_proj<6><<<grid, 256, 0, s>>>(wq, wk, x, y); break;
            case 7: k_idx_proj<7><<<grid, 256, 0, s>>>(wq, wk, x, y); break;
            case 8: k_idx_proj<8><<<grid, 256, 0, s>>>(wq, wk, x, y); break;
            default:
                for (int t = 0; t < T; ++t) k_idx_proj<1><<<grid, 256, 0, s>>>(wq, wk, x + (size_t) t * N, y + (size_t) t * QSA_ROWS);
                break;
        }
    }
    __half* r = reinterpret_cast<__half*>(ring);
    __half* pl = reinterpret_cast<__half*>(pooled);
    k_idx_prep_pool<<<dim3(T, QSA_HEADS + 2), QSA_DIM, 0, s>>>(y, qn, kn, r, ring_n, q, pl, g, pos0, eps, base);
    static const bool dense_only = env_flag("FNX_QSA_DENSE");
    if (dense_only) {
        cudaMemsetAsync(n_cells, 0xff, (size_t) T * sizeof(int), s);
        return;
    }
    // Dynamic grid cap: 72 CTAs saturates 36-SM RTX 5060 Ti (2 CTAs/SM) without wasting 256 CTAs at small pos!
    const int n_blks = std::max(1, std::min(72, (max_pools + 255) / 256));
    k_idx_score<<<dim3(n_blks, T), 256, 0, s>>>(q, pl, g, scores, max_pools, pos0, LaneRows{});
    k_idx_select<<<T, QSA_SEL_THREADS, 0, s>>>(scores, cells, n_cells, max_pools, pos0, card, g.hshard, LaneRows{});
}

void qsa_select_lanes_fast(const float* q, const uint16_t* pooled, const KvPages& g, float* scores, int* cells, int* n_cells, int max_pools,
                           const LaneRows& lr, int T, int card, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    static const bool dense_only = env_flag("FNX_QSA_DENSE");
    if (dense_only) {
        cudaMemsetAsync(n_cells, 0xff, (size_t) T * sizeof(int), s);
        return;
    }
    const __half* pl = reinterpret_cast<const __half*>(pooled);
    const int n_blks = std::max(1, std::min(72, (max_pools + 255) / 256));
    k_idx_score<<<dim3(n_blks, T), 256, 0, s>>>(q, pl, g, scores, max_pools, nullptr, lr);
    k_idx_select<<<T, QSA_SEL_THREADS, 0, s>>>(scores, cells, n_cells, max_pools, nullptr, card, g.hshard, lr);
}

void qsa_select_1pass_split(const float* q, const uint16_t* pooled, const KvPages& g, void* scratch, size_t scratch_bytes,
                            uint16_t* sel_blks, int* cells, int* n_cells, const int* pos0, int pos0_host,
                            int t_start, int nq, int C_total, int card, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    if (nq <= 0) return;
    const int n_blocks = (pos0_host + C_total) / QSA_POOL;
    if (n_blocks <= QSA_TOP) {
        if (sel_blks) cudaMemsetAsync(sel_blks + (size_t) t_start * QSA_TOP, 0xFF, (size_t) nq * QSA_TOP * sizeof(uint16_t), s);
        if (n_cells) cudaMemsetAsync(n_cells + t_start, 0xFF, (size_t) nq * sizeof(int), s);
        return;
    }
    auto align256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };
    char* base = static_cast<char*>(scratch);
    const size_t kf16_bytes = align256((size_t) n_blocks * 256u);
    const size_t knorm_bytes = align256((size_t) n_blocks * sizeof(float));
    uint32_t* k_f16 = reinterpret_cast<uint32_t*>(base);
    float* k_norm = reinterpret_cast<float*>(base + kf16_bytes);

    // 1. Pre-pack pooled keys ONCE for this chunk/layer
    k_qsa_p9_pack_keys<<<(n_blocks + 7) / 8, 256, 0, s>>>(reinterpret_cast<const __half*>(pooled), g, n_blocks, k_f16, k_norm);

    const size_t key_tot = kf16_bytes + knorm_bytes;
    const size_t avail = (scratch_bytes > key_tot + 65536u) ? (scratch_bytes - key_tot) : 0u;
    const int stride = (n_blocks + 3) & ~3;
    const size_t l2_cap = (size_t) 16 << 20;   // <= 16 MiB S1 stays 100% L2-resident on RTX 5060 Ti (32 MiB L2)!
    const size_t s1_budget = std::min(avail > 16384u ? avail - 16384u : 0u, l2_cap);
    int sub_nb = (int) (s1_budget / ((size_t) stride * sizeof(float)));
    sub_nb = std::max(32, std::min(nq, (sub_nb / QP9_QT) * QP9_QT));
    if (sub_nb > nq) sub_nb = nq;

    float* s1_buf = reinterpret_cast<float*>(base + key_tot);
    const size_t s1_bytes = align256((size_t) sub_nb * stride * sizeof(float));
    float* qc_buf = reinterpret_cast<float*>(base + key_tot + s1_bytes);
    const size_t qc_bytes = align256((size_t) sub_nb * sizeof(float));
    int* qbad_buf = reinterpret_cast<int*>(base + key_tot + s1_bytes + qc_bytes);

    for (int off = 0; off < nq; off += sub_nb) {
        const int cur_nq = std::min(sub_nb, nq - off);
        const int t_sub = t_start + off;
        const int reach = std::min(n_blocks, (pos0_host + t_sub + cur_nq) / QSA_POOL);
        const int qtiles = (cur_nq + QP9_QT - 1) / QP9_QT;
        const int total_btiles = (reach + QP9_NB - 1) / QP9_NB;
        const int target_y = std::max(1, 144 / std::max(1, qtiles));
        const int iter_per_cta = std::max(4, (total_btiles + target_y - 1) / target_y);
        const int bgrid = std::max(1, (total_btiles + iter_per_cta - 1) / iter_per_cta);
        k_qsa_p9_score1<<<dim3(qtiles, bgrid), 128, 0, s>>>(
            k_f16, q, pos0, t_sub, cur_nq, stride, reach, iter_per_cta, s1_buf, qc_buf, qbad_buf);
        k_qsa_p9_fused_emit<<<cur_nq, QRP_T, 0, s>>>(
            k_f16, k_norm, q, pos0, t_sub, s1_buf, qc_buf, qbad_buf, stride, sel_blks, cells, n_cells, card, g.hshard);
    }
}

void qsa_expand_blks_split(const uint16_t* sel_blks, int* cells, int* n_cells, const int* pos0, int C, int card, int hshard, void* st) {
    if (C <= 0) return;
    k_qsa_expand_blks<<<(C + 7) / 8, 256, 0, (cudaStream_t) st>>>(sel_blks, cells, n_cells, pos0, C, card, hshard);
}
#endif

namespace {  // restore kernels.cu outer anonymous namespace
