// QSA: the attention layers' block selection (included by kernels.cu), as llama.cpp's qwen4exp graph builds it.
// Blocks of QSA_POOL positions in order; a block's key is the mean of its members' raw indexer keys, RMS-normed and
// rotated to its first member's position, kept in f16 (the cache type). A row at position p sees the complete
// blocks [0, (p + 1) / 4) and always attends its tail, the last (p + 1) % 4 positions; it scores the visible blocks
// with its indexer query (4 heads, each RMS-normed and rotated to p): sum over heads of relu(q_h . k) / sqrt(128),
// and keeps the QSA_TOP highest (the lower block on a tie; llama.cpp's CUDA top-k takes tied blocks in atomic order,
// so any choice among exact ties is one it can make). With QSA_TOP or fewer visible blocks every block is kept: the
// attention is dense. Every card computes the same selection from the same inputs.
namespace {

constexpr int QSA_POOL = 4, QSA_TOP = QSA_TOP_K / QSA_POOL, QSA_DIM = QSA_KEY, QSA_ROT = NROT;
static_assert(QSA_DIM % 16 == 0 && QSA_ROT <= QSA_DIM && QSA_TOP_K % QSA_POOL == 0,
              "the score tiles take QSA_DIM in sixteens, the rotary must fit a key, and top_k must divide into whole pools");
constexpr int QSA_ROWS = QSA_HEADS * QSA_DIM + QSA_DIM;   // the projection's rows: q (QSA_HEADS heads), then k

constexpr int QSA_MAXSEL = QSA_TOP * QSA_POOL + QSA_POOL - 1;

__device__ __forceinline__ float bf16f(uint16_t h) { return __uint_as_float((unsigned) h << 16); }

// y[t][r] = W_r . x[t] for the QSA_ROWS rows (r < QSA_HEADS * QSA_DIM: wq row r, else wk row r - that many), bf16 weights,
// f32 activations; a warp per row
template <int T>
__global__ void __launch_bounds__(256) k_idx_proj(const uint16_t* __restrict__ wq, const uint16_t* __restrict__ wk,
                                                 const float* __restrict__ x, float* __restrict__ y) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r = blockIdx.x * 8 + warp;
    if (r >= QSA_ROWS) return;
    const uint16_t* w = r < QSA_HEADS * QSA_DIM ? wq + (size_t) r * N : wk + (size_t) (r - QSA_HEADS * QSA_DIM) * N;
    float acc[T] = {};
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

// k_idx_prep and k_idx_pool in one launch: parts 0 .. QSA_HEADS as k_idx_prep's, part QSA_HEADS + 1 k_idx_pool's, which
// takes the window's own raw keys from y (rounded to f16 as the ring holds them) and the earlier ones from the ring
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

// 1-scan SMEM indexer scoring: groups up to QSA_SC_MAXG contiguous rows sharing a page table (all T rows in single-seq
// decode/verify, or each lane's contiguous rows in batched verify_rows/draft_batch), stages their queries once in SMEM,
// and partitions blockIdx.x's 256 pooled keys across the group's gridDim.y CTAs so every pooled key is read from HBM
// once with coalesced 128-bit uint4 loads while preserving the exact sequential FP32 FMA order (0-ULP bit-exact).
constexpr int QSA_SC_MAXG = 8;
constexpr int QSA_SC_QLD  = QSA_DIM + 2;   // 130 floats: 8-byte aligned, bank-conflict-free LDS.64 across 8 (slot,h) lanes
constexpr int QSA_SC_KT   = 32;            // pooled keys per SMEM tile for G >= 2 (8 threads/key)
constexpr int QSA_SC_KT1  = 64;            // pooled keys per SMEM tile for G == 1 (4 threads/key)
constexpr int QSA_SC_K4   = QSA_DIM / 8;   // 16 uint4s per 128-half pooled key
static_assert(QSA_DIM == 128 && QSA_HEADS == 4 && QSA_SC_QLD % 2 == 0,
              "k_idx_score assumes QSA_DIM == 128, QSA_HEADS == 4, and even SMEM query stride");

struct QsaScoreMulti {
    float qs[QSA_SC_MAXG * QSA_HEADS][QSA_SC_QLD];   // 8 * 4 * 130 * 4 B = 16,640 B (multiple of 16 B)
    unsigned ks[QSA_SC_KT][QSA_SC_K4 * 4];           // 32 * 16 * 16 B    =  8,192 B (XOR-swizzled uint4s)
};
struct QsaScoreSingle {
    float qs[QSA_HEADS][QSA_SC_QLD];                 // 1 * 4 * 130 * 4 B =  2,080 B (multiple of 16 B)
    unsigned ks[QSA_SC_KT1][QSA_SC_K4 * 4];          // 64 * 16 * 16 B    = 16,384 B (XOR-swizzled uint4s)
};
union QsaScoreSmem {
    QsaScoreMulti multi;                             // 24,832 B
    QsaScoreSingle single;                           // 18,464 B
};
static_assert(sizeof(QsaScoreSmem) + QSA_SC_MAXG * sizeof(int) <= 48 * 1024,
              "k_idx_score static SMEM must fit within 48 KB");
static_assert((sizeof(float) * QSA_SC_MAXG * QSA_HEADS * QSA_SC_QLD) % 16 == 0 &&
              (sizeof(float) * QSA_HEADS * QSA_SC_QLD) % 16 == 0,
              "k_idx_score SMEM key tiles must be 16-byte aligned");

template <int NR>
__device__ __forceinline__ void qsa_dot_nr(const uint4* __restrict__ ks_row, int kid,
                                           const float qs[][QSA_SC_QLD], int slot, int h, int G, float d[4]) {
    const int qr0 = slot * QSA_HEADS + h;
    // For odd G (3, 5, 7) and slot == 1, the last iteration r = slot + 2 * (NR - 1) == G is out of range;
    // clamp its SMEM read to row h (valid, aligned; its accumulator is ignored during writeback).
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

// scores[t][j] for the visible blocks j of rows with more than QSA_TOP of them
__global__ void __launch_bounds__(256) k_idx_score(const float* __restrict__ q, const __half* __restrict__ pooled, KvPages g,
                                                   float* __restrict__ scores, int max_pools, const int* pos0p, LaneRows lr) {
    const int T = (int) gridDim.y;
    const int t_blk = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;

    // Partition [0, T) into contiguous same-page-table runs, then chunks of at most QSA_SC_MAXG rows.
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
    const int G = c1 - c0;          // 1 .. QSA_SC_MAXG
    const int rank = t_blk - c0;    // 0 .. G - 1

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
    const int base_j = (int) blockIdx.x * 256;
    if (nv_max == 0 || base_j >= nv_max) return;

    g = row_pages(g, lr, c0);

    __shared__ __align__(16) QsaScoreSmem smem;
    __shared__ int nv_s[QSA_SC_MAXG];

    const float w = rsqrtf((float) QSA_DIM);
    const int kc = tid & 15;        // 0 .. 15 (uint4 index within a 128-half pooled key)
    const int k0 = tid >> 4;        // 0 .. 15 (key offset within a 16-key half-tile)

    if (G == 1) {
        // Single-row path: stage 1 query (4 heads) and stream 4 tiles of 64 pooled keys with coalesced uint4 loads
        const float4* q4 = reinterpret_cast<const float4*>(q + (size_t) c0 * QSA_HEADS * QSA_DIM);
        if (tid < QSA_HEADS * (QSA_DIM / 4)) {
            const int qr = tid / (QSA_DIM / 4);
            const int q4c = tid % (QSA_DIM / 4);
            const float4 v = q4[tid];
            float* dst = &smem.single.qs[qr][q4c * 4];
            dst[0] = v.x;
            dst[1] = v.y;
            dst[2] = v.z;
            dst[3] = v.w;
        }
        __syncthreads();

        const int kid = tid >> 2;   // 0 .. 63
        const int h = tid & 3;      // 0 .. 3
        const int swz = kid & 7;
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
            if (tile + 1 < 256 / QSA_SC_KT1) __syncthreads();
        }
        return;
    }

    // Multi-row path (2 <= G <= 8): partition the 8 tiles of 32 pooled keys across the G CTAs in this group
    const int tile_lo = (rank * (256 / QSA_SC_KT)) / G;
    const int tile_hi = ((rank + 1) * (256 / QSA_SC_KT)) / G;
    if (base_j + tile_lo * QSA_SC_KT >= nv_max) return;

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
        dst[0] = v.x;
        dst[1] = v.y;
        dst[2] = v.z;
        dst[3] = v.w;
    }
    __syncthreads();

    const int kid = tid >> 3;          // 0 .. 31 (key within the 32-key SMEM tile)
    const int sub = tid & 7;           // 0 .. 7  (8 threads per key: 2 row-slots x 4 heads)
    const int h = sub & 3;             // 0 .. 3  (head)
    const int slot = sub >> 2;         // 0 .. 1  (even / odd rows)
    const int n_iter = (G + 1) >> 1;   // 1 .. 4  (CTA-uniform)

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
        if (tile + 1 < tile_hi) __syncthreads();
    }
}

// the same for a prompt's rows on the tensor cores: a block takes 16 rows (their 4 heads: 64 rows of q, in f16 high and
// low halves) against 64 blocks' keys (f16 already), f32 accumulation; each key is read once per 16 rows instead of once
// per row. Columns past a row's visible blocks get scores too (the select reads only the visible ones)
constexpr int QSC_ROWS = 16, QSC_KEYS = 64, QSC_LD = QSA_DIM + 8, QSC_SLD = 16 + 4;
__global__ void __launch_bounds__(256) k_idx_score_tc(const float* __restrict__ q, const __half* __restrict__ pooled, KvPages g,
                                                      float* __restrict__ scores, int max_pools, const int* pos0p, int T) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    const int t0 = blockIdx.y * QSC_ROWS, j0 = blockIdx.x * QSC_KEYS, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int tl = min(T, t0 + QSC_ROWS) - 1;   // the block's last row sees the most blocks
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
    // 16 output tiles (4 of rows x 4 of keys); warp w takes row tile w / 2, key tiles 2 (w % 2) and 2 (w % 2) + 1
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
            wmma::load_matrix_sync(fb, pooled + kvp_block(g, jt) + d0, QSA_DIM);   // 16 blocks never cross a page (48)
            wmma::load_matrix_sync(fa, &qh[rt * 16][d0], QSC_LD);
            wmma::mma_sync(fs, fa, fb, fs);
            wmma::load_matrix_sync(fa, &ql[rt * 16][d0], QSC_LD);
            wmma::mma_sync(fs, fa, fb, fs);
        }
        wmma::store_matrix_sync(&st[warp][0][0], fs, QSC_SLD, wmma::mem_row_major);
        __syncwarp();
        // the tile's 4 rows x 16 keys: the heads' relus summed in k_idx_score's order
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

// row t's attended positions on this card (block j owned by card kv_card(j)), as local indices kv_local_block(j) * 4 + p % 4, ascending,
// into cells[t] (n_cells[t] of them), or n_cells[t] = -1 when every visible block is kept (dense). A block per row: a radix select of the QSA_TOP-th highest score (scores >= 0: their bits
// order as unsigned), then the blocks above it and the first ties by index, in index order, then the tail.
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
    unsigned prefix = 0, mask = 0, want = QSA_TOP;   // find the want-th largest among keys matching prefix on mask
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = tid; b < 256; b += QSA_SEL_THREADS) hist[b] = 0;
        __syncthreads();
        // a warp's keys of one bin counted with one atomic (scores share their high bits: per key, the first pass's
        // atomics all hit two or three bins and queue)
        for (int j0 = 0; j0 < nv; j0 += QSA_SEL_THREADS) {
            const int j = j0 + tid;
            const unsigned k = j < nv ? key[j] : 0u;
            const bool in = j < nv && (k & mask) == prefix;
            const unsigned bin = in ? (k >> shift) & 255u : 256u;
#if FNX_HIP
            const unsigned peers = (unsigned) __match_any_sync(0xffffffffull, bin);   // HIP wants a 64-bit mask (wave32: the high half is empty)
            if (in && (tid & 31) == __ffs(peers) - 1) atomicAdd(&hist[bin], (unsigned) __popc(peers));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
            if (in) atomicAdd(&hist[bin], 1u);
#else
            const unsigned peers = __match_any_sync(0xffffffffu, bin);
            if (in && (tid & 31) == __ffs(peers) - 1) atomicAdd(&hist[bin], (unsigned) __popc(peers));
#endif
        }
        __syncthreads();
        if (tid < 32) {   // the highest bin b > 0 where the count from 255 down reaches want, else 0; acc: the count above b
            const int lane = tid, hi = 255 - 8 * lane;   // lane l: bins hi .. hi - 7
            unsigned own = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) own += hist[hi - i];
            unsigned before = own;   // inclusive scan over the lanes (higher bins first), then exclusive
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
                    if (bb == 0 || acc + hist[bb] >= want) {
                        b = bb;
                        break;
                    }
                    acc += hist[bb];
                }
                prefix_s = prefix | ((unsigned) b << shift);
                want_s = want - acc;
            }
        }
        __syncthreads();
        prefix = prefix_s;
        want = want_s;
        mask |= 255u << shift;
        __syncthreads();
    }
    // prefix: the threshold key; `want` ties at it are kept (the first by index). Contiguous chunks per thread
    const unsigned thr = prefix;
    const int chunk = (nv + QSA_SEL_THREADS - 1) / QSA_SEL_THREADS, j0 = min(nv, tid * chunk), j1 = min(nv, j0 + chunk);
    int n_gt = 0, n_eq = 0;
    for (int j = j0; j < j1; ++j) {
        const unsigned k = key[j];
        n_gt += k > thr;
        n_eq += k == thr;
    }
    __shared__ int s_gt[QSA_SEL_THREADS], s_eq[QSA_SEL_THREADS];
    s_gt[tid] = n_gt;
    s_eq[tid] = n_eq;
    __syncthreads();
    // exclusive scans (Hillis-Steele over the block)
    for (int o = 1; o < QSA_SEL_THREADS; o <<= 1) {
        const int a = tid >= o ? s_gt[tid - o] : 0, e = tid >= o ? s_eq[tid - o] : 0;
        __syncthreads();
        s_gt[tid] += a;
        s_eq[tid] += e;
        __syncthreads();
    }
    // which blocks of the chunk are taken (ties: the first `want` by index), then how many of them this card owns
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
    int out = s_gt[tid] - own;   // owned selected blocks before this chunk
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
    if (tid == QSA_SEL_THREADS - 1) {   // the last chunk's thread: `out` is the card's selected-block count
        int n = out * QSA_POOL;
        const int jt = p / QSA_POOL;   // the tail's block (incomplete)
        if (hshard || kv_card(jt) == card) {
            const int ljt = hshard ? jt : kv_local_block(jt);
            for (int m = 0; m < n_tail; ++m) row[n++] = ljt * QSA_POOL + (p - n_tail + 1 + m) % QSA_POOL;
        }
        n_cells[t] = n;
    }
}

}  // namespace
