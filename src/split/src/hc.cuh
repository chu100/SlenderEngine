// The hyper-connection read (build_hc_mix) in one launch of H_NS * H_RG = 80 blocks' work, with two grid barriers
// (included by kernels.cu). The Q8_0 mixes run on int8 activations with dp4a, as llama.cpp's CUDA path quantizes a
// Q8_0 matmul's input to q8_1.
//   down:   block (slice s of 512 columns, row group): R' = R + bo * 2 sigmoid(inj / HC) for the slice, xs = R' * w_norm,
//           its square sums, xs as int8 per 32; partial dots of the slice for the group's rows (the down rows, then the
//           four inject rows in bf16 on xs itself). Then the block issues its up weights' loads.
//   reduce: (after the first barrier) one warp per 32 rows of lo and token: rs per stream from the slices' square sums,
//           lo = silu(rs-weighted sum of the slices' partials / HC) as int8 per 32; the inject rows likewise.
//   up:     (after the second barrier) block b = 32 columns: every stream's up row of each column . lo, then
//           mixed = mean_c xn_c * sigmoid(.), R <- R' when a write was folded in, mixed as q8_1 when asked.
// The barriers need every block of the grid resident at once: the grid is one block per SM, up to 80 (hc_prepare), and a
// block of a card with fewer SMs (a 72-SM PG500-216) takes the down and up parts of 80 / SMs of them in turn, each the
// same sums in the same order, so the same bits. Nothing else may run on the card during a read (the engine's
// second-stream branches fork after it). A barrier that waits too long sets bit 4 of err.
namespace {

#if FNX_QWEN4
// Qwen4-35B-A3B (N=2048, D=8192, LR=256, HC=4): 16 slices x 2 row groups = 32 blocks -> 32 * 64 = 2048 = N
// Fits 36-SM RTX 5060 Ti (and 60-SM RTX 4070 Ti) in a single resident grid (WALK=false) with zero serial double-pass!
constexpr int H_SL = 512, H_NS = D / H_SL, H_SPS = N / H_SL, H_RPG = 130;
constexpr int H_ROWS = LR + HC, H_RG = (H_ROWS + H_RPG - 1) / H_RPG;
constexpr int H_TPRD = 4, H_DT = (H_RPG * H_TPRD + 31) / 32 * 32, H_BLOCKS = H_NS * H_RG;
// up: 64 columns per block, H_TPRU = 8 lanes per column; lane b < LR / 32 (= 8) takes lo's 32-value block b
constexpr int H_UPC = 64, H_TPRU = 8, H_UB = LR / 32;
#else
// row groups of 96 rows: lo's quantization blocks (32 rows) never straddle two groups
constexpr int H_SL = 512, H_NS = D / H_SL, H_SPS = N / H_SL, H_RPG = 96;
constexpr int H_ROWS = LR + HC, H_RG = (H_ROWS + H_RPG - 1) / H_RPG;
static_assert(H_RPG % 32 == 0, "lo blocks inside a group");
constexpr int H_TPRD = 8, H_DT = (H_RPG * H_TPRD + 31) / 32 * 32, H_BLOCKS = H_NS * H_RG;
// up: 32 columns per block, H_TPRU lanes per column; lane b < LR / 32 takes lo's 32-value block b
constexpr int H_UPC = 32, H_TPRU = 16, H_UB = LR / 32;
#endif
static_assert(H_BLOCKS * H_UPC == N, "one up block per down block");
static_assert(H_UPC * H_TPRU <= H_DT && H_UB <= H_TPRU, "the up lanes");
// the grid barrier's counter runs modulo hc_bar_mod(g), a multiple of the grid size g, so every barrier's g arrivals
// stay in one generation [k * g, (k + 1) * g) across the wrap
__host__ __device__ constexpr unsigned hc_bar_mod(unsigned g) { return 0xffffffffu / g * g; }

struct HcArgs {
    float* R;
    const float* bo;
    const float* inj_prev;
    const float* w_norm;
    Q8S w_down;
    Q8S w_up;
    const uint16_t* w_inj;
    float eps;
    float* mixed;
    float* inject;
    float* part;   // [H_NS][T][H_ROWS]
    float* ssp;    // [T][H_NS]: the slices' square sums
    int8_t* loq;   // [T][LR]: lo as int8 per 32
    float* lod;    // [T][LR / 32]: their scales
    unsigned* bar;       // the grid barrier's counter (modulo hc_bar_mod(grid))
    unsigned* err;       // bit 4: a barrier timed out
    block_q8_1* q8;      // mixed as q8_1 too, or null
    int8_t* tq = nullptr;   // and its split twin, or null
    float* td = nullptr;
};

__device__ __forceinline__ float rprime(const HcArgs& a, int t, int c, int i) {
    float r = a.R[(size_t) t * D + c * N + i];
    if (a.bo) r = fmaf(a.bo[(size_t) t * N + i], 2.0f * sigm(a.inj_prev[t * HC + c] / (float) HC), r);
    return r;
}

// 8 int8 weights (uint2) . 8 int8 activations (two ints)
__device__ __forceinline__ int dot8i(const uint2 w, const int2 x) { return fnx_dp4a((int) w.y, x.y, fnx_dp4a((int) w.x, x.x, 0)); }

// 16 int8 weights (uint4) . 16 int8 activations (int4)
__device__ __forceinline__ int dot16i(const uint4 w, const int4 x) {
    int s = fnx_dp4a((int) w.x, x.x, 0);
    s = fnx_dp4a((int) w.y, x.y, s);
    s = fnx_dp4a((int) w.z, x.z, s);
    return fnx_dp4a((int) w.w, x.w, s);
}

// one warp quantizes one 32-value block: lane i's value v -> q[i], the block's scale -> *d (lane 0)
__device__ __forceinline__ void q8_block(float v, int8_t* q, float* d) {
    const float amax = wmax(fabsf(v));
    const float sc = amax / 127.0f;
    q[threadIdx.x & 31] = amax == 0.0f ? 0 : (int8_t) roundf(v / sc);
    if ((threadIdx.x & 31) == 0) *d = sc;
}

// every block of the grid gets here before any goes on (the counter grows by the grid size g per barrier, modulo
// hc_bar_mod(g)). The block's last thread arrives and waits until the counter has left its barrier's generation: it is
// then 1 to 2 * g - 1 past the generation's start, as no block can pass the next barrier before this one does. A fence
// waits for the thread's own loads too, and that thread loads no up weights
__device__ __forceinline__ void grid_sync(unsigned* bar, unsigned* err, unsigned g) {
    __syncthreads();
    if (threadIdx.x == blockDim.x - 1) {
        __threadfence();
        const unsigned mod = hc_bar_mod(g);
        const unsigned old = atomicInc(bar, mod - 1u), base = old - old % g;
        const long long t0 = clock64();
        int spin = 0;
        for (;;) {
            const unsigned cur = *(volatile unsigned*) bar;
            if ((cur >= base ? cur - base : cur + (mod - base)) >= g) break;
            if (clock64() - t0 > 2000000000LL) {
                atomicOr(err, 4u);
                break;
            }
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
            if (++spin > 64) __nanosleep(32);
#else
            ++spin;
#endif
        }
        __threadfence();
    }
    __syncthreads();
}

// rs for token k, stream c: 1 / sqrt(mean of R'^2 over the stream + eps), from the slices' square sums
__device__ __forceinline__ float rs_of(const HcArgs& a, int k, int c) {
    float v = 0.f;
    for (int ss = 0; ss < H_SPS; ++ss) v += __ldcg(a.ssp + (size_t) k * H_NS + c * H_SPS + ss);
    return rsqrtf(v / (float) N + a.eps);
}

// the up part's arrays (after the second barrier) in the down part's xs (done before the first): 16 rows fit 48 KB
template <int T> struct HcUp {
    int8_t lq[T][LR];
    float ld[T][LR / 32];
    float rs[T][HC];
    float ms[T][H_UPC];
    float gs[T][HC][H_UPC];
};

// ONE: one grid barrier instead of two: after it every block makes the whole of lo itself (the same sums in the same
// order, so the same bits) from the slices' partials in L2, and block 0 the inject rows; ~T * 77 KB of L2 reads a block,
// so for small windows only
// WALK: the grid is short of H_BLOCKS and each block takes the shares vb = blockIdx.x + k * gridDim.x in turn; else
// vb = blockIdx.x alone, without the loops (the walk costs a register over the 79 of 80 SMs' form, and a stack slot at
// T = 15)
template <int T, bool ONE, bool WALK>
__global__ void __launch_bounds__(H_DT, 1) k_hc(HcArgs a) {
    static_assert(sizeof(HcUp<T>) <= sizeof(float) * T * H_SL && LR % 16 == 0, "the up part's arrays inside xs, aligned");
    __shared__ __align__(16) float xs[T][H_SL];
    __shared__ __align__(16) int8_t xq[T][H_SL];
    __shared__ float xd[T][H_SL / 32];
    __shared__ float red[T][H_DT / 32];
    HcUp<T>& up = *reinterpret_cast<HcUp<T>*>(&xs[0][0]);
    auto& lq = up.lq;
    auto& ld = up.ld;
    auto& rs = up.rs;
    auto& ms = up.ms;
    auto& gs = up.gs;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const unsigned grid = WALK ? gridDim.x : (unsigned) H_BLOCKS;
    // ---------------- down, for each of the block's shares vb
    int vb = blockIdx.x;
    do {
    if (vb != blockIdx.x) __syncthreads();   // the last share's dots are done with xs / xq / xd
    const int s = vb / H_RG, grp = vb % H_RG;
    const int col0 = s * H_SL, c = col0 / N, i0 = col0 - c * N;
    // thread t < H_SL takes column t of every row, the rows' loads side by side (a row at a time, each cost a memory
    // latency: T of them on the group-0 blocks, which the others then waited for at the first barrier)
    static_assert(H_SL <= H_DT, "a thread per column");
    {
        float r[T];
        if (t < H_SL) {
            const float wn = a.w_norm[col0 + t];
#pragma unroll
            for (int k = 0; k < T; ++k) r[k] = rprime(a, k, c, i0 + t);
#pragma unroll
            for (int k = 0; k < T; ++k) xs[k][t] = r[k] * wn;
        }
        if (grp == 0) {
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float v = wsum(t < H_SL ? r[k] * r[k] : 0.f);
                if (lane == 0) red[k][warp] = v;
            }
        }
    }
    __syncthreads();
    if (grp == 0 && t < T) {
        float v = 0.f;
        for (int w = 0; w < H_DT / 32; ++w) v += red[t][w];
        a.ssp[(size_t) t * H_NS + s] = v;
    }
    for (int q = warp; q < T * (H_SL / 32); q += H_DT / 32) {
        const int k = q / (H_SL / 32), blk = q % (H_SL / 32);
        q8_block(xs[k][blk * 32 + lane], &xq[k][blk * 32], &xd[k][blk]);
    }
    __syncthreads();
    {
        constexpr int NQ = H_SL / 8 / H_TPRD;
        const int j = t % H_TPRD, row = grp * H_RPG + t / H_TPRD;
        const int nrows = a.w_inj ? H_ROWS : LR;
        const bool live = t / H_TPRD < H_RPG && row < nrows;
        const int rr = live ? row : 0;
        // Stream weights chunk-by-chunk across all T rows in registers: keeps identical q=0..NQ-1
        // summation order (0-ULP bit-exact) while eliminating u[NQ]/sc[NQ] local-memory register spills.
        if (rr < LR) {
            const uint2* w2 = reinterpret_cast<const uint2*>(a.w_down.q + (size_t) rr * D + col0);
            const uint16_t* wd = a.w_down.d + ((size_t) rr * D + col0) / 32;
            float acc[T];
#pragma unroll
            for (int k = 0; k < T; ++k) acc[k] = 0.f;
#pragma unroll 2
            for (int q = 0; q < NQ; ++q) {
                const int ch = q * H_TPRD + j;
                const uint2 u = __ldg(w2 + ch);
                const float sc = f16(__ldg(wd + (ch >> 2)));
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    acc[k] = fmaf(sc * xd[k][ch >> 2], (float) dot8i(u, *reinterpret_cast<const int2*>(&xq[k][ch * 8])), acc[k]);
                }
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                float v = acc[k];
                for (int o = 1; o < H_TPRD; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (live && j == 0) a.part[((size_t) s * T + k) * H_ROWS + row] = v;
            }
        } else {
            const uint4* w4 = reinterpret_cast<const uint4*>(a.w_inj + (size_t) (rr - LR) * D + col0);
            float acc[T];
#pragma unroll
            for (int k = 0; k < T; ++k) acc[k] = 0.f;
#pragma unroll 1
            for (int q = 0; q < NQ; ++q) {
                const int ch = q * H_TPRD + j;
                const uint4 u = __ldg(w4 + ch);
                const uint16_t* hh = reinterpret_cast<const uint16_t*>(&u);
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float4 x0 = *reinterpret_cast<const float4*>(&xs[k][ch * 8]);
                    const float4 x1 = *reinterpret_cast<const float4*>(&xs[k][ch * 8 + 4]);
                    acc[k] += bf(hh[0]) * x0.x + bf(hh[1]) * x0.y + bf(hh[2]) * x0.z + bf(hh[3]) * x0.w + bf(hh[4]) * x1.x +
                              bf(hh[5]) * x1.y + bf(hh[6]) * x1.z + bf(hh[7]) * x1.w;
                }
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                float v = acc[k];
                for (int o = 1; o < H_TPRD; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (live && j == 0) a.part[((size_t) s * T + k) * H_ROWS + row] = v;
            }
        }
    }
    } while (WALK && (vb += grid) < H_BLOCKS);
    // the up weights of share vb's 32 columns: lane uj < H_UB of column udd takes block uj of each stream's row. The
    // block's first share's are in flight through the reduction (nothing reads them before the barrier, so nothing
    // waits for them); a later share's load after the last share's up part
    const int uj = t % H_TPRU, udd = t / H_TPRU;
    const bool ulive = t < H_UPC * H_TPRU && uj < H_UB;
    static_assert(H_UPC * H_TPRU < H_DT, "the block's last thread has no up lane (it runs the grid barrier)");
    uint4 wq[HC][2] = {};
    uint16_t wsh[HC] = {};
    const auto load_up = [&](int vb) {
        if (ulive)
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                const size_t urow = (size_t) cc * N + vb * H_UPC + udd;
                const uint4* wp = reinterpret_cast<const uint4*>(a.w_up.q + urow * LR + uj * 32);
                wq[cc][0] = __ldg(wp);
                wq[cc][1] = __ldg(wp + 1);
                wsh[cc] = __ldg(a.w_up.d + urow * (LR / 32) + uj);
            }
    };
    load_up(blockIdx.x);
    grid_sync(a.bar, a.err, grid);
    if constexpr (ONE) {
        // ---------------- reduce, in every block: rs, then lo per (token k, lo block b) a warp into lq / ld
        if (t < T * HC) rs[t / HC][t % HC] = rs_of(a, t / HC, t % HC);
        __syncthreads();
        for (int it = warp; it < T * (LR / 32); it += H_DT / 32) {
            const int k = it / (LR / 32), r = (it % (LR / 32)) * 32 + lane;
            float pv[H_NS];
#pragma unroll
            for (int q = 0; q < H_NS; ++q) pv[q] = __ldcg(a.part + ((size_t) q * T + k) * H_ROWS + r);
            float sum = 0.f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                float p = 0.f;
#pragma unroll
                for (int ss = 0; ss < H_SPS; ++ss) p += pv[cc * H_SPS + ss];
                sum = fmaf(rs[k][cc], p, sum);
            }
            q8_block(silu_(sum / (float) HC), &lq[k][r & ~31], &ld[k][r / 32]);
        }
        if (blockIdx.x == 0 && a.w_inj && warp < T && lane < HC) {
            const int k = warp, r = LR + lane;
            float pv[H_NS];
#pragma unroll
            for (int q = 0; q < H_NS; ++q) pv[q] = __ldcg(a.part + ((size_t) q * T + k) * H_ROWS + r);
            float sum = 0.f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                float p = 0.f;
#pragma unroll
                for (int ss = 0; ss < H_SPS; ++ss) p += pv[cc * H_SPS + ss];
                sum = fmaf(rs[k][cc], p, sum);
            }
            a.inject[k * HC + lane] = sum;
        }
        __syncthreads();
    } else {
    // ---------------- reduce: item (token k, lo block b) per warp, then each token's inject rows
    {
        constexpr int ITEMS = T * (LR / 32) + T;
        for (int it = blockIdx.x * (H_DT / 32) + warp; it < ITEMS; it += grid * (H_DT / 32)) {
            const bool inj_item = it >= T * (LR / 32);
            const int k = inj_item ? it - T * (LR / 32) : it / (LR / 32);
            // every lane runs the same path (q8_block shuffles across the warp); only an inject item's first HC lanes
            // have a row
            const bool active = !inj_item || (a.w_inj && lane < HC);
            const int r = !active ? 0 : inj_item ? LR + lane : (it % (LR / 32)) * 32 + lane;
            float pv[H_NS];
#pragma unroll
            for (int q = 0; q < H_NS; ++q) pv[q] = __ldcg(a.part + ((size_t) q * T + k) * H_ROWS + r);
            float sum = 0.f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                float p = 0.f;
#pragma unroll
                for (int ss = 0; ss < H_SPS; ++ss) p += pv[cc * H_SPS + ss];
                sum = fmaf(rs_of(a, k, cc), p, sum);
            }
            if (inj_item) {
                if (active) a.inject[k * HC + lane] = sum;
            } else q8_block(silu_(sum / (float) HC), a.loq + k * LR + (r & ~31), a.lod + k * (LR / 32) + r / 32);
        }
    }
    grid_sync(a.bar, a.err, grid);
    // ---------------- up
    if (t < T * HC) rs[t / HC][t % HC] = rs_of(a, t / HC, t % HC);
    for (int e = t; e < T * LR / 4; e += H_DT) reinterpret_cast<int*>(&lq[0][0])[e] = __ldcg(reinterpret_cast<const int*>(a.loq) + e);
    for (int e = t; e < T * (LR / 32); e += H_DT) ld[e / (LR / 32)][e % (LR / 32)] = __ldcg(a.lod + e);
    __syncthreads();
    }
    // ---------------- up, share vb = 32 columns b
    vb = blockIdx.x;
    do {
    if (vb != blockIdx.x) {
        __syncthreads();   // the last share is done with gs / ms
        load_up(vb);
    }
    float wsc[HC];
#pragma unroll
    for (int cc = 0; cc < HC; ++cc) wsc[cc] = ulive ? f16(wsh[cc]) : 0.f;
    // one pass per row k, rolled (see the down part): the lane's block of lo against its block of each stream's row
#pragma unroll 1
    for (int k = 0; k < T; ++k) {
        const int4* xp = reinterpret_cast<const int4*>(&lq[k][(ulive ? uj : 0) * 32]);
        const int4 x0 = xp[0], x1 = xp[1];
        const float dl = ld[k][ulive ? uj : 0];
        float acc[HC];
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) {
            const uint4 w0 = wq[cc][0], w1 = wq[cc][1];
            int sacc = fnx_dp4a((int) w0.x, x0.x, 0);
            sacc = fnx_dp4a((int) w0.y, x0.y, sacc);
            sacc = fnx_dp4a((int) w0.z, x0.z, sacc);
            sacc = fnx_dp4a((int) w0.w, x0.w, sacc);
            sacc = fnx_dp4a((int) w1.x, x1.x, sacc);
            sacc = fnx_dp4a((int) w1.y, x1.y, sacc);
            sacc = fnx_dp4a((int) w1.z, x1.z, sacc);
            sacc = fnx_dp4a((int) w1.w, x1.w, sacc);
            acc[cc] = wsc[cc] * dl * (float) sacc;
        }
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) {
#pragma unroll
            for (int o = 1; o < H_TPRU; o <<= 1) acc[cc] += __shfl_xor_sync(0xffffffffu, acc[cc], o);
            if (t < H_UPC * H_TPRU && uj == 0) gs[k][cc][udd] = acc[cc];   // the sigmoid below, once per element on
        }                                                                      // every lane (here a warp issued it for 2)
    }
    __syncthreads();
    // item (k, c, col): this block's 32 columns of stream c, row k, coalesced along the columns
    const int b = vb;
    for (int e = t; e < T * HC * H_UPC; e += H_DT) {
        const int col = e % H_UPC, cc = (e / H_UPC) % HC, k = e / (H_UPC * HC), dc = b * H_UPC + col;
        const float rv = rprime(a, k, cc, dc);
        if (a.bo) a.R[(size_t) k * D + cc * N + dc] = rv;
        gs[k][cc][col] = sigm(gs[k][cc][col]) * (rv * a.w_norm[cc * N + dc] * rs[k][cc]);
    }
    __syncthreads();
    for (int e = t; e < T * H_UPC; e += H_DT) {
        const int col = e % H_UPC, k = e / H_UPC;
        const float sum = (gs[k][0][col] + gs[k][1][col] + gs[k][2][col] + gs[k][3][col]) / (float) HC;
        a.mixed[(size_t) k * N + b * H_UPC + col] = sum;
        ms[k][col] = sum;
    }
    if (!a.q8) continue;
    __syncthreads();
    static_assert(H_UPC % 32 == 0, "q8_1 blocks per up block");
    constexpr int UQ = H_UPC / 32;
    for (int qi = warp; qi < T * UQ; qi += H_DT / 32) {
        const int k = qi / UQ, sub = qi % UQ;
        const float xi = ms[k][sub * 32 + lane];
        const float amax = wmax(fabsf(xi)), sm = wsum(xi);
        const float dq = amax / 127.0f;
        const int gb = b * UQ + sub;
        block_q8_1& yq = a.q8[(size_t) k * (N / 32) + gb];
        const int8_t qv = amax == 0.0f ? 0 : (int8_t) roundf(xi / dq);
        yq.qs[lane] = qv;
        if (lane == 0) yq.ds = make_half2(__float2half(dq), __float2half(sm));
        if (a.tq) {
            a.tq[(size_t) k * N + gb * 32 + lane] = qv;
            if (lane == 0) a.td[(size_t) k * (N / 32) + gb] = __half2float(__float2half(dq));
        }
    }
    } while (WALK && (vb += grid) < H_BLOCKS);
}

// one: k_hc's one-barrier form (built for windows of up to 8 rows); grid: the card's, from hc_prepare
template <int T> void hc_launch(const HcArgs& a, cudaStream_t st, bool one, int grid) {
    if constexpr (T <= 8) {
        if (one) {
            if (grid < H_BLOCKS) k_hc<T, true, true><<<grid, H_DT, 0, st>>>(a);
            else k_hc<T, true, false><<<grid, H_DT, 0, st>>>(a);
            return;
        }
    }
    if (grid < H_BLOCKS) k_hc<T, false, true><<<grid, H_DT, 0, st>>>(a);
    else k_hc<T, false, false><<<grid, H_DT, 0, st>>>(a);
}

#if FNX_QWEN4
// High-bandwidth Q8S Hyper-Connections kernel v2 (FNX_HC_V2=1 default on Qwen4):
// - 64 blocks x 256 threads (2 blocks/SM across all 36 SMs on RTX 5060 Ti vs 32 blocks / 1 block/SM)
// - Zero float xs[T][512] SMEM (direct warp-quantized xq + register w_inj balanced across all 4 groups)
// - Full 128-byte coalesced uint4 loads (8 threads/row x 16B = 128B cacheline) in both down and up
// - Dual-row ILP in down (for T <= 8) and stream-outer/token-inner in up (zero cross-barrier weight regs, 0 spills)
constexpr int H2_SL = 512, H2_NS = D / H2_SL, H2_SPS = N / H2_SL;
constexpr int H2_RG = HC, H2_RPG = LR / H2_RG;
constexpr int H2_DT = 256, H2_BLOCKS = H2_NS * H2_RG;
constexpr int H2_UPC = N / H2_BLOCKS, H2_TPRU = 8;
static_assert(H2_NS * H2_SL == D && H2_RG * H2_RPG == LR && H2_RG == HC, "hc v2 down geometry");
static_assert(H2_BLOCKS * H2_UPC == N && H2_UPC * H2_TPRU == H2_DT && H2_UPC == 32 && LR == 256, "hc v2 up geometry");
static_assert(H2_NS == H_NS && H2_SL == H_SL, "hc v2 shares scratch layout with hc");

template <int T> struct HcV2Down {
    int8_t xq[T][H2_SL];
    float xd[T][H2_SL / 32];
    float red_ss[T][H2_DT / 32];
    float red_inj[T][H2_DT / 32];
};

template <int T> struct HcV2Up {
    int8_t lq[T][LR];
    float ld[T][LR / 32];
    float rs[T][HC];
    float ms[T][H2_UPC];
    float gs[T][HC][H2_UPC];
};

template <int T, bool ONE, bool WALK>
__global__ void __launch_bounds__(H2_DT, 2) k_hc_v2(HcArgs a) {
    __shared__ __align__(16) union {
        HcV2Down<T> dn;
        HcV2Up<T> up;
    } smem;
    auto& dn = smem.dn;
    auto& up = smem.up;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const unsigned grid = WALK ? gridDim.x : (unsigned) H2_BLOCKS;

    // ---------------- Phase 1: down (16 slices x 4 row groups = 64 blocks)
    int vb = blockIdx.x;
    do {
        if (vb != blockIdx.x) __syncthreads();
        const int s = vb / H2_RG, grp = vb % H2_RG;
        const int col0 = s * H2_SL, c = col0 / N, i0 = col0 - c * N;
        const bool do_inj = (a.w_inj != nullptr);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int col = p * H2_DT + t;
            const int blk = p * (H2_DT / 32) + warp;
            const float wn = __ldg(a.w_norm + col0 + col);
            const float wi = do_inj ? bf(__ldg(a.w_inj + (size_t) grp * D + col0 + col)) : 0.f;
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float rv = rprime(a, k, c, i0 + col);
                if (grp == 0) {
                    const float vs = wsum(rv * rv);
                    if (lane == 0) dn.red_ss[k][warp] = p == 0 ? vs : (dn.red_ss[k][warp] + vs);
                }
                const float xv = rv * wn;
                if (do_inj) {
                    const float vi = wsum(wi * xv);
                    if (lane == 0) dn.red_inj[k][warp] = p == 0 ? vi : (dn.red_inj[k][warp] + vi);
                }
                q8_block(xv, &dn.xq[k][blk * 32], &dn.xd[k][blk]);
            }
        }
        __syncthreads();
        if (grp == 0 && t < T) {
            float v = 0.f;
#pragma unroll
            for (int w = 0; w < H2_DT / 32; ++w) v += dn.red_ss[t][w];
            a.ssp[(size_t) t * H2_NS + s] = v;
        }
        if (do_inj && t < T) {
            float v = 0.f;
#pragma unroll
            for (int w = 0; w < H2_DT / 32; ++w) v += dn.red_inj[t][w];
            a.part[((size_t) s * T + t) * H_ROWS + LR + grp] = v;
        }
        // 64 rows per group: 32 rows in parallel x 8 threads/row (uint4 = 16B -> 128B full cacheline coalesced).
        const int j = t & 7, rlocal = t >> 3;
        const int r0 = grp * H2_RPG + rlocal;
        const int r1 = r0 + 32;
        if constexpr (T <= 8) {
            const uint4* w0 = reinterpret_cast<const uint4*>(a.w_down.q + (size_t) r0 * D + col0);
            const uint4* w1 = reinterpret_cast<const uint4*>(a.w_down.q + (size_t) r1 * D + col0);
            const uint16_t* wd0 = a.w_down.d + ((size_t) r0 * D + col0) / 32;
            const uint16_t* wd1 = a.w_down.d + ((size_t) r1 * D + col0) / 32;
            float acc0[T], acc1[T];
#pragma unroll
            for (int k = 0; k < T; ++k) acc0[k] = 0.f, acc1[k] = 0.f;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int ch = q * 8 + j;
                const int blk = ch >> 1;
                const uint4 u0 = __ldg(w0 + ch);
                const uint4 u1 = __ldg(w1 + ch);
                const float s0 = f16(__ldg(wd0 + blk));
                const float s1 = f16(__ldg(wd1 + blk));
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const int4 xv = *reinterpret_cast<const int4*>(&dn.xq[k][ch * 16]);
                    const float xdk = dn.xd[k][blk];
                    acc0[k] = fmaf(s0 * xdk, (float) dot16i(u0, xv), acc0[k]);
                    acc1[k] = fmaf(s1 * xdk, (float) dot16i(u1, xv), acc1[k]);
                }
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                float v0 = acc0[k], v1 = acc1[k];
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) {
                    v0 += __shfl_xor_sync(0xffffffffu, v0, o);
                    v1 += __shfl_xor_sync(0xffffffffu, v1, o);
                }
                if (j == 0) {
                    a.part[((size_t) s * T + k) * H_ROWS + r0] = v0;
                    a.part[((size_t) s * T + k) * H_ROWS + r1] = v1;
                }
            }
        } else {
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int row = pass == 0 ? r0 : r1;
                const uint4* wp = reinterpret_cast<const uint4*>(a.w_down.q + (size_t) row * D + col0);
                const uint16_t* wd = a.w_down.d + ((size_t) row * D + col0) / 32;
                float acc[T];
#pragma unroll
                for (int k = 0; k < T; ++k) acc[k] = 0.f;
#pragma unroll 2
                for (int q = 0; q < 4; ++q) {
                    const int ch = q * 8 + j;
                    const int blk = ch >> 1;
                    const uint4 u = __ldg(wp + ch);
                    const float sc = f16(__ldg(wd + blk));
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        const int4 xv = *reinterpret_cast<const int4*>(&dn.xq[k][ch * 16]);
                        acc[k] = fmaf(sc * dn.xd[k][blk], (float) dot16i(u, xv), acc[k]);
                    }
                }
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    float v = acc[k];
#pragma unroll
                    for (int o = 1; o < 8; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                    if (j == 0) a.part[((size_t) s * T + k) * H_ROWS + row] = v;
                }
            }
        }
    } while (WALK && (vb += grid) < H2_BLOCKS);

    grid_sync(a.bar, a.err, grid);

    // ---------------- Phase 2: reduce (rs, loq/lod, inject)
    if constexpr (ONE) {
        if (t < T * HC) up.rs[t / HC][t % HC] = rs_of(a, t / HC, t % HC);
        __syncthreads();
        for (int it = warp; it < T * (LR / 32); it += H2_DT / 32) {
            const int k = it / (LR / 32), r = (it % (LR / 32)) * 32 + lane;
            float sum = 0.f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                float p = 0.f;
#pragma unroll
                for (int ss = 0; ss < H2_SPS; ++ss)
                    p += __ldcg(a.part + ((size_t) (cc * H2_SPS + ss) * T + k) * H_ROWS + r);
                sum = fmaf(up.rs[k][cc], p, sum);
            }
            q8_block(silu_(sum / (float) HC), &up.lq[k][r & ~31], &up.ld[k][r / 32]);
        }
        if (blockIdx.x == 0 && a.w_inj && warp < T && lane < HC) {
            const int k = warp, r = LR + lane;
            float sum = 0.f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                float p = 0.f;
#pragma unroll
                for (int ss = 0; ss < H2_SPS; ++ss)
                    p += __ldcg(a.part + ((size_t) (cc * H2_SPS + ss) * T + k) * H_ROWS + r);
                sum = fmaf(up.rs[k][cc], p, sum);
            }
            a.inject[k * HC + lane] = sum;
        }
        __syncthreads();
    } else {
        constexpr int ITEMS = T * (LR / 32) + T;
        for (int it = blockIdx.x * (H2_DT / 32) + warp; it < ITEMS; it += grid * (H2_DT / 32)) {
            const bool inj_item = it >= T * (LR / 32);
            const int k = inj_item ? it - T * (LR / 32) : it / (LR / 32);
            const bool active = !inj_item || (a.w_inj && lane < HC);
            const int r = !active ? 0 : inj_item ? LR + lane : (it % (LR / 32)) * 32 + lane;
            float sum = 0.f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                float p = 0.f;
#pragma unroll
                for (int ss = 0; ss < H2_SPS; ++ss)
                    p += __ldcg(a.part + ((size_t) (cc * H2_SPS + ss) * T + k) * H_ROWS + r);
                sum = fmaf(rs_of(a, k, cc), p, sum);
            }
            if (inj_item) {
                if (active) a.inject[k * HC + lane] = sum;
            } else {
                q8_block(silu_(sum / (float) HC), a.loq + k * LR + (r & ~31), a.lod + k * (LR / 32) + r / 32);
            }
        }
        grid_sync(a.bar, a.err, grid);
        if (t < T * HC) up.rs[t / HC][t % HC] = rs_of(a, t / HC, t % HC);
        for (int e = t; e < T * LR / 4; e += H2_DT)
            reinterpret_cast<int*>(&up.lq[0][0])[e] = __ldcg(reinterpret_cast<const int*>(a.loq) + e);
        for (int e = t; e < T * (LR / 32); e += H2_DT)
            up.ld[e / (LR / 32)][e % (LR / 32)] = __ldcg(a.lod + e);
        __syncthreads();
    }

    // ---------------- Phase 3: up (64 blocks x 32 columns = N, coalesced 128B uint4 loads)
    const int uj = t & 7, udd = t >> 3;
    vb = blockIdx.x;
    do {
        if (vb != blockIdx.x) __syncthreads();
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) {
            const size_t urow = (size_t) cc * N + (size_t) vb * H2_UPC + udd;
            const uint4* wp = reinterpret_cast<const uint4*>(a.w_up.q + urow * LR);
            const uint4 w0 = __ldg(wp + uj);           // bytes [0..127]: 128B coalesced across uj=0..7
            const uint4 w1 = __ldg(wp + 8 + uj);       // bytes [128..255]: 128B coalesced across uj=0..7
            const float sc0 = f16(__ldg(a.w_up.d + urow * (LR / 32) + (uj >> 1)));
            const float sc1 = f16(__ldg(a.w_up.d + urow * (LR / 32) + 4 + (uj >> 1)));
            if constexpr (T <= 8) {
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const int4 x0 = *reinterpret_cast<const int4*>(&up.lq[k][uj * 16]);
                    const int4 x1 = *reinterpret_cast<const int4*>(&up.lq[k][128 + uj * 16]);
                    float v = fmaf(sc0 * up.ld[k][uj >> 1], (float) dot16i(w0, x0),
                                   sc1 * up.ld[k][4 + (uj >> 1)] * (float) dot16i(w1, x1));
#pragma unroll
                    for (int o = 1; o < 8; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                    if (uj == 0) up.gs[k][cc][udd] = v;
                }
            } else {
#pragma unroll 1
                for (int k = 0; k < T; ++k) {
                    const int4 x0 = *reinterpret_cast<const int4*>(&up.lq[k][uj * 16]);
                    const int4 x1 = *reinterpret_cast<const int4*>(&up.lq[k][128 + uj * 16]);
                    float v = fmaf(sc0 * up.ld[k][uj >> 1], (float) dot16i(w0, x0),
                                   sc1 * up.ld[k][4 + (uj >> 1)] * (float) dot16i(w1, x1));
#pragma unroll
                    for (int o = 1; o < 8; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                    if (uj == 0) up.gs[k][cc][udd] = v;
                }
            }
        }
        __syncthreads();
        const int b = vb;
        for (int e = t; e < T * HC * H2_UPC; e += H2_DT) {
            const int col = e & (H2_UPC - 1), cc = (e / H2_UPC) & (HC - 1), k = e / (H2_UPC * HC), dc = b * H2_UPC + col;
            const float rv = rprime(a, k, cc, dc);
            if (a.bo) a.R[(size_t) k * D + cc * N + dc] = rv;
            up.gs[k][cc][col] = sigm(up.gs[k][cc][col]) * (rv * __ldg(a.w_norm + cc * N + dc) * up.rs[k][cc]);
        }
        __syncthreads();
        for (int e = t; e < T * H2_UPC; e += H2_DT) {
            const int col = e & (H2_UPC - 1), k = e / H2_UPC;
            const float sum = (up.gs[k][0][col] + up.gs[k][1][col] + up.gs[k][2][col] + up.gs[k][3][col]) / (float) HC;
            a.mixed[(size_t) k * N + b * H2_UPC + col] = sum;
            up.ms[k][col] = sum;
        }
        if (a.q8) {
            __syncthreads();
            for (int k = warp; k < T; k += H2_DT / 32) {
                const float xi = up.ms[k][lane];
                const float amax = wmax(fabsf(xi)), sm = wsum(xi);
                const float dq = amax / 127.0f;
                block_q8_1& yq = a.q8[(size_t) k * (N / 32) + b];
                const int8_t qv = amax == 0.0f ? 0 : (int8_t) roundf(xi / dq);
                yq.qs[lane] = qv;
                if (lane == 0) yq.ds = make_half2(__float2half(dq), __float2half(sm));
                if (a.tq) {
                    a.tq[(size_t) k * N + b * 32 + lane] = qv;
                    if (lane == 0) a.td[(size_t) k * (N / 32) + b] = __half2float(__float2half(dq));
                }
            }
        }
    } while (WALK && (vb += grid) < H2_BLOCKS);
}

template <int T> void hc_v2_launch(const HcArgs& a, cudaStream_t st, bool one, int grid) {
    if constexpr (T <= 8) {
        if (one) {
            if (grid < H2_BLOCKS) k_hc_v2<T, true, true><<<grid, H2_DT, 0, st>>>(a);
            else k_hc_v2<T, true, false><<<grid, H2_DT, 0, st>>>(a);
            return;
        }
    }
    if (grid < H2_BLOCKS) k_hc_v2<T, false, true><<<grid, H2_DT, 0, st>>>(a);
    else k_hc_v2<T, false, false><<<grid, H2_DT, 0, st>>>(a);
}
#endif

// ---------------- HC Sequence Parallel (reduce-scatter / all-gather / sharded write)
// Scatters the 4-stream Hyper-Connections residual D = HC * N (or single-stream N) across NCARD ranks so
// each rank reduces and holds only its owned slice (N instead of 4 * N on 4 cards -> up to 4x fewer bytes).
// Works identically over P2P device mailboxes (HIP fine-grained peer push) and mapped page-locked host
// mailboxes (non-P2P host-staged fallback): zero peer-enable API calls here.
#if !defined(FNX_SHARED_TU) || !FNX_SHARED_TU
__host__ __device__ constexpr bool hc_sp_stream_sharded() { return (HC % NCARD) == 0; }

__host__ __device__ constexpr int hc_sp_col_lo(int card, int total_cols) {
    if (NCARD <= 1 || total_cols <= 0) return 0;
    const int nvec = total_cols / 4;
    if ((nvec % NCARD) == 0) return card * (total_cols / NCARD);
    return (nvec >= NCARD) ? (nvec * card / NCARD) * 4 : (total_cols * card) / NCARD;
}

__host__ __device__ constexpr int hc_sp_col_hi(int card, int total_cols) {
    if (NCARD <= 1 || total_cols <= 0) return total_cols > 0 ? total_cols : 0;
    if (card == NCARD - 1) return total_cols;
    return hc_sp_col_lo(card + 1, total_cols);
}

__host__ __device__ constexpr int hc_sp_col_len(int card, int total_cols) {
    return hc_sp_col_hi(card, total_cols) - hc_sp_col_lo(card, total_cols);
}

__host__ __device__ constexpr int hc_sp_max_shard_cols(int total_cols) {
    int m = 0;
    for (int c = 0; c < NCARD; ++c) {
        const int len = hc_sp_col_len(c, total_cols);
        if (len > m) m = len;
    }
    return m;
}

struct HcSpExchange {
    int card = 0;
    unsigned long long* peer_mail[NCARD] = {};  // per-card mailbox: [2 sets][NCARD senders][rows * max_shard_cols]
    unsigned* err = nullptr;                    // bit 1: peer timeout, bit 2: non-finite addend
    bool p2p = false;                           // true: device P2P mailbox, false: mapped host-staged fallback
    int rows = MAXT;
};

constexpr size_t hc_sp_mail_words(int max_rows, int total_cols) {
    return (size_t) 2 * (size_t) NCARD * (size_t) max_rows * (size_t) hc_sp_max_shard_cols(total_cols);
}

__device__ __forceinline__ float hc_sp_take(const unsigned long long* p, unsigned tag, unsigned* err) {
    const long long t0 = clock64();
    for (;;) {
        const unsigned long long w = *reinterpret_cast<const volatile unsigned long long*>(p);
        if (static_cast<unsigned>(w >> 32) == tag) return __uint_as_float(static_cast<unsigned>(w & 0xffffffffu));
        if (clock64() - t0 > 4000000000LL) {
            if (err) atomicOr(err, 1u);
            return 0.0f;
        }
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
        __nanosleep(32);
#endif
    }
}

// Reduce-scatter over [T, total_cols] (e.g. total_cols = N or D = HC * N):
// Each card pushes tagged FP32 words ONLY to each peer's owned slice, then reduces ONLY its own slice
// [col_lo(card), col_hi(card)) from its local mailbox in deterministic card order 0..NCARD-1.
__global__ void k_hc_sp_reduce_scatter(HcSpExchange ex, const float* __restrict__ in, float* __restrict__ out_shard,
                                       int T, int total_cols, const unsigned* __restrict__ tagp, int call) {
    const unsigned tag = *tagp * 256u + static_cast<unsigned>(call) + 1u;
    const int g = ex.card;
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    const size_t slot = (size_t) ex.rows * (size_t) hc_sp_max_shard_cols(total_cols);
    const size_t set_off = (size_t) (tag & 1u) * (size_t) NCARD * slot;

    // 1. Push each peer d's owned slice of `in` into peer d's mailbox slot [sender = g].
#pragma unroll
    for (int d = 0; d < NCARD; ++d) {
        if (d == g) continue;
        const int clo = hc_sp_col_lo(d, total_cols);
        const int slen = hc_sp_col_len(d, total_cols);
        const int tot = T * slen;
        unsigned long long* dst = ex.peer_mail[d] + set_off + (size_t) g * slot;
        for (int e = tid; e < tot; e += stride) {
            const int t = e / slen, lc = e - t * slen;
            const float v = in[(size_t) t * total_cols + clo + lc];
            if (!isfinite(v) && ex.err) atomicOr(ex.err, 2u);
            const unsigned long long word = (static_cast<unsigned long long>(tag) << 32) | __float_as_uint(v);
            *reinterpret_cast<volatile unsigned long long*>(dst + e) = word;
        }
    }
    __threadfence_system();

    // 2. Reduce ONLY this card's owned slice [my_lo, my_lo + my_len) in card order 0..NCARD-1.
    const int my_lo = hc_sp_col_lo(g, total_cols);
    const int my_len = hc_sp_col_len(g, total_cols);
    const int my_tot = T * my_len;
    const unsigned long long* mine = ex.peer_mail[g] + set_off;
    for (int e = tid; e < my_tot; e += stride) {
        if (ex.err && (*reinterpret_cast<const volatile unsigned*>(ex.err) & 1u)) return;
        const int t = e / my_len, lc = e - t * my_len;
        float sum = 0.0f;
#pragma unroll
        for (int src = 0; src < NCARD; ++src) {
            const float w = (src == g) ? in[(size_t) t * total_cols + my_lo + lc]
                                       : hc_sp_take(mine + (size_t) src * slot + e, tag, ex.err);
            sum = (src == 0) ? w : (sum + w);
        }
        out_shard[e] = sum;
    }
}

// All-gather over [T, total_cols]: each card pushes its owned shard [T, my_len] to every peer's mailbox
// and gathers every peer's shard into `out_full` ([T, total_cols]).
__global__ void k_hc_sp_all_gather(HcSpExchange ex, const float* __restrict__ in_shard, float* __restrict__ out_full,
                                   int T, int total_cols, const unsigned* __restrict__ tagp, int call) {
    const unsigned tag = *tagp * 256u + static_cast<unsigned>(call) + 1u;
    const int g = ex.card;
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    const size_t slot = (size_t) ex.rows * (size_t) hc_sp_max_shard_cols(total_cols);
    const size_t set_off = (size_t) (tag & 1u) * (size_t) NCARD * slot;

    const int my_lo = hc_sp_col_lo(g, total_cols);
    const int my_len = hc_sp_col_len(g, total_cols);
    const int my_tot = T * my_len;
    for (int e = tid; e < my_tot; e += stride) {
        const int t = e / my_len, lc = e - t * my_len;
        const float v = in_shard[e];
        out_full[(size_t) t * total_cols + my_lo + lc] = v;
        const unsigned long long word = (static_cast<unsigned long long>(tag) << 32) | __float_as_uint(v);
#pragma unroll
        for (int d = 0; d < NCARD; ++d) {
            if (d == g) continue;
            *reinterpret_cast<volatile unsigned long long*>(ex.peer_mail[d] + set_off + (size_t) g * slot + e) = word;
        }
    }
    __threadfence_system();

    const unsigned long long* mine = ex.peer_mail[g] + set_off;
#pragma unroll
    for (int src = 0; src < NCARD; ++src) {
        if (src == g) continue;
        const int clo = hc_sp_col_lo(src, total_cols);
        const int slen = hc_sp_col_len(src, total_cols);
        const int tot = T * slen;
        for (int e = tid; e < tot; e += stride) {
            if (ex.err && (*reinterpret_cast<const volatile unsigned*>(ex.err) & 1u)) return;
            const int t = e / slen, lc = e - t * slen;
            out_full[(size_t) t * total_cols + clo + lc] = hc_sp_take(mine + (size_t) src * slot + e, tag, ex.err);
        }
    }
}

// Sequence-parallel HC residual update operating ONLY on this card's owned slice [col_lo, col_lo + my_len) of D = HC * N.
__global__ void k_hc_sp_write_shard(float* __restrict__ R_shard, const float* __restrict__ bo,
                                    const float* __restrict__ inj, int T, int col_lo, int my_len) {
    const int tot = T * my_len;
    for (int e = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); e < tot;
         e += static_cast<int>(gridDim.x * blockDim.x)) {
        const int t = e / my_len;
        const int lc = e - t * my_len;
        const int gcol = col_lo + lc;
        const int c = gcol / N;
        const int col = gcol - c * N;
        R_shard[e] = fmaf(bo[(size_t) t * N + col], 2.0f * sigm(inj[t * HC + c] / (float) HC), R_shard[e]);
    }
}

inline void hc_sp_reduce_scatter(const HcSpExchange& ex, const float* in, float* out_shard, int T, int total_cols,
                                 const unsigned* tag, int call, cudaStream_t st) {
    const int max_e = T * hc_sp_max_shard_cols(total_cols);
    const int grid = max_e > 0 ? std::min(40, std::max(1, (max_e + 255) / 256)) : 1;
    k_hc_sp_reduce_scatter<<<grid, 256, 0, st>>>(ex, in, out_shard, T, total_cols, tag, call);
}

inline void hc_sp_all_gather(const HcSpExchange& ex, const float* in_shard, float* out_full, int T, int total_cols,
                             const unsigned* tag, int call, cudaStream_t st) {
    const int max_e = T * hc_sp_max_shard_cols(total_cols);
    const int grid = max_e > 0 ? std::min(40, std::max(1, (max_e + 255) / 256)) : 1;
    k_hc_sp_all_gather<<<grid, 256, 0, st>>>(ex, in_shard, out_full, T, total_cols, tag, call);
}

inline void hc_sp_write_shard(float* R_shard, const float* bo, const float* inj, int T, int card, cudaStream_t st) {
    const int clo = hc_sp_col_lo(card, D);
    const int len = hc_sp_col_len(card, D);
    const int tot = T * len;
    if (tot <= 0) return;
    k_hc_sp_write_shard<<<std::min(64, (tot + 255) / 256), 256, 0, st>>>(R_shard, bo, inj, T, clo, len);
}
#endif

}  // namespace
