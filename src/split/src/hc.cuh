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

__device__ __forceinline__ float rprime_cg(const HcArgs& a, int t, int c, int i) {
    float r = a.R[(size_t) t * D + c * N + i];
    if (a.bo) r = fmaf(__ldcg(a.bo + (size_t) t * N + i), 2.0f * sigm(a.inj_prev[t * HC + c] / (float) HC), r);
    return r;
}

struct HcRing {
    int card = 0;
    int pix_peer = -1;
    int pxb_peer = -1;
    int call = 0;
    int hotspin = 64;
    void* pk = nullptr;
    const unsigned* tagp = nullptr;
    unsigned* err = nullptr;
    float* bo_out = nullptr;
};

#if FNX_KPART == 0 && FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
// MG11 (T<=2, k_hc_v3_ring): Zero-serialization peer doorbell poll — CTA 0 immediately releases recv_ready
// as soon as peer doorbells arrive, and all 64 CTAs read L2-hot r.pk[set] directly in parallel during Phase 1!
__device__ __forceinline__ void hc_ring_wait_only(const HcRing& hr, int set, unsigned tag) {
    if (threadIdx.x == 0) {
        unsigned* sync_ext = reinterpret_cast<unsigned*>(
            reinterpret_cast<char*>(hr.pk) + RING_PK_BASE_BYTES + RING_PK_FLAG_BYTES + RING_PK_SYNC_BYTES);
        unsigned* recv_ready = sync_ext + (size_t) (2 + set) * RING_PK_FLAG_STRIDE_U32;
        if (blockIdx.x == 0) {
            const int g = hr.card;
            const unsigned* flag_base = reinterpret_cast<const unsigned*>(
                reinterpret_cast<const char*>(hr.pk) + RING_PK_BASE_BYTES);
            const long long t0 = clock64();
            unsigned pending = ((1u << NCARD) - 1u) & ~(1u << g);
            int spin = 0;
            while (pending) {
#pragma unroll
                for (int s = 1; s < NCARD; ++s) {
                    const int src = peer_step_dst(g, s);
                    const unsigned* fp = flag_base + (((size_t) set * NCARD + (size_t) src) * MAXT) * RING_PK_FLAG_STRIDE_U32;
                    if ((pending & (1u << src)) && peer_ld_acquire_u32(fp) == tag) {
                        pending &= ~(1u << src);
                    }
                }
                if (!pending) break;
                if (clock64() - t0 > 4000000000LL) {
                    atomicOr(hr.err, 1u);
                    break;
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                if (++spin > hr.hotspin) __nanosleep(32);
#endif
            }
            if (gridDim.x > 1) local_st_release_gpu_u32(recv_ready, tag);
        } else {
            const long long t0 = clock64();
            int spin = 0;
            while (local_ld_acquire_gpu_u32(recv_ready) != tag) {
                if (clock64() - t0 > 4500000000LL) {
                    atomicOr(hr.err, 1u);
                    break;
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                if (++spin > hr.hotspin) __nanosleep(32);
#endif
            }
        }
    }
    __syncthreads();
}

// Exact balanced pairwise FP32 sum matching MG01 peer_reduce_f32 (0-ULP bit-exact on TP2 & TP4).
__device__ __forceinline__ float hc_ring_reduce_f32(const HcRing& hr, int set, int k, int i) {
    constexpr size_t slot_f32 = (size_t) MAXT * N;
    constexpr size_t set_f32 = (size_t) NCARD * slot_f32;
    const float* mine_set = reinterpret_cast<const float*>(hr.pk) + (size_t) set * set_f32;
    const size_t idx = (size_t) k * N + (size_t) i;
    const int g = hr.card;
    const float my_f = __ldcg(mine_set + (size_t) g * slot_f32 + idx);
    if constexpr (NCARD == 4) {
        const int p = (hr.pix_peer >= 0) ? hr.pix_peer : (g ^ 1);
        const int q = (hr.pxb_peer >= 0) ? hr.pxb_peer : (g ^ 2);
        const int o = 6 - g - p - q;
        const float fp = peer_ld_f32_sys(mine_set + (size_t) p * slot_f32 + idx);
        const float fq = peer_ld_f32_sys(mine_set + (size_t) q * slot_f32 + idx);
        const float fo = peer_ld_f32_sys(mine_set + (size_t) o * slot_f32 + idx);
        const float s_gp = (g < p) ? (my_f + fp) : (fp + my_f);
        const float s_qo = (q < o) ? (fq + fo) : (fo + fq);
        return (g < q) ? (s_gp + s_qo) : (s_qo + s_gp);
    } else if constexpr (NCARD == 2) {
        const int p = g ^ 1;
        const float fp = peer_ld_f32_sys(mine_set + (size_t) p * slot_f32 + idx);
        return (g == 0) ? (my_f + fp) : (fp + my_f);
    } else {
        float sum = 0.f;
#pragma unroll
        for (int src = 0; src < NCARD; ++src) {
            const float w = (src == g) ? my_f : peer_ld_f32_sys(mine_set + (size_t) src * slot_f32 + idx);
            sum = (src == 0) ? w : (sum + w);
        }
        return sum;
    }
}

// MG11 (T>=3, k_hc_v2_ring): Single-CTA peer doorbell poll + 128-bit vectorized float4 exact-FP32 reduce BEFORE recv_ready!
template <int T>
__device__ __forceinline__ void hc_ring_wait_and_reduce(const HcRing& hr, int set, unsigned tag) {
    unsigned* sync_ext = reinterpret_cast<unsigned*>(
        reinterpret_cast<char*>(hr.pk) + RING_PK_BASE_BYTES + RING_PK_FLAG_BYTES + RING_PK_SYNC_BYTES);
    unsigned* recv_ready = sync_ext + (size_t) (2 + set) * RING_PK_FLAG_STRIDE_U32;
    if (blockIdx.x == 0) {
        if (threadIdx.x == 0) {
            const int g = hr.card;
            const unsigned* flag_base = reinterpret_cast<const unsigned*>(
                reinterpret_cast<const char*>(hr.pk) + RING_PK_BASE_BYTES);
            const long long t0 = clock64();
            unsigned pending = ((1u << NCARD) - 1u) & ~(1u << g);
            int spin = 0;
            while (pending) {
#pragma unroll
                for (int s = 1; s < NCARD; ++s) {
                    const int src = peer_step_dst(g, s);
                    const unsigned* fp = flag_base + (((size_t) set * NCARD + (size_t) src) * MAXT) * RING_PK_FLAG_STRIDE_U32;
                    if ((pending & (1u << src)) && peer_ld_acquire_u32(fp) == tag) {
                        pending &= ~(1u << src);
                    }
                }
                if (!pending) break;
                if (clock64() - t0 > 4000000000LL) {
                    atomicOr(hr.err, 1u);
                    break;
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                if (++spin > hr.hotspin) __nanosleep(32);
#endif
            }
        }
        __syncthreads();
        if (!(*(const volatile unsigned*) hr.err & 1u)) {
            constexpr int NVEC32 = N / 4;
            constexpr size_t slot_v32 = (size_t) MAXT * NVEC32;
            constexpr size_t set_v32 = (size_t) NCARD * slot_v32;
            constexpr int total = T * NVEC32;
            const uint4* mine_set = reinterpret_cast<const uint4*>(hr.pk) + (size_t) set * set_v32;
            const int g = hr.card;
            for (int e = threadIdx.x; e < total; e += blockDim.x) {
                const float4 my_f = u4_to_f4(__ldcg(mine_set + (size_t) g * slot_v32 + (size_t) e));
                float4 sum;
                if constexpr (NCARD == 4) {
                    const int p = (hr.pix_peer >= 0) ? hr.pix_peer : (g ^ 1);
                    const int q = (hr.pxb_peer >= 0) ? hr.pxb_peer : (g ^ 2);
                    const int o = 6 - g - p - q;
                    const float4 fp = u4_to_f4(peer_ld_v4_u32(mine_set + (size_t) p * slot_v32 + (size_t) e));
                    const float4 fq = u4_to_f4(peer_ld_v4_u32(mine_set + (size_t) q * slot_v32 + (size_t) e));
                    const float4 fo = u4_to_f4(peer_ld_v4_u32(mine_set + (size_t) o * slot_v32 + (size_t) e));
                    const float4 s_gp = (g < p) ? make_float4(my_f.x + fp.x, my_f.y + fp.y, my_f.z + fp.z, my_f.w + fp.w)
                                                : make_float4(fp.x + my_f.x, fp.y + my_f.y, fp.z + my_f.z, fp.w + my_f.w);
                    const float4 s_qo = (q < o) ? make_float4(fq.x + fo.x, fq.y + fo.y, fq.z + fo.z, fq.w + fo.w)
                                                : make_float4(fo.x + fq.x, fo.y + fq.y, fo.z + fq.z, fo.w + fq.w);
                    sum = (g < q) ? make_float4(s_gp.x + s_qo.x, s_gp.y + s_qo.y, s_gp.z + s_qo.z, s_gp.w + s_qo.w)
                                  : make_float4(s_qo.x + s_gp.x, s_qo.y + s_gp.y, s_qo.z + s_gp.z, s_qo.w + s_gp.w);
                } else if constexpr (NCARD == 2) {
                    const int p = g ^ 1;
                    const float4 fp = u4_to_f4(peer_ld_v4_u32(mine_set + (size_t) p * slot_v32 + (size_t) e));
                    sum = (g == 0) ? make_float4(my_f.x + fp.x, my_f.y + fp.y, my_f.z + fp.z, my_f.w + fp.w)
                                   : make_float4(fp.x + my_f.x, fp.y + my_f.y, fp.z + my_f.z, fp.w + my_f.w);
                } else {
                    sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                    for (int src = 0; src < NCARD; ++src) {
                        const float4 w = (src == g) ? my_f : u4_to_f4(peer_ld_v4_u32(mine_set + (size_t) src * slot_v32 + (size_t) e));
                        sum = (src == 0) ? w : make_float4(sum.x + w.x, sum.y + w.y, sum.z + w.z, sum.w + w.w);
                    }
                }
                *reinterpret_cast<float4*>(hr.bo_out + (size_t) e * 4) = sum;
            }
            __syncthreads();
        }
        if (threadIdx.x == 0 && gridDim.x > 1) {
            local_st_release_gpu_u32(recv_ready, tag);
        }
    } else {
        if (threadIdx.x == 0) {
            const long long t0 = clock64();
            int spin = 0;
            while (local_ld_acquire_gpu_u32(recv_ready) != tag) {
                if (clock64() - t0 > 4500000000LL) {
                    atomicOr(hr.err, 1u);
                    break;
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                if (++spin > hr.hotspin) __nanosleep(32);
#endif
            }
        }
    }
    __syncthreads();
}
#else
__device__ __forceinline__ void hc_ring_wait_only(const HcRing&, int, unsigned) {}
__device__ __forceinline__ float hc_ring_reduce_f32(const HcRing&, int, int, int) { return 0.f; }
template <int T>
__device__ __forceinline__ void hc_ring_wait_and_reduce(const HcRing&, int, unsigned) {}
#endif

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
    // Stream w_up inside Phase 3 per stream (avoids holding 36 weight regs across grid_sync -> 0 B STACK on k_hc!)
    const int uj = t % H_TPRU, udd = t / H_TPRU;
    const bool ulive = t < H_UPC * H_TPRU && uj < H_UB;
    static_assert(H_UPC * H_TPRU < H_DT, "the block's last thread has no up lane (it runs the grid barrier)");
    grid_sync(a.bar, a.err, grid);
    if constexpr (ONE) {
        // ---------------- reduce, in every block: rs, then lo per (token k, lo block b) a warp into lq / ld
        if (t < T * HC) rs[t / HC][t % HC] = rs_of(a, t / HC, t % HC);
        __syncthreads();
        for (int it = warp; it < T * (LR / 32); it += H_DT / 32) {
            const int k = it / (LR / 32), r = (it % (LR / 32)) * 32 + lane;
            float sum = 0.f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                float p = 0.f;
#pragma unroll
                for (int ss = 0; ss < H_SPS; ++ss) p += __ldcg(a.part + ((size_t) (cc * H_SPS + ss) * T + k) * H_ROWS + r);
                sum = fmaf(rs[k][cc], p, sum);
            }
            q8_block(silu_(sum / (float) HC), &lq[k][r & ~31], &ld[k][r / 32]);
        }
        if (blockIdx.x == 0 && a.w_inj && warp < T && lane < HC) {
            const int k = warp, r = LR + lane;
            float sum = 0.f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                float p = 0.f;
#pragma unroll
                for (int ss = 0; ss < H_SPS; ++ss) p += __ldcg(a.part + ((size_t) (cc * H_SPS + ss) * T + k) * H_ROWS + r);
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
            const bool active = !inj_item || (a.w_inj && lane < HC);
            const int r = !active ? 0 : inj_item ? LR + lane : (it % (LR / 32)) * 32 + lane;
            float sum = 0.f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                float p = 0.f;
#pragma unroll
                for (int ss = 0; ss < H_SPS; ++ss) p += __ldcg(a.part + ((size_t) (cc * H_SPS + ss) * T + k) * H_ROWS + r);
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
    // ---------------- up, share vb = H_UPC columns b
    vb = blockIdx.x;
    do {
    if (vb != blockIdx.x) __syncthreads();   // the last share is done with gs / ms
#pragma unroll
    for (int cc = 0; cc < HC; ++cc) {
        uint4 w0 = make_uint4(0, 0, 0, 0), w1 = make_uint4(0, 0, 0, 0);
        float wsc = 0.f;
        if (ulive) {
            const size_t urow = (size_t) cc * N + (size_t) vb * H_UPC + udd;
            const uint4* wp = reinterpret_cast<const uint4*>(a.w_up.q + urow * LR + uj * 32);
            w0 = __ldg(wp);
            w1 = __ldg(wp + 1);
            wsc = f16(__ldg(a.w_up.d + urow * (LR / 32) + uj));
        }
#pragma unroll 1
        for (int k = 0; k < T; ++k) {
            const int4* xp = reinterpret_cast<const int4*>(&lq[k][(ulive ? uj : 0) * 32]);
            const int4 x0 = xp[0], x1 = xp[1];
            const float dl = ld[k][ulive ? uj : 0];
            int sacc = fnx_dp4a((int) w0.x, x0.x, 0);
            sacc = fnx_dp4a((int) w0.y, x0.y, sacc);
            sacc = fnx_dp4a((int) w0.z, x0.z, sacc);
            sacc = fnx_dp4a((int) w0.w, x0.w, sacc);
            sacc = fnx_dp4a((int) w1.x, x1.x, sacc);
            sacc = fnx_dp4a((int) w1.y, x1.y, sacc);
            sacc = fnx_dp4a((int) w1.z, x1.z, sacc);
            sacc = fnx_dp4a((int) w1.w, x1.w, sacc);
            float acc = wsc * dl * (float) sacc;
#pragma unroll
            for (int o = 1; o < H_TPRU; o <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
            if (t < H_UPC * H_TPRU && uj == 0) gs[k][cc][udd] = acc;
        }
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

template <int T, bool ONE, bool WALK, bool FUSED_RING = false>
__device__ __forceinline__ void hc_v2_body(HcArgs a, HcRing hr) {
    __shared__ __align__(16) union {
        HcV2Down<T> dn;
        HcV2Up<T> up;
    } smem;
    auto& dn = smem.dn;
    auto& up = smem.up;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const unsigned grid = WALK ? gridDim.x : (unsigned) H2_BLOCKS;
    if constexpr (FUSED_RING) {
        const unsigned tag = (*hr.tagp) * 256u + (unsigned) hr.call + 1u;
        const int set = (int) (tag & 1u);
        hc_ring_wait_and_reduce<T>(hr, set, tag);
        if (*(const volatile unsigned*) hr.err & 1u) return;
    }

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
            auto do_k = [&](int k) {
                const float rv = FUSED_RING ? rprime_cg(a, k, c, i0 + col) : rprime(a, k, c, i0 + col);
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
            };
            if constexpr (FUSED_RING && T >= 8) {
#pragma unroll 1
                for (int k = 0; k < T; ++k) do_k(k);
            } else {
#pragma unroll
                for (int k = 0; k < T; ++k) do_k(k);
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
        if constexpr (T <= (FUSED_RING ? 7 : 8)) {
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
            if constexpr (T <= (FUSED_RING ? 7 : 8)) {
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
            const float rv = FUSED_RING ? rprime_cg(a, k, cc, dc) : rprime(a, k, cc, dc);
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

template <int T, bool ONE, bool WALK>
__global__ void __launch_bounds__(H2_DT, 2) k_hc_v2(HcArgs a) {
    hc_v2_body<T, ONE, WALK, false>(a, HcRing{});
}

#if FNX_KPART == 0 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
template <int T, bool ONE, bool WALK>
__global__ void __launch_bounds__(H2_DT, 2) k_hc_v2_ring(HcArgs a, HcRing hr) {
    hc_v2_body<T, ONE, WALK, true>(a, hr);
}

template <int T> void hc_v2_ring_launch(const HcArgs& a, const HcRing& hr, cudaStream_t st, bool one, int grid) {
    if constexpr (T <= 8) {
        if (one) {
            if (grid < H2_BLOCKS) k_hc_v2_ring<T, true, true><<<grid, H2_DT, 0, st>>>(a, hr);
            else k_hc_v2_ring<T, true, false><<<grid, H2_DT, 0, st>>>(a, hr);
            return;
        }
    }
    if (grid < H2_BLOCKS) k_hc_v2_ring<T, false, true><<<grid, H2_DT, 0, st>>>(a, hr);
    else k_hc_v2_ring<T, false, false><<<grid, H2_DT, 0, st>>>(a, hr);
}
#endif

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

#if !FNX_HIP
// ========================================================================================================
// MG08: Double-Buffered cp.async.cg.L2::evict_first Hyper-Connections Kernel v3 (FNX_HC_V3=1 on Qwen4 CUDA)
//   - 64 tiles = 16 slices x 4 row-groups of 64 rows (same 4x R quantization as v2!) & 64 up tiles of 32 cols
//     (1 exact q8_1 block/tile -> ZERO inter-CTA atomics, ZERO __threadfence(), ZERO global mixed re-reads!)
//   - Launches grid = min(64, sms*2) = 64 resident CTAs on 36-SM RTX 5060 Ti (1 tile/CTA, 0 tile loops!)
//   - 100% of w_down (.q + .d) and w_up (.q + .d) streamed via 4-stage ping-pong cp.async.cg.L2::cache_hint
//     with L2::evict_first policy (340 MiB/tok bypasses L2 -> pins TP4's 15.0 MiB FP32 GDN state S in L2!)
//   - Compile-time constant ping-pong slot0/slot1 helpers avoid sm_120 ptxas [R+UR] LDGSTS descriptor bug
//   - 0 B STACK / 0 B LOCAL across T=1..16
// ========================================================================================================
constexpr int H3_SL = 512, H3_NS = D / H3_SL, H3_SPS = N / H3_SL;
constexpr int H3_RG = 4, H3_RPG = LR / H3_RG;              // 4 row groups x 64 rows (4 stages x 16 rows = 2 rows/warp)
constexpr int H3_DT = 256, H3_WARPS = H3_DT / 32;
constexpr int H3_BLOCKS = H3_NS * H3_RG;                   // 64 down tiles == 64 up tiles
constexpr int H3_UPC = N / H3_BLOCKS;                      // 32 cols/up tile = 1 exact q8_1 block (0 atomics!)
static_assert(H3_NS == 16 && H3_RG == 4 && H3_RPG == 64 && H3_BLOCKS == 64 && H3_UPC == 32 && LR == 256,
              "hc_v3 Qwen4 geometry");

__device__ __forceinline__ uint64_t hc_l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ void hc_cp16_evict(void* smem, const void* gmem, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(sa), "l"(gmem), "l"(policy) : "memory");
#else
    (void) policy;
    *reinterpret_cast<uint4*>(smem) = *reinterpret_cast<const uint4*>(gmem);
#endif
}

__device__ __forceinline__ void hc_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void hc_cp_wait0() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

template <int T> struct HcV3Down {
    uint4 s_wq[2][H3_WARPS][2][32];     // 16,384 B: 2 ping-pong slots x 8 warps x 2 rows x 32 uint4 (512 B)
    uint16_t s_wd[2][16][H3_SL / 32];   //  1,024 B: 2 ping-pong slots x 16 rows x 16 fp16 scales
    int8_t xq[T][H3_SL];                //  T * 512 B
    float xd[T][H3_SL / 32];            //  T *  64 B
    float red_ss[T][H3_WARPS];          //  T *  32 B
    float red_inj[T][H3_WARPS];         //  T *  32 B
};

template <int T> struct HcV3Up {
    uint4 s_wq[2][HC][8][LR / 16];      // 16,384 B: 2 ping-pong slots x 4 streams x 8 cols x 16 uint4
    uint16_t s_wd[2][HC][8][LR / 32];   //  1,024 B: 2 ping-pong slots x 4 streams x 8 cols x 8 fp16 scales
    int8_t lq[T][LR];                   //  T * 256 B
    float ld[T][LR / 32];               //  T *  32 B
    float rs[T][HC];                    //  T *  16 B
    float gs[T][HC][8];                 //  T * 128 B
    float mx[T][H3_UPC];                //  T * 128 B (all 32 cols for 0-atomic in-CTA q8_1!)
};

template <int T, bool ONE, bool FUSED_RING = false>
__device__ __forceinline__ void hc_v3_body(HcArgs a, HcRing hr) {
    __shared__ __align__(16) union {
        HcV3Down<T> dn;
        HcV3Up<T> up;
    } smem;
    auto& dn = smem.dn;
    auto& up = smem.up;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const unsigned grid = gridDim.x;
    const uint64_t l2_ef_dn = hc_l2_evict_first_policy();
    unsigned tag = 0u;
    int set = 0;
    if constexpr (FUSED_RING) {
        tag = (*hr.tagp) * 256u + (unsigned) hr.call + 1u;
        set = (int) (tag & 1u);
        // Cycle-0 L2::evict_first preload of stage 0 overlapped directly behind peer doorbell wait!
        if ((int) blockIdx.x < H3_BLOCKS) {
            const int s0 = (int) blockIdx.x >> 2, grp0 = (int) blockIdx.x & 3;
            const int col0_init = s0 * H3_SL;
            const int r0 = grp0 * H3_RPG;
            const int rb = r0 + warp * 2;
            const uint4* w0 = reinterpret_cast<const uint4*>(a.w_down.q + (size_t) (rb + 0) * D + col0_init);
            const uint4* w1 = reinterpret_cast<const uint4*>(a.w_down.q + (size_t) (rb + 1) * D + col0_init);
            hc_cp16_evict(&dn.s_wq[0][warp][0][lane], w0 + lane, l2_ef_dn);
            hc_cp16_evict(&dn.s_wq[0][warp][1][lane], w1 + lane, l2_ef_dn);
            if (warp == 0) {
                const int dr = lane >> 1, dh = lane & 1;
                const uint16_t* wd_src = a.w_down.d + ((size_t) (r0 + dr) * D + col0_init) / 32 + dh * 8;
                hc_cp16_evict(&dn.s_wd[0][dr][dh * 8], wd_src, l2_ef_dn);
            }
            hc_cp_commit();
        }
        if constexpr (NCARD == 4) {
            // TP4 T<=2: zero CTA-0 serialization stall -> parallel in-Phase-1 L2 reduce (-0.50 us faster than CTA-0 reduce!).
            hc_ring_wait_only(hr, set, tag);
        } else {
            // TP2 T<=2: single-peer CTA-0 float4 reduce is faster (2x fewer loads, tiny 8-16 KB).
            hc_ring_wait_and_reduce<T>(hr, set, tag);
        }
        if (*(const volatile unsigned*) hr.err & 1u) {
            if ((int) blockIdx.x < H3_BLOCKS) hc_cp_wait0();
            return;
        }
    }

    // ---------------- Phase 1: Down (64 tiles = 16 slices x 4 row-groups of 64 rows, 4-stage ping-pong L2::evict_first)
    for (int vb = (int) blockIdx.x; vb < H3_BLOCKS; vb += (int) grid) {
        if (vb != (int) blockIdx.x) __syncthreads();
        const int s = vb >> 2, grp = vb & 3;
        const int col0 = s * H3_SL, c = col0 / N, i0 = col0 - c * N;
        const int grp_row0 = grp * H3_RPG;

        auto preload_dn_0 = [&](int stg) {
            const int r0 = grp_row0 + stg * 16;
            const int rb = r0 + warp * 2;
            const uint4* w0 = reinterpret_cast<const uint4*>(a.w_down.q + (size_t) (rb + 0) * D + col0);
            const uint4* w1 = reinterpret_cast<const uint4*>(a.w_down.q + (size_t) (rb + 1) * D + col0);
            hc_cp16_evict(&dn.s_wq[0][warp][0][lane], w0 + lane, l2_ef_dn);
            hc_cp16_evict(&dn.s_wq[0][warp][1][lane], w1 + lane, l2_ef_dn);
            if (warp == 0) {
                const int dr = lane >> 1, dh = lane & 1;
                const uint16_t* wd_src = a.w_down.d + ((size_t) (r0 + dr) * D + col0) / 32 + dh * 8;
                hc_cp16_evict(&dn.s_wd[0][dr][dh * 8], wd_src, l2_ef_dn);
            }
            hc_cp_commit();
        };
        auto preload_dn_1 = [&](int stg) {
            const int r0 = grp_row0 + stg * 16;
            const int rb = r0 + warp * 2;
            const uint4* w0 = reinterpret_cast<const uint4*>(a.w_down.q + (size_t) (rb + 0) * D + col0);
            const uint4* w1 = reinterpret_cast<const uint4*>(a.w_down.q + (size_t) (rb + 1) * D + col0);
            hc_cp16_evict(&dn.s_wq[1][warp][0][lane], w0 + lane, l2_ef_dn);
            hc_cp16_evict(&dn.s_wq[1][warp][1][lane], w1 + lane, l2_ef_dn);
            if (warp == 0) {
                const int dr = lane >> 1, dh = lane & 1;
                const uint16_t* wd_src = a.w_down.d + ((size_t) (r0 + dr) * D + col0) / 32 + dh * 8;
                hc_cp16_evict(&dn.s_wd[1][dr][dh * 8], wd_src, l2_ef_dn);
            }
            hc_cp_commit();
        };

        // Cycle-0 L2::evict_first async preload of stage 0 (rows 0..15) overlapped with R load + q8_block + ss + w_inj!
        if (!FUSED_RING || vb != (int) blockIdx.x) preload_dn_0(0);

        const bool do_inj = (a.w_inj != nullptr);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int col = p * H3_DT + t;
            const int blk = p * H3_WARPS + warp;
            const float wn = __ldg(a.w_norm + col0 + col);
            const float wi = do_inj ? bf(__ldg(a.w_inj + (size_t) grp * D + col0 + col)) : 0.f;
#pragma unroll 1
            for (int k = 0; k < T; ++k) {
                float rv;
                if constexpr (FUSED_RING && NCARD == 4) {
                    const float bo_val = hc_ring_reduce_f32(hr, set, k, i0 + col);
                    if (c == 0 && grp == 0) hr.bo_out[(size_t) k * N + i0 + col] = bo_val;
                    rv = fmaf(bo_val, 2.0f * sigm(a.inj_prev[k * HC + c] / (float) HC), a.R[(size_t) k * D + c * N + i0 + col]);
                } else {
                    rv = FUSED_RING ? rprime_cg(a, k, c, i0 + col) : rprime(a, k, c, i0 + col);
                }
                if (grp == 0) {
                    const float vs = wsum(rv * rv);
                    if (lane == 0) dn.red_ss[k][warp] = (p == 0) ? vs : (dn.red_ss[k][warp] + vs);
                }
                const float xv = rv * wn;
                if (do_inj) {
                    const float vi = wsum(wi * xv);
                    if (lane == 0) dn.red_inj[k][warp] = (p == 0) ? vi : (dn.red_inj[k][warp] + vi);
                }
                q8_block(xv, &dn.xq[k][blk * 32], &dn.xd[k][blk]);
            }
        }
        hc_cp_wait0();
        __syncthreads();
        if (grp == 0 && t < T) {
            float v = 0.f;
#pragma unroll
            for (int w = 0; w < H3_WARPS; ++w) v += dn.red_ss[t][w];
            a.ssp[(size_t) t * H3_NS + s] = v;
        }
        if (do_inj && t < T) {
            float v = 0.f;
#pragma unroll
            for (int w = 0; w < H3_WARPS; ++w) v += dn.red_inj[t][w];
            a.part[((size_t) s * T + t) * H_ROWS + LR + grp] = v;
        }

        const int blk = lane >> 1;
        auto run_dn_stage = [&](int slot_idx, int stg) {
            const int row_base = grp_row0 + stg * 16 + warp * 2;
            const uint4 u0 = dn.s_wq[slot_idx][warp][0][lane];
            const uint4 u1 = dn.s_wq[slot_idx][warp][1][lane];
            const float sc0 = f16(dn.s_wd[slot_idx][warp * 2 + 0][blk]);
            const float sc1 = f16(dn.s_wd[slot_idx][warp * 2 + 1][blk]);
            if constexpr (T <= 8) {
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const int4 xv = *reinterpret_cast<const int4*>(&dn.xq[k][lane * 16]);
                    const float xdk = dn.xd[k][blk];
                    const float v0 = wsum(sc0 * xdk * (float) dot16i(u0, xv));
                    const float v1 = wsum(sc1 * xdk * (float) dot16i(u1, xv));
                    if (lane == 0) {
                        a.part[((size_t) s * T + k) * H_ROWS + row_base + 0] = v0;
                        a.part[((size_t) s * T + k) * H_ROWS + row_base + 1] = v1;
                    }
                }
            } else {
#pragma unroll 1
                for (int k = 0; k < T; ++k) {
                    const int4 xv = *reinterpret_cast<const int4*>(&dn.xq[k][lane * 16]);
                    const float xdk = dn.xd[k][blk];
                    const float v0 = wsum(sc0 * xdk * (float) dot16i(u0, xv));
                    const float v1 = wsum(sc1 * xdk * (float) dot16i(u1, xv));
                    if (lane == 0) {
                        a.part[((size_t) s * T + k) * H_ROWS + row_base + 0] = v0;
                        a.part[((size_t) s * T + k) * H_ROWS + row_base + 1] = v1;
                    }
                }
            }
        };

        // 4-stage ping-pong down projection (100% overlap of stage stg+1 DMA behind stage stg dp4a!)
        preload_dn_1(1); run_dn_stage(0, 0); hc_cp_wait0(); __syncthreads();
        preload_dn_0(2); run_dn_stage(1, 1); hc_cp_wait0(); __syncthreads();
        preload_dn_1(3); run_dn_stage(0, 2); hc_cp_wait0(); __syncthreads();
        run_dn_stage(1, 3);
    }

    grid_sync(a.bar, a.err, grid);

    // Compile-time constant slot0/slot1 preload helpers for Phase 3 (4 streams x 8 cols = 8,192 B int8 + 512 B scales)
    const uint64_t l2_ef_up = hc_l2_evict_first_policy();
    auto preload_up_0 = [&](int col_base) {
        const int cc = t >> 6, ui = t & 63;
        const size_t base_row = (size_t) cc * N + (size_t) col_base;
        const uint4* wp = reinterpret_cast<const uint4*>(a.w_up.q + base_row * LR);
        uint4* dst = &up.s_wq[0][cc][0][0];
        hc_cp16_evict(dst + ui, wp + ui, l2_ef_up);
        hc_cp16_evict(dst + 64 + ui, wp + 64 + ui, l2_ef_up);
        if (warp == 0) {
            const int sc_c = lane >> 3, sc_d = lane & 7;
            const size_t srow = (size_t) sc_c * N + (size_t) col_base + sc_d;
            hc_cp16_evict(&up.s_wd[0][sc_c][sc_d][0], a.w_up.d + srow * (LR / 32), l2_ef_up);
        }
        hc_cp_commit();
    };
    auto preload_up_1 = [&](int col_base) {
        const int cc = t >> 6, ui = t & 63;
        const size_t base_row = (size_t) cc * N + (size_t) col_base;
        const uint4* wp = reinterpret_cast<const uint4*>(a.w_up.q + base_row * LR);
        uint4* dst = &up.s_wq[1][cc][0][0];
        hc_cp16_evict(dst + ui, wp + ui, l2_ef_up);
        hc_cp16_evict(dst + 64 + ui, wp + 64 + ui, l2_ef_up);
        if (warp == 0) {
            const int sc_c = lane >> 3, sc_d = lane & 7;
            const size_t srow = (size_t) sc_c * N + (size_t) col_base + sc_d;
            hc_cp16_evict(&up.s_wd[1][sc_c][sc_d][0], a.w_up.d + srow * (LR / 32), l2_ef_up);
        }
        hc_cp_commit();
    };

    // ---------------- Phase 2: Reduce (rs, loq/lod, inject) overlapped with Phase 3 stage 0 DMA!
    if constexpr (ONE) {
        if ((int) blockIdx.x < H3_BLOCKS) preload_up_0((int) blockIdx.x * H3_UPC);
        if (t < T * HC) up.rs[t / HC][t % HC] = rs_of(a, t / HC, t % HC);
        __syncthreads();
        for (int it = warp; it < T * (LR / 32); it += H3_WARPS) {
            const int k = it / (LR / 32), r = (it % (LR / 32)) * 32 + lane;
            float sum = 0.f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                float p = 0.f;
#pragma unroll
                for (int ss = 0; ss < H3_SPS; ++ss)
                    p += __ldcg(a.part + ((size_t) (cc * H3_SPS + ss) * T + k) * H_ROWS + r);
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
                for (int ss = 0; ss < H3_SPS; ++ss)
                    p += __ldcg(a.part + ((size_t) (cc * H3_SPS + ss) * T + k) * H_ROWS + r);
                sum = fmaf(up.rs[k][cc], p, sum);
            }
            a.inject[k * HC + lane] = sum;
        }
        hc_cp_wait0();
        __syncthreads();
    } else {
        constexpr int ITEMS = T * (LR / 32) + T;
        for (int it = (int) blockIdx.x * H3_WARPS + warp; it < ITEMS; it += (int) grid * H3_WARPS) {
            const bool inj_item = it >= T * (LR / 32);
            const int k = inj_item ? it - T * (LR / 32) : it / (LR / 32);
            const bool active = !inj_item || (a.w_inj && lane < HC);
            const int r = !active ? 0 : inj_item ? LR + lane : (it % (LR / 32)) * 32 + lane;
            float sum = 0.f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                float p = 0.f;
#pragma unroll
                for (int ss = 0; ss < H3_SPS; ++ss)
                    p += __ldcg(a.part + ((size_t) (cc * H3_SPS + ss) * T + k) * H_ROWS + r);
                sum = fmaf(rs_of(a, k, cc), p, sum);
            }
            if (inj_item) {
                if (active) a.inject[k * HC + lane] = sum;
            } else {
                q8_block(silu_(sum / (float) HC), a.loq + k * LR + (r & ~31), a.lod + k * (LR / 32) + r / 32);
            }
        }
        grid_sync(a.bar, a.err, grid);
        if ((int) blockIdx.x < H3_BLOCKS) preload_up_0((int) blockIdx.x * H3_UPC);
        if (t < T * HC) up.rs[t / HC][t % HC] = rs_of(a, t / HC, t % HC);
        for (int e = t; e < T * LR / 4; e += H3_DT)
            reinterpret_cast<int*>(&up.lq[0][0])[e] = __ldcg(reinterpret_cast<const int*>(a.loq) + e);
        for (int e = t; e < T * (LR / 32); e += H3_DT)
            up.ld[e / (LR / 32)][e % (LR / 32)] = __ldcg(a.lod + e);
        hc_cp_wait0();
        __syncthreads();
    }

    // ---------------- Phase 3: 4-Stage Double-Buffered Up (32 cols/CTA = 1 exact q8_1 block, 0 atomics!)
    const int uj = t & 7, r_idx = t >> 3;
    const int r_cc = r_idx >> 3, r_dd = r_idx & 7;
    for (int vb = (int) blockIdx.x; vb < H3_BLOCKS; vb += (int) grid) {
        const int d0 = vb * H3_UPC;
        if (vb != (int) blockIdx.x) {
            preload_up_0(d0);
            hc_cp_wait0();
            __syncthreads();
        }
        auto run_up_stage = [&](int slot_idx, int stg) {
            const int col_off = stg * 8;
            const uint4 w0 = up.s_wq[slot_idx][r_cc][r_dd][uj];
            const uint4 w1 = up.s_wq[slot_idx][r_cc][r_dd][8 + uj];
            const float sc0 = f16(up.s_wd[slot_idx][r_cc][r_dd][uj >> 1]);
            const float sc1 = f16(up.s_wd[slot_idx][r_cc][r_dd][4 + (uj >> 1)]);
            if constexpr (T <= 8) {
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const int4 x0 = *reinterpret_cast<const int4*>(&up.lq[k][uj * 16]);
                    const int4 x1 = *reinterpret_cast<const int4*>(&up.lq[k][128 + uj * 16]);
                    float v = fmaf(sc0 * up.ld[k][uj >> 1], (float) dot16i(w0, x0),
                                   sc1 * up.ld[k][4 + (uj >> 1)] * (float) dot16i(w1, x1));
#pragma unroll
                    for (int o = 1; o < 8; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                    if (uj == 0) {
                        const int dc = d0 + col_off + r_dd;
                        const float rv = FUSED_RING ? rprime_cg(a, k, r_cc, dc) : rprime(a, k, r_cc, dc);
                        if (a.bo) a.R[(size_t) k * D + r_cc * N + dc] = rv;
                        up.gs[k][r_cc][r_dd] = sigm(v) * (rv * __ldg(a.w_norm + r_cc * N + dc) * up.rs[k][r_cc]);
                    }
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
                    if (uj == 0) {
                        const int dc = d0 + col_off + r_dd;
                        const float rv = FUSED_RING ? rprime_cg(a, k, r_cc, dc) : rprime(a, k, r_cc, dc);
                        if (a.bo) a.R[(size_t) k * D + r_cc * N + dc] = rv;
                        up.gs[k][r_cc][r_dd] = sigm(v) * (rv * __ldg(a.w_norm + r_cc * N + dc) * up.rs[k][r_cc]);
                    }
                }
            }
            __syncthreads();
            for (int e = t; e < T * 8; e += H3_DT) {
                const int col = e & 7, k = e >> 3;
                const float sum = (up.gs[k][0][col] + up.gs[k][1][col] + up.gs[k][2][col] + up.gs[k][3][col]) / (float) HC;
                a.mixed[(size_t) k * N + d0 + col_off + col] = sum;
                if (a.q8) up.mx[k][col_off + col] = sum;
            }
        };

        preload_up_1(d0 +  8); run_up_stage(0, 0); hc_cp_wait0(); __syncthreads();
        preload_up_0(d0 + 16); run_up_stage(1, 1); hc_cp_wait0(); __syncthreads();
        preload_up_1(d0 + 24); run_up_stage(0, 2); hc_cp_wait0(); __syncthreads();
        run_up_stage(1, 3);

        if (a.q8) {
            __syncthreads();
            for (int k = warp; k < T; k += H3_WARPS) {
                const float xi = up.mx[k][lane];
                const float amax = wmax(fabsf(xi)), sm = wsum(xi);
                const float dq = amax / 127.0f;
                block_q8_1& yq = a.q8[(size_t) k * (N / 32) + vb];
                const int8_t qv = amax == 0.0f ? 0 : (int8_t) roundf(xi / dq);
                yq.qs[lane] = qv;
                if (lane == 0) yq.ds = make_half2(__float2half(dq), __float2half(sm));
                if (a.tq) {
                    a.tq[(size_t) k * N + vb * 32 + lane] = qv;
                    if (lane == 0) a.td[(size_t) k * (N / 32) + vb] = __half2float(__float2half(dq));
                }
            }
        }
        if (vb + (int) grid < H3_BLOCKS) __syncthreads();
    }
}

template <int T, bool ONE>
__global__ void __launch_bounds__(H3_DT, 2) k_hc_v3(HcArgs a) {
    hc_v3_body<T, ONE, false>(a, HcRing{});
}

#if FNX_KPART == 0 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
template <int T, bool ONE>
__global__ void __launch_bounds__(H3_DT, 2) k_hc_v3_ring(HcArgs a, HcRing hr) {
    hc_v3_body<T, ONE, true>(a, hr);
}

template <int T> void hc_v3_ring_launch(const HcArgs& a, const HcRing& hr, cudaStream_t st, bool one, int grid) {
    if constexpr (T <= 8) {
        if (one) {
            k_hc_v3_ring<T, true><<<grid, H3_DT, 0, st>>>(a, hr);
            return;
        }
    }
    k_hc_v3_ring<T, false><<<grid, H3_DT, 0, st>>>(a, hr);
}
#endif

template <int T> void hc_v3_launch(const HcArgs& a, cudaStream_t st, bool one, int grid) {
    if constexpr (T <= 8) {
        if (one) {
            k_hc_v3<T, true><<<grid, H3_DT, 0, st>>>(a);
            return;
        }
    }
    k_hc_v3<T, false><<<grid, H3_DT, 0, st>>>(a);
}
#endif
#endif

}  // namespace
