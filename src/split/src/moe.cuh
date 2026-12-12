// The routed experts in three launches (included by kernels.cu, after k_mmvq's helpers):
//   router + route: the logits, top-10 per token, their weights, and the job list (one job per distinct expert);
//   gate|up: every job's stacked [gate; up] rows for its tokens;
//   down: each block makes its job's silu(gate) * up rows as q8_1 in shared memory, then the down rows.
// Output rows: pair t*TOPK+k. The shared expert runs beside them as dense launches into rows T*TOPK+t; the weighted
// sum happens in the ring.
namespace {

// The router and the routing in one launch. logits rows of NEXP + 1: the router's, then the shared expert's gate,
// a warp per row. The last block to finish selects each token's top 10 by logit (softmax is monotonic; ties: the lower
// index), a warp per token, the weights the selected softmax renormalized (exp(l - l_max) over the ten), and builds
// the jobs; with an ExpertCache (ec.n_slots) its first warp then plans the layer's slots (cache_plan).
constexpr int RR_THREADS = 256, RR_WPR = 2, RR_ROWS = RR_THREADS / 32 / RR_WPR;   // two warps per logit row

// one warp: the layer's jobs whose experts are in a slot keep it (ref 2: not to be taken); each other one takes the
// slot of the layer's pool that the pool's CLOCK hand reaches first with ref 0 (a ref 1 it passes drops to 0), its old
// expert pointing back at RAM. The hand goes round the pool's slots past its lent ones. list: how many took a slot,
// then their ids
__device__ void cache_plan(const Job* jobs, int nj, int layer, const ExpertCache& ec, int* list) {
    const int lane = threadIdx.x & 31, base = layer * NEXP, p = ec.pool_of[layer], lent = ec.lent[p];
    // an arena's pools hold every expert until it lends, and then only its own pool's experts can be missing
    if (ec.arena_full && (p != ec.arena_pool || lent == 0)) {
        if (lane == 0) list[0] = 0;
        return;
    }
    const int s0 = ec.s0[p] + lent, n = ec.n[p] - lent;
    for (int j = lane; j < nj; j += 32)
        if (const int s = ec.slot_of[base + jobs[j].w]; s >= 0) ec.ref[s] = 2;
    __syncwarp();
    int hand = ec.hand[p] - s0, k = 0;   // within the slots not lent
    if (hand < 0 || hand >= n) hand = 0;
    // the misses found 32 jobs at a time (a load each, side by side), then taken in job order
    for (int j0 = 0; j0 < nj; j0 += 32) {
        unsigned miss = __ballot_sync(0xffffffffu, j0 + lane < nj && ec.slot_of[base + jobs[j0 + lane].w] < 0);
        while (miss) {
            const int g = base + jobs[j0 + __ffs(miss) - 1].w;
            miss &= miss - 1;
            int victim = -1;
            while (victim < 0) {
                const int idx = s0 + (hand + lane) % n;
                const unsigned char r = ec.ref[idx];
                const unsigned free = __ballot_sync(0xffffffffu, r == 0);
                const int f = free ? __ffs(free) - 1 : 32;
                if (lane < f && r == 1) ec.ref[idx] = 0;
                if (free) victim = s0 + (hand + f) % n;
                hand = (hand + (free ? f + 1 : 32)) % n;
            }
            if (lane == 0) {
                if (const int o = ec.owner[victim]; o >= 0) {
                    ec.slot_of[o] = -1;
                    ec.ep_gu[o] = ec.host_gu[o];
                    ec.ep_dn[o] = ec.host_dn[o];
                }
                ec.owner[victim] = g;
                ec.slot_of[g] = victim;
                ec.ref[victim] = 2;
                char* at = ec.pool[p] + (size_t) (victim - ec.s0[p]) * ec.slot_bytes[p];
                ec.ep_gu[g] = at;
                ec.ep_dn[g] = at + ec.dn_off[p];
                list[1 + k] = g;
            }
            ++k;
            __syncwarp();
        }
    }
    for (int j = lane; j < nj; j += 32) ec.ref[ec.slot_of[base + jobs[j].w]] = 1;
    if (lane == 0) {
        ec.hand[p] = s0 + hand;
        list[0] = k;
    }
}

// Top-K expert selection + O(1) warp-ballot prefix-sum job builder (replaces O(P^2) serial loop),
// shared by both k_router_route (unsharded) and k_router_route_sharded (row-sharded FP32 + P2P AllGather).
template <int T>
__device__ __forceinline__ void router_select_and_build_jobs(const float* __restrict__ logits, int* __restrict__ topi,
                                                             float* __restrict__ topw, Job* __restrict__ gu, Job* __restrict__ dn,
                                                             int* __restrict__ njobs, unsigned* __restrict__ counter,
                                                             const ExpertCache& ec, int layer, int* list) {
    constexpr int L = NEXP + 1, P = T * TOPK;
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31;
    // top-TOPK per token: warp w takes tokens w, w + 8, ...; lane l holds experts l + 32 i
    __shared__ int ex[MAXT * TOPK];
    static_assert(P < RR_THREADS, "a thread per pick and one more (the job count) below");
#pragma unroll 1
    for (int t = warp; t < T; t += RR_THREADS / 32) {
        float v[NEXP / 32];
#pragma unroll
        for (int i = 0; i < NEXP / 32; ++i) v[i] = __ldcg(logits + (size_t) t * L + lane + 32 * i);
        unsigned taken = 0;
        float top0 = 0.f, z = 0.f, wk = 0.f;
#pragma unroll 1
        for (int k = 0; k < TOPK; ++k) {
            float bv = -INFINITY;
            int bi = NEXP;
#pragma unroll
            for (int i = 0; i < NEXP / 32; ++i)
                if (!(taken >> i & 1u) && v[i] > bv) { bv = v[i]; bi = lane + 32 * i; }
#pragma unroll
            for (int o = 16; o; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if ((bi & 31) == lane) taken |= 1u << (bi >> 5);
            if (k == 0) top0 = bv;
            const float ek = __expf(bv - top0);
            z += ek;
            if (lane == k) {
                wk = ek;
                topi[t * TOPK + k] = bi;
                ex[t * TOPK + k] = bi;
            }
        }
        if (lane < TOPK) topw[t * TOPK + lane] = wk / z;
    }
    __syncthreads();
    // jobs: one per distinct expert, numbered in the order of each expert's first pick via O(1) warp-ballot prefix sum
    __shared__ int firstpair[NEXP], slots[NEXP], jobof[NEXP];
    __shared__ int warp_cnt[RR_THREADS / 32], warp_off[RR_THREADS / 32];
    for (int x2 = e; x2 < NEXP; x2 += RR_THREADS) {
        firstpair[x2] = P;
        slots[x2] = 0;
    }
    __syncthreads();
    const int my_ex = e < P ? ex[e] : 0;
    if (e < P) atomicMin(&firstpair[my_ex], e);
    __syncthreads();
    const bool is_first = (e < P) && (firstpair[my_ex] == e);
    const unsigned bmask = __ballot_sync(0xffffffffu, is_first);
    const int in_warp = __popc(bmask & ((1u << lane) - 1u));
    if (lane == 0) warp_cnt[warp] = __popc(bmask);
    __syncthreads();
    __shared__ int nj;
    if (warp == 0) {
        constexpr int NW = RR_THREADS / 32;
        int c_val = (lane < NW) ? warp_cnt[lane] : 0;
        int inc = c_val;
#pragma unroll
        for (int o = 1; o < NW; o <<= 1) {
            const int prev = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o) inc += prev;
        }
        if (lane < NW) warp_off[lane] = inc - c_val;
        if (lane == NW - 1) {
            njobs[0] = nj = inc;
            *counter = 0u;
        }
    }
    __syncthreads();
    if (is_first) {
        const int j = warp_off[warp] + in_warp;
        jobof[my_ex] = j;
        gu[j].w = dn[j].w = my_ex;
    }
    __syncthreads();
    if (e < P) {
        const int j = jobof[my_ex], s = atomicAdd(&slots[my_ex], 1);
        gu[j].y[s] = e / TOPK;
        gu[j].out[s] = dn[j].y[s] = dn[j].out[s] = e;
    }
    __syncthreads();
    if (is_first) gu[jobof[my_ex]].n = dn[jobof[my_ex]].n = slots[my_ex];
    if (!ec.n_slots) return;
    __syncthreads();
    if (warp == 0) cache_plan(gu, nj, layer, ec, list);
}

template <int T, bool BF16W = false>
__global__ void __launch_bounds__(RR_THREADS, 2) k_router_route(const void* __restrict__ W_raw, const float* __restrict__ x,
                                                            float* __restrict__ logits, int* __restrict__ topi,
                                                            float* __restrict__ topw, Job* __restrict__ gu, Job* __restrict__ dn,
                                                            int* __restrict__ njobs, unsigned* __restrict__ counter,
                                                            const ExpertCache ec, int layer, int* list, const ShexpUp su) {
    static_assert(RR_THREADS == Q8S_THREADS, "the shared expert's q8s blocks in the router's launch");
    constexpr int NC = N / 4 / 32 / RR_WPR, L = NEXP + 1;   // float4 chunks per lane
    const int nrr = (int) gridDim.x - su.blocks;              // the router's own blocks; the shared expert's after them
    if ((int) blockIdx.x >= nrr) {
        shexp_up_block<T>(su, blockIdx.x - nrr);
        return;
    }
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31, rw = warp / RR_WPR, half = warp % RR_WPR;
    const int row = blockIdx.x * RR_ROWS + rw;
    __shared__ float rsum[T][RR_THREADS / 32];
    if (row < L) {
        float4 wv[NC];
        if constexpr (BF16W) {
            const uint2* w2 = reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(W_raw) + (size_t) row * N) + half * NC * 32;
#pragma unroll
            for (int i = 0; i < NC; ++i) {
                const uint2 p = __ldg(w2 + i * 32 + lane);
                wv[i] = make_float4(
                    __uint_as_float((p.x & 0xffffu) << 16),
                    __uint_as_float(p.x & 0xffff0000u),
                    __uint_as_float((p.y & 0xffffu) << 16),
                    __uint_as_float(p.y & 0xffff0000u));
            }
        } else {
            const float4* w4 = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(W_raw) + (size_t) row * N) + half * NC * 32;
#pragma unroll
            for (int i = 0; i < NC; ++i) wv[i] = __ldg(w4 + i * 32 + lane);
        }
#pragma unroll 1
        for (int t = 0; t < T; t += 2) {
            const bool two = t + 1 < T;
            const float4* x4 = reinterpret_cast<const float4*>(x + (size_t) t * N) + half * NC * 32;
            const float4* y4 = two ? x4 + N / 4 : x4;
            float a = 0.f, c = 0.f;
#pragma unroll
            for (int i = 0; i < NC; ++i) {
                const float4 b = x4[i * 32 + lane], d = y4[i * 32 + lane];
                a += wv[i].x * b.x + wv[i].y * b.y + wv[i].z * b.z + wv[i].w * b.w;
                c += wv[i].x * d.x + wv[i].y * d.y + wv[i].z * d.z + wv[i].w * d.w;
            }
            a = wsum(a);
            c = wsum(c);
            if (lane == 0) {
                rsum[t][warp] = a;
                if (two) rsum[t + 1][warp] = c;
            }
        }
    }
    __syncthreads();
    for (int q = e; q < T * RR_ROWS; q += RR_THREADS) {
        const int t = q / RR_ROWS, r = q % RR_ROWS, lrow = blockIdx.x * RR_ROWS + r;
        if (lrow < L) logits[(size_t) t * L + lrow] = rsum[t][r * RR_WPR] + rsum[t][r * RR_WPR + 1];
    }
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (e == 0) last = atomicAdd(counter, 1u) == (unsigned) nrr - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    router_select_and_build_jobs<T>(logits, topi, topw, gu, dn, njobs, counter, ec, layer, list);
}

// Branchless 6-bit scale and min extraction for Q4_K sub-block pair (2*jg, 2*jg+1) from the 16-byte header.
__device__ __forceinline__ void dn_q4k_scale_min_pair(const uint4& hdr, int jg, float& sc0, float& m0, float& sc1, float& m1) {
    const int sh = (jg & 1) * 16;
    const uint32_t s0 = (hdr.y >> sh) & 0xFFFFu;
    const uint32_t s2 = (hdr.z >> sh) & 0xFFFFu;
    const uint32_t s4 = (hdr.w >> sh) & 0xFFFFu;
    const uint32_t sc_pair = (jg < 2) ? (s0 & 0x3F3Fu) : ((s4 & 0x0F0Fu) | ((s0 & 0xC0C0u) >> 2));
    const uint32_t m_pair  = (jg < 2) ? (s2 & 0x3F3Fu) : (((s4 >> 4) & 0x0F0Fu) | ((s2 & 0xC0C0u) >> 2));
    sc0 = (float) (sc_pair & 0xFFu);
    sc1 = (float) (sc_pair >> 8);
    m0  = (float) (m_pair & 0xFFu);
    m1  = (float) (m_pair >> 8);
}

// rows of one job: tmp[j] = W row . y[ID_YS ? j : ys[j]] for j < n <= TT, G lanes per row
template <ggml_type type, int G, int TT, bool ID_YS = false>
__device__ __forceinline__ void job_rows(const char* wr, bool live, int ncols, int n, const block_q8_1* y, const int* ys,
                                         int y_stride, float* tmp) {
    if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
        // Weight-hoisted coalesced Q4_K / Q5_K path: 8 lanes per 256-weight super-block (144 B Q4_K / 176 B Q5_K;
        // each lane loads 16 B = uint4 of qs -> one coalesced 128-byte LDG.E.128 per row), unpacking scales/mins
        // and high bits once and reusing weights across all j < n tokens in registers.
        constexpr bool IS_Q5 = (type == GGML_TYPE_Q5_K);
        constexpr int per_blk = 8;
        constexpr size_t blk_bytes = IS_Q5 ? 176u : 144u;
        constexpr size_t qs_off = IS_Q5 ? 48u : 16u;
        static_assert(G >= per_blk && G % per_blk == 0, "G must cover a Q4_K/Q5_K block (8 lanes)");
        constexpr int bpi = G / per_blk;
        const int gl = threadIdx.x % G, bpr = ncols / QK_K;
        const int sub = gl % per_blk;       // 0..7
        const int jg = sub >> 1;            // 0..3 (32-byte qs chunk: sub-blocks 2*jg, 2*jg+1)
        const int q_half = sub & 1;         // 0 or 1 (16-byte half of the 32-byte chunk)
        const int q8_off = q_half * 4;      // 4 int32s (16 int8s) per half
        if (live) {
#pragma unroll 1
            for (int kbx = gl / per_blk; kbx < bpr; kbx += bpi) {
                const char* blk = wr + (size_t) kbx * blk_bytes;
                const uint4 hdr = fnx_ldg_evict_u4(reinterpret_cast<const uint4*>(blk));
                const uint4 qv  = fnx_ldg_evict_u4(reinterpret_cast<const uint4*>(blk + qs_off + sub * 16));
                const float d    = __half2float(__ushort_as_half((uint16_t) (hdr.x & 0xFFFFu)));
                const float dmin = __half2float(__ushort_as_half((uint16_t) (hdr.x >> 16)));
                float sc0, m0, sc1, m1;
                dn_q4k_scale_min_pair(hdr, jg, sc0, m0, sc1, m1);
                const float d_sc0 = d * sc0, d_sc1 = d * sc1;
                const float dm_m0 = dmin * m0, dm_m1 = dmin * m1;
                uint32_t u0_lo = qv.x & 0x0F0F0F0Fu, u0_hi = (qv.x >> 4) & 0x0F0F0F0Fu;
                uint32_t u1_lo = qv.y & 0x0F0F0F0Fu, u1_hi = (qv.y >> 4) & 0x0F0F0F0Fu;
                uint32_t u2_lo = qv.z & 0x0F0F0F0Fu, u2_hi = (qv.z >> 4) & 0x0F0F0F0Fu;
                uint32_t u3_lo = qv.w & 0x0F0F0F0Fu, u3_hi = (qv.w >> 4) & 0x0F0F0F0Fu;
                if constexpr (IS_Q5) {
                    const uint4 hv = fnx_ldg_evict_u4(reinterpret_cast<const uint4*>(blk + 16 + q_half * 16));
                    const int sh_lo = 2 * jg, sh_hi = 2 * jg + 1;
                    u0_lo |= ((hv.x >> sh_lo) & 0x01010101u) << 4;
                    u0_hi |= ((hv.x >> sh_hi) & 0x01010101u) << 4;
                    u1_lo |= ((hv.y >> sh_lo) & 0x01010101u) << 4;
                    u1_hi |= ((hv.y >> sh_hi) & 0x01010101u) << 4;
                    u2_lo |= ((hv.z >> sh_lo) & 0x01010101u) << 4;
                    u2_hi |= ((hv.z >> sh_hi) & 0x01010101u) << 4;
                    u3_lo |= ((hv.w >> sh_lo) & 0x01010101u) << 4;
                    u3_hi |= ((hv.w >> sh_hi) & 0x01010101u) << 4;
                }
                const int q0_lo = (int) u0_lo, q0_hi = (int) u0_hi;
                const int q1_lo = (int) u1_lo, q1_hi = (int) u1_hi;
                const int q2_lo = (int) u2_lo, q2_hi = (int) u2_hi;
                const int q3_lo = (int) u3_lo, q3_hi = (int) u3_hi;
                const int kby = kbx * 8 + jg * 2;
#pragma unroll
                for (int j = 0; j < TT; ++j) {
                    if constexpr (TT > 1) { if (j >= n) break; }
                    const int yrow = ID_YS ? j : ys[j];
                    const block_q8_1* yb = y + (size_t) yrow * y_stride + kby;
                    const int* a0 = reinterpret_cast<const int*>(yb[0].qs) + q8_off;
                    const int* a1 = reinterpret_cast<const int*>(yb[1].qs) + q8_off;
                    const int al0 = a0[0], al1 = a0[1], al2 = a0[2], al3 = a0[3];
                    const int ah0 = a1[0], ah1 = a1[1], ah2 = a1[2], ah3 = a1[3];
                    int dl = ggml_cuda_dp4a(q0_lo, al0, 0);
                    dl = ggml_cuda_dp4a(q1_lo, al1, dl);
                    dl = ggml_cuda_dp4a(q2_lo, al2, dl);
                    dl = ggml_cuda_dp4a(q3_lo, al3, dl);
                    int dh = ggml_cuda_dp4a(q0_hi, ah0, 0);
                    dh = ggml_cuda_dp4a(q1_hi, ah1, dh);
                    dh = ggml_cuda_dp4a(q2_hi, ah2, dh);
                    dh = ggml_cuda_dp4a(q3_hi, ah3, dh);
                    int sl = ggml_cuda_dp4a(0x01010101, al0, 0);
                    sl = ggml_cuda_dp4a(0x01010101, al1, sl);
                    sl = ggml_cuda_dp4a(0x01010101, al2, sl);
                    sl = ggml_cuda_dp4a(0x01010101, al3, sl);
                    int sh = ggml_cuda_dp4a(0x01010101, ah0, 0);
                    sh = ggml_cuda_dp4a(0x01010101, ah1, sh);
                    sh = ggml_cuda_dp4a(0x01010101, ah2, sh);
                    sh = ggml_cuda_dp4a(0x01010101, ah3, sh);
                    const float d8l = __low2float(yb[0].ds);
                    const float d8h = __low2float(yb[1].ds);
                    tmp[j] += d8l * (d_sc0 * (float) dl - dm_m0 * (float) sl)
                            + d8h * (d_sc1 * (float) dh - dm_m1 * (float) sh);
                }
            }
        }
    } else {
        constexpr int qk = ggml_cuda_type_traits<type>::qk, qi = ggml_cuda_type_traits<type>::qi, vdr = vdr_of<type>();
        constexpr int per_block = qi / vdr;
        static_assert(G >= per_block && G % per_block == 0, "G must cover a block");
        constexpr int bpi = G / per_block;
        const int gl = threadIdx.x % G, bpr = ncols / qk;
        if (live) {
            if constexpr (type == GGML_TYPE_Q8_0) {
                // Hoist block_q8_0 weight loads (scale + 2x int32 packed int8) once across all j < n rows of the job (0-ULP bit-exact).
#pragma unroll 1
                for (int kbx = gl / per_block; kbx < bpr; kbx += bpi) {
                    const int kby = kbx * (qk / QK8_1), kqs = vdr * (gl % per_block);
                    const block_q8_0* bx = reinterpret_cast<const block_q8_0*>(wr) + kbx;
                    const float dx = __half2float(bx->d);
                    const int v0 = get_int_b2(bx->qs, kqs + 0);
                    const int v1 = get_int_b2(bx->qs, kqs + 1);
#pragma unroll
                    for (int j = 0; j < TT; ++j)
                        if (j < n) {
                            const int yrow = ID_YS ? j : ys[j];
                            const block_q8_1* by = y + (size_t) yrow * y_stride + kby;
                            const int u0 = get_int_b4(by->qs, kqs + 0);
                            const int u1 = get_int_b4(by->qs, kqs + 1);
                            int sumi = ggml_cuda_dp4a(v0, u0, 0);
                            sumi = ggml_cuda_dp4a(v1, u1, sumi);
                            tmp[j] += (float) sumi * (dx * __low2float(by->ds));
                        }
                }
            } else {
#pragma unroll 1
                for (int kbx = gl / per_block; kbx < bpr; kbx += bpi) {
                    const int kby = kbx * (qk / QK8_1), kqs = vdr * (gl % per_block);
#pragma unroll
                    for (int j = 0; j < TT; ++j)
                        if (j < n) {
                            const int yrow = ID_YS ? j : ys[j];
                            tmp[j] += vdot<type>(wr, y + (size_t) yrow * y_stride + kby, kbx, kqs);
                        }
                }
            }
        }
    }
}

// TT: the most rows a job has in this launch (the window's T): the loop unrolls that far, not to MAXT
template <int G, int TT = MAXT>
__device__ __forceinline__ void job_store(const float* tmp, int n, bool live, int row, const int* outs, float* out, int out_stride) {
    const int gl = threadIdx.x % G;
#pragma unroll
    for (int j = 0; j < TT; ++j) {
        if (j >= n) break;
        float v = tmp[j];
#pragma unroll
        for (int o = G / 2; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (live && gl == 0) out[(size_t) outs[j] * out_stride + row] = v;
    }
}

// one thread's dot of U columns of a weight row (its unit `u`) with one q8_1 activation row
template <ggml_type type, int U>
__device__ __forceinline__ float unit_dot(const char* wrow, int u, const block_q8_1* y) {
    constexpr int qk = ggml_cuda_type_traits<type>::qk, qi = ggml_cuda_type_traits<type>::qi, vdr = vdr_of<type>();
    float s = 0.f;
    if constexpr (U % qk == 0) {
#pragma unroll
        for (int b = 0; b < U / qk; ++b) {
            const int kbx = u * (U / qk) + b;
#pragma unroll
            for (int i = 0; i < qi / vdr; ++i) s += vdot<type>(wrow, y + kbx * (qk / QK8_1), kbx, vdr * i);
        }
    } else {
        __trap();   // a type whose blocks are wider than the unit: the launcher refuses it
    }
    return s;
}

#include "moe_w.cuh"

// gate|up: rows [0, 2 * ffs) of each job [0, *njobs)
template <ggml_type TA, int G, int TT>
__global__ void __launch_bounds__(MMVQ_THREADS, 4) k_moe_gu(MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
                                                       const block_q8_1* __restrict__ y, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    const int row = blockIdx.x * (MMVQ_THREADS / G) + threadIdx.x / G;
    const bool live = row < w.nrows;
    const int r = live ? row : 0;
    const char* wr = moe_expert(w, jb.w) + (size_t) r * w.row_a;
    constexpr bool HOISTED = (TA == GGML_TYPE_Q4_K || TA == GGML_TYPE_Q5_K || TA == GGML_TYPE_Q8_0);
    if constexpr (!HOISTED && TT > 4) {
#pragma unroll 1
        for (int b0 = 0; b0 < jb.n; b0 += 4) {
            const int nb = min(4, jb.n - b0);
            float tmp[4] = {};
            job_rows<TA, G, 4>(wr, live, w.ncols, nb, y, jb.y + b0, w.ncols / 32, tmp);
            job_store<G, 4>(tmp, nb, live, row, jb.out + b0, out, w.nrows);
        }
    } else {
        float tmp[TT] = {};
        job_rows<TA, G, TT>(wr, live, w.ncols, jb.n, y, jb.y, w.ncols / 32, tmp);
        job_store<G, TT>(tmp, jb.n, live, row, jb.out, out, w.nrows);
    }
}

// down: one block per (job, rows_per_block rows). The block first makes its tokens' h = silu(gate) * up (gu rows
// jb.y[j] of [gate (ffs) | up (ffs)]) as q8_1 in shared memory; thread (row, u) then dots its 32-column unit u of the
// row with each token's h, and the block sums a row's units into out row jb.out[j]
constexpr int DN_THREADS = 256, DN_U = 32, DN_MAXB = FF_CARD_MAX / 32 > 8 ? FF_CARD_MAX / 32 : 8;   // DN_MAXB: ffs / 32 on any card

// every pair's h for k_moe_down, made once by k_moe_h (each of the ~70 down blocks of a job made its own). One MoE runs at
// a time on a card (its window's stream), so one buffer per card
__device__ block_q8_1 g_moe_hq[MAXT * TOPK][DN_MAXB];

// h = silu(gate) * up of pair row e of gu ([gate (ffs) | up (ffs)]) as q8_1, a warp per (pair, 32 columns)
__global__ void k_moe_h(const float* __restrict__ gu, int ffs, int npairs) {
    const int nb = ffs / DN_U, q = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (q >= npairs * nb) return;
    const int e = q / nb, b = q % nb;
    const float* g = gu + (size_t) e * 2 * ffs;
    const float xi = silu_(g[b * 32 + lane]) * g[ffs + b * 32 + lane];
    const float amax = wmax(fabsf(xi)), sm = wsum(xi);
    const float d = amax / 127.0f;
    block_q8_1& h = g_moe_hq[e][b];
    h.qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
    if (lane == 0) h.ds = make_half2(__float2half(d), __float2half(sm));
}

// PRE: the pairs' h made by k_moe_h or fused gu (past 8 rows: kbench 16 rows 82.9 -> 70.7 us); else each block makes its own.
// Uses dynamic SMEM for hq (T * nb * 36 B = 144 B at T=1, ffs=128 vs 8,080 B static) + optional dn_part when nb != 4.
template <ggml_type TA, bool PRE>
__device__ __forceinline__ void moe_down_body(MoeW w, const Job& jb, const float* __restrict__ gu, float* __restrict__ out,
                                              int T_cap, const block_q8_1* __restrict__ hq_in, char* dn_smem, int bx) {
    const int ffs = w.ncols, nb = ffs / DN_U, n = jb.n;
    block_q8_1* hq = reinterpret_cast<block_q8_1*>(dn_smem);
    const size_t hq_bytes = ((size_t) T_cap * nb * sizeof(block_q8_1) + 15u) & ~15u;
    float(*part)[DN_THREADS] = reinterpret_cast<float(*)[DN_THREADS]>(dn_smem + hq_bytes);
    if constexpr (PRE) {
        static_assert(sizeof(block_q8_1) == 36, "a q8_1 block is 9 words");
        for (int q = threadIdx.x; q < n * nb * 9; q += DN_THREADS) {
            const int jb9 = q / 9, j = jb9 / nb, b = jb9 % nb;
            const block_q8_1* src = hq_in ? (hq_in + (size_t) jb.y[j] * nb + b) : &g_moe_hq[jb.y[j]][b];
            reinterpret_cast<int*>(&hq[j * nb + b])[q % 9] = reinterpret_cast<const int*>(src)[q % 9];
        }
    } else {
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        for (int q = warp; q < n * nb; q += DN_THREADS / 32) {
            const int j = q / nb, b = q % nb;
            const float* g = gu + (size_t) jb.y[j] * 2 * ffs;
            const float xi = silu_(g[b * 32 + lane]) * g[ffs + b * 32 + lane];
            const float amax = wmax(fabsf(xi)), sm = wsum(xi);
            const float d = amax / 127.0f;
            hq[j * nb + b].qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
            if (lane == 0) hq[j * nb + b].ds = make_half2(__float2half(d), __float2half(sm));
        }
    }
    __syncthreads();
    const int rpb = DN_THREADS / nb, r = threadIdx.x / nb, u = threadIdx.x % nb;
    const int row = bx * rpb + r;
    const bool live = r < rpb && row < w.nrows;
    if (nb == 4) {
        // Fast path for ffs == 128 (4 32-element units): 4 adjacent lanes own the 4 units of a row.
        // Zero dn_part smem, zero second __syncthreads(), exact ((p0+p1)+p2)+p3 summation order (0-ULP bit-exact).
        const char* wr = live ? (moe_expert(w, jb.w) + (size_t) row * w.row_a) : nullptr;
        if constexpr (TA == GGML_TYPE_Q4_1) {
            half2 dm4 = make_half2(__ushort_as_half(0), __ushort_as_half(0));
            int w0 = 0, w1 = 0, w2 = 0, w3 = 0;
            if (live) {
                const block_q4_1* bx = reinterpret_cast<const block_q4_1*>(wr) + u;
                dm4 = bx->dm;
                w0 = get_int_b4(bx->qs, 0);
                w1 = get_int_b4(bx->qs, 1);
                w2 = get_int_b4(bx->qs, 2);
                w3 = get_int_b4(bx->qs, 3);
            }
            for (int j = 0; j < n; ++j) {
                float p = 0.f;
                if (live) {
                    const block_q8_1* by = &hq[j * 4 + u];
                    int sumi0 = 0;
                    sumi0 = ggml_cuda_dp4a((w0 >> 0) & 0x0F0F0F0F, get_int_b4(by->qs, 0), sumi0);
                    sumi0 = ggml_cuda_dp4a((w0 >> 4) & 0x0F0F0F0F, get_int_b4(by->qs, 4), sumi0);
                    sumi0 = ggml_cuda_dp4a((w1 >> 0) & 0x0F0F0F0F, get_int_b4(by->qs, 1), sumi0);
                    sumi0 = ggml_cuda_dp4a((w1 >> 4) & 0x0F0F0F0F, get_int_b4(by->qs, 5), sumi0);
                    int sumi1 = 0;
                    sumi1 = ggml_cuda_dp4a((w2 >> 0) & 0x0F0F0F0F, get_int_b4(by->qs, 2), sumi1);
                    sumi1 = ggml_cuda_dp4a((w2 >> 4) & 0x0F0F0F0F, get_int_b4(by->qs, 6), sumi1);
                    sumi1 = ggml_cuda_dp4a((w3 >> 0) & 0x0F0F0F0F, get_int_b4(by->qs, 3), sumi1);
                    sumi1 = ggml_cuda_dp4a((w3 >> 4) & 0x0F0F0F0F, get_int_b4(by->qs, 7), sumi1);
#ifdef FAST_FP16_AVAILABLE
                    const float2 tmp = __half22float2(__hmul2(dm4, by->ds));
                    const float d4d8 = tmp.x;
                    const float m4s8_h = tmp.y * 0.5f;
#else
                    const float2 dm4f = __half22float2(dm4);
                    const float2 ds8f = __half22float2(by->ds);
                    const float d4d8 = dm4f.x * ds8f.x;
                    const float m4s8_h = (dm4f.y * ds8f.y) * 0.5f;
#endif
                    p += (float) sumi0 * d4d8 + m4s8_h;
                    p += (float) sumi1 * d4d8 + m4s8_h;
                }
                const float p1 = __shfl_down_sync(0xffffffffu, p, 1);
                const float p2 = __shfl_down_sync(0xffffffffu, p, 2);
                const float p3 = __shfl_down_sync(0xffffffffu, p, 3);
                if (live && u == 0) out[(size_t) jb.out[j] * w.nrows + row] = ((p + p1) + p2) + p3;
            }
        } else if constexpr (TA == GGML_TYPE_Q5_1) {
            half2 dm5 = make_half2(__ushort_as_half(0), __ushort_as_half(0));
            int v0 = 0, v1 = 0, v2 = 0, v3 = 0, v4 = 0, v5 = 0, v6 = 0, v7 = 0;
            if (live) {
                const block_q5_1* bx = reinterpret_cast<const block_q5_1*>(wr) + u;
                dm5 = bx->dm;
                const int qh = get_int_b4(bx->qh, 0);
                auto unpack_q5 = [](int vl, int vh, int& lo, int& hi) {
                    lo = (vl >> 0) & 0x0F0F0F0F;
                    lo |= (vh << 4) & 0x00000010;
                    lo |= (vh << 11) & 0x00001000;
                    lo |= (vh << 18) & 0x00100000;
                    lo |= (vh << 25) & 0x10000000;
                    hi = (vl >> 4) & 0x0F0F0F0F;
                    hi |= (vh >> 12) & 0x00000010;
                    hi |= (vh >> 5) & 0x00001000;
                    hi |= (vh << 2) & 0x00100000;
                    hi |= (vh << 9) & 0x10000000;
                };
                unpack_q5(get_int_b4(bx->qs, 0), qh >> 0, v0, v1);
                unpack_q5(get_int_b4(bx->qs, 1), qh >> 4, v2, v3);
                unpack_q5(get_int_b4(bx->qs, 2), qh >> 8, v4, v5);
                unpack_q5(get_int_b4(bx->qs, 3), qh >> 12, v6, v7);
            }
            for (int j = 0; j < n; ++j) {
                float p = 0.f;
                if (live) {
                    const block_q8_1* by = &hq[j * 4 + u];
                    int sumi0 = 0;
                    sumi0 = ggml_cuda_dp4a(v0, get_int_b4(by->qs, 0), sumi0);
                    sumi0 = ggml_cuda_dp4a(v1, get_int_b4(by->qs, 4), sumi0);
                    sumi0 = ggml_cuda_dp4a(v2, get_int_b4(by->qs, 1), sumi0);
                    sumi0 = ggml_cuda_dp4a(v3, get_int_b4(by->qs, 5), sumi0);
                    int sumi1 = 0;
                    sumi1 = ggml_cuda_dp4a(v4, get_int_b4(by->qs, 2), sumi1);
                    sumi1 = ggml_cuda_dp4a(v5, get_int_b4(by->qs, 6), sumi1);
                    sumi1 = ggml_cuda_dp4a(v6, get_int_b4(by->qs, 3), sumi1);
                    sumi1 = ggml_cuda_dp4a(v7, get_int_b4(by->qs, 7), sumi1);
#ifdef FAST_FP16_AVAILABLE
                    const float2 tmp = __half22float2(__hmul2(dm5, by->ds));
                    const float d5d8 = tmp.x;
                    const float m5s8_h = tmp.y * 0.5f;
#else
                    const float2 dm5f = __half22float2(dm5);
                    const float2 ds8f = __half22float2(by->ds);
                    const float d5d8 = dm5f.x * ds8f.x;
                    const float m5s8_h = (dm5f.y * ds8f.y) * 0.5f;
#endif
                    p += (float) sumi0 * d5d8 + m5s8_h;
                    p += (float) sumi1 * d5d8 + m5s8_h;
                }
                const float p1 = __shfl_down_sync(0xffffffffu, p, 1);
                const float p2 = __shfl_down_sync(0xffffffffu, p, 2);
                const float p3 = __shfl_down_sync(0xffffffffu, p, 3);
                if (live && u == 0) out[(size_t) jb.out[j] * w.nrows + row] = ((p + p1) + p2) + p3;
            }
        } else {
            for (int j = 0; j < n; ++j) {
                const float p = live ? unit_dot<TA, DN_U>(wr, u, &hq[j * 4]) : 0.f;
                const float p1 = __shfl_down_sync(0xffffffffu, p, 1);
                const float p2 = __shfl_down_sync(0xffffffffu, p, 2);
                const float p3 = __shfl_down_sync(0xffffffffu, p, 3);
                if (live && u == 0) out[(size_t) jb.out[j] * w.nrows + row] = ((p + p1) + p2) + p3;
            }
        }
    } else {
        if (live) {
            const char* wr = moe_expert(w, jb.w) + (size_t) row * w.row_a;
            for (int j = 0; j < n; ++j) part[j][threadIdx.x] = unit_dot<TA, DN_U>(wr, u, &hq[j * nb]);
        }
        __syncthreads();
        for (int e = threadIdx.x; e < n * rpb; e += DN_THREADS) {
            const int j = e / rpb, rr = e % rpb, orow = bx * rpb + rr;
            if (orow >= w.nrows) continue;
            float s = 0.f;
            for (int k = 0; k < nb; ++k) s += part[j][rr * nb + k];
            out[(size_t) jb.out[j] * w.nrows + orow] = s;
        }
    }
}

template <ggml_type TA, bool PRE>
__global__ void __launch_bounds__(DN_THREADS) k_moe_down(MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
                                                        const float* __restrict__ gu, float* __restrict__ out,
                                                        int T_cap, const block_q8_1* __restrict__ hq_in = nullptr) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    extern __shared__ char dn_smem[];
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    moe_down_body<TA, PRE>(w, jb, gu, out, T_cap, hq_in, dn_smem, blockIdx.x);
}

// 0-ULP bit-exact 128-element half-superblock dot helper (4 lanes per row: u = 0..3):
// Exact FP32 d * sc * d8 math (zero FP16 sub-block rounding or subnormal flush; 0-ULP identical to unsplit Q4_K/Q5_K/IQ4_XS).
template <int TYPE128>
__device__ __forceinline__ float dot_blk128_lane(const char* blk, int u, const block_q8_1* hq_row) {
    if constexpr (TYPE128 == T_Q4_K_128 || TYPE128 == T_Q5_K_128) {
        constexpr bool IS_Q5 = (TYPE128 == T_Q5_K_128);
        constexpr size_t qs_off = IS_Q5 ? 32u : 16u;
        const int jg = u >> 1, q_half = u & 1, q8_off = q_half * 4;
        const uint4 hdr = fnx_ldg_evict_u4(reinterpret_cast<const uint4*>(blk));
        const uint4 qv  = fnx_ldg_evict_u4(reinterpret_cast<const uint4*>(blk + qs_off + u * 16));
        const float d    = __half2float(__ushort_as_half((uint16_t) (hdr.x & 0xFFFFu)));
        const float dmin = __half2float(__ushort_as_half((uint16_t) (hdr.x >> 16)));
        const float sc0 = (float) ((hdr.y >> (16 * jg)) & 0xFFu);
        const float sc1 = (float) ((hdr.y >> (16 * jg + 8)) & 0xFFu);
        const float m0  = (float) ((hdr.z >> (16 * jg)) & 0xFFu);
        const float m1  = (float) ((hdr.z >> (16 * jg + 8)) & 0xFFu);
        const float d_sc0 = d * sc0, d_sc1 = d * sc1;
        const float dm_m0 = dmin * m0, dm_m1 = dmin * m1;
        uint32_t u0_lo = qv.x & 0x0F0F0F0Fu, u0_hi = (qv.x >> 4) & 0x0F0F0F0Fu;
        uint32_t u1_lo = qv.y & 0x0F0F0F0Fu, u1_hi = (qv.y >> 4) & 0x0F0F0F0Fu;
        uint32_t u2_lo = qv.z & 0x0F0F0F0Fu, u2_hi = (qv.z >> 4) & 0x0F0F0F0Fu;
        uint32_t u3_lo = qv.w & 0x0F0F0F0Fu, u3_hi = (qv.w >> 4) & 0x0F0F0F0Fu;
        if constexpr (IS_Q5) {
            const uint4 hv = fnx_ldg_evict_u4(reinterpret_cast<const uint4*>(blk + 16));
            const int sh_lo = q_half * 4 + 2 * jg, sh_hi = sh_lo + 1;
            u0_lo |= ((hv.x >> sh_lo) & 0x01010101u) << 4;
            u0_hi |= ((hv.x >> sh_hi) & 0x01010101u) << 4;
            u1_lo |= ((hv.y >> sh_lo) & 0x01010101u) << 4;
            u1_hi |= ((hv.y >> sh_hi) & 0x01010101u) << 4;
            u2_lo |= ((hv.z >> sh_lo) & 0x01010101u) << 4;
            u2_hi |= ((hv.z >> sh_hi) & 0x01010101u) << 4;
            u3_lo |= ((hv.w >> sh_lo) & 0x01010101u) << 4;
            u3_hi |= ((hv.w >> sh_hi) & 0x01010101u) << 4;
        }
        const block_q8_1* yb = hq_row + 2 * jg;
        const int* a0 = reinterpret_cast<const int*>(yb[0].qs) + q8_off;
        const int* a1 = reinterpret_cast<const int*>(yb[1].qs) + q8_off;
        const int al0 = a0[0], al1 = a0[1], al2 = a0[2], al3 = a0[3];
        const int ah0 = a1[0], ah1 = a1[1], ah2 = a1[2], ah3 = a1[3];
        int dl = ggml_cuda_dp4a((int) u0_lo, al0, 0);
        dl = ggml_cuda_dp4a((int) u1_lo, al1, dl);
        dl = ggml_cuda_dp4a((int) u2_lo, al2, dl);
        dl = ggml_cuda_dp4a((int) u3_lo, al3, dl);
        int dh = ggml_cuda_dp4a((int) u0_hi, ah0, 0);
        dh = ggml_cuda_dp4a((int) u1_hi, ah1, dh);
        dh = ggml_cuda_dp4a((int) u2_hi, ah2, dh);
        dh = ggml_cuda_dp4a((int) u3_hi, ah3, dh);
        int sl = ggml_cuda_dp4a(0x01010101, al0, 0);
        sl = ggml_cuda_dp4a(0x01010101, al1, sl);
        sl = ggml_cuda_dp4a(0x01010101, al2, sl);
        sl = ggml_cuda_dp4a(0x01010101, al3, sl);
        int sh = ggml_cuda_dp4a(0x01010101, ah0, 0);
        sh = ggml_cuda_dp4a(0x01010101, ah1, sh);
        sh = ggml_cuda_dp4a(0x01010101, ah2, sh);
        sh = ggml_cuda_dp4a(0x01010101, ah3, sh);
        const float d8l = __low2float(yb[0].ds), d8h = __low2float(yb[1].ds);
        return d8l * (d_sc0 * (float) dl - dm_m0 * (float) sl) + d8h * (d_sc1 * (float) dh - dm_m1 * (float) sh);
    } else {
        // T_IQ4_XS_128: 72 B (8-byte aligned) = {uint16_t d, uint16_t pad, int8_t sc[4], uint8_t qs[64]}
        const uint2 hdr = __ldg(reinterpret_cast<const uint2*>(blk));
        const float d = __half2float(__ushort_as_half((uint16_t) (hdr.x & 0xFFFFu)));
        const int ls_s = (int) (int8_t) ((hdr.y >> (8 * u)) & 0xFFu);
        const float dl = d * (float) ls_s;
        const uint32_t* qp = reinterpret_cast<const uint32_t*>(blk + 8 + u * 16);
        const block_q8_1* by = hq_row + u;
        int sumi = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int2 v = get_int_from_table_16((int) __ldg(qp + k), kvalues_iq4nl);
            sumi = ggml_cuda_dp4a(v.x, get_int_b4(by->qs, k + 0), sumi);
            sumi = ggml_cuda_dp4a(v.y, get_int_b4(by->qs, k + 4), sumi);
        }
        return (dl * __low2float(by->ds)) * (float) sumi;
    }
}

// 0-ULP down kernel for 128-element half-superblocks (T_Q4_K_128, T_Q5_K_128, T_IQ4_XS_128).
// Uses dynamic SMEM for hq (144 B at T=1, ffs=128!), hoists weights across all j < n tokens when ffs == 128, 0 B STACK.
template <int TYPE128, bool PRE>
__device__ __forceinline__ void moe_down_128_body(MoeW w, const Job& jb, const float* __restrict__ gu, float* __restrict__ out,
                                                  const block_q8_1* __restrict__ hq_in, block_q8_1* hq_dyn, int bx) {
    const int ffs = w.ncols, nb = ffs / DN_U, n = jb.n;
    if constexpr (PRE) {
        static_assert(sizeof(block_q8_1) == 36, "a q8_1 block is 9 words");
        for (int q = threadIdx.x; q < n * nb * 9; q += DN_THREADS) {
            const int jb9 = q / 9, j = jb9 / nb, b = jb9 % nb;
            const block_q8_1* src = hq_in ? (hq_in + (size_t) jb.y[j] * nb + b) : &g_moe_hq[jb.y[j]][b];
            reinterpret_cast<int*>(&hq_dyn[j * nb + b])[q % 9] = reinterpret_cast<const int*>(src)[q % 9];
        }
    } else {
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        for (int q = warp; q < n * nb; q += DN_THREADS / 32) {
            const int j = q / nb, b = q % nb;
            const float* g = gu + (size_t) jb.y[j] * 2 * ffs;
            const float xi = silu_(g[b * 32 + lane]) * g[ffs + b * 32 + lane];
            const float amax = wmax(fabsf(xi)), sm = wsum(xi);
            const float d = amax / 127.0f;
            hq_dyn[j * nb + b].qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
            if (lane == 0) hq_dyn[j * nb + b].ds = make_half2(__float2half(d), __float2half(sm));
        }
    }
    __syncthreads();
    constexpr int RPB = DN_THREADS / 4;   // 64 rows per CTA, 4 adjacent lanes per row
    const int r = threadIdx.x >> 2, u = threadIdx.x & 3;
    const int row = bx * RPB + r;
    const bool live = row < w.nrows;
    const char* wr = live ? (moe_expert(w, jb.w) + (size_t) row * w.row_a) : nullptr;
    constexpr size_t blk_bytes = (TYPE128 == T_Q4_K_128) ? 80u : (TYPE128 == T_Q5_K_128 ? 96u : 72u);

    if (nb == 4) {
        // Hot TP4 ffs == 128 path: hoist the entire 128-element half-superblock once across all j < n tokens!
        if constexpr (TYPE128 == T_Q4_K_128 || TYPE128 == T_Q5_K_128) {
            constexpr bool IS_Q5 = (TYPE128 == T_Q5_K_128);
            constexpr size_t qs_off = IS_Q5 ? 32u : 16u;
            const int jg = u >> 1, q_half = u & 1, q8_off = q_half * 4;
            float d_sc0 = 0.f, d_sc1 = 0.f, dm_m0 = 0.f, dm_m1 = 0.f;
            int q0_lo = 0, q0_hi = 0, q1_lo = 0, q1_hi = 0, q2_lo = 0, q2_hi = 0, q3_lo = 0, q3_hi = 0;
            if (live) {
                const uint4 hdr = fnx_ldg_evict_u4(reinterpret_cast<const uint4*>(wr));
                const uint4 qv  = fnx_ldg_evict_u4(reinterpret_cast<const uint4*>(wr + qs_off + u * 16));
                const float d    = __half2float(__ushort_as_half((uint16_t) (hdr.x & 0xFFFFu)));
                const float dmin = __half2float(__ushort_as_half((uint16_t) (hdr.x >> 16)));
                d_sc0 = d    * (float) ((hdr.y >> (16 * jg)) & 0xFFu);
                d_sc1 = d    * (float) ((hdr.y >> (16 * jg + 8)) & 0xFFu);
                dm_m0 = dmin * (float) ((hdr.z >> (16 * jg)) & 0xFFu);
                dm_m1 = dmin * (float) ((hdr.z >> (16 * jg + 8)) & 0xFFu);
                uint32_t u0_lo = qv.x & 0x0F0F0F0Fu, u0_hi = (qv.x >> 4) & 0x0F0F0F0Fu;
                uint32_t u1_lo = qv.y & 0x0F0F0F0Fu, u1_hi = (qv.y >> 4) & 0x0F0F0F0Fu;
                uint32_t u2_lo = qv.z & 0x0F0F0F0Fu, u2_hi = (qv.z >> 4) & 0x0F0F0F0Fu;
                uint32_t u3_lo = qv.w & 0x0F0F0F0Fu, u3_hi = (qv.w >> 4) & 0x0F0F0F0Fu;
                if constexpr (IS_Q5) {
                    const uint4 hv = fnx_ldg_evict_u4(reinterpret_cast<const uint4*>(wr + 16));
                    const int sh_lo = q_half * 4 + 2 * jg, sh_hi = sh_lo + 1;
                    u0_lo |= ((hv.x >> sh_lo) & 0x01010101u) << 4;
                    u0_hi |= ((hv.x >> sh_hi) & 0x01010101u) << 4;
                    u1_lo |= ((hv.y >> sh_lo) & 0x01010101u) << 4;
                    u1_hi |= ((hv.y >> sh_hi) & 0x01010101u) << 4;
                    u2_lo |= ((hv.z >> sh_lo) & 0x01010101u) << 4;
                    u2_hi |= ((hv.z >> sh_hi) & 0x01010101u) << 4;
                    u3_lo |= ((hv.w >> sh_lo) & 0x01010101u) << 4;
                    u3_hi |= ((hv.w >> sh_hi) & 0x01010101u) << 4;
                }
                q0_lo = (int) u0_lo; q0_hi = (int) u0_hi;
                q1_lo = (int) u1_lo; q1_hi = (int) u1_hi;
                q2_lo = (int) u2_lo; q2_hi = (int) u2_hi;
                q3_lo = (int) u3_lo; q3_hi = (int) u3_hi;
            }
            for (int j = 0; j < n; ++j) {
                float p = 0.f;
                if (live) {
                    const block_q8_1* yb = &hq_dyn[j * 4 + 2 * jg];
                    const int* a0 = reinterpret_cast<const int*>(yb[0].qs) + q8_off;
                    const int* a1 = reinterpret_cast<const int*>(yb[1].qs) + q8_off;
                    const int al0 = a0[0], al1 = a0[1], al2 = a0[2], al3 = a0[3];
                    const int ah0 = a1[0], ah1 = a1[1], ah2 = a1[2], ah3 = a1[3];
                    int dl = ggml_cuda_dp4a(q0_lo, al0, 0);
                    dl = ggml_cuda_dp4a(q1_lo, al1, dl);
                    dl = ggml_cuda_dp4a(q2_lo, al2, dl);
                    dl = ggml_cuda_dp4a(q3_lo, al3, dl);
                    int dh = ggml_cuda_dp4a(q0_hi, ah0, 0);
                    dh = ggml_cuda_dp4a(q1_hi, ah1, dh);
                    dh = ggml_cuda_dp4a(q2_hi, ah2, dh);
                    dh = ggml_cuda_dp4a(q3_hi, ah3, dh);
                    int sl = ggml_cuda_dp4a(0x01010101, al0, 0);
                    sl = ggml_cuda_dp4a(0x01010101, al1, sl);
                    sl = ggml_cuda_dp4a(0x01010101, al2, sl);
                    sl = ggml_cuda_dp4a(0x01010101, al3, sl);
                    int sh = ggml_cuda_dp4a(0x01010101, ah0, 0);
                    sh = ggml_cuda_dp4a(0x01010101, ah1, sh);
                    sh = ggml_cuda_dp4a(0x01010101, ah2, sh);
                    sh = ggml_cuda_dp4a(0x01010101, ah3, sh);
                    const float d8l = __low2float(yb[0].ds), d8h = __low2float(yb[1].ds);
                    p = d8l * (d_sc0 * (float) dl - dm_m0 * (float) sl) + d8h * (d_sc1 * (float) dh - dm_m1 * (float) sh);
                }
                const float p1 = __shfl_down_sync(0xffffffffu, p, 1);
                const float p2 = __shfl_down_sync(0xffffffffu, p, 2);
                const float p3 = __shfl_down_sync(0xffffffffu, p, 3);
                if (live && u == 0) out[(size_t) jb.out[j] * w.nrows + row] = ((p + p1) + p2) + p3;
            }
        } else {
            // T_IQ4_XS_128 hoisted path: unpack 4x uint32 via kvalues_iq4nl once across all j < n tokens
            float dl = 0.f;
            int v0 = 0, v1 = 0, v2 = 0, v3 = 0, v4 = 0, v5 = 0, v6 = 0, v7 = 0;
            if (live) {
                const uint2 hdr = __ldg(reinterpret_cast<const uint2*>(wr));
                dl = __half2float(__ushort_as_half((uint16_t) (hdr.x & 0xFFFFu))) * (float) (int8_t) ((hdr.y >> (8 * u)) & 0xFFu);
                const uint32_t* qp = reinterpret_cast<const uint32_t*>(wr + 8 + u * 16);
                const int2 t0 = get_int_from_table_16((int) __ldg(qp + 0), kvalues_iq4nl);
                const int2 t1 = get_int_from_table_16((int) __ldg(qp + 1), kvalues_iq4nl);
                const int2 t2 = get_int_from_table_16((int) __ldg(qp + 2), kvalues_iq4nl);
                const int2 t3 = get_int_from_table_16((int) __ldg(qp + 3), kvalues_iq4nl);
                v0 = t0.x; v4 = t0.y;
                v1 = t1.x; v5 = t1.y;
                v2 = t2.x; v6 = t2.y;
                v3 = t3.x; v7 = t3.y;
            }
            for (int j = 0; j < n; ++j) {
                float p = 0.f;
                if (live) {
                    const block_q8_1* by = &hq_dyn[j * 4 + u];
                    int sumi = ggml_cuda_dp4a(v0, get_int_b4(by->qs, 0), 0);
                    sumi = ggml_cuda_dp4a(v4, get_int_b4(by->qs, 4), sumi);
                    sumi = ggml_cuda_dp4a(v1, get_int_b4(by->qs, 1), sumi);
                    sumi = ggml_cuda_dp4a(v5, get_int_b4(by->qs, 5), sumi);
                    sumi = ggml_cuda_dp4a(v2, get_int_b4(by->qs, 2), sumi);
                    sumi = ggml_cuda_dp4a(v6, get_int_b4(by->qs, 6), sumi);
                    sumi = ggml_cuda_dp4a(v3, get_int_b4(by->qs, 3), sumi);
                    sumi = ggml_cuda_dp4a(v7, get_int_b4(by->qs, 7), sumi);
                    p = (dl * __low2float(by->ds)) * (float) sumi;
                }
                const float p1 = __shfl_down_sync(0xffffffffu, p, 1);
                const float p2 = __shfl_down_sync(0xffffffffu, p, 2);
                const float p3 = __shfl_down_sync(0xffffffffu, p, 3);
                if (live && u == 0) out[(size_t) jb.out[j] * w.nrows + row] = ((p + p1) + p2) + p3;
            }
        }
    } else {
    // Multi-block (ffs = 256, 384, ...): loop over 128-element half-superblocks cleanly with 0 B STACK
    const int nb128 = ffs / 128;
    for (int j = 0; j < n; ++j) {
        float p = 0.f;
        if (live) {
            for (int b128 = 0; b128 < nb128; ++b128)
                p += dot_blk128_lane<TYPE128>(wr + (size_t) b128 * blk_bytes, u, &hq_dyn[j * nb + b128 * 4]);
        }
        const float p1 = __shfl_down_sync(0xffffffffu, p, 1);
        const float p2 = __shfl_down_sync(0xffffffffu, p, 2);
        const float p3 = __shfl_down_sync(0xffffffffu, p, 3);
        if (live && u == 0) out[(size_t) jb.out[j] * w.nrows + row] = ((p + p1) + p2) + p3;
    }
    }
}

template <int TYPE128, bool PRE>
__global__ void __launch_bounds__(DN_THREADS) k_moe_down_128(MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
                                                             const float* __restrict__ gu, float* __restrict__ out,
                                                             const block_q8_1* __restrict__ hq_in = nullptr) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    extern __shared__ block_q8_1 hq_dyn[];
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    moe_down_128_body<TYPE128, PRE>(w, jb, gu, out, hq_in, hq_dyn, blockIdx.x);
}

template <int TYPE128>
__global__ void __launch_bounds__(DN_THREADS) k_moe_down_big_128(MoeW w, const BigJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                                 const float* __restrict__ gu, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ BigJob jb;
    extern __shared__ block_q8_1 hq_dyn[];
    load_bigjob(jb, jobs + ji);
    const int ffs = w.ncols, nb = ffs / DN_U, nb128 = ffs / 128;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    constexpr int RPB = DN_THREADS / 4, BIG_TC = 4;
    const int r = threadIdx.x >> 2, u = threadIdx.x & 3;
    const int row = (int) blockIdx.x * RPB + r;
    const bool live = row < w.nrows;
    const char* wr = live ? (moe_expert(w, jb.w) + (size_t) row * w.row_a) : nullptr;
    constexpr size_t blk_bytes = (TYPE128 == T_Q4_K_128) ? 80u : (TYPE128 == T_Q5_K_128 ? 96u : 72u);
#pragma unroll 1
    for (int b0 = 0; b0 < jb.n; b0 += BIG_TC) {
        const int n = min(BIG_TC, jb.n - b0);
        for (int q = warp; q < n * nb; q += DN_THREADS / 32) {
            const int j = q / nb, b = q % nb;
            const float* g = gu + (size_t) jb.y[b0 + j] * 2 * ffs;
            const float xi = silu_(g[b * 32 + lane]) * g[ffs + b * 32 + lane];
            const float amax = wmax(fabsf(xi)), sm = wsum(xi);
            const float d = amax / 127.0f;
            hq_dyn[j * nb + b].qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
            if (lane == 0) hq_dyn[j * nb + b].ds = make_half2(__float2half(d), __float2half(sm));
        }
        __syncthreads();
        for (int j = 0; j < n; ++j) {
            float p = 0.f;
            if (live) {
                for (int b128 = 0; b128 < nb128; ++b128)
                    p += dot_blk128_lane<TYPE128>(wr + (size_t) b128 * blk_bytes, u, &hq_dyn[j * nb + b128 * 4]);
            }
            const float p1 = __shfl_down_sync(0xffffffffu, p, 1);
            const float p2 = __shfl_down_sync(0xffffffffu, p, 2);
            const float p3 = __shfl_down_sync(0xffffffffu, p, 3);
            if (live && u == 0) out[(size_t) jb.out[b0 + j] * w.nrows + row] = ((p + p1) + p2) + p3;
        }
        __syncthreads();
    }
}

template <int TYPE128>
void moe_down_128_launch(const MoeW& w, const Job* jobs, const int* njobs, int njobs_max, const void* in, float* out,
                         cudaStream_t s, int T, bool pre_hq) {
    if (w.ncols % 128 != 0 || w.ncols / DN_U > DN_MAXB)
        throw std::runtime_error("moe_down_128: shape must be a multiple of 128");
    const int nb = w.ncols / DN_U;
    constexpr int RPB = DN_THREADS / 4;
    const dim3 grid((w.nrows + RPB - 1) / RPB, njobs_max);
    const size_t smem = (size_t) T * nb * sizeof(block_q8_1);
    if (pre_hq) {
        if (njobs_max > MAXT * TOPK) throw std::runtime_error("moe_down_128: more pairs than g_moe_hq holds");
        k_moe_down_128<TYPE128, true><<<grid, DN_THREADS, smem, s>>>(w, jobs, njobs, (const float*) in, out, (const block_q8_1*) in);
    } else if (T >= 8) {
        if (njobs_max > MAXT * TOPK) throw std::runtime_error("moe_down_128: more pairs than g_moe_hq holds");
        k_moe_h<<<(njobs_max * nb + 7) / 8, 256, 0, s>>>((const float*) in, w.ncols, njobs_max);
        k_moe_down_128<TYPE128, true><<<grid, DN_THREADS, smem, s>>>(w, jobs, njobs, (const float*) in, out);
    } else {
        k_moe_down_128<TYPE128, false><<<grid, DN_THREADS, smem, s>>>(w, jobs, njobs, (const float*) in, out);
    }
}

template <int TYPE128>
void moe_down_big_128_launch(const MoeW& w, const BigJob* jobs, const int* njobs, int njobs_cap, const void* in, float* out,
                             cudaStream_t s) {
    if (w.ncols % 128 != 0 || w.ncols / DN_U > DN_MAXB)
        throw std::runtime_error("moe_down_big_128: shape must be a multiple of 128");
    const int nb = w.ncols / DN_U;
    constexpr int RPB = DN_THREADS / 4;
    const dim3 grid((w.nrows + RPB - 1) / RPB, njobs_cap);
    const size_t smem = (size_t) 4 * nb * sizeof(block_q8_1);
    k_moe_down_big_128<TYPE128><<<grid, DN_THREADS, smem, s>>>(w, jobs, njobs, (const float*) in, out);
}

template <ggml_type type> constexpr int per_block_of() { return ggml_cuda_type_traits<type>::qi / vdr_of<type>(); }
template <ggml_type type> constexpr int down_q256_g() {
    if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) return 8;
    else return per_block_of<type>();
}
template <ggml_type type> constexpr bool unit_ok(int U) { return U % ggml_cuda_type_traits<type>::qk == 0; }

// lanes per row: enough to keep every block of a row busy (as mmvq picks them)
template <ggml_type TA> int moe_g(int ncols) {
    constexpr int pa = per_block_of<TA>();
    const int lanes = (ncols / ggml_cuda_type_traits<TA>::qk) * pa;
    int G = pa;
    while (G < lanes && G < 32) G *= 2;
    return G;
}

// k_moe_gu for BigJobs: processes 4 pairs per pass so tmp[4] stays 100% in registers (0 B STACK across all types).
template <ggml_type TA, int G>
__global__ void __launch_bounds__(MMVQ_THREADS, 4) k_moe_gu_big(MoeW w, const BigJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                           const block_q8_1* __restrict__ y, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ BigJob jb;
    load_bigjob(jb, jobs + ji);
    const int row = blockIdx.x * (MMVQ_THREADS / G) + threadIdx.x / G;
    const bool live = row < w.nrows;
    const int r = live ? row : 0;
    const char* wr = moe_expert(w, jb.w) + (size_t) r * w.row_a;
    constexpr int BIG_TC = 4;
#pragma unroll 1
    for (int b0 = 0; b0 < jb.n; b0 += BIG_TC) {
        const int nb = min(BIG_TC, jb.n - b0);
        float tmp[BIG_TC] = {};
        job_rows<TA, G, BIG_TC>(wr, live, w.ncols, nb, y, jb.y + b0, w.ncols / 32, tmp);
        job_store<G, BIG_TC>(tmp, nb, live, row, jb.out + b0, out, w.nrows);
    }
}

// k_moe_down for BigJobs: per MAXT pairs, their h into shared memory, the dots, the sums
template <ggml_type TA>
__global__ void __launch_bounds__(DN_THREADS) k_moe_down_big(MoeW w, const BigJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                            const float* __restrict__ gu, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ BigJob jb;
    __shared__ block_q8_1 hq[MAXT][DN_MAXB];
    __shared__ float part[MAXT][DN_THREADS];
    load_bigjob(jb, jobs + ji);
    const int ffs = w.ncols, nb = ffs / DN_U, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int rpb = DN_THREADS / nb, r = threadIdx.x / nb, u = threadIdx.x % nb;
    const int row = blockIdx.x * rpb + r;
    const bool live = r < rpb && row < w.nrows;
    const char* wr = moe_expert(w, jb.w) + (size_t) (live ? row : 0) * w.row_a;
#pragma unroll 1
    for (int b0 = 0; b0 < jb.n; b0 += MAXT) {
        const int n = min(MAXT, jb.n - b0);
        for (int q = warp; q < n * nb; q += DN_THREADS / 32) {
            const int j = q / nb, b = q % nb;
            const float* g = gu + (size_t) jb.y[b0 + j] * 2 * ffs;
            const float xi = silu_(g[b * 32 + lane]) * g[ffs + b * 32 + lane];
            const float amax = wmax(fabsf(xi)), sm = wsum(xi);
            const float d = amax / 127.0f;
            hq[j][b].qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
            if (lane == 0) hq[j][b].ds = make_half2(__float2half(d), __float2half(sm));
        }
        __syncthreads();
        if (live)
            for (int j = 0; j < n; ++j) part[j][threadIdx.x] = unit_dot<TA, DN_U>(wr, u, hq[j]);
        __syncthreads();
        for (int e = threadIdx.x; e < n * rpb; e += DN_THREADS) {
            const int j = e / rpb, rr = e % rpb, orow = blockIdx.x * rpb + rr;
            if (orow >= w.nrows) continue;
            float s = 0.f;
            for (int k = 0; k < nb; ++k) s += part[j][rr * nb + k];
            out[(size_t) jb.out[b0 + j] * w.nrows + orow] = s;
        }
        __syncthreads();
    }
}

// down for 256-value super-block types (Q4_K, Q5_K, IQ4_XS, etc., e.g. Qwen4 TP2 ffs=256):
// uses dynamic SMEM for hq (T * nb * 36 B = 288 B at T=1 vs 6,912 B static) and ID_YS=true (0 B STACK).
template <ggml_type TA, int G, int TT, bool PRE = false>
__device__ __forceinline__ void moe_down_q256_body(MoeW w, const Job& jb, const float* __restrict__ gu, float* __restrict__ out,
                                                   block_q8_1* hq_dyn, int bx) {
    const int ffs = w.ncols, nb = ffs / DN_U, n = jb.n;
    if constexpr (PRE) {
        static_assert(sizeof(block_q8_1) == 36, "a q8_1 block is 9 words");
        const block_q8_1* hq_in = reinterpret_cast<const block_q8_1*>(gu);
        for (int q = threadIdx.x; q < n * nb * 9; q += DN_THREADS) {
            const int jb9 = q / 9, j = jb9 / nb, b = jb9 % nb;
            reinterpret_cast<int*>(&hq_dyn[j * nb + b])[q % 9] = reinterpret_cast<const int*>(hq_in + (size_t) jb.y[j] * nb + b)[q % 9];
        }
    } else {
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        for (int q = warp; q < n * nb; q += DN_THREADS / 32) {
            const int j = q / nb, b = q % nb;
            const float* g = gu + (size_t) jb.y[j] * 2 * ffs;
            const float xi = silu_(g[b * 32 + lane]) * g[ffs + b * 32 + lane];
            const float amax = wmax(fabsf(xi)), sm = wsum(xi);
            const float d = amax / 127.0f;
            hq_dyn[j * nb + b].qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
            if (lane == 0) hq_dyn[j * nb + b].ds = make_half2(__float2half(d), __float2half(sm));
        }
    }
    __syncthreads();
    const int row = bx * (DN_THREADS / G) + threadIdx.x / G;
    const bool live = row < w.nrows;
    const int r = live ? row : 0;
    const char* wr = moe_expert(w, jb.w) + (size_t) r * w.row_a;
    constexpr bool HOISTED = (TA == GGML_TYPE_Q4_K || TA == GGML_TYPE_Q5_K || TA == GGML_TYPE_Q8_0);
    if constexpr (!HOISTED && TT > 4) {
#pragma unroll 1
        for (int b0 = 0; b0 < n; b0 += 4) {
            const int cnt = min(4, n - b0);
            float tmp[4] = {};
            job_rows<TA, G, 4, true>(wr, live, ffs, cnt, &hq_dyn[b0 * nb], nullptr, nb, tmp);
            job_store<G, 4>(tmp, cnt, live, row, jb.out + b0, out, w.nrows);
        }
    } else {
        float tmp[TT] = {};
        job_rows<TA, G, TT, true>(wr, live, ffs, n, hq_dyn, nullptr, nb, tmp);
        job_store<G, TT>(tmp, n, live, row, jb.out, out, w.nrows);
    }
}

template <ggml_type TA, int G, int TT, bool PRE = false>
__global__ void __launch_bounds__(DN_THREADS) k_moe_down_q256(MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
                                                              const float* __restrict__ gu, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    extern __shared__ block_q8_1 hq_dyn[];
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    moe_down_q256_body<TA, G, TT, PRE>(w, jb, gu, out, hq_dyn, blockIdx.x);
}

#if FNX_KPART == 0 && FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
// MG11: Per-row-tile atomic completion -> exact 0-ULP ring_x4 combine (routed TOPK + gated shared expert)
// -> local r.pk[set][g] write + direct float4 P2P push (st.relaxed.sys) to XOR-staggered peers
// -> single last-tile fence + parallel peer doorbells (zero extra kernel launches!).
// Grid is launched as dim3(njobs_max, n_row_tiles) so all `nj` experts of tile `bx` execute together in early waves,
// keeping `part` 100% L2-hot and truly pipelining P2P pushes across the full duration of moe_down!
template <int RPB>
__device__ __forceinline__ void moe_down_tile_epilogue_push(int bx, int n_tiles, int nj, int T, const RingMoe& m, const ProdRing& pr) {
    static_assert(RPB % 4 == 0 && N % RPB == 0, "RPB must be 4-aligned and divide N");
    const unsigned tag = *pr.tagp * 256u + (unsigned) pr.call + 1u;
    const int set = (int) (tag & 1u);
    const int tid = threadIdx.x;
    unsigned* sync_ext = reinterpret_cast<unsigned*>(
        reinterpret_cast<char*>(pr.pk) + RING_PK_BASE_BYTES + RING_PK_FLAG_BYTES + RING_PK_SYNC_BYTES);
    unsigned* prod_done = sync_ext + (size_t) set * RING_PK_FLAG_STRIDE_U32;
    constexpr size_t MAX_MOE_TILES = (size_t) ((N + 31) / 32);
    unsigned* tile_done = sync_ext + (size_t) (4u + (size_t) set * MAX_MOE_TILES + (size_t) bx) * RING_PK_FLAG_STRIDE_U32;

    __shared__ int is_tile_last;
    __syncthreads();
    if (tid == 0) {
        const unsigned prev = local_atomic_add_acq_rel_gpu(tile_done, 1u);
        const int last = (prev == (unsigned) (nj - 1)) ? 1 : 0;
        if (last) local_st_relaxed_gpu_u32(tile_done, 0u);
        is_tile_last = last;
    }
    __syncthreads();
    if (!is_tile_last) return;

    constexpr int NVEC32 = N / 4;
    constexpr int TILE_V4 = RPB / 4;
    constexpr size_t slot_v32 = (size_t) MAXT * NVEC32;
    constexpr size_t set_v32 = (size_t) NCARD * slot_v32;
    const int g = pr.card;
    const int total_v4 = T * TILE_V4;

    for (int e = tid; e < total_v4; e += DN_THREADS) {
        const int t = e / TILE_V4;
        const int lv = e - t * TILE_V4;
        const int gv = bx * TILE_V4 + lv;
        const int col = gv * 4;
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
        const float* topw_t = m.topw + t * TOPK;
        const float* part_t = m.part + (size_t) t * TOPK * N + col;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            const float w = topw_t[k];
            const float4 p0 = __ldcg(reinterpret_cast<const float4*>(part_t + (size_t) k * N));
            a.x = fmaf(w, p0.x, a.x);
            a.y = fmaf(w, p0.y, a.y);
            a.z = fmaf(w, p0.z, a.z);
            a.w = fmaf(w, p0.w, a.w);
        }
        const float sw = sigm(m.logits[(size_t) t * (NEXP + 1) + NEXP]);
        const float4 s0 = __ldcg(reinterpret_cast<const float4*>(m.part + ((size_t) T * TOPK + t) * N + col));
        a.x = fmaf(sw, s0.x, a.x);
        a.y = fmaf(sw, s0.y, a.y);
        a.z = fmaf(sw, s0.z, a.z);
        a.w = fmaf(sw, s0.w, a.w);

        if (!(isfinite(a.x) && isfinite(a.y) && isfinite(a.z) && isfinite(a.w))) {
            atomicOr(pr.err, 2u);
        }
        const uint4 pk = f4_to_u4(a);
        const size_t my_off = (size_t) set * set_v32 + (size_t) g * slot_v32 + (size_t) t * NVEC32 + (size_t) gv;
        *(reinterpret_cast<uint4*>(pr.pk) + my_off) = pk;
#pragma unroll
        for (int s = 0; s < NCARD - 1; ++s) {
            peer_st_v4_u32(reinterpret_cast<uint4*>(pr.dst_pk[s]) + my_off, pk);
        }
    }

    __syncthreads();
    if (tid == 0) {
        const unsigned arrived = local_atomic_add_acq_rel_gpu(prod_done, 1u);
        if (arrived == (unsigned) (n_tiles - 1)) {
            local_st_relaxed_gpu_u32(prod_done, 0u);
            auto flag_ptr = [&](void* base, int src) -> unsigned* {
                return reinterpret_cast<unsigned*>(reinterpret_cast<char*>(base) + RING_PK_BASE_BYTES)
                       + (((size_t) set * NCARD + (size_t) src) * MAXT) * RING_PK_FLAG_STRIDE_U32;
            };
            peer_emit_doorbells_pr(pr, g, tag, flag_ptr);
        }
    }
}

template <int TYPE128, bool PRE>
__global__ void __launch_bounds__(DN_THREADS)
k_moe_down_128_push(MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
                    const float* __restrict__ gu, float* __restrict__ out, int T,
                    const RingMoe m, const ProdRing pr, const block_q8_1* __restrict__ hq_in = nullptr) {
    const int ji = blockIdx.x;
    const int bx = blockIdx.y;
    const int nj = *njobs;
    if (ji >= nj) return;
    __shared__ Job jb;
    extern __shared__ block_q8_1 hq_dyn[];
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    moe_down_128_body<TYPE128, PRE>(w, jb, gu, out, hq_in, hq_dyn, bx);
    moe_down_tile_epilogue_push<DN_THREADS / 4>(bx, (int) gridDim.y, nj, T, m, pr);
}

template <ggml_type TA, int G, int TT, bool PRE = false>
__global__ void __launch_bounds__(DN_THREADS)
k_moe_down_q256_push(MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
                     const float* __restrict__ gu, float* __restrict__ out,
                     const RingMoe m, const ProdRing pr) {
    const int ji = blockIdx.x;
    const int bx = blockIdx.y;
    const int nj = *njobs;
    if (ji >= nj) return;
    __shared__ Job jb;
    extern __shared__ block_q8_1 hq_dyn[];
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    moe_down_q256_body<TA, G, TT, PRE>(w, jb, gu, out, hq_dyn, bx);
    moe_down_tile_epilogue_push<DN_THREADS / G>(bx, (int) gridDim.y, nj, TT, m, pr);
}

template <ggml_type TA, bool PRE>
__global__ void __launch_bounds__(DN_THREADS)
k_moe_down_push(MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
                const float* __restrict__ gu, float* __restrict__ out, int T_cap,
                const RingMoe m, const ProdRing pr, const block_q8_1* __restrict__ hq_in = nullptr) {
    const int ji = blockIdx.x;
    const int bx = blockIdx.y;
    const int nj = *njobs;
    if (ji >= nj) return;
    __shared__ Job jb;
    extern __shared__ char dn_smem[];
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    moe_down_body<TA, PRE>(w, jb, gu, out, T_cap, hq_in, dn_smem, bx);
    const int nb = w.ncols / DN_U;
    if (nb == 4) moe_down_tile_epilogue_push<64>(bx, (int) gridDim.y, nj, T_cap, m, pr);
    else moe_down_tile_epilogue_push<32>(bx, (int) gridDim.y, nj, T_cap, m, pr);
}
#endif

template <ggml_type TA, int G>
__global__ void __launch_bounds__(DN_THREADS) k_moe_down_big_q256(MoeW w, const BigJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                                  const float* __restrict__ gu, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ BigJob jb;
    extern __shared__ block_q8_1 hq_dyn[];
    load_bigjob(jb, jobs + ji);
    const int ffs = w.ncols, nb = ffs / DN_U, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * (DN_THREADS / G) + threadIdx.x / G;
    const bool live = row < w.nrows;
    const char* wr = moe_expert(w, jb.w) + (size_t) (live ? row : 0) * w.row_a;
    constexpr int BIG_TC = 4;
#pragma unroll 1
    for (int b0 = 0; b0 < jb.n; b0 += BIG_TC) {
        const int n = min(BIG_TC, jb.n - b0);
        for (int q = warp; q < n * nb; q += DN_THREADS / 32) {
            const int j = q / nb, b = q % nb;
            const float* g = gu + (size_t) jb.y[b0 + j] * 2 * ffs;
            const float xi = silu_(g[b * 32 + lane]) * g[ffs + b * 32 + lane];
            const float amax = wmax(fabsf(xi)), sm = wsum(xi);
            const float d = amax / 127.0f;
            hq_dyn[j * nb + b].qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
            if (lane == 0) hq_dyn[j * nb + b].ds = make_half2(__float2half(d), __float2half(sm));
        }
        __syncthreads();
        float tmp[BIG_TC] = {};
        job_rows<TA, G, BIG_TC, true>(wr, live, ffs, n, hq_dyn, nullptr, nb, tmp);
        job_store<G, BIG_TC>(tmp, n, live, row, jb.out + b0, out, w.nrows);
        __syncthreads();
    }
}

template <ggml_type TA>
void moe_launch_big(bool down, const MoeW& w, const BigJob* jobs, const int* njobs, int njobs_cap, const void* in, float* out,
                    cudaStream_t s) {
    if (down) {
        if constexpr (unit_ok<TA>(DN_U)) {
            if (w.ncols / DN_U > DN_MAXB)
                throw std::runtime_error("moe_down: shape or type does not fit the units");
            const int rpb = DN_THREADS / (w.ncols / DN_U);
            k_moe_down_big<TA><<<dim3((w.nrows + rpb - 1) / rpb, njobs_cap), DN_THREADS, 0, s>>>(w, jobs, njobs, (const float*) in, out);
        } else {
            constexpr int qk = ggml_cuda_type_traits<TA>::qk, G = down_q256_g<TA>();
            if (w.ncols % qk != 0 || w.ncols / DN_U > DN_MAXB)
                throw std::runtime_error("moe_down: 256-block shape does not fit");
            const int nb = w.ncols / DN_U;
            const size_t smem = (size_t) 4 * nb * sizeof(block_q8_1);
            const dim3 grid((w.nrows + DN_THREADS / G - 1) / (DN_THREADS / G), njobs_cap);
            k_moe_down_big_q256<TA, G><<<grid, DN_THREADS, smem, s>>>(w, jobs, njobs, (const float*) in, out);
        }
        return;
    }
    const int G = moe_g<TA>(w.ncols);
#define FNX_MB(g)                                                                                                        \
    {                                                                                                                    \
        const dim3 grid((w.nrows + MMVQ_THREADS / g - 1) / (MMVQ_THREADS / g), njobs_cap);                              \
        k_moe_gu_big<TA, g><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, (const block_q8_1*) in, out);                 \
        return;                                                                                                          \
    }
    if constexpr (per_block_of<TA>() <= 4) { if (G == 4) FNX_MB(4) }
    if constexpr (per_block_of<TA>() <= 8) { if (G == 8) FNX_MB(8) }
    if constexpr (per_block_of<TA>() <= 16) { if (G == 16) FNX_MB(16) }
    FNX_MB(32)
#undef FNX_MB
}

// the gate|up kernel for a window of T rows (a job holds at most T)
template <ggml_type TA, int G>
void gu_launch(int T, dim3 grid, cudaStream_t s, const MoeW& w, const Job* jobs, const int* njobs, const block_q8_1* y, float* out) {
    switch (T) {
        case 1: k_moe_gu<TA, G, 1><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 2: k_moe_gu<TA, G, 2><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 3: k_moe_gu<TA, G, 3><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 4: k_moe_gu<TA, G, 4><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 5: k_moe_gu<TA, G, 5><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 6: k_moe_gu<TA, G, 6><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 7: k_moe_gu<TA, G, 7><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 8: k_moe_gu<TA, G, 8><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 9: k_moe_gu<TA, G, 9><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 10: k_moe_gu<TA, G, 10><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 11: k_moe_gu<TA, G, 11><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 12: k_moe_gu<TA, G, 12><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 13: k_moe_gu<TA, G, 13><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 14: k_moe_gu<TA, G, 14><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 15: k_moe_gu<TA, G, 15><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 16: k_moe_gu<TA, G, 16><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        default: throw std::runtime_error("moe gate|up: T out of range");
    }
}

// Decoupled gate|up for non-Q4_K types (shexp_down runs in its own zero-spill standalone launch: zero ABI stack spills,
// zero ~10 KB dead SMEM). FUSE_ACT: each CTA computes 32 paired gate+up rows, applies silu(gate)*up, and writes block_q8_1.
template <ggml_type TA, int G, int TT, bool FUSE_ACT = false>
__global__ void __launch_bounds__(Q8S_THREADS, 2) k_moe_gu_sd(MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
                                                            const block_q8_1* __restrict__ y, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    constexpr bool HOISTED = (TA == GGML_TYPE_Q4_K || TA == GGML_TYPE_Q5_K || TA == GGML_TYPE_Q8_0);
    constexpr int CHUNK = HOISTED ? 8 : 4;
    if constexpr (FUSE_ACT) {
        static_assert(Q8S_THREADS / G == 8 && G == 32, "fused gu_sd expects 8 warps x 32 lanes per block");
        __shared__ float h_sh[TT][32];
        const int ffs = w.nrows >> 1;
        const int b = blockIdx.x;
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        const char* exp_base = moe_expert(w, jb.w);
#pragma unroll 1
        for (int sub = 0; sub < 4; ++sub) {
            const int r32 = sub * 8 + warp;
#pragma unroll 1
            for (int pass = 0; pass < 2; ++pass) {
                const int row = pass * ffs + b * 32 + r32;
                const char* wr = exp_base + (size_t) row * w.row_a;
                if constexpr (TT > CHUNK) {
#pragma unroll 1
                    for (int b0 = 0; b0 < jb.n; b0 += CHUNK) {
                        const int nb = min(CHUNK, jb.n - b0);
                        float tmp[CHUNK] = {};
                        job_rows<TA, G, CHUNK>(wr, true, w.ncols, nb, y, jb.y + b0, w.ncols / 32, tmp);
#pragma unroll
                        for (int j = 0; j < CHUNK; ++j) {
                            if (j >= nb) break;
                            float v = tmp[j];
#pragma unroll
                            for (int o = G / 2; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                            if (lane == 0) h_sh[b0 + j][r32] = pass == 0 ? v : (silu_(h_sh[b0 + j][r32]) * v);
                        }
                    }
                } else {
                    float tmp[TT] = {};
                    job_rows<TA, G, TT>(wr, true, w.ncols, jb.n, y, jb.y, w.ncols / 32, tmp);
#pragma unroll
                    for (int j = 0; j < TT; ++j) {
                        if constexpr (TT > 1) { if (j >= jb.n) break; }
                        float v = tmp[j];
#pragma unroll
                        for (int o = G / 2; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                        if (lane == 0) h_sh[j][r32] = pass == 0 ? v : (silu_(h_sh[j][r32]) * v);
                    }
                }
            }
        }
        __syncthreads();
        const int nb_hq = ffs / 32;
        block_q8_1* hq_out = reinterpret_cast<block_q8_1*>(out);
        for (int j = warp; j < jb.n; j += Q8S_THREADS / 32) {
            const float xi = h_sh[j][lane];
            const float amax = wmax(fabsf(xi)), sm = wsum(xi);
            const float d = amax / 127.0f;
            block_q8_1& h = hq_out[(size_t) jb.out[j] * nb_hq + b];
            h.qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
            if (lane == 0) h.ds = make_half2(__float2half(d), __float2half(sm));
        }
        return;
    }
    const int row = blockIdx.x * (Q8S_THREADS / G) + threadIdx.x / G;
    const bool live = row < w.nrows;
    const int r = live ? row : 0;
    const char* wr = moe_expert(w, jb.w) + (size_t) r * w.row_a;
    if constexpr (TT > CHUNK) {
#pragma unroll 1
        for (int b0 = 0; b0 < jb.n; b0 += CHUNK) {
            const int nb = min(CHUNK, jb.n - b0);
            float tmp[CHUNK] = {};
            job_rows<TA, G, CHUNK>(wr, live, w.ncols, nb, y, jb.y + b0, w.ncols / 32, tmp);
            job_store<G, CHUNK>(tmp, nb, live, row, jb.out + b0, out, w.nrows);
        }
    } else {
        float tmp[TT] = {};
        job_rows<TA, G, TT>(wr, live, w.ncols, jb.n, y, jb.y, w.ncols / 32, tmp);
        job_store<G, TT>(tmp, jb.n, live, row, jb.out, out, w.nrows);
    }
}

template <ggml_type TA>
void gu_sd_launch(int T, const MoeW& w, const Job* jobs, const int* njobs, int njobs_max, const block_q8_1* y, float* out, cudaStream_t s,
                  bool fuse_act = false) {
    if (moe_g<TA>(w.ncols) != 32) throw std::runtime_error("moe gate|up: only 32 lanes a row are compiled (rows of N columns)");
    if (fuse_act) {
        const int ffs = w.nrows / 2;
        if (w.nrows % 64 != 0 || ffs / 32 > DN_MAXB || njobs_max > MAXT * TOPK)
            throw std::runtime_error("moe gate|up (fused): shape does not fit g_moe_hq");
        const int gx = ffs / 32;
        const dim3 grid(gx, njobs_max);
#define FNX_GSF(t) case t: k_moe_gu_sd<TA, 32, t, true><<<grid, Q8S_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        switch (T) {
            FNX_GSF(1) FNX_GSF(2) FNX_GSF(3) FNX_GSF(4) FNX_GSF(5) FNX_GSF(6) FNX_GSF(7) FNX_GSF(8)
            FNX_GSF(9) FNX_GSF(10) FNX_GSF(11) FNX_GSF(12) FNX_GSF(13) FNX_GSF(14) FNX_GSF(15) FNX_GSF(16)
            default: throw std::runtime_error("moe gate|up (fused): T out of range");
        }
#undef FNX_GSF
        return;
    }
    const int gx = (w.nrows + Q8S_THREADS / 32 - 1) / (Q8S_THREADS / 32);
    const dim3 grid(gx, njobs_max);
#define FNX_GS(t) case t: k_moe_gu_sd<TA, 32, t, false><<<grid, Q8S_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
    switch (T) {
        FNX_GS(1) FNX_GS(2) FNX_GS(3) FNX_GS(4) FNX_GS(5) FNX_GS(6) FNX_GS(7) FNX_GS(8)
        FNX_GS(9) FNX_GS(10) FNX_GS(11) FNX_GS(12) FNX_GS(13) FNX_GS(14) FNX_GS(15) FNX_GS(16)
        default: throw std::runtime_error("moe gate|up (shared expert): T out of range");
    }
#undef FNX_GS
}

template <ggml_type TA>
void moe_launch(bool down, const MoeW& w, const Job* jobs, const int* njobs, int njobs_max, const void* in, float* out,
                cudaStream_t s, int T, bool pre_hq = false) {
    if (down) {
        if constexpr (unit_ok<TA>(DN_U)) {
            if (w.ncols / DN_U > DN_MAXB)
                throw std::runtime_error("moe_down: shape or type does not fit the units");
            const int nb = w.ncols / DN_U;
            const int rpb = DN_THREADS / nb, nh = njobs_max * nb;   // njobs_max: the window's pairs
            const dim3 grid((w.nrows + rpb - 1) / rpb, njobs_max);
            const size_t hq_bytes = (size_t) T * nb * sizeof(block_q8_1);
            const size_t smem = (nb == 4) ? hq_bytes : (((hq_bytes + 15u) & ~15u) + sizeof(float) * T * DN_THREADS);
            if (pre_hq) {
                if (njobs_max > MAXT * TOPK) throw std::runtime_error("moe_down: more pairs than g_moe_hq holds");
                k_moe_down<TA, true><<<grid, DN_THREADS, smem, s>>>(w, jobs, njobs, (const float*) in, out, T, (const block_q8_1*) in);
            } else if (T >= 8) {
                if (njobs_max > MAXT * TOPK) throw std::runtime_error("moe_down: more pairs than g_moe_hq holds");
                k_moe_h<<<(nh + 7) / 8, 256, 0, s>>>((const float*) in, w.ncols, njobs_max);
                k_moe_down<TA, true><<<grid, DN_THREADS, smem, s>>>(w, jobs, njobs, (const float*) in, out, T);
            } else {
                k_moe_down<TA, false><<<grid, DN_THREADS, smem, s>>>(w, jobs, njobs, (const float*) in, out, T);
            }
        } else {
            constexpr int qk = ggml_cuda_type_traits<TA>::qk, G = down_q256_g<TA>();
            if (w.ncols % qk != 0 || w.ncols / DN_U > DN_MAXB)
                throw std::runtime_error("moe_down: 256-block shape does not fit");
            const int nb = w.ncols / DN_U;
            const size_t smem = (size_t) T * nb * sizeof(block_q8_1);
            const dim3 grid((w.nrows + DN_THREADS / G - 1) / (DN_THREADS / G), njobs_max);
            if (pre_hq) {
                if (njobs_max > MAXT * TOPK) throw std::runtime_error("moe_down (q256): more pairs than g_moe_hq holds");
#define FNX_DQ256P(t) case t: k_moe_down_q256<TA, G, t, true><<<grid, DN_THREADS, smem, s>>>(w, jobs, njobs, (const float*) in, out); break;
                switch (T) {
                    FNX_DQ256P(1) FNX_DQ256P(2) FNX_DQ256P(3) FNX_DQ256P(4) FNX_DQ256P(5) FNX_DQ256P(6) FNX_DQ256P(7) FNX_DQ256P(8)
                    FNX_DQ256P(9) FNX_DQ256P(10) FNX_DQ256P(11) FNX_DQ256P(12) FNX_DQ256P(13) FNX_DQ256P(14) FNX_DQ256P(15) FNX_DQ256P(16)
                    default: throw std::runtime_error("moe_down (q256, pre): T out of range");
                }
#undef FNX_DQ256P
            } else {
#define FNX_DQ256(t) case t: k_moe_down_q256<TA, G, t, false><<<grid, DN_THREADS, smem, s>>>(w, jobs, njobs, (const float*) in, out); break;
                switch (T) {
                    FNX_DQ256(1) FNX_DQ256(2) FNX_DQ256(3) FNX_DQ256(4) FNX_DQ256(5) FNX_DQ256(6) FNX_DQ256(7) FNX_DQ256(8)
                    FNX_DQ256(9) FNX_DQ256(10) FNX_DQ256(11) FNX_DQ256(12) FNX_DQ256(13) FNX_DQ256(14) FNX_DQ256(15) FNX_DQ256(16)
                    default: throw std::runtime_error("moe_down (q256): T out of range");
                }
#undef FNX_DQ256
            }
        }
        return;
    }
    // gate|up rows have N columns, where every type's lanes per row come to 32: only that variant is compiled (the
    // others, never used, were 192 of the file's kernels). Q4_K's gate|up has a kernel of its own (moe_q4k.cuh)
    if constexpr (TA == GGML_TYPE_Q4_K) {
        throw std::runtime_error("moe gate|up: Q4_K runs gu_q4k_launch");
    } else {
        if (moe_g<TA>(w.ncols) != 32) throw std::runtime_error("moe gate|up: only 32 lanes a row are compiled (rows of N columns)");
        const dim3 grid((w.nrows + MMVQ_THREADS / 32 - 1) / (MMVQ_THREADS / 32), njobs_max);
        gu_launch<TA, 32>(T, grid, s, w, jobs, njobs, (const block_q8_1*) in, out);
    }
}


}  // namespace
