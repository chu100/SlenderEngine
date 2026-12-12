// Dense Q8_0 matrix x up to MAXT q8_1 rows, from the split layout (int8 rows, f16 scale per 32) (included by
// kernels.cu). Each lane takes 16 columns per step (one 16-byte load per row), each warp Q8S_R rows, so a lane's
// activation values are loaded once per step for all its rows. Fewer rows per warp for small matrices: more blocks.
namespace {

constexpr int Q8S_THREADS = 256, Q8S_SEGS = 3;

__device__ __forceinline__ int4 fnx_ldg_evict_i4(const int4* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !FNX_HIP
    int4 v;
    unsigned long long policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.s32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(policy));
    return v;
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ uint4 fnx_ldg_evict_u4(const uint4* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !FNX_HIP
    uint4 v;
    unsigned long long policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(policy));
    return v;
#else
    return __ldg(p);
#endif
}

// up to Q8S_SEGS matrices over the same activations in one launch, their rows one after another: segment s holds rows
// [end[s - 1], end[s]) of the launch, its own weights and output (row r of the segment at out[s][t * stride[s] + r])
struct Q8Segs {
    const int8_t* q[Q8S_SEGS];
    const uint16_t* d[Q8S_SEGS];
    float* out[Q8S_SEGS];
    int end[Q8S_SEGS];
    int stride[Q8S_SEGS];
};
__device__ __forceinline__ int q8s_seg(const Q8Segs& g, int row) { return row < g.end[0] ? 0 : row < g.end[1] ? 1 : 2; }
// a segment's field by selects: indexing the parameter arrays by a run-time s puts them in local memory (q8s 60% slower)
template <typename F> __device__ __forceinline__ F q8s_pick(int s, F a, F b, F c) { return s == 0 ? a : s == 1 ? b : c; }

// SEG: the rows' segments looked up (q8s_gemv_segs); else one matrix, g's first segment, its row pointers made in the
// loops as before (held per row in registers they cost the 16-row path ~30-80%)
// block bx of the launch (a kernel of its own, or part of a launch shared with other work: k_q8s_ab)
template <int T, int Q8S_R, bool SPLIT, bool SEG>
__device__ __forceinline__ void q8s_accum(const Q8Segs& g, int rows, int cols, const block_q8_1* __restrict__ y,
                                          const int8_t* __restrict__ tq, const float* __restrict__ td, int bx,
                                          float (&acc)[Q8S_R][T]) {
    constexpr int Q8S_ROWS = Q8S_THREADS / 32 * Q8S_R;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = bx * Q8S_ROWS + warp * Q8S_R, nb = cols / 32;
    // each of the warp's rows: its segment's weights at the row's place in it
    const int8_t* qr[Q8S_R];
    const uint16_t* dr[Q8S_R];
    if constexpr (SEG) {
#pragma unroll
        for (int r = 0; r < Q8S_R; ++r) {
            const int row = min(row0 + r, rows - 1), s = q8s_seg(g, row), lr = row - q8s_pick(s, 0, g.end[0], g.end[1]);
            qr[r] = q8s_pick(s, g.q[0], g.q[1], g.q[2]) + (size_t) lr * cols;
            dr[r] = q8s_pick(s, g.d[0], g.d[1], g.d[2]) + (size_t) lr * nb;
        }
    }
    auto wq = [&](int r) {
        if constexpr (SEG) return qr[r];
        else return g.q[0] + (size_t) min(row0 + r, rows - 1) * cols;
    };
    auto wd = [&](int r) {
        if constexpr (SEG) return dr[r];
        else return g.d[0] + (size_t) min(row0 + r, rows - 1) * nb;
    };
#pragma unroll
    for (int r = 0; r < Q8S_R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.f;
    if constexpr (T > 4) {
        // Hoist the step's weights across TC activations at a time: fixes the T=6..8 REG 160 occupancy cliff
        // (keeping REG <= 96 and 0 B STACK for all T=5..16 and Q8S_R=1,2,4). Each sum takes the same steps in the same order.
        constexpr int TC = (Q8S_R >= 4 && T >= 10) ? 1 : ((Q8S_R >= 4 || T > 8) ? 2 : 4);
#pragma unroll 1
        for (int c = lane * 16; c < cols; c += 512) {
            const int b = c >> 5, half = (c >> 4) & 1;
            int4 w[Q8S_R];
#pragma unroll
            for (int r = 0; r < Q8S_R; ++r) {
                w[r] = fnx_ldg_evict_i4(reinterpret_cast<const int4*>(wq(r) + c));
            }
#pragma unroll
            for (int t0 = 0; t0 < T; t0 += TC) {
                int a[TC][4];
                float da[TC];
#pragma unroll
                for (int tt = 0; tt < TC; ++tt) {
                    if (t0 + tt >= T) break;
                    const int t = t0 + tt;
                    if constexpr (SPLIT) {
                        const int4 v = *reinterpret_cast<const int4*>(tq + (size_t) t * cols + c);
                        a[tt][0] = v.x;
                        a[tt][1] = v.y;
                        a[tt][2] = v.z;
                        a[tt][3] = v.w;
                        da[tt] = td[(size_t) t * nb + b];
                    } else {
                        const block_q8_1* yb = y + (size_t) t * nb + b;
                        const int* qs = reinterpret_cast<const int*>(yb->qs) + half * 4;
#pragma unroll
                        for (int k = 0; k < 4; ++k) a[tt][k] = qs[k];
                        da[tt] = __low2float(yb->ds);
                    }
                }
#pragma unroll
                for (int r = 0; r < Q8S_R; ++r) {
                    if (row0 + r >= rows) break;
                    const float dw = __half2float(__ushort_as_half(__ldg(wd(r) + b)));
#pragma unroll
                    for (int tt = 0; tt < TC; ++tt) {
                        if (t0 + tt >= T) break;
                        int s = fnx_dp4a(w[r].x, a[tt][0], 0);
                        s = fnx_dp4a(w[r].y, a[tt][1], s);
                        s = fnx_dp4a(w[r].z, a[tt][2], s);
                        s = fnx_dp4a(w[r].w, a[tt][3], s);
                        acc[r][t0 + tt] = fmaf(dw * da[tt], (float) s, acc[r][t0 + tt]);
                    }
                }
            }
        }
    } else {
#pragma unroll 1
    for (int c = lane * 16; c < cols; c += 512) {
        const int b = c >> 5, half = (c >> 4) & 1;
        int a[T][4];
        float da[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if constexpr (SPLIT) {
                // the twin: 16 values in one load, the block's scale as a float
                const int4 v = *reinterpret_cast<const int4*>(tq + (size_t) t * cols + c);
                a[t][0] = v.x;
                a[t][1] = v.y;
                a[t][2] = v.z;
                a[t][3] = v.w;
                da[t] = td[(size_t) t * nb + b];
            } else {
                const block_q8_1* yb = y + (size_t) t * nb + b;
                const int* qs = reinterpret_cast<const int*>(yb->qs) + half * 4;
#pragma unroll
                for (int k = 0; k < 4; ++k) a[t][k] = qs[k];
                da[t] = __low2float(yb->ds);
            }
        }
#pragma unroll
        for (int r = 0; r < Q8S_R; ++r) {
            if (row0 + r >= rows) break;
            const int4 w = fnx_ldg_evict_i4(reinterpret_cast<const int4*>(wq(r) + c));
            const float dw = __half2float(__ushort_as_half(__ldg(wd(r) + b)));
#pragma unroll
            for (int t = 0; t < T; ++t) {
                int s = fnx_dp4a(w.x, a[t][0], 0);
                s = fnx_dp4a(w.y, a[t][1], s);
                s = fnx_dp4a(w.z, a[t][2], s);
                s = fnx_dp4a(w.w, a[t][3], s);
                acc[r][t] = fmaf(dw * da[t], (float) s, acc[r][t]);
            }
        }
    }
    }
}

template <int T, int Q8S_R, bool SPLIT, bool SEG>
__device__ __forceinline__ void q8s_block(const Q8Segs& g, int rows, int cols, const block_q8_1* __restrict__ y,
                                          const int8_t* __restrict__ tq, const float* __restrict__ td, int bx) {
    constexpr int Q8S_ROWS = Q8S_THREADS / 32 * Q8S_R;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = bx * Q8S_ROWS + warp * Q8S_R;
    float acc[Q8S_R][T];
    q8s_accum<T, Q8S_R, SPLIT, SEG>(g, rows, cols, y, tq, td, bx, acc);
#pragma unroll
    for (int r = 0; r < Q8S_R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0 && row0 + r < rows) {
                const int row = row0 + r, s = SEG ? q8s_seg(g, row) : 0;
                q8s_pick(s, g.out[0], g.out[1], g.out[2])[(size_t) t * q8s_pick(s, g.stride[0], g.stride[1], g.stride[2]) + row -
                                                          q8s_pick(s, 0, g.end[0], g.end[1])] = v;
            }
        }
}

#if FNX_KPART == 0 && FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP
// MG11: Producer-epilogue direct exact-FP32 P2P push for ssm_out / wo (0-ULP identical dot products to k_q8s).
// Each CTA writes its Q8S_ROWS output elements into local r.pk[set][g] and directly pushes float4s (st.relaxed.sys)
// into XOR-staggered peers' r.peer_pk[d][set][g]; ONLY the last CTA emits one fence + parallel peer doorbells.
template <int T, int Q8S_R, bool SPLIT>
__device__ __forceinline__ void q8s_block_push(const Q8Segs& g, int rows, int cols, const block_q8_1* __restrict__ y,
                                               const int8_t* __restrict__ tq, const float* __restrict__ td,
                                               const ProdRing& pr, int bx) {
    constexpr int Q8S_ROWS = Q8S_THREADS / 32 * Q8S_R;
    static_assert(Q8S_ROWS % 4 == 0 && N % Q8S_ROWS == 0, "Q8S_ROWS must be 4-aligned and divide N");
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = bx * Q8S_ROWS + warp * Q8S_R;
    float acc[Q8S_R][T];
    q8s_accum<T, Q8S_R, SPLIT, false>(g, rows, cols, y, tq, td, bx, acc);

    __shared__ __align__(16) float sh_out[T][Q8S_ROWS];
#pragma unroll
    for (int r = 0; r < Q8S_R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0 && row0 + r < rows) sh_out[t][warp * Q8S_R + r] = v;
        }
    __syncthreads();

    constexpr int NVEC32 = N / 4;
    constexpr int CTA_V4 = Q8S_ROWS / 4;
    constexpr size_t slot_v32 = (size_t) MAXT * NVEC32;
    constexpr size_t set_v32 = (size_t) NCARD * slot_v32;
    const unsigned tag = *pr.tagp * 256u + (unsigned) pr.call + 1u;
    const int set = (int) (tag & 1u);
    const int g_id = pr.card;
    const int tid = threadIdx.x;
    const int nv_total = T * CTA_V4;
    for (int e = tid; e < nv_total; e += Q8S_THREADS) {
        const int t = e / CTA_V4;
        const int lv = e - t * CTA_V4;
        const int gv = bx * CTA_V4 + lv;
        const float4 f = *reinterpret_cast<const float4*>(&sh_out[t][lv * 4]);
        if (!(isfinite(f.x) && isfinite(f.y) && isfinite(f.z) && isfinite(f.w))) {
            atomicOr(pr.err, 2u);
        }
        const uint4 pk = f4_to_u4(f);
        const size_t my_off = (size_t) set * set_v32 + (size_t) g_id * slot_v32 + (size_t) t * NVEC32 + (size_t) gv;
        *(reinterpret_cast<uint4*>(pr.pk) + my_off) = pk;
#pragma unroll
        for (int s = 0; s < NCARD - 1; ++s) {
            peer_st_v4_u32(reinterpret_cast<uint4*>(pr.dst_pk[s]) + my_off, pk);
        }
    }
    __syncthreads();
    if (tid == 0) {
        unsigned* sync_ext = reinterpret_cast<unsigned*>(
            reinterpret_cast<char*>(pr.pk) + RING_PK_BASE_BYTES + RING_PK_FLAG_BYTES + RING_PK_SYNC_BYTES);
        unsigned* prod_done = sync_ext + (size_t) set * RING_PK_FLAG_STRIDE_U32;
        const unsigned arrived = local_atomic_add_acq_rel_gpu(prod_done, 1u);
        if (arrived == (unsigned) (gridDim.x - 1)) {
            local_st_relaxed_gpu_u32(prod_done, 0u);
            auto flag_ptr = [&](void* base, int src) -> unsigned* {
                return reinterpret_cast<unsigned*>(reinterpret_cast<char*>(base) + RING_PK_BASE_BYTES)
                       + (((size_t) set * NCARD + (size_t) src) * MAXT) * RING_PK_FLAG_STRIDE_U32;
            };
            peer_emit_doorbells_pr(pr, g_id, tag, flag_ptr);
        }
    }
}

template <int T, int Q8S_R, bool SPLIT>
__global__ void __launch_bounds__(Q8S_THREADS, 2) k_q8s_push(const Q8Segs g, int rows, int cols,
                                                             const block_q8_1* __restrict__ y,
                                                             const int8_t* __restrict__ tq, const float* __restrict__ td,
                                                             const ProdRing pr) {
    q8s_block_push<T, Q8S_R, SPLIT>(g, rows, cols, y, tq, td, pr, blockIdx.x);
}

template <int T, int Q8S_R, bool SPLIT>
__global__ void __launch_bounds__(Q8S_THREADS) k_q8s_push_pdl(const Q8Segs g, int rows, int cols,
                                                              const block_q8_1* y,
                                                              const int8_t* tq, const float* td,
                                                              const ProdRing pr) {
#if !defined(__HIPCC__) && (!defined(FNX_HIP) || !FNX_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    {
        constexpr int Q8S_ROWS = Q8S_THREADS / 32 * Q8S_R;
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        const int row0 = blockIdx.x * Q8S_ROWS + warp * Q8S_R;
        const int c = lane * 16;
        if (c < cols) {
            const int b = c >> 5, nb = cols >> 5;
#pragma unroll
            for (int r = 0; r < Q8S_R; ++r) {
                const int row = min(row0 + r, rows - 1);
                const char* pq = reinterpret_cast<const char*>(g.q[0] + (size_t) row * cols + c);
                const char* pd = reinterpret_cast<const char*>(g.d[0] + (size_t) row * nb + b);
                asm volatile("prefetch.global.L1 [%0];" :: "l"(pq));
                if ((lane & 1) == 0) asm volatile("prefetch.global.L1 [%0];" :: "l"(pd));
            }
        }
    }
#endif
    fnx_pdl::pdl_wait();
    fnx_pdl::pdl_barrier_ptr(y);
    fnx_pdl::pdl_barrier_ptr(tq);
    fnx_pdl::pdl_barrier_ptr(td);
    q8s_block_push<T, Q8S_R, SPLIT>(g, rows, cols, y, tq, td, pr, blockIdx.x);
    // Intentionally NO pdl_trigger(): next kernel is resident k_hc_v3/v2 which needs all SMs free.
}
#endif

template <int T, int Q8S_R, bool SPLIT, bool SEG>
__global__ void __launch_bounds__(Q8S_THREADS, 2) k_q8s(const Q8Segs g, int rows, int cols, const block_q8_1* __restrict__ y,
                                                        const int8_t* __restrict__ tq, const float* __restrict__ td) {
    q8s_block<T, Q8S_R, SPLIT, SEG>(g, rows, cols, y, tq, td, blockIdx.x);
}

// The shared expert inside the routed experts' launches (no second stream): its gate|up as extra blocks of the router's
// launch, its swiglu and down as an extra row of blocks of the routed down's. Both matrices have fewer than 4096 rows:
// q8s with one row a warp, as q8s_gemv runs them alone. Its FF slice is SH_MAXF at most (model.hpp).
struct ShexpUp {               // gate|up: rows 2 * ffs over the hc read's q8_1 rows y (and its split twin tq / td)
    Q8Segs w;
    int rows = 0, cols = 0, blocks = 0;   // blocks: the launch's last `blocks` blocks (0: none)
    const block_q8_1* y = nullptr;
    const int8_t* tq = nullptr;
    const float* td = nullptr;
};
struct ShexpDown {             // swiglu of gu ([T][2 * ffs]: gate, then up), as int8 per 32, then down (rows N) into w's out
    Q8Segs w;
    int rows = 0, ffs = 0;     // rows 0: none
    const float* gu = nullptr;
};
template <int T> __device__ __forceinline__ void shexp_up_block(const ShexpUp& s, int bx) {
    if (s.tq) q8s_block<T, 1, true, false>(s.w, s.rows, s.cols, s.y, s.tq, s.td, bx);
    else q8s_block<T, 1, false, false>(s.w, s.rows, s.cols, s.y, nullptr, nullptr, bx);
}
#if FNX_KPART == 2
// Standalone zero-spill shared-expert down kernels (decoupled from k_moe_gu_q4k / k_moe_gu_sd to eliminate
// 416 ABI stack-spilling calls and ~10 KB/CTA dead SMEM). All 3 variants are 0-ULP bit-exact.

// TP4 (ffs == 128): 8 lanes/row, 4 rows/warp, 32 rows/block = 100% lane utilization.
template <int T>
__global__ void __launch_bounds__(Q8S_THREADS) k_shexp_down_128(const ShexpDown s) {
    __shared__ __align__(16) int8_t tq[T * 128];
    __shared__ float td[T * 4];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int it = warp; it < T * 4; it += Q8S_THREADS / 32) {
        const int t = it >> 2, b = it & 3;
        const float* g = s.gu + (size_t) t * 256;
        const float xi = silu_(g[b * 32 + lane]) * g[128 + b * 32 + lane];
        const float amax = wmax(fabsf(xi)), d = amax / 127.0f;
        tq[t * 128 + b * 32 + lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
        if (lane == 0) td[t * 4 + b] = __half2float(__float2half(d));
    }
    __syncthreads();
    constexpr int RPB = Q8S_THREADS / 8;   // 32 rows per 256-thread block
    const int row = (int) blockIdx.x * RPB + (threadIdx.x >> 3);
    if (row >= s.rows) return;
    const int sub_lane = threadIdx.x & 7;  // 0..7 -> 16 bytes each = 128 cols in 1 step
    const int b = sub_lane >> 1;           // 0..3 -> Q8_0 block index
    const int4 w = fnx_ldg_evict_i4(reinterpret_cast<const int4*>(s.w.q[0] + (size_t) row * 128 + sub_lane * 16));
    const float dw = __half2float(__ushort_as_half(__ldg(s.w.d[0] + (size_t) row * 4 + b)));
#pragma unroll 1
    for (int t = 0; t < T; ++t) {
        const int4 a = *reinterpret_cast<const int4*>(tq + t * 128 + sub_lane * 16);
        const float da = td[t * 4 + b];
        int dp = fnx_dp4a(w.x, a.x, 0);
        dp = fnx_dp4a(w.y, a.y, dp);
        dp = fnx_dp4a(w.z, a.z, dp);
        dp = fnx_dp4a(w.w, a.w, dp);
        float v = (dw * da) * (float) dp;
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (sub_lane == 0) s.w.out[0][(size_t) t * s.w.stride[0] + row] = v;
    }
}

// TP2 (ffs == 256): 16 lanes/row, 2 rows/warp, 16 rows/block = 100% lane utilization (fixes 50% idle lanes on TP2).
template <int T>
__global__ void __launch_bounds__(Q8S_THREADS) k_shexp_down_256(const ShexpDown s) {
    __shared__ __align__(16) int8_t tq[T * 256];
    __shared__ float td[T * 8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int it = warp; it < T * 8; it += Q8S_THREADS / 32) {
        const int t = it >> 3, b = it & 7;
        const float* g = s.gu + (size_t) t * 512;
        const float xi = silu_(g[b * 32 + lane]) * g[256 + b * 32 + lane];
        const float amax = wmax(fabsf(xi)), d = amax / 127.0f;
        tq[t * 256 + b * 32 + lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
        if (lane == 0) td[t * 8 + b] = __half2float(__float2half(d));
    }
    __syncthreads();
    constexpr int RPB = Q8S_THREADS / 16;  // 16 rows per 256-thread block
    const int row = (int) blockIdx.x * RPB + (threadIdx.x >> 4);
    if (row >= s.rows) return;
    const int sub_lane = threadIdx.x & 15; // 0..15 -> 16 bytes each = 256 cols in 1 step
    const int b = sub_lane >> 1;           // 0..7 -> Q8_0 block index
    const int4 w = fnx_ldg_evict_i4(reinterpret_cast<const int4*>(s.w.q[0] + (size_t) row * 256 + sub_lane * 16));
    const float dw = __half2float(__ushort_as_half(__ldg(s.w.d[0] + (size_t) row * 8 + b)));
#pragma unroll 1
    for (int t = 0; t < T; ++t) {
        const int4 a = *reinterpret_cast<const int4*>(tq + t * 256 + sub_lane * 16);
        const float da = td[t * 8 + b];
        int dp = fnx_dp4a(w.x, a.x, 0);
        dp = fnx_dp4a(w.y, a.y, dp);
        dp = fnx_dp4a(w.z, a.z, dp);
        dp = fnx_dp4a(w.w, a.w, dp);
        float v = (dw * da) * (float) dp;
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (sub_lane == 0) s.w.out[0][(size_t) t * s.w.stride[0] + row] = v;
    }
}

// Generic ffs (e.g. Flash-Next ffs == 320 or asymmetric TP): standalone zero-spill launch.
template <int T>
__global__ void __launch_bounds__(Q8S_THREADS) k_shexp_down_generic(const ShexpDown s) {
    __shared__ __align__(16) int8_t tq[T * SH_MAXF];
    __shared__ float td[T * (SH_MAXF / 32)];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = s.ffs / 32;
    for (int it = warp; it < T * nb; it += Q8S_THREADS / 32) {
        const int t = it / nb, b = it % nb;
        const float* g = s.gu + (size_t) t * 2 * s.ffs;
        const float xi = silu_(g[b * 32 + lane]) * g[s.ffs + b * 32 + lane];
        const float amax = wmax(fabsf(xi)), d = amax / 127.0f;
        tq[t * s.ffs + b * 32 + lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
        if (lane == 0) td[t * nb + b] = __half2float(__float2half(d));
    }
    __syncthreads();
    q8s_block<T, 1, true, false>(s.w, s.rows, s.ffs, nullptr, tq, td, blockIdx.x);
}

void shexp_down_launch(const ShexpDown& sd, int T, cudaStream_t s) {
    if (!sd.rows) return;
    if (sd.ffs == 128) {
        const int grid = (sd.rows + (Q8S_THREADS / 8) - 1) / (Q8S_THREADS / 8);
#define FNX_SD128(t) case t: k_shexp_down_128<t><<<grid, Q8S_THREADS, 0, s>>>(sd); break;
        switch (T) {
            FNX_SD128(1) FNX_SD128(2) FNX_SD128(3) FNX_SD128(4) FNX_SD128(5) FNX_SD128(6) FNX_SD128(7) FNX_SD128(8)
            FNX_SD128(9) FNX_SD128(10) FNX_SD128(11) FNX_SD128(12) FNX_SD128(13) FNX_SD128(14) FNX_SD128(15) FNX_SD128(16)
            default: throw std::runtime_error("shexp_down_128: T out of range");
        }
#undef FNX_SD128
    } else if (sd.ffs == 256) {
        const int grid = (sd.rows + (Q8S_THREADS / 16) - 1) / (Q8S_THREADS / 16);
#define FNX_SD256(t) case t: k_shexp_down_256<t><<<grid, Q8S_THREADS, 0, s>>>(sd); break;
        switch (T) {
            FNX_SD256(1) FNX_SD256(2) FNX_SD256(3) FNX_SD256(4) FNX_SD256(5) FNX_SD256(6) FNX_SD256(7) FNX_SD256(8)
            FNX_SD256(9) FNX_SD256(10) FNX_SD256(11) FNX_SD256(12) FNX_SD256(13) FNX_SD256(14) FNX_SD256(15) FNX_SD256(16)
            default: throw std::runtime_error("shexp_down_256: T out of range");
        }
#undef FNX_SD256
    } else {
        const int grid = (sd.rows + (Q8S_THREADS / 32) - 1) / (Q8S_THREADS / 32);
#define FNX_SDG(t) case t: k_shexp_down_generic<t><<<grid, Q8S_THREADS, 0, s>>>(sd); break;
        switch (T) {
            FNX_SDG(1) FNX_SDG(2) FNX_SDG(3) FNX_SDG(4) FNX_SDG(5) FNX_SDG(6) FNX_SDG(7) FNX_SDG(8)
            FNX_SDG(9) FNX_SDG(10) FNX_SDG(11) FNX_SDG(12) FNX_SDG(13) FNX_SDG(14) FNX_SDG(15) FNX_SDG(16)
            default: throw std::runtime_error("shexp_down_generic: T out of range");
        }
#undef FNX_SDG
    }
}
#endif

}  // namespace
