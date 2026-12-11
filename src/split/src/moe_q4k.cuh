// Expert gate|up for Q4_K weights (included by kernels.cu after moe.cuh). A lane takes whole 64-value groups of a row
// (32 bytes of nibbles: low = sub-block 2g, high = 2g+1, plus the block's 16-byte header), three 16-byte loads per
// group; ggml's dot reads the same data in 2- and 4-byte pieces. Same arithmetic as vec_dot_q4_K_q8_1: per sub-block
// d8 * (sc * dot(q, a)) and d8 * (m * sum(a)) on the quantized activations, then d * . - dmin * .
namespace {

constexpr int Q4K_THREADS = 256, Q4K_LPR = 8, Q4K_ROWS = Q4K_THREADS / Q4K_LPR;

// byte k (0..11) of the 12 scale bytes held in the header words y, z, w
__device__ __forceinline__ unsigned q4k_sbyte(const uint4& h, int k) {
    const unsigned word = k < 4 ? h.y : k < 8 ? h.z : h.w;
    return (word >> (8 * (k & 3))) & 0xFFu;
}
// 6-bit scale and min of sub-block j (get_scale_min_k4)
__device__ __forceinline__ void q4k_scale_min(const uint4& h, int j, float& sc, float& m) {
    if (j < 4) {
        sc = (float) (q4k_sbyte(h, j) & 63);
        m = (float) (q4k_sbyte(h, j + 4) & 63);
    } else {
        sc = (float) ((q4k_sbyte(h, j + 4) & 0xF) | ((q4k_sbyte(h, j - 4) >> 6) << 4));
        m = (float) ((q4k_sbyte(h, j + 4) >> 4) | ((q4k_sbyte(h, j) >> 6) << 4));
    }
}

// rows of N columns: N / 64 groups, Q4K_GPL per lane
constexpr int Q4K_GPL = N / 64 / Q4K_LPR;
static_assert(N % (64 * Q4K_LPR) == 0, "groups per lane");

// Single 64-weight group dot across TT tokens (compile-time j -> tmp[0..TT-1] stays 100% in registers, 0 B STACK).
template <int TT>
__device__ __forceinline__ void q4k_dot_group(const uint4& hdr, const uint4& q0, const uint4& q1, int b, int jg, int n,
                                              const block_q8_1* y, const int* ys, int y_stride, float* tmp) {
    const float d = __half2float(__ushort_as_half((uint16_t) (hdr.x & 0xffff)));
    const float dmin = __half2float(__ushort_as_half((uint16_t) (hdr.x >> 16)));
    float sc0, m0, sc1, m1;
    q4k_scale_min(hdr, 2 * jg, sc0, m0);
    q4k_scale_min(hdr, 2 * jg + 1, sc1, m1);
    const unsigned qw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
    for (int j = 0; j < TT; ++j) {
        if constexpr (TT > 1) {
            if (j >= n) break;
        }
        const block_q8_1* yb = y + (size_t) ys[j] * y_stride + b * 8 + jg * 2;
        const int* a0 = reinterpret_cast<const int*>(yb[0].qs);
        const int* a1 = reinterpret_cast<const int*>(yb[1].qs);
        int dl = 0, dh = 0, sl = 0, sh = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const unsigned q = qw[w];
            const int al = a0[w], ah = a1[w];
            dl = fnx_dp4a((int) (q & 0x0F0F0F0Fu), al, dl);
            dh = fnx_dp4a((int) ((q >> 4) & 0x0F0F0F0Fu), ah, dh);
            sl = fnx_dp4a(0x01010101, al, sl);
            sh = fnx_dp4a(0x01010101, ah, sh);
        }
        const float d8l = __low2float(yb[0].ds), d8h = __low2float(yb[1].ds);
        tmp[j] += d * (d8l * (sc0 * (float) dl) + d8h * (sc1 * (float) dh)) - dmin * (d8l * (m0 * (float) sl) + d8h * (m1 * (float) sh));
    }
}

// the lane's groups [I0, I1): their weights loaded together with streaming L2::evict_first, then each token's dots in group order
template <int I0, int I1, int TT>
__device__ __forceinline__ void q4k_groups(const char* wrow, int lane8, int n, const block_q8_1* y, const int* ys, int y_stride,
                                           float* tmp) {
    constexpr int G = I1 - I0;
    uint4 hdr[G], q0[G], q1[G];
#pragma unroll
    for (int ii = 0; ii < G; ++ii) {
        const int g = lane8 + (I0 + ii) * Q4K_LPR, b = g >> 2, jg = g & 3;
        const char* blk = wrow + (size_t) b * 144;
        hdr[ii] = fnx_ldg_evict_u4(reinterpret_cast<const uint4*>(blk));
        q0[ii] = fnx_ldg_evict_u4(reinterpret_cast<const uint4*>(blk + 16 + 32 * jg));
        q1[ii] = fnx_ldg_evict_u4(reinterpret_cast<const uint4*>(blk + 32 + 32 * jg));
    }
#pragma unroll
    for (int ii = 0; ii < G; ++ii) {
        const int i = I0 + ii;
        const int g = lane8 + i * Q4K_LPR, b = g >> 2, jg = g & 3;
        q4k_dot_group<TT>(hdr[ii], q0[ii], q1[ii], b, jg, n, y, ys, y_stride, tmp);
    }
}

// For TT <= 4: two hoisted group passes for max memory-level parallelism; for TT > 4: one group per step (12 weight regs)
// so tmp[0..TT-1] stays 100% register-scalarized (0 B STACK, REG <= 64, compact I-cache). Same exact summation order.
template <int TT>
__device__ __forceinline__ void q4k_row(const char* wrow, int lane8, int n, const block_q8_1* y, const int* ys, int y_stride,
                                        float* tmp) {
    if constexpr (TT <= 4) {
        constexpr int SPLIT = (Q4K_GPL + 1) / 2;
        q4k_groups<0, SPLIT, TT>(wrow, lane8, n, y, ys, y_stride, tmp);
        asm volatile("" ::: "memory");
        q4k_groups<SPLIT, Q4K_GPL, TT>(wrow, lane8, n, y, ys, y_stride, tmp);
    } else {
#pragma unroll 1
        for (int i = 0; i < Q4K_GPL; ++i) {
            const int g = lane8 + i * Q4K_LPR, b = g >> 2, jg = g & 3;
            const char* blk = wrow + (size_t) b * 144;
            const uint4 hdr = fnx_ldg_evict_u4(reinterpret_cast<const uint4*>(blk));
            const uint4 q0 = fnx_ldg_evict_u4(reinterpret_cast<const uint4*>(blk + 16 + 32 * jg));
            const uint4 q1 = fnx_ldg_evict_u4(reinterpret_cast<const uint4*>(blk + 32 + 32 * jg));
            q4k_dot_group<TT>(hdr, q0, q1, b, jg, n, y, ys, y_stride, tmp);
        }
    }
}

// L2 staging buffer + zero-initialized per-(job, q8_1-block) atomic arrival counters for TP4 T<=2 36-SM-saturated
// 4-CTA-per-block fused Q4_K gate|up+SwiGLU+Q8_1 (32 -> 128 CTAs on RTX 5060 Ti, 0-ULP bit-exact, CUDA-graph-safe).
__device__ float g_moe_h_stage[MAXT * TOPK][DN_MAXB * 32];
__device__ unsigned g_moe_h_cnt[MAXT * TOPK * DN_MAXB];

template <int TT>
__global__ void __launch_bounds__(64) k_moe_gu_q4k_fused_s4(MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
                                                            const block_q8_1* __restrict__ y, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    const int ffs = w.nrows >> 1;
    const int nb_hq = ffs >> 5;
    const int b = blockIdx.x >> 2;
    const int sub4 = blockIdx.x & 3;
    const int r8 = threadIdx.x >> 3, lane8 = threadIdx.x & 7;
    const int r32 = sub4 * 8 + r8;
    const char* exp_base = moe_expert(w, jb.w);
    float gate_v[TT];
    {
        const int row = b * 32 + r32;
        float tmp[TT] = {};
        q4k_row<TT>(exp_base + (size_t) row * w.row_a, lane8, jb.n, y, jb.y, N / 32, tmp);
#pragma unroll
        for (int j = 0; j < TT; ++j) {
            if constexpr (TT > 1) { if (j >= jb.n) break; }
            float v = tmp[j];
#pragma unroll
            for (int o = Q4K_LPR / 2; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            gate_v[j] = v;
        }
    }
    {
        const int row = ffs + b * 32 + r32;
        float tmp[TT] = {};
        q4k_row<TT>(exp_base + (size_t) row * w.row_a, lane8, jb.n, y, jb.y, N / 32, tmp);
#pragma unroll
        for (int j = 0; j < TT; ++j) {
            if constexpr (TT > 1) { if (j >= jb.n) break; }
            float v = tmp[j];
#pragma unroll
            for (int o = Q4K_LPR / 2; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane8 == 0) g_moe_h_stage[jb.out[j]][b * 32 + r32] = silu_(gate_v[j]) * v;
        }
    }
    __threadfence();
    __syncthreads();
    __shared__ bool last4;
    if (threadIdx.x == 0) last4 = (atomicAdd(&g_moe_h_cnt[ji * nb_hq + b], 1u) == 3u);
    __syncthreads();
    if (!last4) return;
    if (threadIdx.x == 0) g_moe_h_cnt[ji * nb_hq + b] = 0u;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    block_q8_1* hq_out = reinterpret_cast<block_q8_1*>(out);
    for (int j = warp; j < jb.n; j += 2) {
        const float xi = __ldcg(&g_moe_h_stage[jb.out[j]][b * 32 + lane]);
        const float amax = wmax(fabsf(xi)), sm = wsum(xi);
        const float d = amax / 127.0f;
        block_q8_1& h = hq_out[(size_t) jb.out[j] * nb_hq + b];
        h.qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
        if (lane == 0) h.ds = make_half2(__float2half(d), __float2half(sm));
    }
}

// FUSE_ACT: each CTA computes 32 paired gate+up rows (Q8_1 block b = blockIdx.x), applies silu(gate)*up, and writes
// pre-quantized block_q8_1 directly into out (0-ULP bit-exact, zero spills, zero dead shexp_down SMEM).
template <int TT, bool FUSE_ACT = false>
__global__ void __launch_bounds__(Q4K_THREADS, 2) k_moe_gu_q4k(MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
                                                             const block_q8_1* __restrict__ y, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    if constexpr (FUSE_ACT) {
        static_assert(Q4K_ROWS == 32, "fused q4k gu expects 32 rows per block");
        __shared__ float h_sh[TT][32];
        const int ffs = w.nrows >> 1;
        const int b = blockIdx.x;
        const int r32 = threadIdx.x / Q4K_LPR, lane8 = threadIdx.x % Q4K_LPR;
        const char* exp_base = moe_expert(w, jb.w);
#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            const int row = pass * ffs + b * Q4K_ROWS + r32;
            float tmp[TT] = {};
            q4k_row<TT>(exp_base + (size_t) row * w.row_a, lane8, jb.n, y, jb.y, N / 32, tmp);
#pragma unroll
            for (int j = 0; j < TT; ++j) {
                if constexpr (TT > 1) { if (j >= jb.n) break; }
                float v = tmp[j];
#pragma unroll
                for (int o = Q4K_LPR / 2; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane8 == 0) h_sh[j][r32] = pass == 0 ? v : (silu_(h_sh[j][r32]) * v);
            }
        }
        __syncthreads();
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        const int nb_hq = ffs / 32;
        block_q8_1* hq_out = reinterpret_cast<block_q8_1*>(out);
        for (int j = warp; j < jb.n; j += Q4K_THREADS / 32) {
            const float xi = h_sh[j][lane];
            const float amax = wmax(fabsf(xi)), sm = wsum(xi);
            const float d = amax / 127.0f;
            block_q8_1& h = hq_out[(size_t) jb.out[j] * nb_hq + b];
            h.qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
            if (lane == 0) h.ds = make_half2(__float2half(d), __float2half(sm));
        }
        return;
    }
    const int row = blockIdx.x * Q4K_ROWS + threadIdx.x / Q4K_LPR, lane8 = threadIdx.x % Q4K_LPR;
    const bool live = row < w.nrows;
    const char* wr = moe_expert(w, jb.w) + (size_t) (live ? row : 0) * w.row_a;
    if constexpr (TT > 8) {
#pragma unroll 1
        for (int b0 = 0; b0 < jb.n; b0 += 8) {
            const int nb = min(8, jb.n - b0);
            float tmp[8] = {};
            if (live) q4k_row<8>(wr, lane8, nb, y, jb.y + b0, N / 32, tmp);
            job_store<Q4K_LPR, 8>(tmp, nb, live, row, jb.out + b0, out, w.nrows);
        }
    } else {
        float tmp[TT] = {};
        if (live) q4k_row<TT>(wr, lane8, jb.n, y, jb.y, N / 32, tmp);
        job_store<Q4K_LPR, TT>(tmp, jb.n, live, row, jb.out, out, w.nrows);
    }
}

// k_moe_gu_q4k for BigJobs: processes 8 tokens per pass so tmp[8] stays 100% in registers (0 B STACK).
__global__ void __launch_bounds__(Q4K_THREADS) k_moe_gu_q4k_big(MoeW w, const BigJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                              const block_q8_1* __restrict__ y, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ BigJob jb;
    load_bigjob(jb, jobs + ji);
    const int row = blockIdx.x * Q4K_ROWS + threadIdx.x / Q4K_LPR, lane8 = threadIdx.x % Q4K_LPR;
    const bool live = row < w.nrows;
    constexpr int BIG_TC = 8;
#pragma unroll 1
    for (int b0 = 0; b0 < jb.n; b0 += BIG_TC) {
        const int nb = min(BIG_TC, jb.n - b0);
        float tmp[BIG_TC] = {};
        if (live) q4k_row<BIG_TC>(moe_expert(w, jb.w) + (size_t) row * w.row_a, lane8, nb, y, jb.y + b0, N / 32, tmp);
        job_store<Q4K_LPR, BIG_TC>(tmp, nb, live, row, jb.out + b0, out, w.nrows);
    }
}

void gu_q4k_launch(int T, const MoeW& w, const Job* jobs, const int* njobs, int njobs_max, const block_q8_1* y, float* out,
                   cudaStream_t s, bool fuse_act = false) {
    if (w.ncols != N || w.row_a != (size_t) N / 256 * 144) throw std::runtime_error("moe gate|up q4_K: row layout");
    if (fuse_act) {
        const int ffs = w.nrows / 2;
        if (w.nrows % 64 != 0 || ffs / 32 > DN_MAXB || njobs_max > MAXT * TOPK)
            throw std::runtime_error("moe gate|up q4_K (fused): shape does not fit g_moe_hq");
        if (T <= 2 && ffs == 128) {
            const dim3 grid(ffs / 8, njobs_max);
            if (T == 1) k_moe_gu_q4k_fused_s4<1><<<grid, 64, 0, s>>>(w, jobs, njobs, y, out);
            else k_moe_gu_q4k_fused_s4<2><<<grid, 64, 0, s>>>(w, jobs, njobs, y, out);
            return;
        }
        const int gx = ffs / Q4K_ROWS;
        const dim3 grid(gx, njobs_max);
#define FNX_Q4KF(t) case t: k_moe_gu_q4k<t, true><<<grid, Q4K_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        switch (T) {
            FNX_Q4KF(1) FNX_Q4KF(2) FNX_Q4KF(3) FNX_Q4KF(4) FNX_Q4KF(5) FNX_Q4KF(6) FNX_Q4KF(7) FNX_Q4KF(8)
            FNX_Q4KF(9) FNX_Q4KF(10) FNX_Q4KF(11) FNX_Q4KF(12) FNX_Q4KF(13) FNX_Q4KF(14) FNX_Q4KF(15) FNX_Q4KF(16)
            default: throw std::runtime_error("moe gate|up q4_K (fused): T out of range");
        }
#undef FNX_Q4KF
        return;
    }
    const int gx = (w.nrows + Q4K_ROWS - 1) / Q4K_ROWS;
    const dim3 grid(gx, njobs_max);
#define FNX_Q4K(t) case t: k_moe_gu_q4k<t, false><<<grid, Q4K_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
    switch (T) {
        FNX_Q4K(1) FNX_Q4K(2) FNX_Q4K(3) FNX_Q4K(4) FNX_Q4K(5) FNX_Q4K(6) FNX_Q4K(7) FNX_Q4K(8)
        FNX_Q4K(9) FNX_Q4K(10) FNX_Q4K(11) FNX_Q4K(12) FNX_Q4K(13) FNX_Q4K(14) FNX_Q4K(15) FNX_Q4K(16)
        default: throw std::runtime_error("moe gate|up q4_K: T out of range");
    }
#undef FNX_Q4K
}

void gu_q4k_big_launch(const MoeW& w, const BigJob* jobs, const int* njobs, int njobs_cap, const block_q8_1* y, float* out,
                       cudaStream_t s) {
    if (w.ncols != N || w.row_a != (size_t) N / 256 * 144) throw std::runtime_error("moe gate|up q4_K: row layout");
    k_moe_gu_q4k_big<<<dim3((w.nrows + Q4K_ROWS - 1) / Q4K_ROWS, njobs_cap), Q4K_THREADS, 0, s>>>(w, jobs, njobs, y, out);
}

}  // namespace
