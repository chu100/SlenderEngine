// The recurrent layer's core in one launch (included by kernels.cu): GDN_Q blocks per local value head, each owning
// GDN_QC columns of the head's state (value dims; every column's delta rule is independent of the others).
// qkvz rows: [q (nk heads) | k (nk heads) | v (nv heads) | z (nv heads)] x HS; ab rows: [alpha (nv) | beta (nv)].
// hist: [2 parities][3][ch]; this window reads parity tag & 1 and writes the other (the head's q/k channels are read by
// its three value heads' blocks, so only block 0 of the head with s == 0 writes them, into the other buffer).
// S: [nv][HS rows (key dim)][HS cols (value dim)], cols contiguous.
// Thread (col, part) owns rows [part*32, +32) of its column; the four parts of a column are adjacent lanes, so the sums
// over rows are two shuffles. The gated RMS norm spans the head's HS columns: each block leaves its outputs and their
// square sums in scratch, and the head's last block to finish norms, gates and quantizes the head.
// Output: y = rms_norm(o) * w * sigmoid(z) (the 27B: silu(z)), as q8_1 rows of nv*HS (blocks lv*4 .. lv*4+3 of row t).
// For a speculative window: snap [MAXT - 1][nv][HS][HS] gets the state after each row but the last, hsnap [MAXT][3][ch]
// the history the window leaves when only its first n rows are kept (variant n - 1, for n < T).
namespace {

constexpr int GDN_Q = 4, GDN_QC = HS / GDN_Q, GDN_THREADS = GDN_QC * 4;

template <int T>
__global__ void __launch_bounds__(GDN_THREADS) k_gdn_core(const float* __restrict__ qkvz, const float* __restrict__ ab,
                                                         float* __restrict__ hist, const float* __restrict__ convw,
                                                         const float* __restrict__ dt, const float* __restrict__ a,
                                                         const float* __restrict__ nw, float* __restrict__ S,
                                                         block_q8_1* __restrict__ yq, const int* __restrict__ ctl,
                                                         float* __restrict__ scratch, float* __restrict__ snap,
                                                         float* __restrict__ hsnap, int nk, int nv, const int* __restrict__ vmap,
                                                         float eps,
                                                         int8_t* __restrict__ tq, float* __restrict__ td,
                                                         float* __restrict__ y32, GdnLanes gl) {
    const int lv = blockIdx.x / GDN_Q, qq = blockIdx.x % GDN_Q, vm = vmap[lv], kh = vm & 255, s0 = vm >> 8, tid = threadIdx.x;
    const int ch = (2 * nk + nv) * HS, row_stride = ch + nv * HS;
    // with lanes: blockIdx.y is a lane's segment of T rows from window row r0 (row0 null: one row, r0 = the segment), on
    // its lane's state, history and ctl; its rows of every buffer, its snapshots at r0 (rows r0 .. r0 + T - 2 of them)
    const int seg = (int) blockIdx.y;
    const int r0 = gl.S ? (gl.row0 ? gl.row0[seg] : seg) : 0;
    if (gl.S) {
        S = gl.S[seg];
        hist = gl.hist[seg];
        ctl = gl.ctl[seg];
        if (gl.snap) {
            snap = gl.snap + (size_t) r0 * nv * HS * HS;
            hsnap = gl.hsnap + (size_t) r0 * 3 * ch;
        }
        qkvz += (size_t) r0 * row_stride;
        ab += (size_t) r0 * 2 * nv;
        yq += (size_t) r0 * (nv * HS / 32);
        if (tq) tq += (size_t) r0 * nv * HS, td += (size_t) r0 * (nv * HS / 32);
        if (y32) y32 += (size_t) r0 * nv * HS;
    }
    const unsigned parity = ((const unsigned*) ctl)[1] & 1u;
    const float* hin = hist + (size_t) parity * 3 * ch;
    float* hout = hist + (size_t) (parity ^ 1u) * 3 * ch;
    // scratch: o [MAXT][nv * HS], square sums [nv][MAXT][GDN_Q], a counter per row and head ([MAXT][nv])
    float* o_all = scratch + (size_t) r0 * nv * HS;
    float* sq_all = scratch + (size_t) MAXT * nv * HS + (size_t) r0 * GDN_Q;
    unsigned* counters = (unsigned*) (scratch + (size_t) MAXT * nv * HS + (size_t) nv * MAXT * GDN_Q) + (size_t) r0 * nv;
    // q, k after conv, silu and the L2 norm; element i at [i % 32][i / 32] (row r of part p: [r][p])
    __shared__ float xs[2][T][32][4];
    __shared__ float vs[T][GDN_QC];        // this block's v columns after conv and silu
    __shared__ float red[GDN_THREADS / 32][2 * T];
    __shared__ float gates[T][2];          // per row: the decay exp(softplus(alpha + dt) * a), beta = sigmoid(b)
    if (tid < T) {
        const float* abt = ab + (size_t) tid * 2 * nv;
        const float x = abt[lv] + dt[lv];
#if FNX_27B   // the decay through double, as gdn_prompt's (gch_exp): __expf's error grows with |x| and compounds in the
              // state row after row (the 27B's edit1 read through windows: KL 1.1e-6 against llama.cpp, the bar 1.5e-7)
        gates[tid][0] = (float) exp((double) ((x > 20.0f ? x : (float) log1p(exp((double) x))) * a[lv]));
#else
        gates[tid][0] = __expf((x > 20.0f ? x : log1pf(__expf(x))) * a[lv]);
#endif
        gates[tid][1] = 1.0f / (1.0f + __expf(-abt[nv + lv]));
    }
    // ---- conv + silu: q and k channels (all HS of each), this block's v channels
#pragma unroll
    for (int e = tid; e < 2 * HS + GDN_QC; e += GDN_THREADS) {
        const int part = e < HS ? 0 : e < 2 * HS ? 1 : 2, i = part < 2 ? e - part * HS : e - 2 * HS;
        const int c = part == 0 ? kh * HS + i : part == 1 ? nk * HS + kh * HS + i : 2 * nk * HS + lv * HS + qq * GDN_QC + i;
        float win[3 + T];
#pragma unroll
        for (int k = 0; k < 3; ++k) win[k] = hin[k * ch + c];
#pragma unroll
        for (int t = 0; t < T; ++t) win[3 + t] = qkvz[(size_t) t * row_stride + c];
        const float w0 = convw[c * 4], w1 = convw[c * 4 + 1], w2 = convw[c * 4 + 2], w3 = convw[c * 4 + 3];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float x = w0 * win[t] + w1 * win[t + 1] + w2 * win[t + 2] + w3 * win[t + 3];
            const float y = x / (1.0f + __expf(-x));
            if (part < 2) xs[part][t][i % 32][i / 32] = y;
            else vs[t][i] = y;
        }
        if (part == 2 || (s0 && qq == 0)) {
#pragma unroll
            for (int k = 0; k < 3; ++k) hout[k * ch + c] = win[T + k];
#pragma unroll
            for (int n = 1; n < T; ++n)
#pragma unroll
                for (int k = 0; k < 3; ++k) hsnap[((size_t) (n - 1) * 3 + k) * ch + c] = win[n + k];
        }
    }
    __syncthreads();
    // ---- L2 norms of q and k: x / sqrt(sum x^2 + 1e-6), per row (HS = GDN_THREADS: one element of each per thread)
    static_assert(HS == GDN_THREADS, "one q and one k element per thread");
    const int warp = tid >> 5, lane = tid & 31;
    {
        float qv[T], kv[T], ss[2 * T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            qv[t] = xs[0][t][tid % 32][tid / 32];
            kv[t] = xs[1][t][tid % 32][tid / 32];
            ss[t] = wsum(qv[t] * qv[t]);
            ss[T + t] = wsum(kv[t] * kv[t]);
        }
        if (lane == 0)
#pragma unroll
            for (int i = 0; i < 2 * T; ++i) red[warp][i] = ss[i];
        __syncthreads();
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float sq = 0.f, sk = 0.f;
#pragma unroll
            for (int w = 0; w < GDN_THREADS / 32; ++w) {
                sq += red[w][t];
                sk += red[w][T + t];
            }
            xs[0][t][tid % 32][tid / 32] = qv[t] * rsqrtf(sq + 1e-6f);
            xs[1][t][tid % 32][tid / 32] = kv[t] * rsqrtf(sk + 1e-6f);
        }
    }
    __syncthreads();
    // ---- the delta rule over the rows
    const int cl = tid >> 2, part = tid & 3, col = qq * GDN_QC + cl;
    float* st = S + (size_t) lv * HS * HS + (size_t) part * 32 * HS + col;
    float s[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) s[r] = st[(size_t) r * HS];
    const float scale = rsqrtf((float) HS);
    float ov[T];
    // rolled: unrolled over T the loop is several KB of code, fetched cold at every launch (the instruction cache does
    // not keep a kernel between layers)
#pragma unroll 1
    for (int t = 0; t < T; ++t) {
        const float gv = gates[t][0], bv = gates[t][1];
        float kvd0 = 0.f, kvd1 = 0.f, kvd2 = 0.f, kvd3 = 0.f;
#pragma unroll
        for (int r = 0; r < 32; r += 4) {
            kvd0 += s[r] * xs[1][t][r][part];
            kvd1 += s[r + 1] * xs[1][t][r + 1][part];
            kvd2 += s[r + 2] * xs[1][t][r + 2][part];
            kvd3 += s[r + 3] * xs[1][t][r + 3][part];
        }
        float kvd = (kvd0 + kvd1) + (kvd2 + kvd3);
        kvd += __shfl_xor_sync(0xffffffffu, kvd, 1);
        kvd += __shfl_xor_sync(0xffffffffu, kvd, 2);
        const float delta = (vs[t][cl] - gv * kvd) * bv;
        float at0 = 0.f, at1 = 0.f, at2 = 0.f, at3 = 0.f;
#pragma unroll
        for (int r = 0; r < 32; r += 4) {
            s[r] = gv * s[r] + xs[1][t][r][part] * delta;
            s[r + 1] = gv * s[r + 1] + xs[1][t][r + 1][part] * delta;
            s[r + 2] = gv * s[r + 2] + xs[1][t][r + 2][part] * delta;
            s[r + 3] = gv * s[r + 3] + xs[1][t][r + 3][part] * delta;
            at0 += s[r] * xs[0][t][r][part];
            at1 += s[r + 1] * xs[0][t][r + 1][part];
            at2 += s[r + 2] * xs[0][t][r + 2][part];
            at3 += s[r + 3] * xs[0][t][r + 3][part];
        }
        float at = (at0 + at1) + (at2 + at3);
        at += __shfl_xor_sync(0xffffffffu, at, 1);
        at += __shfl_xor_sync(0xffffffffu, at, 2);
        ov[t] = at * scale;
        if (t < T - 1) {
            float* sp = snap + (size_t) t * nv * HS * HS + (st - S);
#pragma unroll
            for (int r = 0; r < 32; ++r) sp[(size_t) r * HS] = s[r];
        }
    }
#pragma unroll
    for (int r = 0; r < 32; ++r) st[(size_t) r * HS] = s[r];
    // ---- this block's outputs and their square sums per row (the part-0 lanes hold the column's output)
    {
        float ss[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float v = part == 0 ? ov[t] : 0.f;
            if (part == 0) o_all[(size_t) t * nv * HS + lv * HS + col] = v;
            ss[t] = wsum(v * v);
        }
        if (lane == 0)
#pragma unroll
            for (int t = 0; t < T; ++t) red[warp][t] = ss[t];
        __syncthreads();
        if (tid < T) {
            float v = 0.f;
#pragma unroll
            for (int w = 0; w < GDN_THREADS / 32; ++w) v += red[w][tid];
            sq_all[((size_t) lv * MAXT + tid) * GDN_Q + qq] = v;
        }
    }
    // ---- the head's last block: gated RMS norm and q8_1 for all HS columns
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(&counters[lv], 1u) == GDN_Q - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int w = warp; w < 4 * T; w += GDN_THREADS / 32) {
        const int t = w / 4, b = w % 4, c = b * 32 + lane;
        const volatile float* sqv = sq_all + ((size_t) lv * MAXT + t) * GDN_Q;
        const float ms = (sqv[0] + sqv[1] + sqv[2] + sqv[3]) / (float) HS;
        const float v = ((const volatile float*) o_all)[(size_t) t * nv * HS + lv * HS + c];
        const float z = qkvz[(size_t) t * row_stride + ch + lv * HS + c];
#if FNX_27B   // the 27B gates with silu(z), Flash-Next with sigmoid(z)
        const float xi = v * rsqrtf(ms + eps) * nw[c] * z / (1.0f + __expf(-z));
#else
        const float xi = v * rsqrtf(ms + eps) * nw[c] / (1.0f + __expf(-z));
#endif
        if (y32) y32[(size_t) t * nv * HS + lv * HS + c] = xi;
        const float amax = wmax(fabsf(xi)), sm = wsum(xi);
        const float d = amax / 127.0f;
        block_q8_1& q = yq[(size_t) t * (nv * HS / 32) + lv * 4 + b];
        const int8_t qv = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
        q.qs[lane] = qv;
        if (lane == 0) q.ds = make_half2(__float2half(d), __float2half(sm));
        if (tq) {
            tq[(size_t) t * nv * HS + lv * HS + b * 32 + lane] = qv;
            if (lane == 0) td[(size_t) t * (nv * HS / 32) + lv * 4 + b] = __half2float(__float2half(d));
        }
    }
    if (tid == 0) counters[lv] = 0u;
}

// ---------------------------------------------------------------------------
// BF16 GDN recurrent state helpers (uint4 8xBF16 <-> 8xFP32, recurrence math
// strictly in FP32) and zero-barrier RecoverSSM outer-product commit kernel.
// ---------------------------------------------------------------------------

__device__ __forceinline__ float gdn_bf16_to_f32(uint16_t h) {
    return __uint_as_float((uint32_t) h << 16);
}

__device__ __forceinline__ uint16_t gdn_f32_to_bf16(float x) {
#if !defined(__HIPCC__) && !FNX_HIP && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint16_t out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
#else
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x0040u);  // quiet NaN
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
#endif
}

__device__ __forceinline__ float2 gdn_bf162_to_f32x2(uint32_t packed) {
    return make_float2(__uint_as_float((packed & 0xffffu) << 16),
                       __uint_as_float(packed & 0xffff0000u));
}

__device__ __forceinline__ uint32_t gdn_f32x2_to_bf162(float a, float b) {
#if !defined(__HIPCC__) && !FNX_HIP && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // PTX cvt.rn.bf16x2.f32 dst, src_hi, src_lo: low 16 bits = a, high 16 bits = b
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(b), "f"(a));
    return out;
#else
    return (uint32_t) gdn_f32_to_bf16(a) | ((uint32_t) gdn_f32_to_bf16(b) << 16);
#endif
}

// Vectorized 16-byte (uint4) 8x BF16 <-> 8x FP32 register loads & stores
__device__ __forceinline__ void gdn_load_bf16x8(const void* ptr, float (&dst)[8]) {
    const uint4 v = *reinterpret_cast<const uint4*>(ptr);
    const float2 f0 = gdn_bf162_to_f32x2(v.x);
    const float2 f1 = gdn_bf162_to_f32x2(v.y);
    const float2 f2 = gdn_bf162_to_f32x2(v.z);
    const float2 f3 = gdn_bf162_to_f32x2(v.w);
    dst[0] = f0.x; dst[1] = f0.y;
    dst[2] = f1.x; dst[3] = f1.y;
    dst[4] = f2.x; dst[5] = f2.y;
    dst[6] = f3.x; dst[7] = f3.y;
}

__device__ __forceinline__ void gdn_store_bf16x8(void* ptr, const float (&src)[8]) {
    uint4 out;
    out.x = gdn_f32x2_to_bf162(src[0], src[1]);
    out.y = gdn_f32x2_to_bf162(src[2], src[3]);
    out.z = gdn_f32x2_to_bf162(src[4], src[5]);
    out.w = gdn_f32x2_to_bf162(src[6], src[7]);
    *reinterpret_cast<uint4*>(ptr) = out;
}

template <typename StateT>
__device__ __forceinline__ void gdn_state_load8(const StateT* ptr, float (&dst)[8]) {
    if constexpr (sizeof(StateT) == 4) {
        const float4 a = *reinterpret_cast<const float4*>(ptr);
        const float4 b = *reinterpret_cast<const float4*>(ptr + 4);
        dst[0] = a.x; dst[1] = a.y; dst[2] = a.z; dst[3] = a.w;
        dst[4] = b.x; dst[5] = b.y; dst[6] = b.z; dst[7] = b.w;
    } else {
        gdn_load_bf16x8(ptr, dst);
    }
}

template <typename StateT>
__device__ __forceinline__ void gdn_state_store8(StateT* ptr, const float (&src)[8]) {
    if constexpr (sizeof(StateT) == 4) {
        *reinterpret_cast<float4*>(ptr) = make_float4(src[0], src[1], src[2], src[3]);
        *reinterpret_cast<float4*>(ptr + 4) = make_float4(src[4], src[5], src[6], src[7]);
    } else {
        gdn_store_bf16x8(ptr, src);
    }
}

template <typename StateT>
__device__ __forceinline__ float gdn_state_load1(const StateT* ptr) {
    if constexpr (sizeof(StateT) == 4) return *ptr;
    else return gdn_bf16_to_f32(*ptr);
}

template <typename StateT>
__device__ __forceinline__ void gdn_state_store1(StateT* ptr, float v) {
    if constexpr (sizeof(StateT) == 4) *ptr = v;
    else *ptr = gdn_f32_to_bf16(v);
}

// RecoverSSM tiny-vector capture buffers replacing full-matrix FP32 snap_block:
//   corr   [MAXT][nv][HS] : per-step delta correction vector (v - g * (k^T S)) * beta
//   k_norm [MAXT][nk][HS] : per-step L2-normalized key vector (or [MAXT][nv][HS] if vmap is null)
//   decay  [MAXT][nv]     : per-step decay scalar exp(softplus(alpha + dt) * a)
struct GdnRecoverSsm {
    float* corr = nullptr;
    float* k_norm = nullptr;
    float* decay = nullptr;
};

// Zero-barrier RecoverSSM outer-product fold commit kernel:
// Folds the first `n_commit` verified steps from tiny (corr, k_norm, decay) vectors directly into
// the committed recurrent state S[nv][HS][HS] (StateT = float or uint16_t BF16) entirely in FP32 registers,
// with zero __syncthreads() barriers, zero shared memory, and 100% coalesced 16-byte uint4 (BF16) /
// 32-byte float4x2 (FP32) state transactions.
// Launch geometry: grid = dim3(nv, HS / 32), block = 128 threads.
template <typename StateT>
__global__ void __launch_bounds__(128) gdn_recover_ssm_commit_kernel(
    StateT* __restrict__ S,
    const float* __restrict__ corr,
    const float* __restrict__ k_norm,
    const float* __restrict__ decay,
    const int* __restrict__ vmap,
    int nk, int nv,
    int n_commit,
    const int* __restrict__ n_commit_dev = nullptr) {
    static_assert(HS == 128, "gdn_recover_ssm_commit_kernel assumes HS == 128");
    const int n_raw = n_commit_dev ? *n_commit_dev : n_commit;
    if (n_raw <= 0) return;
    const int n = n_raw > MAXT ? MAXT : n_raw;

    const int lv = (int) blockIdx.x;
    const int r0 = (int) blockIdx.y * 32;
    const int tid = (int) threadIdx.x;
    const int lane_c = tid & 15;       // 0..15 -> 8 consecutive value cols each = all 128 cols
    const int row_g = tid >> 4;        // 0..7  -> 4 key rows each = 32 rows per block
    const int col0 = lane_c * 8;
    const int r_base = r0 + row_g * 4;
    const int kh = vmap ? (vmap[lv] & 255) : lv;
    const int k_heads = vmap ? nk : nv;

    StateT* row_ptr = S + (size_t) lv * HS * HS + (size_t) r_base * HS + col0;
    float s[4][8];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        gdn_state_load8<StateT>(row_ptr + (size_t) r * HS, s[r]);
    }

    // Zero-barrier FP32 register outer-product fold: S_{t+1} = decay_t * S_t + k_norm_t (x) corr_t
#pragma unroll 1
    for (int t = 0; t < n; ++t) {
        const float g_t = __ldg(&decay[(size_t) t * nv + lv]);
        const float4 k4 = __ldg(reinterpret_cast<const float4*>(
            k_norm + ((size_t) t * k_heads + kh) * HS + r_base));
        const float4 c0 = __ldg(reinterpret_cast<const float4*>(
            corr + ((size_t) t * nv + lv) * HS + col0));
        const float4 c1 = __ldg(reinterpret_cast<const float4*>(
            corr + ((size_t) t * nv + lv) * HS + col0 + 4));
        const float kv[4] = {k4.x, k4.y, k4.z, k4.w};
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            s[r][0] = fmaf(g_t, s[r][0], kv[r] * c0.x);
            s[r][1] = fmaf(g_t, s[r][1], kv[r] * c0.y);
            s[r][2] = fmaf(g_t, s[r][2], kv[r] * c0.z);
            s[r][3] = fmaf(g_t, s[r][3], kv[r] * c0.w);
            s[r][4] = fmaf(g_t, s[r][4], kv[r] * c1.x);
            s[r][5] = fmaf(g_t, s[r][5], kv[r] * c1.y);
            s[r][6] = fmaf(g_t, s[r][6], kv[r] * c1.z);
            s[r][7] = fmaf(g_t, s[r][7], kv[r] * c1.w);
        }
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        gdn_state_store8<StateT>(row_ptr + (size_t) r * HS, s[r]);
    }
}

// Batched zero-barrier RecoverSSM commit across all `n_rec` recurrent layers in ONE kernel launch:
//   grid = dim3(nv, HS / 32, n_rec), block = 128 threads.
// Reads S_arr[blockIdx.z] and contiguous per-layer (corr_all, k_norm_all, decay_all) slices,
// folding `n_commit` accepted steps in exact FP32 register order (0-ULP bit-exact with k_gdn_core).
template <typename StateT>
__global__ void __launch_bounds__(128) gdn_recover_ssm_commit_all_kernel(
    StateT* const* __restrict__ S_arr,
    const float* __restrict__ corr_all,
    const float* __restrict__ k_norm_all,
    const float* __restrict__ decay_all,
    const int* __restrict__ vmap,
    int nk, int nv,
    int n_commit) {
    static_assert(HS == 128, "gdn_recover_ssm_commit_all_kernel assumes HS == 128");
    if (n_commit <= 0) return;
    const int n = n_commit > MAXT ? MAXT : n_commit;

    const int lv = (int) blockIdx.x;
    const int r0 = (int) blockIdx.y * 32;
    const int rec_idx = (int) blockIdx.z;
    const int tid = (int) threadIdx.x;
    const int lane_c = tid & 15;
    const int row_g = tid >> 4;
    const int col0 = lane_c * 8;
    const int r_base = r0 + row_g * 4;
    const int kh = vmap ? (vmap[lv] & 255) : lv;
    const int k_heads = vmap ? nk : nv;

    StateT* S = S_arr[rec_idx];
    const float* corr = corr_all + (size_t) rec_idx * MAXT * nv * HS;
    const float* k_norm = k_norm_all + (size_t) rec_idx * MAXT * k_heads * HS;
    const float* decay = decay_all + (size_t) rec_idx * MAXT * nv;

    StateT* row_ptr = S + (size_t) lv * HS * HS + (size_t) r_base * HS + col0;
    float s[4][8];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        gdn_state_load8<StateT>(row_ptr + (size_t) r * HS, s[r]);
    }

#pragma unroll 1
    for (int t = 0; t < n; ++t) {
        const float g_t = __ldg(&decay[(size_t) t * nv + lv]);
        const float4 k4 = __ldg(reinterpret_cast<const float4*>(
            k_norm + ((size_t) t * k_heads + kh) * HS + r_base));
        const float4 c0 = __ldg(reinterpret_cast<const float4*>(
            corr + ((size_t) t * nv + lv) * HS + col0));
        const float4 c1 = __ldg(reinterpret_cast<const float4*>(
            corr + ((size_t) t * nv + lv) * HS + col0 + 4));
        const float kv[4] = {k4.x, k4.y, k4.z, k4.w};
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            s[r][0] = fmaf(g_t, s[r][0], kv[r] * c0.x);
            s[r][1] = fmaf(g_t, s[r][1], kv[r] * c0.y);
            s[r][2] = fmaf(g_t, s[r][2], kv[r] * c0.z);
            s[r][3] = fmaf(g_t, s[r][3], kv[r] * c0.w);
            s[r][4] = fmaf(g_t, s[r][4], kv[r] * c1.x);
            s[r][5] = fmaf(g_t, s[r][5], kv[r] * c1.y);
            s[r][6] = fmaf(g_t, s[r][6], kv[r] * c1.z);
            s[r][7] = fmaf(g_t, s[r][7], kv[r] * c1.w);
        }
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        gdn_state_store8<StateT>(row_ptr + (size_t) r * HS, s[r]);
    }
}

// Templated BF16/FP32 GDN core helper with optional RecoverSSM tiny-vector capture:
// Reads S in StateT (uint16_t BF16 or float FP32), runs all delta-rule recurrence and RMS norm in FP32,
// and either writes tiny (corr, k_norm, decay) vectors for deferred zero-barrier commit (when rec.corr != nullptr,
// leaving base state S unmodified for zero-copy rollback) or updates S in-place.
template <int T, typename StateT>
__global__ void __launch_bounds__(GDN_THREADS) k_gdn_core_typed(
    const float* __restrict__ qkvz, const float* __restrict__ ab,
    float* __restrict__ hist, const float* __restrict__ convw,
    const float* __restrict__ dt, const float* __restrict__ a,
    const float* __restrict__ nw, StateT* __restrict__ S,
    block_q8_1* __restrict__ yq, const int* __restrict__ ctl,
    float* __restrict__ scratch, GdnRecoverSsm rec,
    float* __restrict__ hsnap, int nk, int nv, const int* __restrict__ vmap,
    float eps, int8_t* __restrict__ tq, float* __restrict__ td,
    float* __restrict__ y32) {
    const int lv = blockIdx.x / GDN_Q, qq = blockIdx.x % GDN_Q, vm = vmap[lv], kh = vm & 255, s0 = vm >> 8, tid = threadIdx.x;
    const int ch = (2 * nk + nv) * HS, row_stride = ch + nv * HS;
    const unsigned parity = ((const unsigned*) ctl)[1] & 1u;
    const float* hin = hist + (size_t) parity * 3 * ch;
    float* hout = hist + (size_t) (parity ^ 1u) * 3 * ch;
    float* o_all = scratch;
    float* sq_all = scratch + (size_t) MAXT * nv * HS;
    unsigned* counters = (unsigned*) (scratch + (size_t) MAXT * nv * HS + (size_t) nv * MAXT * GDN_Q);
    __shared__ float xs[2][T][32][4];
    __shared__ float vs[T][GDN_QC];
    __shared__ float red[GDN_THREADS / 32][2 * T];
    __shared__ float gates[T][2];
    if (tid < T) {
        const float* abt = ab + (size_t) tid * 2 * nv;
        const float x = abt[lv] + dt[lv];
#if FNX_27B
        gates[tid][0] = (float) exp((double) ((x > 20.0f ? x : (float) log1p(exp((double) x))) * a[lv]));
#else
        gates[tid][0] = __expf((x > 20.0f ? x : log1pf(__expf(x))) * a[lv]);
#endif
        gates[tid][1] = 1.0f / (1.0f + __expf(-abt[nv + lv]));
        if (rec.decay && qq == 0) rec.decay[(size_t) tid * nv + lv] = gates[tid][0];
    }
#pragma unroll
    for (int e = tid; e < 2 * HS + GDN_QC; e += GDN_THREADS) {
        const int part = e < HS ? 0 : e < 2 * HS ? 1 : 2, i = part < 2 ? e - part * HS : e - 2 * HS;
        const int c = part == 0 ? kh * HS + i : part == 1 ? nk * HS + kh * HS + i : 2 * nk * HS + lv * HS + qq * GDN_QC + i;
        float win[3 + T];
#pragma unroll
        for (int k = 0; k < 3; ++k) win[k] = hin[k * ch + c];
#pragma unroll
        for (int t = 0; t < T; ++t) win[3 + t] = qkvz[(size_t) t * row_stride + c];
        const float w0 = convw[c * 4], w1 = convw[c * 4 + 1], w2 = convw[c * 4 + 2], w3 = convw[c * 4 + 3];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float x = w0 * win[t] + w1 * win[t + 1] + w2 * win[t + 2] + w3 * win[t + 3];
            const float y = x / (1.0f + __expf(-x));
            if (part < 2) xs[part][t][i % 32][i / 32] = y;
            else vs[t][i] = y;
        }
        if (part == 2 || (s0 && qq == 0)) {
#pragma unroll
            for (int k = 0; k < 3; ++k) hout[k * ch + c] = win[T + k];
            if (hsnap) {
#pragma unroll
                for (int n = 1; n < T; ++n)
#pragma unroll
                    for (int k = 0; k < 3; ++k) hsnap[((size_t) (n - 1) * 3 + k) * ch + c] = win[n + k];
            }
        }
    }
    __syncthreads();
    static_assert(HS == GDN_THREADS, "one q and one k element per thread");
    const int warp = tid >> 5, lane = tid & 31;
    {
        float qv[T], kv[T], ss[2 * T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            qv[t] = xs[0][t][tid % 32][tid / 32];
            kv[t] = xs[1][t][tid % 32][tid / 32];
            ss[t] = wsum(qv[t] * qv[t]);
            ss[T + t] = wsum(kv[t] * kv[t]);
        }
        if (lane == 0)
#pragma unroll
            for (int i = 0; i < 2 * T; ++i) red[warp][i] = ss[i];
        __syncthreads();
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float sq = 0.f, sk = 0.f;
#pragma unroll
            for (int w = 0; w < GDN_THREADS / 32; ++w) {
                sq += red[w][t];
                sk += red[w][T + t];
            }
            const float qn = qv[t] * rsqrtf(sq + 1e-6f);
            const float kn = kv[t] * rsqrtf(sk + 1e-6f);
            xs[0][t][tid % 32][tid / 32] = qn;
            xs[1][t][tid % 32][tid / 32] = kn;
            if (rec.k_norm && s0 && qq == 0) rec.k_norm[((size_t) t * nk + kh) * HS + tid] = kn;
        }
    }
    __syncthreads();
    const int cl = tid >> 2, part = tid & 3, col = qq * GDN_QC + cl;
    StateT* st = S + (size_t) lv * HS * HS + (size_t) part * 32 * HS + col;
    float s[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) s[r] = gdn_state_load1<StateT>(st + (size_t) r * HS);
    const float scale = rsqrtf((float) HS);
    float ov[T];
#pragma unroll 1
    for (int t = 0; t < T; ++t) {
        const float gv = gates[t][0], bv = gates[t][1];
        float kvd0 = 0.f, kvd1 = 0.f, kvd2 = 0.f, kvd3 = 0.f;
#pragma unroll
        for (int r = 0; r < 32; r += 4) {
            kvd0 += s[r] * xs[1][t][r][part];
            kvd1 += s[r + 1] * xs[1][t][r + 1][part];
            kvd2 += s[r + 2] * xs[1][t][r + 2][part];
            kvd3 += s[r + 3] * xs[1][t][r + 3][part];
        }
        float kvd = (kvd0 + kvd1) + (kvd2 + kvd3);
        kvd += __shfl_xor_sync(0xffffffffu, kvd, 1);
        kvd += __shfl_xor_sync(0xffffffffu, kvd, 2);
        const float delta = (vs[t][cl] - gv * kvd) * bv;
        if (rec.corr && part == 0) rec.corr[((size_t) t * nv + lv) * HS + col] = delta;
        float at0 = 0.f, at1 = 0.f, at2 = 0.f, at3 = 0.f;
#pragma unroll
        for (int r = 0; r < 32; r += 4) {
            s[r] = gv * s[r] + xs[1][t][r][part] * delta;
            s[r + 1] = gv * s[r + 1] + xs[1][t][r + 1][part] * delta;
            s[r + 2] = gv * s[r + 2] + xs[1][t][r + 2][part] * delta;
            s[r + 3] = gv * s[r + 3] + xs[1][t][r + 3][part] * delta;
            at0 += s[r] * xs[0][t][r][part];
            at1 += s[r + 1] * xs[0][t][r + 1][part];
            at2 += s[r + 2] * xs[0][t][r + 2][part];
            at3 += s[r + 3] * xs[0][t][r + 3][part];
        }
        float at = (at0 + at1) + (at2 + at3);
        at += __shfl_xor_sync(0xffffffffu, at, 1);
        at += __shfl_xor_sync(0xffffffffu, at, 2);
        ov[t] = at * scale;
    }
    // When RecoverSSM capture is active, leave committed base state S untouched (commit runs gdn_recover_ssm_commit_kernel).
    if (!rec.corr) {
#pragma unroll
        for (int r = 0; r < 32; ++r) gdn_state_store1<StateT>(st + (size_t) r * HS, s[r]);
    }
    {
        float ss[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float v = part == 0 ? ov[t] : 0.f;
            if (part == 0) o_all[(size_t) t * nv * HS + lv * HS + col] = v;
            ss[t] = wsum(v * v);
        }
        if (lane == 0)
#pragma unroll
            for (int t = 0; t < T; ++t) red[warp][t] = ss[t];
        __syncthreads();
        if (tid < T) {
            float v = 0.f;
#pragma unroll
            for (int w = 0; w < GDN_THREADS / 32; ++w) v += red[w][tid];
            sq_all[((size_t) lv * MAXT + tid) * GDN_Q + qq] = v;
        }
    }
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(&counters[lv], 1u) == GDN_Q - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int w = warp; w < 4 * T; w += GDN_THREADS / 32) {
        const int t = w / 4, b = w % 4, c = b * 32 + lane;
        const volatile float* sqv = sq_all + ((size_t) lv * MAXT + t) * GDN_Q;
        const float ms = (sqv[0] + sqv[1] + sqv[2] + sqv[3]) / (float) HS;
        const float v = ((const volatile float*) o_all)[(size_t) t * nv * HS + lv * HS + c];
        const float z = qkvz[(size_t) t * row_stride + ch + lv * HS + c];
#if FNX_27B
        const float xi = v * rsqrtf(ms + eps) * nw[c] * z / (1.0f + __expf(-z));
#else
        const float xi = v * rsqrtf(ms + eps) * nw[c] / (1.0f + __expf(-z));
#endif
        if (y32) y32[(size_t) t * nv * HS + lv * HS + c] = xi;
        const float amax = wmax(fabsf(xi)), sm = wsum(xi);
        const float d = amax / 127.0f;
        block_q8_1& q = yq[(size_t) t * (nv * HS / 32) + lv * 4 + b];
        const int8_t qv = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
        q.qs[lane] = qv;
        if (lane == 0) q.ds = make_half2(__float2half(d), __float2half(sm));
        if (tq) {
            tq[(size_t) t * nv * HS + lv * HS + b * 32 + lane] = qv;
            if (lane == 0) td[(size_t) t * (nv * HS / 32) + lv * 4 + b] = __half2float(__float2half(d));
        }
    }
    if (tid == 0) counters[lv] = 0u;
}

}  // namespace
