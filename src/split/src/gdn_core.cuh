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

#if !FNX_HIP
// MG08: Coalesced float4 row-major tiling with GDN_Q = 8 (16 V-cols = 4 float4s/row, 128 threads = 32 key-row groups x 4 float4 lanes):
//   - 64 CTAs on TP4 (nv=8, 100% SM fill on 36 SMs vs 32 CTAs / 4 SMs idle) and 128 CTAs on TP2 (nv=16)
//   - 100% coalesced 16B float4 loads/stores on S[nv][HS][HS] (0 wasted sector bytes vs old 16 KB inter-lane stride)
//   - 16 FP32 state regs/thread (down from 32) + 3-tap conv shift register + warp-float4 L2 norm -> 0 B STACK across T=1..16
//   - Exact exp(double) decay for all models (eliminates __expf compounding drift)
constexpr int GDN_Q = 8, GDN_QC = HS / GDN_Q, GDN_THREADS = 128;
static_assert(GDN_Q * GDN_QC == HS && GDN_QC == 16 && GDN_THREADS == 128, "MG08 GDN decode geometry");

template <int T>
__global__ void __launch_bounds__(GDN_THREADS, 4) k_gdn_core(const float* __restrict__ qkvz, const float* __restrict__ ab,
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
    float* o_all = scratch + (size_t) r0 * nv * HS;
    float* sq_all = scratch + (size_t) MAXT * nv * HS + (size_t) r0 * GDN_Q;
    unsigned* counters = (unsigned*) (scratch + (size_t) MAXT * nv * HS + (size_t) nv * MAXT * GDN_Q) + (size_t) r0 * nv;

    __shared__ __align__(16) float qs[T][HS];
    __shared__ __align__(16) float ks[T][HS];
    __shared__ __align__(16) float vs[T][GDN_QC];
    __shared__ __align__(16) float at_w[4][T][GDN_QC];
    __shared__ __align__(16) float kvd_w[2][4][GDN_QC];
    __shared__ float gates[T][2];

    if (tid < T) {
        const float* abt = ab + (size_t) tid * 2 * nv;
        const double xd = (double) (abt[lv] + dt[lv]);
        const double sp = (xd > 20.0) ? xd : log1p(exp(xd));
        gates[tid][0] = (float) exp(sp * (double) a[lv]);
        gates[tid][1] = 1.0f / (1.0f + __expf(-abt[nv + lv]));
    }
    // ---- conv + silu with 3-tap shift register (zero win[3+T] stack spill)
    for (int e = tid; e < 2 * HS + GDN_QC; e += GDN_THREADS) {
        const int part = e < HS ? 0 : (e < 2 * HS ? 1 : 2);
        const int i = part == 0 ? e : (part == 1 ? e - HS : e - 2 * HS);
        const int c = part == 0 ? kh * HS + i : (part == 1 ? nk * HS + kh * HS + i : 2 * nk * HS + lv * HS + qq * GDN_QC + i);
        float p0 = hin[0 * ch + c], p1 = hin[1 * ch + c], p2 = hin[2 * ch + c];
        const float4 cw = *reinterpret_cast<const float4*>(convw + (size_t) c * 4);
        const bool write_h = (part == 2) || (s0 && qq == 0);
#pragma unroll 1
        for (int t = 0; t < T; ++t) {
            const float xin = qkvz[(size_t) t * row_stride + c];
            const float x = cw.x * p0 + cw.y * p1 + cw.z * p2 + cw.w * xin;
            const float y = x / (1.0f + __expf(-x));
            if (part == 0) qs[t][i] = y;
            else if (part == 1) ks[t][i] = y;
            else vs[t][i] = y;
            p0 = p1; p1 = p2; p2 = xin;
            if constexpr (T > 1) {
                if (write_h && hsnap && t < T - 1) {
                    hsnap[((size_t) t * 3 + 0) * ch + c] = p0;
                    hsnap[((size_t) t * 3 + 1) * ch + c] = p1;
                    hsnap[((size_t) t * 3 + 2) * ch + c] = p2;
                }
            }
        }
        if (write_h) {
            hout[0 * ch + c] = p0;
            hout[1 * ch + c] = p1;
            hout[2 * ch + c] = p2;
        }
    }
    __syncthreads();
    // ---- L2 norms of q and k: 1 warp per 128-element vector via float4 (zero red SMEM, zero qv[T]/kv[T] spills)
    const int warp = tid >> 5, lane = tid & 31;
#pragma unroll 1
    for (int w = warp; w < 2 * T; w += 4) {
        const int is_k = w & 1;
        const int t = w >> 1;
        float* vec = is_k ? ks[t] : qs[t];
        const float4 v = *reinterpret_cast<const float4*>(vec + lane * 4);
        const float sq = wsum(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))));
        const float rn = rsqrtf(sq + 1e-6f);
        *reinterpret_cast<float4*>(vec + lane * 4) = make_float4(v.x * rn, v.y * rn, v.z * rn, v.w * rn);
    }
    __syncthreads();
    // ---- Coalesced float4 delta rule: 32 key-row groups (4 rows/thr) x 4 float4 V-col lanes (16 regs/thr!)
    const int rg = tid >> 2, cg = tid & 3, r_w = lane >> 2;
    const int col0 = qq * GDN_QC + cg * 4;
    float* st = S + (size_t) lv * HS * HS + (size_t) (4 * rg) * HS + col0;
    float s[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float4 v = *reinterpret_cast<const float4*>(st + (size_t) r * HS);
        s[r][0] = v.x; s[r][1] = v.y; s[r][2] = v.z; s[r][3] = v.w;
    }
    const float scale = rsqrtf((float) HS);
#pragma unroll 1
    for (int t = 0; t < T; ++t) {
        const float gv = gates[t][0], bv = gates[t][1];
        const float4 kv = *reinterpret_cast<const float4*>(&ks[t][4 * rg]);
        float kvd0 = fmaf(s[0][0], kv.x, fmaf(s[1][0], kv.y, fmaf(s[2][0], kv.z, s[3][0] * kv.w)));
        float kvd1 = fmaf(s[0][1], kv.x, fmaf(s[1][1], kv.y, fmaf(s[2][1], kv.z, s[3][1] * kv.w)));
        float kvd2 = fmaf(s[0][2], kv.x, fmaf(s[1][2], kv.y, fmaf(s[2][2], kv.z, s[3][2] * kv.w)));
        float kvd3 = fmaf(s[0][3], kv.x, fmaf(s[1][3], kv.y, fmaf(s[2][3], kv.z, s[3][3] * kv.w)));
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
            kvd0 += __shfl_xor_sync(0xffffffffu, kvd0, o);
            kvd1 += __shfl_xor_sync(0xffffffffu, kvd1, o);
            kvd2 += __shfl_xor_sync(0xffffffffu, kvd2, o);
            kvd3 += __shfl_xor_sync(0xffffffffu, kvd3, o);
        }
        const int kb = t & 1;
        if (r_w == 0) *reinterpret_cast<float4*>(&kvd_w[kb][warp][cg * 4]) = make_float4(kvd0, kvd1, kvd2, kvd3);
        __syncthreads();
        const float4 w0 = *reinterpret_cast<const float4*>(&kvd_w[kb][0][cg * 4]);
        const float4 w1 = *reinterpret_cast<const float4*>(&kvd_w[kb][1][cg * 4]);
        const float4 w2 = *reinterpret_cast<const float4*>(&kvd_w[kb][2][cg * 4]);
        const float4 w3 = *reinterpret_cast<const float4*>(&kvd_w[kb][3][cg * 4]);
        const float4 vv = *reinterpret_cast<const float4*>(&vs[t][cg * 4]);
        const float d0 = (vv.x - gv * ((w0.x + w1.x) + (w2.x + w3.x))) * bv;
        const float d1 = (vv.y - gv * ((w0.y + w1.y) + (w2.y + w3.y))) * bv;
        const float d2 = (vv.z - gv * ((w0.z + w1.z) + (w2.z + w3.z))) * bv;
        const float d3 = (vv.w - gv * ((w0.w + w1.w) + (w2.w + w3.w))) * bv;
        const float4 qv = *reinterpret_cast<const float4*>(&qs[t][4 * rg]);
        float at0 = 0.f, at1 = 0.f, at2 = 0.f, at3 = 0.f;
        const float kf[4] = {kv.x, kv.y, kv.z, kv.w};
        const float qf[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            s[r][0] = fmaf(gv, s[r][0], kf[r] * d0); at0 = fmaf(s[r][0], qf[r], at0);
            s[r][1] = fmaf(gv, s[r][1], kf[r] * d1); at1 = fmaf(s[r][1], qf[r], at1);
            s[r][2] = fmaf(gv, s[r][2], kf[r] * d2); at2 = fmaf(s[r][2], qf[r], at2);
            s[r][3] = fmaf(gv, s[r][3], kf[r] * d3); at3 = fmaf(s[r][3], qf[r], at3);
        }
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
            at0 += __shfl_xor_sync(0xffffffffu, at0, o);
            at1 += __shfl_xor_sync(0xffffffffu, at1, o);
            at2 += __shfl_xor_sync(0xffffffffu, at2, o);
            at3 += __shfl_xor_sync(0xffffffffu, at3, o);
        }
        if (r_w == 0) *reinterpret_cast<float4*>(&at_w[warp][t][cg * 4]) = make_float4(at0 * scale, at1 * scale, at2 * scale, at3 * scale);
        if constexpr (T > 1) {
            if (t < T - 1 && snap) {
                float* sp = snap + (size_t) t * nv * HS * HS + (st - S);
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    *reinterpret_cast<float4*>(sp + (size_t) r * HS) = make_float4(s[r][0], s[r][1], s[r][2], s[r][3]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r)
        *reinterpret_cast<float4*>(st + (size_t) r * HS) = make_float4(s[r][0], s[r][1], s[r][2], s[r][3]);
    __syncthreads();
    // ---- Outputs and per-block square sums (rg = token 0..T-1, cg = 0..3 -> 16 cols; warp-uniform shuffle)
    {
        const int ts = rg < T ? rg : 0;
        const float4 a0 = *reinterpret_cast<const float4*>(&at_w[0][ts][cg * 4]);
        const float4 a1 = *reinterpret_cast<const float4*>(&at_w[1][ts][cg * 4]);
        const float4 a2 = *reinterpret_cast<const float4*>(&at_w[2][ts][cg * 4]);
        const float4 a3 = *reinterpret_cast<const float4*>(&at_w[3][ts][cg * 4]);
        const float4 ov = make_float4((a0.x + a1.x) + (a2.x + a3.x), (a0.y + a1.y) + (a2.y + a3.y),
                                      (a0.z + a1.z) + (a2.z + a3.z), (a0.w + a1.w) + (a2.w + a3.w));
        if (rg < T) *reinterpret_cast<float4*>(o_all + (size_t) rg * nv * HS + lv * HS + col0) = ov;
        float ss = fmaf(ov.x, ov.x, fmaf(ov.y, ov.y, fmaf(ov.z, ov.z, ov.w * ov.w)));
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        if (rg < T && cg == 0) sq_all[((size_t) lv * MAXT + rg) * GDN_Q + qq] = ss;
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
        float ss_tot = 0.f;
#pragma unroll
        for (int q = 0; q < GDN_Q; ++q) ss_tot += sqv[q];
        const float ms = ss_tot / (float) HS;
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
#else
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
    float* o_all = scratch + (size_t) r0 * nv * HS;
    float* sq_all = scratch + (size_t) MAXT * nv * HS + (size_t) r0 * GDN_Q;
    unsigned* counters = (unsigned*) (scratch + (size_t) MAXT * nv * HS + (size_t) nv * MAXT * GDN_Q) + (size_t) r0 * nv;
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
#pragma unroll
            for (int n = 1; n < T; ++n)
#pragma unroll
                for (int k = 0; k < 3; ++k) hsnap[((size_t) (n - 1) * 3 + k) * ch + c] = win[n + k];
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
            xs[0][t][tid % 32][tid / 32] = qv[t] * rsqrtf(sq + 1e-6f);
            xs[1][t][tid % 32][tid / 32] = kv[t] * rsqrtf(sk + 1e-6f);
        }
    }
    __syncthreads();
    const int cl = tid >> 2, part = tid & 3, col = qq * GDN_QC + cl;
    float* st = S + (size_t) lv * HS * HS + (size_t) part * 32 * HS + col;
    float s[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) s[r] = st[(size_t) r * HS];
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
#endif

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

template <typename StateT>
__device__ __forceinline__ float4 gdn_state_load4(const StateT* ptr) {
    if constexpr (sizeof(StateT) == 4) {
        return *reinterpret_cast<const float4*>(ptr);
    } else {
        const uint2 v = *reinterpret_cast<const uint2*>(ptr);
        const float2 f0 = gdn_bf162_to_f32x2(v.x);
        const float2 f1 = gdn_bf162_to_f32x2(v.y);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    }
}

template <typename StateT>
__device__ __forceinline__ void gdn_state_store4(StateT* ptr, float4 v) {
    if constexpr (sizeof(StateT) == 4) {
        *reinterpret_cast<float4*>(ptr) = v;
    } else {
        *reinterpret_cast<uint2*>(ptr) = make_uint2(gdn_f32x2_to_bf162(v.x, v.y), gdn_f32x2_to_bf162(v.z, v.w));
    }
}

// Templated FP32 (or BF16) GDN core helper with optional RecoverSSM tiny-vector capture:
// Reads S in StateT (float FP32 in production), runs all delta-rule recurrence and RMS norm in FP32,
// and either writes tiny (corr, k_norm, decay) vectors for deferred zero-barrier commit (when rec.corr != nullptr,
// leaving base state S unmodified for zero-copy rollback) or updates S in-place.
#if !FNX_HIP
template <int T, typename StateT>
__global__ void __launch_bounds__(GDN_THREADS, 4) k_gdn_core_typed(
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

    __shared__ __align__(16) float qs[T][HS];
    __shared__ __align__(16) float ks[T][HS];
    __shared__ __align__(16) float vs[T][GDN_QC];
    __shared__ __align__(16) float at_w[4][T][GDN_QC];
    __shared__ __align__(16) float kvd_w[2][4][GDN_QC];
    __shared__ float gates[T][2];

    if (tid < T) {
        const float* abt = ab + (size_t) tid * 2 * nv;
        const double xd = (double) (abt[lv] + dt[lv]);
        const double sp = (xd > 20.0) ? xd : log1p(exp(xd));
        gates[tid][0] = (float) exp(sp * (double) a[lv]);
        gates[tid][1] = 1.0f / (1.0f + __expf(-abt[nv + lv]));
        if (rec.decay && qq == 0) rec.decay[(size_t) tid * nv + lv] = gates[tid][0];
    }
    for (int e = tid; e < 2 * HS + GDN_QC; e += GDN_THREADS) {
        const int part = e < HS ? 0 : (e < 2 * HS ? 1 : 2);
        const int i = part == 0 ? e : (part == 1 ? e - HS : e - 2 * HS);
        const int c = part == 0 ? kh * HS + i : (part == 1 ? nk * HS + kh * HS + i : 2 * nk * HS + lv * HS + qq * GDN_QC + i);
        float p0 = hin[0 * ch + c], p1 = hin[1 * ch + c], p2 = hin[2 * ch + c];
        const float4 cw = *reinterpret_cast<const float4*>(convw + (size_t) c * 4);
        const bool write_h = (part == 2) || (s0 && qq == 0);
#pragma unroll 1
        for (int t = 0; t < T; ++t) {
            const float xin = qkvz[(size_t) t * row_stride + c];
            const float x = cw.x * p0 + cw.y * p1 + cw.z * p2 + cw.w * xin;
            const float y = x / (1.0f + __expf(-x));
            if (part == 0) qs[t][i] = y;
            else if (part == 1) ks[t][i] = y;
            else vs[t][i] = y;
            p0 = p1; p1 = p2; p2 = xin;
            if constexpr (T > 1) {
                if (write_h && hsnap && t < T - 1) {
                    hsnap[((size_t) t * 3 + 0) * ch + c] = p0;
                    hsnap[((size_t) t * 3 + 1) * ch + c] = p1;
                    hsnap[((size_t) t * 3 + 2) * ch + c] = p2;
                }
            }
        }
        if (write_h) {
            hout[0 * ch + c] = p0;
            hout[1 * ch + c] = p1;
            hout[2 * ch + c] = p2;
        }
    }
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
#pragma unroll 1
    for (int w = warp; w < 2 * T; w += 4) {
        const int is_k = w & 1;
        const int t = w >> 1;
        float* vec = is_k ? ks[t] : qs[t];
        const float4 v = *reinterpret_cast<const float4*>(vec + lane * 4);
        const float sq = wsum(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))));
        const float rn = rsqrtf(sq + 1e-6f);
        const float4 vn = make_float4(v.x * rn, v.y * rn, v.z * rn, v.w * rn);
        *reinterpret_cast<float4*>(vec + lane * 4) = vn;
        if (is_k && rec.k_norm && s0 && qq == 0)
            *reinterpret_cast<float4*>(rec.k_norm + ((size_t) t * nk + kh) * HS + lane * 4) = vn;
    }
    __syncthreads();
    const int rg = tid >> 2, cg = tid & 3, r_w = lane >> 2;
    const int col0 = qq * GDN_QC + cg * 4;
    StateT* st = S + (size_t) lv * HS * HS + (size_t) (4 * rg) * HS + col0;
    float s[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float4 v = gdn_state_load4<StateT>(st + (size_t) r * HS);
        s[r][0] = v.x; s[r][1] = v.y; s[r][2] = v.z; s[r][3] = v.w;
    }
    const float scale = rsqrtf((float) HS);
#pragma unroll 1
    for (int t = 0; t < T; ++t) {
        const float gv = gates[t][0], bv = gates[t][1];
        const float4 kv = *reinterpret_cast<const float4*>(&ks[t][4 * rg]);
        float kvd0 = fmaf(s[0][0], kv.x, fmaf(s[1][0], kv.y, fmaf(s[2][0], kv.z, s[3][0] * kv.w)));
        float kvd1 = fmaf(s[0][1], kv.x, fmaf(s[1][1], kv.y, fmaf(s[2][1], kv.z, s[3][1] * kv.w)));
        float kvd2 = fmaf(s[0][2], kv.x, fmaf(s[1][2], kv.y, fmaf(s[2][2], kv.z, s[3][2] * kv.w)));
        float kvd3 = fmaf(s[0][3], kv.x, fmaf(s[1][3], kv.y, fmaf(s[2][3], kv.z, s[3][3] * kv.w)));
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
            kvd0 += __shfl_xor_sync(0xffffffffu, kvd0, o);
            kvd1 += __shfl_xor_sync(0xffffffffu, kvd1, o);
            kvd2 += __shfl_xor_sync(0xffffffffu, kvd2, o);
            kvd3 += __shfl_xor_sync(0xffffffffu, kvd3, o);
        }
        const int kb = t & 1;
        if (r_w == 0) *reinterpret_cast<float4*>(&kvd_w[kb][warp][cg * 4]) = make_float4(kvd0, kvd1, kvd2, kvd3);
        __syncthreads();
        const float4 w0 = *reinterpret_cast<const float4*>(&kvd_w[kb][0][cg * 4]);
        const float4 w1 = *reinterpret_cast<const float4*>(&kvd_w[kb][1][cg * 4]);
        const float4 w2 = *reinterpret_cast<const float4*>(&kvd_w[kb][2][cg * 4]);
        const float4 w3 = *reinterpret_cast<const float4*>(&kvd_w[kb][3][cg * 4]);
        const float4 vv = *reinterpret_cast<const float4*>(&vs[t][cg * 4]);
        const float d0 = (vv.x - gv * ((w0.x + w1.x) + (w2.x + w3.x))) * bv;
        const float d1 = (vv.y - gv * ((w0.y + w1.y) + (w2.y + w3.y))) * bv;
        const float d2 = (vv.z - gv * ((w0.z + w1.z) + (w2.z + w3.z))) * bv;
        const float d3 = (vv.w - gv * ((w0.w + w1.w) + (w2.w + w3.w))) * bv;
        if (rec.corr && rg == 0)
            *reinterpret_cast<float4*>(rec.corr + ((size_t) t * nv + lv) * HS + col0) = make_float4(d0, d1, d2, d3);
        const float4 qv = *reinterpret_cast<const float4*>(&qs[t][4 * rg]);
        float at0 = 0.f, at1 = 0.f, at2 = 0.f, at3 = 0.f;
        const float kf[4] = {kv.x, kv.y, kv.z, kv.w};
        const float qf[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            s[r][0] = fmaf(gv, s[r][0], kf[r] * d0); at0 = fmaf(s[r][0], qf[r], at0);
            s[r][1] = fmaf(gv, s[r][1], kf[r] * d1); at1 = fmaf(s[r][1], qf[r], at1);
            s[r][2] = fmaf(gv, s[r][2], kf[r] * d2); at2 = fmaf(s[r][2], qf[r], at2);
            s[r][3] = fmaf(gv, s[r][3], kf[r] * d3); at3 = fmaf(s[r][3], qf[r], at3);
        }
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
            at0 += __shfl_xor_sync(0xffffffffu, at0, o);
            at1 += __shfl_xor_sync(0xffffffffu, at1, o);
            at2 += __shfl_xor_sync(0xffffffffu, at2, o);
            at3 += __shfl_xor_sync(0xffffffffu, at3, o);
        }
        if (r_w == 0) *reinterpret_cast<float4*>(&at_w[warp][t][cg * 4]) = make_float4(at0 * scale, at1 * scale, at2 * scale, at3 * scale);
    }
    if (!rec.corr) {
#pragma unroll
        for (int r = 0; r < 4; ++r)
            gdn_state_store4<StateT>(st + (size_t) r * HS, make_float4(s[r][0], s[r][1], s[r][2], s[r][3]));
    }
    __syncthreads();
    {
        const int ts = rg < T ? rg : 0;
        const float4 a0 = *reinterpret_cast<const float4*>(&at_w[0][ts][cg * 4]);
        const float4 a1 = *reinterpret_cast<const float4*>(&at_w[1][ts][cg * 4]);
        const float4 a2 = *reinterpret_cast<const float4*>(&at_w[2][ts][cg * 4]);
        const float4 a3 = *reinterpret_cast<const float4*>(&at_w[3][ts][cg * 4]);
        const float4 ov = make_float4((a0.x + a1.x) + (a2.x + a3.x), (a0.y + a1.y) + (a2.y + a3.y),
                                      (a0.z + a1.z) + (a2.z + a3.z), (a0.w + a1.w) + (a2.w + a3.w));
        if (rg < T) *reinterpret_cast<float4*>(o_all + (size_t) rg * nv * HS + lv * HS + col0) = ov;
        float ss = fmaf(ov.x, ov.x, fmaf(ov.y, ov.y, fmaf(ov.z, ov.z, ov.w * ov.w)));
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        if (rg < T && cg == 0) sq_all[((size_t) lv * MAXT + rg) * GDN_Q + qq] = ss;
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
        float ss_tot = 0.f;
#pragma unroll
        for (int q = 0; q < GDN_Q; ++q) ss_tot += sqv[q];
        const float ms = ss_tot / (float) HS;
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
#else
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
#endif

}  // namespace
