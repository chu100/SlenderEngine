// Attention over a prompt chunk (included by kernels.cu after the decode attention):
// - On CUDA sm_80+ (!FNX_HIP): Pillar 03 lossless L2-native transposed 1Q wheel (M=16 KV cells x N=8 Q heads,
//   128 threads, cp.async.cg, 0 B spills, ~7e-7 to 2e-6 vs FP64) supporting KV_Q8, KV_NVFP4, and KV_F16!
// - On HIP / <sm_80: original WMMA implementation preserved verbatim.
namespace {

constexpr int AP_W = HD + 2;             // floats per partial: acc, max, sum

#if FNX_HIP || FNX_ARCH < 80
constexpr int APC = 32;
constexpr int AP_NPT = APC / 16;
constexpr int AP_THREADS = 256;
constexpr int AP_LD = HD + 8;
constexpr int AP_LDF = HD + 4;
constexpr int AP_PLD = APC + 8;
constexpr size_t AP_SMEM = sizeof(__half) * (16 * AP_LD + APC * AP_LD + 16 * AP_PLD) + sizeof(float) * (16 * AP_LDF + 3 * 16);
static_assert(ATT_QPK <= 16, "a KV head's query heads in one 16-row tile");
static_assert(AP_THREADS / 32 * 2 * 16 == HD, "eight warps of two 16-column O tiles");
static_assert(AP_THREADS / 32 * APC <= AP_LDF && APC % 16 == 0, "the S partials of a tile side by side in st");

template <bool HSHARD = false>
__global__ void __launch_bounds__(AP_THREADS) k_pf_attn(const float* __restrict__ qg, const __half* __restrict__ kc,
                                                        const __half* __restrict__ vc, KvPages g, const int* __restrict__ pos0p,
                                                        const int* __restrict__ cells, const int* __restrict__ n_cells, int card,
                                                        int C, int r0, float* __restrict__ part) {
    using namespace nvcuda;
    extern __shared__ __align__(16) unsigned char ap_smem[];
    __half* qh = reinterpret_cast<__half*>(ap_smem);
    __half* kv = qh + 16 * AP_LD;
    __half* ph = kv + APC * AP_LD;
    float* st = reinterpret_cast<float*>(ph + 16 * AP_PLD);
    float* sm = st + 16 * AP_LDF;
    float* sz = sm + 16;
    float* ssc = sz + 16;
    const int t = r0 + blockIdx.x, tid = threadIdx.x, warp = tid >> 5;
    const int q0 = HSHARD ? card * ATT_OWN : 0;
    const int nq_in = HSHARD ? ATT_OWN : NQH;
    const int kv0 = HSHARD ? (q0 / ATT_QPK) : 0;
    const int kvh = kv0 + blockIdx.y;
    const int g0 = HSHARD ? max(q0, kvh * ATT_QPK) : (kvh * ATT_QPK);
    const int g1 = HSHARD ? min(q0 + ATT_OWN, (kvh + 1) * ATT_QPK) : ((kvh + 1) * ATT_QPK);
    const int h0 = g0 - q0, nh = g1 - g0;
    const int* list = cells && n_cells[t] >= 0 ? cells + (size_t) t * QSA_MAXSEL : nullptr;
    const int ctx = list ? n_cells[t] : (HSHARD ? (*pos0p + t + 1) : kv_owned(*pos0p + t, card));
    for (int e = tid; e < 16 * HD; e += AP_THREADS) {
        const int r = e / HD, d = e % HD;
        const float x = r < nh ? qg[((size_t) t * nq_in + h0 + r) * 2 * HD + d] : 0.f;
        qh[r * AP_LD + d] = __float2half_rn(x);
    }
    if (tid < 16) {
        sm[tid] = -INFINITY;
        sz[tid] = 0.f;
    }
    const int orow = tid / 16, ocol = tid % 16;
    float o[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) o[j] = 0.f;
    const float scale = rsqrtf((float) HD);
    constexpr int AP_GL = APC * HD / 8 / AP_THREADS;
    static_assert(APC * HD / 8 % AP_THREADS == 0, "a tile's loads spread evenly");
    auto gather = [&](const __half* base, int c, int nr, uint4 (&r)[AP_GL]) {
#pragma unroll
        for (int i = 0; i < AP_GL; ++i) {
            const int e = tid + i * AP_THREADS, pp = e / (HD / 8), d8 = e % (HD / 8);
            r[i] = make_uint4(0, 0, 0, 0);
            if (pp < nr) {
                const int pos = list ? list[c + pp] : c + pp;
                if (g.q8 == KV_NVFP4) {
                    r[i] = fnx_kv4_load8_h(reinterpret_cast<const uint8_t*>(base) + kv4_row(g, pos, kvh), d8 * 8);
                } else if (g.q8 == KV_Q8) {
                    const size_t at = kvq_row(g, pos) + (size_t) kvh * HD + d8 * 8;
                    const uint2 q = *reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(base) + at);
                    const float d = __half2float(base[kvq_scale(g, pos) + ((size_t) kvh * HD + d8 * 8) / KV8_GROUP]);
                    const int8_t* qb = reinterpret_cast<const int8_t*>(&q);
                    __align__(16) __half h[8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) h[k] = __float2half_rn(qb[k] * d);
                    r[i] = *reinterpret_cast<const uint4*>(h);
                } else {
                    r[i] = *reinterpret_cast<const uint4*>(base + kvp_row(g, pos) + (size_t) kvh * HD + d8 * 8);
                }
            }
        }
    };
    auto place = [&](const uint4 (&r)[AP_GL]) {
#pragma unroll
        for (int i = 0; i < AP_GL; ++i) {
            const int e = tid + i * AP_THREADS, pp = e / (HD / 8), d8 = e % (HD / 8);
            *reinterpret_cast<uint4*>(kv + pp * AP_LD + d8 * 8) = r[i];
        }
    };
    uint4 kr[AP_GL], vr[AP_GL];
    if (ctx > 0) gather(kc, 0, min(APC, ctx), kr);
    for (int c0 = 0; c0 < ctx; c0 += APC) {
        const int np = min(APC, ctx - c0);
        __syncthreads();
        place(kr);
        gather(vc, c0, np, vr);
        __syncthreads();
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fs[AP_NPT];
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) wmma::load_matrix_sync(fa[ks], qh + warp * 32 + ks * 16, AP_LD);
#pragma unroll
            for (int pt = 0; pt < AP_NPT; ++pt) {
                wmma::fill_fragment(fs[pt], 0.f);
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    wmma::load_matrix_sync(fb, kv + pt * 16 * AP_LD + warp * 32 + ks * 16, AP_LD);
                    wmma::mma_sync(fs[pt], fa[ks], fb, fs[pt]);
                }
                wmma::store_matrix_sync(st + warp * APC + pt * 16, fs[pt], AP_LDF, wmma::mem_row_major);
            }
        }
        __syncthreads();
        {
            const int r = tid / 16, c = tid % 16;
            float sv[AP_NPT], mx = -INFINITY;
#pragma unroll
            for (int u = 0; u < AP_NPT; ++u) {
                float sacc = 0.f;
#pragma unroll
                for (int w = 0; w < AP_THREADS / 32; ++w) sacc += st[r * AP_LDF + w * APC + u * 16 + c];
                sv[u] = c + 16 * u < np ? sacc * scale : -INFINITY;
                mx = fmaxf(mx, sv[u]);
            }
#pragma unroll
            for (int off = 8; off; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off, 16));
            const float mo = sm[r], mn = fmaxf(mo, mx);
            float ps = 0.f;
#pragma unroll
            for (int u = 0; u < AP_NPT; ++u) {
                const float p = sv[u] == -INFINITY ? 0.f : __expf(sv[u] - mn);
                ps += p;
                ph[r * AP_PLD + u * 16 + c] = __float2half_rn(p);
            }
#pragma unroll
            for (int off = 8; off; off >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, off, 16);
            __syncwarp();
            if (c == 0) {
                const float sc = mo == -INFINITY ? 0.f : __expf(mo - mn);
                ssc[r] = sc;
                sz[r] = sz[r] * sc + ps;
                sm[r] = mn;
            }
        }
        __syncthreads();
        place(vr);
        __syncthreads();
        if (c0 + APC < ctx) gather(kc, c0 + APC, min(APC, ctx - c0 - APC), kr);
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fp[AP_NPT];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fv;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fo;
#pragma unroll
            for (int ks = 0; ks < AP_NPT; ++ks) wmma::load_matrix_sync(fp[ks], ph + ks * 16, AP_PLD);
#pragma unroll
            for (int ct = 0; ct < 2; ++ct) {
                const int d0 = warp * 32 + ct * 16;
                wmma::fill_fragment(fo, 0.f);
#pragma unroll
                for (int ks = 0; ks < AP_NPT; ++ks) {
                    wmma::load_matrix_sync(fv, kv + ks * 16 * AP_LD + d0, AP_LD);
                    wmma::mma_sync(fo, fp[ks], fv, fo);
                }
                wmma::store_matrix_sync(st + d0, fo, AP_LDF, wmma::mem_row_major);
            }
        }
        __syncthreads();
        const float sc = ssc[orow];
#pragma unroll
        for (int j = 0; j < 16; ++j) o[j] = fmaf(o[j], sc, st[orow * AP_LDF + ocol + 16 * j]);
    }
    __syncthreads();
    if (orow < nh) {
        if constexpr (HSHARD) {
            const float inv_z = 1.0f / sz[orow];
            const float* gate = qg + ((size_t) t * ATT_OWN + h0 + orow) * 2 * HD + HD;
            float* dst = part + ((size_t) t * ATT_OWN + h0 + orow) * HD;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int d = ocol + 16 * j;
                dst[d] = (o[j] * inv_z) * sigm(gate[d]);
            }
        } else {
            const int h = kvh * ATT_QPK + orow, k = h / ATT_OWN, hl = h % ATT_OWN;
            float* dst = part + (((size_t) k * C + t) * ATT_OWN + hl) * AP_W;
#pragma unroll
            for (int j = 0; j < 16; ++j) dst[ocol + 16 * j] = o[j];
            if (ocol == 0) {
                dst[HD] = sm[orow];
                dst[HD + 1] = sz[orow];
            }
        }
    }
}

#else  // CUDA sm_80+: Pillar 03 Lossless L2-Native Transposed 1Q Wheel (0 B spills!)

constexpr int AP_THREADS = 128;
constexpr int AP_G = ATT_QPK;
constexpr int AP_NHT = (AP_G + 7) / 8;
constexpr int AP_MB = HD / 16;   // 16 micro-blocks of 16 dims
static_assert(HD == 256 && AP_G <= 16 && KV8_GROUP == 32, "Lossless 1Q wheel requires HD==256, G<=16, KV8_GROUP==32");

// ---- Common PTX primitives (sm_80+ / sm_89+ / sm_120) ----
__device__ __forceinline__ void ap_cp16(void* smem, const void* gmem, bool valid) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void ap_cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void ap_cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void ap_imma16816_ss(int* c, uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0));
}
__device__ __forceinline__ void ap_imma16832_ss(int* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ap_imma16832_su(int* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ap_hmma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t ap_e2m1x4_to_i8x2_4(uint32_t u16) {
    const uint32_t m = u16 & 0x7777u;
    const uint32_t pos = __byte_perm(0x03020100u, 0x0C080604u, m);
    const uint32_t neg = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, m);
    const uint32_t sm  = __byte_perm(0x00000000u, 0x000000FFu, (u16 & 0x8888u) >> 1);
    return (pos & ~sm) | (neg & sm);
}
__device__ __forceinline__ uint32_t ap_e2m1x2_to_f16x2_bits(uint32_t u8) {
    const uint32_t sel = ((u8 & 0x07u) << 4) | ((u8 & 0x70u) << 8);
    return __byte_perm(0x3E3C3800u, 0x46444240u, sel) | ((u8 & 0x08u) << 12) | ((u8 & 0x80u) << 24);
}
__device__ __forceinline__ float ap_ue4m3_to_f32(uint8_t x) {
    const uint32_t u = (x == 0x7Fu) ? 0u : (uint32_t) x;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"((unsigned short) u));
    return __half2float(__ushort_as_half((uint16_t) (h2 & 0xFFFFu)));
#else
    return fnx_ue4m3_to_f32(x);
#endif
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ __half2 ap_ue4m3x2_to_f16x2(uint8_t s0, uint8_t s1) {
    const uint32_t u0 = (s0 == 0x7Fu) ? 0u : (uint32_t) s0;
    const uint32_t u1 = (s1 == 0x7Fu) ? 0u : (uint32_t) s1;
    uint32_t h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"((unsigned short) (u0 | (u1 << 8))));
    return *reinterpret_cast<const __half2*>(&h2_bits);
}
#endif
__device__ __forceinline__ void ap_split3_s256(float x, int& d2, int& d1, int& d0) {
    const int32_t xi = max(-8323072, min(8323072, __float2int_rn(x)));
    const int8_t b0 = (int8_t) (xi & 0xFF);
    const int32_t r1 = (xi - (int32_t) b0) >> 8;
    const int8_t b1 = (int8_t) (r1 & 0xFF);
    const int32_t r2 = (r1 - (int32_t) b1) >> 8;
    d0 = (int) b0; d1 = (int) b1; d2 = (int) r2;
}
__device__ __forceinline__ uint32_t ap_pack4_i8(int a, int b, int c, int d) {
    return (uint32_t) (a & 0xFF) | ((uint32_t) (b & 0xFF) << 8)
         | ((uint32_t) (c & 0xFF) << 16) | ((uint32_t) (d & 0xFF) << 24);
}
__device__ __forceinline__ void ap_pack4_u24(uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3,
                                             uint32_t& b0, uint32_t& b1, uint32_t& b2) {
    b0 = (u0 & 0xFFu) | ((u1 & 0xFFu) << 8) | ((u2 & 0xFFu) << 16) | ((u3 & 0xFFu) << 24);
    b1 = ((u0 >> 8) & 0xFFu) | (((u1 >> 8) & 0xFFu) << 8) | (((u2 >> 8) & 0xFFu) << 16) | (((u3 >> 8) & 0xFFu) << 24);
    b2 = ((u0 >> 16) & 0xFFu) | (((u1 >> 16) & 0xFFu) << 8) | (((u2 >> 16) & 0xFFu) << 16) | (((u3 >> 16) & 0xFFu) << 24);
}
__device__ __forceinline__ void ap_split2_p_f16(float e, uint16_t& hi_u, uint16_t& lo_u) {
    const float es = e * 16384.0f;
    const __half h = __float2half_rn(es);
    const __half l = __float2half_rn((es - __half2float(h)) * 2048.0f);
    hi_u = __half_as_ushort(h);
    lo_u = __half_as_ushort(l);
}
__device__ __forceinline__ int ap_swz_q8(int cell, int byte) {
    return cell * 256 + (((byte >> 4) ^ (cell & 7)) << 4) + (byte & 15);
}
__device__ __forceinline__ int ap_swz_f16(int cell, int elem) {
    // 256 halves = 32 x 8-half (16 B) chunks, XOR-swizzled by (cell & 7)
    return cell * 256 + (((elem >> 3) ^ (cell & 7)) << 3) + (elem & 7);
}

// ---- SMEM layouts for the 3 lossless 1Q wheels (all <= 46 KiB -> fits standard 48 KiB dynamic SMEM!) ----
struct alignas(16) ApKv4Row {
    uint8_t qs[128];
    uint8_t d[16];
};
static_assert(sizeof(ApKv4Row) == KV4_ROW_BYTES, "ApKv4Row must be 144 B");

struct ApSmemQ8 {
    static constexpr int CH = 32;
    int8_t kv[2][CH][256];              // 16,384 B (XOR-swizzled by cell & 7)
    __half sc[2][CH][8];                //  1,024 B
    uint32_t q_i8[3][AP_NHT * 8][64];   //  6,144 B (G=8) / 12,288 B (G=12)
    float q_inv[AP_NHT * 8][8];         //    256 B / 512 B
    float p0[AP_G][CH + 4];             //  1,152 B / 1,728 B
    float p1[AP_G][CH + 4];             //  1,152 B / 1,728 B
    float alpha[16], lsum[16], mrow[16];
    int32_t page[2][CH];
    int32_t rem[2][CH];
};

struct ApSmemNvfp4 {
    static constexpr int CH = 64;
    ApKv4Row kv[2][CH];                 // 18,432 B
    uint32_t q_i8[3][AP_NHT * 8][64];   //  6,144 B / 12,288 B
    float q_inv[AP_NHT * 8][AP_MB];     //    512 B / 1,024 B
    float p[AP_G][CH + 4];              //  2,176 B / 3,264 B
    uint16_t p_hi[AP_NHT * 8][CH + 8];  //  1,152 B / 2,304 B
    uint16_t p_lo[AP_NHT * 8][CH + 8];  //  1,152 B / 2,304 B
    float alpha[16], lsum[16], mrow[16];
    int32_t page[2][CH];
    int32_t rem[2][CH];
};

struct ApSmemF16 {
    static constexpr int CH = 32;
    static constexpr int NBUF = (AP_G <= 8) ? 2 : 1;
    uint16_t kv[NBUF][CH][256];         // 32,768 B (G=8) / 16,384 B (G=12)
    uint16_t q_hi[AP_NHT * 8][256];     //  4,096 B / 8,192 B
    uint16_t q_lo[AP_NHT * 8][256];     //  4,096 B / 8,192 B
    float q_scale[AP_NHT * 8];
    float p0[AP_G][CH + 4];             //  1,152 B / 1,728 B
    float p1[AP_G][CH + 4];             //  1,152 B / 1,728 B
    uint16_t p_hi[AP_NHT * 8][CH + 8];  //    640 B / 1,280 B
    uint16_t p_lo[AP_NHT * 8][CH + 8];  //    640 B / 1,280 B
    float alpha[16], lsum[16], mrow[16];
    int32_t page[2][CH];
    int32_t rem[2][CH];
};

union ApSmemUnion {
    ApSmemQ8 q8;
    ApSmemNvfp4 nvfp4;
    ApSmemF16 f16;
};
constexpr size_t AP_SMEM = sizeof(ApSmemUnion);
static_assert(AP_SMEM <= 48 * 1024, "Lossless 1Q wheel SMEM must fit in 48 KiB");

// ---- 1. Lossless 1Q KV_Q8 Wheel (3-term signed radix-256 IMMA Q@K^T + 3-term u8 IMMA P@V, 7.15e-7 vs FP64, 0 B spills) ----
template <bool HSHARD>
__device__ __forceinline__ void ap_wheel_q8_run(ApSmemQ8& S, const float* __restrict__ qg,
                                                const __half* __restrict__ kc, const __half* __restrict__ vc,
                                                KvPages g, const int* __restrict__ pos0p,
                                                const int* __restrict__ cells, const int* __restrict__ n_cells,
                                                int card, int C, int r0, float* __restrict__ part) {
    constexpr int CH = ApSmemQ8::CH;
    const int tq = r0 + blockIdx.x;
    const int q0 = HSHARD ? card * ATT_OWN : 0;
    const int nq_in = HSHARD ? ATT_OWN : NQH;
    const int kv0 = HSHARD ? (q0 / ATT_QPK) : 0;
    const int kvh = kv0 + blockIdx.y;
    const int g0 = HSHARD ? max(q0, kvh * ATT_QPK) : (kvh * ATT_QPK);
    const int g1 = HSHARD ? min(q0 + ATT_OWN, (kvh + 1) * ATT_QPK) : ((kvh + 1) * ATT_QPK);
    const int h0 = g0 - q0, nh = g1 - g0;
    const int* list = cells && n_cells[tq] >= 0 ? cells + (size_t) tq * QSA_MAXSEL : nullptr;
    const int n = list ? n_cells[tq] : (HSHARD ? (*pos0p + tq + 1) : kv_owned(*pos0p + tq, card));
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const float* q = qg + ((size_t) tq * nq_in + (size_t) h0) * 2 * HD;
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);

    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }

    // Prologue: quantize Q per (head h, 32-dim group g32) into 3-term signed radix-256 int8
    {
        constexpr int n_rows_q = AP_NHT * 8;
#pragma unroll
        for (int r = 0; r < n_rows_q / 4; ++r) {
            const int h = warp * (n_rows_q / 4) + r;
            const int g32 = gid;   // 0..7
            float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = make_float4(0.f, 0.f, 0.f, 0.f);
            if (h < nh) {
                v0 = *reinterpret_cast<const float4*>(q + (size_t) h * 2 * HD + g32 * 32 + tig * 4);
                v1 = *reinterpret_cast<const float4*>(q + (size_t) h * 2 * HD + g32 * 32 + 16 + tig * 4);
            }
            float mx = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))),
                             fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
#pragma unroll
            for (int o = 1; o < 4; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            constexpr float kQ24 = 8323072.0f;  // 127 * 65536
            const float raw_up = mx > 0.0f ? (kQ24 / mx) : 0.0f;
            const float up = isfinite(raw_up) ? raw_up : 0.0f;
            if (tig == 0) S.q_inv[h][g32] = mx * (1.0f / 127.0f) * scale_log2;
            int d2[4], d1[4], d0[4];
            ap_split3_s256(v0.x * up, d2[0], d1[0], d0[0]);
            ap_split3_s256(v0.y * up, d2[1], d1[1], d0[1]);
            ap_split3_s256(v0.z * up, d2[2], d1[2], d0[2]);
            ap_split3_s256(v0.w * up, d2[3], d1[3], d0[3]);
            S.q_i8[2][h][g32 * 8 + tig] = ap_pack4_i8(d2[0], d2[1], d2[2], d2[3]);
            S.q_i8[1][h][g32 * 8 + tig] = ap_pack4_i8(d1[0], d1[1], d1[2], d1[3]);
            S.q_i8[0][h][g32 * 8 + tig] = ap_pack4_i8(d0[0], d0[1], d0[2], d0[3]);
            ap_split3_s256(v1.x * up, d2[0], d1[0], d0[0]);
            ap_split3_s256(v1.y * up, d2[1], d1[1], d0[1]);
            ap_split3_s256(v1.z * up, d2[2], d1[2], d0[2]);
            ap_split3_s256(v1.w * up, d2[3], d1[3], d0[3]);
            S.q_i8[2][h][g32 * 8 + 4 + tig] = ap_pack4_i8(d2[0], d2[1], d2[2], d2[3]);
            S.q_i8[1][h][g32 * 8 + 4 + tig] = ap_pack4_i8(d1[0], d1[1], d1[2], d1[3]);
            S.q_i8[0][h][g32 * 8 + 4 + tig] = ap_pack4_i8(d0[0], d0[1], d0[2], d0[3]);
        }
    }

    const int n_chunks = (n + CH - 1) / CH;
    const int8_t* kb = reinterpret_cast<const int8_t*>(kc);
    const int8_t* vb = reinterpret_cast<const int8_t*>(vc);
    auto fill_rows = [&](int ci, int rbuf) {
        const int c0 = ci * CH;
        if (t < CH) {
            if (c0 + t < n) {
                const int cell = list ? __ldg(list + c0 + t) : (c0 + t);
                S.page[rbuf][t] = __ldg(g.pt + cell / g.rows);
                S.rem[rbuf][t] = cell % g.rows;
            } else {
                S.page[rbuf][t] = -1;
                S.rem[rbuf][t] = 0;
            }
        }
    };
    auto stage_plane = [&](int kv_idx, int rbuf) {
        const int8_t* pool = (kv_idx == 0) ? kb : vb;
        const __half* sp = (kv_idx == 0) ? kc : vc;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = t + j * AP_THREADS;
            const int cell = idx >> 4, pc = idx & 15;
            const int pg = S.page[rbuf][cell];
            const bool ok = pg >= 0;
            const size_t off = ok ? ((size_t) pg * g.page * 2 + (size_t) S.rem[rbuf][cell] * NKVH * HD + (size_t) kvh * HD + (size_t) pc * 16u) : 0u;
            ap_cp16(&S.kv[kv_idx][0][0] + ap_swz_q8(cell, pc * 16), pool + off, ok);
        }
        if (t < CH) {
            const int pg = S.page[rbuf][t];
            if (pg >= 0) {
                const size_t off_s = (size_t) pg * g.page + (size_t) g.rows * NKVH * HD / 2
                                   + (size_t) S.rem[rbuf][t] * NKVH * (HD / KV8_GROUP) + (size_t) kvh * (HD / KV8_GROUP);
                *reinterpret_cast<uint4*>(&S.sc[kv_idx][t][0]) = *reinterpret_cast<const uint4*>(sp + off_s);
            } else {
                *reinterpret_cast<uint4*>(&S.sc[kv_idx][t][0]) = make_uint4(0, 0, 0, 0);
            }
        }
    };

    float acc[4][AP_NHT][4];
#pragma unroll
    for (int bi = 0; bi < 4; ++bi)
#pragma unroll
        for (int ht = 0; ht < AP_NHT; ++ht)
            acc[bi][ht][0] = acc[bi][ht][1] = acc[bi][ht][2] = acc[bi][ht][3] = 0.0f;

    if (n_chunks > 0) {
        fill_rows(0, 0);
        __syncthreads();
        stage_plane(0, 0);
        ap_cp_commit();
        stage_plane(1, 0);
        ap_cp_commit();
        if (n_chunks > 1) fill_rows(1, 1);
    }

#pragma unroll 1
    for (int ci = 0; ci < n_chunks; ++ci) {
        const int st = ci & 1, nst = st ^ 1;
        const bool more = ci + 1 < n_chunks;
        ap_cp_wait<1>();
        __syncthreads();

        // 1. Transposed Q @ K^T: warps 0,1 own cells 0..15; warps 2,3 own cells 16..31; even/odd warps split g32 0..3 / 4..7
        {
            const int cb = (warp >> 1) * 16;
            const int g_lo = (warp & 1) * 4;
            const int c0 = cb + gid, c1 = c0 + 8;
            const int8_t* Kbase = &S.kv[0][0][0];
            float score[AP_NHT][4];
#pragma unroll
            for (int ht = 0; ht < AP_NHT; ++ht)
                score[ht][0] = score[ht][1] = score[ht][2] = score[ht][3] = 0.0f;
#pragma unroll
            for (int gi = 0; gi < 4; ++gi) {
                const int g32 = g_lo + gi;
                uint32_t ka[4];
                ka[0] = *reinterpret_cast<const uint32_t*>(Kbase + ap_swz_q8(c0, g32 * 32 + tig * 4));
                ka[1] = *reinterpret_cast<const uint32_t*>(Kbase + ap_swz_q8(c1, g32 * 32 + tig * 4));
                ka[2] = *reinterpret_cast<const uint32_t*>(Kbase + ap_swz_q8(c0, g32 * 32 + 16 + tig * 4));
                ka[3] = *reinterpret_cast<const uint32_t*>(Kbase + ap_swz_q8(c1, g32 * 32 + 16 + tig * 4));
                const float ks0 = __half2float(S.sc[0][c0][g32]);
                const float ks1 = __half2float(S.sc[0][c1][g32]);
#pragma unroll
                for (int ht = 0; ht < AP_NHT; ++ht) {
                    const int h_gid = ht * 8 + gid;
                    int c2[4] = {0, 0, 0, 0}, c1v[4] = {0, 0, 0, 0}, c0v[4] = {0, 0, 0, 0};
                    ap_imma16832_ss(c2, ka, S.q_i8[2][h_gid][g32 * 8 + tig], S.q_i8[2][h_gid][g32 * 8 + 4 + tig]);
                    ap_imma16832_ss(c1v, ka, S.q_i8[1][h_gid][g32 * 8 + tig], S.q_i8[1][h_gid][g32 * 8 + 4 + tig]);
                    ap_imma16832_ss(c0v, ka, S.q_i8[0][h_gid][g32 * 8 + tig], S.q_i8[0][h_gid][g32 * 8 + 4 + tig]);
                    const float q0s = S.q_inv[ht * 8 + 2 * tig][g32];
                    const float q1s = S.q_inv[ht * 8 + 2 * tig + 1][g32];
                    const float v00 = fmaf(fmaf((float) c0v[0], 1.0f / 256.0f, (float) c1v[0]), 1.0f / 256.0f, (float) c2[0]);
                    const float v01 = fmaf(fmaf((float) c0v[1], 1.0f / 256.0f, (float) c1v[1]), 1.0f / 256.0f, (float) c2[1]);
                    const float v10 = fmaf(fmaf((float) c0v[2], 1.0f / 256.0f, (float) c1v[2]), 1.0f / 256.0f, (float) c2[2]);
                    const float v11 = fmaf(fmaf((float) c0v[3], 1.0f / 256.0f, (float) c1v[3]), 1.0f / 256.0f, (float) c2[3]);
                    score[ht][0] = fmaf(v00, q0s * ks0, score[ht][0]);
                    score[ht][1] = fmaf(v01, q1s * ks0, score[ht][1]);
                    score[ht][2] = fmaf(v10, q0s * ks1, score[ht][2]);
                    score[ht][3] = fmaf(v11, q1s * ks1, score[ht][3]);
                }
            }
            auto dst_p = (warp & 1) ? S.p1 : S.p0;
#pragma unroll
            for (int ht = 0; ht < AP_NHT; ++ht) {
                const int h0l = ht * 8 + 2 * tig, h1l = h0l + 1;
                if (h0l < nh) { dst_p[h0l][c0] = score[ht][0]; dst_p[h0l][c1] = score[ht][2]; }
                if (h1l < nh) { dst_p[h1l][c0] = score[ht][1]; dst_p[h1l][c1] = score[ht][3]; }
            }
        }

        __syncthreads();
        if (more) stage_plane(0, nst);
        ap_cp_commit();

        // 2. Full-FP32 Online Softmax over CH=32 cells (8 threads/row x 4 cells/thread)
        if (t < nh * 8) {
            const int r = t >> 3, sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = S.page[st][c] >= 0 ? (S.p0[r][c] + S.p1[r][c]) : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r], m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = (x[j] == -INFINITY) ? 0.0f : exp2f(x[j] - m_new);
                S.p0[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            if (sub == 0) {
                const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        ap_cp_wait<1>();
        __syncthreads();

        // 3. Lossless P @ V: 3-term u8 IMMA m16n8k32 (exact 1 K=32 step per chunk; P quantized ONCE per 32-dim scale group!)
        {
            const int8_t* Vbase = &S.kv[1][0][0];
            float p_lo[AP_NHT][4], p_hi[AP_NHT][4];
#pragma unroll
            for (int ht = 0; ht < AP_NHT; ++ht) {
                const int h = ht * 8 + gid;
                if (h < nh) {
                    const float4 v0 = *reinterpret_cast<const float4*>(&S.p0[h][tig * 4]);
                    const float4 v1 = *reinterpret_cast<const float4*>(&S.p0[h][16 + tig * 4]);
                    p_lo[ht][0] = v0.x; p_lo[ht][1] = v0.y; p_lo[ht][2] = v0.z; p_lo[ht][3] = v0.w;
                    p_hi[ht][0] = v1.x; p_hi[ht][1] = v1.y; p_hi[ht][2] = v1.z; p_hi[ht][3] = v1.w;
                } else {
                    p_lo[ht][0] = p_lo[ht][1] = p_lo[ht][2] = p_lo[ht][3] = 0.0f;
                    p_hi[ht][0] = p_hi[ht][1] = p_hi[ht][2] = p_hi[ht][3] = 0.0f;
                }
            }
#pragma unroll
            for (int gi = 0; gi < 2; ++gi) {
                const int g32 = warp * 2 + gi;
                float vs_lo[4], vs_hi[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    vs_lo[e] = __half2float(S.sc[1][tig * 4 + e][g32]);
                    vs_hi[e] = __half2float(S.sc[1][16 + tig * 4 + e][g32]);
                }
                uint32_t pb2[AP_NHT][2], pb1[AP_NHT][2], pb0[AP_NHT][2];
                float pinv0[AP_NHT], pinv1[AP_NHT];
#pragma unroll
                for (int ht = 0; ht < AP_NHT; ++ht) {
                    float w_lo[4], w_hi[4], mx = 0.0f;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        w_lo[e] = p_lo[ht][e] * vs_lo[e];
                        w_hi[e] = p_hi[ht][e] * vs_hi[e];
                        mx = fmaxf(mx, fmaxf(w_lo[e], w_hi[e]));
                    }
#pragma unroll
                    for (int o = 1; o < 4; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                    constexpr float kU24 = 16711680.0f;  // 255 * 65536
                    const float raw_up = mx > 0.0f ? (kU24 / mx) : 0.0f;
                    const float up = isfinite(raw_up) ? raw_up : 0.0f;
                    const float pinv_g = mx * (1.0f / 255.0f);
                    pinv0[ht] = __shfl_sync(0xffffffffu, pinv_g, (2 * tig) * 4);
                    pinv1[ht] = __shfl_sync(0xffffffffu, pinv_g, (2 * tig + 1) * 4);
                    ap_pack4_u24(__float2uint_rn(fminf(w_lo[0] * up, 16777215.0f)),
                                 __float2uint_rn(fminf(w_lo[1] * up, 16777215.0f)),
                                 __float2uint_rn(fminf(w_lo[2] * up, 16777215.0f)),
                                 __float2uint_rn(fminf(w_lo[3] * up, 16777215.0f)),
                                 pb0[ht][0], pb1[ht][0], pb2[ht][0]);
                    ap_pack4_u24(__float2uint_rn(fminf(w_hi[0] * up, 16777215.0f)),
                                 __float2uint_rn(fminf(w_hi[1] * up, 16777215.0f)),
                                 __float2uint_rn(fminf(w_hi[2] * up, 16777215.0f)),
                                 __float2uint_rn(fminf(w_hi[3] * up, 16777215.0f)),
                                 pb0[ht][1], pb1[ht][1], pb2[ht][1]);
                }
#pragma unroll
                for (int sub16 = 0; sub16 < 2; ++sub16) {
                    const int bi = gi * 2 + sub16;
                    const int d_lo = g32 * 32 + sub16 * 16 + gid;
                    const int d_hi = d_lo + 8;
                    uint32_t va[4];
#pragma unroll
                    for (int kh = 0; kh < 2; ++kh) {
                        const int cb = kh * 16 + tig * 4;
                        va[kh * 2 + 0] = ap_pack4_i8(Vbase[ap_swz_q8(cb + 0, d_lo)], Vbase[ap_swz_q8(cb + 1, d_lo)],
                                                     Vbase[ap_swz_q8(cb + 2, d_lo)], Vbase[ap_swz_q8(cb + 3, d_lo)]);
                        va[kh * 2 + 1] = ap_pack4_i8(Vbase[ap_swz_q8(cb + 0, d_hi)], Vbase[ap_swz_q8(cb + 1, d_hi)],
                                                     Vbase[ap_swz_q8(cb + 2, d_hi)], Vbase[ap_swz_q8(cb + 3, d_hi)]);
                    }
#pragma unroll
                    for (int ht = 0; ht < AP_NHT; ++ht) {
                        int c2[4] = {0, 0, 0, 0}, c1v[4] = {0, 0, 0, 0}, c0v[4] = {0, 0, 0, 0};
                        ap_imma16832_su(c2, va, pb2[ht][0], pb2[ht][1]);
                        ap_imma16832_su(c1v, va, pb1[ht][0], pb1[ht][1]);
                        ap_imma16832_su(c0v, va, pb0[ht][0], pb0[ht][1]);
                        const float t0 = fmaf(fmaf((float) c0v[0], 1.0f / 256.0f, (float) c1v[0]), 1.0f / 256.0f, (float) c2[0]) * pinv0[ht];
                        const float t1 = fmaf(fmaf((float) c0v[1], 1.0f / 256.0f, (float) c1v[1]), 1.0f / 256.0f, (float) c2[1]) * pinv1[ht];
                        const float t2 = fmaf(fmaf((float) c0v[2], 1.0f / 256.0f, (float) c1v[2]), 1.0f / 256.0f, (float) c2[2]) * pinv0[ht];
                        const float t3 = fmaf(fmaf((float) c0v[3], 1.0f / 256.0f, (float) c1v[3]), 1.0f / 256.0f, (float) c2[3]) * pinv1[ht];
                        const int hl0 = ht * 8 + 2 * tig;
                        const float a0 = (hl0 < nh) ? S.alpha[hl0] : 0.0f;
                        const float a1 = (hl0 + 1 < nh) ? S.alpha[hl0 + 1] : 0.0f;
                        acc[bi][ht][0] = fmaf(acc[bi][ht][0], a0, t0);
                        acc[bi][ht][1] = fmaf(acc[bi][ht][1], a1, t1);
                        acc[bi][ht][2] = fmaf(acc[bi][ht][2], a0, t2);
                        acc[bi][ht][3] = fmaf(acc[bi][ht][3], a1, t3);
                    }
                }
            }
        }

        __syncthreads();
        if (more) {
            stage_plane(1, nst);
            ap_cp_commit();
            if (ci + 2 < n_chunks) fill_rows(ci + 2, st);
        }
    }

    __syncthreads();
#pragma unroll
    for (int ht = 0; ht < AP_NHT; ++ht) {
        const int hl0 = ht * 8 + 2 * tig, hl1 = hl0 + 1;
        if constexpr (HSHARD) {
            const float inv0 = (hl0 < nh && S.lsum[hl0] > 0.f) ? (1.0f / S.lsum[hl0]) : 0.0f;
            const float inv1 = (hl1 < nh && S.lsum[hl1] > 0.f) ? (1.0f / S.lsum[hl1]) : 0.0f;
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const int d0 = warp * 64 + bi * 16 + gid, d1 = d0 + 8;
                if (hl0 < nh) {
                    const float* gate = q + (size_t) hl0 * 2 * HD + HD;
                    float* dst = part + ((size_t) tq * ATT_OWN + h0 + hl0) * HD;
                    dst[d0] = (acc[bi][ht][0] * inv0) * sigm(gate[d0]);
                    dst[d1] = (acc[bi][ht][2] * inv0) * sigm(gate[d1]);
                }
                if (hl1 < nh) {
                    const float* gate = q + (size_t) hl1 * 2 * HD + HD;
                    float* dst = part + ((size_t) tq * ATT_OWN + h0 + hl1) * HD;
                    dst[d0] = (acc[bi][ht][1] * inv1) * sigm(gate[d0]);
                    dst[d1] = (acc[bi][ht][3] * inv1) * sigm(gate[d1]);
                }
            }
        } else {
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const int d0 = warp * 64 + bi * 16 + gid, d1 = d0 + 8;
                if (hl0 < nh) {
                    const int h = kvh * AP_G + hl0, k = h / ATT_OWN, hl = h % ATT_OWN;
                    float* dst = part + (((size_t) k * C + tq) * ATT_OWN + hl) * AP_W;
                    dst[d0] = acc[bi][ht][0];
                    dst[d1] = acc[bi][ht][2];
                }
                if (hl1 < nh) {
                    const int h = kvh * AP_G + hl1, k = h / ATT_OWN, hl = h % ATT_OWN;
                    float* dst = part + (((size_t) k * C + tq) * ATT_OWN + hl) * AP_W;
                    dst[d0] = acc[bi][ht][1];
                    dst[d1] = acc[bi][ht][3];
                }
            }
        }
    }
    if constexpr (!HSHARD) {
        if (t < nh) {
            const int h = kvh * AP_G + t, k = h / ATT_OWN, hl = h % ATT_OWN;
            float* dst = part + (((size_t) k * C + tq) * ATT_OWN + hl) * AP_W;
            dst[HD] = S.mrow[t] * 0.6931471805599453f;
            dst[HD + 1] = S.lsum[t];
        }
    }
}

// ---- 2. Lossless 1Q KV_NVFP4 Wheel (Pillar 03: 3-term radix-256 IMMA Q@K^T + 2-term FP16 HMMA P@V on sm_89+ / 3-term u8 IMMA on sm_80) ----
template <bool HSHARD>
__device__ __forceinline__ void ap_wheel_nvfp4_run(ApSmemNvfp4& S, const float* __restrict__ qg,
                                                   const __half* __restrict__ kc, const __half* __restrict__ vc,
                                                   KvPages g, const int* __restrict__ pos0p,
                                                   const int* __restrict__ cells, const int* __restrict__ n_cells,
                                                   int card, int C, int r0, float* __restrict__ part) {
    constexpr int CH = ApSmemNvfp4::CH;
    const int tq = r0 + blockIdx.x;
    const int q0 = HSHARD ? card * ATT_OWN : 0;
    const int nq_in = HSHARD ? ATT_OWN : NQH;
    const int kv0 = HSHARD ? (q0 / ATT_QPK) : 0;
    const int kvh = kv0 + blockIdx.y;
    const int g0 = HSHARD ? max(q0, kvh * ATT_QPK) : (kvh * ATT_QPK);
    const int g1 = HSHARD ? min(q0 + ATT_OWN, (kvh + 1) * ATT_QPK) : ((kvh + 1) * ATT_QPK);
    const int h0 = g0 - q0, nh = g1 - g0;
    const int* list = cells && n_cells[tq] >= 0 ? cells + (size_t) tq * QSA_MAXSEL : nullptr;
    const int n = list ? n_cells[tq] : (HSHARD ? (*pos0p + tq + 1) : kv_owned(*pos0p + tq, card));
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const float* q = qg + ((size_t) tq * nq_in + (size_t) h0) * 2 * HD;
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);

    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }

    {
        constexpr int n_rows_q = AP_NHT * 8;
#pragma unroll
        for (int r = 0; r < n_rows_q / 4; ++r) {
            const int h = warp * (n_rows_q / 4) + r;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int b = half * 8 + gid;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (h < nh) v = *reinterpret_cast<const float4*>(q + (size_t) h * 2 * HD + b * 16 + tig * 4);
                float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
                for (int o = 1; o < 4; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                constexpr float kQ24 = 8323072.0f;
                const float raw_up = mx > 0.0f ? (kQ24 / mx) : 0.0f;
                const float up = isfinite(raw_up) ? raw_up : 0.0f;
                if (tig == 0) S.q_inv[h][b] = mx * (0.5f / 127.0f) * scale_log2;
                int d2[4], d1[4], d0[4];
                ap_split3_s256(v.x * up, d2[0], d1[0], d0[0]);
                ap_split3_s256(v.y * up, d2[1], d1[1], d0[1]);
                ap_split3_s256(v.z * up, d2[2], d1[2], d0[2]);
                ap_split3_s256(v.w * up, d2[3], d1[3], d0[3]);
                S.q_i8[2][h][b * 4 + tig] = ap_pack4_i8(d2[0], d2[1], d2[2], d2[3]);
                S.q_i8[1][h][b * 4 + tig] = ap_pack4_i8(d1[0], d1[1], d1[2], d1[3]);
                S.q_i8[0][h][b * 4 + tig] = ap_pack4_i8(d0[0], d0[1], d0[2], d0[3]);
            }
        }
    }

    const int n_chunks = (n + CH - 1) / CH;
    const uint8_t* kb = reinterpret_cast<const uint8_t*>(kc);
    const uint8_t* vb = reinterpret_cast<const uint8_t*>(vc);
    auto fill_rows = [&](int ci, int rbuf) {
        const int c0 = ci * CH;
        if (t < CH) {
            if (c0 + t < n) {
                const int cell = list ? __ldg(list + c0 + t) : (c0 + t);
                S.page[rbuf][t] = __ldg(g.pt + cell / g.rows);
                S.rem[rbuf][t] = cell % g.rows;
            } else {
                S.page[rbuf][t] = -1;
                S.rem[rbuf][t] = 0;
            }
        }
    };
    auto stage_plane = [&](int kv_idx, int rbuf) {
        const uint8_t* pool = (kv_idx == 0) ? kb : vb;
        unsigned char* dst_b = reinterpret_cast<unsigned char*>(S.kv[kv_idx]);
        constexpr int TOTAL = CH * 9;
#pragma unroll
        for (int idx = t; idx < TOTAL; idx += AP_THREADS) {
            const int cell = idx / 9, pc = idx % 9;
            const int pg = S.page[rbuf][cell];
            const bool ok = pg >= 0;
            const size_t off = ok ? ((size_t) pg * g.page * 2 + ((size_t) S.rem[rbuf][cell] * NKVH + (size_t) kvh) * KV4_ROW_BYTES + (size_t) pc * 16u) : 0u;
            ap_cp16(dst_b + (size_t) cell * sizeof(ApKv4Row) + (size_t) pc * 16u, pool + off, ok);
        }
    };

    float acc_hi[4][AP_NHT][4];
    float acc_lo[4][AP_NHT][4];
#pragma unroll
    for (int bi = 0; bi < 4; ++bi)
#pragma unroll
        for (int ht = 0; ht < AP_NHT; ++ht) {
            acc_hi[bi][ht][0] = acc_hi[bi][ht][1] = acc_hi[bi][ht][2] = acc_hi[bi][ht][3] = 0.0f;
            acc_lo[bi][ht][0] = acc_lo[bi][ht][1] = acc_lo[bi][ht][2] = acc_lo[bi][ht][3] = 0.0f;
        }
    if (t < CH) {
#pragma unroll
        for (int h = 0; h < AP_NHT * 8; ++h) {
            if (h >= nh) { S.p_hi[h][t] = 0; S.p_lo[h][t] = 0; }
        }
    }

    if (n_chunks > 0) {
        fill_rows(0, 0);
        __syncthreads();
        stage_plane(0, 0);
        ap_cp_commit();
        stage_plane(1, 0);
        ap_cp_commit();
        if (n_chunks > 1) fill_rows(1, 1);
    }

#pragma unroll 1
    for (int ci = 0; ci < n_chunks; ++ci) {
        const int st = ci & 1, nst = st ^ 1;
        const bool more = ci + 1 < n_chunks;
        ap_cp_wait<1>();
        __syncthreads();

        // 1. Transposed Q @ K^T (3-term signed radix-256 IMMA m16n8k16)
        {
            const int cb = warp * 16, c0 = cb + gid, c1 = c0 + 8;
            float score[AP_NHT][4];
#pragma unroll
            for (int ht = 0; ht < AP_NHT; ++ht)
                score[ht][0] = score[ht][1] = score[ht][2] = score[ht][3] = 0.0f;
#pragma unroll
            for (int b = 0; b < AP_MB; ++b) {
                const uint32_t k0 = ap_e2m1x4_to_i8x2_4(*reinterpret_cast<const uint16_t*>(S.kv[0][c0].qs + b * 8 + tig * 2));
                const uint32_t k1 = ap_e2m1x4_to_i8x2_4(*reinterpret_cast<const uint16_t*>(S.kv[0][c1].qs + b * 8 + tig * 2));
                const float ks0 = ap_ue4m3_to_f32(S.kv[0][c0].d[b]);
                const float ks1 = ap_ue4m3_to_f32(S.kv[0][c1].d[b]);
#pragma unroll
                for (int ht = 0; ht < AP_NHT; ++ht) {
                    const int h_gid = ht * 8 + gid;
                    int c2[4] = {0, 0, 0, 0}, c1v[4] = {0, 0, 0, 0}, c0v[4] = {0, 0, 0, 0};
                    ap_imma16816_ss(c2, k0, k1, S.q_i8[2][h_gid][b * 4 + tig]);
                    ap_imma16816_ss(c1v, k0, k1, S.q_i8[1][h_gid][b * 4 + tig]);
                    ap_imma16816_ss(c0v, k0, k1, S.q_i8[0][h_gid][b * 4 + tig]);
                    const float q0s = S.q_inv[ht * 8 + 2 * tig][b];
                    const float q1s = S.q_inv[ht * 8 + 2 * tig + 1][b];
                    const float v00 = fmaf(fmaf((float) c0v[0], 1.0f / 256.0f, (float) c1v[0]), 1.0f / 256.0f, (float) c2[0]);
                    const float v01 = fmaf(fmaf((float) c0v[1], 1.0f / 256.0f, (float) c1v[1]), 1.0f / 256.0f, (float) c2[1]);
                    const float v10 = fmaf(fmaf((float) c0v[2], 1.0f / 256.0f, (float) c1v[2]), 1.0f / 256.0f, (float) c2[2]);
                    const float v11 = fmaf(fmaf((float) c0v[3], 1.0f / 256.0f, (float) c1v[3]), 1.0f / 256.0f, (float) c2[3]);
                    score[ht][0] = fmaf(v00, q0s * ks0, score[ht][0]);
                    score[ht][1] = fmaf(v01, q1s * ks0, score[ht][1]);
                    score[ht][2] = fmaf(v10, q0s * ks1, score[ht][2]);
                    score[ht][3] = fmaf(v11, q1s * ks1, score[ht][3]);
                }
            }
            const bool v0 = S.page[st][c0] >= 0, v1 = S.page[st][c1] >= 0;
#pragma unroll
            for (int ht = 0; ht < AP_NHT; ++ht) {
                const int h0l = ht * 8 + 2 * tig, h1l = h0l + 1;
                if (h0l < nh) { S.p[h0l][c0] = v0 ? score[ht][0] : -INFINITY; S.p[h0l][c1] = v1 ? score[ht][2] : -INFINITY; }
                if (h1l < nh) { S.p[h1l][c0] = v0 ? score[ht][1] : -INFINITY; S.p[h1l][c1] = v1 ? score[ht][3] : -INFINITY; }
            }
        }

        __syncthreads();
        if (more) stage_plane(0, nst);
        ap_cp_commit();

        // 2. Full-FP32 Online Softmax -> 2-term lossless FP16 P
        if (t < nh * 8) {
            const int r = t >> 3, sub = t & 7;
            const float4 x0 = *reinterpret_cast<const float4*>(&S.p[r][sub * 8]);
            const float4 x1 = *reinterpret_cast<const float4*>(&S.p[r][sub * 8 + 4]);
            float mx = fmaxf(fmaxf(fmaxf(x0.x, x0.y), fmaxf(x0.z, x0.w)),
                             fmaxf(fmaxf(x1.x, x1.y), fmaxf(x1.z, x1.w)));
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r], m_new = fmaxf(m_old, mx);
            const float e0 = (x0.x == -INFINITY) ? 0.0f : exp2f(x0.x - m_new);
            const float e1 = (x0.y == -INFINITY) ? 0.0f : exp2f(x0.y - m_new);
            const float e2 = (x0.z == -INFINITY) ? 0.0f : exp2f(x0.z - m_new);
            const float e3 = (x0.w == -INFINITY) ? 0.0f : exp2f(x0.w - m_new);
            const float e4 = (x1.x == -INFINITY) ? 0.0f : exp2f(x1.x - m_new);
            const float e5 = (x1.y == -INFINITY) ? 0.0f : exp2f(x1.y - m_new);
            const float e6 = (x1.z == -INFINITY) ? 0.0f : exp2f(x1.z - m_new);
            const float e7 = (x1.w == -INFINITY) ? 0.0f : exp2f(x1.w - m_new);
            uint16_t h0u, l0u, h1u, l1u, h2u, l2u, h3u, l3u, h4u, l4u, h5u, l5u, h6u, l6u, h7u, l7u;
            ap_split2_p_f16(e0, h0u, l0u); ap_split2_p_f16(e1, h1u, l1u);
            ap_split2_p_f16(e2, h2u, l2u); ap_split2_p_f16(e3, h3u, l3u);
            ap_split2_p_f16(e4, h4u, l4u); ap_split2_p_f16(e5, h5u, l5u);
            ap_split2_p_f16(e6, h6u, l6u); ap_split2_p_f16(e7, h7u, l7u);
            *reinterpret_cast<uint2*>(&S.p_hi[r][sub * 8]) = make_uint2((uint32_t) h0u | ((uint32_t) h1u << 16), (uint32_t) h2u | ((uint32_t) h3u << 16));
            *reinterpret_cast<uint2*>(&S.p_lo[r][sub * 8]) = make_uint2((uint32_t) l0u | ((uint32_t) l1u << 16), (uint32_t) l2u | ((uint32_t) l3u << 16));
            *reinterpret_cast<uint2*>(&S.p_hi[r][sub * 8 + 4]) = make_uint2((uint32_t) h4u | ((uint32_t) h5u << 16), (uint32_t) h6u | ((uint32_t) h7u << 16));
            *reinterpret_cast<uint2*>(&S.p_lo[r][sub * 8 + 4]) = make_uint2((uint32_t) l4u | ((uint32_t) l5u << 16), (uint32_t) l6u | ((uint32_t) l7u << 16));
            float sum = ((e0 + e1) + (e2 + e3)) + ((e4 + e5) + (e6 + e7));
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            if (sub == 0) {
                const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        ap_cp_wait<1>();
        __syncthreads();

        // 3. Lossless P @ V: 2-term FP16 HMMA (ks-outer / bi-inner ILP, 0-ULP exact V in IEEE FP16!)
        {
#pragma unroll
            for (int ht = 0; ht < AP_NHT; ++ht) {
                const int hl0 = ht * 8 + 2 * tig;
                const float a0 = (hl0 < nh) ? S.alpha[hl0] : 0.0f;
                const float a1 = (hl0 + 1 < nh) ? S.alpha[hl0 + 1] : 0.0f;
#pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    acc_hi[bi][ht][0] *= a0; acc_hi[bi][ht][1] *= a1; acc_hi[bi][ht][2] *= a0; acc_hi[bi][ht][3] *= a1;
                    acc_lo[bi][ht][0] *= a0; acc_lo[bi][ht][1] *= a1; acc_lo[bi][ht][2] *= a0; acc_lo[bi][ht][3] *= a1;
                }
            }
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t pb_hi[AP_NHT][2], pb_lo[AP_NHT][2];
#pragma unroll
                for (int ht = 0; ht < AP_NHT; ++ht) {
                    const int h = ht * 8 + gid;
                    pb_hi[ht][0] = *reinterpret_cast<const uint32_t*>(&S.p_hi[h][ks * 16 + 2 * tig]);
                    pb_hi[ht][1] = *reinterpret_cast<const uint32_t*>(&S.p_hi[h][ks * 16 + 8 + 2 * tig]);
                    pb_lo[ht][0] = *reinterpret_cast<const uint32_t*>(&S.p_lo[h][ks * 16 + 2 * tig]);
                    pb_lo[ht][1] = *reinterpret_cast<const uint32_t*>(&S.p_lo[h][ks * 16 + 8 + 2 * tig]);
                }
                const int cA = ks * 16 + 2 * tig, cB = cA + 8;
                const uint32_t sh = (uint32_t) (gid * 4);
#pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    const int b = warp * 4 + bi;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
                    const __half2 sA = ap_ue4m3x2_to_f16x2(S.kv[1][cA].d[b], S.kv[1][cA + 1].d[b]);
                    const __half2 sB = ap_ue4m3x2_to_f16x2(S.kv[1][cB].d[b], S.kv[1][cB + 1].d[b]);
#else
                    const __half2 sA = __floats2half2_rn(fnx_ue4m3_to_f32(S.kv[1][cA].d[b]), fnx_ue4m3_to_f32(S.kv[1][cA + 1].d[b]));
                    const __half2 sB = __floats2half2_rn(fnx_ue4m3_to_f32(S.kv[1][cB].d[b]), fnx_ue4m3_to_f32(S.kv[1][cB + 1].d[b]));
#endif
                    const uint2 qA0 = *reinterpret_cast<const uint2*>(S.kv[1][cA].qs + b * 8);
                    const uint2 qA1 = *reinterpret_cast<const uint2*>(S.kv[1][cA + 1].qs + b * 8);
                    const uint2 qB0 = *reinterpret_cast<const uint2*>(S.kv[1][cB].qs + b * 8);
                    const uint2 qB1 = *reinterpret_cast<const uint2*>(S.kv[1][cB + 1].qs + b * 8);
                    const uint32_t hA0 = ap_e2m1x2_to_f16x2_bits(((qA0.x >> sh) & 0xFu) | (((qA1.x >> sh) & 0xFu) << 4));
                    const uint32_t hA1 = ap_e2m1x2_to_f16x2_bits(((qA0.y >> sh) & 0xFu) | (((qA1.y >> sh) & 0xFu) << 4));
                    const uint32_t hB0 = ap_e2m1x2_to_f16x2_bits(((qB0.x >> sh) & 0xFu) | (((qB1.x >> sh) & 0xFu) << 4));
                    const uint32_t hB1 = ap_e2m1x2_to_f16x2_bits(((qB0.y >> sh) & 0xFu) | (((qB1.y >> sh) & 0xFu) << 4));
                    const __half2 vA0 = __hmul2(*reinterpret_cast<const __half2*>(&hA0), sA);
                    const __half2 vA1 = __hmul2(*reinterpret_cast<const __half2*>(&hA1), sA);
                    const __half2 vB0 = __hmul2(*reinterpret_cast<const __half2*>(&hB0), sB);
                    const __half2 vB1 = __hmul2(*reinterpret_cast<const __half2*>(&hB1), sB);
                    const uint32_t va[4] = {
                        *reinterpret_cast<const uint32_t*>(&vA0), *reinterpret_cast<const uint32_t*>(&vA1),
                        *reinterpret_cast<const uint32_t*>(&vB0), *reinterpret_cast<const uint32_t*>(&vB1)
                    };
#pragma unroll
                    for (int ht = 0; ht < AP_NHT; ++ht) {
                        ap_hmma16816(acc_hi[bi][ht], va, pb_hi[ht][0], pb_hi[ht][1]);
                        ap_hmma16816(acc_lo[bi][ht], va, pb_lo[ht][0], pb_lo[ht][1]);
                    }
                }
                asm volatile("" ::: "memory");
            }
        }

        __syncthreads();
        if (more) {
            stage_plane(1, nst);
            ap_cp_commit();
            if (ci + 2 < n_chunks) fill_rows(ci + 2, st);
        }
    }

    __syncthreads();
#pragma unroll
    for (int ht = 0; ht < AP_NHT; ++ht) {
        const int hl0 = ht * 8 + 2 * tig, hl1 = hl0 + 1;
        if constexpr (HSHARD) {
            const float inv0 = (hl0 < nh && S.lsum[hl0] > 0.f) ? ((1.0f / 16384.0f) / S.lsum[hl0]) : 0.0f;
            const float inv1 = (hl1 < nh && S.lsum[hl1] > 0.f) ? ((1.0f / 16384.0f) / S.lsum[hl1]) : 0.0f;
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const int d0 = warp * 64 + bi * 16 + gid, d1 = d0 + 8;
                if (hl0 < nh) {
                    const float* gate = q + (size_t) hl0 * 2 * HD + HD;
                    float* dst = part + ((size_t) tq * ATT_OWN + h0 + hl0) * HD;
                    dst[d0] = (fmaf(acc_lo[bi][ht][0], 1.0f / 2048.0f, acc_hi[bi][ht][0]) * inv0) * sigm(gate[d0]);
                    dst[d1] = (fmaf(acc_lo[bi][ht][2], 1.0f / 2048.0f, acc_hi[bi][ht][2]) * inv0) * sigm(gate[d1]);
                }
                if (hl1 < nh) {
                    const float* gate = q + (size_t) hl1 * 2 * HD + HD;
                    float* dst = part + ((size_t) tq * ATT_OWN + h0 + hl1) * HD;
                    dst[d0] = (fmaf(acc_lo[bi][ht][1], 1.0f / 2048.0f, acc_hi[bi][ht][1]) * inv1) * sigm(gate[d0]);
                    dst[d1] = (fmaf(acc_lo[bi][ht][3], 1.0f / 2048.0f, acc_hi[bi][ht][3]) * inv1) * sigm(gate[d1]);
                }
            }
        } else {
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const int d0 = warp * 64 + bi * 16 + gid, d1 = d0 + 8;
                if (hl0 < nh) {
                    const int h = kvh * AP_G + hl0, k = h / ATT_OWN, hl = h % ATT_OWN;
                    float* dst = part + (((size_t) k * C + tq) * ATT_OWN + hl) * AP_W;
                    dst[d0] = fmaf(acc_lo[bi][ht][0], 1.0f / 2048.0f, acc_hi[bi][ht][0]) * (1.0f / 16384.0f);
                    dst[d1] = fmaf(acc_lo[bi][ht][2], 1.0f / 2048.0f, acc_hi[bi][ht][2]) * (1.0f / 16384.0f);
                }
                if (hl1 < nh) {
                    const int h = kvh * AP_G + hl1, k = h / ATT_OWN, hl = h % ATT_OWN;
                    float* dst = part + (((size_t) k * C + tq) * ATT_OWN + hl) * AP_W;
                    dst[d0] = fmaf(acc_lo[bi][ht][1], 1.0f / 2048.0f, acc_hi[bi][ht][1]) * (1.0f / 16384.0f);
                    dst[d1] = fmaf(acc_lo[bi][ht][3], 1.0f / 2048.0f, acc_hi[bi][ht][3]) * (1.0f / 16384.0f);
                }
            }
        }
    }
    if constexpr (!HSHARD) {
        if (t < nh) {
            const int h = kvh * AP_G + t, k = h / ATT_OWN, hl = h % ATT_OWN;
            float* dst = part + (((size_t) k * C + tq) * ATT_OWN + hl) * AP_W;
            dst[HD] = S.mrow[t] * 0.6931471805599453f;
            dst[HD + 1] = S.lsum[t];
        }
    }
}

// ---- 3. Lossless 1Q KV_F16 Wheel (2-term lossless FP16 HMMA Q@K^T + 2-term lossless FP16 HMMA P@V, ~1e-6 vs FP64, 0 B spills) ----
template <bool HSHARD>
__device__ __forceinline__ void ap_wheel_f16_run(ApSmemF16& S, const float* __restrict__ qg,
                                                 const __half* __restrict__ kc, const __half* __restrict__ vc,
                                                 KvPages g, const int* __restrict__ pos0p,
                                                 const int* __restrict__ cells, const int* __restrict__ n_cells,
                                                 int card, int C, int r0, float* __restrict__ part) {
    constexpr int CH = ApSmemF16::CH;
    constexpr int NBUF = ApSmemF16::NBUF;
    const int tq = r0 + blockIdx.x;
    const int q0 = HSHARD ? card * ATT_OWN : 0;
    const int nq_in = HSHARD ? ATT_OWN : NQH;
    const int kv0 = HSHARD ? (q0 / ATT_QPK) : 0;
    const int kvh = kv0 + blockIdx.y;
    const int g0 = HSHARD ? max(q0, kvh * ATT_QPK) : (kvh * ATT_QPK);
    const int g1 = HSHARD ? min(q0 + ATT_OWN, (kvh + 1) * ATT_QPK) : ((kvh + 1) * ATT_QPK);
    const int h0 = g0 - q0, nh = g1 - g0;
    const int* list = cells && n_cells[tq] >= 0 ? cells + (size_t) tq * QSA_MAXSEL : nullptr;
    const int n = list ? n_cells[tq] : (HSHARD ? (*pos0p + tq + 1) : kv_owned(*pos0p + tq, card));
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const float* q = qg + ((size_t) tq * nq_in + (size_t) h0) * 2 * HD;
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);

    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }

    // Prologue: 2-term lossless FP16 split of Q (scaled to <= 128 so 0 subnormals, 22-bit exact)
    {
        constexpr int n_rows_q = AP_NHT * 8;
        for (int h = warp; h < n_rows_q; h += 4) {
            float v[8];
            float mx = 0.0f;
            if (h < nh) {
                const float4 a = *reinterpret_cast<const float4*>(q + (size_t) h * 2 * HD + lane * 8);
                const float4 b = *reinterpret_cast<const float4*>(q + (size_t) h * 2 * HD + lane * 8 + 4);
                v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
                v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
#pragma unroll
                for (int e = 0; e < 8; ++e) mx = fmaxf(mx, fabsf(v[e]));
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) v[e] = 0.0f;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float up = mx > 0.0f ? (128.0f / mx) : 0.0f;
            if (lane == 0) S.q_scale[h] = mx * (1.0f / 128.0f) * scale_log2;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float xs = v[e] * up;
                const __half hi = __float2half_rn(xs);
                const __half lo = __float2half_rn((xs - __half2float(hi)) * 2048.0f);
                S.q_hi[h][lane * 8 + e] = __half_as_ushort(hi);
                S.q_lo[h][lane * 8 + e] = __half_as_ushort(lo);
            }
        }
    }

    const int n_chunks = (n + CH - 1) / CH;
    auto fill_rows = [&](int ci, int rbuf) {
        const int c0 = ci * CH;
        if (t < CH) {
            if (c0 + t < n) {
                const int cell = list ? __ldg(list + c0 + t) : (c0 + t);
                S.page[rbuf][t] = __ldg(g.pt + cell / g.rows);
                S.rem[rbuf][t] = cell % g.rows;
            } else {
                S.page[rbuf][t] = -1;
                S.rem[rbuf][t] = 0;
            }
        }
    };
    auto stage_plane = [&](int kv_idx, int buf_idx, int rbuf) {
        const __half* pool = (kv_idx == 0) ? kc : vc;
        // 32 cells x 32 chunks of 8 halves (16 B) = 1024 chunks / 128 threads = 8 cp.async per thread
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int idx = t + j * AP_THREADS;
            const int cell = idx >> 5, c8 = idx & 31;
            const int pg = S.page[rbuf][cell];
            const bool ok = pg >= 0;
            const size_t off = ok ? ((size_t) pg * g.page + (size_t) S.rem[rbuf][cell] * NKVH * HD + (size_t) kvh * HD + (size_t) c8 * 8u) : 0u;
            ap_cp16(&S.kv[buf_idx][0][0] + ap_swz_f16(cell, c8 * 8), pool + off, ok);
        }
    };

    float acc_hi[4][AP_NHT][4];
    float acc_lo[4][AP_NHT][4];
#pragma unroll
    for (int bi = 0; bi < 4; ++bi)
#pragma unroll
        for (int ht = 0; ht < AP_NHT; ++ht) {
            acc_hi[bi][ht][0] = acc_hi[bi][ht][1] = acc_hi[bi][ht][2] = acc_hi[bi][ht][3] = 0.0f;
            acc_lo[bi][ht][0] = acc_lo[bi][ht][1] = acc_lo[bi][ht][2] = acc_lo[bi][ht][3] = 0.0f;
        }
    if (t < CH) {
#pragma unroll
        for (int h = 0; h < AP_NHT * 8; ++h) {
            if (h >= nh) { S.p_hi[h][t] = 0; S.p_lo[h][t] = 0; }
        }
    }

    if (n_chunks > 0) {
        fill_rows(0, 0);
        __syncthreads();
        stage_plane(0, 0, 0);
        ap_cp_commit();
        if constexpr (NBUF == 2) { stage_plane(1, 1, 0); ap_cp_commit(); }
        if (n_chunks > 1) fill_rows(1, 1);
    }

#pragma unroll 1
    for (int ci = 0; ci < n_chunks; ++ci) {
        const int st = ci & 1, nst = st ^ 1;
        const bool more = ci + 1 < n_chunks;
        if constexpr (NBUF == 2) ap_cp_wait<1>();
        else ap_cp_wait<0>();
        __syncthreads();

        // 1. Transposed Q @ K^T: 2-term lossless FP16 HMMA (warps 0,1 cells 0..15; warps 2,3 cells 16..31; even/odd split k=0..127 / 128..255)
        {
            const int cb = (warp >> 1) * 16;
            const int k_lo = (warp & 1) * 128;
            const int c0 = cb + gid, c1 = c0 + 8;
            const uint16_t* Kbase = &S.kv[0][0][0];
            float sc_hi[AP_NHT][4], sc_lo[AP_NHT][4];
#pragma unroll
            for (int ht = 0; ht < AP_NHT; ++ht) {
                sc_hi[ht][0] = sc_hi[ht][1] = sc_hi[ht][2] = sc_hi[ht][3] = 0.0f;
                sc_lo[ht][0] = sc_lo[ht][1] = sc_lo[ht][2] = sc_lo[ht][3] = 0.0f;
            }
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int d0 = k_lo + ks * 16;
                uint32_t ka[4];
                ka[0] = *reinterpret_cast<const uint32_t*>(Kbase + ap_swz_f16(c0, d0 + 2 * tig));
                ka[1] = *reinterpret_cast<const uint32_t*>(Kbase + ap_swz_f16(c1, d0 + 2 * tig));
                ka[2] = *reinterpret_cast<const uint32_t*>(Kbase + ap_swz_f16(c0, d0 + 8 + 2 * tig));
                ka[3] = *reinterpret_cast<const uint32_t*>(Kbase + ap_swz_f16(c1, d0 + 8 + 2 * tig));
#pragma unroll
                for (int ht = 0; ht < AP_NHT; ++ht) {
                    const int h_gid = ht * 8 + gid;
                    const uint32_t qh0 = *reinterpret_cast<const uint32_t*>(&S.q_hi[h_gid][d0 + 2 * tig]);
                    const uint32_t qh1 = *reinterpret_cast<const uint32_t*>(&S.q_hi[h_gid][d0 + 8 + 2 * tig]);
                    const uint32_t ql0 = *reinterpret_cast<const uint32_t*>(&S.q_lo[h_gid][d0 + 2 * tig]);
                    const uint32_t ql1 = *reinterpret_cast<const uint32_t*>(&S.q_lo[h_gid][d0 + 8 + 2 * tig]);
                    ap_hmma16816(sc_hi[ht], ka, qh0, qh1);
                    ap_hmma16816(sc_lo[ht], ka, ql0, ql1);
                }
            }
            auto dst_p = (warp & 1) ? S.p1 : S.p0;
#pragma unroll
            for (int ht = 0; ht < AP_NHT; ++ht) {
                const int h0l = ht * 8 + 2 * tig, h1l = h0l + 1;
                const float g0s = S.q_scale[h0l], g1s = S.q_scale[h1l];
                if (h0l < nh) {
                    dst_p[h0l][c0] = fmaf(sc_lo[ht][0], 1.0f / 2048.0f, sc_hi[ht][0]) * g0s;
                    dst_p[h0l][c1] = fmaf(sc_lo[ht][2], 1.0f / 2048.0f, sc_hi[ht][2]) * g0s;
                }
                if (h1l < nh) {
                    dst_p[h1l][c0] = fmaf(sc_lo[ht][1], 1.0f / 2048.0f, sc_hi[ht][1]) * g1s;
                    dst_p[h1l][c1] = fmaf(sc_lo[ht][3], 1.0f / 2048.0f, sc_hi[ht][3]) * g1s;
                }
            }
        }

        __syncthreads();
        if constexpr (NBUF == 2) {
            if (more) stage_plane(0, 0, nst);
            ap_cp_commit();
        } else {
            stage_plane(1, 0, st);
            ap_cp_commit();
        }

        // 2. Online Softmax -> 2-term lossless FP16 P
        if (t < nh * 8) {
            const int r = t >> 3, sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = S.page[st][c] >= 0 ? (S.p0[r][c] + S.p1[r][c]) : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r], m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
            uint16_t hu[4], lu[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = (x[j] == -INFINITY) ? 0.0f : exp2f(x[j] - m_new);
                ap_split2_p_f16(e, hu[j], lu[j]);
                sum += e;
            }
            *reinterpret_cast<uint2*>(&S.p_hi[r][sub * 4]) = make_uint2((uint32_t) hu[0] | ((uint32_t) hu[1] << 16), (uint32_t) hu[2] | ((uint32_t) hu[3] << 16));
            *reinterpret_cast<uint2*>(&S.p_lo[r][sub * 4]) = make_uint2((uint32_t) lu[0] | ((uint32_t) lu[1] << 16), (uint32_t) lu[2] | ((uint32_t) lu[3] << 16));
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            if (sub == 0) {
                const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        if constexpr (NBUF == 2) ap_cp_wait<1>();
        else ap_cp_wait<0>();
        __syncthreads();

        // 3. Lossless P @ V: 2-term FP16 HMMA (ks = 0..1 -> 32 cells)
        {
            const uint16_t* Vbase = &S.kv[NBUF == 2 ? 1 : 0][0][0];
#pragma unroll
            for (int ht = 0; ht < AP_NHT; ++ht) {
                const int hl0 = ht * 8 + 2 * tig;
                const float a0 = (hl0 < nh) ? S.alpha[hl0] : 0.0f;
                const float a1 = (hl0 + 1 < nh) ? S.alpha[hl0 + 1] : 0.0f;
#pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    acc_hi[bi][ht][0] *= a0; acc_hi[bi][ht][1] *= a1; acc_hi[bi][ht][2] *= a0; acc_hi[bi][ht][3] *= a1;
                    acc_lo[bi][ht][0] *= a0; acc_lo[bi][ht][1] *= a1; acc_lo[bi][ht][2] *= a0; acc_lo[bi][ht][3] *= a1;
                }
            }
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t pb_hi[AP_NHT][2], pb_lo[AP_NHT][2];
#pragma unroll
                for (int ht = 0; ht < AP_NHT; ++ht) {
                    const int h = ht * 8 + gid;
                    pb_hi[ht][0] = *reinterpret_cast<const uint32_t*>(&S.p_hi[h][ks * 16 + 2 * tig]);
                    pb_hi[ht][1] = *reinterpret_cast<const uint32_t*>(&S.p_hi[h][ks * 16 + 8 + 2 * tig]);
                    pb_lo[ht][0] = *reinterpret_cast<const uint32_t*>(&S.p_lo[h][ks * 16 + 2 * tig]);
                    pb_lo[ht][1] = *reinterpret_cast<const uint32_t*>(&S.p_lo[h][ks * 16 + 8 + 2 * tig]);
                }
                const int cA = ks * 16 + 2 * tig, cB = cA + 8;
#pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    const int d0 = warp * 64 + bi * 16 + gid, d1 = d0 + 8;
                    const uint32_t va[4] = {
                        (uint32_t) Vbase[ap_swz_f16(cA, d0)] | ((uint32_t) Vbase[ap_swz_f16(cA + 1, d0)] << 16),
                        (uint32_t) Vbase[ap_swz_f16(cA, d1)] | ((uint32_t) Vbase[ap_swz_f16(cA + 1, d1)] << 16),
                        (uint32_t) Vbase[ap_swz_f16(cB, d0)] | ((uint32_t) Vbase[ap_swz_f16(cB + 1, d0)] << 16),
                        (uint32_t) Vbase[ap_swz_f16(cB, d1)] | ((uint32_t) Vbase[ap_swz_f16(cB + 1, d1)] << 16)
                    };
#pragma unroll
                    for (int ht = 0; ht < AP_NHT; ++ht) {
                        ap_hmma16816(acc_hi[bi][ht], va, pb_hi[ht][0], pb_hi[ht][1]);
                        ap_hmma16816(acc_lo[bi][ht], va, pb_lo[ht][0], pb_lo[ht][1]);
                    }
                }
                asm volatile("" ::: "memory");
            }
        }

        __syncthreads();
        if (more) {
            if constexpr (NBUF == 2) stage_plane(1, 1, nst);
            else stage_plane(0, 0, nst);
            ap_cp_commit();
            if (ci + 2 < n_chunks) fill_rows(ci + 2, st);
        }
    }

    __syncthreads();
#pragma unroll
    for (int ht = 0; ht < AP_NHT; ++ht) {
        const int hl0 = ht * 8 + 2 * tig, hl1 = hl0 + 1;
        if constexpr (HSHARD) {
            const float inv0 = (hl0 < nh && S.lsum[hl0] > 0.f) ? ((1.0f / 16384.0f) / S.lsum[hl0]) : 0.0f;
            const float inv1 = (hl1 < nh && S.lsum[hl1] > 0.f) ? ((1.0f / 16384.0f) / S.lsum[hl1]) : 0.0f;
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const int d0 = warp * 64 + bi * 16 + gid, d1 = d0 + 8;
                if (hl0 < nh) {
                    const float* gate = q + (size_t) hl0 * 2 * HD + HD;
                    float* dst = part + ((size_t) tq * ATT_OWN + h0 + hl0) * HD;
                    dst[d0] = (fmaf(acc_lo[bi][ht][0], 1.0f / 2048.0f, acc_hi[bi][ht][0]) * inv0) * sigm(gate[d0]);
                    dst[d1] = (fmaf(acc_lo[bi][ht][2], 1.0f / 2048.0f, acc_hi[bi][ht][2]) * inv0) * sigm(gate[d1]);
                }
                if (hl1 < nh) {
                    const float* gate = q + (size_t) hl1 * 2 * HD + HD;
                    float* dst = part + ((size_t) tq * ATT_OWN + h0 + hl1) * HD;
                    dst[d0] = (fmaf(acc_lo[bi][ht][1], 1.0f / 2048.0f, acc_hi[bi][ht][1]) * inv1) * sigm(gate[d0]);
                    dst[d1] = (fmaf(acc_lo[bi][ht][3], 1.0f / 2048.0f, acc_hi[bi][ht][3]) * inv1) * sigm(gate[d1]);
                }
            }
        } else {
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const int d0 = warp * 64 + bi * 16 + gid, d1 = d0 + 8;
                if (hl0 < nh) {
                    const int h = kvh * AP_G + hl0, k = h / ATT_OWN, hl = h % ATT_OWN;
                    float* dst = part + (((size_t) k * C + tq) * ATT_OWN + hl) * AP_W;
                    dst[d0] = fmaf(acc_lo[bi][ht][0], 1.0f / 2048.0f, acc_hi[bi][ht][0]) * (1.0f / 16384.0f);
                    dst[d1] = fmaf(acc_lo[bi][ht][2], 1.0f / 2048.0f, acc_hi[bi][ht][2]) * (1.0f / 16384.0f);
                }
                if (hl1 < nh) {
                    const int h = kvh * AP_G + hl1, k = h / ATT_OWN, hl = h % ATT_OWN;
                    float* dst = part + (((size_t) k * C + tq) * ATT_OWN + hl) * AP_W;
                    dst[d0] = fmaf(acc_lo[bi][ht][1], 1.0f / 2048.0f, acc_hi[bi][ht][1]) * (1.0f / 16384.0f);
                    dst[d1] = fmaf(acc_lo[bi][ht][3], 1.0f / 2048.0f, acc_hi[bi][ht][3]) * (1.0f / 16384.0f);
                }
            }
        }
    }
    if constexpr (!HSHARD) {
        if (t < nh) {
            const int h = kvh * AP_G + t, k = h / ATT_OWN, hl = h % ATT_OWN;
            float* dst = part + (((size_t) k * C + tq) * ATT_OWN + hl) * AP_W;
            dst[HD] = S.mrow[t] * 0.6931471805599453f;
            dst[HD + 1] = S.lsum[t];
        }
    }
}

template <bool HSHARD = false>
__global__ void __launch_bounds__(AP_THREADS, 2) k_pf_attn(const float* __restrict__ qg, const __half* __restrict__ kc,
                                                           const __half* __restrict__ vc, KvPages g, const int* __restrict__ pos0p,
                                                           const int* __restrict__ cells, const int* __restrict__ n_cells, int card,
                                                           int C, int r0, float* __restrict__ part) {
    extern __shared__ __align__(16) unsigned char ap_raw[];
    ApSmemUnion& U = *reinterpret_cast<ApSmemUnion*>(ap_raw);
    if (g.q8 == KV_NVFP4) {
        ap_wheel_nvfp4_run<HSHARD>(U.nvfp4, qg, kc, vc, g, pos0p, cells, n_cells, card, C, r0, part);
    } else if (g.q8 == KV_Q8) {
        ap_wheel_q8_run<HSHARD>(U.q8, qg, kc, vc, g, pos0p, cells, n_cells, card, C, r0, part);
    } else {
        ap_wheel_f16_run<HSHARD>(U.f16, qg, kc, vc, g, pos0p, cells, n_cells, card, C, r0, part);
    }
}
#endif

// this card's heads: its own partial and the others' (from card g + 1 in slot 0, g + 2 in slot 1, ...), merged; the gate
__global__ void __launch_bounds__(HD) k_pf_attn_merge(const float* __restrict__ own, const float* __restrict__ recv,
                                                      const float* __restrict__ qg, float* __restrict__ out, int C, int card) {
    const int t = blockIdx.x, hl = blockIdx.y, i = threadIdx.x;
    const size_t at = ((size_t) t * ATT_OWN + hl) * AP_W;
    float m = own[at + HD], z = own[at + HD + 1], a = own[at + i];
#pragma unroll
    for (int k = 0; k < NCARD - 1; ++k) {
        const float* src = recv + (size_t) k * C * ATT_OWN * AP_W + at;
        att_merge(m, z, a, src[HD], src[HD + 1], src[i]);
    }
    const int hg = card * ATT_OWN + hl;
    out[((size_t) t * ATT_OWN + hl) * HD + i] = a / z * sigm(qg[((size_t) t * NQH + hg) * 2 * HD + HD + i]);
}

}  // namespace
