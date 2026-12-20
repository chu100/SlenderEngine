// Standalone MG01 2-GPU / 4-GPU PLX P2P AllReduce 0-ULP Parity + Stress + A/B Latency Microbenchmark
// Compiles directly against production fnx_q4_{2,4}::ring_sum without modifying CMakeLists.txt.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "kernels.hpp"
#include "slender/kernels/split_cuda_peer.hpp"

using namespace FNX_NS;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

uint32_t f2u(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

float host_f16_rt(float x) {
    return __half2float(__float2half_rn(x));
}

// Deterministic non-trivial FP32 test value for (iter, card, t, i).
// When f16_safe is false, includes values > RING_MAX (70000.f) and fine FP32 precision bits.
__host__ __device__ inline float gen_val(unsigned iter, int card, int t, int i, bool f16_safe) {
    const unsigned h = (iter * 2654435761u) ^ ((unsigned) card * 2246822519u) ^
                       ((unsigned) t * 3266489917u) ^ ((unsigned) i * 668265263u);
    const unsigned m = h ^ (h >> 15);
    const float u = (float) (m & 0xFFFFFu) * (1.0f / 1048576.0f) - 0.5f;  // [-0.5, 0.5)
    if (!f16_safe && (i & 63) == 7 && card == 0) {
#ifdef __CUDA_ARCH__
        return __fadd_rn(70000.125f, __fmul_rn(u, 100.0f));
#else
        return 70000.125f + u * 100.0f;
#endif
    }
    const float scale = ((i & 7) == 0) ? 100.0f : (((i & 7) == 1) ? 1e-3f : 3.14159265f);
    const float bias = (float) (card + 1) * 0.00012345f;
#ifdef __CUDA_ARCH__
    return __fadd_rn(__fmul_rn(u, scale), bias);
#else
    return u * scale + bias;
#endif
}

__device__ __forceinline__ float test_sigm(float x) { return 1.f / (1.f + expf(-x)); }

// Exact scalar reference for ring_x with RingMoe (compiled with same --use_fast_math as kernels.cu)
// so we verify ring_x4 / ring_x8 + P2P AllReduce to 0-ULP bit-exactness even for moe=1!
__global__ void k_ref_moe(const float* part, const float* topw, const float* logits, float* out, int T) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = T * N;
    if (idx >= total) return;
    const int t = idx / N;
    const int i = idx - t * N;
    float s = 0.f;
    for (int k = 0; k < TOPK; ++k) s = fmaf(topw[t * TOPK + k], part[((size_t) t * TOPK + k) * N + i], s);
    s = fmaf(test_sigm(logits[(size_t) t * (NEXP + 1) + NEXP]), part[((size_t) T * TOPK + t) * N + i], s);
    out[idx] = s;
}

__global__ void k_fill_iter(float* x, int T, unsigned iter, int card, bool f16_safe) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = T * N;
    if (idx < total) {
        const int t = idx / N;
        const int i = idx - t * N;
        x[idx] = gen_val(iter, card, t, i, f16_safe);
    }
}

struct MismatchInfo {
    unsigned iter;
    int idx;
    float got;
    float exp_v;
    float my_v;
    float peer_cur;
    float peer_m1;
    float peer_m2;
    float peer_p1;
};

// mode: 0 = flat FP32 sequential 0..NCARD-1, 1 = FP16-wire sequential 0..NCARD-1, 2 = TP4 3-phase balanced FP32
__global__ void k_check_iter(const float* x, int T, unsigned iter, int card, int mode, int p0, int p1, int q0, int q1,
                             unsigned* bad, MismatchInfo* info) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = T * N;
    if (idx >= total) return;
    const int t = idx / N;
    const int i = idx - t * N;
    float exp_v = 0.f;
    if (mode == 0 && NCARD == 4) {
        const float a = __fadd_rn(gen_val(iter, p0, t, i, false), gen_val(iter, p1, t, i, false));
        const float b = __fadd_rn(gen_val(iter, q0, t, i, false), gen_val(iter, q1, t, i, false));
        exp_v = __fadd_rn(a, b);
    } else if (mode == 0) {
        for (int c = 0; c < NCARD; ++c) {
            const float v = gen_val(iter, c, t, i, false);
            exp_v = (c == 0) ? v : __fadd_rn(exp_v, v);
        }
    } else if (mode == 1) {
        for (int c = 0; c < NCARD; ++c) {
            const float v = __half2float(__float2half_rn(gen_val(iter, c, t, i, true)));
            exp_v = (c == 0) ? v : __fadd_rn(exp_v, v);
        }
    } else {
        const float a = __fadd_rn(gen_val(iter, p0, t, i, false), gen_val(iter, p1, t, i, false));
        const float b = __fadd_rn(gen_val(iter, q0, t, i, false), gen_val(iter, q1, t, i, false));
        exp_v = __fadd_rn(a, b);
    }
    if (__float_as_uint(x[idx]) != __float_as_uint(exp_v)) {
        const unsigned k = atomicAdd(bad, 1u);
        if (k < 4u && info != nullptr) {
            const int peer = card ^ 1;
            info[k].iter = iter;
            info[k].idx = idx;
            info[k].got = x[idx];
            info[k].exp_v = exp_v;
            info[k].my_v = gen_val(iter, card, t, i, mode == 1);
            info[k].peer_cur = gen_val(iter, peer, t, i, mode == 1);
            info[k].peer_m1 = iter > 1 ? gen_val(iter - 1, peer, t, i, mode == 1) : 0.f;
            info[k].peer_m2 = iter > 2 ? gen_val(iter - 2, peer, t, i, mode == 1) : 0.f;
            info[k].peer_p1 = gen_val(iter + 1, peer, t, i, mode == 1);
        }
    }
}

// Reference pre-MG01 baseline FP16 P2P kernels (serial __threadfence_system per CTA + st.release.sys loop +
// sequential d=0..NCARD-1 incast + per-row T=9..16 storm) for apples-to-apples same-clock A/B benchmarking.
__device__ __forceinline__ void b_st_v4(uint4* p, uint4 v) {
    asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint4 b_ld_v4(const uint4* p) {
    uint4 v;
    asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void b_st_rel(unsigned* p, unsigned v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned b_ld_acq(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ unsigned b_atom_add(unsigned* p, unsigned v) {
    unsigned old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}
__device__ __forceinline__ void b_st_rel_gpu(unsigned* p, unsigned v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned b_ld_acq_gpu(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__global__ void __launch_bounds__(256)
k_base_v2_mc(Ring r, float* x, int T, const unsigned* tagp, int call, int hotspin) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int g = r.card;
    const int tid = threadIdx.x;
    const int e = blockIdx.x * blockDim.x + tid;
    const int set = (int) (tag & 1u);
    constexpr int NVEC = N / 8;
    constexpr size_t slot_v = (size_t) MAXT * NVEC;
    constexpr size_t set_v = (size_t) NCARD * slot_v;
    constexpr size_t payload_bytes = (size_t) 2 * set_v * sizeof(uint4);
    constexpr size_t flag_stride_u32 = 32u;
    constexpr size_t flag_bytes = (size_t) 2 * NCARD * MAXT * flag_stride_u32 * sizeof(unsigned);
    auto flag_ptr = [&](void* base, int src) -> unsigned* {
        return reinterpret_cast<unsigned*>(reinterpret_cast<char*>(base) + payload_bytes)
               + (((size_t) set * NCARD + src) * MAXT) * flag_stride_u32;
    };
    unsigned* sync_base = reinterpret_cast<unsigned*>(reinterpret_cast<char*>(r.pk) + payload_bytes + flag_bytes);
    unsigned* local_done = sync_base + (size_t) (set * 2 + 0) * flag_stride_u32;
    unsigned* local_go = sync_base + (size_t) (set * 2 + 1) * flag_stride_u32;
    const int total = T * NVEC;
    uint4 my_v = make_uint4(0u, 0u, 0u, 0u);
    if (e < total) {
        const float* xp = x + (size_t) e * 8;
        const float4 a = *reinterpret_cast<const float4*>(xp);
        const float4 b = *reinterpret_cast<const float4*>(xp + 4);
        const __half2 h0 = __floats2half2_rn(a.x, a.y);
        const __half2 h1 = __floats2half2_rn(a.z, a.w);
        const __half2 h2 = __floats2half2_rn(b.x, b.y);
        const __half2 h3 = __floats2half2_rn(b.z, b.w);
        my_v.x = *reinterpret_cast<const unsigned*>(&h0);
        my_v.y = *reinterpret_cast<const unsigned*>(&h1);
        my_v.z = *reinterpret_cast<const unsigned*>(&h2);
        my_v.w = *reinterpret_cast<const unsigned*>(&h3);
        const size_t off_v = (size_t) set * set_v + (size_t) g * slot_v + (size_t) e;
#pragma unroll
        for (int d = 0; d < NCARD; ++d)
            if (d != g) b_st_v4(reinterpret_cast<uint4*>(r.peer_pk[d]) + off_v, my_v);
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        const unsigned arrived = b_atom_add(local_done, 1u);
        if (arrived == (unsigned) (gridDim.x - 1)) {
            *local_done = 0u;
#pragma unroll
            for (int d = 0; d < NCARD; ++d)
                if (d != g) b_st_rel(flag_ptr(r.peer_pk[d], g), tag);
            const long long t0 = clock64();
            unsigned pending = ((1u << NCARD) - 1u) & ~(1u << g);
            int spin = 0;
            while (pending) {
#pragma unroll
                for (int src = 0; src < NCARD; ++src)
                    if ((pending & (1u << src)) && b_ld_acq(flag_ptr(r.pk, src)) == tag) pending &= ~(1u << src);
                if (!pending) break;
                if (clock64() - t0 > 4000000000LL) { atomicOr(r.err, 1u); break; }
                if (++spin > hotspin) __nanosleep(32);
            }
            b_st_rel_gpu(local_go, tag);
        } else {
            const long long t0 = clock64();
            int spin = 0;
            while (b_ld_acq_gpu(local_go) != tag) {
                if (clock64() - t0 > 4500000000LL) { atomicOr(r.err, 1u); break; }
                if (++spin > hotspin) __nanosleep(32);
            }
        }
    }
    __syncthreads();
    if (e < total) {
        const uint4* mine_set = reinterpret_cast<const uint4*>(r.pk) + (size_t) set * set_v;
        float2 s0 = make_float2(0.f, 0.f), s1 = make_float2(0.f, 0.f);
        float2 s2 = make_float2(0.f, 0.f), s3 = make_float2(0.f, 0.f);
#pragma unroll
        for (int src = 0; src < NCARD; ++src) {
            const uint4 pk = (src == g) ? my_v : b_ld_v4(mine_set + (size_t) src * slot_v + (size_t) e);
            const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&pk.x));
            const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&pk.y));
            const float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&pk.z));
            const float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&pk.w));
            if (src == 0) { s0 = w0; s1 = w1; s2 = w2; s3 = w3; }
            else { s0.x += w0.x; s0.y += w0.y; s1.x += w1.x; s1.y += w1.y; s2.x += w2.x; s2.y += w2.y; s3.x += w3.x; s3.y += w3.y; }
        }
        float* dst = x + (size_t) e * 8;
        *reinterpret_cast<float4*>(dst) = make_float4(s0.x, s0.y, s1.x, s1.y);
        *reinterpret_cast<float4*>(dst + 4) = make_float4(s2.x, s2.y, s3.x, s3.y);
    }
}

__global__ void __launch_bounds__(256)
k_base_v2_row(Ring r, float* x, int T, const unsigned* tagp, int call, int hotspin) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int g = r.card;
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int set = (int) (tag & 1u);
    constexpr int NVEC = N / 8;
    constexpr size_t slot_v = (size_t) MAXT * NVEC;
    constexpr size_t set_v = (size_t) NCARD * slot_v;
    constexpr size_t payload_bytes = (size_t) 2 * set_v * sizeof(uint4);
    constexpr size_t flag_stride_u32 = 32u;
    auto flag_ptr = [&](void* base, int src) -> unsigned* {
        return reinterpret_cast<unsigned*>(reinterpret_cast<char*>(base) + payload_bytes)
               + (((size_t) set * NCARD + src) * MAXT + t) * flag_stride_u32;
    };
    const float* xp = x + (size_t) t * N + (size_t) tid * 8;
    const float4 a = *reinterpret_cast<const float4*>(xp);
    const float4 b = *reinterpret_cast<const float4*>(xp + 4);
    const __half2 h0 = __floats2half2_rn(a.x, a.y);
    const __half2 h1 = __floats2half2_rn(a.z, a.w);
    const __half2 h2 = __floats2half2_rn(b.x, b.y);
    const __half2 h3 = __floats2half2_rn(b.z, b.w);
    uint4 pack;
    pack.x = *reinterpret_cast<const unsigned*>(&h0);
    pack.y = *reinterpret_cast<const unsigned*>(&h1);
    pack.z = *reinterpret_cast<const unsigned*>(&h2);
    pack.w = *reinterpret_cast<const unsigned*>(&h3);
    const size_t off_v = (size_t) set * set_v + (size_t) g * slot_v + (size_t) t * NVEC + tid;
#pragma unroll
    for (int d = 0; d < NCARD; ++d)
        if (d != g) b_st_v4(reinterpret_cast<uint4*>(r.peer_pk[d]) + off_v, pack);
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
#pragma unroll
        for (int d = 0; d < NCARD; ++d)
            if (d != g) b_st_rel(flag_ptr(r.peer_pk[d], g), tag);
        const long long t0 = clock64();
        unsigned pending = ((1u << NCARD) - 1u) & ~(1u << g);
        int spin = 0;
        while (pending) {
#pragma unroll
            for (int src = 0; src < NCARD; ++src)
                if ((pending & (1u << src)) && b_ld_acq(flag_ptr(r.pk, src)) == tag) pending &= ~(1u << src);
            if (!pending) break;
            if (clock64() - t0 > 4000000000LL) { atomicOr(r.err, 1u); break; }
            if (++spin > hotspin) __nanosleep(32);
        }
    }
    __syncthreads();
    const uint4* mine_set = reinterpret_cast<const uint4*>(r.pk) + (size_t) set * set_v;
    float2 s0 = make_float2(0.f, 0.f), s1 = make_float2(0.f, 0.f);
    float2 s2 = make_float2(0.f, 0.f), s3 = make_float2(0.f, 0.f);
#pragma unroll
    for (int src = 0; src < NCARD; ++src) {
        const uint4 pk = (src == g) ? pack : b_ld_v4(mine_set + (size_t) src * slot_v + (size_t) t * NVEC + tid);
        const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&pk.x));
        const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&pk.y));
        const float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&pk.z));
        const float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&pk.w));
        if (src == 0) { s0 = w0; s1 = w1; s2 = w2; s3 = w3; }
        else { s0.x += w0.x; s0.y += w0.y; s1.x += w1.x; s1.y += w1.y; s2.x += w2.x; s2.y += w2.y; s3.x += w3.x; s3.y += w3.y; }
    }
    float* dst = x + (size_t) t * N + (size_t) tid * 8;
    *reinterpret_cast<float4*>(dst) = make_float4(s0.x, s0.y, s1.x, s1.y);
    *reinterpret_cast<float4*>(dst + 4) = make_float4(s2.x, s2.y, s3.x, s3.y);
}

void launch_base_v2(const Ring& r, float* x, int T, const unsigned* tag, int call, cudaStream_t st) {
    constexpr int NVEC = N / 8;
    if (T <= 8) {
        const int total = T * NVEC;
        const int nblk = total <= 512 ? 4 : (total <= 2048 ? 8 : (total + 255) / 256);
        const int nth = (((total + nblk - 1) / nblk + 31) / 32) * 32;
        k_base_v2_mc<<<nblk, nth, 0, st>>>(r, x, T, tag, call, 64);
    } else {
        k_base_v2_row<<<T, 256, 0, st>>>(r, x, T, tag, call, 64);
    }
}

struct CardCtx {
    int dev = 0;
    cudaStream_t st = nullptr;
    Ring ring{};
    float* x = nullptr;
    float* part = nullptr;
    float* topw = nullptr;
    float* logits = nullptr;
    unsigned* d_tag = nullptr;
    unsigned* d_bad = nullptr;
    MismatchInfo* d_info = nullptr;
};

constexpr size_t PK_BASE_BYTES = (size_t) 2 * NCARD * MAXT * (N / 2) * sizeof(unsigned long long);
constexpr size_t PK_BYTES = PK_BASE_BYTES + ((size_t) 2 * NCARD * MAXT + 12u) * 32u * sizeof(unsigned);

void clear_all_rings(CardCtx cards[NCARD]) {
    for (int c = 0; c < NCARD; ++c) {
        ck(cudaSetDevice(cards[c].dev), "set");
        ck(cudaDeviceSynchronize(), "sync");
        ck(cudaMemset(cards[c].ring.in, 0, ring_in_words(MAXT) * sizeof(unsigned long long)), "zero in");
        ck(cudaMemset(cards[c].ring.ag, 0, ring_ag_words(MAXT) * sizeof(unsigned long long)), "zero ag");
        ck(cudaMemset(cards[c].ring.pk, 0, PK_BYTES), "zero pk");
        ck(cudaMemset(cards[c].ring.err, 0, sizeof(unsigned)), "zero err");
    }
    for (int c = 0; c < NCARD; ++c) {
        ck(cudaSetDevice(cards[c].dev), "set");
        ck(cudaDeviceSynchronize(), "sync");
    }
}

}  // namespace

int main() {
    std::vector<int> devs;
    for (int c = 0; c < NCARD; ++c) devs.push_back(c);
    std::string why;
    if (!slender::kernels::slender_cuda_peer_enable_and_probe(devs, why)) {
        std::fprintf(stderr, "FAIL: CUDA P2P probe failed on %d GPUs: %s\n", NCARD, why.c_str());
        return 1;
    }
    std::printf("=== MG01 PLX P2P Test (NCARD=%d, N=%d) ===\n%s\n", NCARD, N, why.c_str());

    int pix_peer[4] = {1, 0, 3, 2};
    int pxb_peer[4] = {2, 3, 0, 1};
    bool is_2x2 = false;
    if constexpr (NCARD == 4) {
        is_2x2 = slender::kernels::slender_cuda_peer_detect_2x2_pix(devs, pix_peer, pxb_peer);
        if (!is_2x2) {
            pix_peer[0] = 1; pix_peer[1] = 0; pix_peer[2] = 3; pix_peer[3] = 2;
            pxb_peer[0] = 2; pxb_peer[1] = 3; pxb_peer[2] = 0; pxb_peer[3] = 1;
        }
        std::printf("Topology: %s (pairs (%d,%d) and (%d,%d))\n",
                    is_2x2 ? "2x2 PIX" : "4x4 PEX crossbar", 0, pix_peer[0], pxb_peer[0], pix_peer[pxb_peer[0]]);
    }

    CardCtx cards[NCARD];
    for (int c = 0; c < NCARD; ++c) {
        cards[c].dev = c;
        ck(cudaSetDevice(c), "set");
        ck(cudaStreamCreateWithFlags(&cards[c].st, cudaStreamNonBlocking), "stream");
        cards[c].ring.card = c;
        cards[c].ring.rows = MAXT;
        ck(cudaHostAlloc(&cards[c].ring.in, ring_in_words(MAXT) * sizeof(unsigned long long), cudaHostAllocMapped), "in");
        ck(cudaHostAlloc(&cards[c].ring.ag, ring_ag_words(MAXT) * sizeof(unsigned long long), cudaHostAllocMapped), "ag");
        cards[c].ring.pk = slender::kernels::slender_cuda_peer_alloc(PK_BYTES);
        if (!cards[c].ring.pk) { std::fprintf(stderr, "pk alloc failed\n"); return 1; }
        ck(cudaMalloc(&cards[c].ring.err, sizeof(unsigned)), "err");
        ck(cudaMalloc(&cards[c].x, (size_t) MAXT * N * sizeof(float)), "x");
        ck(cudaMalloc(&cards[c].part, (size_t) (MAXT * TOPK + MAXT) * N * sizeof(float)), "part");
        ck(cudaMalloc(&cards[c].topw, (size_t) MAXT * TOPK * sizeof(float)), "topw");
        ck(cudaMalloc(&cards[c].logits, (size_t) MAXT * (NEXP + 1) * sizeof(float)), "logits");
        ck(cudaMalloc(&cards[c].d_tag, sizeof(unsigned)), "tag");
        ck(cudaMalloc(&cards[c].d_bad, sizeof(unsigned)), "bad");
        ck(cudaMalloc(&cards[c].d_info, 4 * sizeof(MismatchInfo)), "info");
        if constexpr (NCARD == 4) {
            cards[c].ring.pix_peer = pix_peer[c];
            cards[c].ring.pxb_peer = pxb_peer[c];
        }
    }
    for (int c = 0; c < NCARD; ++c) {
        cards[c].ring.next_in = cards[(c + 1) % NCARD].ring.in;
        cards[c].ring.next_ag = cards[(c + 1) % NCARD].ring.ag;
        for (int d = 0; d < NCARD; ++d) {
            cards[c].ring.peer_in[d] = cards[d].ring.in;
            cards[c].ring.peer_pk[d] = cards[d].ring.pk;
        }
    }

    const int Ts[] = {1, 2, 3, 4, 7, 8, 11, 16};
    unsigned tag_base = 1;

    // ------------------------------------------------------------------
    // 1. 0-ULP Exact Parity (Direct x AND MoE-fused m.part)
    // ------------------------------------------------------------------
    std::printf("\n--- 1. 0-ULP Exact Parity Check (Direct + MoE-fused) ---\n");
    auto run_parity_case = [&](const char* name, bool f32, int hmode, bool use_moe, int T) {
        clear_all_rings(cards);
        tag_base += 2;
        std::vector<float> hx[NCARD];
        std::vector<float> hpart[NCARD], htopw[NCARD], hlogits[NCARD];
        std::vector<float> eff_in[NCARD];
        for (int c = 0; c < NCARD; ++c) {
            hx[c].resize((size_t) T * N);
            eff_in[c].resize((size_t) T * N);
            if (!use_moe) {
                for (int t = 0; t < T; ++t)
                    for (int i = 0; i < N; ++i) {
                        const float v = gen_val(tag_base, c, t, i, !f32);
                        hx[c][(size_t) t * N + i] = v;
                        eff_in[c][(size_t) t * N + i] = v;
                    }
            } else {
                hpart[c].resize((size_t) (T * TOPK + T) * N);
                htopw[c].resize((size_t) T * TOPK);
                hlogits[c].resize((size_t) T * (NEXP + 1), 0.f);
                for (int t = 0; t < T; ++t) {
                    for (int k = 0; k < TOPK; ++k) htopw[c][(size_t) t * TOPK + k] = 0.08f + 0.01f * (float) ((k + c + t) % 5);
                    hlogits[c][(size_t) t * (NEXP + 1) + NEXP] = 0.3f * (float) (c - 1) + 0.1f * (float) t;
                    for (int k = 0; k < TOPK; ++k)
                        for (int i = 0; i < N; ++i)
                            hpart[c][((size_t) t * TOPK + k) * N + i] = gen_val(tag_base + (unsigned) k + 1u, c, t, i, true) * 0.25f;
                    for (int i = 0; i < N; ++i)
                        hpart[c][((size_t) T * TOPK + t) * N + i] = gen_val(tag_base + 99u, c, t, i, true) * 0.25f;
                }
                for (int t = 0; t < T; ++t) {
                    const float l = hlogits[c][(size_t) t * (NEXP + 1) + NEXP];
                    const float sw = 1.0f / (1.0f + std::exp(-l));
                    for (int i = 0; i < N; ++i) {
                        float s = 0.f;
                        for (int k = 0; k < TOPK; ++k)
                            s = std::fma(htopw[c][(size_t) t * TOPK + k], hpart[c][((size_t) t * TOPK + k) * N + i], s);
                        s = std::fma(sw, hpart[c][((size_t) T * TOPK + t) * N + i], s);
                        eff_in[c][(size_t) t * N + i] = s;
                    }
                }
            }
            ck(cudaSetDevice(c), "set");
            ck(cudaMemcpy(cards[c].d_tag, &tag_base, sizeof(unsigned), cudaMemcpyHostToDevice), "tag");
            ck(cudaMemcpy(cards[c].x, hx[c].data(), (size_t) T * N * sizeof(float), cudaMemcpyHostToDevice), "x");
            if (use_moe) {
                ck(cudaMemcpy(cards[c].part, hpart[c].data(), hpart[c].size() * sizeof(float), cudaMemcpyHostToDevice), "part");
                ck(cudaMemcpy(cards[c].topw, htopw[c].data(), htopw[c].size() * sizeof(float), cudaMemcpyHostToDevice), "topw");
                ck(cudaMemcpy(cards[c].logits, hlogits[c].data(), hlogits[c].size() * sizeof(float), cudaMemcpyHostToDevice), "logits");
                // Compute exact GPU scalar ring_x reference (same fast_math sigm as kernels.cu) so parity check is 0-ULP exact!
                k_ref_moe<<<(T * N + 255) / 256, 256, 0, cards[c].st>>>(cards[c].part, cards[c].topw, cards[c].logits, cards[c].x, T);
                ck(cudaStreamSynchronize(cards[c].st), "ref moe sync");
                ck(cudaMemcpy(eff_in[c].data(), cards[c].x, (size_t) T * N * sizeof(float), cudaMemcpyDeviceToHost), "eff_in");
                ck(cudaMemset(cards[c].x, 0, (size_t) T * N * sizeof(float)), "zero x");
            }
            cards[c].ring.f32 = f32;
            cards[c].ring.onehop = true;
            cards[c].ring.peer = true;
            cards[c].ring.hier_mode = hmode;
        }
        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(c), "set");
            RingMoe m{};
            if (use_moe) { m.part = cards[c].part; m.topw = cards[c].topw; m.logits = cards[c].logits; }
            ring_sum(cards[c].ring, cards[c].x, T, cards[c].d_tag, 0, cards[c].st, m);
        }
        std::vector<float> hout[NCARD];
        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(c), "set");
            ck(cudaStreamSynchronize(cards[c].st), "sync");
            unsigned err = 0;
            ck(cudaMemcpy(&err, cards[c].ring.err, sizeof(unsigned), cudaMemcpyDeviceToHost), "err");
            if (err != 0) {
                std::fprintf(stderr, "FAIL [%s T=%d moe=%d]: card %d err=%u\n", name, T, (int) use_moe, c, err);
                std::exit(1);
            }
            hout[c].resize((size_t) T * N);
            ck(cudaMemcpy(hout[c].data(), cards[c].x, (size_t) T * N * sizeof(float), cudaMemcpyDeviceToHost), "out");
        }
        int cross_card_diff = 0;
        int ref_diff = 0;
        float max_abs_diff = 0.f;
        const int p0 = 0, p1 = pix_peer[0], q0 = pxb_peer[0], q1 = pix_peer[q0];
        for (int idx = 0; idx < T * N; ++idx) {
            for (int c = 1; c < NCARD; ++c) {
                if (f2u(hout[c][idx]) != f2u(hout[0][idx])) ++cross_card_diff;
            }
            float ref = 0.f;
            if (f32 && NCARD == 4) {
                ref = (eff_in[p0][idx] + eff_in[p1][idx]) + (eff_in[q0][idx] + eff_in[q1][idx]);
            } else if (f32) {
                for (int c = 0; c < NCARD; ++c) ref = (c == 0) ? eff_in[c][idx] : (ref + eff_in[c][idx]);
            } else {
                for (int c = 0; c < NCARD; ++c) {
                    const float v = host_f16_rt(eff_in[c][idx]);
                    ref = (c == 0) ? v : (ref + v);
                }
            }
            const float ad = std::fabs(hout[0][idx] - ref);
            if (ad > max_abs_diff) max_abs_diff = ad;
            if (f2u(hout[0][idx]) != f2u(ref)) ++ref_diff;
        }
        if (cross_card_diff != 0 || ref_diff != 0) {
            std::fprintf(stderr, "FAIL [%s T=%d moe=%d]: cross_card_diff=%d ref_diff=%d max_abs=%.3e\n",
                         name, T, (int) use_moe, cross_card_diff, ref_diff, max_abs_diff);
            std::exit(1);
        }
    };

    for (int T : Ts) {
        run_parity_case("mg01_f32_flat", true, 0, false, T);
        run_parity_case("mg01_f32_flat", true, 0, true, T);
        run_parity_case("mg01_f16_xor", false, 0, false, T);
        run_parity_case("mg01_f16_xor", false, 0, true, T);
        if constexpr (NCARD == 4) {
            run_parity_case("mg01_f32_hier3", true, 2, false, T);
            run_parity_case("mg01_f32_hier3", true, 2, true, T);
            run_parity_case("mg01_f32_auto", true, -1, false, T);
        }
    }
    std::printf("PASS: 0-ULP bit-exact parity across ALL T={1,2,3,4,7,8,16}, Direct + MoE-fused, FP32 + FP16!\n");

    // ------------------------------------------------------------------
    // 2. 2000-Iteration PTX 8.x Memory-Model Stress Test
    // ------------------------------------------------------------------
    std::printf("\n--- 2. 2000-Iteration PTX Memory-Model Stress Test ---\n");
    const int stress_Ts[] = {1, 2, 4, 7, 8, 16};
    const int STRESS_ITERS = 2000;
    auto run_stress = [&](const char* name, bool f32, int hmode, int check_mode, int T) -> bool {
        clear_all_rings(cards);
        tag_base += 16;
        const int p0 = 0, p1 = pix_peer[0], q0 = pxb_peer[0], q1 = pix_peer[q0];
        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(c), "set");
            ck(cudaMemset(cards[c].d_bad, 0, sizeof(unsigned)), "bad");
            ck(cudaMemset(cards[c].d_info, 0, 4 * sizeof(MismatchInfo)), "info");
            cards[c].ring.f32 = f32;
            cards[c].ring.onehop = true;
            cards[c].ring.peer = true;
            cards[c].ring.hier_mode = hmode;
        }
        const int nblk_fc = (T * N + 255) / 256;
        for (int it = 0; it < STRESS_ITERS; ++it) {
            const int call = it % 200;
            if (call == 0) {
                ++tag_base;
                for (int c = 0; c < NCARD; ++c) {
                    ck(cudaSetDevice(c), "set");
                    ck(cudaMemcpyAsync(cards[c].d_tag, &tag_base, sizeof(unsigned), cudaMemcpyHostToDevice, cards[c].st), "tag");
                }
            }
            for (int c = 0; c < NCARD; ++c) {
                ck(cudaSetDevice(c), "set");
                k_fill_iter<<<nblk_fc, 256, 0, cards[c].st>>>(cards[c].x, T, (unsigned) (it + 1), c, !f32);
                ring_sum(cards[c].ring, cards[c].x, T, cards[c].d_tag, call, cards[c].st);
                k_check_iter<<<nblk_fc, 256, 0, cards[c].st>>>(cards[c].x, T, (unsigned) (it + 1), c, check_mode, p0, p1, q0, q1, cards[c].d_bad, cards[c].d_info);
            }
        }
        bool ok = true;
        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(c), "set");
            ck(cudaStreamSynchronize(cards[c].st), "sync");
            unsigned bad = 0, err = 0;
            ck(cudaMemcpy(&bad, cards[c].d_bad, sizeof(unsigned), cudaMemcpyDeviceToHost), "bad");
            ck(cudaMemcpy(&err, cards[c].ring.err, sizeof(unsigned), cudaMemcpyDeviceToHost), "err");
            if (bad != 0 || err != 0) {
                ok = false;
                std::printf("FAIL STRESS [%s T=%d]: card %d bad=%u err=%u\n", name, T, c, bad, err);
                MismatchInfo hi[4]{};
                ck(cudaMemcpy(hi, cards[c].d_info, sizeof(hi), cudaMemcpyDeviceToHost), "info");
                const unsigned nshow = bad < 4u ? bad : 4u;
                for (unsigned k = 0; k < nshow; ++k) {
                    const float peer_got = hi[k].got - hi[k].my_v;
                    std::printf("  mismatch[%u]: iter=%u idx=%d got=%.6f exp=%.6f | my=%.6f peer_got=%.6f (cur=%.6f m1=%.6f m2=%.6f p1=%.6f)\n",
                                k, hi[k].iter, hi[k].idx, hi[k].got, hi[k].exp_v, hi[k].my_v,
                                peer_got, hi[k].peer_cur, hi[k].peer_m1, hi[k].peer_m2, hi[k].peer_p1);
                }
            }
        }
        return ok;
    };
    for (int T : stress_Ts) {
        if (!run_stress("f32_flat", true, 0, 0, T)) return 1;
        if (!run_stress("f16_xor", false, 0, 1, T)) return 1;
        if constexpr (NCARD == 4) {
            if (!run_stress("f32_hier3", true, 2, 2, T)) return 1;
        }
    }
    std::printf("PASS: %d iters x %zu shapes x %d modes = 0 mismatches, 0 timeouts!\n",
                STRESS_ITERS, sizeof(stress_Ts) / sizeof(stress_Ts[0]), NCARD == 4 ? 3 : 2);

    // ------------------------------------------------------------------
    // 3. High-Precision A/B Latency Microbenchmark (CUDA Graph, 200 calls x 10 replays = 2000 iters)
    // ------------------------------------------------------------------
    std::printf("\n--- 3. A/B Latency Microbenchmark (us/reduce, CUDA Graph 200x10 = 2000 iters) ---\n");
    if constexpr (NCARD == 4) {
        std::printf("%4s | %11s | %11s | %11s | %11s | %11s | %11s | %9s | %9s\n",
                    "T", "host_f32", "mg01_f32_fl", "mg01_f32_h3", "mg01_f32_au", "base_f16_v2", "mg01_f16", "f32_x", "f16_x");
    } else {
        std::printf("%4s | %11s | %11s | %11s | %11s | %9s | %9s\n",
                    "T", "host_f32", "mg01_f32", "base_f16_v2", "mg01_f16", "f32_x", "f16_x");
    }

    auto bench_mode = [&](int T, int which) -> double {
        // which: 0=host_f32, 1=mg01_f32_flat, 2=mg01_f32_hier3, 3=mg01_f32_auto, 4=base_f16_v2, 5=mg01_f16
        clear_all_rings(cards);
        const int NGRAPH = 200;
        const int WARMUP = 2;
        const int REPS = 10;
        tag_base += 4;
        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(c), "set");
            ck(cudaMemset(cards[c].x, 0, (size_t) T * N * sizeof(float)), "zero x");
            ck(cudaDeviceSynchronize(), "sync");
            cards[c].ring.f32 = (which <= 3);
            cards[c].ring.onehop = (which >= 1);
            cards[c].ring.peer = (which >= 1);
            cards[c].ring.hier_mode = (which == 2) ? 2 : ((which == 3) ? -1 : 0);
        }

        // Capture a 200-call graph per card (alternating call 0..199 -> alternating set 0/1)
        cudaGraph_t graphs[NCARD]{};
        cudaGraphExec_t execs[NCARD]{};
        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(c), "set");
            ck(cudaStreamBeginCapture(cards[c].st, cudaStreamCaptureModeThreadLocal), "begin cap");
            for (int call = 0; call < NGRAPH; ++call) {
                if (which == 4) {
                    launch_base_v2(cards[c].ring, cards[c].x, T, cards[c].d_tag, call, cards[c].st);
                } else {
                    ring_sum(cards[c].ring, cards[c].x, T, cards[c].d_tag, call, cards[c].st);
                }
            }
            ck(cudaStreamEndCapture(cards[c].st, &graphs[c]), "end cap");
            ck(cudaGraphInstantiate(&execs[c], graphs[c], nullptr, nullptr, 0), "inst");
        }

        for (int w = 0; w < WARMUP; ++w) {
            ++tag_base;
            for (int c = 0; c < NCARD; ++c) {
                ck(cudaSetDevice(c), "set");
                ck(cudaMemcpyAsync(cards[c].d_tag, &tag_base, sizeof(unsigned), cudaMemcpyHostToDevice, cards[c].st), "tag");
            }
            for (int c = 0; c < NCARD; ++c) {
                ck(cudaSetDevice(c), "set");
                ck(cudaGraphLaunch(execs[c], cards[c].st), "launch");
            }
            for (int c = 0; c < NCARD; ++c) {
                ck(cudaSetDevice(c), "set");
                ck(cudaStreamSynchronize(cards[c].st), "sync");
            }
        }

        double total_us = 0.0;
        for (int r = 0; r < REPS; ++r) {
            ++tag_base;
            for (int c = 0; c < NCARD; ++c) {
                ck(cudaSetDevice(c), "set");
                ck(cudaMemcpy(cards[c].d_tag, &tag_base, sizeof(unsigned), cudaMemcpyHostToDevice), "tag");
            }
            for (int c = 0; c < NCARD; ++c) {
                ck(cudaSetDevice(c), "set");
                ck(cudaDeviceSynchronize(), "pre sync");
            }
            const auto t0 = std::chrono::steady_clock::now();
            for (int c = 0; c < NCARD; ++c) {
                ck(cudaSetDevice(c), "set");
                ck(cudaGraphLaunch(execs[c], cards[c].st), "launch");
            }
            for (int c = 0; c < NCARD; ++c) {
                ck(cudaSetDevice(c), "set");
                ck(cudaStreamSynchronize(cards[c].st), "sync");
            }
            const auto t1 = std::chrono::steady_clock::now();
            total_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
        }

        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(c), "set");
            unsigned err = 0;
            ck(cudaMemcpy(&err, cards[c].ring.err, sizeof(unsigned), cudaMemcpyDeviceToHost), "err");
            if (err & 1u) {
                std::fprintf(stderr, "FAIL BENCH timeout T=%d which=%d card=%d\n", T, which, c);
                std::exit(1);
            }
            cudaGraphExecDestroy(execs[c]);
            cudaGraphDestroy(graphs[c]);
        }
        return total_us / (double) (REPS * NGRAPH);
    };

    for (int T : Ts) {
        const double t_host_f32 = bench_mode(T, 0);
        const double t_f32_flat = bench_mode(T, 1);
        const double t_base_f16 = bench_mode(T, 4);
        const double t_mg01_f16 = bench_mode(T, 5);
        if constexpr (NCARD == 4) {
            const double t_f32_h3 = bench_mode(T, 2);
            const double t_f32_au = bench_mode(T, 3);
            std::printf("%4d | %8.2f us | %8.2f us | %8.2f us | %8.2f us | %8.2f us | %8.2f us | %7.2fx | %7.2fx\n",
                        T, t_host_f32, t_f32_flat, t_f32_h3, t_f32_au, t_base_f16, t_mg01_f16,
                        t_host_f32 / t_f32_au, t_base_f16 / t_mg01_f16);
        } else {
            std::printf("%4d | %8.2f us | %8.2f us | %8.2f us | %8.2f us | %7.2fx | %7.2fx\n",
                        T, t_host_f32, t_f32_flat, t_base_f16, t_mg01_f16,
                        t_host_f32 / t_f32_flat, t_base_f16 / t_mg01_f16);
        }
    }

    for (int c = 0; c < NCARD; ++c) {
        ck(cudaSetDevice(c), "set");
        cudaFreeHost(cards[c].ring.in);
        cudaFreeHost(cards[c].ring.ag);
        slender::kernels::slender_cuda_peer_free(cards[c].ring.pk);
        cudaFree(cards[c].ring.err);
        cudaFree(cards[c].x);
        cudaFree(cards[c].part);
        cudaFree(cards[c].topw);
        cudaFree(cards[c].logits);
        cudaFree(cards[c].d_tag);
        cudaFree(cards[c].d_bad);
        cudaStreamDestroy(cards[c].st);
    }
    std::printf("\nALL MG01 NCARD=%d TESTS PASSED!\n", NCARD);
    return 0;
}
