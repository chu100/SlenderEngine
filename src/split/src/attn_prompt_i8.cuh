// Lossless L2-native transposed 1Q INT8 prompt attention (included by kernels.cu right after attn_prompt.cuh).
// Replaces the old 216 B stack-spilling k_pf_attn_i8 with Pillar 03's zero-spill 3-term signed radix-256 IMMA
// wheel (ap_wheel_q8_run: 128 threads, 26.2 KiB SMEM -> 3 CTAs/SM, 0 B STACK / 0 B LOCAL, ~7.15e-7 vs FP64).
#if !FNX_HIP
namespace {

constexpr int AI_THREADS = 128;
#if FNX_ARCH >= 80
using AiSmem = ApSmemQ8;
#else
struct AiSmem { unsigned char pad[16]; };
#endif

template <bool HSHARD = false>
__global__ void __launch_bounds__(AI_THREADS, 3) k_pf_attn_i8(const float* __restrict__ qg, const __half* __restrict__ kc,
                                                              const __half* __restrict__ vc, KvPages g, const int* __restrict__ pos0p,
                                                              const int* __restrict__ cells, const int* __restrict__ n_cells,
                                                              int card, int C, int r0, float* __restrict__ part) {
#if FNX_ARCH >= 80 && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
    extern __shared__ __align__(16) unsigned char ai_raw[];
    AiSmem& S = *reinterpret_cast<AiSmem*>(ai_raw);
    ap_wheel_q8_run<HSHARD>(S, qg, kc, vc, g, pos0p, cells, n_cells, card, C, r0, part);
#else
    (void) qg; (void) kc; (void) vc; (void) g; (void) pos0p; (void) cells; (void) n_cells;
    (void) card; (void) C; (void) r0; (void) part;
    __trap();   // guarded by card_cap(dev).has_imma_s8() on host
#endif
}

}  // namespace
#endif
