// src/models/gemma4/g4_kv.hpp - the KV cache of Gemma 4 26B-A4B (MM2b-3, G1a).
//
// Two shapes, because the model has two kinds of layer:
//
//   sliding (25 layers)  8 KV heads x 256, a ring of `window` (1024) cells.  A cell is a position modulo the window, so
//                        the ring needs no copy when it wraps; a row reads [pos-window+1, pos] through it.
//   global  (5 layers)   2 KV heads x 512, one cell per position, and `attention_k_eq_v`: there is no attn_v tensor at
//                        all.  The stored value IS the normed k projection (V = K before key-norm/RoPE), so the cache
//                        holds one tensor per position and K is derived from it when read: K = rope(V * k_norm).  That
//                        is what makes the 5 global layers cost 2 x 512 values per position, not 4 x 512.
//
// Three element types: fp32 (the exactness lane - g4ref's own cache, so E2 can be bit-identical), fp16, and unit-scale
// E4M3.  The fp8 lane is safe here for the reason basalt gives: every key and value in this model is RMS-normed before
// it is stored, so |k| and |v| stay in a few units and never approach E4M3's 448; one scale for the whole cache costs
// nothing (docs/precision/gemma4.md:54-55 in basalt).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#if defined(__CUDACC__) || defined(__HIPCC__)
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#endif

namespace slender::models::gemma4 {

enum class KvType : uint8_t { F32 = 0, F16 = 1, Fp8 = 2, Q8_0 = 3 };

/// Values per q8_0 block (ggml's QK8_0) and the bytes one block takes (an fp16 scale, then 32 int8 values).
inline constexpr int kQ8Block = 32;
inline constexpr size_t kQ8BlockBytes = 2 + kQ8Block;

/// Bytes of one stored element.
inline size_t kv_elem_bytes(KvType t) {
    return t == KvType::F32 ? 4 : (t == KvType::F16 ? 2 : 1);
}

/// Bytes one head row of `n` values takes: q8_0 is blocked (n/32 blocks of 34 bytes), everything else is `n` elements.
/// This is the ONE place the footprint comes from, so the budget line and the allocator cannot disagree.
inline size_t kv_row_bytes(KvType t, int n) {
    if (t == KvType::Q8_0) return (size_t) (n / kQ8Block) * kQ8BlockBytes;
    return (size_t) n * kv_elem_bytes(t);
}

/// The `--kv` spelling the engine, its driver and the runtime backend all accept.  `fp16` is the name the G1a gates use
/// (`--kv fp16` / `--kv fp8`), `q8_0` / `q8` / `int8` the int8 lane, and `f16` is kept as the spelling the earlier tools
/// were driven with; anything else is fp32.  Parsed in one place so the entry points cannot drift into a silent fallback.
inline KvType kv_from_name(const std::string& s) {
    if (s == "fp16" || s == "f16") return KvType::F16;
    if (s == "fp8" || s == "e4m3") return KvType::Fp8;
    if (s == "q8_0" || s == "q8" || s == "int8" || s == "i8") return KvType::Q8_0;
    return KvType::F32;
}

/// The canonical name (the log lines and the report use it).
inline const char* kv_name(KvType t) {
    return t == KvType::F32 ? "f32" : (t == KvType::F16 ? "fp16" : (t == KvType::Fp8 ? "fp8" : "q8_0"));
}

/// The cache of one layer, as the forward sees it.
struct G4KvLayer {
    int n_kv = 0;      // 8 sliding / 2 global
    int hd = 0;        // 256 / 512
    int cap = 0;       // cells per head (window for sliding, context for global)
    bool ring = false; // sliding: cell = pos % cap; global: cell = pos
    void* k = nullptr; // [n_kv][cap][kv_row_bytes(hd)]
    void* v = nullptr; // [n_kv][cap][kv_row_bytes(hd)]; null on the global layers (k_eq_v: V is k)
    KvType type = KvType::F32;
};

#if defined(__CUDACC__) || defined(__HIPCC__)
/// One stored element -> float.  These live in the header so the kernels of every file (attention, split/merge, the
/// MMA tile path and the parity harness) decode a cell the same way.
__device__ __forceinline__ float kv_get(KvType t, const void* base, size_t i) {
    if (t == KvType::F32) return ((const float*) base)[i];
    if (t == KvType::F16) return __half2float(((const __half*) base)[i]);
    if (t == KvType::Fp8)
        return __half2float(__nv_cvt_fp8_to_halfraw(((const __nv_fp8_storage_t*) base)[i], __NV_E4M3));
    const uint8_t* p = (const uint8_t*) base + (i / kQ8Block) * kQ8BlockBytes;
    const float d = __half2float(*(const __half*) p);
    return d * (float) ((const int8_t*) (p + 2))[i % kQ8Block];
}

__device__ __forceinline__ void kv_set(KvType t, void* base, size_t i, float x) {
    if (t == KvType::F32) {
        ((float*) base)[i] = x;
    } else if (t == KvType::F16) {
        ((__half*) base)[i] = __float2half_rn(x);
    } else if (t == KvType::Fp8) {
        ((__nv_fp8_storage_t*) base)[i] = __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
    } else {
        // A single tolerant write: the block's scale is kept when it still covers this value and widened (by a power of
        // two, so already-stored values scale exactly) when it does not.  The BULK writer, `k_store`, derives each
        // block's scale from the 32 values it holds - that is the real layout; this path is for probes.
        uint8_t* p = (uint8_t*) base + (i / kQ8Block) * kQ8BlockBytes;
        __half* pd = (__half*) p;
        const int j = (int) (i % kQ8Block);
        int8_t* q = (int8_t*) (p + 2);
        float d = __half2float(*pd);
        if (!(d > 0.0f)) d = 1e-8f;
        float r = x / d;
        while (r > 127.0f || r < -127.0f) {
            d *= 2.0f;
            r = x / d;
            for (int k = 0; k < kQ8Block; ++k) q[k] = (int8_t) lrintf((float) q[k] * 0.5f);
        }
        q[j] = (int8_t) lrintf(r);
        *pd = __float2half_rn(d);
    }
}
#endif

/// fp8 E4M3's largest finite value: the one thing a caller must keep a normed k/v under.
inline constexpr float kFp8Max = 448.0f;

}  // namespace slender::models::gemma4
