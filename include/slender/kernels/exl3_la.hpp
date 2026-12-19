// include/slender/kernels/exl3_la.hpp - 0-Extra-Byte Lane-Aligned EXL3 Super-Tile Layout (`EXL3-LA`).
//
// Lossless (0-ULP bit-exact, 0.00% byte overhead) in-memory permutation of EXL3 trellis matrices:
//   Legacy v8 layout:  [K/16, N/16, 4*bpw_x2] uint32_t (tile-major, big-endian bitstream across 32 lanes)
//   EXL3-LA layout:    [N/128, K/128, 8_nt, stripes] uint32_t (super-tile-major, Vector-SoA per warp)
//
// Inside each (nb, kb, nt_loc) unit covering 8 consecutive K-tiles (128 K elements x 16 N columns):
//   - Each lane t in [0, 31] owns 8 payloads of P = 4 * bpw_x2 bits each:
//       payload(t, kt_loc) = BIT[P*t .. P*(t+1) - 1] (MSB = BIT[P*t], LSB = BIT[P*(t+1) - 1]).
//   - All 8 payloads pack LSB-first into exactly `B = bpw_x2` uint32_t words `W[0..B-1]` per lane
//     (8 * 4 * B = 32 * B bits -> exact integer words/lane for BOTH even AND odd bpw_x2!).
//   - The 32 lanes' `W[0..B-1]` words are stored in 128-byte-aligned Vector-SoA warp stripes:
//       * n4 = B >> 2        stripes of uint4[32]    (512 B each -> 32/32 coalesced LDG.E.128)
//       * n2 = (B >> 1) & 1  stripe  of uint2[32]    (256 B      -> 32/32 coalesced LDG.E.64)
//       * n1 = B & 1         stripe  of uint32_t[32] (128 B      -> 32/32 coalesced LDG.E.32)
//   - Total size: (N/128) * (K/128) * 8 * (128 * B) = (K/16) * (N/16) * 16 * B = exl3_trellis_bytes(K, N, B).
//   - Decoding any tile on GPU needs ZERO dynamic shifts, ZERO SEL, and ONLY 1 SHFL/tile (bpw_x2 >= 4;
//     0.5 SHFL/tile at bpw_x2 == 4; 2 SHFL/tile at bpw_x2 <= 3 where wrap > 4*bpw_x2).
//
// Gated by `Exl3ExpertHeader::flags & kExl3FlagLaneAligned` and `SLENDER_EXL3_LA` / `SLENDER_EXL3_LA` (default 1).
#pragma once

#include "slender/kernels/exl3_common.hpp"
#include "slender/platform/slender_env.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>

#if defined(__CUDACC__) && !defined(__HIPCC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

namespace slender::kernels {

// ---------------------------------------------------------------------------
// Layout Geometry Helpers (Host + Device, 0 Extra Bytes)
// ---------------------------------------------------------------------------
/// Unit stride in uint32_t words for one (nb, kb, nt_loc) 8-K-tile unit (= 32 * bpw_x2).
SLENDER_EXL3_HD size_t exl3_la_unit_u32_words(int bpw_x2) noexcept {
    return 32u * static_cast<size_t>(bpw_x2);
}

/// Super-tile stride in uint32_t words for one (nb, kb) 128x128 super-tile (= 8 * 32 * bpw_x2 = 256 * bpw_x2).
SLENDER_EXL3_HD size_t exl3_la_supertile_u32_words(int bpw_x2) noexcept {
    return 256u * static_cast<size_t>(bpw_x2);
}

/// Offset in uint32_t words of unit (nb, kb, nt_loc) inside an EXL3-LA matrix with `n_kb = K / 128`.
SLENDER_EXL3_HD size_t exl3_la_unit_u32_offset(int nb, int kb, int nt_loc, int n_kb, int bpw_x2) noexcept {
    return ((static_cast<size_t>(nb) * static_cast<size_t>(n_kb) + static_cast<size_t>(kb)) * 8u +
            static_cast<size_t>(nt_loc)) *
           (32u * static_cast<size_t>(bpw_x2));
}

/// Offset in uint32_t words within a unit for word `w` in [0, bpw_x2) of `lane` in [0, 31].
SLENDER_EXL3_HD int exl3_la_word_in_unit(int w, int lane, int bpw_x2) noexcept {
    const int n4 = bpw_x2 >> 2;
    const int n2 = (bpw_x2 >> 1) & 1;
    const int w4 = n4 << 2;
    if (w < w4) {
        const int s = w >> 2;
        const int r = w & 3;
        return (s << 7) + (lane << 2) + r;
    }
    if (n2 != 0 && w < w4 + 2) {
        const int r = w - w4;
        return (n4 << 7) + (lane << 1) + r;
    }
    return (n4 << 7) + (n2 << 6) + lane;
}

/// Returns true if `SLENDER_EXL3_LA` / `SLENDER_EXL3_LA` is enabled (default ON; set =0 for A/B).
inline bool exl3_la_enabled() noexcept {
    static const bool on = [] {
        const char* v = slender::env_get("EXL3_LA");
        if (v == nullptr || v[0] == '\0') return true;
        return std::atoi(v) != 0;
    }();
    return on;
}

/// Fast host-side header check: returns true if `blob` starts with a valid v1 EXL3 header.
inline bool exl3_la_is_valid_blob_header(const void* blob, size_t bytes, Exl3ExpertHeader* out_hdr = nullptr) noexcept {
    if (blob == nullptr || bytes < sizeof(Exl3ExpertHeader)) return false;
    Exl3ExpertHeader hdr{};
    std::memcpy(&hdr, blob, sizeof(hdr));
    if (hdr.magic[0] != 'E' || hdr.magic[1] != 'X' || hdr.magic[2] != 'L' || hdr.magic[3] != '3') return false;
    if (hdr.version != kExl3HeaderVersion) return false;
    if (hdr.n_embd == 0u || hdr.n_ff == 0u || (hdr.n_embd % 128u) != 0u || (hdr.n_ff % 128u) != 0u) return false;
    if (hdr.total_bytes == 0u || static_cast<size_t>(hdr.total_bytes) > bytes) return false;
    for (int p = 0; p < 3; ++p) {
        if (hdr.bpw_x2[p] < 2u || hdr.bpw_x2[p] > 16u) return false;
    }
    if (out_hdr != nullptr) *out_hdr = hdr;
    return true;
}

// ---------------------------------------------------------------------------
// CPU Repack / Unpack API (src/kernels/cpu/exl3_la_cpu.cpp)
// ---------------------------------------------------------------------------
/// Repack one EXL3 matrix from legacy v8 [K/16, N/16, 4*bpw_x2] into EXL3-LA [N/128, K/128, 8_nt, stripes].
/// Supports `src_v8 == dst_la` (in-place via temporary buffer) or disjoint buffers.
bool exl3_la_repack_matrix_cpu(const uint16_t* src_v8, uint16_t* dst_la, int K, int N, int bpw_x2) noexcept;

/// Inverse unpack of one EXL3-LA matrix back to legacy v8 [K/16, N/16, 4*bpw_x2] (bit-exact round-trip).
bool exl3_la_unpack_matrix_cpu(const uint16_t* src_la, uint16_t* dst_v8, int K, int N, int bpw_x2) noexcept;

/// Repack an entire self-contained EXL3 expert blob from v8 to EXL3-LA (sets kExl3FlagLaneAligned).
/// If already lane-aligned, copies verbatim (or no-ops when src == dst).
bool exl3_la_repack_blob_cpu(const uint8_t* src_v8, uint8_t* dst_la, size_t nbytes) noexcept;

/// Inverse unpack of an entire EXL3-LA expert blob back to v8 (clears kExl3FlagLaneAligned).
bool exl3_la_unpack_blob_cpu(const uint8_t* src_la, uint8_t* dst_v8, size_t nbytes) noexcept;

/// Extract 16-bit trellis state at `idx` in [0, 256) from an EXL3-LA matrix for unit testing / CPU reference.
uint16_t exl3_la_extract_state_cpu(const uint32_t* mat_la_u32, int K, int N, int kt, int nt, int idx, int bpw_x2) noexcept;

// ---------------------------------------------------------------------------
// GPU Repack / Unpack API (src/kernels/cuda/exl3_la_repack.cu)
// ---------------------------------------------------------------------------
/// Out-of-place GPU repack of one EXL3 matrix (v8 -> EXL3-LA).
bool exl3_la_repack_matrix_gpu(const uint16_t* src_v8_dev, uint16_t* dst_la_dev,
                               int K, int N, int bpw_x2, void* stream) noexcept;

/// Out-of-place GPU inverse unpack of one EXL3 matrix (EXL3-LA -> v8).
bool exl3_la_unpack_matrix_gpu(const uint16_t* src_la_dev, uint16_t* dst_v8_dev,
                               int K, int N, int bpw_x2, void* stream) noexcept;

/// In-place GPU repack of a single EXL3 expert blob on `stream` (idempotent; skips non-EXL3 or already-LA).
bool exl3_la_repack_blob_inplace_gpu(uint8_t* blob_dev, size_t blob_bytes, void* stream) noexcept;

/// In-place GPU repack of a batch of device EXL3 expert blobs on `stream` (1 kernel launch, zero host sync).
bool exl3_la_repack_blobs_inplace_gpu(uint8_t* const* blobs_dev, const size_t* blob_bytes,
                                      size_t count, void* stream) noexcept;

/// Batch in-place GPU repack of all filled v8 EXL3 slots in an ExpertCache arena (1 kernel launch, <60 ms for 12 GB!).
/// `slot_offsets`: `n_slots + 1` byte offsets when sized, or nullptr when uniform (`uniform_stride` bytes/slot).
/// Allocates transient L2-resident scratch, repacks all v8 EXL3 slots, synchronizes `stream`, and frees scratch.
bool exl3_la_repack_cache_slots_gpu(uint8_t* base_dev, const uint64_t* slot_offsets,
                                    int64_t uniform_stride, int64_t n_slots, void* stream) noexcept;

/// Out-of-place GPU unpack of a single EXL3-LA blob to v8 (never mutates `src_dev`; safe while decode reads `src_dev`).
bool exl3_la_unpack_blob_to_dev_gpu(const uint8_t* src_dev, uint8_t* dst_dev,
                                    size_t blob_bytes, void* stream) noexcept;

/// Safe async D2H copy for evicted VRAM slots: unpacks any EXL3-LA blobs via a tiny device staging buffer
/// before D2H so host RAM always receives canonical v8 blobs (never mutates `dev_src`, zero host sync).
bool exl3_la_d2h_unpack_blobs_gpu(void* const* host_dst, const void* const* dev_src,
                                  const size_t* bytes, size_t count, void* stream) noexcept;

// ---------------------------------------------------------------------------
// CUDA Device Inline Primitives for EXL3-LA Load & Decode (sm_80+)
// ---------------------------------------------------------------------------
#if defined(__CUDACC__) && !defined(__HIPCC__)

namespace detail_la {

__device__ __forceinline__ uint4 la_ldg_cs_v4(const uint4* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ uint2 la_ldg_cs_v2(const uint2* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p));
    return v;
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ uint32_t la_ldg_cs_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ uint32_t la_mul1_hval_u16(uint32_t x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    uint32_t res;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(res) : "r"(x), "r"(0x01010101u), "r"(0x6400u));
    return res;
#else
    return 0x6400u + (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + (x >> 24);
#endif
}

template <int CB_ID>
__device__ __forceinline__ uint32_t la_decode_cb_pair(uint32_t s0, uint32_t s1, uint8_t rt_cb_id) {
    const uint8_t cb_id = (CB_ID >= 0) ? static_cast<uint8_t>(CB_ID) : rt_cb_id;
    if (cb_id == kExl3CbMul1) {
        const uint32_t d0 = la_mul1_hval_u16(s0 * kExl3Mul1Mult);
        const uint32_t d1 = la_mul1_hval_u16(s1 * kExl3Mul1Mult);
        const uint32_t hv_u32 = __byte_perm(d0, d1, 0x5410u);
        constexpr uint32_t kInvPack  = (static_cast<uint32_t>(kExl3Mul1KInvF16) << 16)  | kExl3Mul1KInvF16;
        constexpr uint32_t kBiasPack = (static_cast<uint32_t>(kExl3Mul1KBiasF16) << 16) | kExl3Mul1KBiasF16;
        __half2 hv, k_inv, k_bias;
        memcpy(&hv, &hv_u32, sizeof(hv));
        memcpy(&k_inv, &kInvPack, sizeof(k_inv));
        memcpy(&k_bias, &kBiasPack, sizeof(k_bias));
        const __half2 out = __hfma2(hv, k_inv, k_bias);
        uint32_t bits = 0u;
        memcpy(&bits, &out, sizeof(bits));
        return bits;
    }
    uint32_t x0 = (cb_id == kExl3CbMcg) ? (s0 * kExl3McgMult) : (s0 * kExl3Inst3Mult + kExl3Inst3Add);
    uint32_t x1 = (cb_id == kExl3CbMcg) ? (s1 * kExl3McgMult) : (s1 * kExl3Inst3Mult + kExl3Inst3Add);
    x0 = (x0 & 0x8FFF8FFFu) ^ 0x3B603B60u;
    x1 = (x1 & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const uint32_t lo_u32 = __byte_perm(x0, x1, 0x5410u);
    const uint32_t hi_u32 = __byte_perm(x0, x1, 0x7632u);
    __half2 lo, hi;
    memcpy(&lo, &lo_u32, sizeof(lo));
    memcpy(&hi, &hi_u32, sizeof(hi));
    const __half2 out = __hadd2(lo, hi);
    uint32_t bits = 0u;
    memcpy(&bits, &out, sizeof(bits));
    return bits;
}

// ---------------------------------------------------------------------------
// Single-Tile State Extractors from Lane-Aligned Bit-0 Payload(s)
//   - Zero dynamic shifts, zero SEL, 1 SHFL/tile for BPW_X2 >= 4!
//   - 0-ULP bit-exact to `exl3_extract_state` across all 3 codebooks.
// ---------------------------------------------------------------------------
template <int CB_ID>
__device__ __forceinline__ void la_decode_b3_tile(
    uint32_t p12, int prev1_lane, int prev2_lane, uint8_t rt_cb_id,
    uint32_t& bl0, uint32_t& bl1, uint32_t& br0, uint32_t& br1) {
    const uint32_t p = p12 & 0xFFFu;
    const uint32_t prev1 = __shfl_sync(0xFFFFFFFFu, p, prev1_lane);
    const uint32_t prev2 = __shfl_sync(0xFFFFFFFFu, p, prev2_lane);
    const uint32_t u = (prev2 << 24) | (prev1 << 12) | p;
    const uint32_t s0 = (u >> 11) & 0xFFFFu;
    const uint32_t s1 = (u >> 9) & 0xFFFFu;
    const uint32_t s2 = __byte_perm(u, 0u, 0x4421u);
    const uint32_t s3 = (u >> 6) & 0xFFFFu;
    const uint32_t s4 = (u >> 5) & 0xFFFFu;
    const uint32_t s5 = (u >> 3) & 0xFFFFu;
    const uint32_t s6 = (u >> 2) & 0xFFFFu;
    const uint32_t s7 = u & 0xFFFFu;
    bl0 = la_decode_cb_pair<CB_ID>(s0, s1, rt_cb_id);
    bl1 = la_decode_cb_pair<CB_ID>(s2, s3, rt_cb_id);
    br0 = la_decode_cb_pair<CB_ID>(s4, s5, rt_cb_id);
    br1 = la_decode_cb_pair<CB_ID>(s6, s7, rt_cb_id);
}

template <int CB_ID>
__device__ __forceinline__ void la_decode_b4_from_u32(
    uint32_t u, uint8_t rt_cb_id,
    uint32_t& bl0, uint32_t& bl1, uint32_t& br0, uint32_t& br1) {
    const uint32_t u2 = u >> 2;
    const uint32_t u4 = u >> 4;
    const uint32_t u6 = u >> 6;
    const uint32_t s0 = __byte_perm(u6, 0u, 0x4421u);
    const uint32_t s1 = __byte_perm(u4, 0u, 0x4421u);
    const uint32_t s2 = __byte_perm(u2, 0u, 0x4421u);
    const uint32_t s3 = __byte_perm(u,  0u, 0x4421u);
    const uint32_t s4 = u6 & 0xFFFFu;
    const uint32_t s5 = u4 & 0xFFFFu;
    const uint32_t s6 = u2 & 0xFFFFu;
    const uint32_t s7 = u  & 0xFFFFu;
    bl0 = la_decode_cb_pair<CB_ID>(s0, s1, rt_cb_id);
    bl1 = la_decode_cb_pair<CB_ID>(s2, s3, rt_cb_id);
    br0 = la_decode_cb_pair<CB_ID>(s4, s5, rt_cb_id);
    br1 = la_decode_cb_pair<CB_ID>(s6, s7, rt_cb_id);
}

template <int CB_ID>
__device__ __forceinline__ void la_decode_b5_tile(
    uint32_t p20_raw, int prev_lane, uint8_t rt_cb_id,
    uint32_t& bl0, uint32_t& bl1, uint32_t& br0, uint32_t& br1) {
    const uint32_t p20 = p20_raw & 0xFFFFFu;
    const uint32_t prev = __shfl_sync(0xFFFFFFFFu, p20, prev_lane);
    const uint32_t u_lo = (prev << 20) | p20;
    const uint32_t u_hi = prev >> 12;
    const uint32_t u5   = u_lo >> 5;
    const uint32_t u10  = __funnelshift_r(u_lo, u_hi, 10u);
    const uint32_t s0 = __byte_perm(u10, 0u, 0x4421u);
    const uint32_t s1 = (u_lo >> 15) & 0xFFFFu;
    const uint32_t s2 = __byte_perm(u5,  0u, 0x4421u);
    const uint32_t s3 = u10 & 0xFFFFu;
    const uint32_t s4 = __byte_perm(u_lo, 0u, 0x4421u);
    const uint32_t s5 = u5 & 0xFFFFu;
    const uint32_t s6 = (u_lo >> 3) & 0xFFFFu;
    const uint32_t s7 = u_lo & 0xFFFFu;
    bl0 = la_decode_cb_pair<CB_ID>(s0, s1, rt_cb_id);
    bl1 = la_decode_cb_pair<CB_ID>(s2, s3, rt_cb_id);
    br0 = la_decode_cb_pair<CB_ID>(s4, s5, rt_cb_id);
    br1 = la_decode_cb_pair<CB_ID>(s6, s7, rt_cb_id);
}

template <int CB_ID>
__device__ __forceinline__ void la_decode_b6_tile(
    uint32_t p24_raw, int prev_lane, uint8_t rt_cb_id,
    uint32_t& bl0, uint32_t& bl1, uint32_t& br0, uint32_t& br1) {
    const uint32_t prev = __shfl_sync(0xFFFFFFFFu, p24_raw, prev_lane);
    const uint32_t u_lo = __byte_perm(p24_raw, prev, 0x4210u);
    const uint32_t u_hi = prev >> 8;
    const uint32_t u12  = __funnelshift_r(u_lo, u_hi, 12u);
    const uint32_t s0 = (u12 >> 9) & 0xFFFFu;
    const uint32_t s1 = (u12 >> 6) & 0xFFFFu;
    const uint32_t s2 = (u12 >> 3) & 0xFFFFu;
    const uint32_t s3 = u12 & 0xFFFFu;
    const uint32_t s4 = (u_lo >> 9) & 0xFFFFu;
    const uint32_t s5 = (u_lo >> 6) & 0xFFFFu;
    const uint32_t s6 = (u_lo >> 3) & 0xFFFFu;
    const uint32_t s7 = u_lo & 0xFFFFu;
    bl0 = la_decode_cb_pair<CB_ID>(s0, s1, rt_cb_id);
    bl1 = la_decode_cb_pair<CB_ID>(s2, s3, rt_cb_id);
    br0 = la_decode_cb_pair<CB_ID>(s4, s5, rt_cb_id);
    br1 = la_decode_cb_pair<CB_ID>(s6, s7, rt_cb_id);
}

template <int CB_ID>
__device__ __forceinline__ void la_decode_b7_tile(
    uint32_t p28_raw, int prev_lane, uint8_t rt_cb_id,
    uint32_t& bl0, uint32_t& bl1, uint32_t& br0, uint32_t& br1) {
    const uint32_t p28 = p28_raw & 0x0FFFFFFFu;
    const uint32_t prev = __shfl_sync(0xFFFFFFFFu, p28, prev_lane);
    const uint32_t u_lo = (prev << 28) | p28;
    const uint32_t u_hi = prev >> 4;
    const uint32_t u18  = __funnelshift_r(u_lo, u_hi, 18u);
    const uint32_t s0 = (u18 >> 7) & 0xFFFFu;
    const uint32_t s1 = (u18 >> 3) & 0xFFFFu;
    const uint32_t s2 = u18 & 0xFFFFu;
    const uint32_t s3 = (u_lo >> 14) & 0xFFFFu;
    const uint32_t s4 = (u_lo >> 11) & 0xFFFFu;
    const uint32_t s5 = (u_lo >> 7) & 0xFFFFu;
    const uint32_t s6 = (u_lo >> 4) & 0xFFFFu;
    const uint32_t s7 = u_lo & 0xFFFFu;
    bl0 = la_decode_cb_pair<CB_ID>(s0, s1, rt_cb_id);
    bl1 = la_decode_cb_pair<CB_ID>(s2, s3, rt_cb_id);
    br0 = la_decode_cb_pair<CB_ID>(s4, s5, rt_cb_id);
    br1 = la_decode_cb_pair<CB_ID>(s6, s7, rt_cb_id);
}

template <int CB_ID>
__device__ __forceinline__ void la_decode_b8_tile(
    uint32_t w, int prev_lane, uint8_t rt_cb_id,
    uint32_t& bl0, uint32_t& bl1, uint32_t& br0, uint32_t& br1) {
    const uint32_t w_prev = __shfl_sync(0xFFFFFFFFu, w, prev_lane);
    const uint32_t t0 = __funnelshift_r(w, w_prev, 20u);
    const uint32_t w4 = w >> 4;
    const uint32_t s0 = __byte_perm(t0, 0u, 0x4421u);
    const uint32_t s1 = (t0 >> 4) & 0xFFFFu;
    const uint32_t s2 = t0 & 0xFFFFu;
    const uint32_t s3 = w >> 16;
    const uint32_t s4 = __byte_perm(w4, 0u, 0x4421u);
    const uint32_t s5 = __byte_perm(w,  0u, 0x4421u);
    const uint32_t s6 = w4 & 0xFFFFu;
    const uint32_t s7 = w  & 0xFFFFu;
    bl0 = la_decode_cb_pair<CB_ID>(s0, s1, rt_cb_id);
    bl1 = la_decode_cb_pair<CB_ID>(s2, s3, rt_cb_id);
    br0 = la_decode_cb_pair<CB_ID>(s4, s5, rt_cb_id);
    br1 = la_decode_cb_pair<CB_ID>(s6, s7, rt_cb_id);
}

template <int CB_ID>
__device__ __forceinline__ void la_decode_b9_tile(
    uint32_t lo32, uint32_t hi4_raw, int prev_lane, uint8_t rt_cb_id,
    uint32_t& bl0, uint32_t& bl1, uint32_t& br0, uint32_t& br1) {
    const uint32_t prev = __shfl_sync(0xFFFFFFFFu, lo32, prev_lane);
    const uint32_t u_hi = (prev << 4) | (hi4_raw & 0xFu);
    const uint32_t u18  = __funnelshift_r(lo32, u_hi, 18u);
    const uint32_t s0 = u_hi & 0xFFFFu;
    const uint32_t s1 = (u18 >> 9) & 0xFFFFu;
    const uint32_t s2 = (u18 >> 5) & 0xFFFFu;
    const uint32_t s3 = u18 & 0xFFFFu;
    const uint32_t s4 = (lo32 >> 14) & 0xFFFFu;
    const uint32_t s5 = (lo32 >> 9) & 0xFFFFu;
    const uint32_t s6 = (lo32 >> 5) & 0xFFFFu;
    const uint32_t s7 = lo32 & 0xFFFFu;
    bl0 = la_decode_cb_pair<CB_ID>(s0, s1, rt_cb_id);
    bl1 = la_decode_cb_pair<CB_ID>(s2, s3, rt_cb_id);
    br0 = la_decode_cb_pair<CB_ID>(s4, s5, rt_cb_id);
    br1 = la_decode_cb_pair<CB_ID>(s6, s7, rt_cb_id);
}

template <int CB_ID>
__device__ __forceinline__ void la_decode_b10_tile(
    uint32_t lo32, uint32_t hi8_raw, int prev_lane, uint8_t rt_cb_id,
    uint32_t& bl0, uint32_t& bl1, uint32_t& br0, uint32_t& br1) {
    const uint32_t prev = __shfl_sync(0xFFFFFFFFu, lo32, prev_lane);
    const uint32_t u_hi = (prev << 8) | (hi8_raw & 0xFFu);
    const uint32_t u20  = __funnelshift_r(lo32, u_hi, 20u);
    const uint32_t s0 = (u_hi >> 3) & 0xFFFFu;
    const uint32_t s1 = (u20 >> 10) & 0xFFFFu;
    const uint32_t s2 = (u20 >> 5) & 0xFFFFu;
    const uint32_t s3 = u20 & 0xFFFFu;
    const uint32_t s4 = (lo32 >> 15) & 0xFFFFu;
    const uint32_t s5 = (lo32 >> 10) & 0xFFFFu;
    const uint32_t s6 = (lo32 >> 5) & 0xFFFFu;
    const uint32_t s7 = lo32 & 0xFFFFu;
    bl0 = la_decode_cb_pair<CB_ID>(s0, s1, rt_cb_id);
    bl1 = la_decode_cb_pair<CB_ID>(s2, s3, rt_cb_id);
    br0 = la_decode_cb_pair<CB_ID>(s4, s5, rt_cb_id);
    br1 = la_decode_cb_pair<CB_ID>(s6, s7, rt_cb_id);
}

template <int CB_ID>
__device__ __forceinline__ void la_decode_b12_tile(
    uint32_t lo32, uint32_t hi16_raw, int prev_lane, uint8_t rt_cb_id,
    uint32_t& bl0, uint32_t& bl1, uint32_t& br0, uint32_t& br1) {
    const uint32_t prev = __shfl_sync(0xFFFFFFFFu, lo32, prev_lane);
    const uint32_t u_hi = __byte_perm(hi16_raw, prev, 0x5410u);
    const uint32_t u18  = __funnelshift_r(lo32, u_hi, 18u);
    const uint32_t s0 = (u_hi >> 10) & 0xFFFFu;
    const uint32_t s1 = (u_hi >> 4) & 0xFFFFu;
    const uint32_t s2 = (u18 >> 12) & 0xFFFFu;
    const uint32_t s3 = (u18 >> 6) & 0xFFFFu;
    const uint32_t s4 = u18 & 0xFFFFu;
    const uint32_t s5 = (lo32 >> 12) & 0xFFFFu;
    const uint32_t s6 = (lo32 >> 6) & 0xFFFFu;
    const uint32_t s7 = lo32 & 0xFFFFu;
    bl0 = la_decode_cb_pair<CB_ID>(s0, s1, rt_cb_id);
    bl1 = la_decode_cb_pair<CB_ID>(s2, s3, rt_cb_id);
    br0 = la_decode_cb_pair<CB_ID>(s4, s5, rt_cb_id);
    br1 = la_decode_cb_pair<CB_ID>(s6, s7, rt_cb_id);
}

/// Generic single-tile EXL3-LA loader + decoder for ANY bpw_x2 in [2..16] and ALL 3 codebooks.
/// Reads only the 1..3 uint32 words of `unit_u32` needed for `kt_loc` in [0, 7] (coalesced per stripe!).
__device__ __forceinline__ void la_load_decode_tile_generic(
    const uint32_t* __restrict__ unit_u32,
    int kt_loc,
    int lane,
    int bpw_x2,
    uint8_t cb_id,
    uint32_t& bl0,
    uint32_t& bl1,
    uint32_t& br0,
    uint32_t& br1) {
    const int P = 4 * bpw_x2;
    const int bit_off = kt_loc * P;
    const int wi = bit_off >> 5;
    const int bo = bit_off & 31;

    const uint32_t w0 = __ldg(unit_u32 + exl3_la_word_in_unit(wi, lane, bpw_x2));
    const uint32_t w1 = (wi + 1 < bpw_x2) ? __ldg(unit_u32 + exl3_la_word_in_unit(wi + 1, lane, bpw_x2)) : 0u;
    const uint32_t w2 = (wi + 2 < bpw_x2) ? __ldg(unit_u32 + exl3_la_word_in_unit(wi + 2, lane, bpw_x2)) : 0u;

    uint32_t p_lo = (bo == 0) ? w0 : __funnelshift_r(w0, w1, static_cast<uint32_t>(bo));
    uint32_t p_hi = (P <= 32) ? 0u : ((bo == 0) ? w1 : __funnelshift_r(w1, w2, static_cast<uint32_t>(bo)));
    if (P < 32) {
        p_lo &= (1u << P) - 1u;
    } else if (P > 32 && P < 64) {
        p_hi &= (1u << (P - 32)) - 1u;
    }

    const uint32_t prev1 = __shfl_sync(0xFFFFFFFFu, p_lo, (lane - 1) & 31);
    const uint32_t prev2 = (P < 16) ? __shfl_sync(0xFFFFFFFFu, p_lo, (lane - 2) & 31) : 0u;

    uint32_t v0 = 0u, v1 = 0u, v2 = 0u;
    if (P <= 32) {
        const uint32_t prev_c = (P < 16) ? ((prev2 << P) | prev1) : prev1;
        v0 = p_lo | ((P < 32) ? (prev_c << P) : 0u);
        v1 = (P < 32) ? (prev_c >> (32 - P)) : prev_c;
        v2 = 0u;
    } else {
        const int q = P - 32;
        v0 = p_lo;
        v1 = p_hi | ((q < 32) ? (prev1 << q) : 0u);
        v2 = (q < 32) ? (prev1 >> (32 - q)) : prev1;
    }

    auto extract_s = [&](int j) -> uint32_t {
        const int rel_b1 = (j >> 1) * bpw_x2 + ((j & 1) ? bpw_x2 : (bpw_x2 >> 1));
        const int off = P - rel_b1;  // bit offset from LSB of (v2:v1:v0)
        const int wi_s = off >> 5;
        const uint32_t sh = static_cast<uint32_t>(off & 31);
        if (wi_s == 0) return __funnelshift_r(v0, v1, sh) & 0xFFFFu;
        if (wi_s == 1) return __funnelshift_r(v1, v2, sh) & 0xFFFFu;
        return (v2 >> sh) & 0xFFFFu;
    };

    bl0 = la_decode_cb_pair<-1>(extract_s(0), extract_s(1), cb_id);
    bl1 = la_decode_cb_pair<-1>(extract_s(2), extract_s(3), cb_id);
    br0 = la_decode_cb_pair<-1>(extract_s(4), extract_s(5), cb_id);
    br1 = la_decode_cb_pair<-1>(extract_s(6), extract_s(7), cb_id);
}

}  // namespace detail_la

#endif  // defined(__CUDACC__) && !defined(__HIPCC__)

}  // namespace slender::kernels
