// src/kernels/cpu/exl3_la_cpu.cpp - 0-ULP bit-exact CPU repack & inverse unpack helpers
// for the 0-extra-byte lane-aligned EXL3 super-tile layout (`EXL3-LA`).
//
// Portable C++20 (Linux GCC/Clang, Windows MSVC 14.44, aarch64). Zero SIMD dependency.
#include "slender/kernels/exl3_la.hpp"

#include <cstring>
#include <vector>

namespace slender::kernels {
namespace {

inline uint64_t extract_v8_lane_payload(const uint32_t* tile_u32, int lane, int bpw_x2) noexcept {
    const int W = 4 * bpw_x2;
    const int P = 4 * bpw_x2;  // bits per lane in one 16x16 tile
    const int b_start = P * lane;
    const int w0 = b_start >> 5;
    const int s  = b_start & 31;

    const uint32_t a0 = tile_u32[w0];
    const uint32_t a1 = (w0 + 1 < W) ? tile_u32[w0 + 1] : 0u;
    const uint32_t a2 = (w0 + 2 < W) ? tile_u32[w0 + 2] : 0u;

    const uint32_t hi32 = (s == 0) ? a0 : ((a0 << s) | (a1 >> (32 - s)));
    const uint32_t lo32 = (s == 0) ? a1 : ((a1 << s) | (a2 >> (32 - s)));
    const uint64_t win64 = (static_cast<uint64_t>(hi32) << 32) | static_cast<uint64_t>(lo32);
    return win64 >> (64 - P);
}

inline void insert_v8_lane_payload(uint32_t* tile_u32, int lane, int bpw_x2, uint64_t payload) noexcept {
    const int W = 4 * bpw_x2;
    const int P = 4 * bpw_x2;
    const int b_start = P * lane;
    const int w0 = b_start >> 5;
    const int s  = b_start & 31;

    const uint64_t aligned = payload << (64 - P);
    const uint32_t top32 = static_cast<uint32_t>(aligned >> 32);
    const uint32_t bot32 = static_cast<uint32_t>(aligned & 0xFFFFFFFFull);

    tile_u32[w0] |= (top32 >> s);
    if (w0 + 1 < W) {
        tile_u32[w0 + 1] |= (s == 0) ? bot32 : ((top32 << (32 - s)) | (bot32 >> s));
    }
    if (w0 + 2 < W && s > 0) {
        tile_u32[w0 + 2] |= (bot32 << (32 - s));
    }
}

inline uint64_t extract_la_lane_payload(const uint32_t* unit_u32, int kt_loc, int lane, int bpw_x2) noexcept {
    const int P = 4 * bpw_x2;
    const int bit_off = kt_loc * P;
    const int wi = bit_off >> 5;
    const int bo = bit_off & 31;

    const uint32_t w0 = unit_u32[exl3_la_word_in_unit(wi, lane, bpw_x2)];
    const uint32_t w1 = (wi + 1 < bpw_x2) ? unit_u32[exl3_la_word_in_unit(wi + 1, lane, bpw_x2)] : 0u;
    const uint32_t w2 = (wi + 2 < bpw_x2) ? unit_u32[exl3_la_word_in_unit(wi + 2, lane, bpw_x2)] : 0u;

    const uint32_t lo32 = (bo == 0) ? w0 : ((w0 >> bo) | (w1 << (32 - bo)));
    const uint32_t hi32 = (bo == 0) ? w1 : ((w1 >> bo) | (w2 << (32 - bo)));
    uint64_t p = (static_cast<uint64_t>(hi32) << 32) | static_cast<uint64_t>(lo32);
    if (P < 64) {
        p &= (1ull << P) - 1ull;
    }
    return p;
}

}  // namespace

bool exl3_la_repack_matrix_cpu(const uint16_t* src_v8, uint16_t* dst_la, int K, int N, int bpw_x2) noexcept {
    if (src_v8 == nullptr || dst_la == nullptr) return false;
    if (K <= 0 || N <= 0 || (K % 128) != 0 || (N % 128) != 0 || bpw_x2 < 2 || bpw_x2 > 16) return false;

    const size_t total_bytes = exl3_trellis_bytes(K, N, bpw_x2);
    std::vector<uint32_t> tmp;
    const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(src_v8);
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst_la);
    if (src_v8 == dst_la) {
        tmp.resize(total_bytes / sizeof(uint32_t));
        std::memcpy(tmp.data(), src_u32, total_bytes);
        src_u32 = tmp.data();
    }

    const int n_nb = N >> 7;
    const int n_kb = K >> 7;
    const int n_nt = N >> 4;
    const int W = 4 * bpw_x2;
    const int P = 4 * bpw_x2;

    uint32_t lane_words[16];
    for (int nb = 0; nb < n_nb; ++nb) {
        for (int kb = 0; kb < n_kb; ++kb) {
            for (int nt_loc = 0; nt_loc < 8; ++nt_loc) {
                const int nt = (nb << 3) + nt_loc;
                uint32_t* unit_u32 = dst_u32 + exl3_la_unit_u32_offset(nb, kb, nt_loc, n_kb, bpw_x2);

                for (int lane = 0; lane < 32; ++lane) {
                    for (int w = 0; w < bpw_x2; ++w) lane_words[w] = 0u;
                    for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
                        const int kt = (kb << 3) + kt_loc;
                        const uint32_t* tile_u32 = src_u32 +
                            (static_cast<size_t>(kt) * static_cast<size_t>(n_nt) + static_cast<size_t>(nt)) *
                            static_cast<size_t>(W);
                        const uint64_t p = extract_v8_lane_payload(tile_u32, lane, bpw_x2);
                        const int bit_off = kt_loc * P;
                        const int wi = bit_off >> 5;
                        const int bo = bit_off & 31;
                        lane_words[wi] |= static_cast<uint32_t>(p << bo);
                        if (bo + P > 32) {
                            lane_words[wi + 1] |= static_cast<uint32_t>(p >> (32 - bo));
                        }
                        if (bo + P > 64) {
                            lane_words[wi + 2] |= static_cast<uint32_t>(p >> (64 - bo));
                        }
                    }
                    for (int w = 0; w < bpw_x2; ++w) {
                        unit_u32[exl3_la_word_in_unit(w, lane, bpw_x2)] = lane_words[w];
                    }
                }
            }
        }
    }
    return true;
}

bool exl3_la_unpack_matrix_cpu(const uint16_t* src_la, uint16_t* dst_v8, int K, int N, int bpw_x2) noexcept {
    if (src_la == nullptr || dst_v8 == nullptr) return false;
    if (K <= 0 || N <= 0 || (K % 128) != 0 || (N % 128) != 0 || bpw_x2 < 2 || bpw_x2 > 16) return false;

    const size_t total_bytes = exl3_trellis_bytes(K, N, bpw_x2);
    std::vector<uint32_t> tmp;
    const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(src_la);
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst_v8);
    if (src_la == dst_v8) {
        tmp.resize(total_bytes / sizeof(uint32_t));
        std::memcpy(tmp.data(), src_u32, total_bytes);
        src_u32 = tmp.data();
    }
    std::memset(dst_u32, 0, total_bytes);

    const int n_nb = N >> 7;
    const int n_kb = K >> 7;
    const int n_nt = N >> 4;
    const int W = 4 * bpw_x2;

    for (int nb = 0; nb < n_nb; ++nb) {
        for (int kb = 0; kb < n_kb; ++kb) {
            for (int nt_loc = 0; nt_loc < 8; ++nt_loc) {
                const int nt = (nb << 3) + nt_loc;
                const uint32_t* unit_u32 = src_u32 + exl3_la_unit_u32_offset(nb, kb, nt_loc, n_kb, bpw_x2);
                for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
                    const int kt = (kb << 3) + kt_loc;
                    uint32_t* tile_u32 = dst_u32 +
                        (static_cast<size_t>(kt) * static_cast<size_t>(n_nt) + static_cast<size_t>(nt)) *
                        static_cast<size_t>(W);
                    for (int lane = 0; lane < 32; ++lane) {
                        const uint64_t p = extract_la_lane_payload(unit_u32, kt_loc, lane, bpw_x2);
                        insert_v8_lane_payload(tile_u32, lane, bpw_x2, p);
                    }
                }
            }
        }
    }
    return true;
}

bool exl3_la_repack_blob_cpu(const uint8_t* src_v8, uint8_t* dst_la, size_t nbytes) noexcept {
    Exl3ExpertHeader hdr{};
    if (!exl3_la_is_valid_blob_header(src_v8, nbytes, &hdr) || dst_la == nullptr) return false;
    if (src_v8 != dst_la) {
        std::memcpy(dst_la, src_v8, nbytes);
    }
    if ((hdr.flags & kExl3FlagLaneAligned) != 0u) return true;

    const int n_embd = static_cast<int>(hdr.n_embd);
    const int n_ff   = static_cast<int>(hdr.n_ff);
    const uint32_t offs[3] = {hdr.gate_off, hdr.up_off, hdr.down_off};
    const int ks[3]        = {n_embd, n_embd, n_ff};
    const int ns[3]        = {n_ff,   n_ff,   n_embd};

    for (int p = 0; p < 3; ++p) {
        const size_t tbytes = exl3_trellis_bytes(ks[p], ns[p], static_cast<int>(hdr.bpw_x2[p]));
        if (tbytes == 0u || static_cast<size_t>(offs[p]) + tbytes > nbytes) return false;
        if (!exl3_la_repack_matrix_cpu(reinterpret_cast<const uint16_t*>(src_v8 + offs[p]),
                                       reinterpret_cast<uint16_t*>(dst_la + offs[p]),
                                       ks[p], ns[p], static_cast<int>(hdr.bpw_x2[p]))) {
            return false;
        }
    }
    hdr.flags |= kExl3FlagLaneAligned;
    std::memcpy(dst_la, &hdr, sizeof(hdr));
    return true;
}

bool exl3_la_unpack_blob_cpu(const uint8_t* src_la, uint8_t* dst_v8, size_t nbytes) noexcept {
    Exl3ExpertHeader hdr{};
    if (!exl3_la_is_valid_blob_header(src_la, nbytes, &hdr) || dst_v8 == nullptr) return false;
    if (src_la != dst_v8) {
        std::memcpy(dst_v8, src_la, nbytes);
    }
    if ((hdr.flags & kExl3FlagLaneAligned) == 0u) return true;

    const int n_embd = static_cast<int>(hdr.n_embd);
    const int n_ff   = static_cast<int>(hdr.n_ff);
    const uint32_t offs[3] = {hdr.gate_off, hdr.up_off, hdr.down_off};
    const int ks[3]        = {n_embd, n_embd, n_ff};
    const int ns[3]        = {n_ff,   n_ff,   n_embd};

    for (int p = 0; p < 3; ++p) {
        const size_t tbytes = exl3_trellis_bytes(ks[p], ns[p], static_cast<int>(hdr.bpw_x2[p]));
        if (tbytes == 0u || static_cast<size_t>(offs[p]) + tbytes > nbytes) return false;
        if (!exl3_la_unpack_matrix_cpu(reinterpret_cast<const uint16_t*>(src_la + offs[p]),
                                       reinterpret_cast<uint16_t*>(dst_v8 + offs[p]),
                                       ks[p], ns[p], static_cast<int>(hdr.bpw_x2[p]))) {
            return false;
        }
    }
    hdr.flags &= static_cast<uint8_t>(~kExl3FlagLaneAligned);
    std::memcpy(dst_v8, &hdr, sizeof(hdr));
    return true;
}

uint16_t exl3_la_extract_state_cpu(const uint32_t* mat_la_u32, int K, int N,
                                   int kt, int nt, int idx, int bpw_x2) noexcept {
    (void) N;
    const int n_kb = K >> 7;
    const int kb = kt >> 3;
    const int kt_loc = kt & 7;
    const int nb = nt >> 3;
    const int nt_loc = nt & 7;
    const int lane = idx >> 3;
    const int j = idx & 7;
    const int P = 4 * bpw_x2;

    const uint32_t* unit_u32 = mat_la_u32 + exl3_la_unit_u32_offset(nb, kb, nt_loc, n_kb, bpw_x2);
    const uint64_t p_cur  = extract_la_lane_payload(unit_u32, kt_loc, lane, bpw_x2);
    const uint64_t p_prev = extract_la_lane_payload(unit_u32, kt_loc, (lane - 1) & 31, bpw_x2);
    const uint64_t p_prev2 = (P < 16) ? extract_la_lane_payload(unit_u32, kt_loc, (lane - 2) & 31, bpw_x2) : 0ull;

    const uint32_t p_lo = static_cast<uint32_t>(p_cur & 0xFFFFFFFFull);
    const uint32_t p_hi = static_cast<uint32_t>(p_cur >> 32);
    const uint32_t prev1 = static_cast<uint32_t>(p_prev & 0xFFFFFFFFull);
    const uint32_t prev2 = static_cast<uint32_t>(p_prev2 & 0xFFFFFFFFull);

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

    const int rel_b1 = (j >> 1) * bpw_x2 + ((j & 1) ? bpw_x2 : (bpw_x2 >> 1));
    const int off = P - rel_b1;
    const int wi = off >> 5;
    const int sh = off & 31;
    auto shf_r = [](uint32_t lo, uint32_t hi, int s) -> uint32_t {
        return (s == 0) ? lo : ((lo >> s) | (hi << (32 - s)));
    };
    uint32_t res = 0u;
    if (wi == 0) res = shf_r(v0, v1, sh);
    else if (wi == 1) res = shf_r(v1, v2, sh);
    else res = (v2 >> sh);
    return static_cast<uint16_t>(res & 0xFFFFu);
}

}  // namespace slender::kernels
