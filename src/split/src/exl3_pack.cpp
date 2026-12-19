// src/split/src/exl3_pack.cpp - Native v8 EXL3 pack loader, 0-ULP H_128-aligned TP2/TP4/EP2/EP4
// slicer, and slender_kernels decode/prefill adapter for slender-split.
#include "exl3_pack.hpp"
#include "slender/kernels/exl3_la.hpp"

#include "env.hpp"
#include "slender/kernels/exl3_common.hpp"
#if defined(FNX_EXL3) && FNX_EXL3
#include "slender/kernels/exl3_kernels.hpp"
#include "slender/kernels/iq_kernels.hpp"
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <fcntl.h>
#endif

#include "fnx_ns.hpp"
namespace FNX_NS {
namespace {

using slender::kernels::Exl3BlobOffsets;
using slender::kernels::Exl3ExpertHeader;
using slender::kernels::exl3_bpw_x2;
using slender::kernels::exl3_expert_blob_bytes;
using slender::kernels::exl3_expert_blob_offsets;
using slender::kernels::exl3_parse_type_name;
using slender::kernels::is_exl3_type;
using slender::kernels::kExl3HeaderVersion;

#if defined(FNX_EXL3) && FNX_EXL3
inline void ck_exl3(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("exl3_pack: ") + what + ": " + cudaGetErrorString(e));
    }
}
#endif

bool parse_type_id_tok(const std::string& s, int& out) {
    if (s.empty()) return false;
    const int exl3 = exl3_parse_type_name(s);
    if (exl3 >= 0) {
        out = exl3;
        return true;
    }
    long long v = 0;
    for (char ch : s) {
        if (ch < '0' || ch > '9') return false;
        v = v * 10 + (ch - '0');
        if (v > 1000000) return false;
    }
    out = static_cast<int>(v);
    return true;
}

bool parse_gu_type_tok(const std::string& tok, int& gate_t, int& up_t) {
    const size_t comma = tok.find(',');
    if (comma == std::string::npos) {
        if (!parse_type_id_tok(tok, gate_t)) return false;
        up_t = gate_t;
        return true;
    }
    if (tok.find(',', comma + 1) != std::string::npos) return false;
    return parse_type_id_tok(tok.substr(0, comma), gate_t) &&
           parse_type_id_tok(tok.substr(comma + 1), up_t);
}

#if defined(FNX_EXL3) && FNX_EXL3
constexpr int kMaxTiers = 16;

struct TierSpec {
    int bg = 0;
    int bu = 0;
    int bd = 0;
    uint64_t blob_bytes = 0;
};

struct ParsedExl3Layout {
    int version = 0;
    int n_expert = NEXP;
    bool multi_tier = false;
    std::array<uint8_t, NL> n_tiers{};
    std::array<std::array<TierSpec, kMaxTiers>, NL> tiers{};
    std::array<uint64_t, NL> layer_off{};
    std::array<uint64_t, NL> layer_bytes{};
    std::vector<uint8_t> expert_class;   // [NL * NEXP]
    std::vector<uint64_t> expert_off;    // [NL * NEXP] relative to experts.bin start
    std::vector<uint32_t> expert_bytes;  // [NL * NEXP]
    uint64_t total_bytes = 0;
};

ParsedExl3Layout parse_exl3_layout(const std::string& pack_dir) {
    const std::string txt_path = pack_dir + "/native_experts.txt";
    std::ifstream in(txt_path);
    if (!in) {
        throw std::runtime_error("exl3_pack: cannot open " + txt_path);
    }

    ParsedExl3Layout L;
    L.layer_off.fill(~0ull);
    bool any_multi_tier = false;

    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        if (line[0] == '#') {
            static const char tag[] = "native experts v";
            const size_t at_tag = line.find(tag);
            if (at_tag != std::string::npos) {
                L.version = std::atoi(line.c_str() + at_tag + sizeof(tag) - 1);
            }
            const size_t at = line.find("(n_expert ");
            if (at != std::string::npos) {
                L.n_expert = std::atoi(line.c_str() + at + 10);
            }
            continue;
        }
        std::istringstream ss(line);
        long long l = -1;
        std::string gt_tok, dt_tok;
        int gt = -1, ut = -1, dt = -1;
        unsigned long long off = 0, blob = 0;
        if (!(ss >> l >> gt_tok >> dt_tok >> off >> blob) ||
            !parse_gu_type_tok(gt_tok, gt, ut) ||
            !parse_type_id_tok(dt_tok, dt) ||
            l < 0 || l >= NL) {
            throw std::runtime_error("exl3_pack: malformed line in " + txt_path + ": " + line);
        }
        auto make_tier = [&](int g_t, int u_t, int d_t, uint64_t expect_b) -> TierSpec {
            if (!is_exl3_type(g_t) || !is_exl3_type(u_t) || !is_exl3_type(d_t)) {
                throw std::runtime_error("exl3_pack: layer " + std::to_string(l) +
                                         " contains non-EXL3 expert type (" + std::to_string(g_t) + "/" +
                                         std::to_string(u_t) + "/" + std::to_string(d_t) + ")");
            }
            TierSpec ts;
            ts.bg = exl3_bpw_x2(g_t);
            ts.bu = exl3_bpw_x2(u_t);
            ts.bd = exl3_bpw_x2(d_t);
            ts.blob_bytes = static_cast<uint64_t>(exl3_expert_blob_bytes(N, FF, ts.bg, ts.bu, ts.bd));
            if (ts.blob_bytes == 0 || ts.blob_bytes != expect_b) {
                throw std::runtime_error("exl3_pack: layer " + std::to_string(l) + " blob size mismatch (file " +
                                         std::to_string(expect_b) + " B vs expected " + std::to_string(ts.blob_bytes) + " B)");
            }
            return ts;
        };

        L.layer_off[static_cast<size_t>(l)] = off;
        L.tiers[static_cast<size_t>(l)][0] = make_tier(gt, ut, dt, blob);
        int nt = 1;

        if (L.version == 6 || L.version == 7) {
            const int expect_tiers = (L.version == 7) ? 3 : 2;
            for (int ti = 1; ti < expect_tiers; ++ti) {
                std::string tgt_tok, tdt_tok;
                int tgt = -1, tut = -1, tdt = -1;
                unsigned long long tblob = 0;
                if (!(ss >> tgt_tok >> tdt_tok >> tblob) ||
                    !parse_gu_type_tok(tgt_tok, tgt, tut) ||
                    !parse_type_id_tok(tdt_tok, tdt)) {
                    throw std::runtime_error("exl3_pack: missing tier " + std::to_string(ti) + " in " + txt_path);
                }
                L.tiers[static_cast<size_t>(l)][static_cast<size_t>(ti)] = make_tier(tgt, tut, tdt, tblob);
                ++nt;
            }
            any_multi_tier = true;
        } else if (L.version == 8) {
            std::string tgt_tok;
            while (ss >> tgt_tok) {
                if (nt >= kMaxTiers) {
                    throw std::runtime_error("exl3_pack: layer " + std::to_string(l) + " exceeds max tiers");
                }
                std::string tdt_tok;
                int tgt = -1, tut = -1, tdt = -1;
                unsigned long long tblob = 0;
                if (!(ss >> tdt_tok >> tblob) ||
                    !parse_gu_type_tok(tgt_tok, tgt, tut) ||
                    !parse_type_id_tok(tdt_tok, tdt)) {
                    throw std::runtime_error("exl3_pack: malformed v8 tier in " + txt_path + ": " + line);
                }
                L.tiers[static_cast<size_t>(l)][static_cast<size_t>(nt)] = make_tier(tgt, tut, tdt, tblob);
                ++nt;
            }
            if (nt > 1) any_multi_tier = true;
        }
        L.n_tiers[static_cast<size_t>(l)] = static_cast<uint8_t>(nt);
    }

    if (L.n_expert != NEXP) {
        throw std::runtime_error("exl3_pack: n_expert=" + std::to_string(L.n_expert) +
                                 " does not match model NEXP=" + std::to_string(NEXP));
    }
    for (int l = 0; l < NL; ++l) {
        if (L.n_tiers[static_cast<size_t>(l)] < 1) {
            throw std::runtime_error("exl3_pack: missing layer " + std::to_string(l) + " in " + txt_path);
        }
    }

    const size_t total_exps = static_cast<size_t>(NL) * static_cast<size_t>(NEXP);
    L.multi_tier = any_multi_tier;
    L.expert_class.assign(total_exps, 0);
    if (any_multi_tier) {
        const std::string qpath = pack_dir + "/expert_quants.bin";
        std::ifstream qf(qpath, std::ios::binary);
        if (!qf) {
            throw std::runtime_error("exl3_pack: multi-tier pack missing " + qpath);
        }
        qf.read(reinterpret_cast<char*>(L.expert_class.data()), static_cast<std::streamsize>(total_exps));
        if (static_cast<size_t>(qf.gcount()) != total_exps) {
            throw std::runtime_error("exl3_pack: truncated " + qpath);
        }
    }

    L.expert_off.resize(total_exps);
    L.expert_bytes.resize(total_exps);
    uint64_t at = 0;
    for (int l = 0; l < NL; ++l) {
        if (L.layer_off[static_cast<size_t>(l)] != at) {
            throw std::runtime_error("exl3_pack: layer " + std::to_string(l) + " offset mismatch (expected " +
                                     std::to_string(at) + ", got " + std::to_string(L.layer_off[static_cast<size_t>(l)]) + ")");
        }
        const uint64_t lstart = at;
        const uint8_t nt = L.n_tiers[static_cast<size_t>(l)];
        for (int e = 0; e < NEXP; ++e) {
            const size_t idx = static_cast<size_t>(l) * static_cast<size_t>(NEXP) + static_cast<size_t>(e);
            const uint8_t cls = L.expert_class[idx];
            if (cls >= nt) {
                throw std::runtime_error("exl3_pack: invalid tier class " + std::to_string(cls) + " at (" +
                                         std::to_string(l) + "," + std::to_string(e) + ")");
            }
            const uint64_t bb = L.tiers[static_cast<size_t>(l)][static_cast<size_t>(cls)].blob_bytes;
            L.expert_off[idx] = at;
            L.expert_bytes[idx] = static_cast<uint32_t>(bb);
            at += bb;
        }
        L.layer_bytes[static_cast<size_t>(l)] = at - lstart;
    }
    L.total_bytes = at;
    return L;
}

// Converts split router_route's Job[0..njobs[0]) array into slender::kernels::exl3_expert_grouped_mixed's
// (grp_ptr, grp_start, n_groups, ent_dst, ent_tok) tables on device with zero host sync.
__global__ void k_exl3_jobs_to_groups(const Job* __restrict__ jobs_gu,
                                      const int* __restrict__ njobs,
                                      const uint64_t* __restrict__ layer_ptrs,
                                      unsigned long long* __restrict__ grp_ptr,
                                      int32_t* __restrict__ grp_start,
                                      int32_t* __restrict__ n_groups,
                                      int32_t* __restrict__ ent_dst,
                                      int32_t* __restrict__ ent_tok) {
    constexpr int kCap = MAXT * TOPK;
    const int tid = static_cast<int>(threadIdx.x);
    const int ng_in = njobs[0];

    __shared__ uint8_t s_valid[kCap];
    __shared__ int32_t s_cnt[kCap];
    __shared__ int32_t s_gidx[kCap];
    __shared__ int32_t s_off[kCap];

    uint64_t ptr = 0ull;
    int cnt = 0;
    if (tid < kCap) {
        if (tid < ng_in) {
            const int e = jobs_gu[tid].w;
            if (e >= 0 && e < NEXP) {
                ptr = layer_ptrs[e];
                if (ptr != 0ull) cnt = jobs_gu[tid].n;
            }
        }
        s_valid[tid] = (ptr != 0ull && cnt > 0) ? 1u : 0u;
        s_cnt[tid]   = (ptr != 0ull && cnt > 0) ? cnt : 0;
    }
    __syncthreads();

    if (tid == 0) {
        const int lim = (ng_in < kCap) ? ng_in : kCap;
        int g = 0;
        int off = 0;
        for (int i = 0; i < lim; ++i) {
            s_gidx[i] = g;
            s_off[i]  = off;
            if (s_valid[i]) {
                ++g;
                off += s_cnt[i];
            }
        }
        n_groups[0]  = g;
        grp_start[g] = off;
    }
    __syncthreads();

    if (tid < kCap && tid < ng_in && s_valid[tid]) {
        const int g   = s_gidx[tid];
        const int off = s_off[tid];
        grp_ptr[g]   = static_cast<unsigned long long>(ptr);
        grp_start[g] = off;
        const Job& job = jobs_gu[tid];
        for (int k = 0; k < cnt; ++k) {
            ent_tok[off + k] = job.y[k];
            ent_dst[off + k] = job.out[k];
        }
    }
}

// Scatters expert-sorted FP32 dm_f32[slot[p], 0..n_embd) into pair-ordered part_out[p, 0..n_embd).
// In EP mode, zeros rows for experts not owned by this card (topi[p] % ncard != card).
__global__ void k_exl3_pf_gather_part(const float* __restrict__ dm_f32,
                                      const int32_t* __restrict__ slot,
                                      const int32_t* __restrict__ topi,
                                      int P_cur,
                                      int n_embd,
                                      int ep_mode,
                                      int card,
                                      int ncard,
                                      float* __restrict__ part_out) {
    const int p = static_cast<int>(blockIdx.x);
    if (p >= P_cur) return;
    const int n4 = n_embd >> 2;
    float4* __restrict__ dst =
        reinterpret_cast<float4*>(part_out + static_cast<size_t>(p) * static_cast<size_t>(n_embd));
    const bool mine = (ep_mode == 0) || ((topi[p] % ncard) == card);
    if (mine) {
        const int r = slot[p];
        const float4* __restrict__ src =
            reinterpret_cast<const float4*>(dm_f32 + static_cast<size_t>(r) * static_cast<size_t>(n_embd));
        for (int i = static_cast<int>(threadIdx.x); i < n4; i += static_cast<int>(blockDim.x)) {
            dst[i] = src[i];
        }
    } else {
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = static_cast<int>(threadIdx.x); i < n4; i += static_cast<int>(blockDim.x)) {
            dst[i] = z4;
        }
    }
}
#endif

}  // namespace

bool exl3_pack_dir_is_exl3(const std::string& pack_dir) {
    if (pack_dir.empty()) return false;
    std::ifstream in(pack_dir + "/native_experts.txt");
    if (!in) return false;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        long long l = -1;
        std::string gt_tok, dt_tok;
        int gt = -1, ut = -1, dt = -1;
        if (!(ss >> l >> gt_tok >> dt_tok)) return false;
        if (!parse_gu_type_tok(gt_tok, gt, ut) || !parse_type_id_tok(dt_tok, dt)) return false;
        return is_exl3_type(gt) && is_exl3_type(ut) && is_exl3_type(dt);
    }
    return false;
}

uint64_t exl3_pack_experts_file_bytes(const std::string& pack_dir) {
    if (pack_dir.empty()) return 0;
    std::error_code ec;
    const auto sz = std::filesystem::file_size(std::filesystem::path(pack_dir) / "experts.bin", ec);
    return ec ? 0ull : static_cast<uint64_t>(sz);
}

bool slice_exl3_blob(const uint8_t* src, size_t src_len,
                     int ff0, int ff1,
                     uint8_t* dst, size_t dst_cap,
                     std::string* err) {
    if (!src || !dst || src_len < sizeof(Exl3ExpertHeader)) {
        if (err) *err = "EXL3 blob truncated (< 64B header)";
        return false;
    }
    Exl3ExpertHeader sh{};
    std::memcpy(&sh, src, sizeof(sh));
    if (std::memcmp(sh.magic, "EXL3", 4) != 0 || sh.version != kExl3HeaderVersion) {
        if (err) *err = "EXL3 blob bad magic or version";
        return false;
    }
    const int n_embd = static_cast<int>(sh.n_embd);
    const int n_ff   = static_cast<int>(sh.n_ff);
    const int ffs    = ff1 - ff0;
    if (n_embd <= 0 || (n_embd % 128) != 0 || n_ff <= 0 || (n_ff % 128) != 0 ||
        ff0 < 0 || ff1 > n_ff || ffs <= 0 || (ff0 % 128) != 0 || (ffs % 128) != 0) {
        if (err) *err = "EXL3 blob invalid geometry or non-128-aligned FF slice";
        return false;
    }
    if (src_len < sh.total_bytes) {
        if (err) *err = "EXL3 blob shorter than header total_bytes";
        return false;
    }
    const int bg = static_cast<int>(sh.bpw_x2[0]);
    const int bu = static_cast<int>(sh.bpw_x2[1]);
    const int bd = static_cast<int>(sh.bpw_x2[2]);
    const Exl3BlobOffsets dst_off = exl3_expert_blob_offsets(n_embd, ffs, bg, bu, bd);
    if (dst_off.total_bytes == 0 || dst_cap < dst_off.total_bytes) {
        if (err) *err = "EXL3 sliced blob destination buffer too small";
        return false;
    }

    // Fast path: full unsplit blob (EP mode) -> exact verbatim copy.
    if (ff0 == 0 && ff1 == n_ff && sh.total_bytes == dst_off.total_bytes) {
        std::memcpy(dst, src, sh.total_bytes);
        return true;
    }

    // Zero destination so alignment gaps are deterministic zeros.
    std::memset(dst, 0, dst_off.total_bytes);

    Exl3ExpertHeader dh = sh;
    dh.n_ff        = static_cast<uint32_t>(ffs);
    dh.gate_off    = dst_off.gate_off;
    dh.up_off      = dst_off.up_off;
    dh.down_off    = dst_off.down_off;
    dh.suh_off[0]  = dst_off.suh_off[0];
    dh.suh_off[1]  = dst_off.suh_off[1];
    dh.suh_off[2]  = dst_off.suh_off[2];
    dh.svh_off[0]  = dst_off.svh_off[0];
    dh.svh_off[1]  = dst_off.svh_off[1];
    dh.svh_off[2]  = dst_off.svh_off[2];
    dh.total_bytes = dst_off.total_bytes;
    dh.pad0        = 0;
    dh.reserved0   = 0;
    std::memcpy(dst, &dh, sizeof(dh));

    // FP16 diagonal sign/scale vectors:
    //   suh[0], suh[1] (gate/up input):  [n_embd] full copy
    //   suh[2]         (down input):     [n_ff]   slice [ff0, ff1)
    //   svh[0], svh[1] (gate/up output): [n_ff]   slice [ff0, ff1)
    //   svh[2]         (down output):    [n_embd] full copy
    std::memcpy(dst + dh.suh_off[0], src + sh.suh_off[0], static_cast<size_t>(n_embd) * 2u);
    std::memcpy(dst + dh.suh_off[1], src + sh.suh_off[1], static_cast<size_t>(n_embd) * 2u);
    std::memcpy(dst + dh.suh_off[2], src + sh.suh_off[2] + static_cast<size_t>(ff0) * 2u, static_cast<size_t>(ffs) * 2u);
    std::memcpy(dst + dh.svh_off[0], src + sh.svh_off[0] + static_cast<size_t>(ff0) * 2u, static_cast<size_t>(ffs) * 2u);
    std::memcpy(dst + dh.svh_off[1], src + sh.svh_off[1] + static_cast<size_t>(ff0) * 2u, static_cast<size_t>(ffs) * 2u);
    std::memcpy(dst + dh.svh_off[2], src + sh.svh_off[2], static_cast<size_t>(n_embd) * 2u);

    // Trellis tile arrays: [K/16, N/16, 16 * bpw_x2 bytes].
    const size_t kt_embd = static_cast<size_t>(n_embd / 16);
    const size_t nt_full = static_cast<size_t>(n_ff / 16);
    const size_t nt0     = static_cast<size_t>(ff0 / 16);
    const size_t nt_sub  = static_cast<size_t>(ffs / 16);

    const size_t tb_g = static_cast<size_t>(16 * bg);
    const uint8_t* sg = src + sh.gate_off;
    uint8_t* dg       = dst + dh.gate_off;
    for (size_t kt = 0; kt < kt_embd; ++kt) {
        std::memcpy(dg + kt * nt_sub * tb_g,
                    sg + (kt * nt_full + nt0) * tb_g,
                    nt_sub * tb_g);
    }

    const size_t tb_u = static_cast<size_t>(16 * bu);
    const uint8_t* su = src + sh.up_off;
    uint8_t* du       = dst + dh.up_off;
    for (size_t kt = 0; kt < kt_embd; ++kt) {
        std::memcpy(du + kt * nt_sub * tb_u,
                    su + (kt * nt_full + nt0) * tb_u,
                    nt_sub * tb_u);
    }

    // Down trellis [K=n_ff/16, N=n_embd/16, 16 * bd]: K-tile slice [nt0 .. nt0 + nt_sub) is contiguous!
    const size_t tb_d = static_cast<size_t>(16 * bd);
    const size_t down_row_bytes = kt_embd * tb_d;
    std::memcpy(dst + dh.down_off,
                src + sh.down_off + nt0 * down_row_bytes,
                nt_sub * down_row_bytes);

    return true;
}

Exl3SplitPack::~Exl3SplitPack() {
    for (int c = 0; c < NCARD; ++c) {
        CardData& cd = cards[c];
        if (!cd.d_arena && !cd.d_ptrs && !cd.d_grp_ptr && !cd.d_dec_scratch && !cd.d_pf_grp && !cd.d_pf_dm) {
            continue;
        }
        (void) cudaSetDevice(cd.dev);
        if (cd.d_arena)       (void) cudaFree(cd.d_arena);
        if (cd.d_ptrs)        (void) cudaFree(cd.d_ptrs);
        if (cd.d_grp_ptr)     (void) cudaFree(cd.d_grp_ptr);
        if (cd.d_grp_start)   (void) cudaFree(cd.d_grp_start);
        if (cd.d_n_groups)    (void) cudaFree(cd.d_n_groups);
        if (cd.d_ent_dst)     (void) cudaFree(cd.d_ent_dst);
        if (cd.d_ent_tok)     (void) cudaFree(cd.d_ent_tok);
        if (cd.d_dec_scratch) (void) cudaFree(cd.d_dec_scratch);
        if (cd.d_pf_grp)      (void) cudaFree(cd.d_pf_grp);
        if (cd.d_pf_slot)     (void) cudaFree(cd.d_pf_slot);
        if (cd.d_pf_src)      (void) cudaFree(cd.d_pf_src);
        if (cd.d_pf_dm)       (void) cudaFree(cd.d_pf_dm);
        if (cd.d_pf_h16_ep)   (void) cudaFree(cd.d_pf_h16_ep);
        (void) cudaGetLastError();
    }
}

std::unique_ptr<Exl3SplitPack> Exl3SplitPack::load(const std::string& pack_dir,
                                                   const std::vector<CardW>& model_cards,
                                                   bool ep_mode) {
#if !(defined(FNX_EXL3) && FNX_EXL3)
    (void) pack_dir;
    (void) model_cards;
    (void) ep_mode;
    throw std::runtime_error("exl3_pack: native EXL3 pack requires CUDA build with slender_kernels (FNX_EXL3=1)");
#else
    if (static_cast<int>(model_cards.size()) != NCARD) {
        throw std::runtime_error("exl3_pack: card count mismatch");
    }
    const auto t0 = std::chrono::steady_clock::now();
    const ParsedExl3Layout L = parse_exl3_layout(pack_dir);

    const std::string bin_path = pack_dir + "/experts.bin";
    const uint64_t fsz = exl3_pack_experts_file_bytes(pack_dir);
    if (fsz < L.total_bytes) {
        throw std::runtime_error("exl3_pack: " + bin_path + " size (" + std::to_string(fsz) +
                                 " B) < expected (" + std::to_string(L.total_bytes) + " B)");
    }

    auto pack = std::make_unique<Exl3SplitPack>();
    pack->pack_dir = pack_dir;
    pack->ep_mode  = ep_mode;

    // Determine uniform bpw_x2 per layer (if all experts in layer l share the same bpw, else 0).
    for (int l = 0; l < NL; ++l) {
        const uint8_t nt = L.n_tiers[static_cast<size_t>(l)];
        int bg = L.tiers[static_cast<size_t>(l)][0].bg;
        int bu = L.tiers[static_cast<size_t>(l)][0].bu;
        int bd = L.tiers[static_cast<size_t>(l)][0].bd;
        for (uint8_t ti = 1; ti < nt; ++ti) {
            const TierSpec& ts = L.tiers[static_cast<size_t>(l)][ti];
            if (ts.bg != bg) bg = 0;
            if (ts.bu != bu) bu = 0;
            if (ts.bd != bd) bd = 0;
        }
        pack->bpw_g_u[l] = bg;
        pack->bpw_u_u[l] = bu;
        pack->bpw_d_u[l] = bd;
    }

    // Validate geometry & precompute per-card layer/expert arena offsets.
    std::array<std::array<size_t, NL>, NCARD> layer_dst_off{};
    std::array<std::array<size_t, NL>, NCARD> layer_dst_bytes{};
    std::array<std::vector<size_t>, NCARD> exp_dst_off;
    std::array<std::vector<uint32_t>, NCARD> exp_dst_bytes;
    std::array<size_t, NCARD> max_layer_dst{};

    const size_t total_exps = static_cast<size_t>(NL) * static_cast<size_t>(NEXP);
    for (int c = 0; c < NCARD; ++c) {
        CardData& cd = pack->cards[c];
        cd.dev = model_cards[static_cast<size_t>(c)].dev;
        cd.ff0 = ep_mode ? 0 : model_cards[static_cast<size_t>(c)].ff0;
        cd.ff1 = ep_mode ? FF : model_cards[static_cast<size_t>(c)].ff1;
        cd.n_ff = cd.ff1 - cd.ff0;
        if (cd.n_ff <= 0 || (cd.ff0 % 128) != 0 || (cd.n_ff % 128) != 0) {
            throw std::runtime_error("exl3_pack: card " + std::to_string(c) + " FF slice [" +
                                     std::to_string(cd.ff0) + ", " + std::to_string(cd.ff1) +
                                     ") is not 128-aligned (H_128 requires multiples of 128; set SLENDER_SPLIT_EXL3_EP=1 for EP)");
        }
        exp_dst_off[c].assign(total_exps, 0);
        exp_dst_bytes[c].assign(total_exps, 0);
        size_t cur = 0;
        for (int l = 0; l < NL; ++l) {
            layer_dst_off[c][static_cast<size_t>(l)] = cur;
            const size_t lstart = cur;
            for (int e = 0; e < NEXP; ++e) {
                const size_t idx = static_cast<size_t>(l) * static_cast<size_t>(NEXP) + static_cast<size_t>(e);
                if (ep_mode && (e % NCARD) != c) continue;
                const TierSpec& ts = L.tiers[static_cast<size_t>(l)][L.expert_class[idx]];
                const size_t nb = exl3_expert_blob_bytes(N, cd.n_ff, ts.bg, ts.bu, ts.bd);
                if (nb == 0) {
                    throw std::runtime_error("exl3_pack: invalid sliced blob size at (" + std::to_string(l) + "," + std::to_string(e) + ")");
                }
                exp_dst_off[c][idx]   = cur;
                exp_dst_bytes[c][idx] = static_cast<uint32_t>(nb);
                cur += nb;
            }
            const size_t lbytes = cur - lstart;
            layer_dst_bytes[c][static_cast<size_t>(l)] = lbytes;
            if (lbytes > max_layer_dst[c]) max_layer_dst[c] = lbytes;
        }
        cd.arena_bytes = cur;
    }

    // Allocate device arenas, pointer tables, decode scratch, and per-card pinned staging buffers + upload streams.
    std::array<uint8_t*, NCARD> h_stage{};
    std::array<cudaStream_t, NCARD> up_st{};
    auto cleanup_stage = [&]() {
        for (int c = 0; c < NCARD; ++c) {
            (void) cudaSetDevice(pack->cards[c].dev);
            if (up_st[c]) { (void) cudaStreamDestroy(up_st[c]); up_st[c] = nullptr; }
            if (h_stage[c]) { (void) cudaFreeHost(h_stage[c]); h_stage[c] = nullptr; }
        }
    };

    try {
        constexpr int kCap = MAXT * TOPK;
        for (int c = 0; c < NCARD; ++c) {
            CardData& cd = pack->cards[c];
            ck_exl3(cudaSetDevice(cd.dev), "cudaSetDevice");
            ck_exl3(cudaMalloc(&cd.d_arena, cd.arena_bytes), "cudaMalloc exl3 arena");
            ck_exl3(cudaMalloc(&cd.d_ptrs, total_exps * sizeof(uint64_t)), "cudaMalloc exl3 ptrs");

            // Populate host & device pointer tables now (addresses inside d_arena are already fixed).
            cd.h_ptrs.assign(total_exps, nullptr);
            std::vector<uint64_t> h_ptrs_u64(total_exps, 0ull);
            const auto base_addr = reinterpret_cast<uintptr_t>(cd.d_arena);
            for (size_t idx = 0; idx < total_exps; ++idx) {
                if (exp_dst_bytes[c][idx] > 0) {
                    const uintptr_t p = base_addr + exp_dst_off[c][idx];
                    cd.h_ptrs[idx] = reinterpret_cast<const uint8_t*>(p);
                    h_ptrs_u64[idx] = static_cast<uint64_t>(p);
                }
            }
            ck_exl3(cudaMemcpy(cd.d_ptrs, h_ptrs_u64.data(), total_exps * sizeof(uint64_t), cudaMemcpyHostToDevice),
                    "cudaMemcpy exl3 ptrs");

            // Decode adapter scratch (~1-2 MiB/card).
            ck_exl3(cudaMalloc(&cd.d_grp_ptr,   static_cast<size_t>(kCap) * sizeof(unsigned long long)), "cudaMalloc grp_ptr");
            ck_exl3(cudaMalloc(&cd.d_grp_start, static_cast<size_t>(kCap + 1) * sizeof(int32_t)), "cudaMalloc grp_start");
            ck_exl3(cudaMalloc(&cd.d_n_groups,  sizeof(int32_t)), "cudaMalloc n_groups");
            ck_exl3(cudaMalloc(&cd.d_ent_dst,   static_cast<size_t>(kCap) * sizeof(int32_t)), "cudaMalloc ent_dst");
            ck_exl3(cudaMalloc(&cd.d_ent_tok,   static_cast<size_t>(kCap) * sizeof(int32_t)), "cudaMalloc ent_tok");
            const size_t sb_max = (std::max)(
                slender::kernels::native_expert_scratch_bytes(kCap + 1, cd.n_ff),
                slender::kernels::native_expert_scratch_bytes(TOPK, cd.n_ff));
            cd.dec_scratch_bytes = sb_max;
            ck_exl3(cudaMalloc(&cd.d_dec_scratch, cd.dec_scratch_bytes), "cudaMalloc dec_scratch");

            ck_exl3(cudaStreamCreateWithFlags(&up_st[c], cudaStreamNonBlocking), "cudaStreamCreate");
            if (max_layer_dst[c] > 0) {
                ck_exl3(cudaMallocHost(reinterpret_cast<void**>(&h_stage[c]), max_layer_dst[c]), "cudaMallocHost stage");
            }
        }

        // Streamed layer-by-layer single-pass read of experts.bin overlapped with NCARD parallel CPU slicing + async H2D.
        std::FILE* fp = std::fopen(bin_path.c_str(), "rb");
        if (!fp) {
            throw std::runtime_error("exl3_pack: cannot open " + bin_path);
        }
#if defined(__linux__)
        (void) posix_fadvise(fileno(fp), 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
        size_t max_raw_layer = 0;
        for (int l = 0; l < NL; ++l) {
            if (L.layer_bytes[static_cast<size_t>(l)] > max_raw_layer) {
                max_raw_layer = static_cast<size_t>(L.layer_bytes[static_cast<size_t>(l)]);
            }
        }
        std::array<std::vector<uint8_t>, 2> raw_buf;
        raw_buf[0].resize(max_raw_layer);
        raw_buf[1].resize(max_raw_layer);

        auto read_layer = [&](int l, std::vector<uint8_t>& dst) {
            const size_t lbytes = static_cast<size_t>(L.layer_bytes[static_cast<size_t>(l)]);
            if (std::fread(dst.data(), 1, lbytes, fp) != lbytes) {
                throw std::runtime_error("exl3_pack: short read on layer " + std::to_string(l) + " of " + bin_path);
            }
        };

        std::vector<std::thread> th;
        std::array<std::string, NCARD> errs{};
        auto wait_workers = [&]() {
            for (auto& t : th) t.join();
            th.clear();
            for (int c = 0; c < NCARD; ++c) {
                if (!errs[c].empty()) {
                    const std::string msg = "exl3_pack card " + std::to_string(c) + ": " + errs[c];
                    errs[c].clear();
                    throw std::runtime_error(msg);
                }
            }
        };

        try {
            if (NL > 0) read_layer(0, raw_buf[0]);
            for (int l = 0; l < NL; ++l) {
                const int cur_slot = l & 1;
                const uint64_t loff = L.layer_off[static_cast<size_t>(l)];
                const uint8_t* raw_ptr = raw_buf[cur_slot].data();

                th.reserve(NCARD);
                for (int c = 0; c < NCARD; ++c) {
                    th.emplace_back([&, c, l, loff, raw_ptr]() {
                        try {
                            const CardData& cd = pack->cards[c];
                            ck_exl3(cudaSetDevice(cd.dev), "cudaSetDevice");
                            ck_exl3(cudaStreamSynchronize(up_st[c]), "cudaStreamSynchronize stage");

                            const size_t dst_lbase = layer_dst_off[c][static_cast<size_t>(l)];
                            const size_t dst_lbytes = layer_dst_bytes[c][static_cast<size_t>(l)];
                            if (dst_lbytes == 0) return;

                            uint8_t* stage = h_stage[c];
                            for (int e = 0; e < NEXP; ++e) {
                                const size_t idx = static_cast<size_t>(l) * static_cast<size_t>(NEXP) + static_cast<size_t>(e);
                                const uint32_t db = exp_dst_bytes[c][idx];
                                if (db == 0) continue;
                                const size_t src_rel = static_cast<size_t>(L.expert_off[idx] - loff);
                                const size_t sb = static_cast<size_t>(L.expert_bytes[idx]);
                                const size_t dst_rel = exp_dst_off[c][idx] - dst_lbase;
                                std::string serr;
                                if (!slice_exl3_blob(raw_ptr + src_rel, sb, cd.ff0, cd.ff1,
                                                     stage + dst_rel, db, &serr)) {
                                    throw std::runtime_error("layer " + std::to_string(l) + " expert " + std::to_string(e) + ": " + serr);
                                }
                            }

                            ck_exl3(cudaMemcpyAsync(static_cast<uint8_t*>(cd.d_arena) + dst_lbase,
                                                    stage, dst_lbytes, cudaMemcpyHostToDevice, up_st[c]),
                                    "cudaMemcpyAsync exl3 layer");
                        } catch (const std::exception& ex) {
                            errs[c] = ex.what();
                        }
                    });
                }

                // Overlap disk/page-cache read of layer l + 1 with CPU slicing + H2D upload of layer l.
                if (l + 1 < NL) {
                    read_layer(l + 1, raw_buf[(l + 1) & 1]);
                }
                wait_workers();
            }
        } catch (...) {
            for (auto& t : th) {
                if (t.joinable()) t.join();
            }
            std::fclose(fp);
            throw;
        }
        std::fclose(fp);

        for (int c = 0; c < NCARD; ++c) {
            ck_exl3(cudaSetDevice(pack->cards[c].dev), "cudaSetDevice");
            ck_exl3(cudaStreamSynchronize(up_st[c]), "cudaStreamSynchronize final");
        }
        cleanup_stage();

        // Transparent in-place EXL3-LA super-tile repack across all cards (0 extra bytes, 0-ULP bit-exact).
        if (slender::kernels::exl3_la_enabled()) {
            std::vector<std::thread> repack_th;
            repack_th.reserve(NCARD);
            for (int c = 0; c < NCARD; ++c) {
                repack_th.emplace_back([&, c]() {
                    const CardData& cd = pack->cards[c];
                    if (cd.d_arena == nullptr || cd.arena_bytes == 0) return;
                    if (cudaSetDevice(cd.dev) != cudaSuccess) return;
                    std::vector<uint64_t> offs;
                    offs.reserve(total_exps + 1u);
                    for (size_t idx = 0; idx < total_exps; ++idx) {
                        if (exp_dst_bytes[c][idx] > 0) {
                            offs.push_back(static_cast<uint64_t>(exp_dst_off[c][idx]));
                        }
                    }
                    if (!offs.empty()) {
                        offs.push_back(static_cast<uint64_t>(cd.arena_bytes));
                        (void) slender::kernels::exl3_la_repack_cache_slots_gpu(
                            static_cast<uint8_t*>(cd.d_arena), offs.data(), 0,
                            static_cast<int64_t>(offs.size() - 1u), nullptr);
                    }
                });
            }
            for (auto& t : repack_th) t.join();
        }
    } catch (...) {
        cleanup_stage();
        throw;
    }

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "slenderengine: %s (%.2f GB read & sliced in %.1f s, %.2f GB/s)\n",
                 pack->summary().c_str(),
                 static_cast<double>(L.total_bytes) / 1e9,
                 secs,
                 secs > 1e-6 ? (static_cast<double>(L.total_bytes) / 1e9 / secs) : 0.0);
    return pack;
#endif
}

void Exl3SplitPack::alloc_prefill(int c, int pf_c) {
#if defined(FNX_EXL3) && FNX_EXL3
    if (c < 0 || c >= NCARD || pf_c <= 0) return;
    CardData& cd = cards[c];
    if (cd.d_pf_grp != nullptr) return;
    ck_exl3(cudaSetDevice(cd.dev), "cudaSetDevice");

    // Pick prefill sub-chunk size: 2048 tokens (= 16384 routed pairs -> 64 rows/expert = full BM=64 TC tile, 128 MiB dm_f32),
    // stepping down cleanly if free VRAM is tight.
    int sub_c = (std::min)(pf_c, 2048);
    if (const char* sv = env_raw("FNX_SPLIT_EXL3_PF_SUB"); sv != nullptr && sv[0] != '\0') {
        const long long v = env_int("FNX_SPLIT_EXL3_PF_SUB", sub_c);
        sub_c = static_cast<int>((std::max<long long>)(MAXT, (std::min<long long>)(v, pf_c)));
    } else {
        size_t fr = 0, tot = 0;
        if (cudaMemGetInfo(&fr, &tot) == cudaSuccess) {
            while (sub_c > 512 && fr < (1024ull << 20)) sub_c >>= 1;
        } else {
            (void) cudaGetLastError();
        }
    }
    cd.pf_sub_c = sub_c;
    const int64_t p_sub = static_cast<int64_t>(sub_c) * static_cast<int64_t>(TOPK);
    const size_t grp_b  = (slender::kernels::exl3_prefill_group_bytes(p_sub, NEXP) + 255u) & ~static_cast<size_t>(255u);
    const size_t idx_b  = static_cast<size_t>(p_sub) * sizeof(int32_t);
    const size_t dm_b   = static_cast<size_t>(p_sub) * static_cast<size_t>(N) * sizeof(float);

    ck_exl3(cudaMalloc(&cd.d_pf_grp,  grp_b), "cudaMalloc pf_grp");
    ck_exl3(cudaMalloc(&cd.d_pf_slot, idx_b), "cudaMalloc pf_slot");
    ck_exl3(cudaMalloc(&cd.d_pf_src,  idx_b), "cudaMalloc pf_src");
    ck_exl3(cudaMalloc(&cd.d_pf_dm,   dm_b),  "cudaMalloc pf_dm");
    cd.pf_bytes = grp_b + 2u * idx_b + dm_b;

    if (ep_mode) {
        // In EP mode, h_f16 needs p_sub * FF * sizeof(uint16_t) bytes; allocate fallback only if needed.
        const size_t h16_need = static_cast<size_t>(p_sub) * static_cast<size_t>(cd.n_ff) * sizeof(uint16_t);
        const size_t gu_avail = static_cast<size_t>(pf_c) * static_cast<size_t>(TOPK) * 2u *
                                static_cast<size_t>(FF / NCARD) * sizeof(float);
        if (h16_need > gu_avail) {
            ck_exl3(cudaMalloc(&cd.d_pf_h16_ep, h16_need), "cudaMalloc pf_h16_ep");
            cd.pf_bytes += h16_need;
        }
    }
#else
    (void) c;
    (void) pf_c;
#endif
}

void Exl3SplitPack::run_decode(int c, int layer, int T,
                               const Job* jobs_gu, const int* njobs,
                               const float* x_f32, float* part_f32,
                               void* stream) const {
#if defined(FNX_EXL3) && FNX_EXL3
    const CardData& cd = cards[c];
    const int P = T * TOPK;
    cudaStream_t s = static_cast<cudaStream_t>(stream);

    if (ep_mode) {
        // Zero only routed rows [0..P); shared expert writes [P..P+T) concurrently on st2.
        ck_exl3(cudaMemsetAsync(part_f32, 0, static_cast<size_t>(P) * static_cast<size_t>(N) * sizeof(float), s),
                "cudaMemsetAsync ep part");
    }

    const uint64_t* layer_ptrs = cd.d_ptrs + static_cast<size_t>(layer) * static_cast<size_t>(NEXP);
    k_exl3_jobs_to_groups<<<1, 256, 0, s>>>(
        jobs_gu, njobs, layer_ptrs,
        cd.d_grp_ptr, cd.d_grp_start, cd.d_n_groups, cd.d_ent_dst, cd.d_ent_tok);
    ck_exl3(cudaGetLastError(), "k_exl3_jobs_to_groups");

    // Matches single-GPU verify.cpp exact dispatch (cap_groups = cap_entries = P -> P02 T=1 SIMT FP32-acc,
    // 0 spills, max_rel=1.45e-6). Optional SLENDER_SPLIT_EXL3_MMA_MIN_T unlocks TC m16n8k16 for large T.
    static const int mma_min_t = static_cast<int>(env_int("FNX_SPLIT_EXL3_MMA_MIN_T", 0));
    const bool use_mma = (mma_min_t > 0 && T >= mma_min_t);
    const int64_t cap_groups  = static_cast<int64_t>(P);
    const int64_t cap_entries = use_mma ? static_cast<int64_t>(P + 1) : static_cast<int64_t>(P);
    const int64_t grid_groups = static_cast<int64_t>(P);

    slender::kernels::exl3_expert_grouped_mixed(
        N, cd.n_ff, /*act=*/0,
        bpw_g_u[layer], bpw_u_u[layer], bpw_d_u[layer],
        cd.d_grp_ptr, cd.d_grp_start, cd.d_n_groups,
        cd.d_ent_dst, cd.d_ent_tok,
        cap_groups, cap_entries,
        x_f32, cd.d_dec_scratch, part_f32, stream, grid_groups);
#else
    (void) c; (void) layer; (void) T; (void) jobs_gu; (void) njobs; (void) x_f32; (void) part_f32; (void) stream;
#endif
}

void Exl3SplitPack::run_prefill(int c, int layer, int C,
                                const uint16_t* x_f16, const int32_t* topi,
                                uint16_t* h16_buf, size_t h16_bytes,
                                float* gu_buf, size_t gu_bytes,
                                float* part_f32, void* stream) const {
#if defined(FNX_EXL3) && FNX_EXL3
    if (C <= 0) return;
    const CardData& cd = cards[c];
    if (!cd.d_pf_grp || cd.pf_sub_c <= 0) {
        throw std::runtime_error("exl3_pack: prefill scratch not allocated");
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream);

    // Prepare Exl3PrefillBatch in 1 shot (NEXP=256 <= kExl3PrefillMaxBatch=256 -> single launch per sub-chunk!).
    const uint8_t* const* lptrs =
        cd.h_ptrs.data() + static_cast<size_t>(layer) * static_cast<size_t>(NEXP);

    const int sub_c = cd.pf_sub_c;
    for (int c0 = 0; c0 < C; c0 += sub_c) {
        const int C_cur = (std::min)(sub_c, C - c0);
        const int P_cur = C_cur * TOPK;
        const int32_t* topi_sub = topi + static_cast<size_t>(c0) * static_cast<size_t>(TOPK);
        const uint16_t* x_sub   = x_f16 + static_cast<size_t>(c0) * static_cast<size_t>(N);
        float* part_sub         = part_f32 + static_cast<size_t>(c0) * static_cast<size_t>(TOPK) * static_cast<size_t>(N);

        slender::kernels::exl3_prefill_group(
            topi_sub, P_cur, TOPK, NEXP, cd.d_pf_grp, cd.d_pf_slot, cd.d_pf_src, stream);

        const size_t h16_need = static_cast<size_t>(P_cur) * static_cast<size_t>(cd.n_ff) * sizeof(uint16_t);
        uint16_t* h16_use = nullptr;
        if (!ep_mode && h16_buf && h16_bytes >= h16_need) {
            h16_use = h16_buf;
        } else if (gu_buf && gu_bytes >= h16_need) {
            h16_use = reinterpret_cast<uint16_t*>(gu_buf);
        } else if (cd.d_pf_h16_ep) {
            h16_use = cd.d_pf_h16_ep;
        } else {
            throw std::runtime_error("exl3_pack: insufficient h16 scratch for EXL3 prefill");
        }

        for (int e0 = 0; e0 < NEXP; e0 += slender::kernels::kExl3PrefillMaxBatch) {
            const int e1 = (std::min)(NEXP, e0 + slender::kernels::kExl3PrefillMaxBatch);
            slender::kernels::Exl3PrefillBatch eb{};
            eb.e0 = e0;
            eb.e1 = e1;
            eb.keep_unrotated_h = false;
            std::memcpy(eb.blob, lptrs + e0, static_cast<size_t>(e1 - e0) * sizeof(const uint8_t*));
            slender::kernels::exl3_prefill_experts(
                eb, NEXP, P_cur, N, cd.n_ff, /*act=*/0,
                cd.d_pf_grp, x_sub, cd.d_pf_src, h16_use, cd.d_pf_dm, stream);
        }

        k_exl3_pf_gather_part<<<static_cast<unsigned>(P_cur), 256, 0, s>>>(
            cd.d_pf_dm, cd.d_pf_slot, topi_sub,
            P_cur, N, ep_mode ? 1 : 0, c, NCARD, part_sub);
        ck_exl3(cudaGetLastError(), "k_exl3_pf_gather_part");
    }
#else
    (void) c; (void) layer; (void) C; (void) x_f16; (void) topi;
    (void) h16_buf; (void) h16_bytes; (void) gu_buf; (void) gu_bytes; (void) part_f32; (void) stream;
#endif
}

size_t Exl3SplitPack::card_bytes(int c) const {
    if (c < 0 || c >= NCARD) return 0;
    const CardData& cd = cards[c];
    constexpr int kCap = MAXT * TOPK;
    return cd.arena_bytes +
           static_cast<size_t>(NL) * static_cast<size_t>(NEXP) * sizeof(uint64_t) +
           static_cast<size_t>(kCap) * (sizeof(unsigned long long) + 2u * sizeof(int32_t)) +
           static_cast<size_t>(kCap + 2) * sizeof(int32_t) +
           cd.dec_scratch_bytes;
}

std::string Exl3SplitPack::summary() const {
    double min_gb = 1e9, max_gb = 0.0;
    for (int c = 0; c < NCARD; ++c) {
        const double gb = static_cast<double>(cards[c].arena_bytes) / (1024.0 * 1024.0 * 1024.0);
        if (gb < min_gb) min_gb = gb;
        if (gb > max_gb) max_gb = gb;
    }
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "EXL3 native %s%d (%d layers x %d experts, n_ff=%d/card, %.2f GiB/card VRAM, 0-ULP H_128)",
                  ep_mode ? "EP" : "TP", NCARD, NL, NEXP, cards[0].n_ff, max_gb);
    return std::string(buf);
}

}  // namespace FNX_NS
