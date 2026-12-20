// src/core/peer_experts.cpp - see include/slender/core/peer_experts.hpp.
#include "slender/core/peer_experts.hpp"

#include "slender/core/device.hpp"   // primary_device() (SLENDER_PRIMARY_DEVICE)
#include "slender/kernels/cpu/expert_layout.hpp"
#include "slender/kernels/cpu/hadamard.hpp"
#include "slender/kernels/elementwise.hpp"
#include "slender/kernels/exl3_kernels.hpp"
#include "slender/kernels/iq_kernels.hpp"
#include "slender/kernels/quantize_act.hpp"
#include "slender/kernels/s2_expert_grouped.hpp"
#include "slender/kernels/window_limits.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace slender::core {

static bool g_peer_portable = false;
void set_peer_portable(bool on) { g_peer_portable = on; }
bool peer_portable() { return g_peer_portable; }

namespace {

constexpr int64_t kDefaultH = slender::kernels::cpu::H;
constexpr int64_t CAP = slender::kernels::kWindowMaxT * 16;   // entries per layer: a window's rows x up to top-16

struct Meta {                           // one block, uploaded with one copy per layer
    unsigned long long ptr[CAP];
    int32_t start[CAP + 1];
    int32_t dst[CAP];
    int32_t tok[CAP];
    int32_t count[4];                   // [0] groups, [1] entries
    int32_t tier_count[slender::kernels::cpu::kMaxExpertTiers];
    int32_t out_row[CAP];               // multi-GPU: compact row -> entry row in the host `out`
};

/// Switches the calling thread to `dev` and back.  The engine's own thread lives on device 0.
struct On {
    int prev = 0;
    explicit On(int dev) { cudaGetDevice(&prev); if (prev != dev) cudaSetDevice(dev); }
    ~On() { int cur = 0; cudaGetDevice(&cur); if (cur != prev) cudaSetDevice(prev); }
};

/// #2666: `cudaDeviceCanAccessPeer` said yes and `cudaDeviceEnablePeerAccess` succeeded, and on a pair of GPUs behind a host bridge
/// (2x RTX A4000, "PHB" in nvidia-smi topo) `cudaMemcpyPeerAsync` then returned success having moved nothing: the peer's input rows
/// were zeros and the rows it sent back never arrived, so the first prompt's MoE output was garbage and the logits NaN.  Without
/// peer access enabled the same copies are right (the driver stages them).  So the pair is asked once, with a small copy each way,
/// whether the direct path really carries data.  true = both ways exact (or nothing could be tested: the old trust is kept).
bool p2p_copies_data(int device) {
    constexpr size_t kN = 1 << 14;   // floats
    std::vector<float> h(kN), back(kN);
    for (size_t i = 0; i < kN; ++i) h[i] = 1.0f + (float) ((i * 2654435761u) % 4093u);
    float* d[2] = {nullptr, nullptr};
    const int dev[2] = {primary_device(), device};
    bool ok = true, tested = true;
    for (int k = 0; k < 2 && tested; ++k) {
        On on(dev[k]);
        if (cudaMalloc((void**) &d[k], kN * 4) != cudaSuccess) { cudaGetLastError(); tested = false; }
    }
    for (int dir = 0; dir < 2 && tested && ok; ++dir) {   // 0: device 0 -> peer, 1: peer -> device 0
        const int from = dir == 0 ? 0 : 1, to = 1 - from;
        {
            On on(dev[from]);
            if (cudaMemcpy(d[from], h.data(), kN * 4, cudaMemcpyHostToDevice) != cudaSuccess) { tested = false; break; }
        }
        {
            On on(dev[to]);
            if (cudaMemset(d[to], 0, kN * 4) != cudaSuccess) { tested = false; break; }
        }
        if (cudaMemcpyPeer(d[to], dev[to], d[from], dev[from], kN * 4) != cudaSuccess) { tested = false; break; }
        {
            On on(dev[to]);
            if (cudaMemcpy(back.data(), d[to], kN * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { tested = false; break; }
        }
        ok = std::memcmp(back.data(), h.data(), kN * 4) == 0;
    }
    for (int k = 0; k < 2; ++k)
        if (d[k] != nullptr) { On on(dev[k]); cudaFree(d[k]); }
    if (!tested) { cudaGetLastError(); return true; }
    return ok;
}

bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("peer experts: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

}  // namespace

PeerExperts::~PeerExperts() { close(); }

void PeerExperts::close() {
    if (device_ < 0) return;
    {
        On on(device_);
        if (stream_) cudaStreamSynchronize(stream_);
        if (refill_) cudaStreamSynchronize(refill_);
        cache_.close();
        if (d_x_) cudaFree(d_x_);
        if (d_out_) cudaFree(d_out_);
        if (d_meta_) cudaFree(d_meta_);
        if (d_q8_) cudaFree(d_q8_);
        if (d_scratch_) cudaFree(d_scratch_);
        if (h_x_) cudaFreeHost(h_x_);
        if (h_out_) cudaFreeHost(h_out_);
        if (h_meta_) cudaFreeHost(h_meta_);
        if (refill_ev_) cudaEventDestroy(refill_ev_);
        if (stream_) cudaStreamDestroy(stream_);
        if (refill_) cudaStreamDestroy(refill_);
    }
    d_x_ = d_out_ = h_x_ = h_out_ = nullptr;
    d_meta_ = h_meta_ = d_scratch_ = nullptr;
    d_q8_ = nullptr;
    d_sx_ = d_sh_ = nullptr;
    stream_ = refill_ = nullptr;
    refill_ev_ = nullptr;
    device_ = -1;
}

bool PeerExperts::open(int device, const std::vector<std::pair<int32_t, int32_t>>& ranked, const ExpertCache& primary,
                       ExpertSource& src, int64_t n_layers, int64_t n_expert, int reserve_mib, int64_t max_slots,
                       std::string& err) {
    close();
    int count = 0;
    if (!ck(cudaGetDeviceCount(&count), "cudaGetDeviceCount", err)) return false;
    if (device < 0 || device >= count || device == primary_device()) {
        err = "peer experts: CUDA device " + std::to_string(device) + " is not a valid secondary visible device (" +
              std::to_string(count) + " devices; primary is " + std::to_string(primary_device()) +
              "; set CUDA_VISIBLE_DEVICES)";
        return false;
    }
    const auto& lay = slender::kernels::cpu::expert_layout();
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    src_ = &src;
    res_.assign((size_t) (n_layers * n_expert), kNotResident);
    {   // direct access both ways (NVLink or another P2P path): the prompt path copies activations and results over it
        int a = 0, b = 0;
        cudaDeviceCanAccessPeer(&a, primary_device(), device);
        cudaDeviceCanAccessPeer(&b, device, primary_device());
        if (const char* np = std::getenv("SLENDER_PEER_NO_P2P"); np != nullptr && std::atoi(np) != 0) a = 0;   // test knob: pretend the pair has no P2P
        p2p_ = a && b;
        if (p2p_) {
            On on0(primary_device());
            cudaError_t e0 = cudaDeviceEnablePeerAccess(device, 0);
            if (e0 == cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); e0 = cudaSuccess; }
            On on1(device);
            cudaError_t e1 = cudaDeviceEnablePeerAccess(primary_device(), 0);
            if (e1 == cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); e1 = cudaSuccess; }
            p2p_ = e0 == cudaSuccess && e1 == cudaSuccess;
            // recommend, never force: the direct path is used only if a test copy each way arrives exact (#2666)
            if (p2p_ && !p2p_copies_data(device)) {
                std::fprintf(stderr, "slenderengine: peer GPU %d: peer access is enabled but a test copy between the two GPUs arrived wrong "
                                     "(a host bridge between them, no real P2P): the prompt path takes the host route instead "
                                     "(SLENDER_PEER_NO_P2P=1 does that by hand)\n", device);
                { On q0(primary_device()); cudaDeviceDisablePeerAccess(device); cudaGetLastError(); }
                { On q1(device); cudaDeviceDisablePeerAccess(primary_device()); cudaGetLastError(); }
                p2p_ = false;
            }
        }
    }
    On on(device);
    device_ = device;
    // scratch first, so the slots take what is really left
    int64_t max_embd = kDefaultH;
    int64_t max_ff = slender::kernels::cpu::FF;
    if (lay.native) {
        for (int64_t l = 0; l < (int64_t) lay.fmt.size(); ++l) {
            const int nt = lay.num_tiers(l);
            for (int ti = 0; ti < nt; ++ti) {
                const auto& f = lay.tier_format(l, ti);
                if (f.n_embd > max_embd) max_embd = f.n_embd;
                if (f.n_ff > max_ff) max_ff = f.n_ff;
            }
        }
    }
    max_embd_ = max_embd;
    max_ff_ = max_ff;
    const size_t scratch = std::max<size_t>((size_t) slender::kernels::moe_hit_grouped_scratch_bytes(CAP, max_embd_, max_ff_),
                                            slender::kernels::native_expert_scratch_bytes(CAP, max_ff_));
    const bool alloc_ok =
        ck(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "stream", err) &&
        ck(cudaStreamCreateWithFlags(&refill_, cudaStreamNonBlocking), "refill stream", err) &&
        ck(cudaEventCreateWithFlags(&refill_ev_, cudaEventDisableTiming), "event", err) &&
        ck(cudaHostAlloc((void**) &h_x_, (size_t) CAP * (size_t) max_embd_ * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped), "input staging", err) &&
        ck(cudaHostAlloc((void**) &h_out_, (size_t) CAP * (size_t) max_embd_ * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped), "result staging", err) &&
        ck(cudaHostAlloc(&h_meta_, sizeof(Meta), cudaHostAllocPortable | cudaHostAllocMapped), "plan staging", err) &&
        ck(cudaMalloc((void**) &d_x_, (size_t) CAP * (size_t) max_embd_ * sizeof(float)), "input", err) &&
        ck(cudaMalloc((void**) &d_out_, (size_t) CAP * (size_t) max_embd_ * sizeof(float)), "result", err) &&
        ck(cudaMalloc(&d_meta_, sizeof(Meta)), "plan", err) &&
        ck(cudaMalloc((void**) &d_q8_, (size_t) CAP * (size_t) (max_embd_ / 32) * 36), "activations", err) &&
        ck(cudaMalloc(&d_scratch_, scratch), "scratch", err);
    if (!alloc_ok) { close(); return false; }
    if (slender::kernels::cpu::hadamard_spec().any()) {   // APR: this device's copies of the sign vectors
        const int64_t h_sign = lay.native && !lay.fmt.empty() && lay.fmt[0].n_embd > 0 ? lay.fmt[0].n_embd : max_embd_;
        const int64_t ff_sign = lay.native && !lay.fmt.empty() && lay.fmt[0].n_ff > 0 ? lay.fmt[0].n_ff : max_ff_;
        d_sx_ = slender::kernels::hadamard_device_signs(slender::kernels::cpu::hadamard_signs((int) h_sign), (int) h_sign);
        d_sh_ = slender::kernels::hadamard_device_signs(slender::kernels::cpu::hadamard_signs((int) ff_sign), (int) ff_sign);
    }

    // the pairs the primary does not hold, in rank order, as many as fit
    size_t free_b = 0, total_b = 0;
    if (!ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo", err)) { close(); return false; }
    const uint64_t reserve = (uint64_t) std::max(reserve_mib, 128) << 20;
    const uint64_t budget = free_b > reserve ? free_b - reserve : 0;
    std::vector<std::pair<int32_t, int32_t>> pick;
    std::vector<int64_t> sizes;
    uint64_t used = 0;
    for (const auto& pr : ranked) {
        if (primary.slot_of(pr.first, pr.second) >= 0) continue;
        const uint64_t b = lay.blob_bytes(pr.first, pr.second);
        const uint64_t b256 = lay.native ? (b + 255) / 256 * 256 : lay.max_blob;
        if (used + b256 > budget) break;
        if (max_slots > 0 && (int64_t) pick.size() >= max_slots) break;
        used += b256;
        pick.push_back(pr);
        sizes.push_back((int64_t) b);
    }
    if (pick.empty()) { err = "peer experts: no room or no expert left for the peer"; close(); return false; }
    const bool opened = lay.native ? cache_.open_sized(sizes, n_layers, n_expert, err)
                                   : cache_.open((int64_t) pick.size(), n_layers, n_expert, (int64_t) lay.max_blob, err);
    if (!opened) { err = "peer experts: " + err; close(); return false; }
    // open() zeroes the arena with cudaMemset on the legacy stream, which is not ordered against the non-blocking
    // refill stream: wait for it, or the zeroing can land on top of the fills
    if (!ck(cudaDeviceSynchronize(), "arena zeroing", err)) { close(); return false; }
    // mapped reads: advise the next kAhead pairs so their reads overlap
    constexpr size_t kAhead = 256;
    const bool advise = src.advise_pairs(pick.data(), (int64_t) std::min(kAhead, pick.size()));
    for (size_t i = 0; i < pick.size(); ++i) {
        const auto& pr = pick[i];
        if (advise && i + kAhead < pick.size()) (void) src.advise_pairs(&pick[i + kAhead], 1);
        const int32_t slot = cache_.admit(pr.first, pr.second);
        const uint8_t* b = src.blob(pr.first, pr.second);
        if (slot < 0 || b == nullptr || !cache_.fill_slot(slot, b, refill_, err, (int64_t) lay.blob_bytes(pr.first, pr.second))) {
            err = "peer experts: fill failed: " + err;
            close();
            return false;
        }
        src.note_async_read(b, refill_);   // #1237
        res_[(size_t) (pr.first * n_expert + pr.second)] = slot;
    }
    if (!ck(cudaStreamSynchronize(refill_), "fill", err)) { close(); return false; }
    const auto& f0 = pick.front();
    if (!cache_.verify_slot(res_[(size_t) (f0.first * n_expert + f0.second)], src.blob(f0.first, f0.second), err,
                            (int64_t) lay.blob_bytes(f0.first, f0.second))) {
        err = "peer experts: " + err;
        close();
        return false;
    }
    resident_ = (int64_t) pick.size();
    return true;
}

bool PeerExperts::launch(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok, int64_t k,
                         const int32_t* kind, std::string& err, float* out) {
    launched_direct_ = false;
    launched_rows_ = 0;
    row_of_.clear();
    const int64_t n = n_tok * k;
    if (n > CAP) { err = "peer experts: window too large"; return false; }
    if (p2p_offloaded_) {
        // MG15: P2pExpertPool runs this peer directly from GPU 0 over PLX P2P (zero host bounce).
        for (int64_t i = 0; i < n; ++i) {
            if (kind[i] != 2) continue;
            ++entries_;
            bool seen = false;
            for (int64_t j = 0; j < i; ++j)
                if (kind[j] == 2 && ids[j] == ids[i]) { seen = true; break; }
            if (!seen) ++experts_;
        }
        return true;
    }
    const auto& lay = slender::kernels::cpu::expert_layout();
    const int64_t embd = (lay.native && layer >= 0 && (size_t) layer < lay.fmt.size() && lay.fmt[(size_t) layer].n_embd > 0)
                             ? lay.fmt[(size_t) layer].n_embd
                             : kDefaultH;
    launched_embd_ = embd;
    static const bool direct_env = [] { const char* v = std::getenv("SLENDER_PEER_DIRECT"); return v == nullptr || std::atoi(v) != 0; }();
    const bool direct = direct_env && out != nullptr;
    Meta& m = *(Meta*) h_meta_;
    const bool mixed_layer = lay.native && lay.has_cold(layer);
    const int nt = mixed_layer ? lay.num_tiers(layer) : 1;
    bool all_exl3_l = false;
    int bpw_g_u = 0, bpw_u_u = 0, bpw_d_u = 0;
    if (lay.native && (size_t) layer < lay.fmt.size()) {
        all_exl3_l = (nt > 0);
        for (int ti = 0; ti < nt && all_exl3_l; ++ti) {
            const auto& tf = lay.tier_format(layer, ti);
            if (!slender::kernels::is_exl3_type(tf.gu_type) ||
                !slender::kernels::is_exl3_type(tf.eff_up_type()) ||
                !slender::kernels::is_exl3_type(tf.d_type)) {
                all_exl3_l = false;
                break;
            }
            const int bg = slender::kernels::exl3_bpw_x2(tf.gu_type);
            const int bu = slender::kernels::exl3_bpw_x2(tf.eff_up_type());
            const int bd = slender::kernels::exl3_bpw_x2(tf.d_type);
            if (ti == 0) {
                bpw_g_u = bg; bpw_u_u = bu; bpw_d_u = bd;
            } else {
                if (bg != bpw_g_u) bpw_g_u = 0;
                if (bu != bpw_u_u) bpw_u_u = 0;
                if (bd != bpw_d_u) bpw_d_u = 0;
            }
        }
    }
    const bool partition_by_tier = mixed_layer && !all_exl3_l;
    int tier_g0[slender::kernels::cpu::kMaxExpertTiers] = {};
    int tier_gn[slender::kernels::cpu::kMaxExpertTiers] = {};
    for (int ti = 0; ti < slender::kernels::cpu::kMaxExpertTiers; ++ti) m.tier_count[ti] = 0;
    int groups = 0, rows = 0;
    // distinct experts in routing order (partitioned by tier only when mixed non-all-EXL3)
    const int pass_cnt = partition_by_tier ? nt : 1;
    for (int pass = 0; pass < pass_cnt; ++pass) {
        tier_g0[pass] = groups;
        for (int64_t i = 0; i < n; ++i) {
            if (kind[i] != 2) continue;
            if (partition_by_tier && (int) lay.expert_tier(layer, ids[i]) != pass) continue;
            bool seen = false;
            for (int64_t j = 0; j < i; ++j)
                if (kind[j] == 2 && ids[j] == ids[i]) { seen = true; break; }
            if (seen) continue;
            const int32_t slot = res_[(size_t) (layer * n_expert_ + ids[i])];
            if (slot < 0) { err = "peer experts: an entry was planned for the peer but is not resident"; return false; }
            m.ptr[groups] = (unsigned long long) cache_.device_slot(slot);
            m.start[groups] = rows;
            for (int64_t j = i; j < n; ++j)
                if (kind[j] == 2 && ids[j] == ids[i]) {
                    m.dst[rows] = rows;
                    m.tok[rows] = (int32_t) (j / k);
                    m.out_row[rows] = (int32_t) j;
                    row_of_.push_back((int32_t) j);
                    ++rows;
                }
            ++groups;
            ++experts_;
        }
        tier_gn[pass] = groups - tier_g0[pass];
        m.tier_count[pass] = tier_gn[pass];
    }
    if (groups == 0) return true;
    m.start[groups] = rows;
    m.count[0] = groups;
    m.count[1] = rows;
    entries_ += rows;
    launched_rows_ = rows;
    // direct: x is the verifier's pinned (portable) doorbell row block - copied from where it is
    if (!direct) std::memcpy(h_x_, x, (size_t) (n_tok * embd) * sizeof(float));
    On on(device_);
    const cudaStream_t s = stream_;
    if (!ck(cudaMemcpyAsync(d_x_, direct ? x : h_x_, (size_t) (n_tok * embd) * sizeof(float), cudaMemcpyHostToDevice, s), "input", err) ||
        !ck(cudaMemcpyAsync(d_meta_, h_meta_, sizeof(Meta), cudaMemcpyHostToDevice, s), "plan", err))
        return false;
    Meta* dm = (Meta*) d_meta_;
    if (lay.native) {
        if (all_exl3_l) {
            const auto& f0 = lay.tier_format(layer, 0);
            slender::kernels::exl3_expert_grouped_mixed(
                f0.n_embd, f0.n_ff, 0, bpw_g_u, bpw_u_u, bpw_d_u,
                dm->ptr, dm->start, dm->count, dm->dst, dm->tok, groups, rows,
                d_x_, d_scratch_, d_out_, s);
        } else if (partition_by_tier) {
            bool q8_ready = false;
            const auto& f0 = lay.fmt[(size_t) layer];
            for (int ti = 0; ti < nt; ++ti) {
                if (tier_gn[ti] <= 0) continue;
                const auto& tf = lay.tier_format(layer, ti);
                const bool tier_exl3 = slender::kernels::is_exl3_type(tf.gu_type) &&
                                       slender::kernels::is_exl3_type(tf.eff_up_type()) &&
                                       slender::kernels::is_exl3_type(tf.d_type);
                if (!tier_exl3 && !q8_ready) {
                    if (f0.had_gu) slender::kernels::hadamard_rows(d_x_, d_x_, n_tok, embd, f0.had_block, d_sx_, s);
                    slender::kernels::quantize_q8_1_rows(d_x_, n_tok, embd, d_q8_, s);
                    q8_ready = true;
                }
                auto L = slender::kernels::native_expert_layout(tf.gu_type, tf.eff_up_type(), tf.d_type, tf.n_embd, tf.n_ff);
                if (tf.had_d) { L.had_block = tf.had_block; L.d_signs = d_sh_; }
                slender::kernels::native_expert_grouped(L, dm->ptr + tier_g0[ti], dm->start + tier_g0[ti],
                                                       &dm->tier_count[ti], dm->dst, dm->tok, tier_gn[ti], rows,
                                                       d_q8_, d_scratch_, d_out_, s, 0, d_x_);
            }
        } else {
            const auto& f = lay.fmt[(size_t) layer];
            // APR: Hadamard-folded gate/up take H (s * x); d_x_ is this device's private copy, rotated in place
            if (f.had_gu) slender::kernels::hadamard_rows(d_x_, d_x_, n_tok, embd, f.had_block, d_sx_, s);
            slender::kernels::quantize_q8_1_rows(d_x_, n_tok, embd, d_q8_, s);
            auto L = slender::kernels::native_expert_layout(f.gu_type, f.eff_up_type(), f.d_type, f.n_embd, f.n_ff);
            if (f.had_d) { L.had_block = f.had_block; L.d_signs = d_sh_; }
            slender::kernels::native_expert_grouped(L, dm->ptr, dm->start, dm->count, dm->dst, dm->tok, groups, rows, d_q8_,
                                                   d_scratch_, d_out_, s, 0, d_x_);
        }
    } else {
        err = "peer experts: only native packs are supported";
        return false;
    }
    if (direct) {   // the rows straight into the host `out` (zero-copy, coalesced float4 writes)
        try {
            slender::kernels::scatter_rows_f32(d_out_, out, dm->out_row, rows, embd, s);
        } catch (const std::exception& e) { err = std::string("peer experts: scatter: ") + e.what(); return false; }
        launched_direct_ = true;
        return true;
    }
    return ck(cudaMemcpyAsync(h_out_, d_out_, (size_t) rows * (size_t) embd * sizeof(float), cudaMemcpyDeviceToHost, s),
              "results", err);
}

bool PeerExperts::finish(float* out, std::string& err) {
    if (p2p_offloaded_ || launched_rows_ == 0) return true;
    const auto t0 = std::chrono::steady_clock::now();
    {
        On on(device_);
        // spin on the stream (a blocking sync would sleep the pool thread and wake it late)
        cudaError_t e;
        while ((e = cudaStreamQuery(stream_)) == cudaErrorNotReady) {
        }
        if (!ck(e, "finish", err)) return false;
    }
    ms_wait += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (launched_direct_) { launched_rows_ = 0; return true; }
    for (size_t r = 0; r < row_of_.size(); ++r)
        std::memcpy(out + (size_t) row_of_[r] * (size_t) launched_embd_,
                    h_out_ + r * (size_t) launched_embd_, (size_t) launched_embd_ * sizeof(float));
    launched_rows_ = 0;
    return true;
}

bool PeerExperts::adapt(const float* usage, const int32_t* res0, int max_swaps, std::string& err) {
    if (!pending_.empty() || max_swaps <= 0) return true;
    const auto& lay = slender::kernels::cpu::expert_layout();
    struct Swap { float gain; int32_t layer, in, out; };
    std::vector<Swap> swaps;
    std::vector<std::pair<float, int32_t>> cand, vict;
    for (int64_t l = 0; l < n_layers_; ++l) {
        cand.clear();
        vict.clear();
        const float* u = usage + l * n_expert_;
        const int32_t* r0 = res0 + l * n_expert_;
        const int32_t* r1 = res_.data() + l * n_expert_;
        for (int32_t e = 0; e < (int32_t) n_expert_; ++e) {
            if (r1[e] >= 0) vict.emplace_back(u[e], e);
            else if (r0[e] < 0 && u[e] >= 2.0f) cand.emplace_back(u[e], e);
        }
        if (cand.empty() || vict.empty()) continue;
        std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
        const size_t nc = std::min(cand.size(), vict.size());
        std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(),
                          [](auto& a, auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < nc; ++i) {
            if (cand[i].first < vict[i].first + 1.5f) break;
            swaps.push_back({cand[i].first - vict[i].first, (int32_t) l, cand[i].second, vict[i].second});
        }
    }
    if (swaps.empty()) return true;
    std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
    if ((int) swaps.size() > max_swaps) swaps.resize((size_t) max_swaps);
    On on(device_);
    for (const Swap& s : swaps) {
        const size_t in = (size_t) (s.layer * n_expert_ + s.in), out = (size_t) (s.layer * n_expert_ + s.out);
        const int32_t slot = res_[out];
        const uint8_t* b = src_->blob(s.layer, s.in);
        const uint64_t in_bytes = lay.blob_bytes(s.layer, s.in);
        if (slot < 0 || b == nullptr || cache_.slot_room(slot) < in_bytes) continue;
        if (!ck(cudaMemcpyAsync(cache_.device_slot(slot), b, (size_t) in_bytes, cudaMemcpyHostToDevice,
                                refill_), "refill", err))
            return false;
        res_[out] = kNotResident;              // evicted now: the CPU computes it meanwhile
        pending_.emplace_back((int32_t) in, slot);
        ++swaps_;
    }
    return ck(cudaEventRecord(refill_ev_, refill_), "refill event", err);
}

void PeerExperts::apply_pending(bool wait) {
    if (pending_.empty()) return;
    {
        On on(device_);
        if (wait) cudaEventSynchronize(refill_ev_);
        else if (cudaEventQuery(refill_ev_) != cudaSuccess) return;
    }
    for (const auto& [i, slot] : pending_) res_[(size_t) i] = slot;
    pending_.clear();
}

}  // namespace slender::core
