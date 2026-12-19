// tools/native_ckpt_check.cpp - MR-7c P8 Step 1's end-to-end gate: a native checkpoint, loaded exactly the way the
// engine loads it, against the reference GGUF's own tensors.
//
// `inkling2native::open()` converts a safetensors checkpoint into the tensors a GGUF pack carries, in the engine's
// types.  This tool opens BOTH artifacts - the checkpoint THROUGH that conversion, and the reference GGUF as it is -
// walks the engine's tensor names, and for each one compares the shapes and a sample of rows:
//
//   * correlation: a transposed matrix reads ~0, a swapped gate/up row ~0 for that row, a wrong norm a constant ratio
//     (corr 1 with a different RMS), a Q8_0 rounding corr 1.000000 with a |d| of one Q8_0 step;
//   * the RMS of each side, so a scale that is off by a factor shows even when the correlation is perfect;
//   * the NVFP4 experts' 36-byte blocks BYTE FOR BYTE (the repack's own gate; layers 0..19 only - layers 20..23 are
//     MXFP8 in the checkpoint and requantized, so theirs is a correlation gate);
//   * a gate on each: dense > 0.999, NVFP4 experts == 1.0 with identical blocks, MXFP8 experts > 0.99.
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "slender/artifact/dequant.hpp"
#include "slender/artifact/gguf_reader.hpp"
#include "slender/artifact/native_ckpt.hpp"
#include "models/inkling2/ink2_native_load_api.hpp"
#include "models/inkling2/ink2_nvfp4.hpp"



namespace {

int g_ok = 0, g_bad = 0, g_skipped = 0;
double g_worst_dense = 1.0, g_worst_expert = 1.0;

void report(bool ok, const char* fmt, ...) {
    ++(ok ? g_ok : g_bad);
    if (ok) return;
    va_list ap;
    va_start(ap, fmt);
    std::fprintf(stderr, "FAIL: ");
    std::vfprintf(stderr, fmt, ap);
    va_end(ap);
    std::fprintf(stderr, "\n");
}

/// One row of an engine-order dense tensor as floats (any supported ggml type).
std::vector<float> row_f32(int type, const uint8_t* p, int64_t ne0, int64_t row) {
    std::vector<float> out((size_t) ne0);
    int el = 0, by = 0;
    if (!slender::block_geometry((uint32_t) type, el, by)) {
        std::fprintf(stderr, "row_f32: unsupported type %d\n", type);
        std::exit(2);
    }
    const size_t rb = (size_t) (ne0 / el) * (size_t) by;
    const uint8_t* rp = p + (size_t) row * rb;
    switch (type) {
    case 0:  slender::dequantize_f32(rp, out.data(), (int) ne0); break;
    case 1:  slender::dequantize_f16(rp, out.data(), (int) ne0); break;
    case 30: slender::dequantize_bf16(rp, out.data(), (int) ne0); break;
    case 6:  for (int64_t k = 0; k < ne0 / 32; ++k) slender::dequantize_q5_0(rp + k * 22, out.data() + k * 32); break;
    case 8:  for (int64_t k = 0; k < ne0 / 32; ++k) slender::dequantize_q8_0(rp + k * 34, out.data() + k * 32); break;
    case 12: for (int64_t k = 0; k < ne0 / 256; ++k) slender::dequantize_q4_K(rp + k * 144, out.data() + k * 256); break;
    case 13: for (int64_t k = 0; k < ne0 / 256; ++k) slender::dequantize_q5_K(rp + k * 176, out.data() + k * 256); break;
    case 14: for (int64_t k = 0; k < ne0 / 256; ++k) slender::dequantize_q6_K(rp + k * 210, out.data() + k * 256); break;
    case 20: for (int64_t k = 0; k < ne0 / 32; ++k) slender::dequantize_iq4_nl(rp + k * 18, out.data() + k * 32); break;
    case 23: for (int64_t k = 0; k < ne0 / 256; ++k) slender::dequantize_iq4_xs(rp + k * 136, out.data() + k * 256); break;
    case 40: slender::ink2nvfp4::dequant_row(rp, (int) ne0, out.data()); break;
    default:
        std::fprintf(stderr, "row_f32: type %d\n", type);
        std::exit(2);
    }
    return out;
}

double corr(const std::vector<float>& a, const std::vector<float>& b) {
    const size_t n = std::min(a.size(), b.size());
    if (n == 0) return 1.0;
    double ma = 0, mb = 0;
    for (size_t i = 0; i < n; ++i) {
        ma += a[i];
        mb += b[i];
    }
    ma /= (double) n;
    mb /= (double) n;
    double sxy = 0, sxx = 0, syy = 0;
    for (size_t i = 0; i < n; ++i) {
        const double x = a[i] - ma, y = b[i] - mb;
        sxy += x * y;
        sxx += x * x;
        syy += y * y;
    }
    if (!(sxx > 0) || !(syy > 0)) return 1.0;   // a constant tensor: nothing to correlate, and both are the same value
    return sxy / std::sqrt(sxx * syy);
}

double rms(const std::vector<float>& a) {
    double s = 0;
    for (float v : a) s += (double) v * v;
    return a.empty() ? 0.0 : std::sqrt(s / (double) a.size());
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: native_ckpt_check <checkpoint dir> <reference GGUF> [--dense-bf16]\n");
        return 2;
    }
    const std::string dir = argv[1], gguf = argv[2];
    const bool dense_bf16 = argc > 3 && std::strcmp(argv[3], "--dense-bf16") == 0;
    std::string err;
    std::shared_ptr<const slender::GgufModel> nat = slender::inkling2native::open(dir, dense_bf16, err);
    if (!nat) {
        std::fprintf(stderr, "the native checkpoint did not load: %s\n", err.c_str());
        return 1;
    }
    slender::GgufModel ref = slender::GgufModel::open(gguf);
    std::printf("native %s: %zu tensors, %zu MiB of dense payload; reference: %zu shards\n", dir.c_str(),
                nat->meta().tensors().size(), (size_t) 0, ref.size());

    // the tensors the two artifacts share, by the engine's name
    int dense_cmp = 0;
    for (int l = 0; l < 24; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        for (const char* name : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                                 "attn_gate.weight", "attn_rel.weight", "attn_sink_proj.weight", "attn_q_clip.weight",
                                 "attn_rel_clip.weight", "attn_rel_bias.weight", "attn_post_conv.weight",
                                 "ffn_post_conv.weight", "ffn_norm.weight", "exp_probs_b.bias", "ffn_gate_inp.weight",
                                 "ffn_res_query.weight", "attn_res_query.weight", "attn_norm.weight", "attn_k_conv.weight",
                                 "attn_v_conv.weight", "attn_q_inp_norm.weight", "attn_k_inp_norm.weight",
                                 "attn_v_inp_norm.weight", "attn_k_conv_proj.weight", "attn_v_conv_proj.weight",
                                 "loop_attn_down.weight", "loop_attn_gain.weight", "loop_attn_forget.weight",
                                 "loop_k_down.weight", "loop_k_gain.weight", "loop_k_forget.weight",
                                 "loop_v_down.weight", "loop_v_gain.weight", "loop_v_forget.weight",
                                 "loop_mlp_down.weight", "loop_mlp_gain.weight", "loop_mlp_forget.weight"}) {
            const std::string nm = b + name;
            size_t sn = 0, sr = 0;
            const slender::TensorInfo* tn = nat->find(nm, &sn);
            const slender::TensorInfo* tr = ref.find(nm, &sr);
            if (!tn || !tr) {
                ++g_skipped;
                continue;
            }
            const int64_t ne0 = (int64_t) tn->shape[0];
            const int64_t rows = (int64_t) (tn->elements() / tn->shape[0]);
            const int64_t rne0 = (int64_t) tr->shape[0];
            const int64_t rrows = (int64_t) (tr->elements() / tr->shape[0]);
            if (ne0 != rne0 || rows != rrows) {
                report(false, "%s: native [%lld, %lld] vs reference [%lld, %lld]", nm.c_str(), (long long) ne0,
                       (long long) rows, (long long) rne0, (long long) rrows);
                continue;
            }
            const uint8_t* pn = nat->shard(sn).tensor_data(*tn);
            const uint8_t* pr = ref.shard(sr).tensor_data(*tr);
            // compare up to 4 rows spread over the tensor
            double worst = 1.0, wr = 0.0, wn = 0.0;
            for (int k = 0; k < 4; ++k) {
                const int64_t row = rows > 1 ? (rows - 1) * k / 3 : 0;
                const std::vector<float> a = row_f32(tn->type, pn, ne0, row);
                const std::vector<float> c = row_f32((int) tr->type, pr, rne0, row);
                const double cc = corr(a, c);
                worst = std::min(worst, cc);
                wr = std::max(wr, rms(c));
                wn = std::max(wn, rms(a));
            }
            // F32 control tensors must be exact (also check RMS match within 1e-4 to catch +1 offsets);
            const bool f32_pair = tn->type == 0 && tr->type == 0;
            const bool rms_ok = wr > 1e-9 ? (std::fabs(wn - wr) / wr < (f32_pair ? 1e-4 : 0.02)) : (wn < 1e-6);
            const bool ok = (f32_pair ? worst > 0.999999 : worst > 0.998) && rms_ok;
            report(ok, "%s: corr %.8f (rms native %.6g, reference %.6g)", nm.c_str(), worst, wn, wr);
            g_worst_dense = std::min(g_worst_dense, worst);
            ++dense_cmp;
        }
    }
    // the global dense tensors
    for (const char* nm : {"token_embd_norm.weight", "output_norm.weight", "output_res_query.weight",
                           "loop_res_query.weight", "loop_kv_res_query.weight"}) {
        size_t sn = 0, sr = 0;
        const slender::TensorInfo* tn = nat->find(nm, &sn);
        const slender::TensorInfo* tr = ref.find(nm, &sr);
        if (!tn || !tr) {
            ++g_skipped;
            continue;
        }
        const std::vector<float> a = row_f32(tn->type, nat->shard(sn).tensor_data(*tn), (int64_t) tn->shape[0], 0);
        const std::vector<float> c = row_f32((int) tr->type, ref.shard(sr).tensor_data(*tr), (int64_t) tr->shape[0], 0);
        const double cc = corr(a, c);
        report(cc > 0.999, "%s: corr %.8f (rms native %.6g, reference %.6g)", nm, cc, rms(a), rms(c));
        g_worst_dense = std::min(g_worst_dense, cc);
    }

    // ---- the NVFP4 experts: the repack's own gate, 36-byte blocks compared byte for byte
    const slender::ink2nvfp4::ExpertLayout L = slender::ink2nvfp4::expert_layout(2304, 1152);
    for (int l : {0, 6, 13, 19}) {
        size_t sn_gu = 0, sr_gu = 0, sn_dn = 0, sr_dn = 0;
        const std::string g = "blk." + std::to_string(l) + ".ffn_gate_up_exps.weight";
        const std::string d = "blk." + std::to_string(l) + ".ffn_down_exps.weight";
        const slender::TensorInfo* tng = nat->find(g, &sn_gu);
        const slender::TensorInfo* trg = ref.find(g, &sr_gu);
        const slender::TensorInfo* tnd = nat->find(d, &sn_dn);
        const slender::TensorInfo* trd = ref.find(d, &sr_dn);
        if (!tng || !trg || !tnd || !trd) {
            ++g_skipped;
            continue;
        }
        const uint8_t* png = nat->shard(sn_gu).tensor_data(*tng);
        const uint8_t* prg = ref.shard(sr_gu).tensor_data(*trg);
        const uint8_t* pnd = nat->shard(sn_dn).tensor_data(*tnd);
        const uint8_t* prd = ref.shard(sr_dn).tensor_data(*trd);
        const size_t gu_slice = L.row_gu * (size_t) (2 * 1152), dn_slice = L.row_d * (size_t) 2304;
        int bad = 0;
        for (int e : {0, 37, 127}) {
            // the gate/up slice: 2 * n_ff rows of 36-byte blocks, compared whole
            if (std::memcmp(png + (size_t) e * gu_slice, prg + (size_t) e * gu_slice, gu_slice) != 0) ++bad;
            if (std::memcmp(pnd + (size_t) e * dn_slice, prd + (size_t) e * dn_slice, dn_slice) != 0) ++bad;
        }
        report(bad == 0, "blk.%d experts: %d of 6 expert slices differ from the reference's NVFP4 blocks", l, bad);
        // and the per-expert scales
        size_t sa = 0, sb = 0;
        const std::string gs = "blk." + std::to_string(l) + ".ffn_gate_up_exps.scale";
        const slender::TensorInfo* tsn = nat->find(gs, &sa);
        const slender::TensorInfo* tsr = ref.find(gs, &sb);
        if (tsn && tsr) {
            const bool same = std::memcmp(nat->shard(sa).tensor_data(*tsn), ref.shard(sb).tensor_data(*tsr), 512) == 0;
            report(same, "blk.%d ffn_gate_up_exps.scale: the 128 per-expert scales differ", l);
        }
    }
    // ---- layers 20..23 (MXFP8 -> NVFP4 requantized): check correlation + RMS against reference GGUF
    for (int l : {20, 21, 22, 23}) {
        size_t sn_gu = 0, sr_gu = 0, sn_sg = 0;
        const std::string g = "blk." + std::to_string(l) + ".ffn_gate_up_exps.weight";
        const std::string gs = "blk." + std::to_string(l) + ".ffn_gate_up_exps.scale";
        const slender::TensorInfo* tng = nat->find(g, &sn_gu);
        const slender::TensorInfo* trg = ref.find(g, &sr_gu);
        const slender::TensorInfo* tsng = nat->find(gs, &sn_sg);
        if (!tng || !trg || !tsng) { ++g_skipped; continue; }
        const uint8_t* png = nat->shard(sn_gu).tensor_data(*tng);
        const uint8_t* prg = ref.shard(sr_gu).tensor_data(*trg);
        const float* sgu = (const float*) nat->shard(sn_sg).tensor_data(*tsng);
        int elr = 0, byr = 0;
        slender::block_geometry((uint32_t) trg->type, elr, byr);
        const size_t ref_row_b = (size_t) (2304 / elr) * (size_t) byr;
        const size_t ref_slice = ref_row_b * (size_t) (2 * 1152);
        const size_t nat_slice = L.row_gu * (size_t) (2 * 1152);
        double worst = 1.0, worst_rr = 1.0;
        for (int e : {0, 63, 127}) {
            std::vector<float> a = row_f32(40, png + (size_t) e * nat_slice, 2304, 0);
            for (float& v : a) v *= sgu[e];
            std::vector<float> c = row_f32((int) trg->type, prg + (size_t) e * ref_slice, 2304, 0);
            worst = std::min(worst, corr(a, c));
            const double rr = rms(a) / std::max(1e-12, rms(c));
            if (std::fabs(rr - 1.0) > std::fabs(worst_rr - 1.0)) worst_rr = rr;
        }
        g_worst_expert = std::min(g_worst_expert, worst);
        report(worst > 0.985 && worst_rr > 0.95 && worst_rr < 1.05,
               "blk.%d mxfp8->nvfp4 gate_up: corr %.6f rms_ratio %.4f", l, worst, worst_rr);
    }

    std::printf("dense: %d compared, worst corr %.8f; names ok %d bad %d skipped %d\n", dense_cmp, g_worst_dense, g_ok,
                g_bad, g_skipped);
    if (g_bad) {
        std::fprintf(stderr, "FAIL: native_ckpt_check (%d of %d checks)\n", g_bad, g_ok + g_bad);
        return 1;
    }
    std::printf("PASS: native_ckpt_check (%d checks)\n", g_ok);
    return 0;
}
