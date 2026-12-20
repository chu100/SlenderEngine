// tests/models/mg_parity_test.cpp - Muse Glimmer 1.5 unit + optional live forward sanity test (MG-1).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "slender/artifact/native_probe.hpp"
#include "models/muse_glimmer/mg_config.hpp"
#include "models/muse_glimmer/mg_model.hpp"
#include "models/muse_glimmer/mg_wdown_split.hpp"
#include "models/muse_glimmer/mg_weights.hpp"
#include "slender/kernels/code_strips.hpp"

int main(int argc, char** argv) {
    using namespace slender::muse_glimmer;
    int checks = 0;
    int fails = 0;
    auto check = [&](bool ok, const char* msg) {
        ++checks;
        if (!ok) {
            std::fprintf(stderr, "FAIL: %s\n", msg);
            ++fails;
        }
    };

    // 1. Placement plan: explicit --no-host-embed (host_embed_mode=0) must charge embed_bytes honestly.
    {
        MgWeights w;
        w.cfg.hidden_size = 6656;
        w.cfg.intermediate_size = 19968;
        w.cfg.vocab_size = 202048;
        w.cfg.num_hidden_layers = 4;
        w.cfg.sliding_window = 512;
        w.cfg.num_key_value_heads = 4;
        w.cfg.head_dim = 128;
        w.cfg.layer_types = {MgLayerKind::SlidingAttention, MgLayerKind::SlidingAttention,
                             MgLayerKind::SlidingAttention, MgLayerKind::FullAttention};
        w.embed_tokens.packed.resize(693'428'224ull);
        w.lm_head.buf.resize(693'428'224ull);
        w.final_norm.bf16.resize(6656);
        w.layers.resize(4);

        const size_t small_vram = 1024ull * 1024ull * 1024ull;  // 1 GiB (cannot fit embed + lm_head + norms)
        const MgPlacementPlan p = compute_mg_placement(w, small_vram, 512, 0, /*host_embed_mode=*/0);
        check(p.embed_on_gpu, "explicit --no-host-embed keeps embed_on_gpu=true");
        check(p.estimated_gpu_bytes >= w.embed_tokens.total_bytes(),
              "explicit --no-host-embed accounts embed_bytes in estimated_gpu_bytes (no silent overcommit)");

        const MgPlacementPlan pa = compute_mg_placement(w, small_vram, 512, 0, /*host_embed_mode=*/-1);
        check(!pa.embed_on_gpu, "auto host_embed moves embed to host when VRAM is tight");
    }

    // 1b. MG-2: 1-col-contiguous W_down repack + exact INT8a zero-skip CPU GEMV parity vs CodeStrips reference.
    {
        check(mg_b4_gpu_rows(6656) == 1504, "B4 GPU rows rounded to 16-row strip boundary (6656 -> 1504)");
        const int R = 32, C = 256;
        slender::kernels::IntGroups desc;
        desc.bits = 4;
        desc.is_signed = false;
        desc.group = 256;
        desc.scale_type = slender::kernels::GroupScale::F16;
        desc.offset.kind = slender::kernels::OffsetKind::PreScaleF16;
        desc.order = slender::kernels::CodeOrder::Col4Interleaved;
        slender::kernels::StripLayout layout;
        std::string err;
        check(slender::kernels::compute_strip_layout(desc, R, C, layout, err), "compute_strip_layout for W_down");
        std::vector<uint8_t> src(static_cast<size_t>(layout.total_bytes), 0u);
        // Set known codes (all = 3), scales = 1.0 (0x3C00), offsets = -1.0 (0xBC00) -> W = (3 - 1) * 1.0 = 2.0
        uint8_t* low = src.data() + layout.low_codes_off;
        std::memset(low, 0x33, static_cast<size_t>(layout.low_codes_bytes));
        uint16_t* sc = reinterpret_cast<uint16_t*>(src.data() + layout.scales_off);
        uint16_t* off = reinterpret_cast<uint16_t*>(src.data() + layout.offsets_off);
        for (size_t i = 0; i < layout.scales_bytes / 2; ++i) sc[i] = 0x3C00u;   // 1.0f16
        for (size_t i = 0; i < layout.offsets_bytes / 2; ++i) off[i] = 0xBC00u;  // -1.0f16

        MgWDown1Col w1c;
        check(pack_wdown_1col(desc, layout, src.data(), 0, R, w1c, err), "pack_wdown_1col succeeds");
        std::vector<float> x(C, 0.0f);
        for (int c = 0; c < C; ++c) x[c] = (c % 2 == 0) ? 1.0f : 0.0f;  // 50% exact zeros
        std::vector<int8_t> qx(C);
        float zfrac = 0.0f;
        const float xs = quantize_int8a_rtne(x.data(), C, qx.data(), &zfrac);
        check(std::fabs(zfrac - 0.5f) < 1e-4f, "quantize_int8a_rtne reports 50% exact zeros");
        MgWDownCpuPool pool(2);
        std::vector<float> y(R, 0.0f);
        pool.gemv_sparse_int8a(w1c, qx.data(), xs, y.data());
        // 128 active entries * 1.0 * W=2.0 = 256.0 exact!
        float max_err = 0.0f;
        for (int r = 0; r < R; ++r) max_err = std::max(max_err, std::fabs(y[r] - 256.0f));
        check(max_err < 1e-3f, "MgWDownCpuPool sparse INT8a matches exact W=2.0 dot product");
    }

    // 2. Optional live checkpoint smoke / parity check: --model <dir> [--tokens 1,2,3]
    std::string model_dir;
    std::vector<int32_t> tokens = {200000, 1234, 5678};
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
            tokens.clear();
            const char* p = argv[++i];
            while (*p) {
                char* end = nullptr;
                long v = std::strtol(p, &end, 10);
                if (end == p) break;
                tokens.push_back(static_cast<int32_t>(v));
                if (*end == ',') p = end + 1;
                else break;
            }
        }
    }

    if (!model_dir.empty()) {
        check(slender::artifact::probe_native_arch(model_dir) == "muse_glimmer",
              "probe_native_arch recognizes muse_glimmer");
        MgOpenOptions opts;
        opts.model_dir = model_dir;
        opts.max_context = 4096;
        std::string err;
        auto m = MuseGlimmerModel::open(opts, err);
        check(m != nullptr, err.empty() ? "MuseGlimmerModel::open failed" : err.c_str());
        if (m) {
            check(m->prefill(tokens.data(), (int64_t) tokens.size(), err), "live prefill ok");
            const float* lg = m->last_logits();
            int n_nan = 0, n_inf = 0;
            for (int i = 0; i < m->vocab(); ++i) {
                if (std::isnan(lg[i])) ++n_nan;
                if (std::isinf(lg[i])) ++n_inf;
            }
            check(n_nan == 0 && n_inf == 0, "live logits have 0 NaN and 0 Inf");
            std::printf("mg_parity_test live argmax=%d (nan=%d inf=%d)\n", m->last_argmax(), n_nan, n_inf);
        }
    }

    if (fails > 0) {
        std::fprintf(stderr, "mg_parity_test: %d/%d checks FAILED\n", fails, checks);
        return 1;
    }
    std::printf("mg_parity_test: %d checks passed\n", checks);
    return 0;
}
