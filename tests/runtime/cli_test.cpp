// tests/runtime/cli_test.cpp - the shared command line (MR-7c, Track U U1).
//
// `--max-context` is the number the engine answers READY with, and the cells the server plans every request against.
// It is parsed here so that any backend can read it without depending on its own parser (a backend's factory runs
// before the parser, and the Inkling 2 backend's session had no way to see it at all: it answered READY with the
// model's 1,000,000 ceiling while the config passed --max-context 32768).  The default matters as much as the flag: a
// command line without one gets the q36 engine's 32768, never "whatever the model could hold".
//
// U1 adds the model-agnostic aliases and `slender.json`; the checks below pin (a) that every alias writes the field its
// family-specific spelling writes, (b) that the old spellings still do exactly what they did, and (c) that a config's
// flags are read as defaults the command line then overrides - never as a replacement for it.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

#include "slender/runtime/cli.hpp"

#include "slender/platform/test_temp.hpp"

namespace {

int checks = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

/// A command line built from literal strings, the way main() hands one to a backend.
struct Line {
    std::vector<std::string> storage;
    std::vector<char*> argv;
    explicit Line(std::initializer_list<const char*> parts) {
        for (const char* p : parts) storage.emplace_back(p);
        for (auto& s : storage) argv.push_back(s.data());
    }
    int argc() const { return (int) argv.size(); }
    char** data() { return argv.data(); }
};

std::string write_temp(const std::string& name, const std::string& text) {
    const std::string path = (slender::test_util::temp_root() / (slender::test_util::unique_tag() + "_" + name)).string();
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(text.data(), (std::streamsize) text.size());
    return path;
}

int parse(std::initializer_list<const char*> parts, slender::runtime::EngineOpts& o) {
    Line line(parts);
    return slender::runtime::parse_engine_args(line.argc(), line.data(), o);
}

}  // namespace

int main() {
    try {
    using slender::runtime::context_from_args;

    // ---- MR-7c: --max-context / --ctx, both spellings, wherever it sits on the line
    {
        char a0[] = "slenderengine", a1[] = "--model", a2[] = "m.gguf", a3[] = "--max-context", a4[] = "32768";
        char* argv[] = {a0, a1, a2, a3, a4};
        check(context_from_args(5, argv, 4096) == 32768, "--max-context is read");
    }
    {
        char a0[] = "slenderengine", a1[] = "--ctx", a2[] = "8192", a3[] = "--serve";
        char* argv[] = {a0, a1, a2, a3};
        check(context_from_args(4, argv, 4096) == 8192, "--ctx is the same flag");
    }
    {
        char a0[] = "slenderengine", a1[] = "--model", a2[] = "m.gguf", a3[] = "--serve", a4[] = "--max-context",
             a5[] = "131072";
        char* argv[] = {a0, a1, a2, a3, a4, a5};
        check(context_from_args(6, argv, 4096) == 131072, "a flag after the mode switch is read too");
    }

    // no flag: the caller's default (the q36 engine's 32768), not the model's ceiling
    {
        char a0[] = "slenderengine", a1[] = "--model", a2[] = "m.gguf", a3[] = "--serve";
        char* argv[] = {a0, a1, a2, a3};
        check(context_from_args(4, argv, 32768) == 32768, "no flag: the default stands");
    }
    {
        char a0[] = "slenderengine";
        char* argv[] = {a0};
        check(context_from_args(1, argv, 32768) == 32768, "an empty line: the default stands");
    }

    // a value is never taken from thin air at the end of the line
    {
        char a0[] = "slenderengine", a1[] = "--max-context";
        char* argv[] = {a0, a1};
        check(context_from_args(2, argv, 32768) == 32768, "a flag with no value leaves the default");
    }

    // ---- U1: the model-agnostic aliases
    {
        // --kv is one spelling for every family, and its value is canonicalised once so a backend cannot disagree
        char a0[] = "slenderengine", a1[] = "--model", a2[] = "m.gguf", a3[] = "--kv", a4[] = "int8";
        char* argv[] = {a0, a1, a2, a3, a4};
        slender::runtime::EngineOpts o;
        check(slender::runtime::parse_engine_args(5, argv, o) == 0, "--kv parses");
        check(o.kv == "q8_0", "--kv int8 is canonicalised to q8_0");
    }
    {
        char a0[] = "slenderengine", a1[] = "--model", a2[] = "m.gguf", a3[] = "--inkling-kv", a4[] = "q4_0";
        char* argv[] = {a0, a1, a2, a3, a4};
        slender::runtime::EngineOpts o;
        check(slender::runtime::parse_engine_args(5, argv, o) == 0, "--inkling-kv still parses");
        check(o.inkling_kv == "q4_0", "--inkling-kv is unchanged by U1 (backwards compatibility)");
    }
    {
        // --sparse-kv / --sparse-topk are the aliases of the Inkling spelling
        char a0[] = "slenderengine", a1[] = "--model", a2[] = "m.gguf", a3[] = "--sparse-kv", a4[] = "--sparse-topk",
             a5[] = "128";
        char* argv[] = {a0, a1, a2, a3, a4, a5};
        slender::runtime::EngineOpts o;
        check(slender::runtime::parse_engine_args(6, argv, o) == 0, "--sparse-kv / --sparse-topk parse");
        check(o.inkling_sparse_kv, "--sparse-kv sets the paged-sparse switch");
        check(o.inkling_sparse_topk == "128", "--sparse-topk sets the page count");
    }
    {
        char a0[] = "slenderengine", a1[] = "--model", a2[] = "m.gguf", a3[] = "--inkling-sparse-kv", a4[] = "--inkling-sparse-topk",
             a5[] = "all";
        char* argv[] = {a0, a1, a2, a3, a4, a5};
        slender::runtime::EngineOpts o;
        check(slender::runtime::parse_engine_args(6, argv, o) == 0, "the Inkling spellings still parse");
        check(o.inkling_sparse_kv && o.inkling_sparse_topk == "all", "the Inkling spellings are unchanged");
    }
    {
        // --vram-budget auto is "no explicit budget"; a number is the GiB --expert-vram already took
        char a0[] = "slenderengine", a1[] = "--model", a2[] = "m.gguf", a3[] = "--vram-budget", a4[] = "auto";
        char* argv[] = {a0, a1, a2, a3, a4};
        slender::runtime::EngineOpts auto_;
        check(slender::runtime::parse_engine_args(5, argv, auto_) == 0, "--vram-budget auto parses");
        check(auto_.expert_vram < 0.0, "--vram-budget auto means the engine sizes it");

        char b0[] = "slenderengine", b1[] = "--model", b2[] = "m.gguf", b3[] = "--vram-budget", b4[] = "8.5";
        char* argv2[] = {b0, b1, b2, b3, b4};
        slender::runtime::EngineOpts fixed;
        check(slender::runtime::parse_engine_args(5, argv2, fixed) == 0, "--vram-budget 8.5 parses");
        check(fixed.expert_vram == 8.5, "--vram-budget <GiB> is the --expert-vram number");
    }
    {
        // --expert-vram keeps its own meaning
        char a0[] = "slenderengine", a1[] = "--model", a2[] = "m.gguf", a3[] = "--expert-vram", a4[] = "6";
        char* argv[] = {a0, a1, a2, a3, a4};
        slender::runtime::EngineOpts o;
        check(slender::runtime::parse_engine_args(5, argv, o) == 0, "--expert-vram still parses");
        check(o.expert_vram == 6.0, "--expert-vram is unchanged by U1");
    }
    {
        // --drafter: auto / none / a path
        char a0[] = "slenderengine", a1[] = "--model", a2[] = "m.gguf", a3[] = "--drafter", a4[] = "auto";
        char* argv[] = {a0, a1, a2, a3, a4};
        slender::runtime::EngineOpts o;
        check(slender::runtime::parse_engine_args(5, argv, o) == 0, "--drafter auto parses");
        check(o.drafter == "auto" && o.drafter_path.empty(), "--drafter auto is the auto-discovery request");

        char b0[] = "slenderengine", b1[] = "--model", b2[] = "m.gguf", b3[] = "--drafter", b4[] = "D:/packs/dspark";
        char* argv2[] = {b0, b1, b2, b3, b4};
        slender::runtime::EngineOpts p;
        check(slender::runtime::parse_engine_args(5, argv2, p) == 0, "--drafter <path> parses");
        check(p.drafter == "path" && p.drafter_path == "D:/packs/dspark", "--drafter <path> keeps the path");

        char c0[] = "slenderengine", c1[] = "--model", c2[] = "m.gguf", c3[] = "--drafter", c4[] = "none";
        char* argv3[] = {c0, c1, c2, c3, c4};
        slender::runtime::EngineOpts n;
        check(slender::runtime::parse_engine_args(5, argv3, n) == 0, "--drafter none parses");
        check(n.drafter == "none", "--drafter none asks for no drafting");
    }
    {
        char a0[] = "slenderengine", a1[] = "--model", a2[] = "m.gguf", a3[] = "--mtp", a4[] = "3";
        char* argv[] = {a0, a1, a2, a3, a4};
        slender::runtime::EngineOpts o;
        check(slender::runtime::parse_engine_args(5, argv, o) == 0, "--mtp still parses");
        check(o.mtp_d == 3, "--mtp is unchanged by U1");
    }

    // ---- U1: --config (slender.json)
    {
        const std::string cfg = write_temp("slender_u1_test.json",
                                           R"({"//": "a defaults file", "max-context": 65536, "kv": "q8_0", "serve": true, "gpu": 0})");
        std::string path = cfg;
        char a0[] = "slenderengine", a1[] = "--model", a2[] = "m.gguf", a3[] = "--config";
        char* argv[] = {a0, a1, a2, a3, path.data()};
        slender::runtime::EngineOpts o;
        check(slender::runtime::parse_engine_args(5, argv, o) == 0, "--config reads the file");
        check(o.config == cfg && !o.config_args.empty(), "--config records the flags it stood for");
        std::string joined;
        for (const auto& s : o.config_args) joined += s + " ";
        check(joined.find("--max-context 65536") != std::string::npos, "a number in the config is a flag value");
        check(joined.find("--serve") != std::string::npos, "a true switch in the config is present");
        check(joined.find("--// ") == std::string::npos, "a // comment key is not a flag");
    }
    {
        // merge_config_argv: the program name first, then the config's flags, then the command line's - so the command
        // line is the later wins, and the --config flag itself does not travel on
        const std::string cfg = write_temp("slender_u1_merge.json", R"({"max-context": 8192, "kv": "q8_0"})");
        char a0[] = "slenderengine", a1[] = "--model", a2[] = "m.gguf", a3[] = "--config", a4[] = "--max-context",
             a5[] = "4096", a6[] = "--tokens", a7[] = "1,2,3";
        std::string path = cfg;
        char* argv[] = {a0, a1, a2, a3, path.data(), a4, a5, a6, a7};
        std::string err;
        const std::vector<std::string> merged = slender::runtime::merge_config_argv(8, argv, cfg, err);
        check(err.empty() && !merged.empty(), "merge_config_argv succeeds");
        check(!merged.empty() && merged[0] == "slenderengine", "the program name stays where every parser looks for it");
        int cfg_at = -1, cli_at = -1;
        for (int i = 0; i < (int) merged.size(); ++i) {
            if (merged[(size_t) i] == "--max-context" && i + 1 < (int) merged.size()) {
                if (merged[(size_t) i + 1] == "8192") cfg_at = i;
                if (merged[(size_t) i + 1] == "4096") cli_at = i;
            }
        }
        check(cfg_at >= 0 && cli_at > cfg_at, "the config's flag comes before the command line's, so the command line wins");
        check(merged.size() > 0 && merged[0] != "--max-context", "a flag never occupies the program-name slot");
        bool has_config = false;
        for (const auto& s : merged) has_config = has_config || s == "--config";
        check(!has_config, "--config itself is not passed on to a backend");
    }
    {
        // a key the engine does not take is refused by name, not ignored
        const std::string cfg = write_temp("slender_u1_bad.json", R"({"no-such-flag": 1})");
        std::vector<std::string> args;
        std::string err;
        check(!slender::runtime::load_config(cfg, args, err), "an unknown config key is refused");
        check(err.find("no-such-flag") != std::string::npos, "and the refusal names the key");
    }
    {
        // a file that is not an object is refused too (a bare list cannot be defaults)
        const std::string cfg = write_temp("slender_u1_list.json", R"(["a", "b"])");
        std::vector<std::string> args;
        std::string err;
        check(!slender::runtime::load_config(cfg, args, err), "a non-object config is refused");
    }

    // ---- U1: kv_name_for, the one spelling table every family reads
    {
        using slender::runtime::kv_name_for;
        check(kv_name_for("q8") == "q8_0" && kv_name_for("int8") == "q8_0", "q8 / int8 -> q8_0");
        check(kv_name_for("f16") == "fp16" && kv_name_for("half") == "fp16", "f16 / half -> fp16");
        check(kv_name_for("fp32") == "f32", "fp32 -> f32");
        check(kv_name_for("q4_k") == "q4_k" && kv_name_for("k8v4") == "k8v4", "the K-quant and hybrid names survive");
        check(kv_name_for("weird") == "weird", "an unknown value is returned unchanged for the family to refuse");
    }

    // ---- --max-new, --n, --eos-ids, --stop-eos, --ignore-eos
    {
        slender::runtime::EngineOpts o;
        check(parse({"slenderengine", "--model", "m.gguf", "--max-new", "512"}, o) == 0, "--max-new parses");
        check(o.n_gen == 512, "--max-new sets n_gen");
    }
    {
        slender::runtime::EngineOpts o;
        check(parse({"slenderengine", "--model", "m.gguf", "--n", "128"}, o) == 0, "--n parses");
        check(o.n_gen == 128, "--n sets n_gen");
    }
    {
        slender::runtime::EngineOpts o;
        check(parse({"slenderengine", "--model", "m.gguf", "--eos-ids", "1,106"}, o) == 0, "--eos-ids parses");
        check(o.stop_eos && !o.ignore_eos, "--eos-ids enables stop_eos");
        check(o.eos_ids.size() == 2 && o.eos_ids[0] == 1 && o.eos_ids[1] == 106, "--eos-ids stores parsed ids");
    }
    {
        slender::runtime::EngineOpts o;
        check(parse({"slenderengine", "--model", "m.gguf", "--stop-eos"}, o) == 0, "--stop-eos parses");
        check(o.stop_eos && !o.ignore_eos, "--stop-eos enables stop_eos");
    }
    {
        slender::runtime::EngineOpts o;
        check(parse({"slenderengine", "--model", "m.gguf", "--stop-eos", "--ignore-eos"}, o) == 0, "--ignore-eos parses");
        check(!o.stop_eos && o.ignore_eos, "--ignore-eos overrides --stop-eos");
    }
    {
        const std::string cfg = write_temp("slender_eos_cfg.json",
                                           R"({"max-new": 256, "eos-ids": "1,106", "stop-eos": true, "ignore-eos": false})");
        std::vector<std::string> args;
        std::string err;
        check(slender::runtime::load_config(cfg, args, err), "config accepts max-new, eos-ids, stop-eos, ignore-eos");
    }
    {
        const std::string cfg = write_temp("slender_tp_cfg.json",
                                           R"({"tp": "auto", "tp-weights": "0.6,0.4"})");
        std::vector<std::string> args;
        std::string err;
        check(slender::runtime::load_config(cfg, args, err), "config accepts tp and tp-weights");
        std::string joined;
        for (const auto& s : args) joined += s + " ";
        check(joined.find("--tp auto") != std::string::npos, "config expands --tp auto");
        check(joined.find("--tp-weights 0.6,0.4") != std::string::npos, "config expands --tp-weights");
    }
    {
        const std::string cfg = write_temp("slender_tp_num_cfg.json",
                                           R"({"tp": 2, "tp-weights": "auto"})");
        std::vector<std::string> args;
        std::string err;
        check(slender::runtime::load_config(cfg, args, err), "config accepts numeric tp and auto tp-weights");
        std::string joined;
        for (const auto& s : args) joined += s + " ";
        check(joined.find("--tp 2") != std::string::npos, "config expands numeric --tp 2");
        check(joined.find("--tp-weights auto") != std::string::npos, "config expands --tp-weights auto");
    }
    {
        // NemoChonk bank / RAM-cache / placement flags are accepted in a flat --config file (kConfigFlags).
        const std::string cfg = write_temp(
            "slender_nemochonk_cfg.json",
            R"({"model":"snap","ssd":"D:/bank/nc_experts.bank","ssd2":"E:/bank/nc_experts.bank","bank":"B","bank2":"B2","ram-cache-gib":8,"ram":6,"host-embed":true,"no-host-embed":false,"vram-slots":32})");
        std::vector<std::string> args;
        std::string err;
        check(slender::runtime::load_config(cfg, args, err), "config accepts NemoChonk bank/RAM/placement flags");
        std::string joined;
        for (const auto& s : args) joined += s + " ";
        check(joined.find("--ssd D:/bank/nc_experts.bank") != std::string::npos, "config expands --ssd");
        check(joined.find("--ssd2 E:/bank/nc_experts.bank") != std::string::npos, "config expands --ssd2");
        check(joined.find("--bank B") != std::string::npos && joined.find("--bank2 B2") != std::string::npos,
              "config expands --bank/--bank2 aliases");
        check(joined.find("--ram-cache-gib 8") != std::string::npos && joined.find("--ram 6") != std::string::npos,
              "config expands --ram-cache-gib/--ram");
        check(joined.find("--host-embed") != std::string::npos, "config expands --host-embed");
        check(joined.find("--no-host-embed") == std::string::npos, "false switch is not emitted");
        check(joined.find("--vram-slots 32") != std::string::npos, "config expands --vram-slots");
    }

    std::fprintf(stderr, "runtime cli: %d checks passed\n", checks);
    return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "runtime_cli_test: unhandled exception: %s\n", e.what());
        return 1;
    }
}

