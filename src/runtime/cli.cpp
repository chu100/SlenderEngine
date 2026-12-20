// src/runtime/cli.cpp - the shared command line.  Moved verbatim out of the q36 engine's entry path (MR-4): same
// names, same defaults, same messages, so a run behaves exactly as it did before the move.
//
// Track U U1 adds the model-agnostic aliases below the family-specific names.  Every alias writes the field its old name
// writes; none of the old names is removed, and a command line that carries both is read old-name-then-alias, which is
// what a caller that wraps one in the other expects.  `--config` is the one addition that has to reach a backend: its
// flags are expanded into a vector a caller passes BESIDE argv (merge_config_argv), never spliced into argv in place.
#include "slender/runtime/cli.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>

#include "slender/artifact/json.hpp"

namespace slender::runtime {

namespace {

/// The flags `--config` may carry, with whether each takes a value.  A flat JSON key that is not on this list is
/// refused by name rather than ignored: `slender.json` is a defaults file, and a typo that silently does nothing is the
/// one failure mode a config must not have.
struct ConfigFlag {
    const char* name;
    bool takes_value;
};

const ConfigFlag kConfigFlags[] = {
    {"model", true},        {"native", true},       {"max-context", true},  {"ctx", true},
    {"chunk", true},        {"prefill", true},      {"max-new", true},      {"n", true},
    {"tokens", true},       {"force", true},        {"emb", true},          {"dump-full-logits", true},
    {"bench-pp", true},     {"bench-tg", true},     {"mtp", true},          {"draft", true},
    {"draft-fallback", true}, {"drafter", true},    {"draft-vocab", true},  {"spec", true},
    {"draft-model", true},  {"draft-pack", true},   {"draft-conf", true},   {"draft-cap", true},
    {"draft-rule", true},   {"draft-tap", true},    {"draft-mtp-spec", true}, {"draft-mtp-min-p", true},
    {"draft-n", true},      {"draft-pmin", true},   {"dspark", true},       {"max-cols", true},
    {"spec-min-p", true},   {"expert-vram", true},  {"vram-budget", true},  {"expert-slots", true},
    {"expert-profile", true}, {"hybrid-rows", true}, {"cpu-threads", true}, {"pool-workers", true},
    {"batch", true},        {"slots", true},        {"kv", true},           {"kv-resident", true},
    {"inkling-kv", true},   {"inkling-acc", true},  {"inkling-sparse-topk", true},
    {"inkling-sparse-kv-fmt", true}, {"inkling-sparse-hot-mib", true},
    {"inkling-sparse-prefill-threshold", true},     {"gpu", true},          {"gpu-exp-layers", true},
    {"host-cap", true},     {"reserve-mib", true},  {"attn", true},         {"tier-h", true},
    {"profile", true},      {"seed", true},         {"temperature", true},
    {"top-k", true},        {"top-p", true},
    {"mmproj", true},       {"no-vision", false},   {"no-mmproj", false},   {"vision-max-tokens", true}, {"vision-budget", true},
    {"image", true},        {"lora", true},         {"lora-scaled", true},  {"ssd-stripe", true},   {"no-prefill-borrow", false},
    {"slru", false},        {"no-slru", false},
    {"serve", false},       {"greedy", false},      {"no-graph", false},    {"no-token-graph", false},
    {"no-warmup", false},   {"no-mtp", false},      {"vision", false},      {"batch-mtp", false},   {"inkling-replay", false},
    {"inkling-cpu", false}, {"inkling-sparse-kv", false}, {"inkling-no-flash-attn", false},
    {"sparse-kv", false},   {"sparse-topk", true},  {"fast", false},        {"fast-experts", false},
    {"exact", false},       {"exact-dense", false}, {"tier", false},        {"no-tier", false},
    {"dev-router", false},  {"kv-grow", false},     {"kv-keys", false},     {"stream-token", false},
    {"check-logits", false}, {"no-capture", false}, {"shared-late", false}, {"keep-canonical", false},
    {"mtp-q4", true},       {"mtp-hnorm", true},    {"lookup-max-t", true}, {"suffix-draft", true},
    {"rope-scaling", true}, {"rope-scale", true},   {"gpu-layers", true},
    {"pack", true},         {"ple-gguf", true},     {"ple-io", true},       {"ple-row-cache", true},
    {"ple-inflight", true}, {"mtp-draft-vocab", true}, {"expert-cache", true}, {"resident-experts", false},
    {"resident-cpu-experts", false}, {"resident-budget-gib", true}, {"mmap-experts", false}, {"ram-keep-gib", true},
    {"layer-split", true},  {"split-device", true}, {"batch-groups", true}, {"trim-stage-weights", false},
    // NemoChonk's bank / RAM-cache / placement flags are accepted in a flat --config file too.
    {"ssd", true},          {"ssd2", true},        {"bank", true},          {"bank2", true},
    {"ram-cache-gib", true}, {"ram", true},        {"host-embed", false},   {"no-host-embed", false},
    {"vram-slots", true},
    {"pipeline-windows", true}, {"peer-device", true}, {"vram-reserve-mib", true}, {"adapt-every", true},
    {"adapt-swaps", true},  {"adapt-async", true},  {"pcie-frac", true},    {"prompt-cache", true},
    {"conversation-cache-mib", true}, {"eos-ids", true}, {"stop-eos", false}, {"ignore-eos", false},
    {"gdn-state", true},    {"shared-kv-pool", false}, {"shared-kv-pool-mib", true}, {"prompt-logprobs", false},
    {"tp", true},           {"tp-weights", true},
};

const ConfigFlag* config_flag(const std::string& name) {
    for (const auto& f : kConfigFlags)
        if (name == f.name) return &f;
    return nullptr;
}

/// A number's text as the command line would have typed it: an integer without a fractional part, otherwise the
/// shortest form the parser kept (the literal it read, so `4096` stays `4096` and not `4096.0`).
std::string number_text(const slender::json::Value& v) { return v.text.empty() ? std::to_string(v.number) : v.text; }

}  // namespace

std::string flag_value(int argc, char** argv, const char* name, const char* alt) {
    std::string found;
    for (int i = 1; i + 1 < argc; ++i) {
        if ((name != nullptr && std::strcmp(argv[i], name) == 0) ||
            (alt != nullptr && std::strcmp(argv[i], alt) == 0)) {
            found = argv[i + 1];
        }
    }
    return found;
}

std::string kv_name_for(const std::string& kv) {
    if (kv.empty()) return {};
    if (kv == "q8" || kv == "int8" || kv == "i8" || kv == "q8_0") return "q8_0";
    if (kv == "f16" || kv == "fp16" || kv == "half") return "fp16";
    if (kv == "fp32" || kv == "f32" || kv == "float") return "f32";
    if (kv == "q4_0" || kv == "q4") return "q4_0";
    if (kv == "q4_k" || kv == "q4k") return "q4_k";
    if (kv == "k8v4") return "k8v4";
    if (kv == "nvfp4" || kv == "fp4") return "nvfp4";
    if (kv == "fp8" || kv == "e4m3") return "fp8";
    return kv;   // not a spelling this table owns: the family's parser names its own refusal
}

bool load_config(const std::string& path, std::vector<std::string>& out_args, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        err = "cannot open the config " + path;
        return false;
    }
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (in.bad()) {
        err = "cannot read the config " + path;
        return false;
    }
    slender::json::Value doc;
    try {
        doc = slender::json::parse(text.data(), text.size(), path.c_str());
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    if (!doc.is_obj()) {
        err = path + ": the config must be a JSON object of flag names to values";
        return false;
    }
    for (const auto& kv : doc.object) {
        // A key that starts with "//" or "_" is a comment, not a flag (examples/slender.example.json documents itself
        // that way).  Everything else must be a flag this engine takes.
        if (kv.first.rfind("//", 0) == 0 || kv.first.rfind("_", 0) == 0) continue;
        const ConfigFlag* f = config_flag(kv.first);
        if (f == nullptr) {
            err = path + ": \"" + kv.first + "\" is not a flag this engine takes";
            return false;
        }
        const slender::json::Value& v = kv.second;
        if (f->takes_value) {
            if (v.is_str()) {
                out_args.push_back("--" + kv.first);
                out_args.push_back(v.string);
            } else if (v.is_num()) {
                out_args.push_back("--" + kv.first);
                out_args.push_back(number_text(v));
            } else if (v.kind == slender::json::Kind::Null) {
                // an explicit null is "leave this flag alone" - how a shared file disables a default it carries
            } else {
                err = path + ": \"" + kv.first + "\" takes a string or a number";
                return false;
            }
        } else {
            if (v.kind == slender::json::Kind::Bool) {
                // true: the flag is present; false: it is not (a config's own switch is honoured, a plain `--config`
                // never turns one on that the file said no to)
                if (v.boolean) out_args.push_back("--" + kv.first);
            } else if (v.kind == slender::json::Kind::Null) {
                // "leave it alone"
            } else {
                err = path + ": \"" + kv.first + "\" is a switch and takes true or false";
                return false;
            }
        }
    }
    return true;
}

std::vector<std::string> merge_config_argv(int argc, char** argv, const std::string& config_path, std::string& err) {
    // The program name comes FIRST (every parser starts at argv[1]), then the config's flags, then the command line's
    // own - so the command line is the later wins.  Getting this order wrong puts a flag where the program name goes
    // and the first real argument reads as unknown; that is what this comment is here to stop.
    std::vector<std::string> merged;
    merged.emplace_back(argc > 0 ? argv[0] : "slenderengine");
    if (!config_path.empty()) {
        std::vector<std::string> args;
        if (!load_config(config_path, args, err)) {
            merged.clear();
            return merged;
        }
        merged.insert(merged.end(), args.begin(), args.end());
    }
    for (int i = 1; i < argc; ++i) {
        // the --config flag itself is the one thing that does not travel on: the file's flags have already been
        // expanded, and a backend that sees --config would only load it a second time
        if (std::strcmp(argv[i], "--config") == 0) {
            ++i;
            continue;
        }
        merged.emplace_back(argv[i]);
    }
    return merged;
}

int parse_engine_args(int argc, char** argv, EngineOpts& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "slenderengine: %s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        // slender's names where they mean the same thing (the family switch passes slender's command line on)
        if (a == "--model" || a == "--native") o.model = next();
        else if (a == "--max-new") o.n_gen = std::atoi(next().c_str());
        else if (a == "--no-token-graph") o.graph = false;
        else if (a == "--pool-workers") o.cpu_threads = std::atoi(next().c_str());
        else if (a == "--gpu") (void) next();   // applied by slender before the switch (CUDA/HIP_VISIBLE_DEVICES)
        else if (a == "--greedy") {}            // --tokens decodes greedily here anyway
        else if (a == "--serve") o.serve_mode = true;
        else if (a == "--max-context" || a == "--ctx") o.ctx = std::atoi(next().c_str());
        else if (a == "--chunk" || a == "--prefill") { const std::string v = next(); o.chunk = v == "auto" ? 0 : std::atoi(v.c_str()); }
        else if (a == "--tokens") {   // ids, or @file with the ids (long prompts past the command line's limit)
            o.tokens = next();
            if (!o.tokens.empty() && o.tokens[0] == '@') {
                std::ifstream tf(o.tokens.substr(1));
                o.tokens.assign(std::istreambuf_iterator<char>(tf), std::istreambuf_iterator<char>());
            }
        }
        else if (a == "--n") o.n_gen = std::atoi(next().c_str());
        else if (a == "--stop-eos") { o.stop_eos = true; o.ignore_eos = false; }
        else if (a == "--ignore-eos") { o.ignore_eos = true; o.stop_eos = false; }
        else if (a == "--eos-ids") { o.eos_ids = parse_ids(next()); o.stop_eos = true; o.ignore_eos = false; }
        else if (a == "--force") o.force = next();
        else if (a == "--emb") o.emb_file = next();   // --tokens with pictures: a slender-vision file (the ids carry <|image_pad|> runs)
        else if (a == "--dump-full-logits") o.dump_full = next();
        else if (a == "--bench-pp") o.bench_pp = std::atoi(next().c_str());
        else if (a == "--bench-tg") o.bench_tg = std::atoi(next().c_str());
        else if (a == "--no-graph") o.graph = false;
        else if (a == "--no-warmup") o.warm = false;
        else if (a == "--mtp") {
            // a number of drafts; Flash-Next's "--mtp <draft layer dir>" means nothing for this family
            const std::string v = next();
            if (!v.empty() && std::isdigit((unsigned char) v[0])) o.mtp_d = std::atoi(v.c_str());
            else std::fprintf(stderr, "slenderengine: ignoring --mtp %s (this family's MTP is the GGUF's own block: --mtp N "
                                      "drafts)\n", v.c_str());
        }
        else if (a == "--draft-vocab") o.draft_vocab = std::atoi(next().c_str());   // the MTP drafts pick among the first N token ids
        else if (a == "--mmproj") { o.mmproj = next(); o.vision = true; o.no_vision = false; }
        else if (a == "--no-vision" || a == "--no-mmproj") { o.no_vision = true; o.vision = false; o.mmproj.clear(); }
        else if (a == "--vision") {
            o.vision = true;
            o.no_vision = false;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                const std::string cand = argv[i + 1];
                if (cand.size() >= 5 && cand.compare(cand.size() - 5, 5, ".gguf") == 0) {
                    o.mmproj = cand;
                    ++i;
                }
            }
        }
        else if (a == "--vision-max-tokens") o.vision_max_tokens = std::atoi(next().c_str());
        else if (a == "--image") { o.images.push_back(next()); o.vision = true; o.no_vision = false; }
        else if (a == "--lora") o.loras.push_back(next());
        else if (a == "--lora-scaled") {
            const std::string p = next();
            const std::string sc = next();
            o.loras.push_back(p + ":" + sc);
        }
        else if (a == "--batch" || a == "--slots") o.batch = std::atoi(next().c_str());   // sessions decoding together
        else if (a == "--batch-mtp") o.batch_mtp = true;                                  // ... each verifying an MTP proposal
        else if (a == "--expert-vram") o.expert_vram = std::atof(next().c_str());   // GiB for the routed experts
        else if (a == "--cpu-threads") o.cpu_threads = std::atoi(next().c_str());
        else if (a == "--expert-slots") o.expert_slots = std::atoi(next().c_str());
        else if (a == "--hybrid-rows") o.hybrid_rows = std::atoi(next().c_str());
        // MR-6: Inkling's whole-sequence replay, kept as the internal oracle the stateful decode is gated against.
        // No other family has this path, so it is parsed here and simply unused by them.
        else if (a == "--inkling-replay") o.inkling_replay = true;
        // MR-7a: the host forward, kept as the oracle the GPU path is gated against (SLENDER_INK2_CPU=1 is the same
        // switch from the environment, which is how a gate script reaches it without editing a command line).
        else if (a == "--inkling-cpu") o.inkling_cpu = true;
        // MR-7b: the KV storage and the accumulator width (both also settable from the environment, which is how
        // a gate script pins them; the flag is the more specific request, so it wins).
        else if (a == "--inkling-kv" && i + 1 < argc) o.inkling_kv = argv[++i];
        else if (a == "--inkling-acc" && i + 1 < argc) o.inkling_acc = argv[++i];
        // MR-7c P5: the paged-sparse full-attention KV, its format/top-K/hot budget, the block-sparse prefill's
        // threshold, and the Split-K kernel (default on; SLENDER_INK2_NO_FLASH_ATTN=1 is its oracle).  Parsed here so
        // the shared command line accepts them in every mode, serve included; the Inkling 2 factory reads them.
        else if (a == "--inkling-sparse-kv") o.inkling_sparse_kv = true;
        else if (a == "--inkling-sparse-topk" && i + 1 < argc) o.inkling_sparse_topk = argv[++i];
        else if (a == "--inkling-sparse-kv-fmt" && i + 1 < argc) o.inkling_sparse_kv_fmt = argv[++i];
        else if (a == "--inkling-sparse-hot-mib" && i + 1 < argc) o.inkling_sparse_hot_mib = std::atoi(argv[++i]);
        else if (a == "--inkling-sparse-prefill-threshold" && i + 1 < argc)
            o.inkling_sparse_prefill_threshold = std::atoll(argv[++i]);
        else if (a == "--inkling-no-flash-attn") o.inkling_no_flash_attn = true;
        // ---- U1: the model-agnostic aliases.  They write the SAME fields the family-specific names above write, so a
        // backend reads one place; `--kv` is accepted for any family and its canonical spelling is what a backend sees.
        else if (a == "--kv" && i + 1 < argc) o.kv = kv_name_for(argv[++i]);
        else if (a == "--sparse-kv") o.inkling_sparse_kv = true;
        else if (a == "--sparse-topk" && i + 1 < argc) o.inkling_sparse_topk = argv[++i];
        else if (a == "--spec" && i + 1 < argc) o.spec_max = std::atoi(argv[++i]);
        else if (a == "--no-mtp") { o.mtp_d = 0; o.drafter = "none"; o.drafter_path.clear(); }
        else if (a == "--exact") { o.drafter = "none"; o.drafter_path.clear(); }
        else if (a == "--drafter" && i + 1 < argc) {
            const std::string v = argv[++i];
            if (v == "auto") { o.drafter = "auto"; o.drafter_path.clear(); }
            else if (v == "none" || v == "off") { o.drafter = "none"; o.drafter_path.clear(); }
            else if (v == "mtp" || v == "dspark" || v == "dflash2") { o.drafter = v; o.drafter_path.clear(); }
            else { o.drafter = "path"; o.drafter_path = v; }   // a drafter directory / pack, the old --mtp <dir>
        }
        else if (a == "--vram-budget" && i + 1 < argc) {
            const std::string v = argv[++i];
            o.expert_vram = (v == "auto") ? -1.0 : std::atof(v.c_str());
        }
        else if (a == "--config" && i + 1 < argc) {
            // expanded before anything else is read (see merge_config_argv); recorded so a caller can pass the flags
            // it stood for beside argv, and refused here only when the file cannot be read
            const std::string path = argv[++i];
            o.config = path;
            o.config_args.clear();
            std::string err;
            std::vector<std::string> args;
            if (!slender::runtime::load_config(path, args, err)) {
                std::fprintf(stderr, "slenderengine: %s\n", err.c_str());
                return 2;
            }
            o.config_args = std::move(args);
        }
        else if (o.serve_mode && a.rfind("--", 0) == 0) {
            // serve passes the config's args plus a few of its own: one this engine does not have is said and skipped
            // (with its value), not fatal
            const bool val = i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0;
            std::fprintf(stderr, "slenderengine: ignoring %s%s%s (not an option of this engine)\n", a.c_str(),
                         val ? " " : "", val ? argv[i + 1] : "");
            if (val) ++i;
        } else {
            std::fprintf(stderr,
                         "usage: slenderengine --model <gguf-or-dir> [--config config.json] [--max-context 32768] [--kv q8_0]\n"
                         "                     [--sparse-kv] [--sparse-topk 16384] [--drafter auto|none|path] [--vram-budget auto|GiB]\n"
                         "                     [--chunk 512] [--no-graph] [--families]\n"
                         "                     (--serve | --tokens IDS [--n 64] [--force IDS] [--dump-full-logits F] | --bench-pp N --bench-tg N)\n");
            return 2;
        }
    }
    if (o.model.empty()) { std::fprintf(stderr, "slenderengine: --model is required\n"); return 2; }
    return 0;
}

int check_engine_args(const EngineOpts& o) {
    if (o.mtp_d < 0 || o.mtp_d > 7) { std::fprintf(stderr, "slenderengine: --mtp takes 0 .. 7 drafts\n"); return 2; }
    if (o.chunk < 0 || o.chunk > 4096 || o.ctx < 256) { std::fprintf(stderr, "slenderengine: bad --chunk / --max-context\n"); return 2; }
    return 0;
}

std::vector<int32_t> parse_ids(const std::string& s) {
    std::vector<int32_t> out;
    for (const char* p = s.c_str(); *p;) {
        char* end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end == p) break;
        out.push_back((int32_t) v);
        p = (*end == ',') ? end + 1 : end;
    }
    return out;
}

int64_t context_from_args(int argc, char** argv, int64_t dflt) {
    int64_t out = dflt;
    for (int i = 1; i < argc; ++i) {
        if ((std::strcmp(argv[i], "--max-context") == 0 || std::strcmp(argv[i], "--ctx") == 0) && i + 1 < argc)
            out = std::strtoll(argv[i + 1], nullptr, 10);
    }
    return out;
}

std::string model_path(int argc, char** argv) {
    std::string out;
    for (int i = 1; i + 1 < argc; ++i)
        if (!std::strcmp(argv[i], "--model") || !std::strcmp(argv[i], "--native")) out = argv[i + 1];
    return out;
}

}  // namespace slender::runtime
