// include/slender/runtime/cli.hpp - the command line every model backend's entry path shares (MR-4).
//
// These flags mean the same thing whichever family runs: the model file, the context, the prompt chunk, the plain
// modes (--tokens / --bench-*), serve, graph/warm-up switches.  A backend reads the ones it knows and ignores the
// rest; the family-specific ones (--expert-vram, --hybrid-rows, --mtp, --vision, --batch, ...) are parsed here too
// and simply not used by a backend that has no such concept.
//
// The semantics are the q36 engine's, moved verbatim (MR-4): the same names, the same defaults, the same messages,
// the same "serve ignores what it does not know" rule.  A second parser would be a second set of defaults.
//
// TRACK U U1 adds the MODEL-AGNOSTIC ALIASES beside the family-specific spellings, never instead of them: `--kv` for
// every family's cache format, `--sparse-kv` / `--sparse-topk` for `--inkling-sparse-kv` / `--inkling-sparse-topk`,
// `--drafter auto|path` for the `--mtp` / `--dspark` autodiscovery, `--vram-budget` for `--expert-vram`, and
// `--config <slender.json>` for a flat JSON file of defaults.  An alias sets the SAME field the old name sets, after the
// old name has been read, so a command line that uses both behaves the way the last one written would; and a flag
// that only exists on the command line (not in the JSON) always wins over the JSON.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace slender::runtime {

struct EngineOpts {
    std::string model, tokens, force, dump_full, emb_file;
    int ctx = 32768, chunk = 0, n_gen = 64, bench_pp = 0, bench_tg = 0, mtp_d = 0, spec_max = 0, cpu_threads = 0,
        hybrid_rows = 128;
    double expert_vram = -1.0;
    bool warm = true;
    int expert_slots = 0, batch = 0, draft_vocab = -1;
    bool serve_mode = false, graph = true, vision = false, no_vision = false, batch_mtp = false;
    std::string mmproj;
    int vision_max_tokens = 0;
    std::vector<std::string> images;
    std::vector<std::string> loras;
    /// MR-6: run Inkling's whole-sequence replay per call instead of the stateful token step (the internal oracle).
    bool inkling_replay = false;
    /// MR-7a: run Inkling's host (CPU) forward instead of the GPU one.  The host forward is the oracle the GPU path is
    /// gated against, so this is also how a gate's reference is reproduced.
    bool inkling_cpu = false;
    /// MR-7b: Inkling's KV cache storage: "q8_0" (default), "q4_0" or "f32".  Empty means the environment's
    /// (SLENDER_INK2_KV) or q8_0.
    std::string inkling_kv;
    /// MR-7b: Inkling's accumulator width: "float" (default) or "double" (the host forward's, the oracle).  Empty means
    /// the environment's (SLENDER_INK2_ACC_DOUBLE) or float.
    std::string inkling_acc;
    /// MR-7c P5: Inkling's paged-sparse full-attention KV.  `inkling_sparse_kv` opts in (the environment's
    /// SLENDER_INK2_SPARSE_KV=1 is the same switch); `inkling_sparse_topk` is "all"/"0" for every page or a page count
    /// (default 16384 tokens = 256 pages of 64); `inkling_sparse_kv_fmt` is q8_q4 (default) / q8_q8 / q4_q4 / f32;
    /// `inkling_sparse_hot_mib` the hot LRU (default 512 MiB); `inkling_sparse_prefill_threshold` the token count above
    /// which a prefill goes block-sparse (default 65536).  `inkling_no_flash_attn` keeps the legacy full-attention
    /// kernel (the Split-K oracle: SLENDER_INK2_NO_FLASH_ATTN=1 is the same switch).
    bool inkling_sparse_kv = false;
    bool inkling_no_flash_attn = false;
    std::string inkling_sparse_topk, inkling_sparse_kv_fmt;
    int inkling_sparse_hot_mib = 512;
    int64_t inkling_sparse_prefill_threshold = 65536;
    /// U1: the model-agnostic aliases.  `kv` is `--kv <fmt>`, canonicalised by kv_name_for; `drafter` is
    /// `--drafter`'s word (`auto`, `none`, `mtp`, `dspark` or `path`), with `drafter_path` holding the pack a
    /// `--drafter <path>` named; `config` is the `slender.json` that was loaded and `config_args` the flags it stood in
    /// for (empty when the run named no --config).
    std::string kv, drafter, drafter_path, config;
    std::vector<std::string> config_args;
    /// Stop-on-EOS switches (`--eos-ids`, `--stop-eos`, `--ignore-eos`) shared across all runtime backends.
    bool stop_eos = false;
    bool ignore_eos = false;
    std::vector<int32_t> eos_ids;
};

/// 0 = parsed, 2 = usage (printed).  `--tokens @file` reads the ids from the file.
int parse_engine_args(int argc, char** argv, EngineOpts& o);

/// The argument range checks that are family-independent.  0 = ok, 2 = bad (printed).
int check_engine_args(const EngineOpts& o);

/// "12,34,56" or "@file" -> ids.  Empty on an empty string.
std::vector<int32_t> parse_ids(const std::string& s);

/// The value after `--max-context` / `--ctx`: the cells the engine answers READY with, and what a backend allocates its
/// state for.  `dflt` when the command line names none (the flag is read here, so a backend gets the same number and
/// the same default as the q36 engine always gave it, without depending on its parser's ordering).
int64_t context_from_args(int argc, char** argv, int64_t dflt);

/// The value after `--model` (or `--native`), and nothing else: the file the registry's architecture lookup reads.
/// MR-5: moved here verbatim from the q36 engine's entry path (it was qwen_model_path), because the Inkling 2 backend
/// asked qwen35::detail for it - a seam between families that had no reason to exist.
std::string model_path(int argc, char** argv);

/// The value after the first of `names` that carries one, or "".  A backend uses it to read a flag under both its
/// family-specific spelling and U1's model-agnostic alias in one call (`flag_value(argc, argv, "--kv",
/// "--inkling-kv")` reads whichever the command line used, family flag first).
std::string flag_value(int argc, char** argv, const char* name, const char* alt = nullptr);

/// U1: the canonical name of a `--kv` value across every family.  Empty when the value is empty; otherwise one of
/// "f32" / "fp16" / "q8_0" / "q4_0" / "q4_k" / "k8v4" / "fp8", with the common spellings folded onto them (`q8` and
/// `int8` -> `q8_0`, `f16`/`fp16` and `half` -> `fp16`, `none`/`bf16` -> "f32" is NOT done: an unknown value is returned
/// unchanged so the family's own parser refuses it with its own message rather than accepting a silent fallback).
std::string kv_name_for(const std::string& kv);

/// U1: the `slender.json` config.  A FLAT JSON OBJECT of "flag name without the leading dashes" -> value, where a value
/// is a string, a number or a bool (`true` = the flag is present, `false` = it is not).  A key that starts with "//" or
/// "_" is a comment and is skipped, which is how a shipped example documents itself.  `load_config` walks the object in
/// file order and appends the flags a run must see as `--name value` / `--name` pairs to `out_args`.  Returns false with
/// `err` for a file that is not a flat object, for a key the engine does not take (refused BY NAME: a typo in a defaults
/// file must not silently do nothing), or for a value of the wrong type.
bool load_config(const std::string& path, std::vector<std::string>& out_args, std::string& err);

/// U1: the argv a parser that reads flags positionally should see instead of the real one: `argv[0]`, then the config's
/// flags, then the command line's own (the `--config` flag itself does not travel on).  The command line is therefore
/// the later wins, exactly as if the file's flags had been typed first.  Returns an empty vector with `err` set when the
/// file cannot be read.
std::vector<std::string> merge_config_argv(int argc, char** argv, const std::string& config_path, std::string& err);

}  // namespace slender::runtime
