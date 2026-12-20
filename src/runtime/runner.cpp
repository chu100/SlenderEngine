// src/runtime/runner.cpp - the generic backend runner (see include/slender/runtime/runner.hpp).
//
// Both halves are moves, not rewrites: `run_backend(ModelBackend&, ...)` is the q36 engine's qwen_run_backend (the
// plain modes and the serve loop over the contract, MR-4 / MR-3c), and `run_backend(int, char**)` is the registry
// part of slender::qwen35::run (MR-3 / U1) together with qwen_arch_of.  The Qwen3.6 family is retired from this build;
// the lookup and dispatch now serve every registered family.
#include "slender/runtime/runner.hpp"

#include <cstdio>
#include <exception>
#include <memory>
#include <string>

#include "slender/artifact/gguf_reader.hpp"   // GgufFile, MetaValue, gguf_split_paths
#include "slender/artifact/native_probe.hpp"  // is_directory_path, probe_native_arch
#include "slender/models/backends.hpp"        // register_backends, kNeedsLegacyPath
#include "slender/runtime/cli.hpp"            // model_path
#include "slender/runtime/driver.hpp"         // run_plain, has_flag, kNoPlainMode
#include "slender/runtime/registry.hpp"       // find_backend, BackendEntry
#include "slender/runtime/serve.hpp"          // run_serve, parse_serve_opts

namespace slender::runtime {
namespace {

/// The GGUF architecture of `path` (`general.architecture`), or the native checkpoint's family for a directory.  A
/// params.json family (NemoChonk) is probed from its config first; anything else goes through GgufFile, whose native
/// metadata probe also recognizes an Inkling 2 `config.json` directory (and a `.safetensors` file beside one).
std::string arch_of(const std::string& path) {
    if (::slender::artifact::is_directory_path(path)) {
        if (const std::string native_arch = ::slender::artifact::probe_native_arch(path); !native_arch.empty())
            return native_arch;
    }
    try {
        const slender::GgufFile meta(slender::gguf_split_paths(path).front());
        if (const slender::MetaValue* a = meta.get("general.architecture")) return a->s;
    } catch (const std::exception&) {
        // not readable here: run_backend reports it below
    }
    return {};
}

}  // namespace

int run_backend(ModelBackend& be, int argc, char** argv) {
    // The gate's evidence that the request is served through the contract (a log line, no arithmetic).
    std::fprintf(stderr, "slenderengine: %s (%s) opened through the runtime backend contract: %d slot(s), vocab %lld\n",
                 be.info().title, be.info().arch, be.slots(), (long long) be.vocab());
    // The plain modes are the runtime's (MR-4): --tokens / --bench-* over Session, for any backend.
    if (const int rc = run_plain(be, argc, argv); rc != kNoPlainMode) return rc;
    if (!has_flag(argc, argv, "--serve")) {
        std::fprintf(stderr, "slenderengine: --tokens, --serve or --bench-pp is required\n");
        return 2;
    }
    // MR-3c: the same loop the engine hand-rolled, over the contract, for any backend.
    return run_serve(be, parse_serve_opts(argc, argv));
}

int run_backend(int argc, char** argv) {
    slender::models::register_backends();
    const std::string path = model_path(argc, argv);
    if (path.empty()) {
        std::fprintf(stderr, "slenderengine: --model (or --native) is required\n");
        return 2;
    }
    const std::string arch = arch_of(path);
    if (arch.empty()) {
        std::fprintf(stderr, "slenderengine: cannot tell the model family of \"%s\": not a GGUF file or a native checkpoint\n",
                     path.c_str());
        return 2;
    }
    const BackendEntry* e = find_backend(arch);
    if (e == nullptr) {
        std::fprintf(stderr, "slenderengine: model family \"%s\" is not in this build\n", arch.c_str());
        return 2;
    }
    std::string err;
    std::unique_ptr<ModelBackend> be = e->open({argc, argv}, err);
    if (be) return run_backend(*be, argc, argv);
    if (err == slender::models::kNeedsLegacyPath) {
        std::fprintf(stderr, "slenderengine: %s (%s) needs the model's own direct path, which this build does not provide\n",
                     e->info.title, e->info.arch);
        return 2;
    }
    std::fprintf(stderr, "slenderengine: %s\n", err.c_str());
    return err == "bad arguments" ? 2 : 1;
}

}  // namespace slender::runtime
