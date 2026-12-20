// include/slender/runtime/runner.hpp - the generic backend runner: find a model's family in the registry and run it
// through the runtime contract.
//
// Moved out of the Qwen3.6 engine's entry path (src/models/qwen36/qwen36_engine.cu) when that family was retired from
// this build: choosing the family from the model's own metadata and driving the plain modes / the serve loop are the
// runtime's job, not one family's, and every registered backend (Inkling 2, MiniCPM5, Gemma 4, NemoChonk) uses them.
#pragma once

#include "slender/runtime/backend.hpp"   // ModelBackend (the overload's argument)

namespace slender::runtime {

/// Runs the model this build registers for the command line's `--model` / `--native` file: reads the GGUF
/// `general.architecture` (or probes a native checkpoint's directory), looks the family up in the registry, opens it
/// through its factory and runs the plain modes (`--tokens` / `--bench-*`) or the `--serve` loop.  Prints its own
/// error.  Returns the process exit code: 0 ok, 2 bad arguments / unknown family, 1 open or run failure.
int run_backend(int argc, char** argv);

/// The plain/serve dispatch over an already-opened backend: `--tokens` / `--bench-*` through run_plain, then
/// `--serve` through run_serve.  Returns the process exit code (2 when neither mode was requested).
int run_backend(ModelBackend& be, int argc, char** argv);

}  // namespace slender::runtime
