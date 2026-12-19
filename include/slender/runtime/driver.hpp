// include/slender/runtime/driver.hpp - the plain modes over the model-backend contract (MR-4).
//
// `--tokens` (greedy, optional full-logit dump) and `--bench-pp/--bench-tg` are not model mathematics: a prompt read,
// one-token steps, and the picks/logit rows the contract already exposes.  They were written inside the q36 engine's
// entry path; here they take any ModelBackend, so a second family gets them for free and the gate compares like with
// like.  The driver only reads the flags it needs; a missing mode returns kNoPlainMode so the caller can serve.
#pragma once

#include "slender/runtime/backend.hpp"

namespace slender::runtime {

constexpr int kNoPlainMode = -1;

/// Whether the command line carries `name` (a flag, no value).
bool has_flag(int argc, char** argv, const char* name);

/// Runs `--tokens` or `--bench-*` if the command line asks for one; returns its exit code (0 ok, 1 failure, 2 bad
/// command line) or kNoPlainMode when neither was requested.
int run_plain(ModelBackend& be, int argc, char** argv);

}  // namespace slender::runtime
