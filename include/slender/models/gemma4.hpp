// include/slender/models/gemma4.hpp - the Gemma 4 26B-A4B backend's factory (MM2b-3, G1a).
//
// The backend lives in src/models/gemma4/ (the loader, the exact 30-layer forward and the runtime contract over it).
// Registering it is one line in src/models/backends.cpp, like every other family: the q36 engine's own direct path keeps
// its early return for this architecture (its model struct predates this module and the forward is the module's).
#pragma once

#include <memory>
#include <string>

#include "slender/runtime/backend.hpp"

namespace slender::models {

/// Opens a gemma4 file from the process's command line (`--model`, `--ctx`, `--kv`, `--tokens`, `--bench-*`).
std::unique_ptr<slender::runtime::ModelBackend> gemma4_open(const slender::runtime::OpenRequest& req, std::string& err);

}  // namespace slender::models
