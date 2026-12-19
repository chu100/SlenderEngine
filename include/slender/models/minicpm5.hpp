// include/slender/models/minicpm5.hpp - MiniCPM5-15B-A2.5B backend factory.
//
// The backend lives beside the loader and host FP32 reference oracle in src/models/minicpm5/minicpm5.cu
// (namespace slender::mcpm5 + Mcpm5Backend/Mcpm5Session).
#pragma once

#include <memory>
#include <string>

#include "slender/runtime/backend.hpp"

namespace slender::models {

/// Opens a MiniCPM5 MoE GGUF file (`general.architecture == "minicpm5_moe"`) from `--model`.
std::unique_ptr<slender::runtime::ModelBackend> minicpm5_open(const slender::runtime::OpenRequest& req, std::string& err);

}  // namespace slender::models
