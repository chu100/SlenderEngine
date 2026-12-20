// include/slender/models/nemochonk.hpp - NemoChonk-Nano-95B-A7B (MistralLarge5) backend factory.
#pragma once

#include <memory>
#include <string>

#include "slender/runtime/backend.hpp"

namespace slender::models {

/// Opens a native NemoChonk checkpoint directory (`params.json` + `consolidated.safetensors.index.json`) from
/// `--model`. Phase 1 is a skeleton: the factory returns a backend whose forward methods report that Phase 2 is not
/// implemented yet.
std::unique_ptr<slender::runtime::ModelBackend> nemochonk_open(const slender::runtime::OpenRequest& req, std::string& err);

}  // namespace slender::models
