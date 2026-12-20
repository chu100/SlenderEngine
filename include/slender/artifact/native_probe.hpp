// include/slender/artifact/native_probe.hpp - recognize a native checkpoint directory without a GGUF header.
//
// A GGUF model names its family in `general.architecture`; a native checkpoint directory has no such field.  The
// dispatch path probes the directory's own config file instead, keeping the family-specific rule in the artifact
// layer beside the JSON reader and the safetensors reader.
#pragma once

#include <string>

namespace slender::artifact {

/// True when `path` names an existing directory. Never throws; false on any filesystem error.
bool is_directory_path(const std::string& path);

/// Returns the native family architecture for a directory whose `params.json` carries both `hybrid_layer_pattern` and
/// `gdp` ("nemochonk"), or an empty string for an empty/non-directory/non-Mistral path or a malformed file.
std::string probe_native_arch(const std::string& path);

}  // namespace slender::artifact
