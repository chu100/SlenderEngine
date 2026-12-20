// src/models/inkling2/ink2_dump.hpp - the intermediate-tensor dump, shared by the host and the device forward.
//
// MR-0b introduced the dump for the host forward; MR-7a's device path has to produce the same files for the same
// comparison, so the writer stays one implementation (in inkling2.cu) and both callers reach it through these
// functions.  Names and layout are unchanged: raw little-endian f32, row-major [rows][cols] with rows = channels and
// cols = tokens, <dir>/<ll>_<what>.f32, <dir>/index.txt listing "name rows cols", <dir>/ids.i32 the prompt.
//
// Default off (SLENDER_INK2_DUMP_TENSORS=<dir>): with it unset every call here is one predictable branch.
#pragma once

#include <cstdint>
#include <vector>

namespace ink2 {

/// whether the switch is set (parsed once, from the environment)
bool dump_enabled();
/// whether logical slot `il` also gets the detail tensors
bool dump_wants(int il);
/// start the one dumped forward of the process (`nt` tokens from `base`)
void dump_begin(int64_t base, const std::vector<int>& ids);
/// finish it
void dump_end();
/// one f32 tensor (host pointer), written as one file
void dump_put(const char* name, int rows, int cols, const float* host);
/// one int32 tensor (the router's top-k ids)
void dump_puti(const char* name, int rows, int cols, const int32_t* host);

/// **A column of one tensor, accumulated across a token-by-token prefill.**  The device forward runs one token at a
/// time, so a tensor is produced one column per call; this stores column `col` (0-based within the dumped forward)
/// into a per-name buffer and writes every tensor once, with all `nt` columns, at `dump_flush`.  `dump_begin` fixes
/// `nt`, so a name's buffer is allocated on its first column.  Same files and layout as `dump_put`.
void dump_put_col(const char* name, int rows, int col, const float* host);
/// the same, with this slice starting at row `row0` of the tensor (block-stacked tensors, one block a call)
void dump_put_col_at(const char* name, int rows, int row0, int col, const float* host);
void dump_puti_col(const char* name, int rows, int col, const int32_t* host);
/// write every accumulated tensor (one file each) and close the index
void dump_flush();

}  // namespace ink2
