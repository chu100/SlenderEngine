#pragma once
// src/split/include/slender/split/split_entry.hpp
// In-process entrypoints for the embedded multi-GPU Weighted-TP split engines compiled directly
// into the unified `slenderengine` / `slenderengine.exe` binary.

#if defined(SLENDER_HAS_EMBEDDED_SPLIT_QWEN4_2)
int slender_split_qwen4_2_main(int argc, char** argv);
#endif

#if defined(SLENDER_HAS_EMBEDDED_SPLIT_QWEN4_4)
int slender_split_qwen4_4_main(int argc, char** argv);
#endif

#if defined(SLENDER_HAS_EMBEDDED_SPLIT_FNX_2)
int slender_split_fnx_2_main(int argc, char** argv);
#endif

#if defined(SLENDER_HAS_EMBEDDED_SPLIT_FNX_3)
int slender_split_fnx_3_main(int argc, char** argv);
#endif

#if defined(SLENDER_HAS_EMBEDDED_SPLIT_FNX_4)
int slender_split_fnx_4_main(int argc, char** argv);
#endif
