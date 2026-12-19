"""#3172 #3271: the gfx906 (HIP wave64 compat) build stays buildable. The real check is a compile for gfx906 (done on a box with ROCm: the
`strata` target links); these cover what a text check can: the pieces of CMakeLists.txt a 0.1.44+ gfx906 build was missing.

UX Pass 1 retired the Qwen3.6-35B-A3B engine library (src/models/qwen36/) and its standalone q36 executable, and moved
the family registry dispatch into src/runtime/runner.cpp. The gfx906 build does not link strata_runtime / strata_backends,
so generate.cpp must compile the family switch out with STRATA_HAVE_BACKENDS; these tests pin that structure from the text.
"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8").replace("\r\n", "\n")
GENERATE = (ROOT / "src" / "program" / "generate.cpp").read_text(encoding="utf-8").replace("\r\n", "\n")


class Gfx906CMake(unittest.TestCase):
    def test_retired_engine_library_and_q36_executable_are_gone(self):
        # UX Pass 1 retires src/models/qwen36/, the engine library that compiled it and the standalone strata-q36 binary.
        # Housekeeping Pass 1 also removes the retired Qwen3.6 reference target strata-q36ref.
        self.assertNotIn("strata_qwen35", TEXT)
        self.assertNotIn("STRATA_HAVE_QWEN35", TEXT)
        self.assertIsNone(re.search(r"add_executable\(strata-q36", TEXT))
        self.assertNotIn("strata-q36ref", TEXT)
        self.assertNotIn("qwen36/q36_swq.cu", TEXT)
        self.assertNotIn("src/models/qwen36/", TEXT)

    def test_backends_manifest_and_strata_link_the_families(self):
        # The family manifest is its own static library (src/models/backends.cpp), defined before the strata link lines,
        # and strata links the runtime and the manifest.  The manifest is the one place naming and linking each family:
        # its PUBLIC interface links each selected module once and carries the matching STRATA_HAVE_* macro to strata.
        self.assertIn("add_library(strata_backends STATIC src/models/backends.cpp)", TEXT)
        self.assertLess(TEXT.index("add_executable(strata src/program/generate.cpp)"),
                        TEXT.index("add_library(strata_backends STATIC src/models/backends.cpp)"))
        self.assertIn("target_link_libraries(strata_backends PRIVATE strata_runtime strata_warnings", TEXT)
        self.assertIn("target_link_libraries(strata PRIVATE strata_runtime strata_backends", TEXT)
        self.assertIn("target_compile_definitions(strata PRIVATE STRATA_HAVE_BACKENDS=1)", TEXT)
        # The per-family macros are PUBLIC on the manifest (which factory is registered, and the consumer's family
        # switch / --families), and the non-HIP link list names all four modules once, on the manifest only.
        for macro in ("INKLING2", "MINICPM5", "GEMMA4", "NEMOCHONK"):
            self.assertIn(f"STRATA_HAVE_{macro}=1", TEXT)
        self.assertIn("target_compile_definitions(strata_backends PUBLIC STRATA_HAVE_INKLING2=1)", TEXT)
        self.assertIn("target_compile_definitions(strata_backends PUBLIC STRATA_HAVE_MINICPM5=1 STRATA_HAVE_GEMMA4=1 STRATA_HAVE_NEMOCHONK=1)", TEXT)
        self.assertNotIn("target_compile_definitions(strata PRIVATE STRATA_HAVE_INKLING2=1)", TEXT)
        self.assertNotIn("target_compile_definitions(strata PRIVATE STRATA_HAVE_MINICPM5=1", TEXT)
        non_hip = "target_link_libraries(strata PRIVATE strata_inkling2 strata_minicpm5 strata_gemma4 strata_nemochonk)"
        self.assertNotIn(non_hip, TEXT)
        self.assertIn("target_link_libraries(strata_backends PUBLIC strata_inkling2 strata_minicpm5 strata_gemma4 strata_nemochonk)", TEXT)
        # HIP opt-in: each family is linked (and defined) only when its switch is on, on the manifest, which is the
        # single link path to strata.
        for switch, lib, macro in (("STRATA_HIP_INKLING2", "strata_inkling2", "INKLING2"),
                                    ("STRATA_HIP_GEMMA4", "strata_gemma4", "GEMMA4"),
                                    ("STRATA_HIP_MINICPM5", "strata_minicpm5", "MINICPM5")):
            blocks = [m.group(1) for m in
                      re.finditer(rf"if\(STRATA_ENABLE_HIP AND {switch}\)\n(.*?)\n  endif\(\)", TEXT, re.S)]
            self.assertEqual(len(blocks), 1, switch)
            joined = "\n".join(blocks)
            self.assertIn(f"target_link_libraries(strata_backends PUBLIC {lib})", joined)
            self.assertIn(f"target_compile_definitions(strata_backends PUBLIC STRATA_HAVE_{macro}=1)", joined)
            self.assertNotIn(f"target_link_libraries(strata PRIVATE {lib})", joined)
            self.assertNotIn(f"target_compile_definitions(strata PRIVATE STRATA_HAVE_{macro}=1)", joined)

    def test_runtime_runner_is_in_strata_runtime(self):
        rt = re.search(r"add_library\(strata_runtime STATIC[^)]*\)", TEXT, re.S)
        self.assertIsNotNone(rt)
        self.assertIn("src/runtime/runner.cpp", rt.group(0))

    def test_the_registry_family_switch_is_guarded_by_strata_have_backends(self):
        # The family switch is compiled out on gfx906 (no strata_runtime / strata_backends there), so every reference to
        # the registry, the manifest and the runner sits under STRATA_HAVE_BACKENDS, and --families prints qwen4exp then
        # only the families this build links.
        for needle in ('#include "strata/runtime/runner.hpp"', 'strata::models::register_backends();',
                       'strata::runtime::run_backend('):
            self.assertIn(needle, GENERATE)
            before = GENERATE[:GENERATE.index(needle)]
            self.assertGreater(before.rfind("#if defined(STRATA_HAVE_BACKENDS)"), before.rfind("#endif"), needle)
        # Legacy Qwen4 fallthrough: a file whose architecture is not in the manifest is not taken by the registry (so a
        # retired qwen35moe file reaches the legacy error instead of a registry crash), and the old engine call is gone.
        self.assertIn("other = arch != nullptr && strata::runtime::find_backend(arch->s) != nullptr;", GENERATE)
        self.assertNotIn("ModelFamily::Qwen35Moe", GENERATE)
        self.assertNotIn("qwen35::", GENERATE)
        self.assertNotIn("strata/qwen35/engine.hpp", GENERATE)
        self.assertNotIn("STRATA_HAVE_QWEN35", GENERATE)
        self.assertNotIn("qwen36", GENERATE)
        block = re.search(r'if \(std::strcmp\(argv\[i\], "--families"\) == 0\) \{(.*?)\n            return 0;',
                          GENERATE, re.S)
        self.assertIsNotNone(block)
        fam = block.group(1)
        self.assertIn('std::printf("qwen4exp");', fam)
        for macro, token in (("INKLING2", " inkling2"), ("MINICPM5", " minicpm5_moe"), ("GEMMA4", " gemma4"),
                             ("NEMOCHONK", " nemochonk")):
            self.assertRegex(fam, rf'#if defined\(STRATA_HAVE_{macro}\)\s*\n\s*std::printf\("{re.escape(token)}"\);')
        self.assertIn("#if defined(STRATA_HAVE_BACKENDS)", fam)
        self.assertNotIn("qwen35moe", fam)

    def test_nc_pack_bank_builds_with_tests_off(self):
        # NemoChonk's bank packer is a normal target beside the engine: its add_executable and link lines come before the
        # tests block, so a preset build with STRATA_BUILD_TESTS=OFF still produces nc_pack_bank.
        pack = TEXT.index("add_executable(nc_pack_bank tests/models/nc_pack_bank.cpp)")
        link = TEXT.index("target_link_libraries(nc_pack_bank PRIVATE")
        tests_at = TEXT.index("if(STRATA_BUILD_TESTS)\n    add_executable(nemochonk_unit_test")
        self.assertLess(pack, link)
        self.assertLess(link, tests_at)
        # The stale "Phase 1 CPU-only skeleton ... No GPU forward kernels yet" comment above strata_nemochonk is gone.
        self.assertNotIn("Phase 1 CPU-only skeleton", TEXT)
        self.assertNotIn("No GPU forward kernels yet", TEXT)

    def test_the_w4a4_target_gets_the_hip_definition(self):
        self.assertRegex(TEXT, r"if\(TARGET strata_mmq_w4a4\)\n\s+target_compile_definitions\(strata_mmq_w4a4 PRIVATE GGML_USE_HIP\)")

    def test_overlay_sources_and_the_f16_stub_are_in_the_gfx906_build(self):
        tail = TEXT[TEXT.index("# ---- HIP gfx906: every CUDA source"):]
        self.assertIn("${_strata_tq_overlay_dir}/quantize.cu", tail)
        self.assertIn("mmq-instance-${_t}.cu", tail)
        self.assertIn("target_sources(strata_mmq PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill/moe_f16_kq.cu)", tail)
        self.assertLess(tail.index("moe_f16_kq.cu"), tail.index("set_source_files_properties(${_strata_cu} PROPERTIES LANGUAGE HIP)"))


if __name__ == "__main__":
    unittest.main()
