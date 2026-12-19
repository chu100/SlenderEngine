"""#3172 #3271: the gfx906 (HIP wave64 compat) build stays buildable. The real check is a compile for gfx906 (done on a box with ROCm: the
`slender` target links); these cover what a text check can: the pieces of CMakeLists.txt a 0.1.44+ gfx906 build was missing.

UX Pass 1 retired the Qwen3.6-35B-A3B engine library (src/models/qwen36/) and its standalone q36 executable, and moved
the family registry dispatch into src/runtime/runner.cpp. The gfx906 build does not link slender_runtime / slender_backends,
so generate.cpp must compile the family switch out with SLENDER_HAVE_BACKENDS; these tests pin that structure from the text.
"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8").replace("\r\n", "\n")
GENERATE = (ROOT / "src" / "program" / "generate.cpp").read_text(encoding="utf-8").replace("\r\n", "\n")


class Gfx906CMake(unittest.TestCase):
    def test_retired_engine_library_and_q36_executable_are_gone(self):
        # UX Pass 1 retires src/models/qwen36/, the engine library that compiled it and the standalone slender-q36 binary.
        # Housekeeping Pass 1 also removes the retired Qwen3.6 reference target slender-q36ref.
        self.assertNotIn("slender_qwen35", TEXT)
        self.assertNotIn("SLENDER_HAVE_QWEN35", TEXT)
        self.assertIsNone(re.search(r"add_executable\(slender-q36", TEXT))
        self.assertNotIn("slender-q36ref", TEXT)
        self.assertNotIn("qwen36/q36_swq.cu", TEXT)
        self.assertNotIn("src/models/qwen36/", TEXT)

    def test_backends_manifest_and_slender_link_the_families(self):
        # The family manifest is its own static library (src/models/backends.cpp), defined before the slender link lines,
        # and slender links the runtime and the manifest.  The manifest is the one place naming and linking each family:
        # its PUBLIC interface links each selected module once and carries the matching SLENDER_HAVE_* macro to slender.
        self.assertIn("add_library(slender_backends STATIC src/models/backends.cpp)", TEXT)
        self.assertLess(TEXT.index("add_executable(slender src/program/generate.cpp)"),
                        TEXT.index("add_library(slender_backends STATIC src/models/backends.cpp)"))
        self.assertIn("target_link_libraries(slender_backends PRIVATE slender_runtime slender_warnings", TEXT)
        self.assertIn("target_link_libraries(slender PRIVATE slender_runtime slender_backends", TEXT)
        self.assertIn("target_compile_definitions(slender PRIVATE SLENDER_HAVE_BACKENDS=1)", TEXT)
        # The per-family macros are PUBLIC on the manifest (which factory is registered, and the consumer's family
        # switch / --families), and the non-HIP link list names all four modules once, on the manifest only.
        for macro in ("INKLING2", "MINICPM5", "GEMMA4", "NEMOCHONK"):
            self.assertIn(f"SLENDER_HAVE_{macro}=1", TEXT)
        self.assertIn("target_compile_definitions(slender_backends PUBLIC SLENDER_HAVE_INKLING2=1)", TEXT)
        self.assertIn("target_compile_definitions(slender_backends PUBLIC SLENDER_HAVE_MINICPM5=1 SLENDER_HAVE_GEMMA4=1 SLENDER_HAVE_NEMOCHONK=1)", TEXT)
        self.assertNotIn("target_compile_definitions(slender PRIVATE SLENDER_HAVE_INKLING2=1)", TEXT)
        self.assertNotIn("target_compile_definitions(slender PRIVATE SLENDER_HAVE_MINICPM5=1", TEXT)
        non_hip = "target_link_libraries(slender PRIVATE slender_inkling2 slender_minicpm5 slender_gemma4 slender_nemochonk)"
        self.assertNotIn(non_hip, TEXT)
        self.assertIn("target_link_libraries(slender_backends PUBLIC slender_inkling2 slender_minicpm5 slender_gemma4 slender_nemochonk)", TEXT)
        # HIP opt-in: each family is linked (and defined) only when its switch is on, on the manifest, which is the
        # single link path to slender.
        for switch, lib, macro in (("SLENDER_HIP_INKLING2", "slender_inkling2", "INKLING2"),
                                    ("SLENDER_HIP_GEMMA4", "slender_gemma4", "GEMMA4"),
                                    ("SLENDER_HIP_MINICPM5", "slender_minicpm5", "MINICPM5")):
            blocks = [m.group(1) for m in
                      re.finditer(rf"if\(SLENDER_ENABLE_HIP AND {switch}\)\n(.*?)\n  endif\(\)", TEXT, re.S)]
            self.assertEqual(len(blocks), 1, switch)
            joined = "\n".join(blocks)
            self.assertIn(f"target_link_libraries(slender_backends PUBLIC {lib})", joined)
            self.assertIn(f"target_compile_definitions(slender_backends PUBLIC SLENDER_HAVE_{macro}=1)", joined)
            self.assertNotIn(f"target_link_libraries(slender PRIVATE {lib})", joined)
            self.assertNotIn(f"target_compile_definitions(slender PRIVATE SLENDER_HAVE_{macro}=1)", joined)

    def test_runtime_runner_is_in_slender_runtime(self):
        rt = re.search(r"add_library\(slender_runtime STATIC[^)]*\)", TEXT, re.S)
        self.assertIsNotNone(rt)
        self.assertIn("src/runtime/runner.cpp", rt.group(0))

    def test_the_registry_family_switch_is_guarded_by_slender_have_backends(self):
        # The family switch is compiled out on gfx906 (no slender_runtime / slender_backends there), so every reference to
        # the registry, the manifest and the runner sits under SLENDER_HAVE_BACKENDS, and --families prints qwen4exp then
        # only the families this build links.
        for needle in ('#include "slender/runtime/runner.hpp"', 'slender::models::register_backends();',
                       'slender::runtime::run_backend('):
            self.assertIn(needle, GENERATE)
            before = GENERATE[:GENERATE.index(needle)]
            self.assertGreater(before.rfind("#if defined(SLENDER_HAVE_BACKENDS)"), before.rfind("#endif"), needle)
        # Legacy Qwen4 fallthrough: a file whose architecture is not in the manifest is not taken by the registry (so a
        # retired qwen35moe file reaches the legacy error instead of a registry crash), and the old engine call is gone.
        self.assertIn("other = arch != nullptr && slender::runtime::find_backend(arch->s) != nullptr;", GENERATE)
        self.assertNotIn("ModelFamily::Qwen35Moe", GENERATE)
        self.assertNotIn("qwen35::", GENERATE)
        self.assertNotIn("slender/qwen35/engine.hpp", GENERATE)
        self.assertNotIn("SLENDER_HAVE_QWEN35", GENERATE)
        self.assertNotIn("qwen36", GENERATE)
        block = re.search(r'if \(std::strcmp\(argv\[i\], "--families"\) == 0\) \{(.*?)\n            return 0;',
                          GENERATE, re.S)
        self.assertIsNotNone(block)
        fam = block.group(1)
        self.assertIn('std::printf("qwen4exp");', fam)
        for macro, token in (("INKLING2", " inkling2"), ("MINICPM5", " minicpm5_moe"), ("GEMMA4", " gemma4"),
                             ("NEMOCHONK", " nemochonk")):
            self.assertRegex(fam, rf'#if defined\(SLENDER_HAVE_{macro}\)\s*\n\s*std::printf\("{re.escape(token)}"\);')
        self.assertIn("#if defined(SLENDER_HAVE_BACKENDS)", fam)
        self.assertNotIn("qwen35moe", fam)

    def test_nc_pack_bank_builds_with_tests_off(self):
        # NemoChonk's bank packer is a normal target beside the engine: its add_executable and link lines come before the
        # tests block, so a preset build with SLENDER_BUILD_TESTS=OFF still produces nc_pack_bank.
        pack = TEXT.index("add_executable(nc_pack_bank tests/models/nc_pack_bank.cpp)")
        link = TEXT.index("target_link_libraries(nc_pack_bank PRIVATE")
        tests_at = TEXT.index("if(SLENDER_BUILD_TESTS)\n    add_executable(nemochonk_unit_test")
        self.assertLess(pack, link)
        self.assertLess(link, tests_at)
        # The stale "Phase 1 CPU-only skeleton ... No GPU forward kernels yet" comment above slender_nemochonk is gone.
        self.assertNotIn("Phase 1 CPU-only skeleton", TEXT)
        self.assertNotIn("No GPU forward kernels yet", TEXT)

    def test_the_w4a4_target_gets_the_hip_definition(self):
        self.assertRegex(TEXT, r"if\(TARGET slender_mmq_w4a4\)\n\s+target_compile_definitions\(slender_mmq_w4a4 PRIVATE GGML_USE_HIP\)")

    def test_overlay_sources_and_the_f16_stub_are_in_the_gfx906_build(self):
        tail = TEXT[TEXT.index("# ---- HIP gfx906: every CUDA source"):]
        self.assertIn("${_slender_tq_overlay_dir}/quantize.cu", tail)
        self.assertIn("mmq-instance-${_t}.cu", tail)
        self.assertIn("target_sources(slender_mmq PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill/moe_f16_kq.cu)", tail)
        self.assertLess(tail.index("moe_f16_kq.cu"), tail.index("set_source_files_properties(${_slender_cu} PROPERTIES LANGUAGE HIP)"))


if __name__ == "__main__":
    unittest.main()
