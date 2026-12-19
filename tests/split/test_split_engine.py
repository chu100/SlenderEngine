"""Engine-source, CMake, peer-isolation, and `server.presets` TP2/TP4 split tests for `src/split`."""

from __future__ import annotations

import os
import re
import tempfile
import unittest
from pathlib import Path

from server.presets import build_engine_argv

ROOT = Path(__file__).resolve().parents[2]


class HipArchSources(unittest.TestCase):
    """The AMD architecture rules that live in the split engine sources: pinned so a refactor cannot drop the guard."""

    SRC = ROOT / "src" / "split"

    def text(self, rel: str) -> str:
        return (self.SRC / rel).read_text(encoding="utf-8")

    def test_the_self_test_runs_before_the_model_loads_on_a_card_nobody_has_run(self):
        model = self.text("src/model.cpp")
        i = model.index("void check_cards()")
        j = model.index("selftest_decide(", i)
        self.assertLess(j, model.index("float f16_to_f32", i))           # inside check_cards, which Model::Model calls first
        self.assertIn("FNX_SELFTEST_FAIL", self.text("src/hip/selftest_policy.hpp"))
        self.assertIn("selftest.cu", self.text("CMakeLists.txt"))
        self.assertRegex(self.text("src/hip/selftest_policy.hpp"), r'arch_tested\([^)]*\)\s*\{\s*return gcn_arch\.rfind\("gfx1201", 0\) == 0;')

    def test_the_code_objects_and_the_card_check_agree(self):
        cmake = self.text("CMakeLists.txt")
        for arch in ("gfx1201", "gfx1200", "gfx11-generic"):
            self.assertIn(arch, cmake)
        model = self.text("src/model.cpp")
        for arch in ("gfx1201", "gfx1200", "gfx1100", "gfx1101", "gfx1102", "gfx1103"):
            self.assertIn('"%s"' % arch, model)


class NoPeerAccess(unittest.TestCase):
    """Pictures of the rule 'no peer access in any path' for the NVIDIA split: nothing under src/split may call the CUDA peer APIs, and the HIP peer APIs
    appear in exactly one file, src/split/src/hip/peer.h (AMD only: it runs only after a start probe of every directed pair, and FNX_PEER=0 forces the host exchange)."""

    FORBIDDEN = re.compile(r" (cudaDeviceEnablePeerAccess|cudaDeviceDisablePeerAccess|cuCtxEnablePeerAccess|cudaMemcpyPeer(?:Async)?|"
                           r"cudaMemcpy3DPeer(?:Async)?|cuMemcpyPeer(?:Async)?|cuMemcpy3DPeer(?:Async)?) ")
    FORBIDDEN_HIP = re.compile(r" (hipDeviceEnablePeerAccess|hipDeviceDisablePeerAccess|hipMemcpyPeer(?:Async)?|hipMemcpy3DPeer(?:Async)?|hipCtxEnablePeerAccess) ")
    HIP_PEER_FILE = "src/split/src/hip/peer.h"

    def _code_lines(self):
        for p in sorted((ROOT / "src" / "split").rglob("*")):
            if p.suffix not in (".cu", ".cuh", ".cpp", ".hpp", ".h"):
                continue
            for n, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                yield p, n, line, line.split("//", 1)[0]

    def test_no_cuda_peer_call_in_the_engine_sources(self):
        bad = [f"{p.relative_to(ROOT)}:{n}: {line.strip()[:100]}" for p, n, line, code in self._code_lines() if self.FORBIDDEN.search(code)]
        self.assertEqual(bad, [], "CUDA peer access in the split engine:\n" + "\n".join(bad))

    def test_hip_peer_calls_only_in_the_one_probed_file(self):
        bad = [f"{p.relative_to(ROOT).as_posix()}:{n}: {line.strip()[:100]}" for p, n, line, code in self._code_lines()
               if self.FORBIDDEN_HIP.search(code) and p.relative_to(ROOT).as_posix() != self.HIP_PEER_FILE]
        self.assertEqual(bad, [], "HIP peer access outside " + self.HIP_PEER_FILE + ":\n" + "\n".join(bad))

    def test_the_hip_peer_file_enables_access_but_never_uses_the_copy_engine(self):
        text = (ROOT / self.HIP_PEER_FILE).read_text(encoding="utf-8")
        code = "\n".join(l.split("//", 1)[0] for l in text.splitlines())
        self.assertIn("hipDeviceEnablePeerAccess", code)
        self.assertNotRegex(code, r"hipMemcpy(?:3D)?Peer")   # kernel stores only, no peer copies

    def test_the_peer_file_is_only_compiled_into_the_hip_build_and_the_default_is_pinned(self):
        engine = (ROOT / "src" / "split" / "src" / "engine.cu").read_text(encoding="utf-8")
        i = engine.index('#include "hip/peer.h"')
        self.assertEqual(engine[:i].rstrip().splitlines()[-1].strip(), "#if FNX_HIP")
        policy = (ROOT / "src" / "split" / "src" / "hip" / "peer_policy.hpp").read_text(encoding="utf-8")
        self.assertRegex(policy, r"constexpr bool PEER_DEFAULT_ON = (false|true);")

    def test_rccl_is_loaded_at_run_time_never_linked_and_its_default_is_pinned(self):
        rd = (ROOT / "src" / "split" / "src" / "hip" / "rccl_dl.hpp").read_text(encoding="utf-8")
        self.assertIn("dlopen(", rd)
        self.assertNotIn("hip_runtime", rd)   # CPU only: tools/rccl_policy_test.cpp forces a missing library without a card
        self.assertRegex(rd, r"constexpr bool RCCL_DEFAULT_ON = (false|true);")
        cmake = (ROOT / "src" / "split" / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertNotRegex(cmake.replace("rccl_policy_test", ""), r"(?i)rccl")   # no find_package(rccl), no -lrccl
        for p in (ROOT / "src" / "split" / "src").rglob("*"):
            if p.suffix in (".cu", ".cuh", ".cpp", ".hpp", ".h") and p.name not in ("rccl.h", "rccl_dl.hpp", "prefill.cu", "engine.cu", "engine.hpp"):
                self.assertNotIn("rccl.h>", p.read_text(encoding="utf-8", errors="ignore"), p.name)

    def test_the_peer_probe_and_the_27b_files_are_gone(self):
        names = {p.name for p in (ROOT / "src" / "split" / "src").iterdir()}
        self.assertNotIn("peer_probe.cu", names)
        self.assertFalse([n for n in names if n.startswith("s27_")])

    def test_the_licence_and_the_credit_travel_with_the_code(self):
        lic = (ROOT / "third_party" / "sfnx" / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("John Fink", lic)
        self.assertIn("MIT License", lic)
        notice = (ROOT / "third_party" / "sfnx" / "NOTICE.md").read_text(encoding="utf-8")
        self.assertIn("John Fink", notice)
        self.assertIn("github.com/johnfink8/sfnx", notice)


class Qwen4Split(unittest.TestCase):
    """Qwen4-35B-A3B TP2/TP4 binary resolution via `server.presets.build_engine_argv` and CUDA PLX peer isolation."""

    def test_server_presets_resolves_tp2_tp4_split_binaries_and_flags(self):
        suf = ".exe" if os.name == "nt" else ""
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / f"slenderengine{suf}").write_bytes(b"")
            (d / f"slenderengine-split-qwen4-2{suf}").write_bytes(b"")
            (d / f"slender-split-qwen4-4{suf}").write_bytes(b"")
            ple = d / "ple-qwen4.gguf"
            ple.write_bytes(b"GGUF")

            argv1, kind1 = build_engine_argv({"model": "/m/qwen4.gguf", "tp": 1, "draft_vocab": "en"}, bin_dir=d)
            self.assertEqual(kind1, "slenderengine")
            self.assertEqual(argv1[0], str(d / f"slenderengine{suf}"))
            self.assertIn("--mtp-draft-vocab", argv1)

            # Unified slenderengine binary present -> prefers unified `slenderengine --serve --tp N`
            argv2, kind2 = build_engine_argv(
                {"model": "/m/qwen4.gguf", "ple": str(ple), "tp": 2, "batch": 4, "draft_vocab": "en",
                 "max_context": 32768, "lora": ["/m/a.lora.gguf:0.8", "/m/b.lora.gguf"]},
                bin_dir=d,
            )
            self.assertEqual(kind2, "sfnx")
            self.assertEqual(argv2[0], str(d / f"slenderengine{suf}"))
            self.assertIn("--serve", argv2)
            self.assertEqual(argv2[argv2.index("--tp") + 1], "2")
            self.assertEqual(argv2[argv2.index("--ple-gguf") + 1], str(ple))
            self.assertEqual(argv2[argv2.index("--draft-vocab") + 1], "en")
            self.assertEqual(argv2[argv2.index("--batch") + 1], "4")
            self.assertEqual([argv2[i + 1] for i, x in enumerate(argv2) if x == "--lora"],
                             ["/m/a.lora.gguf:0.8", "/m/b.lora.gguf"])
            self.assertNotIn("--mtp-draft-vocab", argv2)
            self.assertNotIn("--pack", argv2)

            argv4, kind4 = build_engine_argv({"model": "/m/qwen4.gguf", "tp": 4, "lora": "/m/c.lora.gguf"}, bin_dir=d)
            self.assertEqual(kind4, "sfnx")
            self.assertEqual(argv4[0], str(d / f"slenderengine{suf}"))
            self.assertEqual(argv4[argv4.index("--tp") + 1], "4")
            self.assertEqual(argv4[argv4.index("--lora") + 1], "/m/c.lora.gguf")

            # Legacy standalone split-only dir (no unified slenderengine) -> falls back to standalone split binaries
            d_legacy = d / "legacy_split"
            d_legacy.mkdir()
            (d_legacy / f"slenderengine-split-qwen4-2{suf}").write_bytes(b"")
            (d_legacy / f"slender-split-qwen4-4{suf}").write_bytes(b"")

            argv2_leg, kind2_leg = build_engine_argv({"model": "/m/qwen4.gguf", "tp": 2}, bin_dir=d_legacy)
            self.assertEqual(kind2_leg, "sfnx")
            self.assertEqual(argv2_leg[0], str(d_legacy / f"slenderengine-split-qwen4-2{suf}"))
            self.assertNotIn("--tp", argv2_leg)

            argv4_leg, kind4_leg = build_engine_argv({"model": "/m/qwen4.gguf", "tp": 4}, bin_dir=d_legacy)
            self.assertEqual(kind4_leg, "sfnx")
            self.assertEqual(argv4_leg[0], str(d_legacy / f"slender-split-qwen4-4{suf}"))
            self.assertNotIn("--tp", argv4_leg)

    def test_cuda_peer_module_lives_outside_src_split_and_links_only_to_qwen4(self):
        hdr = ROOT / "include" / "slender" / "kernels" / "split_cuda_peer.hpp"
        src = ROOT / "src" / "kernels" / "cuda" / "split_cuda_peer.cu"
        self.assertTrue(hdr.is_file())
        self.assertTrue(src.is_file())
        src_text = src.read_text(encoding="utf-8")
        self.assertIn("cudaDeviceCanAccessPeer", src_text)
        self.assertIn("cudaDeviceEnablePeerAccess", src_text)
        self.assertNotIn("cudaMemcpyPeer", src_text)   # kernel stores + system fence only
        cmake = (ROOT / "src" / "split" / "CMakeLists.txt").read_text(encoding="utf-8")
        fnx_block = cmake[:cmake.index("if(SLENDER_SPLIT_QWEN4")]
        qwen4_block = cmake[cmake.index("if(SLENDER_SPLIT_QWEN4"):]
        self.assertNotIn("slender_split_cuda_peer", fnx_block)
        self.assertNotIn("FNX_CUDA_PEER", fnx_block)
        self.assertNotIn("FNX_QWEN4", fnx_block)
        self.assertIn("slender_split_cuda_peer", qwen4_block)
        self.assertIn("slenderengine-split-qwen4-${_n}", qwen4_block)
        self.assertIn("FNX_CUDA_PEER=1", qwen4_block)
        self.assertIn("FNX_QWEN4=1", qwen4_block)


if __name__ == "__main__":
    unittest.main()
