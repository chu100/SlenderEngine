#!/usr/bin/env python3
"""SlenderEngine full-screen Textual setup wizard.

All decisions live in ``tools/setup_core/``; this file only renders widgets and moves
state between them.  ``--plain`` and ``tools/slender_setup.py`` use the same core.
"""
from __future__ import annotations

import json
import os
import shlex
import shutil
import sys
import threading
import time
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
for _path in (TOOLS_DIR, TOOLS_DIR.parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from setup_core import (  # noqa: E402
    builder,
    downloader,
    errors,
    estimator,
    launcher,
    probe,
    scanner,
    storage,
    toolchain,
)

try:  # Textual is optional: the plain fallback and tests must run without it.
    from rich.markup import escape as _rich_escape
    from rich.text import Text
    from textual import work
    from textual.app import App, ComposeResult
    from textual.binding import Binding
    from textual.containers import Horizontal, Vertical, VerticalScroll
    from textual.screen import ModalScreen, Screen
    from textual.widgets import (
        Button,
        Checkbox,
        ContentSwitcher,
        Footer,
        Header,
        Input,
        Label,
        OptionList,
        RichLog,
        Select,
        Static,
    )
    from textual.widgets.option_list import Option
    from textual.worker import Worker
    from textual import events

    TEXTUAL_AVAILABLE = True
except Exception:  # pragma: no cover - exercised only in a bare Python environment
    TEXTUAL_AVAILABLE = False
    Text = None  # type: ignore
    _rich_escape = lambda value: value  # type: ignore

IS_WIN = os.name == "nt"

HELP_TEXT = """SlenderEngine setup wizard

Keys
  Left / Right    previous / next screen
  M               Disk Manager
  H               this help
  D               save redacted setup-diagnostics.log
  Q               quit

Model pack rules
  inkling2 / minicpm5 / gemma4   no pack required; runs from the GGUF or native directory
  qwen4 / flashnext              direct load by default; packing is opt-in for SSD streaming or DFlash2
  nemochonk                      nc_experts.bank (47,915,728,896 bytes for the real 95B) is required for NVMe streaming

The wizard writes setup files and (when you choose) builds, downloads, packs and mirrors. The Review screen
shows the exact plan before anything runs. Cancel is safe at any step; .part files are removed by the next run.
"""


if TEXTUAL_AVAILABLE:

    class HelpScreen(ModalScreen):
        BINDINGS = [Binding("escape", "dismiss", "Close"), Binding("h", "dismiss", "Close")]

        def compose(self) -> ComposeResult:
            with Vertical(id="modal"):
                yield Label("Help", classes="modal-title")
                yield Static(HELP_TEXT)
                yield Button("Close", id="modal-close", variant="primary")

        def on_button_pressed(self, event: Button.Pressed) -> None:
            if event.button.id == "modal-close":
                self.dismiss()

    class DiskManagerScreen(ModalScreen):
        BINDINGS = [Binding("escape", "dismiss", "Close")]

        def compose(self) -> ComposeResult:
            with Vertical(id="modal-wide"):
                yield Label("Disk Manager", classes="modal-title")
                yield Static("HF cache models, build directories, packs and banks. Deletion needs the checkbox and an exact path.")
                yield Static(id="disk-list")
                yield Input(placeholder="Exact path to delete (copy from the list above)", id="disk-path")
                yield Checkbox("I understand this permanently deletes the path above", id="disk-confirm")
                with Horizontal():
                    yield Button("Refresh", id="disk-refresh")
                    yield Button("Delete", id="disk-delete", variant="error")
                    yield Button("Close", id="disk-close", variant="primary")

        def on_mount(self) -> None:
            self.refresh_list()

        def refresh_list(self) -> None:
            app = self.app
            items = storage.list_storage_items(app.repo_root)
            lines = []
            for item in items[:200]:
                lines.append(f"{item['kind']:>16}  {storage.human_bytes(item['bytes']):>12}  {item['path']}")
            if not lines:
                lines.append("No HF cache models, build dirs, packs or banks found under this repo root.")
            self.query_one("#disk-list", Static).update("\n".join(lines))

        def on_button_pressed(self, event: Button.Pressed) -> None:
            bid = event.button.id or ""
            if bid == "disk-refresh":
                self.refresh_list()
            elif bid == "disk-close":
                self.dismiss()
            elif bid == "disk-delete":
                path = self.query_one("#disk-path", Input).value
                confirmed = self.query_one("#disk-confirm", Checkbox).value
                try:
                    removed = storage.delete_storage_item(path, confirm=confirmed, allowed_root=self.app.repo_root)
                    self.app.notify("Deleted " + path if removed else "Path did not exist", severity="information" if removed else "warning")
                    self.refresh_list()
                except Exception as exc:
                    self.app.notify(f"Delete refused: {exc}", severity="error")

    class SetupTui(App):
        TITLE = "SlenderEngine Setup"
        SUB_TITLE = "Bulletproof setup wizard"
        CSS = """
        Screen { layout: vertical; }
        #main { height: 1fr; }
        #left { width: 1fr; height: 1fr; padding: 0 1; }
        #sidebar-pane { width: 42; height: 1fr; padding: 0 1; border-left: solid $accent; }
        #sidebar { height: 1fr; }
        .step { height: 1fr; padding: 0 1; }
        .step-title { text-style: bold; margin-bottom: 1; }
        .hint { color: $text-muted; margin-top: 1; }
        .banner { border: round $accent; padding: 0 1; margin: 1 0; height: auto; }
        #nav { height: auto; padding: 0 1; }
        #step-log { height: 1fr; min-height: 10; border: round $accent; }
        #modal, #modal-wide { width: 80%; height: 80%; padding: 1 2; border: thick $accent; background: $surface; }
        #modal-wide #disk-list { height: 1fr; overflow-y: auto; border: round $accent; padding: 0 1; }
        Label.modal-title { text-style: bold; margin-bottom: 1; }
        Input, Select, Checkbox { margin-bottom: 1; }
        .row { height: auto; }
        """

        BINDINGS = [
            Binding("left", "prev_step", "Back"),
            Binding("right", "next_step", "Next"),
            Binding("m", "disk_manager", "Disk Manager"),
            Binding("h", "help", "Help"),
            Binding("d", "diagnostics", "Diagnostics"),
            Binding("q", "quit", "Quit"),
        ]

        def __init__(self, *, repo_root: str | os.PathLike[str] | None = None, args=None, **kwargs):
            super().__init__(**kwargs)
            self.repo_root = Path(repo_root) if repo_root else TOOLS_DIR.parent
            self.args = args
            self.step = 1
            self.probe_data: dict = {}
            self.tc: dict = {}
            self.models: list[dict] = []
            self.selected_model: dict | None = None
            self.selected_path: str = ""
            self.selected_family: str | None = None
            self.hf_repo: str = ""
            self.hf_token: str = ""
            self.download_done: bool = False
            self.use_vision: bool = False
            self.use_drafter: bool = False
            self.ctx: int = 32768
            self.kv_precision: str = "q8_0"
            self.sparse_kv: bool = True
            self.kv_resident: str = ""
            self.pack_enabled: bool = False
            self.ssd: str = ""
            self.ssd2: str = ""
            self.ram_cache_gib: float = 8.0
            self.host_embed: bool | None = None
            self.port: int = launcher.DEFAULT_PORT
            self.host: str = "127.0.0.1"
            self.api_key: str = ""
            self.tp: str = ""
            self.extra_args: str = ""
            self.reasoning_effort: str = "low"
            self.auto_open_browser: bool = False
            self.park_mode: str = "ram"
            self.rebuild: bool = False
            self.self_test: bool = False
            self.no_build: bool = False
            self._cancel = threading.Event()
            self._step_status: dict[int, str] = {}
            self._log_lines: list[str] = []
            self._busy = False
            self._state_path = self.repo_root / "slender_setup_state.json"
            self._resume_step = 1
            self._sidebar_text = ""
            self._last_estimate: dict | None = None

        # --------------------------------------------------------------------------------------------------------
        # Lifecycle / layout
        # --------------------------------------------------------------------------------------------------------

        def compose(self) -> ComposeResult:
            yield Header()
            with Horizontal(id="main"):
                with Vertical(id="left"):
                    with ContentSwitcher(initial="step-1", id="steps"):
                        with VerticalScroll(id="step-1", classes="step"):
                            yield Label("1  Welcome & hardware check", classes="step-title")
                            yield Static(id="welcome-hardware")
                            yield Static(id="welcome-fits")
                            with Horizontal(classes="row"):
                                yield Button("Guided Setup", id="btn-guided", variant="primary")
                                yield Button("Quick Launch Saved Preset", id="btn-saved")
                                yield Button("Rebuild / Update", id="btn-rebuild")
                                yield Button("Disk Manager", id="btn-disk")
                            yield Static("Setup is opt-in: nothing is installed, downloaded, packed or deleted until you choose it.", classes="hint")
                        with VerticalScroll(id="step-2", classes="step"):
                            yield Label("2  Model picker, auto-discovery & Hugging Face", classes="step-title")
                            yield Static("Pick a detected model, or type a path (surrounding quotes are removed).", classes="hint")
                            yield OptionList(id="model-list")
                            yield Input(placeholder="Local path or detected model path", id="model-path")
                            with Horizontal(classes="row"):
                                yield Button("Use Path", id="btn-use-path")
                                yield Button("Rescan", id="btn-rescan")
                            yield Label("Hugging Face download (optional; scoped, with a dry-run size check)")
                            yield Input(placeholder="Repo id, e.g. org/model-GGUF", id="hf-repo")
                            yield Input(placeholder="Include patterns, comma-separated (optional; e.g. *Q4_K_M*)", id="hf-include")
                            with Horizontal(classes="row"):
                                yield Button("HF Dry Run", id="btn-hf-dry")
                                yield Button("Download", id="btn-hf-download")
                            yield Input(placeholder="Masked token (only if the repo is gated; never logged)", password=True, id="hf-token")
                            yield Static(id="model-info")
                            yield Static(id="hf-status")
                        with VerticalScroll(id="step-3", classes="step"):
                            yield Label("3  Companion files", classes="step-title")
                            yield Static("Auto-detected companions are listed here. Toggle only what you want wired.", classes="hint")
                            yield Static(id="companion-info")
                            yield Checkbox("Use detected vision projector (mmproj; 0 MiB VRAM at rest)", id="chk-vision")
                            yield Checkbox("Use detected drafter (DFlash2 / DSpark / MTP)", id="chk-drafter")
                            yield Static(id="companion-note")
                        with VerticalScroll(id="step-4", classes="step"):
                            yield Label("4  Context, KV precision & explainers", classes="step-title")
                            with Horizontal(classes="row"):
                                yield Select([(f"{v // 1024}K", str(v)) for v in (4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576)],
                                             value="32768", id="sel-ctx", allow_blank=False)
                                yield Select([(p, p) for p in ("q8_0", "nvfp4", "fp8", "fp16", "f32", "q4_0")],
                                             value="q8_0", id="sel-kv", allow_blank=False)
                            yield Input(placeholder="--kv-resident override (default 32K where supported; empty = auto)", id="in-kv-resident")
                            yield Checkbox("Enable PagedSparseKV sparse full-attention store (Inkling 2 when useful)", id="chk-sparse", value=True)
                            yield Static(id="kv-summary")
                            yield Static(id="explainer-card", classes="banner")
                        with VerticalScroll(id="step-5", classes="step"):
                            yield Label("5  Storage, packing & SSD offload", classes="step-title")
                            yield Static(id="pack-banner", classes="banner")
                            yield Select([(str(i), f"Drive {i}") for i in range(0)], id="sel-drive", allow_blank=True)
                            yield Input(placeholder="Pack directory / primary bank path (empty = default)", id="in-ssd")
                            yield Input(placeholder="Second SSD path (optional; same-physical-disk guard warns)", id="in-ssd2")
                            yield Checkbox("Opt in to the full Qwen4 / Flash-Next expert pack (SSD streaming / DFlash2)", id="chk-pack")
                            yield Checkbox("NemoChonk: keep the 1.50 GiB embedding in host RAM (--host-embed; frees ~1.50 GiB VRAM)", id="chk-host-embed")
                            yield Static("RAM cache (NemoChonk) auto = clamp(available RAM - 10 GiB, 0, 8 GiB); 0 = pure SSD streaming", classes="hint")
                            yield Select([(f"{v / 2:.1f} GiB", f"{v / 2:.1f}") for v in range(17)],
                                         value="8.0", id="sel-ram-cache", allow_blank=False)
                            yield Static("8.0 GiB", id="ram-cache-readout")
                            yield Static(id="storage-note")
                        with VerticalScroll(id="step-6", classes="step"):
                            yield Label("6  Advanced / server settings", classes="step-title")
                            yield Static("Collapsed by default in the wizard flow: set only what you need.", classes="hint")
                            with Horizontal(classes="row"):
                                yield Input(value="8080", placeholder="Port", id="in-port")
                                yield Input(value="127.0.0.1", placeholder="Bind address", id="in-host")
                            yield Input(placeholder="API key (optional; recommended when binding 0.0.0.0; never logged)", password=True, id="in-api-key")
                            yield Checkbox("Auto-open the browser after launch", id="chk-browser")
                            yield Label("NemoChonk reasoning_effort (a per-request chat setting; [THINK] tokens count toward --n)")
                            yield Select([(v, v) for v in ("low", "high", "max")], value="low", id="sel-reasoning", allow_blank=False)
                            yield Label("Conversation parking (server --park)")
                            yield Select([("RAM (ram)", "ram"), ("SSD (ssd)", "ssd"), ("Both (both)", "both"), ("Off (off)", "off")],
                                         value="ram", id="sel-park", allow_blank=False)
                            yield Input(placeholder="Tensor parallel --tp (N or auto; only Qwen4/Flash-Next with 2+ CUDA GPUs)", id="in-tp")
                            yield Input(placeholder="Extra server args (space-separated, optional)", id="in-extra")
                            yield Static(id="advanced-note")
                        with VerticalScroll(id="step-7", classes="step"):
                            yield Label("7  Review, execute & self-test", classes="step-title")
                            yield Static(id="review-summary", classes="banner")
                            yield Checkbox("Rebuild/configure if needed (SLENDER_BUILD_TESTS=OFF)", id="chk-rebuild", value=True)
                            yield Checkbox("Run optional /health + /v1/models self-test after setup", id="chk-self-test")
                            yield Button("Execute plan", id="btn-execute", variant="primary")
                            yield Button("Cancel background work", id="btn-cancel", variant="warning")
                            yield RichLog(id="step-log", markup=False, highlight=False)
                            yield Static(id="step-checklist")
                    with Horizontal(id="nav"):
                        yield Button("Back", id="btn-back")
                        yield Button("Next", id="btn-next", variant="primary")
                        yield Button("Quit", id="btn-quit")
                with Vertical(id="sidebar-pane"):
                    yield Static(id="sidebar")
            yield Footer()

        def on_mount(self) -> None:
            self.probe_data = probe.collect_probe(self.repo_root)
            self.tc = toolchain.detect_toolchain(self.repo_root)
            self.models = scanner.scan_models(repo_root=self.repo_root)
            self._populate_hardware()
            self._populate_models()
            self._populate_drives()
            self._populate_family_dependent()
            # Pre-fill the NemoChonk RAM-cache slider with the safe auto value:
            # clamp(available host RAM - 10 GiB, 0, 8 GiB).
            ram_avail = float((self.probe_data.get("ram") or {}).get("available_gib", 0) or 0)
            auto_ram = max(0.0, min(8.0, ram_avail - 10.0)) if ram_avail > 0 else 4.0
            self.ram_cache_gib = round(auto_ram * 2) / 2.0
            try:
                self.query_one("#sel-ram-cache", Select).value = f"{self.ram_cache_gib:.1f}"
                self.query_one("#ram-cache-readout", Static).update(f"{self.ram_cache_gib:.1f} GiB")
            except Exception:
                pass
            self._restore_state()
            self._update_sidebar()
            self._update_checklist()
            self._update_advanced_note()
            self._update_review()
            if self._resume_step > 1:
                self._set_step(self._resume_step)
                self.notify(f"Resumed from saved step {self._resume_step}.", severity="information")

        # --------------------------------------------------------------------------------------------------------
        # Small helpers
        # --------------------------------------------------------------------------------------------------------

        def _populate_hardware(self) -> None:
            gpus = self.probe_data.get("gpus") or []
            lines = []
            if gpus:
                for g in gpus:
                    lines.append(
                        f"GPU {g.get('index')}: {g.get('name')}  {g.get('vram_gib', 0):.1f} GiB VRAM, "
                        f"{g.get('free_gib', 0):.1f} GiB free, sm_{int(round(g.get('compute_cap', 0) * 10))}"
                    )
            else:
                lines.append("No NVIDIA/AMD GPU probe answered; the estimates are informational only.")
            ram = self.probe_data.get("ram", {})
            cpu = self.probe_data.get("cpu", {})
            lines.append(f"RAM: {ram.get('total_gib', 0):.1f} GiB total / {ram.get('available_gib', 0):.1f} GiB available")
            avx = []
            if cpu.get("avx2") is True:
                avx.append("AVX2")
            if cpu.get("avx512") is True:
                avx.append("AVX-512")
            lines.append(f"CPU: {cpu.get('name', 'unknown')} ({cpu.get('logical_cpus', 0)} threads; {'/'.join(avx) or 'ISA unknown'})")
            lines.append(f"Toolchain: git={'yes' if self.tc.get('git', {}).get('path') else 'no'}, "
                         f"cmake={'yes' if self.tc.get('cmake', {}).get('path') else 'no'}, "
                         f"ninja={'yes' if self.tc.get('ninja', {}).get('path') else 'no'}, "
                         f"nvcc={self.tc.get('cuda', {}).get('version') or 'no'}, "
                         f"vcvars64={'yes' if self.tc.get('compiler', {}).get('vcvars64') else 'no'}")
            stale = builder.stale_build(self.repo_root, self.repo_root / "build")
            if stale.get("stale"):
                lines.append("Stale build alert: " + stale.get("reason", "build is behind git HEAD"))
            self.query_one("#welcome-hardware", Static).update("\n".join(lines))
            fit_lines = []
            vram = (gpus[0].get("vram_gib", 0) if gpus else 0)
            ram_total = ram.get("total_gib", 0)
            for m in scanner.model_fit_candidates(self.models, vram, ram_total):
                fit_lines.append(f"{m.get('name')} [{m.get('setup_key') or m.get('family')}]: {m.get('fit')}")
            if not fit_lines:
                fit_lines.append("No models found in ./models or the HF cache. Use Quick Launch/Check or pick a path on the next screen.")
            self.query_one("#welcome-fits", Static).update("\n".join(fit_lines))

        def _populate_models(self) -> None:
            option_list = self.query_one("#model-list", OptionList)
            option_list.clear_options()
            for m in self.models:
                label = f"{m.get('name')}  [{m.get('setup_key') or m.get('family')}]" + ("" if m.get("complete", True) else "  INCOMPLETE")
                option_list.add_option(Option(label, id=str(m.get("path"))))
            self.query_one("#model-info", Static).update(
                f"Detected {len(self.models)} model path(s) from ./models, the HF cache and any saved roots."
            )

        def _populate_drives(self) -> None:
            drives = self.probe_data.get("drives") or []
            options = []
            for i, d in enumerate(drives):
                label = f"{d.get('mount')} ({d.get('fstype')}, {storage.human_bytes(d.get('free_bytes', 0))} free)"
                options.append((label, str(i)))
            if not options:
                options = [("No drive probe available; type a path below", "0")]
            select = self.query_one("#sel-drive", Select)
            select.set_options(options)
            try:
                select.value = options[0][1]
            except Exception:
                pass

        def _populate_family_dependent(self) -> None:
            card = estimator.explainer_card(self.selected_family or "qwen4exp")
            ctx_select = self.query_one("#sel-ctx", Select)
            ctx_select.set_options([(f"{v // 1024}K", str(v)) for v in sorted(set(card.get("context_choices", [4096, 8192, 16384, 32768, 65536, 131072, 262144])))])
            kv_select = self.query_one("#sel-kv", Select)
            kv_select.set_options([(p, p) for p in card.get("precision_choices", ["q8_0"])])
            try:
                ctx_select.value = str(estimator.DEFAULT_CONTEXT.get(self.selected_family or "qwen4exp", self.ctx))
                kv_select.value = estimator.DEFAULT_PRECISION.get(self.selected_family or "qwen4exp", self.kv_precision)
            except Exception:
                pass
            self.ctx = int(estimator.DEFAULT_CONTEXT.get(self.selected_family or "qwen4exp", self.ctx))
            self.kv_precision = estimator.DEFAULT_PRECISION.get(self.selected_family or "qwen4exp", self.kv_precision)
            self.query_one("#explainer-card", Static).update(self._card_text(card))
            self.query_one("#pack-banner", Static).update(self._pack_banner())

        def _card_text(self, card: dict) -> str:
            lines = [f"{card.get('title')}: Do I need to worry about KV?", card.get("kv_need_worry", ""), ""]
            lines.append("What works today:")
            lines.extend("  - " + x for x in card.get("works_today", []))
            lines.append("Planned / not wired yet:")
            lines.extend("  - " + x for x in card.get("planned", []))
            lines.append("Defaults: " + card.get("defaults", ""))
            return "\n".join(lines)

        def _pack_banner(self) -> str:
            fam = self.selected_family or "qwen4exp"
            req = estimator.PACK_REQUIREMENT.get(fam, "not required")
            if fam == "nemochonk":
                return ("PACK REQUIRED: nc_experts.bank (47,915,728,896 B = 44.625 GiB for the real 95B). "
                        "Required for 4K-aligned NVMe streaming on 12 GB-class cards; setup checks free space and runs nc_pack_bank when missing.")
            if fam == "qwen4exp":
                return ("PACK OPT-IN: direct GGUF load is the default. Enable the full qwen4 pack for SSD offload or when using DFlash2; "
                        "the pack is not required when the model fits in VRAM+RAM.")
            return "NO PACK REQUIRED: runs directly from the GGUF / native checkpoint directory."

        def _update_sidebar(self) -> None:
            gpus = self.probe_data.get("gpus") or []
            gpu = gpus[0] if gpus else {}
            vram_total = float(gpu.get("vram_gib", 0) or 0)
            free_vram = float(gpu.get("free_gib", 0) or 0)
            ram = self.probe_data.get("ram", {})
            ram_total = float(ram.get("total_gib", 0) or 0)
            ram_avail = float(ram.get("available_gib", 0) or 0)
            est = None
            try:
                est = estimator.estimate_model(
                    self.selected_path or None,
                    family=self.selected_family,
                    ctx=self.ctx,
                    precision=self.kv_precision,
                    vram_gib=vram_total,
                    free_vram_gib=free_vram,
                    ram_gib=ram_total,
                    available_ram_gib=ram_avail,
                    host_embed=self.host_embed,
                    sparse_kv=self.sparse_kv,
                )
            except Exception as exc:
                est = None
                self._sidebar_error = str(exc)
            lines: list[str] = ["LIVE RESOURCE SIDEBAR", ""]
            self._last_estimate = est
            if est:
                fixed = (est.get("dense_gib", 0) + est.get("head_gib", 0) + (0 if est.get("host_embed") else est.get("embedding_gib", 0))
                         + est.get("kv_total_vram_gib", 0) + est.get("state_gib", 0))
                exp = est.get("experts", {})
                total = est.get("vram_needed_gib", 0)
                bar = self._bar(total, vram_total)
                lines.append(f"VRAM  {bar}  {total:.2f} / {vram_total:.1f} GiB")
                lines.append(f"  Dense/Head/Embed: {fixed:.2f} GiB (trunk {est.get('dense_gib', 0):.2f}, head {est.get('head_gib', 0):.2f}, embed {est.get('embedding_gib', 0):.2f})")
                lines.append(f"  KV resident: {est.get('kv_total_vram_gib', 0):.2f} GiB; state {est.get('state_gib', 0):.2f} GiB")
                lines.append(f"  Experts VRAM: {exp.get('vram_count', 0)}/{exp.get('total_count', 0)} ({exp.get('vram_pct', 0):.1f}%) = {exp.get('vram_gib', 0):.2f} GiB")
                lines.append(f"  Reserve: {est.get('reserve_mib', 0)} MiB + workspace {est.get('workspace_mib', 0)} MiB")
                lines.append(f"  Fit: {est.get('fit_badge', '')}")
                lines.append("")
                lines.append(f"RAM   {self._bar(est.get('ram_needed_gib', 0), ram_total)}  {est.get('ram_needed_gib', 0):.2f} / {ram_total:.1f} GiB")
                lines.append(f"  OS/available headroom: {max(0.0, ram_avail - est.get('ram_needed_gib', 0)):.2f} GiB")
                disk_pack = est.get("disk_pack_gib", 0)
                drives = self.probe_data.get("drives") or []
                best_free = max([d.get("free_bytes", 0) for d in drives] or [0]) / (1024 ** 3)
                lines.append(f"Disk  {self._bar(disk_pack, best_free)}  pack {disk_pack:.2f} / best free {best_free:.1f} GiB")
                lines.append(f"  Model: {est.get('title')}  ctx={est.get('ctx_used')}  kv={est.get('precision')}")
                drafter = "yes" if self.use_drafter else "no"
                vision = "yes" if self.use_vision else "no"
                lines.append(f"  Drafter: {drafter}; Vision: {vision}; Host embed: {est.get('host_embed')}")
                if est.get("host_embed") is True:
                    lines.append("  host_embed ON frees ~1.50 GiB VRAM (auto below 10.5 GiB free).")
                if est.get("notes"):
                    lines.append("")
                    lines.extend("  - " + n for n in est.get("notes", [])[-3:])
            else:
                lines.append("Select a model to see live VRAM/RAM/pack estimates.")
                if getattr(self, "_sidebar_error", ""):
                    lines.append("Estimate unavailable: " + self._sidebar_error)
                lines.append(f"GPU: {gpu.get('name', 'unknown')} ({vram_total:.1f} GiB)")
                lines.append(f"RAM: {ram_total:.1f} GiB total / {ram_avail:.1f} GiB available")
            lines.append("")
            lines.append("Keys: [M] Disk Manager  [H] Help  [D] Save redacted diagnostics  [Q] Quit")
            self._sidebar_text = "\n".join(lines)
            self.query_one("#sidebar", Static).update(Text(self._sidebar_text))

        @staticmethod
        def _bar(used: float, total: float, width: int = 14) -> str:
            if total <= 0:
                return "[" + "?" * width + "]"
            frac = max(0.0, min(1.0, used / total))
            filled = int(round(frac * width))
            return "[" + "#" * filled + "-" * (width - filled) + "]"

        # --------------------------------------------------------------------------------------------------------
        # State refresh helpers
        # --------------------------------------------------------------------------------------------------------

        def _set_step(self, step: int) -> None:
            self.step = max(1, min(7, step))
            self.query_one("#steps", ContentSwitcher).current = f"step-{self.step}"
            self._save_state()
            self._update_sidebar()
            self._update_checklist()

        def _save_state(self) -> None:
            """Persist non-secret wizard progress so closing mid-run resumes cleanly."""
            data = {
                "step": self.step,
                "model_path": self.selected_path,
                "family": self.selected_family,
                "ctx": self.ctx,
                "kv_precision": self.kv_precision,
                "sparse_kv": self.sparse_kv,
                "pack_enabled": self.pack_enabled,
                "ssd": self.ssd,
                "ssd2": self.ssd2,
                "ram_cache_gib": self.ram_cache_gib,
                "host_embed": self.host_embed,
                "port": self.port,
                "host": self.host,
                "use_vision": self.use_vision,
                "use_drafter": self.use_drafter,
                "rebuild": self.rebuild,
                "self_test": self.self_test,
                "reasoning_effort": self.reasoning_effort,
                "park_mode": self.park_mode,
                "auto_open_browser": self.auto_open_browser,
            }
            try:
                storage.atomic_write_text(self._state_path, json.dumps(data, indent=2) + "\n")
            except OSError:
                pass

        def _restore_state(self) -> None:
            try:
                data = json.loads(self._state_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return
            if not isinstance(data, dict):
                return
            try:
                self._resume_step = max(1, min(7, int(data.get("step", 1))))
            except (TypeError, ValueError):
                self._resume_step = 1
            path = data.get("model_path")
            if path and Path(path).exists():
                try:
                    self._select_model_path(Path(path))
                except Exception:
                    pass
            try:
                if data.get("ctx"):
                    self.ctx = int(data["ctx"])
                    self.query_one("#sel-ctx", Select).value = str(self.ctx)
                if data.get("kv_precision"):
                    self.kv_precision = str(data["kv_precision"])
                    self.query_one("#sel-kv", Select).value = self.kv_precision
                if "sparse_kv" in data:
                    self.sparse_kv = bool(data["sparse_kv"])
                    self.query_one("#chk-sparse", Checkbox).value = self.sparse_kv
                if "pack_enabled" in data:
                    self.pack_enabled = bool(data["pack_enabled"])
                    self.query_one("#chk-pack", Checkbox).value = self.pack_enabled
                for key, widget in (("ssd", "#in-ssd"), ("ssd2", "#in-ssd2"), ("port", "#in-port"),
                                    ("host", "#in-host")):
                    if data.get(key) not in (None, ""):
                        self.query_one(widget, Input).value = str(data[key])
                if data.get("ssd"):
                    self.ssd = str(data["ssd"])
                if data.get("ssd2"):
                    self.ssd2 = str(data["ssd2"])
                if data.get("port"):
                    self.port = int(data["port"])
                if data.get("host"):
                    self.host = str(data["host"])
                if data.get("ram_cache_gib") is not None:
                    self.ram_cache_gib = round(max(0.0, min(8.0, float(data["ram_cache_gib"]))) * 2) / 2.0
                    self.query_one("#sel-ram-cache", Select).value = f"{self.ram_cache_gib:.1f}"
                    self.query_one("#ram-cache-readout", Static).update(f"{self.ram_cache_gib:.1f} GiB")
                if data.get("host_embed") is not None:
                    self.host_embed = bool(data["host_embed"])
                    self.query_one("#chk-host-embed", Checkbox).value = self.host_embed
                if "use_vision" in data:
                    self.use_vision = bool(data["use_vision"])
                    self.query_one("#chk-vision", Checkbox).value = self.use_vision
                if "use_drafter" in data:
                    self.use_drafter = bool(data["use_drafter"])
                    self.query_one("#chk-drafter", Checkbox).value = self.use_drafter
                if "rebuild" in data:
                    self.rebuild = bool(data["rebuild"])
                    self.query_one("#chk-rebuild", Checkbox).value = self.rebuild
                if "self_test" in data:
                    self.self_test = bool(data["self_test"])
                    self.query_one("#chk-self-test", Checkbox).value = self.self_test
                if data.get("reasoning_effort"):
                    self.reasoning_effort = str(data["reasoning_effort"])
                    self.query_one("#sel-reasoning", Select).value = self.reasoning_effort
                if data.get("park_mode"):
                    self.park_mode = str(data["park_mode"])
                    self.query_one("#sel-park", Select).value = self.park_mode
                if "auto_open_browser" in data:
                    self.auto_open_browser = bool(data["auto_open_browser"])
                    self.query_one("#chk-browser", Checkbox).value = self.auto_open_browser
            except Exception:
                pass
            self._refresh_from_selection()

        def _update_checklist(self) -> None:
            names = {
                1: "Dependencies", 2: "Download", 3: "Compile", 4: "Pack",
                5: "Mirror SSD2", 6: "Generate Launcher", 7: "Health Check",
            }
            lines = ["Live step checklist:"]
            for n in range(1, 8):
                status = self._step_status.get(n, "pending")
                lines.append(f"  [{n}] {names[n]:<17} {status}")
            if hasattr(self, "query_one"):
                try:
                    self.query_one("#step-checklist", Static).update("\n".join(lines))
                except Exception:
                    pass

        def _append_log(self, line: str) -> None:
            self._log_lines.append(line)
            try:
                self.query_one("#step-log", RichLog).write(line)
            except Exception:
                pass

        def _log_threadsafe(self, line: str) -> None:
            try:
                self.call_from_thread(self._append_log, line)
            except Exception:
                self._log_lines.append(line)

        def _set_status_threadsafe(self, n: int, status: str) -> None:
            def apply() -> None:
                self._step_status[n] = status
                self._update_checklist()

            try:
                self.call_from_thread(apply)
            except Exception:
                self._step_status[n] = status

        # --------------------------------------------------------------------------------------------------------
        # Events
        # --------------------------------------------------------------------------------------------------------

        def on_button_pressed(self, event: Button.Pressed) -> None:
            bid = event.button.id or ""
            if bid == "btn-next":
                self._set_step(self.step + 1)
            elif bid == "btn-back":
                self._set_step(self.step - 1)
            elif bid == "btn-quit":
                self.exit()
            elif bid == "btn-guided":
                self._set_step(2)
            elif bid == "btn-saved":
                self._set_step(6)
            elif bid == "btn-rebuild":
                self.rebuild = True
                self._set_step(7)
            elif bid == "btn-disk":
                self.push_screen(DiskManagerScreen())
            elif bid == "btn-rescan":
                self.models = scanner.scan_models(repo_root=self.repo_root)
                self._populate_models()
                self._populate_hardware()
            elif bid == "btn-use-path":
                raw = self.query_one("#model-path", Input).value
                path, err = scanner.validate_local_path(raw, must_exist=True)
                if path is None:
                    self.notify(err or "Path not found", severity="error")
                else:
                    self._select_model_path(path)
            elif bid == "btn-hf-dry":
                self._hf_dry_run()
            elif bid == "btn-hf-download":
                self._hf_download_clicked()
            elif bid == "btn-execute":
                self._start_execute()
            elif bid == "btn-cancel":
                self._cancel.set()
                self.notify("Cancellation requested; current file operations finish safely then stop.", severity="warning")

        def on_input_changed(self, event: Input.Changed) -> None:
            id_ = event.input.id or ""
            value = event.value
            if id_ == "model-path" and value.strip():
                path, _err = scanner.validate_local_path(value)
                if path is not None:
                    # Do not rescan on every keystroke; the Use Path button handles validation.
                    pass
            elif id_ == "hf-repo":
                self.hf_repo = value.strip()
            elif id_ == "hf-token":
                self.hf_token = value.strip()
            elif id_ == "in-ssd":
                self.ssd = value.strip()
            elif id_ == "in-ssd2":
                self.ssd2 = value.strip()
            elif id_ == "in-port":
                try:
                    self.port = int(value or "8080")
                except ValueError:
                    pass
                self._update_advanced_note()
            elif id_ == "in-host":
                self.host = value.strip() or "127.0.0.1"
                self._update_advanced_note()
            elif id_ == "in-api-key":
                self.api_key = value.strip()
            elif id_ == "in-tp":
                self.tp = value.strip()
            elif id_ == "in-extra":
                self.extra_args = value.strip()
            elif id_ == "in-kv-resident":
                self.kv_resident = value.strip()
            self._update_sidebar()

        def on_input_submitted(self, event: Input.Submitted) -> None:
            if event.input.id == "model-path":
                self._on_model_use_path()

        def on_select_changed(self, event: Select.Changed) -> None:
            id_ = event.select.id or ""
            if id_ == "sel-ctx":
                try:
                    self.ctx = int(event.value)
                except (TypeError, ValueError):
                    pass
            elif id_ == "sel-kv":
                self.kv_precision = str(event.value)
            elif id_ == "sel-reasoning":
                self.reasoning_effort = str(event.value)
            elif id_ == "sel-park":
                self.park_mode = str(event.value)
            elif id_ == "sel-ram-cache":
                try:
                    self.ram_cache_gib = round(float(event.value) * 2) / 2.0
                except (TypeError, ValueError):
                    pass
                try:
                    self.query_one("#ram-cache-readout", Static).update(f"{self.ram_cache_gib:.1f} GiB")
                except Exception:
                    pass
            elif id_ == "sel-drive":
                try:
                    idx = int(event.value)
                    drives = self.probe_data.get("drives") or []
                    if 0 <= idx < len(drives):
                        self.query_one("#in-ssd", Input).value = str(drives[idx].get("mount", ""))
                except (TypeError, ValueError):
                    pass
            self._refresh_from_selection()

        def on_checkbox_changed(self, event: Checkbox.Changed) -> None:
            id_ = event.checkbox.id or ""
            value = bool(event.value)
            if id_ == "chk-vision":
                self.use_vision = value
            elif id_ == "chk-drafter":
                self.use_drafter = value
            elif id_ == "chk-sparse":
                self.sparse_kv = value
            elif id_ == "chk-pack":
                self.pack_enabled = value
            elif id_ == "chk-host-embed":
                self.host_embed = True if value else False
            elif id_ == "chk-browser":
                self.auto_open_browser = value
            elif id_ == "chk-rebuild":
                self.rebuild = value
            elif id_ == "chk-self-test":
                self.self_test = value
            self._refresh_from_selection()

        def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
            option_id = getattr(event.option, "id", None)
            if option_id:
                self._select_model_path(Path(option_id))
            elif 0 <= event.option_index < len(self.models):
                self._select_model_path(Path(self.models[event.option_index]["path"]))

        def _on_model_use_path(self) -> None:
            raw = self.query_one("#model-path", Input).value
            path, err = scanner.validate_local_path(raw, must_exist=True)
            if path is None:
                self.notify(err or "Path not found", severity="error")
            else:
                self._select_model_path(path)

        # --------------------------------------------------------------------------------------------------------
        # Model selection / HF
        # --------------------------------------------------------------------------------------------------------

        def _select_model_path(self, path: Path) -> None:
            item = scanner.scan_model_path(path)
            if item is None:
                self.notify(f"Could not recognize a supported model at {path}", severity="error")
                return
            self.selected_model = item
            self.selected_path = str(path)
            self.selected_family = estimator.FAMILY_ALIASES.get(item.get("family", ""), item.get("family"))
            self.query_one("#model-path", Input).value = str(path)
            self.query_one("#model-info", Static).update(
                f"{item.get('name')}  family={item.get('family')}  quant={item.get('quant') or '?'}  "
                f"blocks={item.get('block_count') or '?'}  ctx={item.get('context_length') or '?'}\n"
                f"complete={item.get('complete')}  problems={'; '.join(item.get('problems') or []) or 'none'}\n"
                f"companions: {json.dumps(item.get('companions', {}), indent=2)}"
            )
            self._apply_companions(item)
            self._populate_family_dependent()
            self._update_sidebar()
            self._update_review()

        def _apply_companions(self, item: dict) -> None:
            comp = item.get("companions") or {}
            has_vision = bool(comp.get("vision"))
            has_drafter = bool(comp.get("drafter"))
            self.query_one("#chk-vision", Checkbox).value = has_vision and item.get("family") in ("qwen4exp", "gemma4")
            self.query_one("#chk-drafter", Checkbox).value = has_drafter and item.get("family") not in ("nemochonk",)
            self.use_vision = bool(self.query_one("#chk-vision", Checkbox).value)
            self.use_drafter = bool(self.query_one("#chk-drafter", Checkbox).value)
            self.query_one("#companion-info", Static).update(
                f"Drafter: {', '.join(comp.get('drafter') or []) or 'none detected'}\n"
                f"Vision: {', '.join(comp.get('vision') or []) or 'none detected'}\n"
                f"Engram/PLE: {', '.join(comp.get('engram_ple') or []) or 'none detected'}\n"
                f"Tokenizer: {', '.join(comp.get('tokenizer') or []) or 'none detected'}"
            )
            note = ""
            if item.get("family") == "nemochonk":
                note = ("NemoChonk: the checkpoint's ~1.75 GiB depth-3 MTP head is NOT wired yet and will be skipped automatically. "
                        "No vision, MTP or speculative decoding on Day 0.")
            elif has_drafter:
                note = ("Drafter auto-detected. DFlash2 packs are opt-in with the Qwen4/Flash-Next pack; "
                        "DSpark runs from its own files. To download a companion, use the HF repo on screen 2 "
                        "with an include pattern such as *dflash2* or *mmproj*; nothing is pulled automatically.")
            self.query_one("#companion-note", Static).update(note)

        def _hf_dry_run(self) -> None:
            repo = self.query_one("#hf-repo", Input).value.strip() or self.hf_repo
            if not repo:
                self.notify("Enter a Hugging Face repo id first.", severity="warning")
                return
            pattern = self.query_one("#hf-include", Input).value.strip()
            include = [p.strip() for p in pattern.split(",") if p.strip()] or None
            self.query_one("#hf-status", Static).update("Running hf download --dry-run ...")
            self.run_worker(lambda: self._hf_dry_worker(repo, include), thread=True, exclusive=False)

        def _hf_dry_worker(self, repo: str, include: list[str] | None) -> None:
            res = downloader.dry_run(repo, include=include, target=self.repo_root / "models")
            def show() -> None:
                self.query_one("#hf-status", Static).update(
                    res.get("message", "") + "\n" + (res.get("output", "")[:2000] if res.get("output") else "")
                )
                if res.get("gated"):
                    self.notify("Gated repo: request access, then enter a masked token.", severity="warning")
            try:
                self.call_from_thread(show)
            except Exception:
                pass

        def _hf_download_clicked(self) -> None:
            repo = self.query_one("#hf-repo", Input).value.strip() or self.hf_repo
            if not repo:
                self.notify("Enter a Hugging Face repo id first.", severity="warning")
                return
            pattern = self.query_one("#hf-include", Input).value.strip()
            include = [p.strip() for p in pattern.split(",") if p.strip()] or None
            self.hf_repo = repo
            self.query_one("#hf-status", Static).update("Downloading with hf download ...")
            token = self.query_one("#hf-token", Input).value.strip() or None
            self.run_worker(lambda: self._hf_download_worker(repo, include, token), thread=True, exclusive=False)

        def _hf_download_worker(self, repo: str, include: list[str] | None, token: str | None) -> None:
            res = downloader.download(repo, include=include, local_dir=self.repo_root / "models", token=token)
            def show() -> None:
                self.download_done = bool(res.get("ok"))
                self.query_one("#hf-status", Static).update(
                    res.get("message", "") + ("\nDownloaded under models/; use Scan / Use Path to select it." if res.get("ok") else "")
                )
                if res.get("ok"):
                    self.notify("Download complete. Rescanning local models.", severity="information")
                    self._rescan_local()
            try:
                self.call_from_thread(show)
            except Exception:
                pass

        def _rescan_local(self) -> None:
            self.models = scanner.scan_models(repo_root=self.repo_root)
            self._populate_models()
            self._populate_hardware()

        # --------------------------------------------------------------------------------------------------------
        # Advanced/review
        # --------------------------------------------------------------------------------------------------------

        def _update_advanced_note(self) -> None:
            parts = []
            parts.append(launcher.bind_security_warning(self.host, self.api_key or None))
            if not launcher.check_port_available(self.port, self.host if self.host not in ("0.0.0.0", "::") else "127.0.0.1"):
                parts.append(f"Port {self.port} is already in use; suggested free port: {launcher.suggest_free_port(self.port + 1)}.")
            else:
                parts.append(f"Port {self.port} is available on {self.host}.")
            gpus = self.probe_data.get("gpus") or []
            cuda_gpus = sum(1 for g in gpus if g.get("vendor") == "nvidia")
            tp_ok = (self.selected_family or "") == "qwen4exp" and cuda_gpus >= 2
            try:
                self.query_one("#in-tp", Input).display = tp_ok
            except Exception:
                pass
            if self.tp:
                if not tp_ok:
                    parts.append("--tp is only valid for Qwen4 / Flash-Next with two or more CUDA GPUs.")
                else:
                    parts.append(f"--tp {self.tp} will be passed.")
            parts.append(
                f"Conversation parking: {self.park_mode} (--park {self.park_mode})."
            )
            parts.append(
                f"NemoChonk reasoning_effort: {self.reasoning_effort} (per-request chat setting; low/high/max; "
                "[THINK] tokens count toward --n). Use 128-192 for short answers."
            )
            if self.host not in ("127.0.0.1", "localhost", "::1") and not self.api_key:
                parts.append("API key is empty: bind 0.0.0.0 only on a trusted network or add a key.")
            self.query_one("#advanced-note", Static).update("\n".join(p for p in parts if p))

        def _refresh_from_selection(self) -> None:
            self.query_one("#kv-summary", Static).update(self._kv_summary_text())
            self.query_one("#pack-banner", Static).update(self._pack_banner())
            self.query_one("#storage-note", Static).update(self._storage_note())
            self._update_advanced_note()
            self._update_sidebar()
            self._update_review()

        def _kv_summary_text(self) -> str:
            try:
                est = estimator.estimate_model(
                    self.selected_path or None,
                    family=self.selected_family,
                    ctx=self.ctx,
                    precision=self.kv_precision,
                    vram_gib=((self.probe_data.get("gpus") or [{}])[0]).get("vram_gib", 0) or 0,
                    free_vram_gib=((self.probe_data.get("gpus") or [{}])[0]).get("free_gib", 0) or 0,
                    ram_gib=(self.probe_data.get("ram") or {}).get("total_gib", 0) or 0,
                    available_ram_gib=(self.probe_data.get("ram") or {}).get("available_gib", 0) or 0,
                    host_embed=self.host_embed,
                    sparse_kv=self.sparse_kv,
                )
                exp = est.get("experts", {})
                return (
                    f"Context {est.get('ctx_used')} / max {est.get('max_context')}   KV precision: {est.get('precision')}\n"
                    f"KV {est.get('kv_gib'):.3f} GiB (+indexer/state {est.get('state_gib'):.2f} GiB state); "
                    f"KV resident override: {self.kv_resident or 'auto'}\n"
                    f"Experts in VRAM: {exp.get('vram_count')}/{exp.get('total_count')} ({exp.get('vram_pct'):.1f}%) = {exp.get('vram_gib'):.2f} GiB; "
                    f"fit: {est.get('fit_badge')}"
                )
            except Exception as exc:
                return f"KV selector: {self.kv_precision}, context {self.ctx}. Estimate unavailable: {exc}"

        def _storage_note(self) -> str:
            notes = []
            if self.ssd2 and self.ssd:
                same = probe.same_physical_disk(self.ssd, self.ssd2)
                notes.append("WARNING: the two SSD paths look like the same physical disk; mirroring will not add bandwidth." if same
                             else "Dual-SSD paths are on different physical disks (or the mapping is unknown).")
            if self.ssd:
                od = probe.odirect_warning_for_path(self.ssd)
                if od:
                    notes.append(od)
            if self.selected_family == "nemochonk":
                notes.append("NemoChonk: the 44.625 GiB bank is required; setup checks free space and runs nc_pack_bank when it is missing.")
            elif self.selected_family == "qwen4exp":
                notes.append("Qwen4 / Flash-Next: direct load by default; enable the pack checkbox only for SSD offload or DFlash2.")
            else:
                notes.append("This model needs no pack; the storage controls are ignored for it.")
            return "\n".join(notes)

        def _abs_path(self, value: str | os.PathLike[str]) -> str:
            p = Path(value)
            return str(p if p.is_absolute() else self.repo_root / p)

        def _engine_cfg(self) -> tuple[str, str, dict, list[str]]:
            fam = self.selected_family or "qwen4exp"
            title = estimator.FAMILY_TITLES.get(fam, fam)
            slug = {
                "qwen4exp": "flashnext" if int((self.selected_model or {}).get("block_count") or 40) >= 44 else "qwen4",
                "nemochonk": "nemochonk",
                "inkling2": "inkling2",
                "minicpm5_moe": "minicpm5",
                "gemma4": "gemma4",
            }.get(fam, fam)
            path = self.selected_path or "models/CHANGE-ME"
            cfg: dict = {}
            extra: list[str] = ["--park", self.park_mode]
            if fam == "qwen4exp":
                cfg.update({"native": path, "max-context": self.ctx, "kv": self.kv_precision, "gpu": "0"})
                if self.pack_enabled:
                    cfg["pack"] = self.ssd or "pack/qwen4"
                if self.kv_resident:
                    cfg["kv-resident"] = self.kv_resident
                if self.tp:
                    cfg["tp"] = self.tp
            elif fam == "nemochonk":
                bank = self._abs_path(self.ssd or "models/nc_experts.bank")
                cfg.update({"model": path, "ssd": bank})
                if self.host_embed is True:
                    cfg["host-embed"] = True
                elif self.host_embed is False:
                    cfg["no-host-embed"] = True
                cfg["ram-cache-gib"] = self.ram_cache_gib
                cfg["max-context"] = self.ctx
                if self.ssd2:
                    cfg["ssd2"] = self._abs_path(self.ssd2)
                    extra.extend(["--ssd2", cfg["ssd2"]])
                extra = ["--ssd", cfg["ssd"], *extra]
            elif fam == "inkling2":
                cfg.update({"model": path, "max-context": self.ctx, "kv": self.kv_precision, "gpu": "0"})
                cfg["sparse-kv"] = self.sparse_kv
                if self.sparse_kv:
                    cfg["sparse-topk"] = "16384"
            elif fam == "minicpm5_moe":
                cfg.update({"model": path, "max-context": self.ctx, "gpu": "0", "drafter": "auto" if self.use_drafter else "off"})
            elif fam == "gemma4":
                cfg.update({"model": path, "max-context": self.ctx, "kv": self.kv_precision, "gpu": "0", "reserve-mib": 1024})
            if self.use_vision and (self.selected_model or {}).get("companions", {}).get("vision"):
                cfg["mmproj"] = (self.selected_model or {})["companions"]["vision"][0]
                cfg["vision"] = True
            if self.use_drafter and (self.selected_model or {}).get("companions", {}).get("drafter"):
                drafter = (self.selected_model or {})["companions"]["drafter"][0]
                if str(drafter).lower().endswith(".pack"):
                    cfg["draft"] = drafter
                elif fam == "gemma4":
                    cfg["mtp"] = drafter
                elif fam in ("inkling2", "minicpm5_moe"):
                    cfg["drafter"] = "auto"
            if self.extra_args.strip():
                try:
                    extra.extend(shlex.split(self.extra_args))
                except ValueError as exc:
                    extra.extend(["--extra-args-error", str(exc)])
            return slug, title, cfg, extra

        def _update_review(self) -> None:
            if not hasattr(self, "query_one"):
                return
            try:
                self._update_review_widget()
            except Exception:
                pass

        def _update_review_widget(self) -> None:
            slug, title, cfg, extra = self._engine_cfg()
            gpu = (self.probe_data.get("gpus") or [{}])[0]
            preset, _arch = builder.preset_for_compute_cap(float(gpu.get("compute_cap", 0) or 0))
            bin_hint = f"build/{preset}"
            cmd = (
                f'python -m server --presets-file "server-{slug}.json" --preset "{slug}" '
                f'--bin-dir "{bin_hint}" ' + " ".join(extra) + f" --port {self.port}"
            )
            est = self._last_estimate or {}
            pack_req = est.get("pack_requirement", "unknown")
            disk_gib = float(est.get("disk_pack_gib", 0) or 0)
            disk_bytes = int(est.get("disk_pack_bytes", 0) or 0)
            lines = [f"Model: {title}", f"Selected path: {self.selected_path or '(not chosen yet)'}",
                     f"Context: {self.ctx}  KV: {self.kv_precision}  sparse: {self.sparse_kv}",
                     f"Pack enabled: {self.pack_enabled}  SSD: {self.ssd or '(none)'}  SSD2: {self.ssd2 or '(none)'}",
                     f"Disk/pack: {pack_req}; {disk_gib:.2f} GiB ({disk_bytes:,} B) of routed experts",
                     f"Port: {self.port}  bind: {self.host}  API key: {'set' if self.api_key else 'not set'}",
                     f"Conversation parking: {self.park_mode}; NemoChonk reasoning_effort: {self.reasoning_effort} "
                     "(client request option; [THINK] tokens count toward --n)",
                     f"Server preset engine block: {json.dumps(launcher.engine_cfg_to_preset(cfg), sort_keys=True)}",
                     f"Extra server args: {' '.join(extra) or '(none)'}",
                     f"Copyable command (from the repo root): {cmd}",
                     "Plan: [1] Dependencies -> [2] Download (only if requested) -> [3] Compile -> [4] Pack -> "
                     "[5] Mirror SSD2 -> [6] Generate Launcher -> [7] Health Check (optional)",
                     "Packaging rule: NemoChonk bank required; Qwen4/Flash-Next pack opt-in; Inkling/MiniCPM5/Gemma4 no pack."]
            self.query_one("#review-summary", Static).update("\n".join(lines))

        # --------------------------------------------------------------------------------------------------------
        # Actions / modal
        # --------------------------------------------------------------------------------------------------------

        def action_prev_step(self) -> None:
            self._set_step(self.step - 1)

        def action_next_step(self) -> None:
            self._set_step(self.step + 1)

        def action_disk_manager(self) -> None:
            self.push_screen(DiskManagerScreen())

        def action_help(self) -> None:
            self.push_screen(HelpScreen())

        def action_diagnostics(self) -> None:
            target = self.repo_root / "setup-diagnostics.log"
            try:
                errors.export_diagnostics(target, probe=self.probe_data, toolchain=self.tc,
                                          log_text="\n".join(self._log_lines), extra={"models": self.models})
                self.notify(f"Saved redacted diagnostics: {target}", severity="information")
            except Exception as exc:
                self.notify(f"Could not save diagnostics: {exc}", severity="error")

        def action_quit(self) -> None:
            self.exit()

        # --------------------------------------------------------------------------------------------------------
        # Background execution
        # --------------------------------------------------------------------------------------------------------

        def _start_execute(self) -> None:
            if self._busy:
                self.notify("A plan is already running.", severity="warning")
                return
            self._cancel.clear()
            self._step_status = {n: "pending" for n in range(1, 8)}
            self._update_checklist()
            self._busy = True
            self.run_worker(self._execute_plan, thread=True, exclusive=True)

        def _check_cancel(self) -> bool:
            if self._cancel.is_set():
                self._log_threadsafe("Cancelled by user; safe stop at the next step boundary.")
                return True
            return False

        def _execute_plan(self) -> None:
            try:
                self._execute_steps()
            except Exception as exc:
                hint = errors.translate_error(str(exc))
                self._log_threadsafe(f"ERROR: {exc}")
                if hint:
                    self._log_threadsafe("FIX: " + hint)
                self.notify(f"Setup stopped: {exc}", severity="error")
            finally:
                self._busy = False

        def _execute_steps(self) -> None:
            gpu = (self.probe_data.get("gpus") or [{}])[0]
            gpus = self.probe_data.get("gpus") or []
            vram = float(gpu.get("vram_gib", 0) or 0)
            free_vram = float(gpu.get("free_gib", 0) or 0)
            ram = self.probe_data.get("ram", {})
            slug, title, cfg, extra = self._engine_cfg()
            fam = self.selected_family or "qwen4exp"
            # [1] Dependencies
            if self._check_cancel():
                return
            self._set_status_threadsafe(1, "running")
            missing = toolchain.missing_items(self.tc)
            if missing:
                for item in missing:
                    self._log_threadsafe(
                        f"Dependency missing: {item['item']} (~{item['size_mib']} MiB); confirm-first command: {item['install']}"
                    )
                self._log_threadsafe("Continuing; the compile step will report if this dependency is needed.")
            else:
                self._log_threadsafe("Dependencies present (git/cmake/ninja/compiler/CUDA or HIP).")
            self._set_status_threadsafe(1, "done")

            # [2] Download
            if self._check_cancel():
                return
            self._set_status_threadsafe(2, "running")
            if self.hf_repo and not self.selected_path:
                self._log_threadsafe(f"Downloading {self.hf_repo} ...")
                res = downloader.download(self.hf_repo, include=None, local_dir=self.repo_root / "models",
                                          token=self.hf_token or None)
                self._log_threadsafe(res.get("message", ""))
            else:
                self._log_threadsafe("Download skipped (local model path selected).")
            self._set_status_threadsafe(2, "done")

            # [3] Compile
            if self._check_cancel():
                return
            self._set_status_threadsafe(3, "running")
            cuda_cc = float(gpu.get("compute_cap", 0) or 0)
            preset, cuda_arch = builder.preset_for_compute_cap(cuda_cc)
            build_dir = builder.build_dir_for(self.repo_root, preset)
            targets = ["slender", "nc_pack_bank"] if fam == "nemochonk" else ["slender"]
            if self.rebuild and not self.no_build:
                self._log_threadsafe(f"Building {preset} into {build_dir} (targets: {', '.join(targets)}) ...")
                res = builder.build_and_record(
                    preset, self.repo_root, build_dir=build_dir, targets=targets, cuda_arch=cuda_arch,
                    toolchain=f"{self.tc.get('compiler', {}).get('vcvars64') or 'g++'} / CUDA {self.tc.get('cuda', {}).get('version')}",
                    ggml_dir=self.tc.get("ggml_dir"), vcvars=self.tc.get("compiler", {}).get("vcvars64"),
                )
                self._log_threadsafe(res.get("stdout", "")[-4000:])
                if not res.get("ok"):
                    self._log_threadsafe("Build failed. " + (res.get("hint") or ""))
                    self._set_status_threadsafe(3, "failed")
                    return
            else:
                self._log_threadsafe("Build skipped by request.")
            self._set_status_threadsafe(3, "done")

            # [4] Pack
            if self._check_cancel():
                return
            self._set_status_threadsafe(4, "running")
            if fam == "nemochonk":
                bank = cfg.get("ssd") or (self.repo_root / "models" / "nc_experts.bank")
                self._log_threadsafe(f"Checking/packing NemoChonk bank: {bank}")
                res = storage.run_nc_pack_bank(self.selected_path, bank,
                                               binary=builder.target_path(build_dir, "nc_pack_bank"))
                self._log_threadsafe(res.get("message", ""))
                if not res.get("ok"):
                    self._set_status_threadsafe(4, "failed")
                    return
            elif fam == "qwen4exp" and self.pack_enabled:
                pack = self.ssd or str(self.repo_root / "pack" / slug)
                self._log_threadsafe(f"Packing Qwen4/Flash-Next experts (opt-in): {pack}")
                res = storage.run_iq_pack(self.selected_path, pack)
                self._log_threadsafe(res.get("message", ""))
                if not res.get("ok"):
                    self._set_status_threadsafe(4, "failed")
                    return
            else:
                self._log_threadsafe("Pack skipped (not required or not opted in).")
            self._set_status_threadsafe(4, "done")

            # [5] Mirror SSD2
            if self._check_cancel():
                return
            self._set_status_threadsafe(5, "running")
            if fam == "nemochonk" and self.ssd2:
                bank = cfg.get("ssd")
                res = storage.mirror_file_with_guard(bank, self.ssd2, ssd_path=bank)
                self._log_threadsafe(res.get("message", res.get("warning", "")) or "Mirror complete.")
                if res.get("warning"):
                    self._log_threadsafe(res["warning"])
            elif fam == "qwen4exp" and self.ssd2:
                pack = self.ssd or str(self.repo_root / "pack" / slug)
                try:
                    res = storage.mirror_pack_to_ssd2(pack, self.ssd or pack, self.ssd2, model_path=self.selected_path)
                    self._log_threadsafe("SSD2 mirror complete.")
                    if res.get("warning"):
                        self._log_threadsafe(res["warning"])
                except Exception as exc:
                    self._log_threadsafe(f"SSD2 mirror skipped: {exc}")
            else:
                self._log_threadsafe("SSD2 mirror skipped (no second SSD selected for this family).")
            self._set_status_threadsafe(5, "done")

            # [6] Generate launcher
            if self._check_cancel():
                return
            self._set_status_threadsafe(6, "running")
            bin_rel = f"build/{preset}"
            out = launcher.write_launcher(
                slug, title, fam, cfg,
                repo_root=self.repo_root,
                out_dir=self.repo_root,
                bin_dir=build_dir,
                port=self.port,
                extra_args=extra,
                preset_name=slug,
                open_browser=self.auto_open_browser,
            )
            self._log_threadsafe("Wrote " + ", ".join(str(p) for p in out["files"]))
            self._set_status_threadsafe(6, "done")

            # [7] Health self-test
            if self._check_cancel():
                return
            self._set_status_threadsafe(7, "running")
            if self.self_test:
                cmd = launcher.server_command(
                    preset_file=out["preset"],
                    preset_id=slug,
                    bin_dir=build_dir,
                    port=self.port,
                    extra_args=extra,
                    python=sys.executable,
                )
                self._log_threadsafe("Starting the server for /health and /v1/models ...")
                res = launcher.self_test_server(cmd, port=self.port, timeout=180.0, send_one_token=False,
                                                cwd=self.repo_root)
                self._log_threadsafe(res.get("message", ""))
                self._log_threadsafe("Self-test: " + ("PASS" if res.get("ok") else "FAIL"))
                self._set_status_threadsafe(7, "done" if res.get("ok") else "failed")
            else:
                self._log_threadsafe("Health self-test skipped (optional).")
                self._set_status_threadsafe(7, "skipped")
            self._log_threadsafe("Setup plan finished.")
            try:
                self.call_from_thread(self.notify, "Setup plan finished. See the review log.", severity="information")
            except Exception:
                pass


else:
    class SetupTui:  # type: ignore
        """Placeholder when Textual is not installed."""


def run(*, repo_root: str | os.PathLike[str] | None = None, args=None) -> int:
    """Run the TUI.

    Returns 2 when Textual is unavailable, or 3 when the terminal is too small or
    lacks a VT100-capable console; the caller then falls back to ``--plain``.
    """
    if not TEXTUAL_AVAILABLE:
        return 2
    if os.environ.get("TERM", "").lower() == "dumb":
        return 3
    if os.name == "nt" and not any(os.environ.get(key) for key in ("WT_SESSION", "TERM", "ANSICON", "ConEmuANSI")):
        return 3
    try:
        size = shutil.get_terminal_size(fallback=(0, 0))
        if size.columns and size.lines and (size.columns < 80 or size.lines < 24):
            return 3
    except OSError:
        pass
    app = SetupTui(repo_root=repo_root, args=args)
    app.run()
    return 0


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="SlenderEngine Textual setup wizard")
    ap.add_argument("--check", action="store_true", help="print the hardware/model check without the TUI")
    ap.add_argument("--no-install", action="store_true", help="never offer to install tools")
    ns = ap.parse_args(argv)
    if ns.check:
        # Import lazily so this module can still be imported without textual for --check.
        from setup_core import builder as _builder, probe as _probe, scanner as _scanner, toolchain as _toolchain, estimator as _estimator

        root = TOOLS_DIR.parent
        pr = _probe.collect_probe(root)
        tc = _toolchain.detect_toolchain(root)
        models = _scanner.scan_models(repo_root=root)
        print(f"GPU: {_probe.primary_gpu(pr.get('gpus')) or {'name': 'none detected'}}")
        print(f"RAM: {pr.get('ram', {}).get('total_gib', 0):.1f} GiB total / {pr.get('ram', {}).get('available_gib', 0):.1f} GiB available")
        print(f"Toolchain: cmake={tc.get('cmake', {}).get('path')}, ninja={tc.get('ninja', {}).get('path')}, CUDA={tc.get('cuda', {}).get('version') or 'not found'}")
        print(f"Models found: {len(models)}")
        return 0
    return run(repo_root=TOOLS_DIR.parent, args=ns)


if __name__ == "__main__":
    raise SystemExit(main())
