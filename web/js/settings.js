// web/js/settings.js - Split Settings & Params Slide-Over Drawer:
// Tab 1: Sampling & Prompt (Live - applies immediately, zero restart)
// Tab 2: Engine & Hardware (Restart required, with Sticky Dirty Bar)
// Tab 3: Interface & Data (4 themes, fonts, corners, typing, thinking auto-collapse, KaTeX, API key, export/import)
import { loadEngine, getApiKey, setApiKey } from "./api.js";
import { $, esc, fmt, fmtBytes, toast } from "./utils.js";

const ENGINE_KEYS = [
  "model",
  "pack",
  "ple",
  "ple_io",
  "mmproj",
  "no_mmproj",
  "mtp",
  "draft",
  "draft_vocab",
  "draft_fallback",
  "spec",
  "spec_min_p",
  "lora",
  "max_context",
  "kv",
  "kv_resident",
  "inkling_kv",
  "batch",
  "batch_mtp",
  "resident_experts",
  "resident_budget_gib",
  "ram_keep_gib",
  "vram_reserve_mib",
  "prefill",
  "expert_cache",
  "expert_profile",
  "gpu",
  "prefill_gpu",
  "peer_prefill_rows",
  "tp",
  "tp_weights",
  "park",
  "park_dir",
  "park_max_gb",
  "park_min_tokens",
  "park_save_stride",
  "conversation_cache_mib",
  "conversation_cache_slots",
  "conversation_cache_min_free_mib",
  "prompt_cache",
  "ram_cache_gib",
  "vram_budget",
  "host_cap",
  "reserve_mib",
  "drafter",
  "ssd",
  "ssd2",
  "ssd_stripe",
  "host_embed",
  "vram_slots",
  "extra_args",
];

function normStr(v) {
  return v == null ? "" : String(v).trim();
}
function normNum(v, fallback = "") {
  if (v === "" || v == null || typeof v === "boolean") return fallback;
  const n = Number(v);
  return Number.isFinite(n) ? n : fallback;
}
function normBool(v) {
  return !!v;
}
function normTp(v) {
  if (typeof v === "string" && v.trim().toLowerCase() === "auto") return "auto";
  if (v === "" || v == null || typeof v === "boolean") return 1;
  const n = Number(v);
  return Number.isFinite(n) && n >= 1 ? Math.trunc(n) : 1;
}
function normLora(v) {
  if (Array.isArray(v)) {
    return v.map((x) => normStr(x)).filter(Boolean).join(", ");
  }
  return normStr(v);
}
function parseLoraPayload(v) {
  const items = String(v || "")
    .split(/[,\n]+/)
    .map((s) => s.trim())
    .filter(Boolean);
  if (items.length === 0) return null;
  if (items.length === 1) return items[0];
  return items;
}
function normDraftFallback(v) {
  if (typeof v === "boolean") return v ? "mtp" : "none";
  return normStr(v);
}
// Numeric budget or the literal "auto" (empty string = unset).
function normBudget(v) {
  if (v === "" || v == null || typeof v === "boolean") return "";
  const s = String(v).trim();
  if (s.toLowerCase() === "auto") return "auto";
  const n = Number(s);
  return Number.isFinite(n) ? n : "";
}
// Tri-state host-embedding switch: true (--host-embed), false (--no-host-embed), null (auto/unset).
function normHostEmbed(v) {
  if (v === true || v === false) return v;
  return null;
}

function normalizeEngineConfig(raw = {}) {
  return {
    model: normStr(raw.model),
    pack: normStr(raw.pack),
    ple: normStr(raw.ple),
    ple_io: normStr(raw.ple_io),
    mmproj: normStr(raw.mmproj),
    no_mmproj: normBool(raw.no_mmproj),
    mtp: normStr(raw.mtp),
    draft: normStr(raw.draft),
    draft_vocab: normStr(raw.draft_vocab),
    draft_fallback: normDraftFallback(raw.draft_fallback),
    spec: normNum(raw.spec, 0),
    spec_min_p: normNum(raw.spec_min_p, ""),
    lora: normLora(raw.lora),
    max_context: normNum(raw.max_context, ""),
    kv: normStr(raw.kv),
    kv_resident: normNum(raw.kv_resident, ""),
    inkling_kv: normStr(raw.inkling_kv),
    batch: normNum(raw.batch, 1),
    batch_mtp: normBool(raw.batch_mtp),
    resident_experts: normBool(raw.resident_experts),
    resident_budget_gib: normNum(raw.resident_budget_gib, ""),
    ram_keep_gib: normNum(raw.ram_keep_gib, ""),
    vram_reserve_mib: normNum(raw.vram_reserve_mib, ""),
    prefill: normStr(raw.prefill),
    expert_cache: normStr(raw.expert_cache),
    expert_profile: normStr(raw.expert_profile),
    gpu: normStr(raw.gpu),
    prefill_gpu: normNum(raw.prefill_gpu, ""),
    peer_prefill_rows: normNum(raw.peer_prefill_rows, ""),
    tp: normTp(raw.tp),
    tp_weights: normStr(raw.tp_weights),
    park: ["ram", "ssd", "both", "off"].includes(normStr(raw.park).toLowerCase()) ? normStr(raw.park).toLowerCase() : "ram",
    park_dir: normStr(raw.park_dir),
    park_max_gb: normNum(raw.park_max_gb, 20),
    park_min_tokens: normNum(raw.park_min_tokens, 2048),
    park_save_stride: normNum(raw.park_save_stride, 16384),
    conversation_cache_mib: normNum(raw.conversation_cache_mib, ""),
    conversation_cache_slots: normNum(raw.conversation_cache_slots, ""),
    conversation_cache_min_free_mib: normNum(raw.conversation_cache_min_free_mib, ""),
    prompt_cache: normNum(raw.prompt_cache, ""),
    ram_cache_gib: normNum(raw.ram_cache_gib, ""),
    vram_budget: normBudget(raw.vram_budget),
    host_cap: normBudget(raw.host_cap),
    reserve_mib: normNum(raw.reserve_mib, ""),
    drafter: normStr(raw.drafter),
    ssd: normStr(raw.ssd),
    ssd2: normStr(raw.ssd2),
    ssd_stripe: normStr(raw.ssd_stripe),
    host_embed: normHostEmbed(raw.host_embed),
    vram_slots: normNum(raw.vram_slots, ""),
    extra_args: Array.isArray(raw.extra_args) ? raw.extra_args.join(" ") : normStr(raw.extra_args),
  };
}

export function createSettingsDrawer({
  settings,
  saveSettings,
  getStatus,
  getEffortOptions,
  getChatsCount,
  onEffortChanged,
  onAppearanceChanged,
  onMathChanged,
  onCtxChanged,
  onApiKeyChanged,
  onSaveIntoPreset,
  onEngineApplied,
  onExportChats,
  onImportChatsClick,
  onWipeChats,
} = {}) {
  const drawer = $("settings-drawer");
  const backdrop = $("drawer-backdrop");
  let activeTab = "sampling";
  let serverEngineBaseline = normalizeEngineConfig({});
  let engineDraft = normalizeEngineConfig({});
  let engineDirty = false;
  let applyingEngine = false;
  let lastEffortSig = "";
  let lastFactsHtml = "";

  function setValIfIdle(id, val) {
    const el = $(id);
    if (!el || document.activeElement === el) return;
    const str = val == null ? "" : String(val);
    if (el.value !== str) el.value = str;
  }

  function setSwitch(id, on) {
    const el = $(id);
    if (el) el.setAttribute("aria-checked", String(!!on));
  }

  function ensureChoiceOption(id, value) {
    const root = $(id);
    if (!root) return;
    const val = value == null ? "" : String(value);
    for (const dyn of [...root.querySelectorAll('[data-dynamic="1"]')]) {
      if (dyn.dataset.v !== val) dyn.remove();
    }
    if (val && ![...root.querySelectorAll("[data-v]")].some((b) => b.dataset.v === val)) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.setAttribute("role", "radio");
      btn.dataset.v = val;
      btn.dataset.dynamic = "1";
      btn.textContent = val;
      root.append(btn);
    }
  }

  function markChoice(id, value) {
    const root = $(id);
    if (!root) return;
    const val = value == null ? "" : String(value);
    for (const b of root.querySelectorAll("[data-v]")) {
      b.setAttribute("aria-checked", String(b.dataset.v === val));
    }
  }

  // ---------------------------------------------------------------- Tab 1: Sampling & Prompt (Live)
  function renderEffortControls(force = false) {
    // Effort segmented pills synced dynamically from status.reasoning_efforts
    const effBox = $("s-effort-seg");
    if (!effBox) return;
    const opts = getEffortOptions();
    const sig = JSON.stringify([settings.effort, opts]);
    if (!force && sig === lastEffortSig) return;
    lastEffortSig = sig;
    effBox.innerHTML = opts
      .map(
        (o) =>
          `<button type="button" role="radio" data-v="${esc(o.v)}" aria-checked="${String(
            o.v === settings.effort
          )}" title="${esc(o.note || o.label)}">${esc(o.label)}</button>`
      )
      .join("");
    for (const b of effBox.querySelectorAll("[data-v]")) {
      b.onclick = () => {
        settings.effort = b.dataset.v;
        saveSettings();
        renderEffortControls(true);
        onEffortChanged();
      };
    }
  }

  function renderSamplingTab() {
    renderEffortControls(true);

    setValIfIdle("s-system", settings.system || "");
    setSwitch("s-card", settings.card);
    $("sampling-fields").classList.toggle("is-off", !!settings.card);

    setValIfIdle("s-temp", settings.temperature);
    updateTempLabel();

    setValIfIdle("s-topp", settings.top_p);
    $("o-topp").textContent = fmt(settings.top_p, 2);

    setValIfIdle("s-topk", settings.top_k);
    $("o-topk").textContent = fmt(settings.top_k, 0);

    setValIfIdle("s-minp", settings.min_p);
    $("o-minp").textContent = fmt(settings.min_p, 2);

    setValIfIdle("s-rep", settings.repeat_penalty);
    $("o-rep").textContent = fmt(settings.repeat_penalty, 2);

    setValIfIdle("s-pres", settings.presence_penalty);
    $("o-pres").textContent = fmt(settings.presence_penalty, 2);

    setValIfIdle("s-freq", settings.frequency_penalty);
    $("o-freq").textContent = fmt(settings.frequency_penalty, 2);

    setValIfIdle("s-max", settings.max ?? "");
    setValIfIdle("s-seed", settings.seed ?? "");
    setValIfIdle("s-stop", settings.stop || "");
  }

  function updateTempLabel() {
    const v = Number(settings.temperature);
    $("o-temp").textContent = fmt(v, 2);
    const badge = $("temp-greedy-badge");
    if (badge) badge.hidden = !(v === 0);
  }

  // ---------------------------------------------------------------- Tab 2: Engine & Hardware (Restart required)
  function syncEngineFromStatus(st, force = false) {
    const rawCfg = { ...(st.launch_config || {}) };
    // Populate --park* defaults from live status.park (fallback to launch_config, then defaults)
    const pk = st.park && typeof st.park === "object" ? st.park : null;
    if (pk) {
      if (pk.mode != null && String(pk.mode).trim() !== "") rawCfg.park = pk.mode;
      if (pk.dir != null && String(pk.dir).trim() !== "") rawCfg.park_dir = pk.dir;
      if (pk.max_bytes != null && Number.isFinite(Number(pk.max_bytes)) && (pk.ssd_enabled || Number(pk.max_bytes) > 0)) {
        rawCfg.park_max_gb = Math.round((Number(pk.max_bytes) / 1073741824) * 100) / 100;
      }
      if (pk.min_tokens != null && Number.isFinite(Number(pk.min_tokens))) {
        rawCfg.park_min_tokens = Number(pk.min_tokens);
      }
      if (pk.save_stride != null && Number.isFinite(Number(pk.save_stride))) {
        rawCfg.park_save_stride = Number(pk.save_stride);
      }
    }
    const nextBase = normalizeEngineConfig(rawCfg);
    const baselineChanged = ENGINE_KEYS.some((k) => nextBase[k] !== serverEngineBaseline[k]);
    serverEngineBaseline = nextBase;
    if (force || (!engineDirty && baselineChanged)) {
      engineDraft = { ...serverEngineBaseline };
      engineDirty = false;
      if (drawer.classList.contains("is-open") && activeTab === "engine") fillEngineForm();
    }
    updateDirtyBar();
  }

  function fillEngineForm() {
    const e = engineDraft;
    setValIfIdle("e-model", e.model);
    setValIfIdle("e-pack", e.pack);
    setValIfIdle("e-ple", e.ple);
    setValIfIdle("e-ple-io", e.ple_io);
    setValIfIdle("e-mmproj", e.mmproj);
    setSwitch("e-no-mmproj", e.no_mmproj);
    $("e-mmproj").disabled = !!e.no_mmproj;
    setValIfIdle("e-mtp", e.mtp);
    setValIfIdle("e-draft", e.draft);
    setValIfIdle("e-draft-vocab", e.draft_vocab);
    setValIfIdle("e-draft-fallback", e.draft_fallback);
    setValIfIdle("e-spec", e.spec);
    $("o-spec").textContent = e.spec > 0 ? String(e.spec) : "Auto";
    setValIfIdle("e-spec-min-p", e.spec_min_p);
    setValIfIdle("e-lora", e.lora);
    setValIfIdle("e-ctx", e.max_context);
    markChoice("e-ctx-presets", e.max_context);
    ensureChoiceOption("e-kv", e.kv);
    markChoice("e-kv", e.kv);
    setValIfIdle("e-kv-resident", e.kv_resident);
    setValIfIdle("e-inkling-kv", e.inkling_kv);
    setValIfIdle("e-batch", e.batch);
    $("o-batch").textContent = String(e.batch);
    setSwitch("e-batch-mtp", e.batch_mtp);
    setSwitch("e-res-exp", e.resident_experts);
    setValIfIdle("e-res-budget-gib", e.resident_budget_gib);
    setValIfIdle("e-ram-keep-gib", e.ram_keep_gib);
    setValIfIdle("e-vram-reserve-mib", e.vram_reserve_mib);
    setValIfIdle("e-prefill", e.prefill);
    setValIfIdle("e-exp-cache", e.expert_cache);
    setValIfIdle("e-expert-profile", e.expert_profile);
    setValIfIdle("e-gpu", e.gpu);
    setValIfIdle("e-prefill-gpu", e.prefill_gpu);
    setValIfIdle("e-peer-prefill-rows", e.peer_prefill_rows);
    markChoice("e-tp", e.tp);
    setValIfIdle("e-tp-weights", e.tp_weights);
    markChoice("e-park", e.park);
    setValIfIdle("e-park-dir", e.park_dir);
    setValIfIdle("e-park-max-gb", e.park_max_gb);
    setValIfIdle("e-park-min-tokens", e.park_min_tokens);
    setValIfIdle("e-park-save-stride", e.park_save_stride);
    setValIfIdle("e-conv-cache-mib", e.conversation_cache_mib);
    setValIfIdle("e-conv-cache-slots", e.conversation_cache_slots);
    setValIfIdle("e-conv-cache-min-free-mib", e.conversation_cache_min_free_mib);
    setValIfIdle("e-prompt-cache", e.prompt_cache);
    setValIfIdle("e-extra", e.extra_args);
    updateDirtyBar();
  }

  function readEngineForm() {
    engineDraft = normalizeEngineConfig({
      model: $("e-model").value,
      pack: $("e-pack").value,
      ple: $("e-ple").value,
      ple_io: $("e-ple-io").value,
      mmproj: $("e-mmproj").value,
      no_mmproj: $("e-no-mmproj").getAttribute("aria-checked") === "true",
      mtp: $("e-mtp").value,
      draft: $("e-draft").value,
      draft_vocab: $("e-draft-vocab").value,
      draft_fallback: $("e-draft-fallback").value,
      spec: $("e-spec").value,
      spec_min_p: $("e-spec-min-p").value,
      lora: $("e-lora").value,
      max_context: $("e-ctx").value,
      kv: engineDraft.kv,
      kv_resident: $("e-kv-resident").value,
      inkling_kv: $("e-inkling-kv").value,
      batch: $("e-batch").value,
      batch_mtp: $("e-batch-mtp").getAttribute("aria-checked") === "true",
      resident_experts: $("e-res-exp").getAttribute("aria-checked") === "true",
      resident_budget_gib: $("e-res-budget-gib").value,
      ram_keep_gib: $("e-ram-keep-gib").value,
      vram_reserve_mib: $("e-vram-reserve-mib").value,
      prefill: $("e-prefill").value,
      expert_cache: $("e-exp-cache").value,
      expert_profile: $("e-expert-profile").value,
      gpu: $("e-gpu").value,
      prefill_gpu: $("e-prefill-gpu").value,
      peer_prefill_rows: $("e-peer-prefill-rows").value,
      tp: engineDraft.tp,
      tp_weights: $("e-tp-weights").value,
      park: engineDraft.park,
      park_dir: $("e-park-dir").value,
      park_max_gb: $("e-park-max-gb").value,
      park_min_tokens: $("e-park-min-tokens").value,
      park_save_stride: $("e-park-save-stride").value,
      conversation_cache_mib: $("e-conv-cache-mib").value,
      conversation_cache_slots: $("e-conv-cache-slots").value,
      conversation_cache_min_free_mib: $("e-conv-cache-min-free-mib").value,
      prompt_cache: $("e-prompt-cache").value,
      // No dedicated form fields yet: carry the happy-path values through so a preset keeps them when another
      // setting is applied from the UI (they are settable via CLI / setup presets).
      ram_cache_gib: engineDraft.ram_cache_gib,
      vram_budget: engineDraft.vram_budget,
      host_cap: engineDraft.host_cap,
      reserve_mib: engineDraft.reserve_mib,
      drafter: engineDraft.drafter,
      ssd: engineDraft.ssd,
      ssd2: engineDraft.ssd2,
      ssd_stripe: engineDraft.ssd_stripe,
      host_embed: engineDraft.host_embed,
      vram_slots: engineDraft.vram_slots,
      extra_args: $("e-extra").value,
    });
    computeDirty();
  }

  function computeDirty() {
    engineDirty = ENGINE_KEYS.some((k) => engineDraft[k] !== serverEngineBaseline[k]);
    updateDirtyBar();
  }

  function updateDirtyBar() {
    const bar = $("engine-dirty-bar");
    if (!bar) return;
    bar.hidden = !(engineDirty && activeTab === "engine");
    const applyBtn = $("engine-apply-btn");
    if (applyBtn) applyBtn.disabled = applyingEngine;
    const dot = $("tab-engine-dot");
    if (dot) dot.hidden = !engineDirty;
  }

  async function applyEngineChanges() {
    if (applyingEngine) return;
    applyingEngine = true;
    updateDirtyBar();
    const specVal = Number(engineDraft.spec);
    const payload = {
      model: engineDraft.model,
      pack: engineDraft.pack || null,
      ple: engineDraft.ple || null,
      ple_io: engineDraft.ple_io || null,
      mmproj: engineDraft.no_mmproj ? null : engineDraft.mmproj || null,
      no_mmproj: !!engineDraft.no_mmproj,
      mtp: engineDraft.mtp || null,
      draft: engineDraft.draft || null,
      draft_vocab: engineDraft.draft_vocab || null,
      draft_fallback: engineDraft.draft_fallback || null,
      spec: specVal > 0 ? Math.trunc(specVal) : null,
      spec_min_p: engineDraft.spec_min_p === "" ? null : Number(engineDraft.spec_min_p),
      lora: parseLoraPayload(engineDraft.lora),
      max_context: engineDraft.max_context === "" ? null : Number(engineDraft.max_context),
      kv: engineDraft.kv || null,
      kv_resident: engineDraft.kv_resident === "" ? null : Math.max(0, Math.trunc(Number(engineDraft.kv_resident))),
      inkling_kv: engineDraft.inkling_kv || null,
      batch: Number(engineDraft.batch) || 1,
      batch_mtp: !!engineDraft.batch_mtp,
      resident_experts: !!engineDraft.resident_experts,
      resident_budget_gib: engineDraft.resident_budget_gib === "" ? null : Number(engineDraft.resident_budget_gib),
      ram_keep_gib: engineDraft.ram_keep_gib === "" ? null : Number(engineDraft.ram_keep_gib),
      vram_reserve_mib: engineDraft.vram_reserve_mib === "" ? null : Math.max(0, Math.trunc(Number(engineDraft.vram_reserve_mib))),
      prefill: engineDraft.prefill || null,
      expert_cache:
        engineDraft.expert_cache === ""
          ? null
          : /^\d+$/.test(engineDraft.expert_cache)
          ? Number(engineDraft.expert_cache)
          : engineDraft.expert_cache,
      expert_profile: engineDraft.expert_profile || null,
      gpu: engineDraft.gpu || null,
      prefill_gpu: engineDraft.prefill_gpu === "" ? null : Math.max(0, Math.trunc(Number(engineDraft.prefill_gpu))),
      peer_prefill_rows: engineDraft.peer_prefill_rows === "" ? null : Math.trunc(Number(engineDraft.peer_prefill_rows)),
      tp: normTp(engineDraft.tp),
      tp_weights: engineDraft.tp_weights || null,
      park: engineDraft.park || "ram",
      park_dir: engineDraft.park_dir || null,
      park_max_gb: engineDraft.park_max_gb === "" ? null : Number(engineDraft.park_max_gb),
      park_min_tokens: engineDraft.park_min_tokens === "" ? null : Math.max(1, Math.trunc(Number(engineDraft.park_min_tokens))),
      park_save_stride: engineDraft.park_save_stride === "" ? null : Math.max(0, Math.trunc(Number(engineDraft.park_save_stride))),
      conversation_cache_mib: engineDraft.conversation_cache_mib === "" ? null : Math.max(0, Math.trunc(Number(engineDraft.conversation_cache_mib))),
      conversation_cache_slots: engineDraft.conversation_cache_slots === "" ? null : Math.max(0, Math.trunc(Number(engineDraft.conversation_cache_slots))),
      conversation_cache_min_free_mib: engineDraft.conversation_cache_min_free_mib === "" ? null : Math.max(0, Math.trunc(Number(engineDraft.conversation_cache_min_free_mib))),
      prompt_cache: engineDraft.prompt_cache === "" ? null : Math.max(0, Math.trunc(Number(engineDraft.prompt_cache))),
      ram_cache_gib: engineDraft.ram_cache_gib === "" ? null : Math.max(0, Number(engineDraft.ram_cache_gib)),
      vram_budget: engineDraft.vram_budget === "" ? null : engineDraft.vram_budget,
      host_cap: engineDraft.host_cap === "" ? null : engineDraft.host_cap,
      reserve_mib: engineDraft.reserve_mib === "" ? null : Math.max(0, Math.trunc(Number(engineDraft.reserve_mib))),
      drafter: engineDraft.drafter || null,
      ssd: engineDraft.ssd || null,
      ssd2: engineDraft.ssd2 || null,
      ssd_stripe: engineDraft.ssd_stripe || null,
      host_embed: engineDraft.host_embed === null ? null : !!engineDraft.host_embed,
      vram_slots: engineDraft.vram_slots === "" ? null : Math.max(1, Math.trunc(Number(engineDraft.vram_slots))),
      extra_args: engineDraft.extra_args || "",
    };
    toast("Loading model…", "Applying engine settings & restarting engine…");
    onEngineApplied();
    try {
      await loadEngine(payload);
      serverEngineBaseline = { ...engineDraft };
      engineDirty = false;
      onEngineApplied();
    } catch (err) {
      toast("Engine apply failed", err.message || String(err), { kind: "error", ms: 7000 });
      onEngineApplied();
    } finally {
      applyingEngine = false;
      updateDirtyBar();
    }
  }

  // ---------------------------------------------------------------- Tab 3: Interface & Data
  function renderServerFacts() {
    const factsEl = $("facts");
    if (!factsEl) return;
    const st = getStatus();
    const ctxMax = (st.context && st.context.max) || st.max_context || 0;
    const ctxNative = (st.context && st.context.native) || 0;
    const ctxText = ctxMax
      ? ctxNative && ctxNative !== ctxMax
        ? `${fmt(ctxMax)} tokens (native ${fmt(ctxNative)})`
        : `${fmt(ctxMax)} tokens`
      : "–";
    const vis =
      st.vision && typeof st.vision === "object"
        ? st.vision
        : {
            enabled: !!(st.images || (st.capabilities && st.capabilities.vision)),
            available: !!(st.images || (st.capabilities && st.capabilities.vision)),
            inproc: !!st.vision_inproc,
            error: null,
          };
    const visionText = vis.error
      ? `Error: ${vis.error}`
      : vis.available
      ? vis.inproc
        ? "In-process"
        : "Enabled"
      : vis.enabled
      ? "Unavailable"
      : "Disabled";
    const facts = [
      ["Model", st.model || "–"],
      ["State", st.state || (st.loaded ? "ready" : "unloaded")],
      ["Architecture", [st.arch, st.quant].filter(Boolean).join(" · ") || "–"],
      ["Context", ctxText],
      ["Vision", visionText],
      ["Batch slots", st.batch_slots ? String(st.batch_slots) : "1"],
    ];
    if (st.park && typeof st.park === "object") {
      const pk = st.park;
      const mode = String(pk.mode || (pk.ssd_enabled ? "ssd" : "ram")).toUpperCase();
      const parts = [mode];
      if (pk.ssd_enabled) {
        const usage =
          pk.max_bytes > 0
            ? `${fmtBytes(pk.used_bytes || 0)} / ${fmtBytes(pk.max_bytes)}`
            : fmtBytes(pk.used_bytes || 0);
        parts.push(`${fmt(pk.count || 0)} parked (${usage})`);
      } else if (pk.count > 0) {
        parts.push(`${fmt(pk.count)} parked`);
      }
      if (pk.hits || pk.saves || pk.restores) {
        parts.push(`${fmt(pk.hits || 0)} hits / ${fmt(pk.saves || 0)} saves / ${fmt(pk.restores || 0)} restores`);
      }
      facts.push(["Parking", parts.join(" · ")]);
    }
    facts.push(["Chats stored", `${getChatsCount()} (local IndexedDB)`]);
    const html = facts.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("");
    if (html !== lastFactsHtml) {
      factsEl.innerHTML = html;
      lastFactsHtml = html;
    }
  }

  function renderInterfaceTab() {
    markChoice("s-theme", settings.theme);
    markChoice("s-font", settings.font);
    markChoice("s-corners", settings.corners);
    markChoice("s-size", settings.textSize);
    setSwitch("s-enter", settings.enterSends);
    setSwitch("s-typing", settings.typing);
    setSwitch("s-think-open", settings.thinkOpen);
    setSwitch("s-think-collapse", settings.thinkAutoCollapse);
    setSwitch("s-math", settings.math);
    setSwitch("s-compact", settings.autoCompact);
    setValIfIdle("s-compact-at", settings.compactAt);
    $("o-compact").textContent = `${settings.compactAt}%`;
    setValIfIdle("s-key", getApiKey());
    renderServerFacts();
  }

  // ---------------------------------------------------------------- Drawer open / close / tabs
  function showTab(tab) {
    activeTab = tab;
    for (const b of drawer.querySelectorAll(".drawer__tab")) {
      b.setAttribute("aria-selected", String(b.dataset.stab === tab));
    }
    for (const p of drawer.querySelectorAll(".drawer__pane")) {
      p.hidden = p.dataset.spane !== tab;
    }
    if (tab === "sampling") renderSamplingTab();
    else if (tab === "engine") fillEngineForm();
    else if (tab === "interface") renderInterfaceTab();
    updateDirtyBar();
  }

  function open(tab = "sampling", focusId = null) {
    drawer.classList.add("is-open");
    drawer.setAttribute("aria-hidden", "false");
    backdrop.hidden = false;
    showTab(tab);
    if (focusId && $(focusId)) {
      setTimeout(() => $(focusId).focus(), 80);
    }
  }

  function close() {
    drawer.classList.remove("is-open");
    drawer.setAttribute("aria-hidden", "true");
    backdrop.hidden = true;
  }

  // ---------------------------------------------------------------- Event bindings
  $("drawer-close").onclick = close;
  let backdropMouseDown = false;
  backdrop.addEventListener("mousedown", (e) => {
    backdropMouseDown = e.target === backdrop;
  });
  backdrop.addEventListener("click", (e) => {
    if (e.target === backdrop && backdropMouseDown) close();
    backdropMouseDown = false;
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && drawer.classList.contains("is-open")) close();
  });
  for (const b of drawer.querySelectorAll(".drawer__tab")) {
    b.onclick = () => showTab(b.dataset.stab);
  }

  // Sampling tab bindings
  $("s-system").oninput = () => {
    settings.system = $("s-system").value;
    saveSettings();
  };
  $("s-card").onclick = () => {
    settings.card = !settings.card;
    setSwitch("s-card", settings.card);
    $("sampling-fields").classList.toggle("is-off", !!settings.card);
    saveSettings();
  };
  $("s-temp").oninput = () => {
    settings.temperature = +$("s-temp").value;
    updateTempLabel();
    saveSettings();
  };
  for (const [id, key, d] of [
    ["topp", "top_p", 2],
    ["topk", "top_k", 0],
    ["minp", "min_p", 2],
    ["rep", "repeat_penalty", 2],
    ["pres", "presence_penalty", 2],
    ["freq", "frequency_penalty", 2],
  ]) {
    $(`s-${id}`).oninput = () => {
      settings[key] = +$(`s-${id}`).value;
      $(`o-${id}`).textContent = fmt(settings[key], d);
      saveSettings();
    };
  }
  $("s-max").oninput = () => {
    settings.max = $("s-max").value;
    saveSettings();
  };
  $("s-seed").oninput = () => {
    settings.seed = $("s-seed").value;
    saveSettings();
  };
  $("s-stop").oninput = () => {
    settings.stop = $("s-stop").value;
    saveSettings();
  };
  $("s-save-preset-btn").onclick = () => onSaveIntoPreset();

  // Engine tab bindings
  for (const id of [
    "e-model",
    "e-pack",
    "e-ple",
    "e-mmproj",
    "e-mtp",
    "e-draft",
    "e-draft-vocab",
    "e-spec-min-p",
    "e-lora",
    "e-ctx",
    "e-kv-resident",
    "e-res-budget-gib",
    "e-ram-keep-gib",
    "e-vram-reserve-mib",
    "e-prefill",
    "e-exp-cache",
    "e-expert-profile",
    "e-gpu",
    "e-prefill-gpu",
    "e-peer-prefill-rows",
    "e-tp-weights",
    "e-park-dir",
    "e-park-max-gb",
    "e-park-min-tokens",
    "e-park-save-stride",
    "e-conv-cache-mib",
    "e-conv-cache-slots",
    "e-conv-cache-min-free-mib",
    "e-prompt-cache",
    "e-extra",
  ]) {
    $(id).oninput = () => {
      if (id === "e-ctx") markChoice("e-ctx-presets", $("e-ctx").value);
      readEngineForm();
    };
  }
  for (const id of ["e-ple-io", "e-inkling-kv", "e-draft-fallback"]) {
    $(id).onchange = () => readEngineForm();
  }
  $("e-spec").oninput = () => {
    const v = +$("e-spec").value;
    $("o-spec").textContent = v > 0 ? String(v) : "Auto";
    readEngineForm();
  };
  $("e-batch").oninput = () => {
    $("o-batch").textContent = $("e-batch").value;
    readEngineForm();
  };
  for (const [id, after] of [
    ["e-no-mmproj", (on) => { $("e-mmproj").disabled = on; }],
    ["e-batch-mtp", null],
    ["e-res-exp", null],
  ]) {
    $(id).onclick = () => {
      const next = $(id).getAttribute("aria-checked") !== "true";
      setSwitch(id, next);
      if (after) after(next);
      readEngineForm();
    };
  }
  $("e-ctx-presets").addEventListener("click", (e) => {
    const b = e.target.closest("[data-v]");
    if (!b) return;
    $("e-ctx").value = b.dataset.v;
    markChoice("e-ctx-presets", b.dataset.v);
    readEngineForm();
  });
  $("e-kv").addEventListener("click", (e) => {
    const b = e.target.closest("[data-v]");
    if (!b) return;
    engineDraft.kv = b.dataset.v;
    markChoice("e-kv", b.dataset.v);
    computeDirty();
  });
  $("e-tp").addEventListener("click", (e) => {
    const b = e.target.closest("[data-v]");
    if (!b) return;
    engineDraft.tp = normTp(b.dataset.v);
    markChoice("e-tp", b.dataset.v);
    computeDirty();
  });
  $("e-park").addEventListener("click", (e) => {
    const b = e.target.closest("[data-v]");
    if (!b) return;
    engineDraft.park = b.dataset.v;
    markChoice("e-park", b.dataset.v);
    computeDirty();
  });
  $("engine-apply-btn").onclick = applyEngineChanges;
  $("engine-discard-btn").onclick = () => {
    engineDraft = { ...serverEngineBaseline };
    engineDirty = false;
    fillEngineForm();
  };

  // Interface & Data tab bindings
  for (const [id, key] of [
    ["s-theme", "theme"],
    ["s-font", "font"],
    ["s-corners", "corners"],
    ["s-size", "textSize"],
  ]) {
    $(id).addEventListener("click", (e) => {
      const b = e.target.closest("[data-v]");
      if (!b) return;
      settings[key] = b.dataset.v;
      saveSettings();
      markChoice(id, settings[key]);
      onAppearanceChanged();
    });
  }

  const bindSwitch = (id, key, after) => {
    $(id).onclick = () => {
      settings[key] = !settings[key];
      setSwitch(id, settings[key]);
      saveSettings();
      if (after) after();
    };
  };
  bindSwitch("s-enter", "enterSends");
  bindSwitch("s-typing", "typing");
  bindSwitch("s-think-open", "thinkOpen");
  bindSwitch("s-think-collapse", "thinkAutoCollapse");
  bindSwitch("s-math", "math", onMathChanged);
  bindSwitch("s-compact", "autoCompact", onCtxChanged);
  $("s-compact-at").oninput = () => {
    settings.compactAt = +$("s-compact-at").value;
    $("o-compact").textContent = `${settings.compactAt}%`;
    saveSettings();
    onCtxChanged();
  };
  $("s-key").onchange = () => {
    const saved = setApiKey($("s-key").value);
    toast(
      saved ? "API key saved" : "API key active for this session",
      saved ? "Stored in this browser only." : "Browser storage unavailable."
    );
    onApiKeyChanged();
  };
  $("s-export").onclick = onExportChats;
  $("s-import").onclick = onImportChatsClick;
  $("s-wipe").onclick = onWipeChats;

  return {
    open,
    close,
    isOpen: () => drawer.classList.contains("is-open"),
    syncEngineFromStatus,
    refreshIfOpen(full = false) {
      if (!drawer.classList.contains("is-open")) return;
      if (full) {
        if (activeTab === "sampling") renderSamplingTab();
        else if (activeTab === "interface") renderInterfaceTab();
        return;
      }
      if (activeTab === "sampling") renderEffortControls();
      else if (activeTab === "interface") renderServerFacts();
    },
  };
}
