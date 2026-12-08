// web/js/settings.js - Split Settings & Params Slide-Over Drawer:
// Tab 1: Sampling & Prompt (Live - applies immediately, zero restart)
// Tab 2: Engine & Hardware (Restart required, with Sticky Dirty Bar)
// Tab 3: Interface & Data (4 themes, fonts, corners, typing, thinking auto-collapse, KaTeX, API key, export/import)
import { loadEngine, getApiKey, setApiKey } from "./api.js";
import { $, esc, fmt, toast } from "./utils.js";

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
  "ram_keep_gib",
  "expert_cache",
  "expert_profile",
  "gpu",
  "tp",
  "tp_weights",
  "park",
  "park_dir",
  "park_max_gb",
  "park_min_tokens",
  "park_save_stride",
  "conversation_cache_mib",
  "conversation_cache_slots",
  "prompt_cache",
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
    max_context: normNum(raw.max_context, 32768),
    kv: normStr(raw.kv) || "fp16",
    kv_resident: normNum(raw.kv_resident, ""),
    inkling_kv: normStr(raw.inkling_kv),
    batch: normNum(raw.batch, 1),
    batch_mtp: normBool(raw.batch_mtp),
    resident_experts: normBool(raw.resident_experts),
    ram_keep_gib: normNum(raw.ram_keep_gib, ""),
    expert_cache: normStr(raw.expert_cache),
    expert_profile: normStr(raw.expert_profile),
    gpu: normStr(raw.gpu),
    tp: normTp(raw.tp),
    tp_weights: normStr(raw.tp_weights),
    park: ["ram", "ssd", "both", "off"].includes(normStr(raw.park).toLowerCase()) ? normStr(raw.park).toLowerCase() : "ram",
    park_dir: normStr(raw.park_dir),
    park_max_gb: normNum(raw.park_max_gb, 20),
    park_min_tokens: normNum(raw.park_min_tokens, 2048),
    park_save_stride: normNum(raw.park_save_stride, 16384),
    conversation_cache_mib: normNum(raw.conversation_cache_mib, ""),
    conversation_cache_slots: normNum(raw.conversation_cache_slots, ""),
    prompt_cache: normNum(raw.prompt_cache, ""),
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

  function setSwitch(id, on) {
    const el = $(id);
    if (el) el.setAttribute("aria-checked", String(!!on));
  }

  function markChoice(id, value) {
    const root = $(id);
    if (!root) return;
    for (const b of root.querySelectorAll("[data-v]")) {
      b.setAttribute("aria-checked", String(b.dataset.v === String(value)));
    }
  }

  // ---------------------------------------------------------------- Tab 1: Sampling & Prompt (Live)
  function renderSamplingTab() {
    // Effort segmented pills synced dynamically from status.reasoning_efforts
    const effBox = $("s-effort-seg");
    const opts = getEffortOptions();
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
        renderSamplingTab();
        onEffortChanged();
      };
    }

    $("s-system").value = settings.system || "";
    setSwitch("s-card", settings.card);
    $("sampling-fields").classList.toggle("is-off", !!settings.card);

    $("s-temp").value = settings.temperature;
    updateTempLabel();

    $("s-topp").value = settings.top_p;
    $("o-topp").textContent = fmt(settings.top_p, 2);

    $("s-topk").value = settings.top_k;
    $("o-topk").textContent = fmt(settings.top_k, 0);

    $("s-minp").value = settings.min_p;
    $("o-minp").textContent = fmt(settings.min_p, 2);

    $("s-rep").value = settings.repeat_penalty;
    $("o-rep").textContent = fmt(settings.repeat_penalty, 2);

    $("s-pres").value = settings.presence_penalty;
    $("o-pres").textContent = fmt(settings.presence_penalty, 2);

    $("s-freq").value = settings.frequency_penalty;
    $("o-freq").textContent = fmt(settings.frequency_penalty, 2);

    $("s-max").value = settings.max ?? "";
    $("s-seed").value = settings.seed ?? "";
    $("s-stop").value = settings.stop || "";
  }

  function updateTempLabel() {
    const v = Number(settings.temperature);
    $("o-temp").textContent = fmt(v, 2);
    const badge = $("temp-greedy-badge");
    if (badge) badge.hidden = !(v === 0);
  }

  // ---------------------------------------------------------------- Tab 2: Engine & Hardware (Restart required)
  function syncEngineFromStatus(st, force = false) {
    const nextBase = normalizeEngineConfig(st.launch_config || {});
    const stMaxCtx = (st.context && st.context.max) || st.max_context;
    if (!nextBase.max_context && stMaxCtx) nextBase.max_context = stMaxCtx;
    serverEngineBaseline = nextBase;
    if (force || !engineDirty) {
      engineDraft = { ...serverEngineBaseline };
      engineDirty = false;
      if (drawer.classList.contains("is-open")) fillEngineForm();
    }
    updateDirtyBar();
  }

  function fillEngineForm() {
    const e = engineDraft;
    $("e-model").value = e.model;
    $("e-pack").value = e.pack;
    $("e-ple").value = e.ple;
    $("e-ple-io").value = e.ple_io;
    $("e-mmproj").value = e.mmproj;
    setSwitch("e-no-mmproj", e.no_mmproj);
    $("e-mmproj").disabled = !!e.no_mmproj;
    $("e-mtp").value = e.mtp;
    $("e-draft").value = e.draft;
    $("e-draft-vocab").value = e.draft_vocab;
    $("e-draft-fallback").value = e.draft_fallback;
    $("e-spec").value = e.spec;
    $("o-spec").textContent = e.spec > 0 ? String(e.spec) : "Auto";
    $("e-spec-min-p").value = e.spec_min_p;
    $("e-lora").value = e.lora;
    $("e-ctx").value = e.max_context;
    markChoice("e-ctx-presets", e.max_context);
    markChoice("e-kv", e.kv);
    $("e-kv-resident").value = e.kv_resident;
    $("e-inkling-kv").value = e.inkling_kv;
    $("e-batch").value = e.batch;
    $("o-batch").textContent = String(e.batch);
    setSwitch("e-batch-mtp", e.batch_mtp);
    setSwitch("e-res-exp", e.resident_experts);
    $("e-ram-keep-gib").value = e.ram_keep_gib;
    $("e-exp-cache").value = e.expert_cache;
    $("e-expert-profile").value = e.expert_profile;
    $("e-gpu").value = e.gpu;
    markChoice("e-tp", e.tp);
    $("e-tp-weights").value = e.tp_weights;
    markChoice("e-park", e.park);
    $("e-park-dir").value = e.park_dir;
    $("e-park-max-gb").value = e.park_max_gb;
    $("e-park-min-tokens").value = e.park_min_tokens;
    $("e-park-save-stride").value = e.park_save_stride;
    $("e-conv-cache-mib").value = e.conversation_cache_mib;
    $("e-conv-cache-slots").value = e.conversation_cache_slots;
    $("e-prompt-cache").value = e.prompt_cache;
    $("e-extra").value = e.extra_args;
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
      ram_keep_gib: $("e-ram-keep-gib").value,
      expert_cache: $("e-exp-cache").value,
      expert_profile: $("e-expert-profile").value,
      gpu: $("e-gpu").value,
      tp: engineDraft.tp,
      tp_weights: $("e-tp-weights").value,
      park: engineDraft.park,
      park_dir: $("e-park-dir").value,
      park_max_gb: $("e-park-max-gb").value,
      park_min_tokens: $("e-park-min-tokens").value,
      park_save_stride: $("e-park-save-stride").value,
      conversation_cache_mib: $("e-conv-cache-mib").value,
      conversation_cache_slots: $("e-conv-cache-slots").value,
      prompt_cache: $("e-prompt-cache").value,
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
      max_context: Number(engineDraft.max_context) || 32768,
      kv: engineDraft.kv || "fp16",
      kv_resident: engineDraft.kv_resident === "" ? null : Math.max(0, Math.trunc(Number(engineDraft.kv_resident))),
      inkling_kv: engineDraft.inkling_kv || null,
      batch: Number(engineDraft.batch) || 1,
      batch_mtp: !!engineDraft.batch_mtp,
      resident_experts: !!engineDraft.resident_experts,
      ram_keep_gib: engineDraft.ram_keep_gib === "" ? null : Number(engineDraft.ram_keep_gib),
      expert_cache:
        engineDraft.expert_cache === ""
          ? null
          : /^\d+$/.test(engineDraft.expert_cache)
          ? Number(engineDraft.expert_cache)
          : engineDraft.expert_cache,
      expert_profile: engineDraft.expert_profile || null,
      gpu: engineDraft.gpu || null,
      tp: normTp(engineDraft.tp),
      tp_weights: engineDraft.tp_weights || null,
      park: engineDraft.park || "ram",
      park_dir: engineDraft.park_dir || null,
      park_max_gb: engineDraft.park_max_gb === "" ? null : Number(engineDraft.park_max_gb),
      park_min_tokens: engineDraft.park_min_tokens === "" ? null : Math.max(1, Math.trunc(Number(engineDraft.park_min_tokens))),
      park_save_stride: engineDraft.park_save_stride === "" ? null : Math.max(0, Math.trunc(Number(engineDraft.park_save_stride))),
      conversation_cache_mib: engineDraft.conversation_cache_mib === "" ? null : Math.max(0, Math.trunc(Number(engineDraft.conversation_cache_mib))),
      conversation_cache_slots: engineDraft.conversation_cache_slots === "" ? null : Math.max(0, Math.trunc(Number(engineDraft.conversation_cache_slots))),
      prompt_cache: engineDraft.prompt_cache === "" ? null : Math.max(0, Math.trunc(Number(engineDraft.prompt_cache))),
      extra_args: engineDraft.extra_args ? engineDraft.extra_args.split(/\s+/).filter(Boolean) : [],
    };
    try {
      await loadEngine(payload);
      serverEngineBaseline = { ...engineDraft };
      engineDirty = false;
      toast("Applying engine settings", "Restarting engine…");
      onEngineApplied();
    } catch (err) {
      toast("Engine apply failed", err.message || String(err), { kind: "error", ms: 7000 });
    } finally {
      applyingEngine = false;
      updateDirtyBar();
    }
  }

  // ---------------------------------------------------------------- Tab 3: Interface & Data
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
    $("s-compact-at").value = settings.compactAt;
    $("o-compact").textContent = `${settings.compactAt}%`;
    $("s-key").value = getApiKey();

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
      ["Chats stored", `${getChatsCount()} (local IndexedDB)`],
    ];
    $("facts").innerHTML = facts.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("");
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
  backdrop.onclick = close;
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
    "e-ram-keep-gib",
    "e-exp-cache",
    "e-expert-profile",
    "e-gpu",
    "e-tp-weights",
    "e-park-dir",
    "e-park-max-gb",
    "e-park-min-tokens",
    "e-park-save-stride",
    "e-conv-cache-mib",
    "e-conv-cache-slots",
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
    refreshIfOpen() {
      if (!drawer.classList.contains("is-open")) return;
      if (activeTab === "sampling") renderSamplingTab();
      else if (activeTab === "interface") renderInterfaceTab();
    },
  };
}
