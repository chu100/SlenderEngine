// web/js/models.js - Model Switcher & Presets Manager modal + Top Loading Progress Banner.
import {
  discoverModels,
  loadEngine,
  unloadEngine,
  restartEngine,
  listPresets,
  createPreset,
  updatePreset,
  deletePreset,
  activatePreset,
} from "./api.js";
import { icon } from "./icons.js";
import { $, esc, fmt, ls, toast, download, readAs, fmtBytes, fmtCtx, formatEngineSummary, basename } from "./utils.js";

export function createModelManager({
  getStatus,
  getSamplingSettings,
  getSystemPrompt,
  onApplyPresetToLocal,
  onStatusChanged,
  onOpenEngineSettings,
} = {}) {
  const modal = $("model-modal");
  let activeTab = "models";
  let discovered = [];
  let presets = [];
  let activePresetId = null;
  let discoverDir = ls.get("discoverDir", "");
  let filterText = "";
  let editingPresetId = null; // null = hidden, "__new__" = create, or preset id
  let discoverBusy = false;
  let presetsBusy = false;
  let actionBusy = false;
  let stderrExpanded = false;

  // ---------------------------------------------------------------- loading banner (top bar + inside modal)
  function renderLoadingState(st) {
    const isLoading = st.state === "loading" || st.state === "unloading";
    const banner = $("load-banner");
    const rawProg = st.load_progress;
    const prog =
      typeof rawProg === "number" && Number.isFinite(rawProg)
        ? { percent: rawProg <= 1 ? rawProg * 100 : rawProg, lines: [] }
        : rawProg && typeof rawProg === "object"
        ? rawProg
        : {};
    const phase = prog.phase || (st.state === "unloading" ? "Unloading engine…" : "Loading model…");
    const rawPct =
      typeof prog.percent === "number" && Number.isFinite(prog.percent)
        ? prog.percent
        : typeof prog.progress === "number" && Number.isFinite(prog.progress)
        ? prog.progress <= 1
          ? prog.progress * 100
          : prog.progress
        : null;
    const pct = rawPct != null ? Math.max(0, Math.min(100, rawPct)) : null;
    const lines = Array.isArray(prog.lines) ? prog.lines : [];

    if (banner) {
      banner.hidden = !isLoading;
      if (isLoading) {
        $("load-banner-phase").textContent = phase;
        $("load-banner-pct").textContent = pct != null ? `${Math.round(pct)}%` : "";
        const fill = $("load-banner-fill");
        if (pct != null) {
          fill.classList.remove("is-indeterminate");
          fill.style.width = `${pct}%`;
        } else {
          fill.classList.add("is-indeterminate");
          fill.style.width = "35%";
        }
        const tailBox = $("load-banner-tail");
        tailBox.hidden = !stderrExpanded || !lines.length;
        if (!tailBox.hidden) {
          tailBox.textContent = lines.slice(-18).join("\n");
          tailBox.scrollTop = tailBox.scrollHeight;
        }
        $("load-banner-log-btn").hidden = !lines.length;
        $("load-banner-log-btn").textContent = stderrExpanded ? "Hide log" : `Log (${lines.length})`;
      }
    }

    const modalProg = $("mm-progress");
    if (modalProg) {
      modalProg.hidden = !isLoading;
      if (isLoading) {
        $("mm-progress-phase").textContent = phase;
        $("mm-progress-pct").textContent = pct != null ? `${Math.round(pct)}%` : "";
        const fill = $("mm-progress-fill");
        if (pct != null) {
          fill.classList.remove("is-indeterminate");
          fill.style.width = `${pct}%`;
        } else {
          fill.classList.add("is-indeterminate");
          fill.style.width = "35%";
        }
        const pre = $("mm-progress-lines");
        pre.hidden = !lines.length;
        if (lines.length) {
          pre.textContent = lines.slice(-24).join("\n");
          pre.scrollTop = pre.scrollHeight;
        }
      }
    }
  }

  // ---------------------------------------------------------------- active engine card
  function renderActiveCard(st) {
    const state = st.state || (st.loaded ? "ready" : "unloaded");
    const nameEl = $("mm-active-name");
    const badgesEl = $("mm-active-badges");
    const stateEl = $("mm-active-state");
    const errEl = $("mm-active-error");
    const vramBox = $("mm-vram-box");

    if (nameEl) {
      nameEl.textContent = st.model || (state === "unloaded" ? "No model loaded" : "SlenderEngine");
    }

    const badges = [];
    if (st.arch) badges.push(`<span class="badge">${esc(st.arch)}</span>`);
    if (st.quant) badges.push(`<span class="badge badge--accent">${esc(st.quant)}</span>`);
    const ctxMax = (st.context && st.context.max) || st.max_context || 0;
    const ctxNative = (st.context && st.context.native) || 0;
    if (ctxMax) {
      const ctxLabel =
        ctxNative && ctxNative !== ctxMax
          ? `${fmtCtx(ctxMax)} / ${fmtCtx(ctxNative)} ctx`
          : `${fmtCtx(ctxMax)} ctx`;
      badges.push(
        `<span class="badge" title="${esc(
          ctxNative && ctxNative !== ctxMax
            ? `Active context ${fmt(ctxMax)} (native ${fmt(ctxNative)})`
            : `Active context ${fmt(ctxMax)}`
        )}">${esc(ctxLabel)}</span>`
      );
    }
    const vis =
      st.vision && typeof st.vision === "object"
        ? st.vision
        : {
            enabled: !!(st.images || (st.capabilities && st.capabilities.vision)),
            available: !!(st.images || (st.capabilities && st.capabilities.vision)),
            inproc: !!st.vision_inproc,
            error: null,
          };
    if (vis.error) {
      badges.push(`<span class="badge" title="${esc(vis.error)}">Vision error</span>`);
    } else if (vis.available) {
      badges.push(
        `<span class="badge badge--ok" title="${vis.inproc ? "In-process vision projector" : "Vision enabled"}">Vision</span>`
      );
    } else if (vis.enabled) {
      badges.push(`<span class="badge">Vision unavailable</span>`);
    }
    if (st.batch_slots > 1) badges.push(`<span class="badge">Batch ×${st.batch_slots}</span>`);
    const apName = resolvePresetName(st.active_preset || activePresetId);
    if (apName) badges.push(`<span class="badge badge--preset">${icon("bookmark", "ico--sm")}${esc(apName)}</span>`);
    if (badgesEl) badgesEl.innerHTML = badges.join("");

    if (stateEl) {
      const dotCls =
        state === "ready"
          ? "dot is-on"
          : state === "loading" || state === "unloading"
          ? "dot is-busy"
          : state === "error"
          ? "dot is-off"
          : "dot";
      const label =
        state === "ready"
          ? "Ready"
          : state === "loading"
          ? "Loading…"
          : state === "unloading"
          ? "Unloading…"
          : state === "error"
          ? "Error"
          : "Unloaded";
      stateEl.innerHTML = `<span class="${dotCls}"></span><span>${esc(label)}</span>`;
    }

    const errMsg = st.error || (vis.error ? `Vision: ${vis.error}` : "");
    if (errEl) {
      errEl.hidden = !errMsg;
      if (errMsg) errEl.textContent = errMsg;
    }

    if (vramBox) {
      const v = st.vram;
      if (v && v.total_mib > 0) {
        vramBox.hidden = false;
        const usedGib = (v.used_mib || 0) / 1024;
        const totalGib = v.total_mib / 1024;
        const pct = Math.min(100, Math.max(0, ((v.used_mib || 0) / v.total_mib) * 100));
        $("mm-vram-text").textContent = `${fmt(usedGib, 1)} / ${fmt(totalGib, 1)} GiB (${Math.round(pct)}%)`;
        const bar = $("mm-vram-fill");
        bar.style.width = `${pct.toFixed(1)}%`;
        bar.classList.toggle("is-warn", pct >= 85 && pct < 95);
        bar.classList.toggle("is-full", pct >= 95);
      } else {
        vramBox.hidden = true;
      }
    }

    const canSwitch = !st.capabilities || st.capabilities.model_switch !== false;
    const hasModel = !!(st.launch_config && st.launch_config.model);
    const unloadBtn = $("mm-unload-btn");
    const restartBtn = $("mm-restart-btn");
    if (unloadBtn) unloadBtn.disabled = actionBusy || !canSwitch || state === "unloaded" || state === "unloading";
    if (restartBtn) {
      restartBtn.disabled = actionBusy || !canSwitch || !hasModel || state === "loading" || state === "unloading";
    }

    renderLoadingState(st);
  }

  function resolvePresetName(id) {
    if (!id) return "";
    const found = presets.find((p) => p.id === id || p.name === id);
    return found ? found.name : id;
  }

  // ---------------------------------------------------------------- quick-switch preset pills
  function renderQuickPresets() {
    const bar = $("mm-quick-presets");
    if (!bar) return;
    if (!presets.length) {
      bar.hidden = true;
      return;
    }
    bar.hidden = false;
    const st = getStatus();
    const curId = st.active_preset || activePresetId;
    bar.innerHTML =
      `<span class="mm-quick__label">Quick switch:</span>` +
      presets
        .slice(0, 8)
        .map(
          (p) =>
            `<button type="button" class="pill-btn${p.id === curId ? " is-active" : ""}" data-quick-preset="${esc(p.id)}" title="${esc(
              p.description || formatEngineSummary(p.engine)
            )}">${esc(p.name)}</button>`
        )
        .join("");
    for (const b of bar.querySelectorAll("[data-quick-preset]")) {
      b.onclick = () => doActivatePreset(b.dataset.quickPreset);
    }
  }

  // ---------------------------------------------------------------- discovered models tab
  function parseTp(v) {
    if (typeof v === "string" && v.trim().toLowerCase() === "auto") return "auto";
    const n = parseInt(v, 10);
    return Number.isFinite(n) && n >= 1 ? n : 1;
  }

  function resolveDiscoveredMeta(m) {
    const sib = m.siblings || {};
    const shards = m.shard_count ?? m.shards ?? 1;
    const nativeCtx = m.context_length ?? m.native_ctx ?? null;
    const estVram = m.vram_est_gb ?? m.est_vram_gib ?? null;
    const mmproj = m.mmproj || sib.mmproj || "";
    const draft = m.draft || sib.draft || "";
    const ple = m.ple || sib.ple || "";
    const pack = m.pack || sib.pack || "";
    const rawLoras = m.loras ?? sib.loras ?? m.lora ?? sib.lora ?? null;
    const loras = Array.isArray(rawLoras)
      ? rawLoras.filter(Boolean)
      : rawLoras
      ? [String(rawLoras)]
      : [];
    return { shards, nativeCtx, estVram, mmproj, draft, ple, pack, loras };
  }

  function renderModelsList() {
    const list = $("mm-models-list");
    if (!list) return;
    const q = filterText.trim().toLowerCase();
    const items = discovered.filter((m) => {
      if (!q) return true;
      return (
        (m.name || "").toLowerCase().includes(q) ||
        (m.path || "").toLowerCase().includes(q) ||
        (m.quant || "").toLowerCase().includes(q) ||
        (m.arch || "").toLowerCase().includes(q)
      );
    });
    if (discoverBusy && !discovered.length) {
      list.innerHTML = `<div class="mm-empty">Scanning for GGUF models…</div>`;
      return;
    }
    if (!items.length) {
      list.innerHTML = `<div class="mm-empty">${
        discovered.length
          ? "No models match your search."
          : "No GGUF models discovered in this directory. Enter a models directory above or use Manual Path below."
      }</div>`;
      return;
    }

    const st = getStatus();
    const currentPath = (st.launch_config && st.launch_config.model) || "";
    const rows = items.map((m) => {
      const dm = resolveDiscoveredMeta(m);
      const pills = [];
      if (m.quant) pills.push(`<span class="badge badge--accent">${esc(m.quant)}</span>`);
      if (m.arch) pills.push(`<span class="badge">${esc(m.arch)}</span>`);
      if (m.size_bytes) pills.push(`<span class="badge">${esc(fmtBytes(m.size_bytes))}</span>`);
      if (dm.shards > 1) pills.push(`<span class="badge">${dm.shards} shards</span>`);
      if (dm.nativeCtx) pills.push(`<span class="badge">${esc(fmtCtx(dm.nativeCtx))} native</span>`);
      if (dm.estVram) pills.push(`<span class="badge">~${fmt(dm.estVram, 1)} GiB VRAM</span>`);
      if (dm.mmproj) pills.push(`<span class="badge badge--ok" title="${esc(dm.mmproj)}">Vision mmproj</span>`);
      if (dm.draft) pills.push(`<span class="badge badge--info" title="${esc(dm.draft)}">Draft/MTP</span>`);
      if (dm.loras.length) {
        pills.push(
          `<span class="badge badge--info" title="${esc(dm.loras.join(", "))}">${
            dm.loras.length > 1 ? `LoRA ×${dm.loras.length}` : "LoRA"
          }</span>`
        );
      }
      if (dm.ple) pills.push(`<span class="badge" title="${esc(dm.ple)}">PLE</span>`);
      if (dm.pack) pills.push(`<span class="badge" title="${esc(dm.pack)}">Pack</span>`);

      const isCurrent = currentPath && m.path && currentPath === m.path && st.state === "ready";
      return `<div class="model-row${isCurrent ? " is-current" : ""}">
        <div class="model-row__main">
          <div class="model-row__title">${esc(m.name || basename(m.path))}${isCurrent ? ' <span class="badge badge--ok">Active</span>' : ""}</div>
          <div class="model-row__path" title="${esc(m.path)}">${esc(m.path)}</div>
          <div class="model-row__pills">${pills.join("")}</div>
        </div>
        <div class="model-row__act">
          <button type="button" class="btn btn--primary btn--sm" data-load-model="${esc(m.id || m.path)}"${actionBusy ? " disabled" : ""}>${
        isCurrent ? "Reload" : "Load"
      }</button>
        </div>
      </div>`;
    });
    list.innerHTML = rows.join("");
    for (const b of list.querySelectorAll("[data-load-model]")) {
      b.onclick = () => {
        const key = b.dataset.loadModel;
        const m = discovered.find((x) => (x.id || x.path) === key);
        if (m) doLoadDiscovered(m);
      };
    }
  }

  async function refreshModels() {
    if (discoverBusy) return;
    discoverBusy = true;
    const btn = $("mm-discover-btn");
    if (btn) btn.disabled = true;
    renderModelsList();
    try {
      const res = await discoverModels(discoverDir);
      discovered = Array.isArray(res.models) ? res.models : Array.isArray(res) ? res : [];
    } catch (err) {
      toast("Model discovery failed", err.message || String(err), { kind: "error" });
    } finally {
      discoverBusy = false;
      if (btn) btn.disabled = false;
      renderModelsList();
    }
  }

  async function doLoadDiscovered(m) {
    if (actionBusy) return;
    actionBusy = true;
    renderModelsList();
    const dm = resolveDiscoveredMeta(m);
    const st = getStatus();
    const baseCfg = st.launch_config || {};
    const pk = st.park && typeof st.park === "object" ? st.park : null;
    const payload = {
      model: m.path,
      mmproj: dm.mmproj || null,
      no_mmproj: !dm.mmproj,
      tp: parseTp(baseCfg.tp),
    };
    if (baseCfg.max_context != null && Number(baseCfg.max_context) > 0) {
      payload.max_context = Number(baseCfg.max_context);
    }
    if (baseCfg.kv != null && String(baseCfg.kv).trim() !== "") {
      payload.kv = String(baseCfg.kv).trim();
    }
    if (dm.pack) payload.pack = dm.pack;
    if (dm.ple) payload.ple = dm.ple;
    if (dm.draft) payload.draft = dm.draft;
    if (dm.loras.length === 1) payload.lora = dm.loras[0];
    else if (dm.loras.length > 1) payload.lora = dm.loras;

    // Preserve engine, hardware, cache, and parking flags across model switches
    for (const k of [
      "tp_weights",
      "gpu",
      "ple_io",
      "batch",
      "batch_mtp",
      "kv_resident",
      "inkling_kv",
      "resident_experts",
      "ram_keep_gib",
      "expert_cache",
      "expert_profile",
      "conversation_cache_mib",
      "conversation_cache_slots",
      "prompt_cache",
      "park",
      "park_dir",
      "park_max_gb",
      "park_min_tokens",
      "park_save_stride",
    ]) {
      const v = baseCfg[k];
      if (v !== undefined && v !== null && String(v).trim() !== "") {
        payload[k] = v;
      }
    }
    // Fallback to live status.park if launch_config didn't carry CLI --park* flags
    if (pk) {
      if (payload.park === undefined && pk.mode != null && String(pk.mode).trim() !== "") {
        payload.park = pk.mode;
      }
      if (payload.park_dir === undefined && pk.dir != null && String(pk.dir).trim() !== "") {
        payload.park_dir = pk.dir;
      }
      if (
        payload.park_max_gb === undefined &&
        pk.max_bytes != null &&
        Number.isFinite(Number(pk.max_bytes)) &&
        (pk.ssd_enabled || Number(pk.max_bytes) > 0)
      ) {
        payload.park_max_gb = Math.round((Number(pk.max_bytes) / 1073741824) * 100) / 100;
      }
      if (payload.park_min_tokens === undefined && pk.min_tokens != null && Number.isFinite(Number(pk.min_tokens))) {
        payload.park_min_tokens = Number(pk.min_tokens);
      }
      if (payload.park_save_stride === undefined && pk.save_stride != null && Number.isFinite(Number(pk.save_stride))) {
        payload.park_save_stride = Number(pk.save_stride);
      }
    }

    toast("Loading model…", m.name || basename(m.path));
    onStatusChanged(true);
    try {
      await loadEngine(payload);
      onStatusChanged(true);
    } catch (err) {
      toast("Failed to load model", err.message || String(err), { kind: "error", ms: 7000 });
      onStatusChanged(true);
    } finally {
      actionBusy = false;
      renderModelsList();
      renderActiveCard(getStatus());
    }
  }

  async function doManualLoad() {
    const path = ($("mm-manual-path").value || "").trim();
    if (!path) {
      toast("Enter a model path", "Provide a path to a GGUF file or model directory.", { kind: "error" });
      return;
    }
    const mmproj = ($("mm-manual-mmproj").value || "").trim();
    const ctxVal = parseInt($("mm-manual-ctx").value, 10);
    actionBusy = true;
    $("mm-manual-load").disabled = true;
    toast("Loading model…", basename(path));
    onStatusChanged(true);
    try {
      const payload = {
        model: path,
        ...(mmproj ? { mmproj, no_mmproj: false } : {}),
        ...(ctxVal > 0 ? { max_context: ctxVal } : {}),
      };
      await loadEngine(payload);
      onStatusChanged(true);
    } catch (err) {
      toast("Failed to load model", err.message || String(err), { kind: "error", ms: 7000 });
      onStatusChanged(true);
    } finally {
      actionBusy = false;
      $("mm-manual-load").disabled = false;
      renderActiveCard(getStatus());
    }
  }

  // ---------------------------------------------------------------- presets manager tab
  function renderPresetsList() {
    const list = $("mm-presets-list");
    if (!list) return;
    renderQuickPresets();

    if (!presets.length) {
      list.innerHTML = `<div class="mm-empty">No presets saved yet. Click <b>Save Current as Preset</b> to store your active engine + sampling profile.</div>`;
      return;
    }

    const st = getStatus();
    const curId = st.active_preset || activePresetId;
    list.innerHTML = presets
      .map((p) => {
        const isActive = p.id === curId;
        const summary = formatEngineSummary(p.engine || {});
        const modelLabel = p.engine && p.engine.model ? basename(p.engine.model) : "";
        return `<div class="preset-row${isActive ? " is-active" : ""}">
          <div class="preset-row__main">
            <div class="preset-row__title">
              <span>${esc(p.name)}</span>
              ${isActive ? '<span class="badge badge--ok">Active</span>' : ""}
            </div>
            ${p.description ? `<div class="preset-row__desc">${esc(p.description)}</div>` : ""}
            <div class="preset-row__meta">
              ${modelLabel ? `<span class="mono">${esc(modelLabel)}</span>` : ""}
              ${summary ? `<span>${esc(summary)}</span>` : ""}
            </div>
          </div>
          <div class="preset-row__actions">
            <button type="button" class="btn btn--primary btn--sm" data-p-act="activate" data-pid="${esc(p.id)}"${actionBusy ? " disabled" : ""}>${
          isActive ? "Reload" : "Activate"
        }</button>
            <button type="button" class="icon-btn icon-btn--sm" data-p-act="edit" data-pid="${esc(p.id)}" title="Edit preset" aria-label="Edit preset">${icon("edit", "ico--sm")}</button>
            <button type="button" class="icon-btn icon-btn--sm" data-p-act="dup" data-pid="${esc(p.id)}" title="Duplicate preset" aria-label="Duplicate preset">${icon("duplicate", "ico--sm")}</button>
            <button type="button" class="icon-btn icon-btn--sm icon-btn--danger" data-p-act="del" data-pid="${esc(p.id)}" title="Delete preset" aria-label="Delete preset">${icon("trash", "ico--sm")}</button>
          </div>
        </div>`;
      })
      .join("");

    for (const b of list.querySelectorAll("[data-p-act]")) {
      b.onclick = () => {
        const pid = b.dataset.pid;
        const act = b.dataset.pAct;
        const p = presets.find((x) => x.id === pid);
        if (!p) return;
        if (act === "activate") doActivatePreset(pid);
        else if (act === "edit") openPresetForm(p);
        else if (act === "dup") doDuplicatePreset(p);
        else if (act === "del") doDeletePreset(p);
      };
    }
  }

  function openPresetForm(preset = null) {
    const formBox = $("mm-preset-form-box");
    editingPresetId = preset ? preset.id : "__new__";
    $("mm-pf-title").textContent = preset ? `Edit preset: ${preset.name}` : "Save current configuration as preset";
    const st = getStatus();
    const engine = preset ? preset.engine || {} : { ...(st.launch_config || {}) };
    if (!engine.quant && st.quant) engine.quant = st.quant;
    const sampling = preset ? preset.sampling || {} : getSamplingSettings();
    const sysPrompt = preset ? preset.system_prompt || "" : getSystemPrompt();

    $("mm-pf-name").value = preset ? preset.name : st.model ? `${st.model} preset` : "";
    $("mm-pf-desc").value = preset ? preset.description || "" : "";
    $("mm-pf-model").value = engine.model || "";
    $("mm-pf-ctx").value = engine.max_context || "";
    const kvSelect = $("mm-pf-kv");
    const kvVal = engine.kv == null ? "" : String(engine.kv).trim();
    for (const opt of [...kvSelect.querySelectorAll('option[data-dynamic="1"]')]) {
      if (opt.value !== kvVal) opt.remove();
    }
    if (kvVal && ![...kvSelect.options].some((o) => o.value === kvVal)) {
      const opt = document.createElement("option");
      opt.value = kvVal;
      opt.textContent = kvVal;
      opt.dataset.dynamic = "1";
      kvSelect.append(opt);
    }
    kvSelect.value = kvVal;
    $("mm-pf-tp").value = String(parseTp(engine.tp));
    $("mm-pf-spec").value = Number(engine.spec) > 0 ? Math.trunc(Number(engine.spec)) : 0;
    $("mm-pf-mmproj").value = engine.mmproj || "";
    $("mm-pf-sys").value = sysPrompt;
    formBox._extraEngine = engine;
    formBox._sampling = sampling;
    formBox.hidden = false;
    $("mm-pf-name").focus();
  }

  function closePresetForm() {
    editingPresetId = null;
    $("mm-preset-form-box").hidden = true;
  }

  async function submitPresetForm(e) {
    e.preventDefault();
    const formBox = $("mm-preset-form-box");
    const name = ($("mm-pf-name").value || "").trim();
    if (!name) {
      toast("Preset name required", "", { kind: "error" });
      return;
    }
    const baseEngine = { ...(formBox._extraEngine || {}) };
    const specVal = Number($("mm-pf-spec").value);
    const rawCtx = ($("mm-pf-ctx").value || "").trim();
    const parsedCtx = rawCtx ? parseInt(rawCtx, 10) : null;
    const kvVal = ($("mm-pf-kv").value || "").trim();
    const engine = {
      ...baseEngine,
      model: ($("mm-pf-model").value || "").trim(),
      max_context: Number.isFinite(parsedCtx) && parsedCtx > 0 ? parsedCtx : null,
      kv: kvVal || null,
      tp: parseTp($("mm-pf-tp").value),
      spec: specVal > 0 ? Math.trunc(specVal) : null,
      mmproj: ($("mm-pf-mmproj").value || "").trim(),
    };
    const payload = {
      name,
      description: ($("mm-pf-desc").value || "").trim(),
      engine,
      sampling: formBox._sampling || getSamplingSettings(),
      system_prompt: $("mm-pf-sys").value || "",
    };

    try {
      if (editingPresetId && editingPresetId !== "__new__") {
        await updatePreset(editingPresetId, payload);
        toast("Preset updated", name);
      } else {
        await createPreset(payload);
        toast("Preset saved", name);
      }
      closePresetForm();
      await refreshPresets();
    } catch (err) {
      toast("Could not save preset", err.message || String(err), { kind: "error" });
    }
  }

  async function refreshPresets() {
    if (presetsBusy) return;
    presetsBusy = true;
    try {
      const res = await listPresets();
      presets = Array.isArray(res.presets) ? res.presets : Array.isArray(res) ? res : [];
      if (res.active_preset !== undefined) activePresetId = res.active_preset;
    } catch (_) {
      // Server may not support presets yet; keep current list cleanly
    } finally {
      presetsBusy = false;
    }
    renderPresetsList();
    renderActiveCard(getStatus());
  }

  async function doActivatePreset(id) {
    if (actionBusy) return;
    const p = presets.find((x) => x.id === id);
    actionBusy = true;
    renderPresetsList();
    toast("Loading model…", p ? `Activating preset: ${p.name}` : id);
    onStatusChanged(true);
    try {
      await activatePreset(id);
      activePresetId = id;
      if (p) onApplyPresetToLocal(p);
      onStatusChanged(true);
    } catch (err) {
      toast("Could not activate preset", err.message || String(err), { kind: "error", ms: 7000 });
      onStatusChanged(true);
    } finally {
      actionBusy = false;
      renderPresetsList();
      renderActiveCard(getStatus());
    }
  }

  async function doDuplicatePreset(p) {
    try {
      await createPreset({
        name: `${p.name} (copy)`,
        description: p.description || "",
        engine: { ...(p.engine || {}) },
        sampling: { ...(p.sampling || {}) },
        system_prompt: p.system_prompt || "",
      });
      toast("Preset duplicated", `${p.name} (copy)`);
      await refreshPresets();
    } catch (err) {
      toast("Could not duplicate preset", err.message || String(err), { kind: "error" });
    }
  }

  async function doDeletePreset(p) {
    if (!confirm(`Delete preset "${p.name}"?`)) return;
    try {
      await deletePreset(p.id);
      toast("Preset deleted", p.name);
      await refreshPresets();
    } catch (err) {
      toast("Could not delete preset", err.message || String(err), { kind: "error" });
    }
  }

  async function saveSamplingIntoActivePreset() {
    const st = getStatus();
    const curId = st.active_preset || activePresetId;
    const active = presets.find((p) => p.id === curId);
    if (!active) {
      open("presets");
      openPresetForm(null);
      toast("No active preset", "Save a new preset to store these sampling settings.");
      return;
    }
    try {
      await updatePreset(active.id, {
        ...active,
        sampling: getSamplingSettings(),
        system_prompt: getSystemPrompt(),
      });
      toast("Saved into preset", active.name);
      await refreshPresets();
    } catch (err) {
      toast("Could not update preset", err.message || String(err), { kind: "error" });
    }
  }

  // ---------------------------------------------------------------- modal tabs & actions
  function showModalTab(tab, { fetch = true } = {}) {
    activeTab = tab;
    for (const b of modal.querySelectorAll(".mm-tab")) {
      b.setAttribute("aria-selected", String(b.dataset.mmTab === tab));
    }
    $("mm-pane-models").hidden = tab !== "models";
    $("mm-pane-presets").hidden = tab !== "presets";
    if (fetch) {
      if (tab === "models" && !discovered.length) refreshModels();
      if (tab === "presets") refreshPresets();
    }
  }

  function open(tab = "models") {
    renderActiveCard(getStatus());
    $("mm-dir-input").value = discoverDir;
    showModalTab(tab, { fetch: false });
    if (!modal.open) modal.showModal();
    refreshPresets();
    if (tab === "models") refreshModels();
  }

  // Bind UI events
  $("mm-close").onclick = () => modal.close();
  let modalMouseDownOnBackdrop = false;
  modal.addEventListener("mousedown", (e) => {
    modalMouseDownOnBackdrop = e.target === modal;
  });
  modal.addEventListener("click", (e) => {
    if (e.target === modal && modalMouseDownOnBackdrop) modal.close();
    modalMouseDownOnBackdrop = false;
  });
  for (const b of modal.querySelectorAll(".mm-tab")) {
    b.onclick = () => showModalTab(b.dataset.mmTab);
  }
  $("mm-unload-btn").onclick = async () => {
    if (actionBusy) return;
    actionBusy = true;
    renderActiveCard(getStatus());
    toast("Unloading engine…");
    onStatusChanged(true);
    try {
      await unloadEngine();
      toast("Engine unloaded");
      onStatusChanged(true);
    } catch (err) {
      toast("Unload failed", err.message || String(err), { kind: "error" });
      onStatusChanged(true);
    } finally {
      actionBusy = false;
      renderActiveCard(getStatus());
    }
  };
  $("mm-restart-btn").onclick = async () => {
    if (actionBusy) return;
    actionBusy = true;
    renderActiveCard(getStatus());
    toast("Restarting engine…");
    onStatusChanged(true);
    try {
      await restartEngine();
      onStatusChanged(true);
    } catch (err) {
      toast("Restart failed", err.message || String(err), { kind: "error" });
      onStatusChanged(true);
    } finally {
      actionBusy = false;
      renderActiveCard(getStatus());
    }
  };
  $("mm-open-engine-cfg").onclick = () => {
    modal.close();
    onOpenEngineSettings();
  };
  $("mm-dir-input").onchange = () => {
    discoverDir = $("mm-dir-input").value.trim();
    ls.set("discoverDir", discoverDir);
    refreshModels();
  };
  $("mm-discover-btn").onclick = () => {
    discoverDir = $("mm-dir-input").value.trim();
    ls.set("discoverDir", discoverDir);
    refreshModels();
  };
  $("mm-search-input").oninput = (e) => {
    filterText = e.target.value;
    renderModelsList();
  };
  $("mm-manual-load").onclick = doManualLoad;

  $("mm-new-preset-btn").onclick = () => openPresetForm(null);
  $("mm-pf-cancel").onclick = closePresetForm;
  $("mm-preset-form").onsubmit = submitPresetForm;

  $("mm-export-presets").onclick = () => {
    download(
      `slender-presets-${new Date().toISOString().slice(0, 10)}.json`,
      JSON.stringify({ app: "SlenderEngine", type: "presets", version: 1, presets }, null, 2)
    );
  };
  $("mm-import-presets").onclick = () => $("preset-import-input").click();
  $("preset-import-input").onchange = async (e) => {
    const f = e.target.files[0];
    e.target.value = "";
    if (!f) return;
    let parsed;
    try {
      parsed = JSON.parse(await readAs(f, "readAsText"));
    } catch (_) {
      toast("Invalid JSON", "Could not parse presets file.", { kind: "error" });
      return;
    }
    const list = Array.isArray(parsed) ? parsed : Array.isArray(parsed.presets) ? parsed.presets : null;
    if (!list) {
      toast("Invalid presets file", "Expected a JSON array or { presets: [...] }.", { kind: "error" });
      return;
    }
    let added = 0;
    for (const p of list) {
      if (!p || !p.name) continue;
      try {
        await createPreset({
          name: p.name,
          description: p.description || "",
          engine: p.engine || {},
          sampling: p.sampling || {},
          system_prompt: p.system_prompt || "",
        });
        added++;
      } catch (_) { /* skip individual failure */ }
    }
    toast("Presets imported", `${added} preset${added === 1 ? "" : "s"} added.`);
    await refreshPresets();
  };

  // Top loading banner controls
  $("load-banner-log-btn").onclick = () => {
    stderrExpanded = !stderrExpanded;
    renderLoadingState(getStatus());
  };
  $("load-banner-open-btn").onclick = () => open("models");

  return {
    open,
    onStatusUpdate(st) {
      renderActiveCard(st);
      if (modal.open && activeTab === "models") renderModelsList();
      if (modal.open && activeTab === "presets") renderPresetsList();
    },
    refreshPresets,
    saveSamplingIntoActivePreset,
    getActivePresetName: (id) => resolvePresetName(id),
  };
}
