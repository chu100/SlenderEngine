// web/js/app.js - SlenderEngine WebUI main coordinator (pure ES modules, zero build step).
import {
  fetchStatus,
  resetStatusFallback,
  streamChat,
  completeChat,
  cancelRequest,
} from "./api.js";
import { icon, fillIcons } from "./icons.js";
import { markdown } from "./markdown.js";
import { mathMarkdown, hydrateMath, resetMath } from "./math.js";
import { createStore } from "./store.js";
import { newTypingState, applyTyping, textLength, shiftTyping, LIFE as TYPING_LIFE } from "./typing.js";
import { createAnalytics } from "./analytics.js";
import { createModelManager } from "./models.js";
import { createSettingsDrawer } from "./settings.js";
import { $, esc, fmt, uid, estTokens, ls, toast, copyText, download, readAs } from "./utils.js";

// ------------------------------------------------------------------ settings
const DEFAULTS = {
  system: "",
  effort: "high",
  enterSends: true,
  card: true,
  temperature: 0.7,
  top_p: 0.95,
  top_k: 40,
  min_p: 0.05,
  repeat_penalty: 1.0,
  presence_penalty: 0.0,
  frequency_penalty: 0.0,
  max: "",
  seed: "",
  stop: "",
  typing: true,
  thinkOpen: true,
  thinkAutoCollapse: true,
  math: true,
  autoCompact: true,
  compactAt: 80,
  theme: "black",
  font: "system",
  corners: "soft",
  textSize: "normal",
};

const settings = { ...DEFAULTS, ...ls.get("settings", {}) };
const saveSettings = () => ls.set("settings", settings);

// ------------------------------------------------------------------ store & state
const store = createStore({
  onProblem: (k) =>
    toast(
      k === "memory" ? "Chats are not saved" : "A chat could not be saved",
      k === "memory"
        ? "Browser storage is unavailable (private window?). Chats last for this visit only."
        : "The browser refused the write (storage full?).",
      { kind: "error", ms: 8000 }
    ),
});

let chats = [];
let projects = [];
let chat = null;
let busy = null; // { requestId, controller, msg, chat, chatId, compacting }
let status = {
  ok: null,
  state: "unloaded",
  loaded: false,
  model: "",
  arch: "",
  quant: "",
  max_context: 0,
  context: { native: 0, max: 0 },
  images: false,
  vision_inproc: false,
  vision: { enabled: false, available: false, inproc: false, error: null },
  batch_slots: 1,
  reasoning_efforts: null,
  default_reasoning_effort: "high",
  active_preset: null,
  launch_config: {},
  load_progress: null,
  error: null,
  vram: null,
  park: null,
  api_key_required: false,
  capabilities: { vision: false, presets: true, model_switch: true },
};
let statusError = null; // { code, message } when /v1/status fails
let attachments = []; // { kind: "image"|"file", name, hash?, url?, type?, text? }
let searchQuery = "";
const openProjects = new Set(ls.get("openProjects", []));

const isNew = (c) => !chats.includes(c);
function newChat(projectId = null) {
  return {
    id: uid(),
    title: "New chat",
    projectId,
    pinned: false,
    created: Date.now(),
    updated: Date.now(),
    messages: [],
  };
}
function titleFrom(text) {
  const t = (text || "").replace(/\s+/g, " ").trim();
  return t ? (t.length > 60 ? t.slice(0, 57).trimEnd() + "…" : t) : "New chat";
}
function persist(c) {
  if (!isNew(c)) store.putChat(c);
}
const projectOf = (c) => (c && c.projectId ? projects.find((p) => p.id === c.projectId) : null);

function getVisionInfo(st = status) {
  if (st && st.vision && typeof st.vision === "object") {
    const enabled = !!st.vision.enabled;
    const error = st.vision.error || null;
    const available = st.vision.available !== undefined ? !!st.vision.available : enabled && !error;
    return { enabled, available, inproc: !!st.vision.inproc, error };
  }
  const enabled = !!(st && (st.images || (st.capabilities && st.capabilities.vision)));
  return { enabled, available: enabled, inproc: !!(st && st.vision_inproc), error: null };
}

function getMaxContext(st = status) {
  return (st && st.context && st.context.max) || (st && st.max_context) || 0;
}

function getNativeContext(st = status) {
  return (st && st.context && st.context.native) || 0;
}

function isVisionEnabled() {
  return getVisionInfo().available;
}

// ------------------------------------------------------------------ appearance
const lightScheme = matchMedia("(prefers-color-scheme: light)");
function applyAppearance() {
  const d = document.documentElement;
  const theme = settings.theme === "system" ? (lightScheme.matches ? "light" : "black") : settings.theme;
  const changed = d.dataset.theme !== theme;
  d.dataset.theme = theme;
  d.dataset.font = settings.font;
  d.dataset.corners = settings.corners;
  d.dataset.size = settings.textSize;
  if (changed && analytics) analytics.onThemeChange();
}
lightScheme.addEventListener("change", () => {
  if (settings.theme === "system") applyAppearance();
});

// ------------------------------------------------------------------ reasoning effort
const DEFAULT_EFFORTS = [
  { v: "none", label: "Off", note: "Answers straight away, no thinking" },
  { v: "low", label: "Low", note: "A short think first" },
  { v: "medium", label: "Medium", note: "Thinks as much as the task needs" },
  { v: "high", label: "High", note: "Thinks it through (default)" },
];

function effortOptions() {
  if (Array.isArray(status.reasoning_efforts) && status.reasoning_efforts.length) {
    return status.reasoning_efforts.map((e) =>
      typeof e === "string"
        ? { v: e, label: e[0].toUpperCase() + e.slice(1), note: "" }
        : { v: e.value || e.v, label: e.label || e.value || e.v, note: e.note || "" }
    );
  }
  return DEFAULT_EFFORTS;
}

function renderEffort() {
  const opts = effortOptions();
  const defVal = status.default_reasoning_effort || "high";
  let cur = opts.find((e) => e.v === settings.effort);
  if (!cur) {
    cur = opts.find((e) => e.v === defVal) || opts[opts.length - 1];
    if (Array.isArray(status.reasoning_efforts) && status.reasoning_efforts.length && cur) {
      settings.effort = cur.v;
    }
  }
  $("effort-label").textContent = cur.label;
  const menu = $("effort-menu");
  menu.innerHTML =
    '<div class="menu-label">Reasoning effort</div>' +
    opts
      .map(
        (e) =>
          `<button type="button" class="opt" role="option" data-v="${esc(e.v)}" aria-selected="${String(
            e.v === cur.v
          )}"><span>${esc(e.label)}${e.note ? `<small>${esc(e.note)}</small>` : ""}</span><span class="check">${icon(
            "check",
            "ico--sm"
          )}</span></button>`
      )
      .join("");
  for (const b of menu.querySelectorAll(".opt")) {
    b.onclick = () => {
      settings.effort = b.dataset.v;
      saveSettings();
      renderEffort();
      settingsDrawer.refreshIfOpen();
      closeEffort();
      $("input").focus();
    };
  }
}

function closeEffort() {
  $("effort-menu").hidden = true;
  $("effort-btn").setAttribute("aria-expanded", "false");
}

$("effort-btn").onclick = (e) => {
  e.stopPropagation();
  const open = $("effort-menu").hidden;
  closeMenu();
  $("effort-menu").hidden = !open;
  $("effort-btn").setAttribute("aria-expanded", String(open));
  if (open) {
    const sel = $("effort-menu").querySelector('[aria-selected="true"]');
    if (sel) sel.focus();
  }
};
$("effort-menu").addEventListener("keydown", (e) => {
  if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
  e.preventDefault();
  const opts = [...$("effort-menu").querySelectorAll(".opt")];
  const i = opts.indexOf(document.activeElement);
  opts[(i + (e.key === "ArrowDown" ? 1 : opts.length - 1)) % opts.length].focus();
});
document.addEventListener("click", (e) => {
  if (!e.target.closest("#effort")) closeEffort();
});

// ------------------------------------------------------------------ sub-controllers
let keyAsked = false;
function promptForApiKey() {
  if (keyAsked) return;
  keyAsked = true;
  toast("API key required", "Enter your server API key in Settings > Interface & Data.", {
    kind: "error",
    ms: 14000,
    action: {
      label: "Enter key",
      run: () => settingsDrawer.open("interface", "s-key"),
    },
  });
}

const analytics = createAnalytics({
  onAuthRequired: promptForApiKey,
});

function getSamplingPayload() {
  return {
    use_model_defaults: !!settings.card,
    reasoning_effort: settings.effort,
    temperature: Number(settings.temperature),
    top_p: Number(settings.top_p),
    top_k: Number(settings.top_k),
    min_p: Number(settings.min_p),
    repeat_penalty: Number(settings.repeat_penalty),
    presence_penalty: Number(settings.presence_penalty),
    frequency_penalty: Number(settings.frequency_penalty),
    max_tokens: settings.max ? Number(settings.max) : null,
    seed: settings.seed !== "" && settings.seed != null ? Number(settings.seed) : null,
    stop: parseStopSequences(settings.stop),
  };
}

function applyPresetLocally(preset) {
  if (!preset) return;
  const s = preset.sampling || {};
  if (s.use_model_defaults != null) settings.card = !!s.use_model_defaults;
  else if (s.temperature != null || s.top_p != null || s.top_k != null) settings.card = false;
  if (s.reasoning_effort != null) settings.effort = s.reasoning_effort;
  if (s.temperature != null) settings.temperature = Number(s.temperature);
  if (s.top_p != null) settings.top_p = Number(s.top_p);
  if (s.top_k != null) settings.top_k = Number(s.top_k);
  if (s.min_p != null) settings.min_p = Number(s.min_p);
  if (s.repeat_penalty != null) settings.repeat_penalty = Number(s.repeat_penalty);
  if (s.presence_penalty != null) settings.presence_penalty = Number(s.presence_penalty);
  if (s.frequency_penalty != null) settings.frequency_penalty = Number(s.frequency_penalty);
  if (s.max_tokens !== undefined) settings.max = s.max_tokens == null ? "" : String(s.max_tokens);
  if (s.seed !== undefined) settings.seed = s.seed == null ? "" : String(s.seed);
  if (Array.isArray(s.stop)) settings.stop = s.stop.join("\n");
  if (typeof preset.system_prompt === "string") settings.system = preset.system_prompt;
  saveSettings();
  renderEffort();
  settingsDrawer.refreshIfOpen(true);
}

const modelManager = createModelManager({
  getStatus: () => status,
  getSamplingSettings: getSamplingPayload,
  getSystemPrompt: () => settings.system || "",
  onApplyPresetToLocal: applyPresetLocally,
  onStatusChanged: (fast) => triggerStatusPoll(fast),
  onOpenEngineSettings: () => settingsDrawer.open("engine"),
});

const settingsDrawer = createSettingsDrawer({
  settings,
  saveSettings,
  getStatus: () => status,
  getEffortOptions: effortOptions,
  getChatsCount: () => chats.length,
  onEffortChanged: renderEffort,
  onAppearanceChanged: applyAppearance,
  onMathChanged: () => {
    resetMath();
    renderChat();
  },
  onCtxChanged: renderDockStats,
  onApiKeyChanged: () => {
    keyAsked = false;
    resetStatusFallback();
    triggerStatusPoll(true);
  },
  onSaveIntoPreset: () => modelManager.saveSamplingIntoActivePreset(),
  onEngineApplied: () => triggerStatusPoll(true),
  onExportChats: exportChatsJson,
  onImportChatsClick: () => $("import-input").click(),
  onWipeChats: wipeAllChats,
});

// ------------------------------------------------------------------ consolidated /v1/status polling
let statusTimer = 0;
let statusInflight = false;
let fastPollUntil = 0;

function paintModelPill() {
  const dot = $("model-dot");
  const nameEl = $("model-name");
  const pill = $("model-pill");
  const state = status.state || (status.loaded ? "ready" : "unloaded");

  let dotCls = "dot";
  let label = status.model || "No model loaded";
  let tip = "Switch model or preset";

  if (statusError) {
    if (statusError.code === 401) {
      dotCls = "dot is-warn";
      label = "API key required";
      tip = "HTTP 401 — Click to configure or open Settings > Interface & Data";
    } else {
      dotCls = "dot is-off";
      label = statusError.code >= 500 ? `Server error (${statusError.code})` : "Server unreachable";
      tip = statusError.message || "Could not reach server";
    }
  } else if (state === "loading" || state === "unloading") {
    dotCls = "dot is-busy";
    const lp = status.load_progress;
    const rawPct =
      typeof lp === "number" && Number.isFinite(lp)
        ? lp <= 1
          ? lp * 100
          : lp
        : lp && typeof lp.percent === "number" && Number.isFinite(lp.percent)
        ? lp.percent
        : null;
    const pct = rawPct != null ? ` ${Math.round(rawPct)}%` : "";
    label = `${state === "unloading" ? "Unloading" : "Loading"}${pct}…`;
    tip = (lp && typeof lp === "object" && lp.phase) || label;
  } else if (state === "error") {
    dotCls = "dot is-off";
    label = status.model || "Engine error";
    tip = status.error || "Engine encountered an error";
  } else if (state === "unloaded" || status.loaded === false) {
    dotCls = "dot";
    label = status.model ? `${status.model} (unloaded)` : "Unloaded";
    tip = "Engine unloaded — click to load a model or preset";
  } else if (busy) {
    dotCls = "dot is-busy";
    label = status.model || "SlenderEngine";
    tip = "Generating — click to manage models & presets";
  } else if (status.ok) {
    dotCls = "dot is-on";
    label = status.model || "SlenderEngine";
    const ap = modelManager.getActivePresetName(status.active_preset);
    tip = `${label}${ap ? ` · Preset: ${ap}` : ""} — click to switch model or preset`;
  }

  if (dot.className !== dotCls) dot.className = dotCls;
  if (nameEl.textContent !== label) nameEl.textContent = label;
  pill.title = tip;
}

async function pollStatus() {
  if (statusTimer) {
    clearTimeout(statusTimer);
    statusTimer = 0;
  }
  if (document.hidden || statusInflight) return;
  statusInflight = true;
  try {
    const data = await fetchStatus();
    status = { ...status, ...data, ok: data.ok !== false };
    statusError = null;
    if (status.api_key_required && !keyAsked) {
      promptForApiKey();
    }
    settingsDrawer.syncEngineFromStatus(status);
    modelManager.onStatusUpdate(status);
    settingsDrawer.refreshIfOpen();
  } catch (err) {
    status = { ...status, ok: false };
    statusError = { code: err.status || 0, message: err.message || String(err) };
    if (err.status === 401) promptForApiKey();
  } finally {
    statusInflight = false;
  }
  paintModelPill();
  renderEffort();
  renderDockStats();

  // Fast polling while loading/unloading or right after an engine transition trigger; 5s when idle
  const isTransitioning = status.state === "loading" || status.state === "unloading";
  const delay = isTransitioning ? 750 : Date.now() < fastPollUntil ? 600 : 5000;
  if (!document.hidden) {
    statusTimer = setTimeout(pollStatus, delay);
  }
}

function triggerStatusPoll(immediate = true) {
  if (immediate) fastPollUntil = Date.now() + 6000;
  if (statusTimer) {
    clearTimeout(statusTimer);
    statusTimer = 0;
  }
  if (immediate) {
    if (statusInflight) {
      statusTimer = setTimeout(pollStatus, 200);
    } else {
      pollStatus();
    }
  } else if (!document.hidden) {
    statusTimer = setTimeout(pollStatus, 5000);
  }
}

document.addEventListener("visibilitychange", () => {
  if (!document.hidden) {
    triggerStatusPoll(true);
  } else if (statusTimer) {
    clearTimeout(statusTimer);
    statusTimer = 0;
  }
});

$("model-pill").onclick = () => {
  if (statusError && statusError.code === 401) {
    settingsDrawer.open("interface", "s-key");
  } else {
    modelManager.open("models");
  }
};

// ------------------------------------------------------------------ sidebar: chats & projects
function dateGroup(t) {
  const d = new Date(t);
  const now = new Date();
  const day = (x) => new Date(x.getFullYear(), x.getMonth(), x.getDate()).getTime();
  const diff = Math.round((day(now) - day(d)) / 86400000);
  if (diff <= 0) return "Today";
  if (diff === 1) return "Yesterday";
  if (diff < 7) return "Previous 7 days";
  if (diff < 30) return "Previous 30 days";
  return d.toLocaleDateString(undefined, { month: "long", year: "numeric" });
}

function chatMatches(c, q) {
  if (!q) return true;
  if (c.title.toLowerCase().includes(q)) return true;
  return c.messages.some((m) => (m.text || "").toLowerCase().includes(q));
}

const DRAG = "text/x-slender-chat";
function moveChat(id, projectId) {
  const c = chats.find((x) => x.id === id);
  if (!c || (c.projectId || null) === (projectId || null)) return;
  c.projectId = projectId || null;
  if (projectId) {
    openProjects.add(projectId);
    ls.set("openProjects", [...openProjects]);
  }
  persist(c);
  renderSidebar();
  renderChatHead();
}

function dropTarget(el, projectId) {
  el.addEventListener("dragover", (e) => {
    if (!e.dataTransfer.types.includes(DRAG)) return;
    e.preventDefault();
    e.stopPropagation();
    e.dataTransfer.dropEffect = "move";
    el.classList.add("is-drop");
  });
  el.addEventListener("dragleave", (e) => {
    if (!el.contains(e.relatedTarget)) el.classList.remove("is-drop");
  });
  el.addEventListener("drop", (e) => {
    const id = e.dataTransfer.getData(DRAG);
    if (!id) return;
    e.preventDefault();
    e.stopPropagation();
    el.classList.remove("is-drop");
    moveChat(id, projectId);
  });
}

function chatRow(c) {
  const row = document.createElement("div");
  row.className = `row${chat && c.id === chat.id ? " is-active" : ""}`;
  row.tabIndex = 0;
  row.setAttribute("role", "button");
  row.draggable = true;
  row.dataset.chat = c.id;
  row.innerHTML =
    `${c.pinned ? '<span class="pin-dot" title="Pinned"></span>' : ""}` +
    `<span class="row__title">${esc(c.title)}</span>` +
    `<button class="row__more" type="button" aria-label="Chat options" aria-haspopup="menu" aria-expanded="false">${icon("more", "ico--sm")}</button>`;
  row.onclick = (e) => {
    if (!e.target.closest(".row__more, input")) openChat(c.id);
  };
  row.onkeydown = (e) => {
    if (e.key === "Enter" && e.target === row) openChat(c.id);
  };
  row.ondragstart = (e) => {
    e.dataTransfer.setData(DRAG, c.id);
    e.dataTransfer.effectAllowed = "move";
  };
  row.querySelector(".row__more").onclick = (e) => {
    e.stopPropagation();
    chatMenu(c, e.currentTarget);
  };
  return row;
}

function renderSidebar() {
  const q = searchQuery.trim().toLowerCase();
  const sorted = [...chats].sort((a, b) => b.updated - a.updated);
  const pl = $("project-list");
  pl.replaceChildren();
  const ps = [...projects].sort((a, b) => a.created - b.created);
  if (!ps.length && !q) {
    const e = document.createElement("div");
    e.className = "side-empty";
    e.textContent = "No projects yet. Drag chats onto one to organize.";
    pl.append(e);
  }
  for (const p of ps) {
    const inside = sorted.filter((c) => c.projectId === p.id && chatMatches(c, q));
    if (q && !inside.length && !p.name.toLowerCase().includes(q)) continue;
    const open = openProjects.has(p.id) || (q && inside.length > 0);
    const row = document.createElement("div");
    row.className = "row row--project";
    row.tabIndex = 0;
    row.setAttribute("role", "button");
    row.setAttribute("aria-expanded", String(!!open));
    row.dataset.project = p.id;
    row.title = p.instructions ? `${p.name}: has instructions` : p.name;
    row.innerHTML =
      `${icon(open ? "folder-open" : "folder", "ico--sm")}<span class="row__title">${esc(p.name)}</span>` +
      `<button class="row__more" type="button" aria-label="Project options" aria-haspopup="menu" aria-expanded="false">${icon("more", "ico--sm")}</button>`;
    const toggle = () => {
      if (openProjects.has(p.id)) openProjects.delete(p.id);
      else openProjects.add(p.id);
      ls.set("openProjects", [...openProjects]);
      renderSidebar();
    };
    row.onclick = (e) => {
      if (!e.target.closest(".row__more, input")) toggle();
    };
    row.onkeydown = (e) => {
      if (e.key === "Enter" && e.target === row) toggle();
    };
    row.querySelector(".row__more").onclick = (e) => {
      e.stopPropagation();
      projectMenu(p, e.currentTarget);
    };
    dropTarget(row, p.id);
    pl.append(row);
    if (open) {
      const box = document.createElement("div");
      box.className = "project-chats";
      const add = document.createElement("div");
      add.className = "row";
      add.tabIndex = 0;
      add.setAttribute("role", "button");
      add.innerHTML = `${icon("plus", "ico--sm")}<span class="row__title">New chat in ${esc(p.name)}</span>`;
      add.onclick = () => startChat(p.id);
      add.onkeydown = (e) => {
        if (e.key === "Enter") startChat(p.id);
      };
      box.append(add, ...inside.map(chatRow));
      dropTarget(box, p.id);
      pl.append(box);
    }
  }
  const cl = $("chat-list");
  cl.replaceChildren();
  const loose = sorted.filter((c) => (q ? true : !c.projectId) && chatMatches(c, q));
  const groups = new Map();
  if (q) {
    groups.set(loose.length ? "Results" : "No chats match", loose);
  } else {
    const pinned = loose.filter((c) => c.pinned);
    if (pinned.length) groups.set("Pinned", pinned);
    for (const c of loose.filter((x) => !x.pinned)) {
      const g = dateGroup(c.updated);
      if (!groups.has(g)) groups.set(g, []);
      groups.get(g).push(c);
    }
  }
  if (!q && !loose.length) {
    const h = document.createElement("div");
    h.className = "side-group";
    h.textContent = "Chats";
    const e = document.createElement("div");
    e.className = "side-empty";
    e.textContent = "Your chats will show up here.";
    cl.append(h, e);
  }
  for (const [name, list] of groups) {
    const h = document.createElement("div");
    h.className = "side-group";
    h.textContent = name;
    cl.append(h, ...list.map(chatRow));
  }
}
dropTarget($("chat-list"), null);

// ------------------------------------------------------------------ context menu
let menuFor = null;
function closeMenu() {
  $("ctx-menu").hidden = true;
  if (menuFor) {
    menuFor.setAttribute("aria-expanded", "false");
    menuFor = null;
  }
}
function openMenu(anchor, items) {
  closeMenu();
  const m = $("ctx-menu");
  m.replaceChildren();
  for (const it of items) {
    if (it === "-") {
      m.append(document.createElement("hr"));
      continue;
    }
    if (it.label && !it.run) {
      const l = document.createElement("div");
      l.className = "menu-label";
      l.textContent = it.label;
      m.append(l);
      continue;
    }
    const b = document.createElement("button");
    b.type = "button";
    b.className = `opt${it.danger ? " opt--danger" : ""}`;
    b.setAttribute("role", "menuitem");
    b.innerHTML =
      `${icon(it.icon || "chevron-right", "ico--sm")}<span>${esc(it.text)}</span>` +
      `${it.checked ? `<span class="check" style="visibility:visible;margin-left:auto">${icon("check", "ico--sm")}</span>` : ""}`;
    if (it.disabled) b.disabled = true;
    b.onclick = (e) => {
      e.stopPropagation();
      closeMenu();
      it.run();
    };
    m.append(b);
  }
  m.hidden = false;
  const r = anchor.getBoundingClientRect();
  const mr = m.getBoundingClientRect();
  let x = r.right - mr.width;
  let y = r.bottom + 4;
  if (x < 8) x = Math.min(r.left, innerWidth - mr.width - 8);
  if (y + mr.height > innerHeight - 8) y = Math.max(8, r.top - mr.height - 4);
  m.style.left = `${Math.max(8, x)}px`;
  m.style.top = `${y}px`;
  menuFor = anchor;
  anchor.setAttribute("aria-expanded", "true");
  const first = m.querySelector("button:not(:disabled)");
  if (first) first.focus({ preventScroll: true });
}
document.addEventListener("click", (e) => {
  if (!e.target.closest("#ctx-menu")) closeMenu();
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    closeMenu();
    closeEffort();
  }
});

function renameInline(rowSel, current, commit) {
  const row = document.querySelector(rowSel);
  if (!row) return;
  const title = row.querySelector(".row__title");
  const inp = document.createElement("input");
  inp.className = "rename";
  inp.value = current;
  inp.setAttribute("aria-label", "New name");
  title.replaceWith(inp);
  inp.focus();
  inp.select();
  let done = false;
  const finish = (save) => {
    if (done) return;
    done = true;
    const v = inp.value.trim();
    if (save && v && v !== current) commit(v);
    else renderSidebar();
  };
  inp.onkeydown = (e) => {
    if (e.key === "Enter") finish(true);
    if (e.key === "Escape") finish(false);
    e.stopPropagation();
  };
  inp.onblur = () => finish(true);
  inp.onclick = (e) => e.stopPropagation();
}

function chatMarkdown(c) {
  const out = [`# ${c.title}`, ""];
  for (const m of c.messages) {
    out.push(m.role === "user" ? "**You:**" : "**Assistant:**", "", m.role === "user" ? userText(m) : m.text || "", "");
  }
  return out.join("\n");
}

function chatMenu(c, anchor) {
  const items = [
    {
      text: "Rename",
      icon: "rename",
      run: () =>
        renameInline(`[data-chat="${c.id}"]`, c.title, (v) => {
          c.title = v;
          persist(c);
          renderSidebar();
        }),
    },
    {
      text: c.pinned ? "Unpin" : "Pin",
      icon: "pin",
      run: () => {
        c.pinned = !c.pinned;
        persist(c);
        renderSidebar();
      },
    },
    {
      text: "Export as Markdown",
      icon: "download",
      run: () =>
        download(
          `${c.title.replace(/[\\/:*?"<>|]+/g, " ").slice(0, 60) || "chat"}.md`,
          chatMarkdown(c),
          "text/markdown"
        ),
    },
  ];
  if (projects.length) {
    items.push("-", { label: "Move to project" });
    for (const p of projects) {
      items.push({ text: p.name, icon: "folder", checked: c.projectId === p.id, run: () => moveChat(c.id, p.id) });
    }
    if (c.projectId) items.push({ text: "Out of project", icon: "move", run: () => moveChat(c.id, null) });
  }
  items.push("-", { text: "Delete", icon: "trash", danger: true, run: () => deleteChat(c) });
  openMenu(anchor, items);
}

function deleteChat(c) {
  if (busy && busy.chat === c) stopGeneration();
  chats = chats.filter((x) => x !== c);
  store.deleteChat(c.id);
  if (chat === c) startChat(c.projectId);
  renderSidebar();
  toast("Chat deleted", "", {
    ms: 6000,
    action: {
      label: "Undo",
      run: () => {
        chats.push(c);
        store.putChat(c);
        renderSidebar();
      },
    },
  });
}

function projectMenu(p, anchor) {
  openMenu(anchor, [
    { text: "New chat here", icon: "plus", run: () => startChat(p.id) },
    { text: "Edit project…", icon: "rename", run: () => projectDialog(p) },
    "-",
    { text: "Delete project", icon: "trash", danger: true, run: () => deleteProject(p) },
  ]);
}

function deleteProject(p) {
  const inside = chats.filter((c) => c.projectId === p.id);
  const note = inside.length ? `\n\nIts ${inside.length} chat${inside.length > 1 ? "s" : ""} will move to your chat list.` : "";
  if (!confirm(`Delete project "${p.name}"?${note}`)) return;
  for (const c of inside) {
    c.projectId = null;
    store.putChat(c);
  }
  if (chat && chat.projectId === p.id) chat.projectId = null;
  projects = projects.filter((x) => x !== p);
  store.deleteProject(p.id);
  renderSidebar();
  renderChatHead();
}

let projectEditing = undefined;
function projectDialog(p) {
  projectEditing = p || null;
  $("proj-title").textContent = p ? "Project" : "New project";
  $("proj-name").value = p ? p.name : "";
  $("proj-instr").value = p ? p.instructions || "" : "";
  $("proj-dialog").showModal();
  $("proj-name").focus();
}
function saveProject() {
  const p = projectEditing;
  projectEditing = undefined;
  if (p === undefined) return;
  const name = $("proj-name").value.trim() || "Untitled project";
  const instructions = $("proj-instr").value.trim();
  if (p) {
    p.name = name;
    p.instructions = instructions;
    store.putProject(p);
  } else {
    const np = { id: uid(), name, instructions, created: Date.now() };
    projects.push(np);
    store.putProject(np);
    openProjects.add(np.id);
    ls.set("openProjects", [...openProjects]);
  }
  renderSidebar();
  renderChatHead();
}
for (const b of $("proj-dialog").querySelectorAll("[data-close]")) {
  b.onclick = () => {
    projectEditing = undefined;
    $("proj-dialog").close();
  };
}
let projMouseDownOnBackdrop = false;
$("proj-dialog").addEventListener("mousedown", (e) => {
  projMouseDownOnBackdrop = e.target === $("proj-dialog");
});
$("proj-dialog").addEventListener("click", (e) => {
  if (e.target === $("proj-dialog") && projMouseDownOnBackdrop) {
    projectEditing = undefined;
    $("proj-dialog").close();
  }
  projMouseDownOnBackdrop = false;
});
$("proj-form").addEventListener("submit", (e) => {
  const v = e.submitter ? e.submitter.value : "save";
  if (v === "save") saveProject();
  else projectEditing = undefined;
});

// ------------------------------------------------------------------ opening chats
function startChat(projectId = null) {
  chat = newChat(projectId);
  ls.set("current", null);
  attachments = [];
  renderAttachments();
  renderChat();
  renderSidebar();
  closeSideOnMobile();
  showTab("chat");
  $("input").focus();
}
function openChat(id) {
  const c = chats.find((x) => x.id === id);
  if (!c) return;
  chat = c;
  ls.set("current", c.id);
  renderChat();
  renderSidebar();
  closeSideOnMobile();
  showTab("chat");
}

// ------------------------------------------------------------------ message rendering
function renderChatHead() {
  const p = projectOf(chat);
  $("chat-head").hidden = !p;
  if (p) $("chat-head-project").innerHTML = `${icon("folder", "ico--sm")}<span>${esc(p.name)}</span>`;
}

function hydrateImageNode(imgEl, imgRef) {
  const cached = imgRef.url || store.getCachedBlob(imgRef.hash);
  if (cached) {
    imgEl.src = cached;
    return;
  }
  if (imgRef.hash) {
    store.getBlob(imgRef.hash).then((url) => {
      if (url && imgEl.isConnected) imgEl.src = url;
    });
  }
}

function userMsgEl(m, idx) {
  const el = document.createElement("div");
  el.className = "msg msg--user";

  const imgs = m.images || [];
  const files = m.files || [];
  if (imgs.length || files.length) {
    const fbox = document.createElement("div");
    fbox.className = "files";
    for (const imgRef of imgs) {
      const im = document.createElement("img");
      im.alt = imgRef.name || "image";
      im.loading = "lazy";
      im.decoding = "async";
      hydrateImageNode(im, imgRef);
      fbox.append(im);
    }
    for (const f of files) {
      const chip = document.createElement("span");
      chip.className = "chip";
      chip.title = f.name;
      chip.innerHTML = `${icon("file", "ico--sm")}<span>${esc(f.name)}</span>`;
      fbox.append(chip);
    }
    el.append(fbox);
  }

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  if (m.text) {
    bubble.textContent = m.text;
    el.append(bubble);
  }

  const actions = document.createElement("div");
  actions.className = "msg__actions";
  actions.innerHTML =
    `<button class="icon-btn" type="button" data-act="edit" aria-label="Edit and resend" title="Edit and resend">${icon("edit")}</button>` +
    `<button class="icon-btn" type="button" data-act="copy" aria-label="Copy message" title="Copy">${icon("copy")}</button>`;
  el.append(actions);

  actions.querySelector('[data-act="copy"]').onclick = (e) => copyText(m.text || "", e.currentTarget);
  actions.querySelector('[data-act="edit"]').onclick = () => startInlineEdit(el, m, idx);
  return el;
}

function startInlineEdit(el, m, idx) {
  if (busy) {
    toast("Stop current generation first", "", { kind: "error" });
    return;
  }
  const bubble = el.querySelector(".bubble");
  const actions = el.querySelector(".msg__actions");
  if (actions) actions.hidden = true;

  const editor = document.createElement("div");
  editor.className = "msg-edit";
  editor.innerHTML =
    `<textarea class="msg-edit__input" rows="3" aria-label="Edit message"></textarea>` +
    `<div class="msg-edit__bar">` +
    `<button type="button" class="btn btn--sm" data-edit-cancel>Cancel</button>` +
    `<button type="button" class="btn btn--primary btn--sm" data-edit-send>Save &amp; Resend</button>` +
    `</div>`;
  const ta = editor.querySelector("textarea");
  ta.value = m.text || "";
  if (bubble) bubble.replaceWith(editor);
  else el.insertBefore(editor, actions);

  const autosizeEdit = () => {
    ta.style.height = "auto";
    ta.style.height = `${Math.min(ta.scrollHeight, 320)}px`;
  };
  autosizeEdit();
  ta.addEventListener("input", autosizeEdit);
  ta.focus();
  ta.setSelectionRange(ta.value.length, ta.value.length);

  const cancel = () => renderChat({ preserveScroll: true });
  const commit = () => {
    const nextText = ta.value.trim();
    if (!nextText && !(m.images && m.images.length) && !(m.files && m.files.length)) {
      toast("Message cannot be empty", "", { kind: "error" });
      return;
    }
    m.text = nextText;
    m.time = Date.now();
    // Truncate everything after this edited user message (and clear stale summary if past it)
    chat.messages.splice(idx + 1);
    if (chat.summary && chat.summary.upTo > idx) delete chat.summary;
    delete chat.ctx;
    if (idx === 0) chat.title = titleFrom(nextText || chat.title);
    persist(chat);
    generateReply(chat);
  };

  editor.querySelector("[data-edit-cancel]").onclick = cancel;
  editor.querySelector("[data-edit-send]").onclick = commit;
  ta.addEventListener("keydown", (e) => {
    if (e.key === "Escape") cancel();
    else if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
      e.preventDefault();
      commit();
    }
  });
}

function assistantMsgEl(m, isLast) {
  const el = document.createElement("div");
  el.className = `msg msg--assistant${isLast ? " msg--last" : ""}`;
  el.innerHTML =
    `<div class="think" data-open="false" hidden>` +
    `<div class="think__head" role="button" tabindex="0" aria-expanded="false">` +
    `${icon("brain", "ico--sm")}<span class="think__label"></span>` +
    `<button class="icon-btn icon-btn--sm think__copy" type="button" data-copy-think aria-label="Copy reasoning" title="Copy reasoning">${icon("copy", "ico--sm")}</button>` +
    `${icon("chevron-down", "ico--sm chev")}` +
    `</div>` +
    `<div class="think__wrap"><div class="think__inner"><div class="think__body"></div></div></div>` +
    `</div>` +
    `<div class="answer"></div>` +
    `<div class="msg__error" hidden><span class="msg__error-text"></span><button type="button" class="btn btn--sm msg__retry-inline" data-act="retry">${icon("refresh", "ico--sm")}<span>Retry</span></button></div>` +
    `<div class="msg__foot"><div class="msg__actions">` +
    `<button class="icon-btn" type="button" data-act="copy" aria-label="Copy answer" title="Copy">${icon("copy")}</button>` +
    `<button class="icon-btn" type="button" data-act="regen" aria-label="Regenerate answer" title="Regenerate">${icon("refresh")}</button>` +
    `<button class="btn btn--sm msg__retry-btn" type="button" data-act="retry-stopped" hidden>${icon("refresh", "ico--sm")}<span>Retry</span></button>` +
    `</div><span class="msg__meta"></span></div>`;

  const thinkBox = el.querySelector(".think");
  const thinkHead = thinkBox.querySelector(".think__head");
  const toggleThink = () => {
    const next = thinkBox.dataset.open !== "true";
    m.thinkOpen = next;
    m.thinkPinned = true;
    setThinkOpen(el, thinkBox, next, false);
    if (next) {
      el._th = { len: -1, live: [], n: 0 };
      updateAssistant(el, m, !!(busy && busy.msg === m));
    }
  };
  thinkHead.onclick = (e) => {
    if (e.target.closest("[data-copy-think]")) return;
    toggleThink();
  };
  thinkHead.onkeydown = (e) => {
    if ((e.key === "Enter" || e.key === " ") && !e.target.closest("[data-copy-think]")) {
      e.preventDefault();
      toggleThink();
    }
  };
  thinkHead.querySelector("[data-copy-think]").onclick = (e) => {
    e.stopPropagation();
    copyText(m.reasoning || "", e.currentTarget);
  };

  el.querySelector('[data-act="copy"]').onclick = (e) => copyText(m.text || "", e.currentTarget);
  el.querySelector('[data-act="regen"]').onclick = () => regenerate(m);
  el.querySelector('[data-act="retry"]').onclick = () => retryAssistant(m);
  el.querySelector('[data-act="retry-stopped"]').onclick = () => retryAssistant(m);
  el.querySelector(".answer").addEventListener("click", (e) => {
    const b = e.target.closest("[data-copy-code]");
    if (b) copyText(b.closest(".code").querySelector("pre").textContent, b);
    const t = e.target.closest(".tool > summary");
    if (t) {
      e.preventDefault();
      const tool = (m.tools || [])[+t.parentElement.dataset.tool];
      if (tool) {
        tool.open = !tool.open;
        el._full = null;
        updateAssistant(el, m, !!(busy && busy.msg === m));
      }
    }
  });

  el._twA = newTypingState(Infinity);
  el._th = { len: -1, live: [], n: 0 };
  return el;
}

function setThinkOpen(msgEl, thinkBox, open, smoothCompensate = false) {
  const wasOpen = thinkBox.dataset.open === "true";
  if (wasOpen === open) return;
  const thread = $("thread");
  const prevHeight = smoothCompensate && wasOpen && !open ? thinkBox.getBoundingClientRect().height : 0;
  thinkBox.dataset.open = String(open);
  thinkBox.querySelector(".think__head").setAttribute("aria-expanded", String(open));
  if (smoothCompensate && prevHeight > 44 && !stick && thread) {
    // Keep viewport steady when auto-collapsing thinking while scrolled up
    const delta = prevHeight - 40;
    if (delta > 0) thread.scrollTop = Math.max(0, thread.scrollTop - delta);
  }
}

function toolHtml(t, k) {
  const args = t.arguments == null ? "" : typeof t.arguments === "string" ? t.arguments : JSON.stringify(t.arguments, null, 2);
  let body = "";
  if (t.open) {
    body = `<pre>${esc(args || "(being written)")}</pre>`;
    if (t.result != null) body += `<pre>${esc(t.result)}</pre>`;
  }
  return (
    `<details class="tool" data-tool="${k}" data-state="${esc(t.state || "done")}"${t.open ? " open" : ""}>` +
    `<summary>${icon("tool", "ico--sm")}<span class="tool__name">${esc(t.name || "tool")}</span>` +
    `<span class="tool__state">${esc(t.state || "call")}</span></summary>${body}</details>`
  );
}

function textHtml(text) {
  return settings.math ? mathMarkdown(text, markdown) : markdown(text);
}
function hydrate(node) {
  if (settings.math) hydrateMath(node);
}
function answerHtml(m) {
  if (!m.tools || !m.tools.length) return textHtml(m.text || "");
  let html = "";
  let pos = 0;
  m.tools.forEach((t, k) => {
    const at = Math.min(Math.max(t.at || 0, pos), (m.text || "").length);
    if (at > pos) html += textHtml(m.text.slice(pos, at));
    pos = at;
    html += toolHtml(t, k);
  });
  return html + textHtml((m.text || "").slice(pos));
}

function safeCut(text, from) {
  let i = from;
  let fenceChar = "";
  let fenceLen = 0;
  let math = false;
  let best = -1;
  while (i < text.length) {
    const nl = text.indexOf("\n", i);
    if (nl < 0) break;
    const line = text.slice(i, nl);
    const fm = line.match(/^\s{0,3}(`{3,}|~{3,})(.*)$/);
    if (fm) {
      if (!fenceChar) {
        if (!(fm[1][0] === "`" && fm[2].includes("`"))) {
          fenceChar = fm[1][0];
          fenceLen = fm[1].length;
        }
      } else if (fm[1][0] === fenceChar && fm[1].length >= fenceLen && !fm[2].trim()) {
        fenceChar = "";
        fenceLen = 0;
      }
    } else if (!fenceChar && (line.match(/\$\$/g) || []).length % 2) {
      math = !math;
    }
    if (!fenceChar && !math && !line.trim() && i > from) best = nl + 1;
    i = nl + 1;
  }
  return best;
}

const SETTLE_MS = 650;
function paintAnswer(el, m, streaming, animate) {
  const answer = el.querySelector(".answer");
  if (m.tools && m.tools.length) {
    const html = answerHtml(m);
    if (html !== el._full) {
      el._inc = null;
      answer.innerHTML = html;
      el._full = html;
      applyTyping(answer, el._twA, animate);
      hydrate(answer);
    }
    return;
  }
  let st = el._inc;
  if (!st) {
    answer.innerHTML = '<div class="ans-part"></div><div class="ans-part"></div>';
    st = el._inc = { settled: 0, cuts: [], tail: null, done: answer.firstChild, live: answer.lastChild };
    el._full = null;
  }
  const text = m.text || "";
  if (streaming) {
    const now = performance.now();
    const cut = safeCut(text, st.settled);
    if (cut > st.settled && (!st.cuts.length || cut > st.cuts[st.cuts.length - 1].pos)) {
      st.cuts.push({ pos: cut, t: now });
    }
    let edge = -1;
    while (st.cuts.length && now - st.cuts[0].t > SETTLE_MS) edge = st.cuts.shift().pos;
    if (edge > st.settled) {
      const part = document.createElement("div");
      part.className = "ans-chunk";
      part.innerHTML = textHtml(text.slice(st.settled, edge));
      shiftTyping(el._twA, textLength(part));
      st.done.append(part);
      hydrate(part);
      st.settled = edge;
      st.tail = null;
    }
  }
  const html = textHtml(text.slice(st.settled));
  if (html !== st.tail) {
    st.live.innerHTML = html;
    st.tail = html;
    applyTyping(st.live, el._twA, animate);
    hydrate(st.live);
  }
}

function paintThinking(el, m, streaming, animate) {
  const thinkBox = el.querySelector(".think");
  if (!m.reasoning) {
    thinkBox.hidden = true;
    return;
  }
  thinkBox.hidden = false;
  const live = streaming && !m.text;
  const label = thinkBox.querySelector(".think__label");
  label.classList.toggle("is-live", live);

  let want = "Thoughts";
  if (live) {
    const secs = m._thinkStart ? (performance.now() - m._thinkStart) / 1000 : 0;
    want = secs >= 0.1 ? `Thinking… ${fmt(secs, 1)} s` : "Thinking…";
  } else if (m.thinkSecs != null) {
    want = `Thought for ${m.thinkSecs < 10 ? fmt(m.thinkSecs, 1) : fmt(m.thinkSecs, 0)} s`;
  }
  if (label.textContent !== want) label.textContent = want;

  // Determine open state: respect user pin, otherwise open while live if settings.thinkOpen,
  // and smoothly auto-collapse when answer starts if settings.thinkAutoCollapse is enabled.
  let wantOpen;
  if (m.thinkPinned) {
    wantOpen = !!m.thinkOpen;
  } else if (live) {
    wantOpen = !!settings.thinkOpen;
  } else if (m.thinkOpen != null) {
    wantOpen = !!m.thinkOpen;
  } else {
    wantOpen = !settings.thinkAutoCollapse && !!settings.thinkOpen;
  }

  const wasOpen = thinkBox.dataset.open === "true";
  if (wasOpen !== wantOpen) {
    setThinkOpen(el, thinkBox, wantOpen, !wantOpen && streaming);
    if (wantOpen) el._th = { len: -1, live: [], n: 0 };
  }
  if (!wantOpen) return;

  const body = thinkBox.querySelector(".think__body");
  const th = el._th;
  const follow = body.scrollHeight - body.scrollTop - body.clientHeight < 30;
  if (th.len < 0 || m.reasoning.length < th.len) {
    body.textContent = m.reasoning;
    th.len = m.reasoning.length;
    th.live = [];
  } else if (m.reasoning.length > th.len) {
    const chunk = m.reasoning.slice(th.len);
    th.len = m.reasoning.length;
    if (animate) {
      const now = performance.now();
      const frag = document.createDocumentFragment();
      for (const part of chunk.split(/(\s+)/)) {
        if (!part) continue;
        if (/^\s+$/.test(part)) {
          frag.append(part);
          continue;
        }
        const s = document.createElement("span");
        s.className = "tw";
        s.textContent = part;
        frag.append(s);
        th.live.push({ s, t: now });
      }
      body.append(frag);
    } else {
      body.append(chunk);
    }
  }
  const old = performance.now() - TYPING_LIFE;
  while (th.live.length && th.live[0].t < old) {
    const x = th.live.shift();
    x.s.replaceWith(x.s.textContent);
  }
  if (++th.n % 400 === 0) body.normalize();
  if (follow) body.scrollTop = body.scrollHeight;
}

function updateAssistant(el, m, streaming) {
  const animate = !!settings.typing;
  paintThinking(el, m, streaming, animate);
  const answer = el.querySelector(".answer");
  if (streaming && !m.text && !m.reasoning && !(m.tools || []).length) {
    if (!answer.querySelector(".wait")) {
      answer.innerHTML = '<span class="wait" aria-label="Waiting for answer"><i></i><i></i><i></i></span>';
      el._inc = null;
      el._full = null;
    }
  } else {
    paintAnswer(el, m, streaming, animate);
  }
  const errBox = el.querySelector(".msg__error");
  errBox.hidden = !m.error;
  if (m.error) {
    const txt = errBox.querySelector(".msg__error-text");
    if (txt.textContent !== m.error) txt.textContent = m.error;
  }
  const retryStopped = el.querySelector('[data-act="retry-stopped"]');
  if (retryStopped) retryStopped.hidden = !(m.stopped && !m.error && !streaming);

  const meta = el.querySelector(".msg__foot .msg__meta");
  if (meta.textContent !== (m.meta || "")) meta.textContent = m.meta || "";
  el.querySelector(".msg__foot").hidden = streaming;
}

const elOf = new WeakMap();

function summaryEl(c, live) {
  const d = document.createElement("details");
  d.className = `summary${live ? " summary--busy" : ""}`;
  if (live) {
    d.innerHTML = `<summary>${icon("compress", "ico--sm")}<span>Compacting: summarizing earlier messages…</span></summary>`;
    return d;
  }
  const s = c.summary;
  d.innerHTML =
    `<summary>${icon("compress", "ico--sm")}<span>Earlier messages summarized for the model` +
    `${s.tokensBefore ? ` (about ${fmt(s.tokensBefore)} tokens before)` : ""}</span>` +
    `${icon("chevron-down", "ico--sm chev")}</summary><div class="summary__body"></div>`;
  d.querySelector(".summary__body").textContent = s.text;
  return d;
}

function renderChat({ preserveScroll = false } = {}) {
  const prevTop = preserveScroll ? thread.scrollTop : 0;
  const prevStick = stick;
  const box = $("messages");
  box.replaceChildren();
  const msgs = chat.messages;
  $("view-chat").classList.toggle("is-empty", !msgs.length);
  renderChatHead();
  const lastAssistant = msgs.length && msgs[msgs.length - 1].role === "assistant" ? msgs[msgs.length - 1] : null;
  const upTo = chat.summary ? chat.summary.upTo : 0;
  const frag = document.createDocumentFragment();
  msgs.forEach((m, i) => {
    if (i === upTo && chat.summary) frag.append(summaryEl(chat, false));
    let el;
    if (m.role === "user") {
      el = userMsgEl(m, i);
    } else {
      const isLast = m === lastAssistant;
      el = assistantMsgEl(m, isLast);
      el.querySelector('[data-act="regen"]').hidden = !isLast;
      elOf.set(m, el);
      updateAssistant(el, m, !!(busy && busy.msg === m));
    }
    if (i < upTo) el.classList.add("msg--archived");
    frag.append(el);
  });
  if (chat.summary && upTo >= msgs.length) frag.append(summaryEl(chat, false));
  if (busy && busy.compacting && busy.chat === chat) frag.append(summaryEl(chat, true));
  box.append(frag);
  setBusyUi();
  renderDockStats();
  if (preserveScroll) {
    thread.scrollTop = prevTop;
    lastScrollTop = thread.scrollTop;
    stick = prevStick;
    updateJumpBtn();
  } else {
    stick = true;
    scrollDown(true);
  }
}

// ------------------------------------------------------------------ scrolling
let stick = true;
let jumpingToBottom = false;
let jumpFallbackTimer = 0;
let lastScrollTop = 0;
let touchStartY = null;
const thread = $("thread");

function updateJumpBtn() {
  $("jump").hidden = stick || !chat || !chat.messages.length;
}

thread.addEventListener(
  "wheel",
  (e) => {
    if (e.deltaY < 0) {
      jumpingToBottom = false;
      if (jumpFallbackTimer) {
        clearTimeout(jumpFallbackTimer);
        jumpFallbackTimer = 0;
      }
      if (stick) {
        stick = false;
        updateJumpBtn();
      }
    }
  },
  { passive: true }
);

thread.addEventListener(
  "touchstart",
  (e) => {
    if (e.touches && e.touches.length) {
      touchStartY = e.touches[0].clientY;
    }
  },
  { passive: true }
);

thread.addEventListener(
  "touchmove",
  (e) => {
    if (touchStartY != null && e.touches && e.touches.length) {
      const dy = e.touches[0].clientY - touchStartY;
      // Swiping down pulls older content into view (scrolling upward)
      if (dy > 4) {
        jumpingToBottom = false;
        if (jumpFallbackTimer) {
          clearTimeout(jumpFallbackTimer);
          jumpFallbackTimer = 0;
        }
        if (stick) {
          stick = false;
          updateJumpBtn();
        }
      }
      touchStartY = e.touches[0].clientY;
    }
  },
  { passive: true }
);

thread.addEventListener(
  "touchend",
  () => {
    touchStartY = null;
  },
  { passive: true }
);

thread.addEventListener(
  "scroll",
  () => {
    const st = thread.scrollTop;
    const dist = thread.scrollHeight - st - thread.clientHeight;
    const scrolledDown = st >= lastScrollTop;
    lastScrollTop = st;
    if (jumpingToBottom) {
      if (dist < 24) {
        jumpingToBottom = false;
        if (jumpFallbackTimer) {
          clearTimeout(jumpFallbackTimer);
          jumpFallbackTimer = 0;
        }
        stick = true;
      }
      updateJumpBtn();
      return;
    }
    if (dist < 24 && scrolledDown) {
      stick = true;
    } else if (dist >= 24 && !scrolledDown) {
      stick = false;
    }
    updateJumpBtn();
  },
  { passive: true }
);

function scrollDown(force) {
  if (force) {
    jumpingToBottom = false;
    if (jumpFallbackTimer) {
      clearTimeout(jumpFallbackTimer);
      jumpFallbackTimer = 0;
    }
    stick = true;
  }
  if (force || stick) {
    thread.scrollTop = thread.scrollHeight;
    lastScrollTop = thread.scrollTop;
    updateJumpBtn();
  }
}

$("jump").onclick = () => {
  stick = true;
  jumpingToBottom = true;
  updateJumpBtn();
  thread.scrollTo({ top: thread.scrollHeight, behavior: "smooth" });
  if (jumpFallbackTimer) clearTimeout(jumpFallbackTimer);
  jumpFallbackTimer = setTimeout(() => {
    jumpFallbackTimer = 0;
    if (jumpingToBottom) {
      jumpingToBottom = false;
      if (stick) {
        thread.scrollTop = thread.scrollHeight;
        lastScrollTop = thread.scrollTop;
      }
      updateJumpBtn();
    }
  }, 700);
};

// ------------------------------------------------------------------ API message preparation
const TEXT_EXT =
  /\.(txt|md|markdown|rst|tex|py|pyi|js|mjs|cjs|ts|tsx|jsx|vue|svelte|json|jsonl|csv|tsv|log|ya?ml|toml|ini|cfg|conf|env|xml|html?|css|scss|less|c|cc|cpp|cxx|h|hh|hpp|cu|cuh|rs|go|java|kt|kts|swift|rb|php|pl|lua|r|jl|scala|sql|sh|bash|zsh|fish|ps1|psm1|bat|cmd|diff|patch|gradle|cmake|mk|dockerfile|gitignore|proto|graphql)$/i;

function fileBlock(f) {
  const longest = Math.max(2, ...(f.text.match(/`+/g) || []).map((s) => s.length));
  const fence = "`".repeat(longest + 1);
  return `File: ${f.name}\n${fence}\n${f.text}\n${fence}`;
}

function userText(m) {
  return [m.text, ...(m.files || []).filter((f) => f.text != null).map(fileBlock)].filter(Boolean).join("\n\n");
}

function systemText(c) {
  const p = projectOf(c);
  const parts = [(settings.system || "").trim()];
  if (p && p.instructions) parts.push(`Instructions for this project (${p.name}):\n${p.instructions.trim()}`);
  if (c.summary) parts.push(`Summary of the earlier part of this conversation (compacted):\n${c.summary.text}`);
  return parts.filter(Boolean).join("\n\n");
}

async function apiMessages(c, current) {
  const out = [];
  const sys = systemText(c);
  if (sys) out.push({ role: "system", content: sys });
  const from = c.summary ? c.summary.upTo : 0;
  for (let i = 0; i < c.messages.length; i++) {
    const m = c.messages[i];
    if (i < from || m === current) continue;
    if (m.role === "user") {
      const text = userText(m);
      const imgs = [];
      for (const imgRef of m.images || []) {
        const url = await store.resolveImageUrl(imgRef);
        if (url) imgs.push(url);
      }
      if (imgs.length) {
        const content = [];
        if (text) content.push({ type: "text", text });
        for (const url of imgs) content.push({ type: "image_url", image_url: { url } });
        out.push({ role: "user", content });
      } else {
        out.push({ role: "user", content: text });
      }
    } else {
      const msg = { role: "assistant", content: m.text || "" };
      if (!m.text && m.reasoning) msg.reasoning_content = m.reasoning;
      out.push(msg);
    }
  }
  return out;
}

function parseStopSequences(raw) {
  if (!raw || !String(raw).trim()) return [];
  return String(raw)
    .split(/\r?\n|,/)
    .map((s) => s.trim())
    .filter(Boolean)
    .slice(0, 8);
}

// ------------------------------------------------------------------ live dock speed & single context meter
let liveDecodeTokS = null;
let liveGenTokens = 0;
let lastDecodeTokS = null;

function ctxTokens(c) {
  if (!c || !c.messages.length) return 0;
  if (c.ctx && c.ctx.tokens) return c.ctx.tokens;
  return (
    estTokens(systemText(c)) +
    c.messages.reduce((n, m) => n + estTokens(m.role === "user" ? userText(m) : m.text), 0)
  );
}

function fmtDockSpeed(v) {
  if (v == null || !Number.isFinite(v) || v <= 0) return "– tok/s";
  return `${v >= 100 ? Math.round(v) : fmt(v, 1)} tok/s`;
}

function renderDockStats() {
  const speedEl = $("dock-speed");
  const speedVal = $("dock-speed-val");
  const ctxEl = $("dock-ctx");
  const ctxVal = $("dock-ctx-val");
  const ctxFill = $("dock-ctx-fill");
  if (!speedEl || !ctxEl) return;

  // Fixed: busy.chatId is set cleanly to c.id; never light .is-live with previous turn's lastTokS during prefill!
  const isBusyHere = !!(busy && chat && busy.chatId === chat.id);
  if (isBusyHere) {
    if (liveDecodeTokS != null && liveDecodeTokS > 0) {
      speedVal.textContent = fmtDockSpeed(liveDecodeTokS);
      speedEl.classList.add("is-live");
      speedEl.title = `Live decode: ${fmt(liveDecodeTokS, 1)} tok/s (click to open Analytics)`;
    } else {
      speedVal.textContent = busy.compacting ? "compacting…" : "reading…";
      speedEl.classList.remove("is-live");
      speedEl.title = busy.compacting
        ? "Compacting conversation (click to open Analytics)"
        : "Reading prompt (click to open Analytics)";
    }
  } else {
    const tokS = chat && chat.lastTokS != null ? chat.lastTokS : lastDecodeTokS;
    speedVal.textContent = fmtDockSpeed(tokS);
    speedEl.classList.remove("is-live");
    speedEl.title = tokS
      ? `Last decode: ${fmt(tokS, 1)} tok/s (click to open Analytics)`
      : "Decode speed (click to open Analytics)";
  }

  const max = getMaxContext();
  const native = getNativeContext();
  const baseUsed = ctxTokens(chat);
  const used = baseUsed + (isBusyHere ? liveGenTokens : 0);
  const pct = max && used ? Math.min(100, (used / max) * 100) : 0;
  const pctText = pct > 0 && pct < 1 ? "<1%" : `${Math.round(pct)}%`;
  ctxVal.textContent = max ? pctText : "–";
  ctxFill.style.strokeDashoffset = String(37.7 * (1 - pct / 100));
  ctxEl.classList.toggle("is-warn", pct >= settings.compactAt - 10 && pct < settings.compactAt);
  ctxEl.classList.toggle("is-full", pct >= settings.compactAt);
  const nativeNote = native && native !== max ? ` (native ${fmt(native)})` : "";
  ctxEl.title = max
    ? `Context: ~${fmt(used)} of ${fmt(max)} tokens${nativeNote} (${fmt(pct, pct < 10 ? 1 : 0)}%) — click to compact`
    : "Context usage";
}

function openCtxMenu(anchor) {
  const used = ctxTokens(chat);
  const max = getMaxContext();
  const native = getNativeContext();
  const nativeNote = native && native !== max ? ` (native ${fmt(native)})` : "";
  openMenu(anchor, [
    { label: max ? `~${fmt(used)} of ${fmt(max)} tokens${nativeNote}` : "Context" },
    {
      text: "Compact now",
      icon: "compress",
      disabled: !!busy || !chat || chat.messages.length < 2,
      run: () => compact(chat, "manual"),
    },
    {
      text: settings.autoCompact ? `Auto-compacts at ${settings.compactAt}%` : "Auto-compaction is off",
      icon: "settings",
      run: () => settingsDrawer.open("interface"),
    },
  ]);
}
$("dock-ctx").onclick = (e) => {
  e.stopPropagation();
  openCtxMenu(e.currentTarget);
};
$("dock-speed").onclick = () => showTab("analytics");

// ------------------------------------------------------------------ compaction
const SUMMARY_PROMPT =
  "You compress a conversation so it can continue in a smaller context. Write a dense summary of everything " +
  "the assistant needs to continue well: the user's goals, preferences and constraints; facts, numbers, names and decisions; " +
  "code, commands and file names (keep exact identifiers and short essential snippets); " +
  "what was being worked on last and what is still open. Use short bullet points under clear headings. No preamble.";

function transcript(c, from, to) {
  const cap = (s, n) => (s.length > n ? s.slice(0, n) + `\n[... ${fmt(s.length - n)} more chars]` : s);
  const out = [];
  for (let i = from; i < to; i++) {
    const m = c.messages[i];
    if (m.role === "user") out.push(`User: ${cap(userText(m), 6000)}`);
    else out.push(`Assistant: ${cap(m.text || "", 6000)}`);
  }
  return out.join("\n\n");
}

async function compact(c, why) {
  if (busy) return false;
  const max = getMaxContext() || 32768;
  const msgs = c.messages;
  const from = c.summary ? c.summary.upTo : 0;
  const users = msgs.map((m, i) => (m.role === "user" && i >= from ? i : -1)).filter((i) => i >= 0);
  let keepFrom = msgs.length;
  let kept = 0;
  for (let j = users.length - 1; j >= 0 && kept < 2; j--) {
    const tok = msgs
      .slice(users[j])
      .reduce((n, m) => n + estTokens(m.role === "user" ? userText(m) : m.text), 0);
    if (tok > 0.3 * max) break;
    keepFrom = users[j];
    kept++;
  }
  if (keepFrom <= from) keepFrom = msgs.length;
  if (keepFrom <= from) {
    toast("Nothing to compact yet");
    return false;
  }
  let text = transcript(c, from, keepFrom);
  const room = Math.floor(0.55 * max * 3.6);
  if (text.length > room) {
    text = "[... oldest part omitted; earlier summary covers it]\n\n" + text.slice(text.length - room);
  }
  const prompt = (c.summary ? `Summary so far:\n${c.summary.text}\n\n` : "") + `Conversation to add:\n\n${text}`;
  const controller = new AbortController();
  const requestId = uid();
  busy = { requestId, controller, msg: null, chat: c, chatId: c.id, compacting: true };
  if (chat === c) renderChat();
  const before = ctxTokens(c);
  let summary = "";
  try {
    const j = await completeChat(
      {
        model: status.model || "slender",
        stream: false,
        reasoning_effort: "none",
        max_tokens: 1500,
        messages: [
          { role: "system", content: SUMMARY_PROMPT },
          { role: "user", content: prompt },
        ],
      },
      { signal: controller.signal }
    );
    summary = ((j.choices && j.choices[0] && j.choices[0].message && j.choices[0].message.content) || "").trim();
    if (!summary) throw new Error("The model returned an empty summary.");
  } catch (e) {
    if (e.name !== "AbortError") toast("Compaction failed", e.message || String(e), { kind: "error", ms: 7000 });
    return false;
  } finally {
    busy = null;
    if (!summary && chat === c) renderChat();
  }
  c.summary = { text: summary, upTo: keepFrom, at: Date.now(), tokensBefore: before, why };
  c.ctx = {
    tokens:
      estTokens(systemText(c)) +
      msgs.slice(keepFrom).reduce((n, m) => n + estTokens(m.role === "user" ? userText(m) : m.text), 0),
  };
  persist(c);
  if (chat === c) renderChat();
  toast("Chat compacted", `~${fmt(before)} → ${fmt(c.ctx.tokens)} tokens.`);
  return true;
}

function needsCompaction(c, extraText) {
  const max = getMaxContext();
  if (!settings.autoCompact || !max || c.messages.length < 2) return false;
  return ctxTokens(c) + estTokens(extraText) + 1024 > (settings.compactAt / 100) * max;
}

// ------------------------------------------------------------------ sending, stopping, retry & streaming
function setBusyUi() {
  const mine = !!(busy && chat && busy.chatId === chat.id);
  $("send-btn").hidden = mine;
  $("stop-btn").hidden = !mine;
  paintModelPill();
}

function stopGeneration() {
  if (!busy) return;
  const reqId = busy.requestId;
  busy.controller.abort();
  // Fire POST /v1/cancel deterministically with the same X-Request-Id!
  cancelRequest(reqId).catch(() => { /* abort already stops client stream */ });
}

async function send() {
  const text = $("input").value.trim();
  if (!text && !attachments.length) return;
  if (busy) {
    toast(
      "One answer at a time",
      busy.chatId === chat.id ? "Stop this answer or wait for it to finish." : "Another chat is still generating."
    );
    return;
  }

  const m = {
    role: "user",
    text,
    time: Date.now(),
    images: attachments
      .filter((a) => a.kind === "image")
      .map(({ hash, name, type }) => ({ hash, name, type })),
    files: attachments
      .filter((a) => a.kind === "file")
      .map(({ name, text: ftext }) => ({ name, text: ftext })),
  };

  const c = chat;
  if (needsCompaction(c, userText(m))) {
    const ok = await compact(c, "automatic");
    if (!ok && busy) return;
  }
  if (isNew(c)) {
    c.title = titleFrom(text || (m.files[0] && m.files[0].name) || (m.images[0] && m.images[0].name) || "Image");
    chats.push(c);
    ls.set("current", c.id);
  }
  c.messages.push(m);
  if (c.ctx) c.ctx.tokens += estTokens(userText(m));
  attachments = [];
  renderAttachments();
  $("input").value = "";
  autosize();
  return generateReply(c);
}

function regenerate(m) {
  if (busy) return;
  const i = chat.messages.indexOf(m);
  if (i < 0 || i !== chat.messages.length - 1) return;
  chat.messages.splice(i, 1);
  delete chat.ctx;
  generateReply(chat);
}

function retryAssistant(m) {
  if (busy) return;
  const i = chat.messages.indexOf(m);
  if (i < 0) return;
  // Truncate from this failed/aborted assistant turn onward and re-generate
  chat.messages.splice(i);
  if (chat.summary && chat.summary.upTo > i) delete chat.summary;
  delete chat.ctx;
  generateReply(chat);
}

async function generateReply(c, retried = false) {
  const m = { role: "assistant", text: "", reasoning: "", time: Date.now() };
  c.messages.push(m);
  c.updated = Date.now();
  persist(c);
  renderSidebar();

  const controller = new AbortController();
  const requestId = uid();
  busy = { requestId, controller, msg: m, chat: c, chatId: c.id, compacting: false };

  let firstAt = null;
  let usage = null;
  let timings = null;
  let lastSave = performance.now();
  // Rolling window of streaming token arrivals for smooth, zero-polling live tok/s!
  const tokenSamples = []; // { t, n }
  let streamTokenEst = 0;
  let lastDockPaint = 0;

  let frame = 0;
  let fallback = 0;
  let timer = 0;
  let thinkTick = 0;
  let nextAt = 0;
  let cost = 0;

  const elNow = () => (chat === c ? elOf.get(m) : null);

  try {
    if (chat === c) renderChat();
    if (elNow()) {
      elNow()._twA = newTypingState(0);
      elNow()._th = { len: 0, live: [], n: 0 };
    }

    liveDecodeTokS = null;
    liveGenTokens = 0;
    renderDockStats();

    const messagesPayload = await apiMessages(c, m);
    const body = {
      model: status.model || "slender",
      messages: messagesPayload,
      stream: true,
      stream_options: { include_usage: true },
      reasoning_effort: settings.effort,
    };
    if (!settings.card) {
      const temp = Number(settings.temperature);
      body.temperature = temp;
      if (temp > 0) {
        body.top_p = Number(settings.top_p);
        body.top_k = Number(settings.top_k);
        if (Number(settings.min_p) > 0) body.min_p = Number(settings.min_p);
      }
      if (Number(settings.repeat_penalty) !== 1.0) body.repeat_penalty = Number(settings.repeat_penalty);
      if (Number(settings.presence_penalty) !== 0.0) body.presence_penalty = Number(settings.presence_penalty);
      if (Number(settings.frequency_penalty) !== 0.0) body.frequency_penalty = Number(settings.frequency_penalty);
    }
    if (settings.seed !== "" && settings.seed != null) body.seed = Number(settings.seed);
    if (settings.max) body.max_tokens = Number(settings.max);
    const stops = parseStopSequences(settings.stop);
    if (stops.length) body.stop = stops;

    const arm = () => {
      frame = requestAnimationFrame(run);
      fallback = setTimeout(run, 250);
    };
    const run = () => {
      if (frame) {
        cancelAnimationFrame(frame);
        frame = 0;
      }
      if (fallback) {
        clearTimeout(fallback);
        fallback = 0;
      }
      const t0 = performance.now();
      if (t0 < nextAt) {
        timer = setTimeout(() => {
          timer = 0;
          arm();
        }, nextAt - t0);
        return;
      }
      const el = elNow();
      if (el) {
        updateAssistant(el, m, true);
        scrollDown();
      }
      if (t0 - lastDockPaint > 150) {
        lastDockPaint = t0;
        renderDockStats();
      }
      const t1 = performance.now();
      cost = cost * 0.7 + (t1 - t0) * 0.3;
      nextAt = t1 + Math.min(220, cost * 3);
      if (t1 - lastSave > 5000) {
        lastSave = t1;
        persist(c);
      }
    };
    const schedule = () => {
      if (!frame && !fallback && !timer) arm();
    };

    // Lightweight 200ms timer ONLY to tick live "Thinking… 3.4 s" elapsed clock while thinking
    thinkTick = setInterval(() => {
      if (!m._thinkStart || m.text) return;
      const el = elNow();
      if (!el) return;
      const label = el.querySelector(".think__label");
      if (label) {
        const secs = (performance.now() - m._thinkStart) / 1000;
        label.textContent = secs >= 0.1 ? `Thinking… ${fmt(secs, 1)} s` : "Thinking…";
      }
    }, 200);

    function recordStreamTokens(chunkText) {
      const now = performance.now();
      if (!firstAt) firstAt = now;
      // 1 token per SSE chunk for single-token chunks (<=16 chars), else ~chars/4 for batched chunks
      const n = chunkText.length <= 16 ? 1 : Math.max(1, Math.round(chunkText.length / 4));
      streamTokenEst += n;
      liveGenTokens = streamTokenEst;
      tokenSamples.push({ t: now, n });
      // Keep 1.2s rolling window with 120ms warmup
      const cutoff = now - 1200;
      while (tokenSamples.length > 2 && tokenSamples[0].t < cutoff) tokenSamples.shift();
      if (tokenSamples.length >= 2) {
        const span = (now - tokenSamples[0].t) / 1000;
        if (span >= 0.12) {
          let sum = 0;
          for (let i = 1; i < tokenSamples.length; i++) sum += tokenSamples[i].n;
          liveDecodeTokS = sum / span;
        }
      }
    }

    function processSseLine(rawLine) {
      const line = rawLine.trim();
      if (!line.startsWith("data:")) return;
      const data = line.slice(5).trim();
      if (data === "[DONE]" || !data) return;
      let j;
      try {
        j = JSON.parse(data);
      } catch (_) {
        return;
      }
      if (j.error) throw new Error(j.error.message || String(j.error));
      if (j.usage) {
        usage = j.usage;
        if (usage.prompt_tokens) c.ctx = { tokens: usage.prompt_tokens };
        if (usage.completion_tokens) liveGenTokens = usage.completion_tokens;
      }
      if (j.timings) {
        timings = j.timings;
        if (timings.predicted_per_second > 0) liveDecodeTokS = timings.predicted_per_second;
        else if (timings.predicted_ms > 0 && timings.predicted_n > 1) {
          liveDecodeTokS = timings.predicted_n / (timings.predicted_ms / 1000);
        }
        if (timings.predicted_n > 0) liveGenTokens = timings.predicted_n;
      }
      const d = (j.choices && j.choices[0] && j.choices[0].delta) || {};
      if (Array.isArray(d.tool_calls) && d.tool_calls.length) {
        m.tools = m.tools || [];
        for (const tc of d.tool_calls) {
          const idx = tc.index != null ? tc.index : m.tools.length;
          let t = m.tools[idx];
          if (!t) {
            t = { id: tc.id || `tc-${idx}`, name: "", arguments: "", at: m.text.length, state: "writing" };
            m.tools[idx] = t;
          }
          if (tc.id) t.id = tc.id;
          if (tc.function && tc.function.name) t.name += tc.function.name;
          if (tc.function && tc.function.arguments) t.arguments += tc.function.arguments;
        }
        schedule();
      }
      if (d.reasoning_content) {
        if (!m._thinkStart) m._thinkStart = performance.now();
        m.reasoning += d.reasoning_content;
        recordStreamTokens(d.reasoning_content);
        schedule();
      }
      if (d.content) {
        if (m._thinkStart && m.thinkSecs == null) {
          m.thinkSecs = (performance.now() - m._thinkStart) / 1000;
        }
        m.text += d.content;
        recordStreamTokens(d.content);
        schedule();
      }
    }

    const r = await streamChat(body, { requestId, signal: controller.signal });
    const reader = r.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) {
        buf += dec.decode();
        if (buf.trim()) {
          for (const rem of buf.split("\n")) processSseLine(rem);
        }
        break;
      }
      buf += dec.decode(value, { stream: true });
      let nl;
      while ((nl = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, nl);
        buf = buf.slice(nl + 1);
        processSseLine(line);
      }
    }
  } catch (e) {
    if (e.name === "AbortError") {
      m.stopped = true;
    } else {
      m.error = e.status === 401 ? "API key required — set it in Settings > Interface & Data." : e.message || String(e);
      if (e.status === 401) promptForApiKey();
    }
  } finally {
    if (thinkTick) clearInterval(thinkTick);
    if (frame) cancelAnimationFrame(frame);
    if (fallback) clearTimeout(fallback);
    if (timer) clearTimeout(timer);

    if (m._thinkStart && m.thinkSecs == null) {
      m.thinkSecs = (performance.now() - m._thinkStart) / 1000;
    }
    delete m._thinkStart;
    for (const t of m.tools || []) {
      if (t.state === "writing") t.state = "done";
    }

    const parts = [];
    const n = usage ? usage.completion_tokens : timings ? timings.predicted_n : streamTokenEst || null;
    if (n) parts.push(`${fmt(n)} tokens`);

    let finalTokS = null;
    if (timings && timings.predicted_per_second > 0) {
      finalTokS = timings.predicted_per_second;
    } else if (timings && timings.predicted_ms > 0 && timings.predicted_n > 1) {
      finalTokS = timings.predicted_n / (timings.predicted_ms / 1000);
    } else if (n && firstAt) {
      const s = (performance.now() - firstAt) / 1000;
      if (s > 0.25) finalTokS = n / s;
    }
    if (finalTokS != null) {
      parts.push(`${fmt(finalTokS, 1)} tok/s`);
      c.lastTokS = finalTokS;
      lastDecodeTokS = finalTokS;
    }
    liveDecodeTokS = null;
    liveGenTokens = 0;

    if (timings && timings.prompt_n > 0 && timings.prompt_ms > 0) {
      parts.push(`read ${fmt(timings.prompt_n)} in ${fmt(timings.prompt_ms / 1000, 1)} s`);
    }
    if (m.stopped) parts.push("stopped");
    m.meta = parts.join(" · ");
    if (usage && usage.prompt_tokens) {
      c.ctx = { tokens: usage.prompt_tokens + (usage.completion_tokens || 0) };
    }

    busy = null;
    c.updated = Date.now();
    persist(c);

    const el = elNow();
    if (el) {
      updateAssistant(el, m, false);
      scrollDown();
    }
    setBusyUi();
    renderSidebar();
    renderDockStats();
  }

  // Auto-compact once if context overflowed
  if (
    m.error &&
    !retried &&
    settings.autoCompact &&
    /too long|context|exceed|n_ctx|tokens? (limit|budget)/i.test(m.error) &&
    c.messages.length > 2
  ) {
    c.messages.splice(c.messages.indexOf(m), 1);
    if (await compact(c, "context limit")) return generateReply(c, true);
    c.messages.push(m);
    if (chat === c) renderChat();
  }
  if (m.error && chat !== c) toast("An answer failed", m.error, { kind: "error", ms: 7000 });
}

// ------------------------------------------------------------------ composer & attachments
const input = $("input");
function autosize() {
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, innerHeight * 0.4)}px`;
}
input.addEventListener("input", autosize);
input.addEventListener("keydown", (e) => {
  if (e.key !== "Enter" || e.isComposing) return;
  if (settings.enterSends ? !e.shiftKey : e.ctrlKey || e.metaKey) {
    e.preventDefault();
    send();
  }
});
$("composer").onsubmit = (e) => {
  e.preventDefault();
  send();
};
$("stop-btn").onclick = stopGeneration;

async function addFiles(files) {
  for (const f of files) {
    if (f.type.startsWith("image/")) {
      const vis = getVisionInfo();
      if (!vis.available) {
        const msg = vis.error
          ? `Vision unavailable: ${vis.error}`
          : "Vision disabled — select an mmproj in Model Settings to enable images";
        toast(msg, "", {
          kind: "error",
          ms: 7000,
          action: { label: "Engine Settings", run: () => settingsDrawer.open("engine", "e-mmproj") },
        });
        continue;
      }
      if (f.size > 20e6) {
        toast("Image too large", `${f.name} is over 20 MB.`, { kind: "error" });
        continue;
      }
      const dataUrl = String(await readAs(f, "readAsDataURL"));
      const hash = await store.putBlob(dataUrl, f.type);
      attachments.push({ kind: "image", name: f.name || "pasted image", type: f.type, hash, url: dataUrl });
      renderAttachments();
      continue;
    }

    const textLike =
      f.type.startsWith("text/") ||
      /json|xml|javascript|yaml|toml|x-sh|x-python/.test(f.type) ||
      TEXT_EXT.test(f.name);
    if (!textLike) {
      toast("Unsupported file", `${f.name}: attach images (when vision is enabled) or plain text / code files.`, {
        kind: "error",
      });
      continue;
    }
    if (f.size > 512 * 1024) {
      toast("File too large", `${f.name} is over 512 KB.`, { kind: "error" });
      continue;
    }
    const text = String(await readAs(f, "readAsText"));
    if (text.includes("\u0000")) {
      toast("Binary file skipped", `${f.name} appears to contain binary data.`, { kind: "error" });
      continue;
    }
    attachments.push({ kind: "file", name: f.name, text });
    renderAttachments();
  }
}

function renderAttachments() {
  const box = $("attachments");
  box.hidden = !attachments.length;
  box.replaceChildren();
  attachments.forEach((a) => {
    const el = document.createElement("div");
    el.className = "att";
    el.innerHTML =
      (a.kind === "image" ? `<img src="${esc(a.url || store.getCachedBlob(a.hash) || "")}" alt="">` : icon("file")) +
      `<span>${esc(a.name)}</span>` +
      `<button type="button" aria-label="Remove ${esc(a.name)}">${icon("x", "ico--sm")}</button>`;
    el.querySelector("button").onclick = () => {
      attachments = attachments.filter((x) => x !== a);
      renderAttachments();
    };
    box.append(el);
  });
}

$("attach-btn").onclick = () => $("file-input").click();
$("file-input").onchange = (e) => {
  addFiles([...e.target.files]);
  e.target.value = "";
};
input.addEventListener("paste", (e) => {
  const files = [...(e.clipboardData ? e.clipboardData.files : [])];
  if (files.length) {
    e.preventDefault();
    addFiles(files);
  }
});
const viewChat = $("view-chat");
viewChat.addEventListener("dragover", (e) => {
  if (e.dataTransfer.types.includes("Files")) {
    e.preventDefault();
    $("composer").classList.add("is-drop");
  }
});
viewChat.addEventListener("dragleave", (e) => {
  if (!viewChat.contains(e.relatedTarget)) $("composer").classList.remove("is-drop");
});
viewChat.addEventListener("drop", (e) => {
  if (!e.dataTransfer.files.length) return;
  e.preventDefault();
  $("composer").classList.remove("is-drop");
  addFiles([...e.dataTransfer.files]);
});

// ------------------------------------------------------------------ export / import / clear chats
async function exportChatsJson() {
  // Resolve image blobs into portable data URLs for the exported JSON file
  const portable = [];
  for (const c of chats) {
    const copy = JSON.parse(JSON.stringify(c));
    for (const m of copy.messages || []) {
      if (m.role === "user" && Array.isArray(m.images)) {
        for (const img of m.images) {
          if (img.hash && !img.url) {
            const url = await store.getBlob(img.hash);
            if (url) img.url = url;
          }
        }
      }
    }
    portable.push(copy);
  }
  const data = {
    app: "SlenderEngine",
    version: 2,
    exported: new Date().toISOString(),
    projects,
    chats: portable,
  };
  download(`slender-chats-${new Date().toISOString().slice(0, 10)}.json`, JSON.stringify(data), "application/json");
}

$("import-input").onchange = async (e) => {
  const f = e.target.files[0];
  e.target.value = "";
  if (!f) return;
  let data;
  try {
    data = JSON.parse(await readAs(f, "readAsText"));
  } catch (_) {
    toast("Not an export file", "The file is not valid JSON.", { kind: "error" });
    return;
  }
  if (!data || !Array.isArray(data.chats)) {
    toast("Not an export file", "Missing chats list.", { kind: "error" });
    return;
  }
  let added = 0;
  let replaced = 0;
  let ps = 0;
  for (const p of Array.isArray(data.projects) ? data.projects : []) {
    if (!p || typeof p.id !== "string" || typeof p.name !== "string" || projects.some((x) => x.id === p.id)) continue;
    const np = {
      id: p.id,
      name: p.name,
      instructions: typeof p.instructions === "string" ? p.instructions : "",
      created: +p.created || Date.now(),
    };
    projects.push(np);
    store.putProject(np);
    ps++;
  }
  for (const c of data.chats) {
    if (!c || typeof c.id !== "string" || !Array.isArray(c.messages)) continue;
    const clean = {
      id: c.id,
      title: String(c.title || "Imported chat"),
      projectId: typeof c.projectId === "string" ? c.projectId : null,
      pinned: !!c.pinned,
      created: +c.created || Date.now(),
      updated: +c.updated || Date.now(),
      messages: c.messages.filter((m) => m && (m.role === "user" || m.role === "assistant")),
      ...(c.summary && typeof c.summary.text === "string" ? { summary: c.summary } : {}),
    };
    await store.migrateChatImages(clean);
    const i = chats.findIndex((x) => x.id === c.id);
    if (i < 0) {
      chats.push(clean);
      added++;
    } else if (clean.updated > chats[i].updated && !(busy && busy.chat === chats[i])) {
      chats[i] = clean;
      replaced++;
    } else {
      continue;
    }
    store.putChat(clean);
  }
  renderSidebar();
  settingsDrawer.refreshIfOpen();
  toast("Imported", `${added} new chat${added === 1 ? "" : "s"}, ${replaced} updated, ${ps} project${ps === 1 ? "" : "s"}.`);
};

async function wipeAllChats() {
  if (!chats.length) {
    toast("No chats to delete");
    return;
  }
  if (!confirm(`Delete all ${chats.length} chats? This cannot be undone.`)) return;
  if (busy) stopGeneration();
  chats = [];
  await store.clearChats();
  startChat();
  settingsDrawer.refreshIfOpen();
  toast("All chats deleted");
}

// ------------------------------------------------------------------ navigation, tabs & sidebar
function showTab(name) {
  for (const t of document.querySelectorAll(".tab")) {
    t.setAttribute("aria-selected", String(t.dataset.tab === name));
  }
  $("view-chat").hidden = name !== "chat";
  $("view-analytics").hidden = name !== "analytics";
  analytics.setOpen(name === "analytics");
}
for (const t of document.querySelectorAll(".tab")) t.onclick = () => showTab(t.dataset.tab);

const narrow = matchMedia("(max-width: 860px)");
function closeSideOnMobile() {
  if (narrow.matches) {
    $("app").classList.remove("side-open");
    $("scrim").hidden = true;
  }
}
$("side-open").onclick = () => {
  if (narrow.matches) {
    $("app").classList.add("side-open");
    $("scrim").hidden = false;
  } else {
    $("app").classList.remove("side-collapsed");
    ls.set("sideCollapsed", false);
  }
};
$("side-close").onclick = () => {
  if (narrow.matches) closeSideOnMobile();
  else {
    $("app").classList.add("side-collapsed");
    ls.set("sideCollapsed", true);
  }
};
$("scrim").onclick = closeSideOnMobile;
$("new-chat").onclick = () => startChat();
$("top-new").onclick = () => startChat();
$("new-project").onclick = () => projectDialog(null);
$("open-settings").onclick = () => {
  closeSideOnMobile();
  settingsDrawer.open("sampling");
};
$("top-settings").onclick = () => settingsDrawer.open("sampling");

let searchTimer = 0;
$("chat-search").oninput = (e) => {
  searchQuery = e.target.value;
  clearTimeout(searchTimer);
  searchTimer = setTimeout(renderSidebar, 120);
};

document.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key.toLowerCase() === "o") {
    e.preventDefault();
    startChat();
  }
});

// ------------------------------------------------------------------ boot
async function start() {
  fillIcons();
  applyAppearance();
  if (ls.get("sideCollapsed", false)) $("app").classList.add("side-collapsed");
  renderEffort();
  await store.start();
  [chats, projects] = await Promise.all([store.chats(), store.projects()]);
  for (const c of chats) {
    // Seamlessly migrate any legacy v1 inline base64 images into the separate blobs store
    await store.migrateChatImages(c);
    const last = c.messages[c.messages.length - 1];
    if (last && last.role === "assistant" && !last.meta && !last.error && !last.stopped && (last.text || last.reasoning)) {
      last.meta = "interrupted";
    }
  }
  const cur = ls.get("current", null);
  chat = chats.find((c) => c.id === cur) || newChat();
  renderSidebar();
  renderChat();
  input.focus();
  await pollStatus();
  modelManager.refreshPresets();
}
start();
