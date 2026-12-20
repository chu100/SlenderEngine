// web/js/api.js - explicit API client for SlenderEngine server endpoints (no implicit global headers).
import { ls } from "./utils.js";

let apiKey = ls.get("apikey", null);
if (apiKey == null) {
  try {
    apiKey = JSON.parse(localStorage.getItem("slender.apikey") || '""') || "";
  } catch (_) {
    apiKey = "";
  }
}

export function getApiKey() {
  return apiKey || "";
}

export function setApiKey(key) {
  apiKey = String(key || "").trim();
  return ls.set("apikey", apiKey);
}

export function authHeaders(json = false, extra = null) {
  const h = {};
  if (apiKey) h.Authorization = "Bearer " + apiKey;
  if (json) h["Content-Type"] = "application/json";
  if (extra) Object.assign(h, extra);
  return h;
}

async function parseError(res) {
  let message = `HTTP ${res.status}`;
  try {
    const ct = res.headers.get("content-type") || "";
    if (ct.includes("application/json")) {
      const j = await res.json();
      message = (j && j.error && (j.error.message || j.error)) || j.detail || j.message || message;
    } else {
      const t = (await res.text()).trim();
      if (t) message = t.slice(0, 240);
    }
  } catch (_) { /* keep HTTP status */ }
  const err = new Error(typeof message === "string" ? message : `HTTP ${res.status}`);
  err.status = res.status;
  return err;
}

async function requestJson(url, { method = "GET", body = null, signal = null, extraHeaders = null } = {}) {
  const opts = {
    method,
    headers: authHeaders(body != null, extraHeaders),
    cache: "no-store",
  };
  if (body != null) opts.body = JSON.stringify(body);
  if (signal) opts.signal = signal;
  const res = await fetch(url, opts);
  if (!res.ok) throw await parseError(res);
  const text = await res.text();
  if (!text) return {};
  return JSON.parse(text);
}

function normalizeHealthFallback(h) {
  const loaded = h.loaded !== false;
  return {
    ok: h.ok !== false,
    state: loaded ? "ready" : "unloaded",
    loaded,
    model: h.model || "",
    arch: h.arch || "",
    quant: h.quant || "",
    max_context: h.max_context || 0,
    images: !!h.images,
    vision_inproc: !!h.vision_inproc,
    batch_slots: h.batch_slots || 1,
    reasoning_efforts: h.reasoning_efforts || null,
    default_reasoning_effort: h.default_reasoning_effort || "high",
    active_preset: h.active_preset || null,
    launch_config: h.launch_config || {},
    load_progress: h.load_progress || null,
    error: h.error || null,
    vram: h.vram || null,
    park: h.park || null,
    api_key_required: !!(h.api_key_required || h.api_key),
    capabilities: h.capabilities || { vision: !!h.images, presets: false, model_switch: false },
  };
}

function normalizeVram(v) {
  if (!v || typeof v !== "object") return null;
  const total = v.total_mib ?? v.total_mb ?? (v.total_bytes != null ? v.total_bytes / 1048576 : null);
  let used = v.used_mib ?? v.used_mb ?? v.alloc_mb ?? (v.used_bytes != null ? v.used_bytes / 1048576 : null);
  if (used == null && total != null && (v.free_mib != null || v.free_mb != null)) {
    used = total - (v.free_mib ?? v.free_mb);
  }
  if (total == null && used == null) return null;
  return { used_mib: used != null ? Number(used) : 0, total_mib: total != null ? Number(total) : 0 };
}

function normalizeLoadProgress(lp, state) {
  if (!lp && lp !== 0) return null;
  if (typeof lp === "number") {
    const pct = lp <= 1 ? lp * 100 : lp;
    return {
      phase: state === "unloading" ? "Unloading engine…" : "Loading model…",
      percent: Math.max(0, Math.min(100, pct)),
      lines: [],
    };
  }
  if (typeof lp === "object") {
    const rawPct =
      typeof lp.percent === "number" && Number.isFinite(lp.percent)
        ? lp.percent
        : typeof lp.progress === "number" && Number.isFinite(lp.progress)
        ? lp.progress <= 1
          ? lp.progress * 100
          : lp.progress
        : null;
    const pct = rawPct != null ? Math.max(0, Math.min(100, rawPct)) : null;
    return {
      phase: lp.phase || (state === "unloading" ? "Unloading engine…" : "Loading model…"),
      percent: pct,
      lines: Array.isArray(lp.lines) ? lp.lines : [],
    };
  }
  return null;
}

function normalizeStatus(data) {
  const state = data.state || (data.loaded ? "ready" : "unloaded");
  return {
    ...data,
    ok: data.ok !== false,
    state,
    vram: normalizeVram(data.vram),
    load_progress: normalizeLoadProgress(data.load_progress, state),
  };
}

let useHealthFallback = false;

export async function fetchStatus() {
  if (!useHealthFallback) {
    const res = await fetch("v1/status", { headers: authHeaders(), cache: "no-store" });
    if (res.ok) {
      return normalizeStatus(await res.json());
    }
    if (res.status === 404 || res.status === 405) {
      useHealthFallback = true;
    } else {
      throw await parseError(res);
    }
  }
  const res = await fetch("health", { headers: authHeaders(), cache: "no-store" });
  if (!res.ok) throw await parseError(res);
  return normalizeStatus(normalizeHealthFallback(await res.json()));
}

export function resetStatusFallback() {
  useHealthFallback = false;
}

export async function fetchLive() {
  return requestJson("v1/live");
}

export async function fetchPark() {
  return requestJson("v1/park");
}

export async function clearPark() {
  return requestJson("v1/park", { method: "DELETE" });
}

export async function deleteParkEntry(id) {
  return requestJson(`v1/park/${encodeURIComponent(id)}`, { method: "DELETE" });
}

export async function cancelRequest(id = null) {
  const payload = id ? { id } : {};
  return requestJson("v1/cancel", { method: "POST", body: payload });
}

export async function streamChat(body, { requestId, signal } = {}) {
  const extra = requestId ? { "X-Request-Id": requestId } : null;
  const res = await fetch("v1/chat/completions", {
    method: "POST",
    headers: authHeaders(true, extra),
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok) throw await parseError(res);
  return res;
}

export async function completeChat(body, { signal } = {}) {
  return requestJson("v1/chat/completions", { method: "POST", body, signal });
}

export async function discoverModels(dir = "") {
  const q = dir && dir.trim() ? `?dir=${encodeURIComponent(dir.trim())}` : "";
  return requestJson(`v1/models/discover${q}`);
}

export async function loadEngine(config) {
  return requestJson("v1/engine/load", { method: "POST", body: config });
}

export async function unloadEngine() {
  return requestJson("v1/engine/unload", { method: "POST", body: {} });
}

export async function restartEngine() {
  return requestJson("v1/engine/restart", { method: "POST", body: {} });
}

export async function listPresets() {
  return requestJson("v1/presets");
}

export async function createPreset(preset) {
  return requestJson("v1/presets", { method: "POST", body: preset });
}

export async function updatePreset(id, preset) {
  return requestJson(`v1/presets/${encodeURIComponent(id)}`, { method: "PUT", body: preset });
}

export async function deletePreset(id) {
  return requestJson(`v1/presets/${encodeURIComponent(id)}`, { method: "DELETE" });
}

export async function activatePreset(id) {
  return requestJson(`v1/presets/${encodeURIComponent(id)}/activate`, { method: "POST", body: {} });
}
