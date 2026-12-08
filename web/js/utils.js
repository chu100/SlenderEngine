// web/js/utils.js - DOM, formatting, storage, clipboard, and notification helpers.
import { icon } from "./icons.js";

export const $ = (id) => document.getElementById(id);

export const esc = (s) =>
  String(s == null ? "" : s).replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));

export const fmt = (n, d = 0) =>
  (n == null || Number.isNaN(+n)
    ? "–"
    : Number(n).toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d }));

export const uid = () =>
  (crypto.randomUUID
    ? crypto.randomUUID()
    : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`);

export const estTokens = (s) => Math.ceil((s ? s.length : 0) / 3.6);

export const ls = {
  get(k, d) {
    try {
      const v = localStorage.getItem("slender." + k);
      return v === null ? d : JSON.parse(v);
    } catch (_) {
      return d;
    }
  },
  set(k, v) {
    try {
      localStorage.setItem("slender." + k, JSON.stringify(v));
      return true;
    } catch (_) {
      return false;
    }
  },
};

export function toast(title, text = "", { kind = "", ms = 4200, action = null } = {}) {
  const host = $("toasts");
  if (!host) return;
  const el = document.createElement("div");
  el.className = `toast${kind ? " toast--" + kind : ""}`;
  el.innerHTML = `<span><b>${esc(title)}</b>${text ? " " + esc(text) : ""}</span>`;
  if (action) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = action.label;
    b.onclick = () => { action.run(); el.remove(); };
    el.append(b);
  }
  host.append(el);
  setTimeout(() => el.remove(), ms);
}

export async function copyText(text, btn) {
  try {
    await navigator.clipboard.writeText(text);
  } catch (_) {
    toast("Could not copy", "The browser refused clipboard access.", { kind: "error" });
    return false;
  }
  if (btn) {
    if (btn._copyTimer) {
      clearTimeout(btn._copyTimer);
      btn._copyTimer = 0;
    }
    if (btn._copyOrigHtml == null) {
      btn._copyOrigHtml = btn.innerHTML;
    }
    btn.innerHTML = icon("check", btn.querySelector(".ico--sm") ? "ico--sm" : "");
    btn._copyTimer = setTimeout(() => {
      btn._copyTimer = 0;
      if (btn._copyOrigHtml != null) {
        btn.innerHTML = btn._copyOrigHtml;
        btn._copyOrigHtml = null;
      }
    }, 1200);
  }
  return true;
}

export function download(name, text, type = "application/json") {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

export function readAs(file, method) {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(r.result);
    r.onerror = () => reject(r.error || new Error("Could not read file"));
    r[method](file);
  });
}

export async function hashText(text) {
  if (crypto && crypto.subtle) {
    const buf = new TextEncoder().encode(text);
    const dig = await crypto.subtle.digest("SHA-256", buf);
    return [...new Uint8Array(dig)].slice(0, 16).map((b) => b.toString(16).padStart(2, "0")).join("");
  }
  // Fast deterministic FNV-1a fallback when subtle crypto is unavailable (non-HTTPS)
  let h1 = 0x811c9dc5, h2 = 0x01000193;
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    h1 = Math.imul(h1 ^ c, 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ (c + i), 0x85ebca6b) >>> 0;
  }
  return `${h1.toString(16).padStart(8, "0")}${h2.toString(16).padStart(8, "0")}-${text.length}`;
}

export function fmtBytes(bytes) {
  if (bytes == null || !Number.isFinite(+bytes)) return "–";
  const b = Number(bytes);
  if (b >= 1073741824) return `${fmt(b / 1073741824, b >= 10737418240 ? 1 : 2)} GiB`;
  if (b >= 1048576) return `${fmt(b / 1048576, 1)} MiB`;
  return `${fmt(b / 1024, 0)} KiB`;
}

export function fmtCtx(n) {
  if (!n || !Number.isFinite(+n)) return "–";
  const v = Number(n);
  if (v >= 1024) {
    const k = v / 1024;
    return Number.isInteger(k) ? `${k}K` : `${Math.round(k)}K`;
  }
  return `${v}`;
}

export function formatEngineSummary(engine = {}) {
  const parts = [];
  if (engine.quant) parts.push(engine.quant);
  if (engine.max_context) parts.push(fmtCtx(engine.max_context));
  if (engine.kv) parts.push(`KV ${engine.kv}`);
  const tpWeights =
    engine.tp_weights != null && String(engine.tp_weights).trim() !== ""
      ? String(engine.tp_weights).trim()
      : "";
  if (typeof engine.tp === "string" && engine.tp.trim().toLowerCase() === "auto") {
    parts.push(tpWeights ? `TP auto (${tpWeights})` : "TP auto");
  } else if (engine.tp != null && Number(engine.tp) > 1) {
    parts.push(tpWeights ? `TP${Number(engine.tp)} (${tpWeights})` : `TP${Number(engine.tp)}`);
  } else if (Number(engine.tp) === 1) {
    parts.push("TP1");
  }
  if (engine.spec && Number(engine.spec) > 0) parts.push(`Spec ${engine.spec}`);
  if (engine.mmproj && !engine.no_mmproj) parts.push("Vision");
  if (Array.isArray(engine.lora) ? engine.lora.length > 0 : !!engine.lora) {
    parts.push(Array.isArray(engine.lora) && engine.lora.length > 1 ? `LoRA ×${engine.lora.length}` : "LoRA");
  }
  if (engine.batch && Number(engine.batch) > 1) parts.push(`B${engine.batch}`);
  return parts.join(" · ");
}

export function basename(p) {
  if (!p) return "";
  return String(p).replace(/[\\/]+$/, "").split(/[\\/]/).pop() || String(p);
}
