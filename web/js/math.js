// web/js/math.js - KaTeX math splitter, lazy loader, and DOM hydrator.
// Vendored KaTeX assets live under web/vendor/katex/dist/ (offline, zero CDN, self-contained paths).
import { esc } from "./utils.js";

const KATEX_CSS = "vendor/katex/dist/katex.min.css";
const KATEX_JS = "vendor/katex/dist/katex.min.js";
const KATEX_OPTIONS = {
  output: "htmlAndMathml",
  trust: false,
  throwOnError: true,
  strict: "ignore",
  maxExpand: 1000,
  maxSize: 20,
};

const escaped = (s, i) => {
  let n = 0;
  while (i > 0 && s[--i] === "\\") n++;
  return n % 2 === 1;
};

export function splitMath(text) {
  const parts = [];
  let start = 0;
  let i = 0;
  const push = (end, math) => {
    if (start < i) parts.push({ raw: text.slice(start, i) });
    parts.push(math);
    start = i = end;
  };
  while (i < text.length) {
    const fence =
      (i === 0 || text[i - 1] === "\n") &&
      text.slice(i).match(/^ {0,3}(`{3,}|~{3,})[^\n]*\n/);
    if (fence) {
      const marker = fence[1][0];
      const count = fence[1].length;
      const end = new RegExp("^ {0,3}" + marker + "{" + count + ",}[ \\t]*(?:\\n|$)", "m").exec(
        text.slice(i + fence[0].length)
      );
      i = end ? i + fence[0].length + end.index + end[0].length : text.length;
      continue;
    }
    if (text[i] === "`" && !escaped(text, i)) {
      const ticks = text.slice(i).match(/^`+/)[0];
      let end = text.indexOf(ticks, i + ticks.length);
      while (end >= 0 && (text[end - 1] === "`" || text[end + ticks.length] === "`")) {
        end = text.indexOf(ticks, end + ticks.length);
      }
      i = end < 0 ? text.length : end + ticks.length;
      continue;
    }
    if (escaped(text, i)) {
      i++;
      continue;
    }
    if (text.startsWith("](http", i)) {
      const end = text.indexOf(")", i + 2);
      i = end < 0 ? text.length : end + 1;
      continue;
    }
    let open, close, display;
    if (text.startsWith("\\(", i)) { open = "\\("; close = "\\)"; display = false; }
    else if (text.startsWith("\\[", i)) { open = "\\["; close = "\\]"; display = true; }
    else if (text.startsWith("$$", i)) { open = close = "$$"; display = true; }
    else if (text[i] === "$" && !/\s/.test(text[i + 1] || " ") && text[i - 1] !== "$") {
      open = close = "$";
      display = false;
    }
    if (!open) {
      i++;
      continue;
    }
    let end = text.indexOf(close, i + open.length);
    while (
      end >= 0 &&
      (escaped(text, end) ||
        (close === "$" && (/\s/.test(text[end - 1]) || /[\d$]/.test(text[end + 1] || ""))))
    ) {
      end = text.indexOf(close, end + close.length);
    }
    const source = end >= 0 ? text.slice(i + open.length, end) : text.slice(i + open.length);
    if (
      open === "$" &&
      (/\n/.test(source) || /\$/.test(source) || /^\d[\d,.]*(?:\s*[A-Za-z]|\s*$)/.test(source))
    ) {
      i++;
      continue;
    }
    if (end < 0) {
      push(text.length, { raw: text.slice(i), incomplete: true });
      break;
    }
    push(end + close.length, { source, display, raw: text.slice(i, end + close.length) });
  }
  if (start < text.length) parts.push({ raw: text.slice(start) });
  return parts;
}

export function mathMarkdown(text, format) {
  let prefix = "SLENDERMATHPH";
  while (text.includes(prefix)) prefix += "X";
  const slots = [];
  const protectedText = splitMath(text)
    .map((p) => {
      if (p.source === undefined && !p.incomplete) return p.raw;
      const key = prefix + slots.length + "END";
      slots.push(p);
      return key;
    })
    .join("");
  let html = format(protectedText);
  slots.forEach((p, i) => {
    const body = p.incomplete
      ? esc(p.raw)
      : `<span class="chat-math${p.display ? " chat-math--display" : ""}" data-math="${esc(
          encodeURIComponent(p.source)
        )}" data-display="${p.display ? "1" : "0"}">${esc(p.raw)}</span>`;
    html = html.replaceAll(prefix + i + "END", () => body);
  });
  return html;
}

const cache = new Map();
const done = new Map();
let initialization = null;
let queue = Promise.resolve();
let epoch = 0;

export function resetMath() {
  cache.clear();
  done.clear();
  initialization = null;
  epoch++;
}

function loadScript(url) {
  return new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = url;
    const timer = setTimeout(() => {
      s.remove();
      reject(new Error("KaTeX script timed out"));
    }, 10000);
    s.onload = () => {
      clearTimeout(timer);
      resolve();
    };
    s.onerror = () => {
      clearTimeout(timer);
      s.remove();
      reject(new Error("KaTeX script unavailable"));
    };
    document.head.append(s);
  });
}

async function initKatex() {
  if (globalThis.katex && document.querySelector("link[data-katex-ready]")) return;
  let css = document.querySelector("link[data-katex-ready]");
  let loaded = Promise.resolve();
  if (!css) {
    css = document.createElement("link");
    css.rel = "stylesheet";
    css.href = KATEX_CSS;
    loaded = new Promise((resolve, reject) => {
      css.onload = resolve;
      css.onerror = () => {
        css.remove();
        reject(new Error("KaTeX stylesheet unavailable"));
      };
    });
    document.head.append(css);
  }
  try {
    await Promise.all([
      loaded,
      globalThis.katex ? Promise.resolve() : loadScript(KATEX_JS),
    ]);
    css.dataset.katexReady = "1";
  } catch (err) {
    if (css && !css.dataset.katexReady) css.remove();
    throw err;
  }
}

function renderOne(source, display) {
  const element = document.createElement("span");
  try {
    globalThis.katex.render(source, element, { ...KATEX_OPTIONS, displayMode: display, macros: {} });
    return { ok: true, element: element.firstElementChild };
  } catch (_) {
    return { ok: false, reason: "invalid" };
  }
}

const keyOf = (source, display) => JSON.stringify([source, display]);

async function renderCached(source, display) {
  if (new TextEncoder().encode(source).length > 16384) return { ok: false, reason: "limit" };
  const key = keyOf(source, display);
  if (cache.has(key)) {
    const hit = cache.get(key);
    cache.delete(key);
    cache.set(key, hit);
    return hit;
  }
  if (cache.size >= 256) {
    const old = cache.keys().next().value;
    cache.delete(old);
    done.delete(old);
  }
  const current = epoch;
  const task = queue.then(async () => {
    if (epoch !== current || cache.get(key) !== task) return { ok: false, reason: "unavailable" };
    try {
      initialization ||= Promise.race([
        initKatex(),
        new Promise((_, reject) => setTimeout(() => reject(new Error("KaTeX init timeout")), 10000)),
      ]);
      await initialization;
      return renderOne(source, display);
    } catch (_) {
      initialization = null;
      for (const l of document.querySelectorAll(`link[href="${KATEX_CSS}"]:not([data-katex-ready])`)) {
        l.remove();
      }
      return { ok: false, reason: "unavailable" };
    }
  });
  queue = task.then(() => undefined, () => undefined);
  cache.set(key, task);
  task.then((r) => {
    if (cache.get(key) === task) {
      if (r.ok || r.reason !== "unavailable") done.set(key, r);
      else cache.delete(key);
    }
  });
  return task;
}

function place(slot, r) {
  if (r.ok && r.element) slot.replaceChildren(r.element.cloneNode(true));
  else {
    slot.dataset.mathError = r.reason;
    slot.title = `Math source (${r.reason})`;
  }
}

export function hydrateMath(container) {
  const generation = (container._mathGeneration = (container._mathGeneration || 0) + 1);
  for (const slot of container.querySelectorAll("[data-math]")) {
    const source = decodeURIComponent(slot.dataset.math);
    const display = slot.dataset.display === "1";
    const known = done.get(keyOf(source, display));
    if (known && known.ok) {
      place(slot, known);
      continue;
    }
    renderCached(source, display).then((r) => {
      if (generation !== container._mathGeneration || !container.contains(slot)) return;
      place(slot, r);
    });
  }
}
