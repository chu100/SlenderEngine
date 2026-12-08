// web/js/typing.js - GPU-friendly streaming word fade-in effect (transform/opacity only).

export const LIFE = 520; // ms (slightly longer than CSS animation)
const SKIP = "[data-math], .code__head, .tool, .katex, button, .wait, pre, code";

function textNodes(container) {
  const out = [];
  const walker = document.createTreeWalker(container, NodeFilter.SHOW_TEXT, {
    acceptNode(n) {
      const p = n.parentElement;
      if (!p || !n.nodeValue) return NodeFilter.FILTER_REJECT;
      return p.closest(SKIP) ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT;
    },
  });
  for (let n = walker.nextNode(); n; n = walker.nextNode()) out.push(n);
  return out;
}

export function newTypingState(alreadyShown = 0) {
  return { len: alreadyShown, births: [] };
}

export function applyTyping(container, state, enabled) {
  const now = performance.now();
  const nodes = textNodes(container);
  let total = 0;
  for (const n of nodes) total += n.nodeValue.length;
  if (total > state.len) {
    state.births.push({ start: state.len, t: now });
    state.len = total;
  } else if (total < state.len) {
    state.len = total;
    state.births = state.births.filter((b) => b.start < total);
  }
  state.births = state.births.filter((b) => now - b.t < LIFE);
  if (!enabled || !state.births.length) return;
  const births = state.births;
  const aliveFrom = births[0].start;
  const birthAt = (pos) => {
    let b = null;
    for (const x of births) {
      if (x.start <= pos) b = x;
      else break;
    }
    return b;
  };
  let offset = 0;
  for (const node of nodes) {
    const text = node.nodeValue;
    const start = offset;
    offset += text.length;
    if (offset <= aliveFrom) continue;
    const cut = Math.max(0, aliveFrom - start);
    const frag = document.createDocumentFragment();
    if (cut > 0) frag.append(text.slice(0, cut));
    let pos = start + cut;
    for (const part of text.slice(cut).split(/(\s+)/)) {
      if (!part) continue;
      const b = /^\s+$/.test(part) ? null : birthAt(pos);
      const age = b ? now - b.t : LIFE;
      if (age < LIFE) {
        const span = document.createElement("span");
        span.className = "tw";
        span.style.animationDelay = `${-Math.round(age)}ms`;
        span.textContent = part;
        frag.append(span);
      } else {
        frag.append(part);
      }
      pos += part.length;
    }
    node.replaceWith(frag);
  }
}

export function textLength(node) {
  let n = 0;
  for (const t of textNodes(node)) n += t.nodeValue.length;
  return n;
}

export function shiftTyping(state, moved) {
  if (!moved) return;
  state.len = Math.max(0, state.len - moved);
  state.births = state.births.map((b) => ({ start: Math.max(0, b.start - moved), t: b.t }));
}
