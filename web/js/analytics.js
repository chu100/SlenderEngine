// web/js/analytics.js - Analytics tab: decode & prefill dials, active/recent requests, parking, hardware & disks.
// Adaptive polling on GET /v1/live (350ms active, 1200ms idle) ONLY while Analytics tab is open and visible.
// Explicit auth via api.js, visible cancel error feedback, and stale hardware card cleanup.
import { fetchLive, cancelRequest, clearPark } from "./api.js";
import { icon } from "./icons.js";
import { $, esc, fmt, fmtBytes, toast } from "./utils.js";

const gib = (b) => b / 1073741824;

function niceMax(v, floor) {
  const x = Math.max(floor, (v || 0) * 1.15);
  const p = Math.pow(10, Math.floor(Math.log10(x)));
  for (const m of [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) {
    if (m * p >= x) return m * p;
  }
  return 10 * p;
}

function ago(ts, now) {
  if (!ts || !now) return "";
  const s = Math.max(0, Math.round(now - ts));
  if (s < 5) return "just now";
  if (s < 60) return `${s}s ago`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ago`;
  return `${Math.floor(m / 60)}h ago`;
}

function fmtClock(ts) {
  if (!ts) return "–";
  try {
    return new Date(ts * 1000).toLocaleTimeString([], {
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  } catch (_) {
    return "–";
  }
}

function setText(el, v) {
  if (el && el.textContent !== v) el.textContent = v;
}

export function createAnalytics({ onAuthRequired = () => {} } = {}) {
  let open = false;
  let timer = 0;
  let inflight = false;
  let failures = 0;
  let lastActive = false;
  let reqStamp = "";
  let parkStamp = "";
  let parkClearing = false;
  let ink = null;
  const sparkState = new WeakMap();
  const hwCards = new Map();
  const diskCards = new Map();
  const localHist = new Map(); // rolling 60-sample sparkline buffer when server omits `history`

  function pushHist(key, val) {
    if (val == null || !Number.isFinite(+val)) return localHist.get(key) || [];
    let arr = localHist.get(key);
    if (!arr) {
      arr = [];
      arr._seq = 0;
      localHist.set(key, arr);
    }
    arr.push(Number(val));
    if (arr.length > 60) arr.shift();
    arr._seq = (arr._seq || 0) + 1;
    return arr;
  }

  function normalizeLivePayload(raw) {
    const rawActive = Array.isArray(raw.active)
      ? raw.active
      : Array.isArray(raw.active_requests)
      ? raw.active_requests
      : [];
    const active = rawActive.map((a) => {
      const generated = a.generated ?? a.produced ?? 0;
      const elapsed_s = a.elapsed_s ?? (a.elapsed_ms != null ? a.elapsed_ms / 1000 : null);
      const phase = a.phase || a.state || (generated > 0 ? "generating" : "reading");
      const tok_s = a.tok_s != null ? a.tok_s : a.tok_s_mean ?? 0;
      const tok_s_mean = a.tok_s_mean ?? tok_s;
      const reused = a.reused ?? a.cached_tokens ?? 0;
      const prompt_total = a.prompt_total ?? a.prompt_tokens ?? null;
      const prompt_read = a.prompt_read ?? null;
      const prefill_tok_s = a.prefill_tok_s ?? 0;
      return { ...a, phase, generated, elapsed_s, tok_s, tok_s_mean, reused, prompt_total, prompt_read, prefill_tok_s };
    });

    const rawReqs = Array.isArray(raw.requests)
      ? raw.requests
      : Array.isArray(raw.recent_requests)
      ? [...raw.recent_requests].reverse()
      : [];
    const requests = rawReqs.map((r) => {
      const output_tokens = r.output_tokens ?? r.completion_tokens ?? 0;
      const reused = r.reused ?? r.cached_tokens ?? 0;
      const prompt_fresh =
        r.prompt_fresh ?? r.prompt_eval_tokens ?? Math.max(0, (r.prompt_tokens || 0) - reused);
      const prompt_ms = r.prompt_ms ?? null;
      const decode_ms = r.decode_ms ?? r.predicted_ms ?? null;
      const duration_s =
        r.duration_s ??
        (r.elapsed_ms != null
          ? r.elapsed_ms / 1000
          : prompt_ms != null || decode_ms != null
          ? ((prompt_ms || 0) + (decode_ms || 0)) / 1000
          : null);
      // Use true decode_tok_s or output_tokens / decode_ms; never divide by prefill+park elapsed_ms!
      const decode_tok_s =
        r.decode_tok_s != null && r.decode_tok_s > 0
          ? r.decode_tok_s
          : decode_ms > 0 && output_tokens > 0
          ? output_tokens / (decode_ms / 1000)
          : 0;
      const prefill_tok_s =
        r.prefill_tok_s != null && r.prefill_tok_s > 0
          ? r.prefill_tok_s
          : prompt_ms > 0 && prompt_fresh > 0
          ? prompt_fresh / (prompt_ms / 1000)
          : 0;
      return {
        ...r,
        time: r.time ?? r.ts,
        finish: r.finish ?? r.finish_reason ?? "done",
        output_tokens,
        reused,
        prompt_fresh,
        prompt_ms,
        decode_ms,
        duration_s,
        prefill_tok_s,
        decode_tok_s,
      };
    });

    const rawLive = raw.live && typeof raw.live === "object" ? raw.live : null;
    const live = rawLive
      ? {
          ...rawLive,
          state:
            rawLive.state ||
            (active.length ? (active[0].phase === "reading" ? "reading" : "generating") : "idle"),
          tok_s: rawLive.tok_s ?? 0,
          tok_s_mean: rawLive.tok_s_mean ?? rawLive.tok_s ?? 0,
          generated:
            rawLive.generated != null
              ? rawLive.generated
              : active.length
              ? active.reduce((s, a) => s + (a.generated || 0), 0)
              : null,
          elapsed_s: rawLive.elapsed_s != null ? rawLive.elapsed_s : active.length ? active[0].elapsed_s : null,
          prompt_tokens:
            rawLive.prompt_tokens ?? rawLive.prompt_total ?? (active.length ? active[0].prompt_tokens : null),
          reused: rawLive.reused ?? (active.length ? active[0].reused : 0),
        }
      : {
          state: active.length
            ? active[0].phase === "reading"
              ? "reading"
              : "generating"
            : raw.state === "ready"
            ? "idle"
            : raw.state || "idle",
          tok_s: raw.tok_per_s || 0,
          tok_s_mean: raw.tok_per_s || 0,
          generated: active.reduce((s, a) => s + (a.generated || 0), 0),
          elapsed_s: active.length ? active[0].elapsed_s : null,
          reused: active.length ? active[0].reused : 0,
        };

    const rawTotals = raw.totals || {};
    const totalReused = rawTotals.reused ?? rawTotals.cached_tokens ?? 0;
    const totals = {
      ...rawTotals,
      output_tokens: rawTotals.output_tokens ?? rawTotals.completion_tokens ?? 0,
      reused: totalReused,
      prompt_eval_tokens:
        rawTotals.prompt_eval_tokens != null
          ? rawTotals.prompt_eval_tokens
          : Math.max(0, (rawTotals.prompt_tokens || 0) - totalReused),
      prompt_ms: rawTotals.prompt_ms ?? 0,
      decode_ms: rawTotals.decode_ms ?? 0,
    };

    const rawLast = raw.last && typeof raw.last === "object" ? raw.last : {};
    const latest = requests.length ? requests[0] : null;
    const lastCached = rawLast.cache_n ?? rawLast.cached_tokens ?? (latest ? latest.reused : 0) ?? 0;
    const lastPromptTotal = rawLast.prompt_tokens ?? (latest ? latest.prompt_tokens : 0) ?? 0;
    const lastPromptFresh =
      rawLast.prompt_n ??
      rawLast.prompt_eval_tokens ??
      Math.max(0, lastPromptTotal - lastCached);
    const lastOut = rawLast.predicted_n ?? rawLast.output_tokens ?? (latest ? latest.output_tokens : 0) ?? 0;
    const lastDecodeMs = rawLast.predicted_ms ?? rawLast.decode_ms ?? (latest ? latest.decode_ms : 0) ?? 0;
    const lastPromptMs = rawLast.prompt_ms ?? (latest ? latest.prompt_ms : 0) ?? 0;
    const lastPredPerSec =
      rawLast.predicted_per_second > 0
        ? rawLast.predicted_per_second
        : lastDecodeMs > 0 && lastOut > 0
        ? lastOut / (lastDecodeMs / 1000)
        : latest && latest.decode_tok_s > 0
        ? latest.decode_tok_s
        : 0;
    const lastPromptPerSec =
      rawLast.prompt_per_second > 0
        ? rawLast.prompt_per_second
        : lastPromptMs > 0 && lastPromptFresh > 0
        ? lastPromptFresh / (lastPromptMs / 1000)
        : latest && latest.prefill_tok_s > 0
        ? latest.prefill_tok_s
        : 0;
    const last = {
      ...rawLast,
      at: rawLast.at ?? (latest ? latest.time : null),
      prompt_ms: lastPromptMs,
      decode_ms: lastDecodeMs,
      predicted_ms: lastDecodeMs,
      prompt_n: lastPromptFresh,
      predicted_n: lastOut,
      cache_n: lastCached,
      prompt_per_second: lastPromptPerSec,
      predicted_per_second: lastPredPerSec,
    };

    const rawHw = raw.hardware || {};
    const rawGpus = Array.isArray(rawHw.gpus) ? rawHw.gpus : [];
    const gpus = rawGpus.map((g, idx) => ({
      index: g.index ?? idx,
      name: g.name || `GPU ${idx}`,
      util: g.util ?? g.util_percent ?? null,
      mem_used: g.mem_used ?? (g.vram_used_mib != null ? g.vram_used_mib * 1048576 : null),
      mem_total: g.mem_total ?? (g.vram_total_mib != null ? g.vram_total_mib * 1048576 : null),
      temp: g.temp ?? g.temp_c ?? null,
      power: g.power ?? null,
      power_limit: g.power_limit ?? null,
    }));
    const hw = {
      ...rawHw,
      cpu: rawHw.cpu ?? rawHw.cpu_percent ?? null,
      ram_used: rawHw.ram_used ?? (rawHw.ram_used_gb != null ? rawHw.ram_used_gb * 1073741824 : null),
      ram_total: rawHw.ram_total ?? (rawHw.ram_total_gb != null ? rawHw.ram_total_gb * 1073741824 : null),
      gpus,
    };
    const st = { ...(raw.static || {}) };
    if (gpus.length === 1) {
      if (hw.gpu_util == null) hw.gpu_util = gpus[0].util;
      if (hw.gpu_mem_used == null) hw.gpu_mem_used = gpus[0].mem_used;
      if (hw.gpu_mem_total == null) hw.gpu_mem_total = gpus[0].mem_total;
      if (hw.gpu_temp == null) hw.gpu_temp = gpus[0].temp;
      if (!st.gpu_name && gpus[0].name) st.gpu_name = gpus[0].name;
    }

    const hist = raw.history
      ? raw.history
      : {
          tok_s: pushHist("tok_s", live.state === "generating" ? live.tok_s || 0 : 0),
          prefill_tok_s_mean: pushHist("prefill_tok_s_mean", live.prefill_tok_s_mean || 0),
          cpu: pushHist("cpu", hw.cpu),
          ram_used: pushHist("ram_used", hw.ram_used),
          gpu_util: pushHist("gpu_util", hw.gpu_util),
          gpu_mem_used: pushHist("gpu_mem_used", hw.gpu_mem_used),
          gpu_temp: pushHist("gpu_temp", hw.gpu_temp),
          ...Object.fromEntries(
            gpus.flatMap((g, i) => [
              [`gpu_util:${i}`, pushHist(`gpu_util:${i}`, g.util)],
              [`gpu_mem_used:${i}`, pushHist(`gpu_mem_used:${i}`, g.mem_used)],
              [`gpu_temp:${i}`, pushHist(`gpu_temp:${i}`, g.temp)],
            ])
          ),
        };

    return {
      ...raw,
      live,
      active,
      requests,
      totals,
      last,
      park: raw.park || null,
      hardware: hw,
      static: st,
      history: hist,
      time: raw.time || Date.now() / 1000,
    };
  }

  function colors() {
    if (ink) return ink;
    const cs = getComputedStyle(document.documentElement);
    ink = {
      accent: cs.getPropertyValue("--chart").trim() || "#7ab7ff",
      warn: cs.getPropertyValue("--warn").trim() || "#f4c97c",
      line: cs.getPropertyValue("--line").trim() || "#252948",
    };
    return ink;
  }

  function drawSpark(cv, values, max) {
    if (!cv) return;
    const pts = (values || []).filter((v) => v != null && Number.isFinite(+v));
    if (values && values._seq != null) pts._seq = values._seq;
    const stamp =
      pts._seq != null
        ? `seq:${pts._seq}:${max || 0}`
        : `${pts.length}:${pts.join(",")}:${max || 0}`;
    if (sparkState.get(cv) === stamp) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = cv.clientWidth;
    const h = cv.clientHeight;
    if (!w || !h) return;
    sparkState.set(cv, stamp);
    if (cv.width !== Math.round(w * dpr)) {
      cv.width = Math.round(w * dpr);
      cv.height = Math.round(h * dpr);
    }
    const ctx = cv.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    if (pts.length < 2) return;
    const top = max || Math.max(1, ...pts) * 1.1;
    const n = 60;
    const step = w / (n - 1);
    const x0 = w - (pts.length - 1) * step;
    const y = (v) => h - 2 - (Math.min(Math.max(0, v), top) / top) * (h - 4);
    const col = colors().accent;
    ctx.beginPath();
    pts.forEach((v, i) => (i ? ctx.lineTo(x0 + i * step, y(v)) : ctx.moveTo(x0, y(v))));
    ctx.strokeStyle = col;
    ctx.lineWidth = 1.6;
    ctx.lineJoin = "round";
    ctx.stroke();
    ctx.lineTo(x0 + (pts.length - 1) * step, h);
    ctx.lineTo(x0, h);
    ctx.closePath();
    const grad = ctx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, col + "55");
    grad.addColorStop(1, col + "00");
    ctx.fillStyle = grad;
    ctx.fill();
  }

  function ticks(svg) {
    const g = svg.querySelector(".gauge__ticks");
    if (!g || g.childNodes.length) return;
    let s = "";
    for (let i = 0; i <= 10; i++) {
      const a = Math.PI * (1 - i / 10);
      const r1 = 66;
      const r2 = i % 5 ? 70 : 73;
      s += `<line x1="${100 + r1 * Math.cos(a)}" y1="${106 - r1 * Math.sin(a)}" x2="${100 + r2 * Math.cos(a)}" y2="${106 - r2 * Math.sin(a)}"/>`;
    }
    g.innerHTML = s;
  }

  function dial(id, value, max, foot, { held = false, caption = "tok/s", badge = "", live = false } = {}) {
    const cardEl = $(id);
    if (!cardEl) return;
    ticks(cardEl.querySelector("svg"));
    cardEl.classList.toggle("is-held", held);
    setText(cardEl.querySelector(".gauge__value span"), caption);
    const badgeEl = $(id + "-badge");
    if (badgeEl) {
      setText(badgeEl, badge);
      badgeEl.hidden = !badge;
      badgeEl.classList.toggle("is-live", !!live);
    }
    const numVal = typeof value === "number" && Number.isFinite(value) ? Math.max(0, value) : 0;
    const f = max > 0 ? Math.max(0, Math.min(1, numVal / max)) : 0;
    cardEl.querySelector(".gauge__needle").style.transform = `rotate(${-90 + 180 * f}deg)`;
    const arc = cardEl.querySelector(".gauge__arc");
    arc.style.strokeDasharray = `${(f * 100).toFixed(2)} 100`;
    arc.style.opacity = f > 0.002 ? "1" : "0";
    const display =
      value == null
        ? "…"
        : typeof value === "string"
        ? value
        : numVal
        ? fmt(numVal, numVal < 100 ? 1 : 0)
        : "0";
    setText(cardEl.querySelector(".gauge__value b"), display);
    setText(cardEl.querySelector(".gauge__max"), fmt(max));
    const footEl = cardEl.querySelector(".gauge-card__foot");
    const html = foot.map(([k, v]) => `<span>${k} <b>${v}</b></span>`).join("");
    if (footEl._html !== html) {
      footEl.innerHTML = html;
      footEl._html = html;
    }
  }

  function getOrCreateCard(map, box, key, label, iconName) {
    let c = map.get(key);
    if (c && c.el.isConnected) {
      setText(c.labelEl, label);
      return c;
    }
    const el = document.createElement("div");
    el.className = "card";
    el.dataset.cardKey = key;
    el.innerHTML =
      `<div class="card__label">${icon(iconName)}<span></span></div>` +
      `<div class="card__value"></div><div class="card__sub"></div><canvas aria-hidden="true"></canvas>`;
    const labelEl = el.querySelector(".card__label span");
    labelEl.textContent = label;
    box.append(el);
    c = {
      el,
      labelEl,
      value: el.querySelector(".card__value"),
      sub: el.querySelector(".card__sub"),
      canvas: el.querySelector("canvas"),
    };
    map.set(key, c);
    return c;
  }

  // Clear stale cards when hardware/disk inventory changes!
  function pruneCards(map, activeKeys) {
    for (const [key, c] of map.entries()) {
      if (!activeKeys.has(key)) {
        c.el.remove();
        map.delete(key);
      }
    }
  }

  function showCard(c, value, unit, sub, { hot = false, na = false } = {}) {
    const html = value == null ? "–" : `${value}${unit ? `<small>${unit}</small>` : ""}`;
    if (c.value._html !== html) {
      c.value.innerHTML = html;
      c.value._html = html;
    }
    setText(c.sub, sub || "");
    c.el.classList.toggle("is-hot", hot);
    c.el.classList.toggle("is-na", na || value == null);
  }

  async function handleCancel(reqId, btn) {
    if (btn) btn.disabled = true;
    try {
      await cancelRequest(reqId || null);
      toast(reqId ? "Cancel requested" : "Stopped active request");
      if (open && !document.hidden) poll();
    } catch (err) {
      if (btn) btn.disabled = false;
      toast("Could not cancel request", err.message || String(err), { kind: "error", ms: 6000 });
      if (err.status === 401) onAuthRequired();
    }
  }

  const stopBtn = $("an-stop");
  if (stopBtn) stopBtn.addEventListener("click", () => handleCancel(null, stopBtn));

  const parkClearBtn = $("an-park-clear");
  if (parkClearBtn) {
    parkClearBtn.addEventListener("click", async () => {
      if (parkClearing) return;
      parkClearing = true;
      parkClearBtn.disabled = true;
      try {
        await clearPark();
        toast("SSD park cleared");
        if (open && !document.hidden) poll();
      } catch (err) {
        toast("Could not clear SSD park", err.message || String(err), { kind: "error", ms: 6000 });
        if (err.status === 401) onAuthRequired();
      } finally {
        parkClearing = false;
        parkClearBtn.disabled = false;
      }
    });
  }

  function renderPark(park) {
    const head = $("an-park-head");
    const box = $("an-park");
    const btn = $("an-park-clear");
    if (!head || !box) return;
    if (!park || typeof park !== "object") {
      head.hidden = true;
      box.hidden = true;
      return;
    }
    head.hidden = false;
    box.hidden = false;
    if (btn) {
      btn.hidden = !park.ssd_enabled;
      btn.disabled = parkClearing;
    }
    const stamp = JSON.stringify(park);
    if (stamp === parkStamp) return;
    parkStamp = stamp;

    const mode = String(park.mode || (park.ssd_enabled ? "ssd" : "ram")).toUpperCase();
    const count = park.count != null ? fmt(park.count) : "0";
    const used = park.used_bytes != null ? Number(park.used_bytes) : 0;
    const max = park.max_bytes != null ? Number(park.max_bytes) : 0;
    const pct = max > 0 ? Math.min(100, Math.max(0, (used / max) * 100)) : 0;
    const barCls = pct >= 95 ? "is-full" : pct >= 85 ? "is-warn" : "";
    const storageHtml = park.ssd_enabled
      ? `${esc(fmtBytes(used))}${max > 0 ? ` / ${esc(fmtBytes(max))}` : ""}` +
        (max > 0
          ? `<div class="an-park__bar"><div class="an-park__fill ${barCls}" style="width:${pct.toFixed(1)}%"></div></div>`
          : "")
      : mode === "OFF"
      ? "Disabled"
      : "RAM only";
    const hits = fmt(park.hits || 0);
    const saves = fmt(park.saves || 0);
    const restores = fmt(park.restores || 0);

    const metaParts = [];
    if (park.dir) metaParts.push(park.dir);
    if (park.min_tokens != null) metaParts.push(`min ${fmt(park.min_tokens)} tok`);
    if (park.save_stride != null) {
      metaParts.push(
        park.save_stride === 0 ? "stride off (evict/shutdown)" : `stride ${fmt(park.save_stride)} tok`
      );
    }

    box.innerHTML =
      `<div class="an-park__grid">` +
      `<div class="an-park__stat"><span class="an-park__label">Mode</span><span class="an-park__val"><span class="badge ${
        mode === "OFF" ? "" : "badge--accent"
      }">${esc(mode)}</span></span></div>` +
      `<div class="an-park__stat"><span class="an-park__label">Parked</span><span class="an-park__val">${esc(count)}</span></div>` +
      `<div class="an-park__stat"><span class="an-park__label">SSD Usage</span><span class="an-park__val">${storageHtml}</span></div>` +
      `<div class="an-park__stat"><span class="an-park__label">Hits / Saves / Restores</span><span class="an-park__val">${esc(
        `${hits} / ${saves} / ${restores}`
      )}</span></div>` +
      `</div>` +
      (metaParts.length ? `<div class="an-park__meta" title="${esc(metaParts.join(" · "))}">${esc(metaParts.join(" · "))}</div>` : "");
  }

  function renderRequests(active, requests, now) {
    const box = $("an-reqs");
    const meta = $("an-req-meta");
    if (!box) return;
    const aList = Array.isArray(active) ? active : [];
    const rList = Array.isArray(requests) ? requests : [];
    setText(
      meta,
      aList.length
        ? `${aList.length} active · ${rList.length} recent`
        : rList.length
        ? `Last ${rList.length} finished`
        : ""
    );
    const stamp = JSON.stringify([
      aList,
      rList.map((r) => [r.id, r.time, r.finish, r.output_tokens, r.prefill_tok_s, r.decode_tok_s]),
    ]);
    if (stamp === reqStamp) return;
    reqStamp = stamp;
    if (!aList.length && !rList.length) {
      box.innerHTML = `<div class="an-reqs__empty">No requests recorded yet since the server started.</div>`;
      return;
    }
    const rows = [];
    for (const a of aList) {
      const phase = a.phase || (a.state === "reading" ? "reading" : "generating");
      const pt =
        phase === "reading" && a.prompt_total > 0 && a.prompt_read != null
          ? `${fmt(a.prompt_read)} / ${fmt(a.prompt_total)}`
          : a.prompt_tokens != null
          ? fmt(a.prompt_tokens)
          : a.prompt_total != null
          ? fmt(a.prompt_total)
          : "–";
      const cacheNote = a.reused > 0 ? `<span class="an-reqs__sub">${fmt(a.reused)} cached</span>` : "";
      const outTxt = a.max_tokens ? `${fmt(a.generated || 0)} / ${fmt(a.max_tokens)}` : fmt(a.generated || 0);
      const pfTxt = a.prefill_tok_s > 0 ? `${fmt(a.prefill_tok_s)} tok/s` : phase === "reading" ? "reading…" : "–";
      const decRate = a.tok_s > 0 ? a.tok_s : a.tok_s_mean > 0 ? a.tok_s_mean : 0;
      const decTxt = decRate > 0 ? `${fmt(decRate, 1)} tok/s` : "–";
      const durTxt = a.elapsed_s != null ? `${fmt(a.elapsed_s, 1)}s` : "–";
      const idAttr = a.id ? ` data-cancel-id="${esc(a.id)}"` : "";
      rows.push(`<tr class="is-active">
        <td>Now</td>
        <td><span class="an-tag an-tag--live">${esc(phase)}</span></td>
        <td class="num">${pt}${cacheNote}</td>
        <td class="num">${outTxt}</td>
        <td class="num">${pfTxt}</td>
        <td class="num">${decTxt}</td>
        <td class="num">${durTxt}</td>
        <td class="num"><button type="button" class="an-reqs__btn"${idAttr}>Stop</button></td>
      </tr>`);
    }
    for (const r of rList) {
      const finish = r.finish || "done";
      const tagCls = ["cancel", "disconnect", "length", "error", "timeout"].includes(finish)
        ? "an-tag an-tag--warn"
        : "an-tag";
      const fresh = r.prompt_fresh != null ? r.prompt_fresh : Math.max(0, (r.prompt_tokens || 0) - (r.reused || 0));
      const cacheNote = r.reused > 0 ? `<span class="an-reqs__sub">+${fmt(r.reused)} cached</span>` : "";
      const pfTxt =
        r.prefill_tok_s > 0 ? `${fmt(r.prefill_tok_s)} tok/s` : fresh === 0 && r.reused > 0 ? "cached" : "–";
      const decTxt = r.decode_tok_s > 0 ? `${fmt(r.decode_tok_s, 1)} tok/s` : "–";
      const durTxt = r.duration_s != null ? `${fmt(r.duration_s, 1)}s` : "–";
      const title = r.time ? `${fmtClock(r.time)} (${ago(r.time, now)})` : "";
      rows.push(`<tr>
        <td title="${esc(title)}">${esc(fmtClock(r.time))}</td>
        <td><span class="${tagCls}">${esc(finish)}</span></td>
        <td class="num">${fmt(fresh)}${cacheNote}</td>
        <td class="num">${fmt(r.output_tokens || 0)}</td>
        <td class="num">${pfTxt}</td>
        <td class="num">${decTxt}</td>
        <td class="num">${durTxt}</td>
        <td class="num"></td>
      </tr>`);
    }
    box.innerHTML = `<div class="an-reqs__wrap"><table><thead><tr>
      <th>Time</th><th>Status</th><th class="num">Prompt (fresh)</th><th class="num">Output</th>
      <th class="num">Prefill</th><th class="num">Decode</th><th class="num">Time</th><th class="num"></th>
    </tr></thead><tbody>${rows.join("")}</tbody></table></div>`;
    box.querySelectorAll(".an-reqs__btn").forEach((b) => {
      b.addEventListener("click", () => handleCancel(b.dataset.cancelId || null, b));
    });
  }

  function render(d) {
    const live = d.live || {};
    const hw = d.hardware || {};
    const hist = d.history || {};
    const st = d.static || {};
    const last = d.last || {};
    const active = Array.isArray(d.active) ? d.active : [];
    const requests = Array.isArray(d.requests) ? d.requests : [];
    const now = d.time || Date.now() / 1000;
    const state = live.state || "idle";
    lastActive = state === "generating" || state === "reading" || active.length > 0;

    const names = { idle: "Idle", reading: "Reading prompt", generating: "Generating", unloaded: "Unloaded", loading: "Loading engine" };
    let stateText = names[state] || state;
    if (state === "reading" && live.prompt_total) {
      const pct = Math.min(100, Math.round((100 * (live.prompt_read || 0)) / live.prompt_total));
      stateText += ` · ${pct}%`;
    } else if (state === "generating") {
      if (live.phase && live.phase !== "reading the prompt") {
        stateText = live.phase[0].toUpperCase() + live.phase.slice(1);
      }
      if (live.generated != null) stateText += ` · ${fmt(live.generated)} tok`;
      if (live.elapsed_s != null) stateText += ` · ${fmt(live.elapsed_s, 0)}s`;
    }
    if (live.queued) stateText += ` · ${live.queued} queued`;
    setText($("an-state-text"), stateText);
    const dot = $("an-state").querySelector(".dot");
    const cls =
      state === "generating" || state === "reading" || state === "loading"
        ? "dot is-busy"
        : state === "unloaded"
        ? "dot"
        : "dot is-on";
    if (dot.className !== cls) dot.className = cls;

    if (stopBtn) {
      stopBtn.hidden = !(active.length > 0 || state === "reading" || state === "generating");
      stopBtn.disabled = false;
    }

    const t = d.totals || {};
    setText(
      $("an-facts"),
      [
        d.model,
        d.max_context ? `${fmt(d.max_context)} ctx` : null,
        t.requests ? `${fmt(t.requests)} req${t.requests === 1 ? "" : "s"}` : null,
        t.output_tokens ? `${fmt(t.output_tokens)} tokens written` : null,
      ]
        .filter(Boolean)
        .join(" · ")
    );

    const lastAge = last.at ? ago(last.at, now) : "";

    // Decode dial
    const lastDecode =
      last.predicted_per_second > 0
        ? last.predicted_per_second
        : last.predicted_ms > 0 && last.predicted_n > 0
        ? last.predicted_n / (last.predicted_ms / 1000)
        : null;
    const avgDecode = t.decode_ms > 0 && t.output_tokens > 0 ? t.output_tokens / (t.decode_ms / 1000) : null;
    const histDec = (hist.tok_s || []).filter((v) => typeof v === "number" && v > 0);
    const liveDec =
      state === "generating"
        ? live.tok_s > 0
          ? live.tok_s
          : live.tok_s_mean > 0
          ? live.tok_s_mean
          : 0
        : 0;
    const maxDecode = niceMax(Math.max(liveDec, lastDecode || 0, ...histDec), 30);
    const footD = [
      ["Last answer", lastDecode ? `${fmt(lastDecode, 1)} tok/s` : "–"],
      ["Run avg", avgDecode ? `${fmt(avgDecode, 1)} tok/s` : "–"],
      ...(state === "generating" && live.tok_s_mean ? [["This answer", `${fmt(live.tok_s_mean, 1)} tok/s`]] : []),
    ];
    if (state === "generating") {
      dial("g-decode", liveDec, maxDecode, footD, { held: false, caption: "tok/s · live", badge: "Live", live: true });
    } else if (state === "reading") {
      dial("g-decode", 0, maxDecode, footD, { held: true, caption: "waiting for prompt", badge: "Reading" });
    } else if (lastDecode) {
      dial("g-decode", lastDecode, maxDecode, footD, {
        held: true,
        caption: lastAge ? `tok/s · last (${lastAge})` : "tok/s · last answer",
        badge: lastAge ? `Idle · ${lastAge}` : "Idle",
      });
    } else {
      dial("g-decode", 0, maxDecode, footD, { held: true, caption: "tok/s", badge: "Idle" });
    }
    drawSpark($("g-decode-spark"), hist.tok_s, maxDecode);

    // Prefill dial
    const lastPrefill =
      last.prompt_per_second > 0
        ? last.prompt_per_second
        : last.prompt_ms > 0 && last.prompt_n > 0
        ? last.prompt_n / (last.prompt_ms / 1000)
        : null;
    const livePrefill =
      typeof live.prefill_tok_s_mean === "number" && live.prefill_tok_s_mean > 0 ? live.prefill_tok_s_mean : null;
    const freshTotal =
      t.prompt_eval_tokens != null ? t.prompt_eval_tokens : Math.max(0, (t.prompt_tokens || 0) - (t.reused || 0));
    const avgPrefill = t.prompt_ms > 0 && freshTotal > 0 ? freshTotal / (t.prompt_ms / 1000) : null;
    const histPf = (hist.prefill_tok_s_mean || []).filter((v) => typeof v === "number" && v > 0);
    const maxPrefill = niceMax(Math.max(livePrefill || 0, lastPrefill || 0, ...histPf), 500);
    const footP = [
      [
        "Last prompt",
        lastPrefill
          ? `${fmt(last.prompt_n)} fresh at ${fmt(lastPrefill)} tok/s`
          : last.cache_n > 0
          ? `${fmt(last.cache_n)} cached`
          : "–",
      ],
      ["Run avg", avgPrefill > 0 ? `${fmt(avgPrefill)} tok/s` : "–"],
      ...(state !== "idle" && live.reused > 0 ? [["Cache hit", `${fmt(live.reused)} tok`]] : []),
    ];
    if (state === "reading") {
      dial("g-prefill", livePrefill, maxPrefill, footP, {
        held: false,
        caption: livePrefill ? "tok/s · reading" : "reading first chunk…",
        badge: "Reading",
        live: true,
      });
    } else if (state === "generating") {
      if (livePrefill) {
        dial("g-prefill", livePrefill, maxPrefill, footP, {
          held: false,
          caption: "tok/s · this prompt",
          badge: "This request",
        });
      } else if (live.reused > 0 && live.prompt_tokens && live.reused >= live.prompt_tokens - 1) {
        dial("g-prefill", "cached", maxPrefill, footP, {
          held: true,
          caption: `${fmt(live.reused)} tok from cache`,
          badge: "Cache hit",
        });
      } else {
        dial("g-prefill", lastPrefill || 0, maxPrefill, footP, {
          held: true,
          caption: "tok/s · short prompt",
          badge: "This request",
        });
      }
    } else if (lastPrefill) {
      dial("g-prefill", lastPrefill, maxPrefill, footP, {
        held: true,
        caption: lastAge ? `tok/s · last (${lastAge})` : "tok/s · last prompt",
        badge: lastAge ? `Idle · ${lastAge}` : "Idle",
      });
    } else {
      dial("g-prefill", 0, maxPrefill, footP, { held: true, caption: "tok/s", badge: "Idle" });
    }
    drawSpark($("g-prefill-spark"), hist.prefill_tok_s_mean, maxPrefill);

    renderRequests(active, requests, now);
    renderPark(d.park);

    // Hardware cards (with stale card pruning when device inventory changes!)
    const box = $("an-cards");
    const activeHwKeys = new Set();

    const addHw = (key, label, ico, val, unit, sub, sparkData, sparkMax, opts = {}) => {
      activeHwKeys.add(key);
      const c = getOrCreateCard(hwCards, box, key, label, ico);
      showCard(c, val, unit, sub, opts);
      drawSpark(c.canvas, sparkData, sparkMax);
    };

    const gpus = Array.isArray(hw.gpus) && hw.gpus.length ? hw.gpus : null;
    if (gpus && gpus.length > 1) {
      for (let i = 0; i < gpus.length; i++) {
        const g = gpus[i];
        const tag = g.name ? `GPU ${i} · ${g.name}` : `GPU ${i}`;
        addHw(`gpu:${i}:util`, `GPU ${i} load`, "chart", g.util != null ? fmt(g.util) : null, "%", tag, hist[`gpu_util:${i}`], 100);
        const vt = g.mem_total || null;
        addHw(
          `gpu:${i}:vram`,
          `GPU ${i} VRAM`,
          "layers",
          g.mem_used != null ? fmt(gib(g.mem_used), 1) : null,
          vt ? `/ ${fmt(gib(vt), 1)} GB` : "GB",
          g.mem_used != null && vt ? `${fmt((100 * g.mem_used) / vt)}% used` : "",
          hist[`gpu_mem_used:${i}`],
          vt
        );
        if (g.temp != null) {
          addHw(
            `gpu:${i}:temp`,
            `GPU ${i} temp`,
            "sparkle",
            fmt(g.temp),
            "°C",
            g.power != null ? `${fmt(g.power)} W${g.power_limit ? ` / ${fmt(g.power_limit)} W` : ""}` : "",
            hist[`gpu_temp:${i}`],
            100,
            { hot: g.temp >= 83 }
          );
        }
      }
    } else {
      if (hw.gpu_util != null || st.gpu_name) {
        addHw("gpu", "GPU load", "chart", hw.gpu_util != null ? fmt(hw.gpu_util) : null, "%", st.gpu_name || "GPU", hist.gpu_util, 100);
      }
      const vt =
        hw.gpu_mem_total != null
          ? hw.gpu_mem_total
          : st.gpu_vram_total_mib
          ? st.gpu_vram_total_mib * 1048576
          : null;
      if (hw.gpu_mem_used != null || vt != null) {
        addHw(
          "vram",
          "VRAM",
          "layers",
          hw.gpu_mem_used != null ? fmt(gib(hw.gpu_mem_used), 1) : null,
          vt ? `/ ${fmt(gib(vt), 1)} GB` : "GB",
          hw.gpu_mem_used != null && vt ? `${fmt((100 * hw.gpu_mem_used) / vt)}% used` : "",
          hist.gpu_mem_used,
          vt || null
        );
      }
      if (hw.gpu_temp != null) {
        addHw(
          "gtemp",
          "GPU temperature",
          "sparkle",
          fmt(hw.gpu_temp),
          "°C",
          hw.gpu_power != null ? `${fmt(hw.gpu_power)} W${hw.gpu_power_limit ? ` of ${fmt(hw.gpu_power_limit)} W` : ""}` : "",
          hist.gpu_temp,
          100,
          { hot: hw.gpu_temp >= 83 }
        );
      }
    }

    if (hw.cpu != null || st.cpu_name) {
      addHw(
        "cpu",
        "CPU load",
        "cpu",
        hw.cpu != null ? fmt(hw.cpu) : null,
        "%",
        st.cpu_name ? `${st.cpu_name}${st.threads ? ` · ${st.threads} threads` : ""}` : "",
        hist.cpu,
        100
      );
    }
    if (hw.cpu_temp != null) {
      addHw(
        "ctemp",
        "CPU temperature",
        "sparkle",
        fmt(hw.cpu_temp),
        "°C",
        `from ${hw.cpu_temp_source || "sensors"}`,
        hist.cpu_temp,
        105,
        { hot: hw.cpu_temp >= 90 }
      );
    }
    if (hw.ram_used != null || hw.ram_total != null) {
      addHw(
        "ram",
        "RAM",
        "database",
        hw.ram_used != null ? fmt(gib(hw.ram_used), 1) : null,
        hw.ram_total ? `/ ${fmt(gib(hw.ram_total), 0)} GB` : "GB",
        hw.ram_used != null && hw.ram_total ? `${fmt((100 * hw.ram_used) / hw.ram_total)}% used` : "",
        hist.ram_used,
        hw.ram_total || null,
        { hot: !!(hw.ram_total && hw.ram_used / hw.ram_total > 0.93) }
      );
    }
    if (hw.gpu_pcie_rx_mb != null) {
      addHw(
        "pcie",
        "PCIe to GPU",
        "arrow-down",
        fmt(hw.gpu_pcie_rx_mb / 1024, 2),
        "GB/s",
        hw.gpu_pcie_gen ? `Gen ${hw.gpu_pcie_gen} x${hw.gpu_pcie_width || "?"}` : "",
        hist.gpu_pcie_rx_mb,
        null
      );
    }
    pruneCards(hwCards, activeHwKeys);
    const hwHead = $("an-hw-h");
    if (hwHead) hwHead.hidden = activeHwKeys.size === 0;

    // Disks (also prune stale disk cards!)
    const disks = Array.isArray(hw.disks) ? hw.disks : [];
    const activeDiskKeys = new Set();
    const dbox = $("an-disks");
    $("an-disks-h").hidden = !disks.length;
    for (const dk of disks) {
      const k = "disk:" + (dk.key || dk.name);
      activeDiskKeys.add(k);
      const label = `${dk.name}${dk.letters && dk.letters.length ? ` (${dk.letters.join(" ")})` : ""}`;
      const c = getOrCreateCard(diskCards, dbox, k, label, "database");
      const fill = dk.total ? ` · ${fmt((100 * dk.used) / dk.total)}% full` : "";
      showCard(
        c,
        fmt(dk.busy),
        "% busy",
        `${dk.model ? dk.model + " · " : ""}R ${fmt(dk.read_mb, dk.read_mb < 10 ? 1 : 0)} · W ${fmt(
          dk.write_mb,
          dk.write_mb < 10 ? 1 : 0
        )} MB/s${fill}`
      );
      drawSpark(c.canvas, hist[`disk_rw:${dk.key}`], null);
    }
    pruneCards(diskCards, activeDiskKeys);

    const notes = [];
    if (st.gpu_note) notes.push(st.gpu_note);
    setText($("an-note"), notes.join(" "));
  }

  async function poll() {
    timer = 0;
    if (!open || document.hidden) return;
    if (!inflight) {
      inflight = true;
      try {
        const data = await fetchLive();
        render(normalizeLivePayload(data));
        failures = 0;
      } catch (err) {
        failures++;
        lastActive = false;
        const dot = $("an-state").querySelector(".dot");
        if (err.status === 401) {
          setText($("an-state-text"), "API key required");
          dot.className = "dot is-warn";
          onAuthRequired();
        } else {
          setText(
            $("an-state-text"),
            failures > 2 ? `Server unreachable (${err.message || "error"})` : "Connecting…"
          );
          dot.className = failures > 2 ? "dot is-off" : "dot";
        }
      }
      inflight = false;
    }
    // Adaptive polling: 350ms when reading/generating or active requests exist, 1200ms when idle, 4s on failures
    const delay = failures > 2 ? 4000 : lastActive ? 350 : 1200;
    if (open && !document.hidden) timer = setTimeout(poll, delay);
  }

  function start() {
    if (!timer) poll();
  }
  function stop() {
    if (timer) {
      clearTimeout(timer);
      timer = 0;
    }
  }

  function onThemeChange() {
    ink = null;
    sparkState.delete($("g-decode-spark"));
    sparkState.delete($("g-prefill-spark"));
    for (const c of hwCards.values()) sparkState.delete(c.canvas);
    for (const c of diskCards.values()) sparkState.delete(c.canvas);
  }

  function setOpen(isOpen) {
    open = !!isOpen;
    if (open && !document.hidden) start();
    else stop();
  }

  document.addEventListener("visibilitychange", () => {
    if (open && !document.hidden) start();
    else stop();
  });

  return { setOpen, onThemeChange, poll };
}
