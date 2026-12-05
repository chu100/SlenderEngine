// serve/web2/analytics.js - the Analytics tab: decode and prefill dials with 60s sparklines, active & recent
// requests tracker (with Stop button for stuck/orphaned requests), hardware and disks. Polls GET /v1/live once a
// second, only while the tab is open and the page is in front.
"use strict";
(function () {
  const $a = (id) => document.getElementById(id);
  const fmtA = (n, d = 0) => (n == null || Number.isNaN(+n) ? "–" : Number(n).toLocaleString(undefined, {maximumFractionDigits: d, minimumFractionDigits: d}));
  const gib = (b) => b / 1073741824;
  let open = false, timer = 0, inflight = false, failures = 0;
  let reqStamp = "";

  // ---------------------------------------------------------------- formatting
  function niceMax(v, floor) {
    const x = Math.max(floor, (v || 0) * 1.15);
    const p = Math.pow(10, Math.floor(Math.log10(x)));
    for (const m of [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) if (m * p >= x) return m * p;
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
    try { return new Date(ts * 1000).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit", second: "2-digit"}); }
    catch (_) { return "–"; }
  }
  function esc(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" }[ch]));
  }
  function setText(el, v) { if (el && el.textContent !== v) el.textContent = v; }

  // ---------------------------------------------------------------- dials & sparklines
  const sparkState = new WeakMap();
  let ink = null;
  function colors() {
    if (ink) return ink;
    const cs = getComputedStyle(document.documentElement);
    ink = {accent: cs.getPropertyValue("--chart").trim() || "#7ab7ff", warn: cs.getPropertyValue("--warn").trim() || "#f4c97c",
           line: cs.getPropertyValue("--line").trim() || "#252948"};
    return ink;
  }
  function drawSpark(cv, values, max) {
    if (!cv) return;
    const pts = (values || []).filter((v) => v != null && Number.isFinite(+v));
    const stamp = pts.length + ":" + pts.slice(-4).join(",") + ":" + (max || 0);
    if (sparkState.get(cv) === stamp) return;
    sparkState.set(cv, stamp);
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = cv.clientWidth, h = cv.clientHeight;
    if (!w || !h) return;
    if (cv.width !== Math.round(w * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
    const ctx = cv.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    if (pts.length < 2) return;
    const top = max || Math.max(1, ...pts) * 1.1, n = 60, step = w / (n - 1), x0 = w - (pts.length - 1) * step;
    const y = (v) => h - 2 - (Math.min(Math.max(0, v), top) / top) * (h - 4);
    const col = colors().accent;
    ctx.beginPath();
    pts.forEach((v, i) => (i ? ctx.lineTo(x0 + i * step, y(v)) : ctx.moveTo(x0, y(v))));
    ctx.strokeStyle = col; ctx.lineWidth = 1.6; ctx.lineJoin = "round"; ctx.stroke();
    ctx.lineTo(x0 + (pts.length - 1) * step, h); ctx.lineTo(x0, h); ctx.closePath();
    const grad = ctx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, col + "55"); grad.addColorStop(1, col + "00");
    ctx.fillStyle = grad; ctx.fill();
  }
  function ticks(svg) {
    const g = svg.querySelector(".gauge__ticks");
    if (g.childNodes.length) return;
    let s = "";
    for (let i = 0; i <= 10; i++) {
      const a = Math.PI * (1 - i / 10), r1 = 66, r2 = i % 5 ? 70 : 73;
      s += `<line x1="${100 + r1 * Math.cos(a)}" y1="${106 - r1 * Math.sin(a)}" x2="${100 + r2 * Math.cos(a)}" y2="${106 - r2 * Math.sin(a)}"/>`;
    }
    g.innerHTML = s;
  }
  // value null: not known yet ("…", needle resets to 0); value string (e.g. "cached"): shown verbatim
  function dial(id, value, max, foot, {held = false, caption = "tok/s", badge = "", live = false} = {}) {
    const card = $a(id);
    ticks(card.querySelector("svg"));
    card.classList.toggle("is-held", held);
    setText(card.querySelector(".gauge__value span"), caption);
    const badgeEl = $a(id + "-badge");
    if (badgeEl) {
      setText(badgeEl, badge);
      badgeEl.hidden = !badge;
      badgeEl.classList.toggle("is-live", !!live);
    }
    const numVal = typeof value === "number" && Number.isFinite(value) ? Math.max(0, value) : 0;
    const f = max > 0 ? Math.max(0, Math.min(1, numVal / max)) : 0;
    card.querySelector(".gauge__needle").style.transform = `rotate(${-90 + 180 * f}deg)`;
    const arc = card.querySelector(".gauge__arc");
    arc.style.strokeDasharray = `${(f * 100).toFixed(2)} 100`;
    arc.style.opacity = f > 0.002 ? "1" : "0";        // a round cap would leave a dot at zero
    const display = value == null ? "…" : typeof value === "string" ? value : (numVal ? fmtA(numVal, numVal < 100 ? 1 : 0) : "0");
    setText(card.querySelector(".gauge__value b"), display);
    setText(card.querySelector(".gauge__max"), fmtA(max));
    const footEl = card.querySelector(".gauge-card__foot");
    const html = foot.map(([k, v]) => `<span>${k} <b>${v}</b></span>`).join("");
    if (footEl._html !== html) { footEl.innerHTML = html; footEl._html = html; }
  }

  // ---------------------------------------------------------------- cards
  const cards = new Map();
  function card(box, key, label, iconName) {
    let c = cards.get(key);
    if (c && c.el.isConnected) return c;
    const el = document.createElement("div");
    el.className = "card";
    el.innerHTML = `<div class="card__label">${SlenderIcons.icon(iconName)}<span></span></div><div class="card__value"></div>` +
      `<div class="card__sub"></div><canvas aria-hidden="true"></canvas>`;
    el.querySelector(".card__label span").textContent = label;
    box.append(el);
    c = {el, value: el.querySelector(".card__value"), sub: el.querySelector(".card__sub"), canvas: el.querySelector("canvas")};
    cards.set(key, c);
    return c;
  }
  function show(c, value, unit, sub, {hot = false, na = false} = {}) {
    const html = value == null ? "–" : `${value}${unit ? `<small>${unit}</small>` : ""}`;
    if (c.value._html !== html) { c.value.innerHTML = html; c.value._html = html; }
    setText(c.sub, sub || "");
    c.el.classList.toggle("is-hot", hot);
    c.el.classList.toggle("is-na", na || value == null);
  }

  // ---------------------------------------------------------------- cancel active request
  async function cancelActive(reqId, btn) {
    if (btn) btn.disabled = true;
    try {
      await fetch("v1/cancel", {
        method: "POST",
        headers: Object.assign({"Content-Type": "application/json"}, headers()),
        body: JSON.stringify(reqId ? {id: reqId} : {}),
      });
    } catch (_) {}
    if (open && !document.hidden) poll();
  }
  const stopBtn = $a("an-stop");
  if (stopBtn) stopBtn.addEventListener("click", () => cancelActive(null, stopBtn));

  // ---------------------------------------------------------------- recent requests table
  function renderRequests(active, requests, now) {
    const box = $a("an-reqs");
    const meta = $a("an-req-meta");
    if (!box) return;
    const aList = Array.isArray(active) ? active : [];
    const rList = Array.isArray(requests) ? requests : [];
    setText(meta, aList.length
      ? `${aList.length} active · ${rList.length} recent`
      : rList.length ? `Last ${rList.length} finished` : "");
    const stamp = JSON.stringify([aList, rList.map((r) => [r.id, r.time, r.finish, r.output_tokens, r.prefill_tok_s, r.decode_tok_s])]);
    if (stamp === reqStamp) return;
    reqStamp = stamp;
    if (!aList.length && !rList.length) {
      box.innerHTML = `<div class="an-reqs__empty">No requests recorded yet since the server started.</div>`;
      return;
    }
    const rows = [];
    for (const a of aList) {
      const phase = a.phase || (a.state === "reading" ? "reading" : "generating");
      const pt = a.prompt_tokens != null ? fmtA(a.prompt_tokens) : "–";
      const cacheNote = a.reused > 0 ? `<span class="an-reqs__sub">${fmtA(a.reused)} cached</span>` : "";
      const outTxt = a.max_tokens ? `${fmtA(a.generated || 0)} / ${fmtA(a.max_tokens)}` : fmtA(a.generated || 0);
      const pfTxt = a.prefill_tok_s > 0 ? `${fmtA(a.prefill_tok_s)} tok/s` : (a.state === "reading" ? "reading…" : "–");
      const decTxt = a.tok_s > 0 ? `${fmtA(a.tok_s, 1)} tok/s` : "–";
      const durTxt = a.elapsed_s != null ? `${fmtA(a.elapsed_s, 1)}s` : "–";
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
      const tagCls = (finish === "cancel" || finish === "disconnect" || finish === "length" || finish === "error" || finish === "timeout")
        ? "an-tag an-tag--warn" : "an-tag";
      const fresh = r.prompt_fresh != null ? r.prompt_fresh : Math.max(0, (r.prompt_tokens || 0) - (r.reused || 0));
      const cacheNote = r.reused > 0 ? `<span class="an-reqs__sub">+${fmtA(r.reused)} cached</span>` : "";
      const pfTxt = r.prefill_tok_s > 0 ? `${fmtA(r.prefill_tok_s)} tok/s` : (fresh === 0 && r.reused > 0 ? "cached" : "–");
      const decTxt = r.decode_tok_s > 0 ? `${fmtA(r.decode_tok_s, 1)} tok/s` : "–";
      const durTxt = r.duration_s != null ? `${fmtA(r.duration_s, 1)}s` : "–";
      const title = r.time ? `${fmtClock(r.time)} (${ago(r.time, now)})` : "";
      rows.push(`<tr>
        <td title="${esc(title)}">${esc(fmtClock(r.time))}</td>
        <td><span class="${tagCls}">${esc(finish)}</span></td>
        <td class="num">${fmtA(fresh)}${cacheNote}</td>
        <td class="num">${fmtA(r.output_tokens || 0)}</td>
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
      b.addEventListener("click", () => cancelActive(b.dataset.cancelId || null, b));
    });
  }

  // ---------------------------------------------------------------- one reading
  function render(d) {
    const live = d.live || {}, hw = d.hardware || {}, hist = d.history || {}, st = d.static || {}, last = d.last || {};
    const active = Array.isArray(d.active) ? d.active : [];
    const requests = Array.isArray(d.requests) ? d.requests : [];
    const now = d.time || Date.now() / 1000;
    const state = live.state || "idle";

    // state strip: show exact active phase (thinking / answering / reading) + elapsed + Stop button
    const names = {idle: "Idle", reading: "Reading the prompt", generating: "Writing", unloaded: "Not loaded"};
    let stateText = names[state] || state;
    if (state === "reading" && live.prompt_total) {
      const pct = Math.min(100, Math.round((100 * (live.prompt_read || 0)) / live.prompt_total));
      stateText += ` · ${pct}%`;
    } else if (state === "generating") {
      if (live.phase && live.phase !== "reading the prompt") stateText = live.phase[0].toUpperCase() + live.phase.slice(1);
      if (live.generated != null) stateText += ` · ${fmtA(live.generated)} tok`;
      if (live.elapsed_s != null) stateText += ` · ${fmtA(live.elapsed_s, 0)}s`;
    }
    if (live.queued) stateText += ` · ${live.queued} waiting`;
    setText($a("an-state-text"), stateText);
    const dot = $a("an-state").querySelector(".dot");
    const cls = state === "generating" || state === "reading" ? "dot is-busy" : state === "unloaded" ? "dot" : "dot is-on";
    if (dot.className !== cls) dot.className = cls;
    if (stopBtn) {
      stopBtn.hidden = !(active.length > 0 || state === "reading" || state === "generating");
      stopBtn.disabled = false;
    }
    const t = d.totals || {};
    setText($a("an-facts"), [d.model, d.max_context ? `${fmtA(d.max_context)} context` : null,
      t.requests ? `${fmtA(t.requests)} req${t.requests === 1 ? "" : "s"}` : null,
      t.output_tokens ? `${fmtA(t.output_tokens)} tokens written` : null].filter(Boolean).join(" · "));

    const lastAge = last.at ? ago(last.at, now) : "";

    // decode: live while generating, waiting while reading, cleanly held with age while idle
    const lastDecode = last.predicted_per_second > 0 ? last.predicted_per_second
      : (last.predicted_ms > 0 && last.predicted_n > 1 ? last.predicted_n / (last.predicted_ms / 1000) : null);
    const avgDecode = t.decode_ms > 0 && t.output_tokens > 0 ? t.output_tokens / (t.decode_ms / 1000) : null;
    const histDec = (hist.tok_s || []).filter((v) => typeof v === "number" && v > 0);
    const liveDec = state === "generating" && live.tok_s > 0 ? live.tok_s : 0;
    const maxDecode = niceMax(Math.max(liveDec, lastDecode || 0, ...histDec), 30);
    const footD = [
      ["Last answer", lastDecode ? `${fmtA(lastDecode, 1)} tok/s` : "–"],
      ["Run avg", avgDecode ? `${fmtA(avgDecode, 1)} tok/s` : "–"],
      ...(state === "generating" && live.tok_s_mean ? [["This answer", `${fmtA(live.tok_s_mean, 1)} tok/s`]] : []),
    ];
    if (state === "generating") {
      dial("g-decode", liveDec, maxDecode, footD, {held: false, caption: "tok/s · live", badge: "Live", live: true});
    } else if (state === "reading") {
      dial("g-decode", 0, maxDecode, footD, {held: true, caption: "waiting for prompt", badge: "Reading"});
    } else if (lastDecode) {
      dial("g-decode", lastDecode, maxDecode, footD, {
        held: true, caption: lastAge ? `tok/s · last (${lastAge})` : "tok/s · last answer", badge: lastAge ? `Idle · ${lastAge}` : "Idle"
      });
    } else {
      dial("g-decode", 0, maxDecode, footD, {held: true, caption: "tok/s", badge: "Idle"});
    }
    drawSpark($a("g-decode-spark"), hist.tok_s, maxDecode);

    // prefill: ALWAYS trust the engine's exact fresh-token rate (live.prefill_tok_s_mean) instead of noisy poll deltas.
    // While generating, show THIS request's prefill rate (not the stale previous request's `last`).
    const lastPrefill = last.prompt_per_second > 0 ? last.prompt_per_second
      : (last.prompt_ms > 0 && last.prompt_n > 0 ? last.prompt_n / (last.prompt_ms / 1000) : null);
    const livePrefill = typeof live.prefill_tok_s_mean === "number" && live.prefill_tok_s_mean > 0 ? live.prefill_tok_s_mean : null;
    const freshTotal = Math.max(0, (t.prompt_tokens || 0) - (t.reused || 0));
    const avgPrefill = t.prompt_ms > 0 && freshTotal > 0 ? freshTotal / (t.prompt_ms / 1000) : null;
    const histPf = (hist.prefill_tok_s_mean || []).filter((v) => typeof v === "number" && v > 0);
    const maxPrefill = niceMax(Math.max(livePrefill || 0, lastPrefill || 0, ...histPf), 500);
    const footP = [
      ["Last prompt", lastPrefill ? `${fmtA(last.prompt_n)} fresh at ${fmtA(lastPrefill)} tok/s`
        : (last.cache_n > 0 ? `${fmtA(last.cache_n)} cached` : "–")],
      ["Run avg", avgPrefill > 0 ? `${fmtA(avgPrefill)} tok/s` : "–"],
      ...(state !== "idle" && live.reused > 0 ? [["Cache hit", `${fmtA(live.reused)} tok`]] : []),
    ];
    if (state === "reading") {
      dial("g-prefill", livePrefill, maxPrefill, footP, {
        held: false, caption: livePrefill ? "tok/s · reading" : "reading first chunk…", badge: "Reading", live: true
      });
    } else if (state === "generating") {
      if (livePrefill) {
        dial("g-prefill", livePrefill, maxPrefill, footP, {held: false, caption: "tok/s · this prompt", badge: "This request"});
      } else if (live.reused > 0 && live.prompt_tokens && live.reused >= live.prompt_tokens - 1) {
        dial("g-prefill", "cached", maxPrefill, footP, {held: true, caption: `${fmtA(live.reused)} tok from cache`, badge: "Cache hit"});
      } else {
        dial("g-prefill", lastPrefill || 0, maxPrefill, footP, {held: true, caption: "tok/s · short prompt", badge: "This request"});
      }
    } else if (lastPrefill) {
      dial("g-prefill", lastPrefill, maxPrefill, footP, {
        held: true, caption: lastAge ? `tok/s · last (${lastAge})` : "tok/s · last prompt", badge: lastAge ? `Idle · ${lastAge}` : "Idle"
      });
    } else {
      dial("g-prefill", 0, maxPrefill, footP, {held: true, caption: "tok/s", badge: "Idle"});
    }
    drawSpark($a("g-prefill-spark"), hist.prefill_tok_s_mean, maxPrefill);

    // active + recent requests
    renderRequests(active, requests, now);

    // hardware
    const box = $a("an-cards");
    let c = card(box, "gpu", "GPU load", "chart");
    show(c, hw.gpu_util != null ? fmtA(hw.gpu_util) : null, "%", st.gpu_name || "GPU");
    drawSpark(c.canvas, hist.gpu_util, 100);
    c = card(box, "vram", "VRAM", "layers");
    const vt = hw.gpu_mem_total != null ? hw.gpu_mem_total : st.gpu_vram_total_mib ? st.gpu_vram_total_mib * 1048576 : null;
    show(c, hw.gpu_mem_used != null ? fmtA(gib(hw.gpu_mem_used), 1) : null, vt ? `/ ${fmtA(gib(vt), 1)} GB` : "GB",
         hw.gpu_mem_used != null && vt ? `${fmtA((100 * hw.gpu_mem_used) / vt)}% used` : "");
    drawSpark(c.canvas, hist.gpu_mem_used, vt || null);
    c = card(box, "gtemp", "GPU temperature", "sparkle");
    show(c, hw.gpu_temp != null ? fmtA(hw.gpu_temp) : null, "°C", hw.gpu_power != null ? `${fmtA(hw.gpu_power)} W${hw.gpu_power_limit ? ` of ${fmtA(hw.gpu_power_limit)} W` : ""}` : "",
         {hot: hw.gpu_temp >= 83});
    drawSpark(c.canvas, hist.gpu_temp, 100);
    c = card(box, "cpu", "CPU load", "settings");
    show(c, hw.cpu != null ? fmtA(hw.cpu) : null, "%", st.cpu_name ? `${st.cpu_name}${st.threads ? ` · ${st.threads} threads` : ""}` : "");
    drawSpark(c.canvas, hist.cpu, 100);
    c = card(box, "ctemp", "CPU temperature", "sparkle");
    show(c, hw.cpu_temp != null ? fmtA(hw.cpu_temp) : null, "°C",
         hw.cpu_temp != null ? `from ${hw.cpu_temp_source || "sensors"}` : "needs LibreHardwareMonitor's web server", {hot: hw.cpu_temp >= 90});
    drawSpark(c.canvas, hist.cpu_temp, 105);
    c = card(box, "ram", "RAM", "database");
    show(c, hw.ram_used != null ? fmtA(gib(hw.ram_used), 1) : null, hw.ram_total ? `/ ${fmtA(gib(hw.ram_total), 0)} GB` : "GB",
         hw.ram_used != null && hw.ram_total ? `${fmtA((100 * hw.ram_used) / hw.ram_total)}% used` : "", {hot: hw.ram_total && hw.ram_used / hw.ram_total > 0.93});
    drawSpark(c.canvas, hist.ram_used, hw.ram_total || null);
    if (hw.gpu_pcie_rx_mb != null) {
      c = card(box, "pcie", "PCIe to the GPU", "arrow-down");
      show(c, fmtA(hw.gpu_pcie_rx_mb / 1024, 2), "GB/s", hw.gpu_pcie_gen ? `Gen ${hw.gpu_pcie_gen} x${hw.gpu_pcie_width || "?"}` : "");
      drawSpark(c.canvas, hist.gpu_pcie_rx_mb, null);
    }

    // disks
    const disks = hw.disks || [];
    $a("an-disks-h").hidden = !disks.length;
    const dbox = $a("an-disks");
    for (const dk of disks) {
      c = card(dbox, "disk:" + dk.key, `${dk.name}${dk.letters && dk.letters.length ? ` (${dk.letters.join(" ")})` : ""}`, "database");
      const fill = dk.total ? ` · ${fmtA((100 * dk.used) / dk.total)}% full` : "";
      show(c, fmtA(dk.busy), "% busy", `${dk.model ? dk.model + " · " : ""}R ${fmtA(dk.read_mb, dk.read_mb < 10 ? 1 : 0)} · W ${fmtA(dk.write_mb, dk.write_mb < 10 ? 1 : 0)} MB/s${fill}`);
      drawSpark(c.canvas, hist[`disk_rw:${dk.key}`], null);
    }
    const notes = [];
    if (hw.cpu_temp == null) notes.push("CPU temperature: Windows gives none without administrator rights. Run LibreHardwareMonitor and switch on Options > Remote Web Server (port 8085) to see it here.");
    if (st.gpu_note) notes.push(st.gpu_note);
    setText($a("an-note"), notes.join(" "));
  }

  // ---------------------------------------------------------------- polling
  async function poll() {
    timer = 0;
    if (!open || document.hidden) return;
    if (!inflight) {
      inflight = true;
      try {
        const r = await fetch("v1/live", {headers: headers(), cache: "no-store"});
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        render(await r.json());
        failures = 0;
      } catch (e) {
        failures++;
        setText($a("an-state-text"), failures > 2 ? "The server does not answer" : "Connecting…");
        $a("an-state").querySelector(".dot").className = failures > 2 ? "dot is-off" : "dot";
      }
      inflight = false;
    }
    if (open && !document.hidden) timer = setTimeout(poll, failures > 2 ? 3000 : 1000);
  }
  function start() { if (!timer) poll(); }
  function stop() { if (timer) { clearTimeout(timer); timer = 0; } }
  // a new theme: read its chart colour again and redraw every graph on the next reading
  document.addEventListener("slender:theme", () => {
    ink = null;
    sparkState.delete($a("g-decode-spark"));
    sparkState.delete($a("g-prefill-spark"));
    for (const c of cards.values()) sparkState.delete(c.canvas);
  });
  document.addEventListener("slender:tab", (e) => { open = e.detail === "analytics"; if (open) start(); else stop(); });
  document.addEventListener("visibilitychange", () => { if (open && !document.hidden) start(); else stop(); });
})();
