// The Learn page. Every chart reads data/progress.json, which the build writes from results/.
import { initChrome, el, ticker, tieAll, stagger } from "./common.js";

const NS = "http://www.w3.org/2000/svg";
const tip = document.querySelector("#tip");
const io = initChrome();

function s(tag, attrs = {}, ...kids) {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v != null) n.setAttribute(k, v);
  for (const k of kids.flat()) if (k != null) n.append(k instanceof Node ? k : document.createTextNode(String(k)));
  return n;
}

const pct = (x) => (x == null ? "–" : `${Math.round(x * 100)}%`);

function showTip(target, html) {
  const r = target.getBoundingClientRect();
  tip.innerHTML = html;
  tip.style.left = `${r.left + r.width / 2 + window.scrollX}px`;
  tip.style.top = `${r.top + window.scrollY}px`;
  tip.classList.add("on");
}

function hideTip() {
  tip.classList.remove("on");
}

function hover(node, html) {
  node.style.cursor = "default";
  node.setAttribute("tabindex", "0");
  node.addEventListener("mouseenter", () => showTip(node, html));
  node.addEventListener("focus", () => showTip(node, html));
  node.addEventListener("mouseleave", hideTip);
  node.addEventListener("blur", hideTip);
}

// Measure each drawn path so it can trace itself in when it scrolls into view.
function prepDraw(svg) {
  svg.querySelectorAll(".draw").forEach((p) => {
    const len = Math.ceil(p.getTotalLength());
    p.style.setProperty("--len", len);
  });
}

function mount(id, build) {
  const host = document.getElementById(id);
  const render = () => {
    const w = Math.max(280, host.clientWidth);
    host.replaceChildren(build(w));
    host.querySelectorAll("svg").forEach(prepDraw);
  };
  render();
  let t;
  new ResizeObserver(() => {
    clearTimeout(t);
    t = setTimeout(render, 120);
  }).observe(host);
}

// ---------- at a glance ----------

function glance(p, marks) {
  const box = document.getElementById("glance");
  const e = p.engine;
  const a = p.analyst;
  const items = [
    [p.real.tables.length, "", "public tables with hand-written keys, drawn from widely shared dashboards", "gold"],
    [a.base.all.overall * 100, "%", `overall score of the untrained planner on ${a.tables} generated tables, against ${Math.round(a.rules.all.overall * 100)}% for the rules`, ""],
    [e.phase1.recall * 100, "%", "of planted relationships recovered by the engine on held-out tables", "gold"],
    [marks.length, "", "experiments in the log, each recorded with its measured result", ""],
  ];
  for (const [v, suffix, label, cls] of items) {
    const b = el("b", { text: "0" });
    box.append(el("div", { class: `kpi ${cls}` }, b, el("span", { text: label })));
    ticker(b, v, { suffix, ms: 1300 });
  }
}

// ---------- the benchmarks ----------

const SKILL_NAMES = [
  ["clean", "Clean"],
  ["roles", "Understand"],
  ["dashboard", "Dashboard"],
  ["forecast", "Forecast"],
  ["predict", "Predict"],
  ["overall", "Overall"],
];

// Grouped bars, one row per skill and one bar per planner.
function skillBars(series, label) {
  return (w) => {
    const rowH = 20 + series.length * 13;
    const m = { l: 92, r: 44, t: 8, b: 26 };
    const h = m.t + m.b + rowH * SKILL_NAMES.length;
    const x = (v) => m.l + (w - m.l - m.r) * v;
    const svg = s("svg", { viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": label });
    const g = s("g", { class: "grid" });
    [0, 0.25, 0.5, 0.75, 1].forEach((t) => {
      g.append(s("line", { x1: x(t), x2: x(t), y1: m.t, y2: h - m.b }));
      svg.append(s("text", { x: x(t), y: h - 8, "text-anchor": t === 0 ? "start" : t === 1 ? "end" : "middle" }, pct(t)));
    });
    svg.append(g);
    SKILL_NAMES.forEach(([key, name], i) => {
      const y0 = m.t + i * rowH;
      if (key === "overall") svg.append(s("line", { x1: 0, x2: w - m.r, y1: y0 - 3, y2: y0 - 3, style: "stroke:var(--line)" }));
      svg.append(s("text", { x: 0, y: y0 + rowH / 2 + 4, style: `font-size:13.5px;fill:var(--ink${key === "overall" ? "" : "-2"});font-weight:${key === "overall" ? 600 : 400}` }, name));
      series.forEach((sr, j) => {
        const v = sr.values[key];
        if (v == null) return;
        const y = y0 + 8 + j * 13;
        const bar = s("rect", { class: "grow-x", x: x(0), y, height: 10, rx: 3, width: Math.max(1, x(v) - x(0)), style: `fill:${sr.color};--i:${i + j}` });
        hover(bar, `${sr.name}<br>${name} ${pct(v)}`);
        svg.append(bar);
        svg.append(s("text", { x: x(v) + 5, y: y + 9, style: "font-size:11.5px;fill:var(--mute)" }, pct(v)));
      });
    });
    const wrap = el("div", { class: "viz" });
    wrap.append(el("div", { class: "legend" }, series.map((sr) => el("span", {}, el("i", { style: `background:${sr.color}` }), sr.name))), svg);
    io.observe(wrap);
    return wrap;
  };
}

function realList(real) {
  const list = document.getElementById("real-list");
  for (const t of real.tables) {
    const bar = (v, cls, name) => (v == null ? null : el("span", { class: `rb ${cls}`, style: `--w:${Math.round(v * 100)}%`, title: `${name} ${pct(v)}` }));
    list.append(
      el(
        "li",
        {},
        el("div", { class: "rl-text" }, el("h4", { text: t.name }), el("p", { text: t.reference })),
        el(
          "div",
          { class: "rl-bars", "aria-label": `Rules ${pct(t.rules)}, worked answer ${pct(t.gold)}${t.base != null ? `, model ${pct(t.base)}` : ""}` },
          bar(t.rules, "rules", "Rules"),
          bar(t.base, "model", "Untrained model"),
          bar(t.gold, "gold", "Worked answer"),
        ),
      ),
    );
  }
}

// ---------- engine ----------

function kpis(e) {
  const box = document.getElementById("kpis");
  const items = [
    [e.phase1.null_any, ` of ${e.null_files}`, "Null tables with any false finding"],
    [e.phase1.hard_null_any, ` of ${e.hard_null_files}`, "Hard null tables with any false finding"],
    [e.phase1.recall * 100, "%", "Planted relationships found"],
    [parseInt(e.leaks_flagged, 10), ` of ${e.leaks_flagged.split(" of ")[1]}`, "Planted leaks flagged instead of reported"],
  ];
  for (const [v, suffix, label] of items) {
    const b = el("b", { text: "0" });
    box.append(el("div", { class: "kpi" }, b, el("span", { text: label })));
    const obs = new IntersectionObserver((en) => {
      if (en[0].isIntersecting) {
        ticker(b, v, { suffix, ms: 1100 });
        obs.disconnect();
      }
    });
    obs.observe(b);
  }
}

const KIND = { association: "Category links", correlation: "Correlations", segment: "Group differences", shift: "Level shifts", trend: "Trends over time" };

function byKind(e) {
  return (w) => {
    const rows = Object.entries(e.recall_by_kind).sort((a, b) => b[1] - a[1]);
    const rowH = 40;
    const labelW = w < 420 ? 120 : 150;
    const h = rows.length * rowH;
    const svg = s("svg", { viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": "Share of planted relationships found by kind" });
    rows.forEach(([k, v], i) => {
      const y = i * rowH + 10;
      const bw = (w - labelW - 50) * v;
      svg.append(
        s("text", { x: 0, y: y + 14, style: "font-size:14px;fill:var(--ink-2)" }, KIND[k] || k),
        s("rect", { x: labelW, y, width: w - labelW - 50, height: 20, rx: 6, style: "fill:var(--sunken)" }),
        s("rect", { class: "grow-x", x: labelW, y, width: bw, height: 20, rx: 6, style: `fill:var(--keep);--i:${i}` }),
        s("text", { x: w, y: y + 14, "text-anchor": "end", style: "font-size:14px;fill:var(--ink)" }, pct(v)),
      );
    });
    const wrap = el("div", { class: "viz" });
    wrap.append(svg);
    io.observe(wrap);
    return wrap;
  };
}

function phaseDumbbell(e) {
  return (w) => {
    const rows = [
      ["Planted relationships found", e.phase0.recall, e.phase1.recall, true],
      ["Hard null tables with a false finding", e.phase0.hard_null_any / e.hard_null_files, e.phase1.hard_null_any / e.hard_null_files, false],
      ["Null tables with a false finding", e.phase0.null_any / e.null_files, e.phase1.null_any / e.null_files, false],
    ];
    const rowH = 62;
    const h = rows.length * rowH + 22;
    const x = (v) => 8 + (w - 16) * v;
    const svg = s("svg", { viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": "Engine measures before and after the statistics phase" });
    const g = s("g", { class: "grid" });
    [0, 0.25, 0.5, 0.75, 1].forEach((t) => {
      g.append(s("line", { x1: x(t), x2: x(t), y1: 0, y2: h - 22 }));
      svg.append(s("text", { x: x(t), y: h - 4, "text-anchor": t === 0 ? "start" : t === 1 ? "end" : "middle" }, pct(t)));
    });
    svg.prepend(g);
    rows.forEach(([label, a, b, up], i) => {
      const y = i * rowH + 36;
      svg.append(s("text", { x: 8, y: y - 16, style: "font-size:14px;fill:var(--ink-2)" }, label));
      svg.append(s("line", { x1: x(a), x2: x(b), y1: y, y2: y, style: `stroke:${up ? "var(--keep)" : "var(--found)"};stroke-width:3;stroke-linecap:round` }));
      const d0 = s("circle", { class: "pop", cx: x(a), cy: y, r: 6, style: `fill:var(--surface);stroke:var(--mute);stroke-width:2;--i:${i}` });
      const d1 = s("circle", { class: "pop", cx: x(b), cy: y, r: 7, style: `fill:${up ? "var(--keep)" : "var(--found)"};--i:${i + 1}` });
      hover(d0, `First baseline<br>${pct(a)}`);
      hover(d1, `Statistics phase<br>${pct(b)}`);
      svg.append(d0, d1);
    });
    const wrap = el("div", { class: "viz" });
    wrap.append(el("div", { class: "legend" }, el("span", {}, el("i", { style: "background:var(--surface);box-shadow:inset 0 0 0 2px var(--mute)" }), "First baseline"), el("span", {}, el("i", { style: "background:var(--keep)" }), "Statistics phase")), svg);
    io.observe(wrap);
    return wrap;
  };
}

// ---------- model ----------

function journey(data) {
  return (w) => {
    const pts = data;
    const narrow = w < 640;
    const h = narrow ? 280 : 330;
    const m = { l: 40, r: 16, t: 20, b: narrow ? 34 : 54 };
    const iw = w - m.l - m.r;
    const ih = h - m.t - m.b;
    const x = (i) => m.l + (iw * i) / (pts.length - 1);
    const y = (v) => m.t + ih * (1 - v);
    const svg = s("svg", { viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": "Planted relationships found and failed code steps across experiments" });
    const defs = s("defs", {}, s("linearGradient", { id: "area-keep", x1: 0, y1: 0, x2: 0, y2: 1 }, s("stop", { offset: "0%", style: "stop-color:var(--keep);stop-opacity:0.35" }), s("stop", { offset: "100%", style: "stop-color:var(--keep);stop-opacity:0" })));
    svg.append(defs);
    const g = s("g", { class: "grid" });
    [0, 0.25, 0.5, 0.75, 1].forEach((t) => {
      g.append(s("line", { x1: m.l, x2: w - m.r, y1: y(t), y2: y(t) }));
      svg.append(s("text", { x: m.l - 8, y: y(t) + 4, "text-anchor": "end" }, pct(t)));
    });
    svg.append(g);
    // the setback, where adapters copied the planted mistakes
    const dip = pts.map((p, i) => (p.name.includes("adapter") ? i : -1)).filter((i) => i >= 0);
    if (dip.length) {
      const x0 = x(dip[0]) - iw / (pts.length - 1) / 2.4;
      const x1 = x(dip[dip.length - 1]) + iw / (pts.length - 1) / 2.4;
      svg.append(
        s("rect", { x: x0, y: m.t, width: x1 - x0, height: ih, rx: 10, style: "fill:var(--drop-soft)" }),
        s("text", { x: (x0 + x1) / 2, y: m.t + 16, "text-anchor": "middle", style: "fill:var(--drop-ink);font-size:12px" }, narrow ? "Setback" : "Adapters copied the mistakes"),
      );
    }
    const line = (key) => pts.map((p, i) => `${i ? "L" : "M"}${x(i)},${y(p[key] ?? 0)}`).join(" ");
    svg.append(
      s("path", { d: `${line("recall")} L${x(pts.length - 1)},${y(0)} L${x(0)},${y(0)} Z`, style: "fill:url(#area-keep)" }),
      s("path", { class: "draw", d: line("failed_step_share"), style: "fill:none;stroke:var(--drop-ink);stroke-width:2.5;stroke-linejoin:round" }),
      s("path", { class: "draw", d: line("recall"), style: "fill:none;stroke:var(--keep);stroke-width:3;stroke-linejoin:round;filter:drop-shadow(0 3px 8px color-mix(in srgb, var(--keep) 60%, transparent))" }),
    );
    pts.forEach((p, i) => {
      const info = `<b>${p.name}</b>, ${p.date}<br>${p.slice}<br>Found ${pct(p.recall)}, failed steps ${pct(p.failed_step_share)}<br>${p.mean_rounds?.toFixed(1) ?? "–"} rounds per answer`;
      const a = s("circle", { class: "pop", cx: x(i), cy: y(p.recall), r: 6, style: `fill:var(--keep);stroke:var(--surface);stroke-width:2.5;--i:${i}` });
      const b = s("circle", { class: "pop", cx: x(i), cy: y(p.failed_step_share), r: 4.5, style: `fill:var(--drop-ink);stroke:var(--surface);stroke-width:2;--i:${i}` });
      hover(a, info);
      hover(b, info);
      svg.append(b, a);
      const lab = s("text", { x: x(i), y: h - m.b + 20, "text-anchor": i === 0 ? "start" : i === pts.length - 1 ? "end" : "middle", style: "fill:var(--ink-2)" }, narrow ? String(i + 1) : p.name);
      svg.append(lab);
      if (!narrow) svg.append(s("text", { x: x(i), y: h - m.b + 38, "text-anchor": i === 0 ? "start" : i === pts.length - 1 ? "end" : "middle" }, p.date));
    });
    const wrap = el("div", { class: "viz" });
    wrap.append(svg);
    if (narrow) wrap.append(el("p", { class: "note", style: "margin-top:8px", text: pts.map((p, i) => `${i + 1} ${p.name}`).join(", ") }));
    io.observe(wrap);
    return wrap;
  };
}

function fresh(f) {
  const metrics = [
    ["Relationships found", "recall", pct, 1, true],
    ["Confirmed findings named", "confirmed_named", pct, 1, true],
    ["Code steps that failed", "failed_step_share", pct, 1, false],
    ["Rounds per answer", "mean_rounds", (v) => v.toFixed(1), 4, false],
    ["False pairs per hard null table", "false_per_hard_null_table", (v) => v.toFixed(1), 4, false],
  ];
  const models = [
    ["Untrained", "base", "var(--drop)"],
    ["Round one", "round1", "var(--lead)"],
    ["Round two", "round2", "var(--keep)"],
    ["Round two with feedback", "feedback", "var(--found)"],
  ];
  return (w) => {
    const cols = w > 860 ? 5 : w > 520 ? 3 : 2;
    const grid = el("div", { style: `display:grid;grid-template-columns:repeat(${cols},1fr);gap:18px 14px` });
    metrics.forEach(([title, key, fmt, max, up], mi) => {
      const cw = (w - (cols - 1) * 14) / cols;
      const h = 190;
      const svg = s("svg", { viewBox: `0 0 ${cw} ${h}`, role: "img", "aria-label": title });
      const base = h - 26;
      const n = models.length;
      const bw = Math.min(30, (cw - 20) / n - 8);
      models.forEach(([name, mk, color], i) => {
        const v = f[mk][key] ?? 0;
        const bh = Math.max(2, (base - 22) * Math.min(1, v / max));
        const bx = cw / 2 + (i - (n - 1) / 2) * (bw + 8) - bw / 2;
        const r = s("rect", { class: "grow", x: bx, y: base - bh, width: bw, height: bh, rx: 6, style: `fill:${color};--i:${mi * 3 + i}` });
        hover(r, `${name}<br>${title} ${fmt(v)}`);
        svg.append(r, s("text", { x: bx + bw / 2, y: base - bh - 6, "text-anchor": "middle", style: "fill:var(--ink);font-size:12px" }, fmt(v)));
      });
      svg.append(s("line", { x1: 0, x2: cw, y1: base, y2: base, style: "stroke:var(--line)" }));
      svg.append(s("text", { x: cw / 2, y: h - 6, "text-anchor": "middle" }, up ? "Higher is better" : "Lower is better"));
      grid.append(el("div", {}, el("div", { style: "font-size:15px;color:var(--ink-2);margin-bottom:4px", text: title }), svg));
    });
    const wrap = el("div", { class: "viz" });
    wrap.append(grid);
    io.observe(wrap);
    return wrap;
  };
}

function loss(losses) {
  return (w) => {
    const h = 250;
    const m = { l: 44, r: 12, t: 12, b: 30 };
    const series = [
      ["Round one", "var(--lead)"],
      ["Round two", "var(--keep)"],
    ];
    const all = series.flatMap(([k]) => losses[k].curve);
    const maxX = Math.max(...all.map((p) => p[0]));
    const maxY = Math.max(...all.map((p) => p[1])) * 1.08;
    const x = (v) => m.l + ((w - m.l - m.r) * v) / maxX;
    const y = (v) => m.t + (h - m.t - m.b) * (1 - v / maxY);
    const svg = s("svg", { viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": "Held-out training loss for both rounds" });
    const g = s("g", { class: "grid" });
    for (let i = 0; i <= 4; i++) {
      const v = (maxY * i) / 4;
      g.append(s("line", { x1: m.l, x2: w - m.r, y1: y(v), y2: y(v) }));
      svg.append(s("text", { x: m.l - 8, y: y(v) + 4, "text-anchor": "end" }, v.toFixed(2)));
    }
    svg.append(g, s("text", { x: w - m.r, y: h - 6, "text-anchor": "end" }, "Training step"));
    series.forEach(([k, color]) => {
      const c = losses[k].curve;
      svg.append(s("path", { class: "draw", d: c.map((p, i) => `${i ? "L" : "M"}${x(p[0])},${y(p[1])}`).join(" "), style: `fill:none;stroke:${color};stroke-width:2.5;stroke-linejoin:round` }));
      losses[k].checkpoints.forEach((cp, i) => {
        const d = s("circle", { class: "pop", cx: x(cp.step), cy: y(cp.held_out_loss), r: 5, style: `fill:${color};stroke:var(--surface);stroke-width:2;--i:${i}` });
        hover(d, `${k}, ${cp.name.replace("-", " ")}<br>Held-out loss ${cp.held_out_loss.toFixed(3)}`);
        svg.append(d);
      });
    });
    const wrap = el("div", { class: "viz" });
    wrap.append(svg);
    io.observe(wrap);
    return wrap;
  };
}

function selfplay(rounds) {
  return (w) => {
    const h = 250;
    const base = h - 46;
    const slot = w / rounds.length;
    const bw = Math.min(70, slot * 0.5);
    const svg = s("svg", { viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": "Share of self-play runs kept in each round" });
    rounds.forEach((r, i) => {
      const bh = (base - 30) * r.kept_share;
      const cx = slot * i + slot / 2;
      const bar = s("rect", { class: "grow", x: cx - bw / 2, y: base - bh, width: bw, height: bh, rx: 8, style: `fill:${i === rounds.length - 1 ? "var(--keep)" : "var(--sunken)"};--i:${i}` });
      hover(bar, `${r.label}, ${r.tables} tables<br>${pct(r.kept_share)} of runs kept<br>${pct(r.failed_step_share)} of code steps failed`);
      svg.append(
        s("rect", { x: cx - bw / 2, y: 30, width: bw, height: base - 30, rx: 8, style: "fill:none;stroke:var(--line);stroke-dasharray:2 4" }),
        bar,
        s("text", { x: cx, y: base - bh - 8, "text-anchor": "middle", style: "fill:var(--ink);font-size:15px" }, pct(r.kept_share)),
        s("text", { x: cx, y: base + 20, "text-anchor": "middle", style: "fill:var(--ink-2);font-size:14px" }, r.label),
        s("text", { x: cx, y: base + 38, "text-anchor": "middle" }, `${r.tables} tables`),
      );
    });
    const wrap = el("div", { class: "viz" });
    wrap.append(svg);
    io.observe(wrap);
    return wrap;
  };
}

// ---------- flow beams ----------

function beams() {
  const flow = document.getElementById("flow");
  const svg = document.getElementById("beams");
  const draw = () => {
    const box = flow.getBoundingClientRect();
    const nodes = [...flow.querySelectorAll(".node")].map((n) => n.getBoundingClientRect());
    svg.setAttribute("viewBox", `0 0 ${box.width} ${box.height}`);
    svg.replaceChildren(
      s(
        "defs",
        {},
        s("linearGradient", { id: "beam-g", x1: 0, x2: 1, y1: 0, y2: 0 }, s("stop", { offset: "0", style: "stop-color:var(--keep);stop-opacity:0" }), s("stop", { offset: ".5", style: "stop-color:var(--keep)" }), s("stop", { offset: "1", style: "stop-color:var(--found);stop-opacity:0" })),
      ),
    );
    for (let i = 0; i < nodes.length - 1; i++) {
      const a = nodes[i];
      const b = nodes[i + 1];
      const x1 = a.right - box.left;
      const x2 = b.left - box.left;
      const yy = a.top + a.height / 2 - box.top;
      svg.append(s("line", { x1, x2, y1: yy, y2: yy, style: "stroke:var(--line);stroke-width:2" }));
      const run = s("line", { x1, x2, y1: yy, y2: yy, style: "stroke:url(#beam-g);stroke-width:2.5;stroke-linecap:round" });
      run.style.strokeDasharray = `14 ${Math.max(40, x2 - x1)}`;
      run.animate([{ strokeDashoffset: 14 }, { strokeDashoffset: -(x2 - x1) }], { duration: 1600, delay: i * 320, iterations: Infinity, easing: "cubic-bezier(.65,0,.35,1)" });
      svg.append(run);
    }
  };
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  new ResizeObserver(draw).observe(flow);
}

// ---------- log and roadmap ----------

// The experiments log, newest first. Each row opens to show what the experiment found.
function timeline(items) {
  const list = document.getElementById("timeline");
  [...items].sort((x, y) => (x.date < y.date ? 1 : x.date > y.date ? -1 : 0)).forEach((x, i) => {
    const when = new Date(`${x.date}T12:00:00`).toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" });
    const id = `exp-${i}`;
    const head = el(
      "button",
      { class: "exp-head", type: "button", "aria-expanded": "false", "aria-controls": id },
      el("time", { datetime: x.date, text: when }),
      el("span", { class: "exp-title", text: x.title }),
      el("span", { class: "exp-verdict", text: x.verdict }),
      el("span", { class: "exp-chev", "aria-hidden": "true" }),
    );
    const panel = el(
      "div",
      { class: "exp-panel", id, role: "region", "aria-label": x.title },
      el(
        "div",
        { class: "exp-inner" },
        el(
          "dl",
          {},
          el("div", {}, el("dt", { text: "Problem" }), el("dd", { text: x.issue })),
          el("div", {}, el("dt", { text: "Change" }), el("dd", { text: x.change })),
          el("div", {}, el("dt", { text: "Result" }), el("dd", { text: x.result })),
        ),
      ),
    );
    panel.inert = true;
    const li = el("li", { class: `landmark exp ${x.outcome}` }, head, panel);
    head.addEventListener("click", () => {
      const open = head.getAttribute("aria-expanded") !== "true";
      head.setAttribute("aria-expanded", String(open));
      li.classList.toggle("open", open);
      panel.inert = !open;
    });
    list.append(li);
  });
}

function phases(p, runs) {
  const pending = runs.filter((r) => r.state === "wait").map((r) => r.notebook.split(",")[0]);
  const a = p.analyst;
  const named = Math.round((p.latest.named / p.latest.confirmed) * 1000) / 10;
  const items = [
    ["done", "Engine", "Cleaning, the five statistical checks, dashboards, backtested forecasts and predictions are implemented and run in the browser through Pyodide."],
    ["done", "Relationship skill", `Two rounds of self-play produced an adapter that names ${named}% of confirmed relationships across ${p.latest.tables} held-out tables, with no false pair on any null table.`],
    ["done", "Benchmarks", `Sixty generated tables and thirteen public tables are scored on six skills. The untrained planner scores ${pct(a.base.all.overall)} on the generated tables against ${pct(a.rules.all.overall)} for the rules.${pending.length ? ` A run of ${pending.join(" and ")} is in progress on Kaggle.` : ""}`],
    ["now", "Planner robustness", "The plan schema now accepts compact roles for wide tables and needs no role for dropped columns. These changes are awaiting measurement on the public tables."],
    ["", "Analyst self-play", "Self-play on complete plans over generated and public-style tables, until the planner exceeds the rules on both benchmarks."],
    ["", "Reinforcement learning", "Group relative policy optimization with the six skill grades as the reward signal."],
  ];
  const box = document.getElementById("phases");
  for (const [cls, title, text] of items) box.append(el("div", { class: `phase ${cls}` }, el("h3", {}, el("i", { class: "dot", "aria-hidden": "true" }), title), el("p", { text })));
}

async function main() {
  beams();
  const [p, runs, marks] = await Promise.all(
    ["data/progress.json", "data/runs.json", "data/landmarks.json"].map((u) => fetch(u).then((r) => r.json())),
  );
  glance(p, marks);
  const a = p.analyst;
  mount(
    "gen-bench",
    skillBars(
      [
        { name: "Hand-written rules", color: "var(--drop)", values: a.rules.all },
        { name: "Untrained model", color: "var(--lead)", values: a.base.all },
      ],
      "Skill scores on generated tables",
    ),
  );
  const realSeries = [{ name: "Hand-written rules", color: "var(--drop)", values: p.real.rules.all }];
  if (p.real.base) realSeries.push({ name: "Untrained model", color: "var(--lead)", values: p.real.base.all });
  realSeries.push({ name: "A worked answer", color: "var(--keep)", values: p.real.gold });
  mount("real-bench", skillBars(realSeries, "Skill scores on real tables"));
  realList(p.real);
  kpis(p.engine);
  mount("by-kind", byKind(p.engine));
  mount("phases-viz", phaseDumbbell(p.engine));
  mount("journey", journey(p.journey));
  mount("fresh", fresh(p.fresh));
  mount("loss", loss(p.losses));
  mount("selfplay", selfplay(p.selfplay));
  timeline(marks);
  phases(p, runs);
  ["glance", "kpis", "phases", "timeline"].forEach((id) => stagger(document.getElementById(id), io));
  tieAll();
  document.body.dataset.learn = "ready";
}

main().catch((e) => {
  document.body.dataset.learn = "error";
  document.querySelector(".page-head").append(el("p", { class: "status error", text: `The results could not load because ${e.message}` }));
});
