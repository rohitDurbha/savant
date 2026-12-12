// The Try page. The engine itself runs in worker.js under Pyodide.
import { initChrome, el, ticker, css, splitWords } from "./common.js";
import { Sieve, countsFromResult, GATES } from "./sieve.js";

const $ = (sel) => document.querySelector(sel);
const statusEl = $("#status");
const output = $("#output");
const sieve = new Sieve($("#sieve"));
const charts = [];

let worker = null;
let ready = false;
let pending = null;
let nextId = 1;
let activeTile = null;

// An example run so the hero shows the idea before the engine has loaded.
const EXAMPLE = { tests: 123, gates: [109, 6, 1, 2, 1, 1], kept: 3, leads: 0 };

function setStatus(text, isError = false) {
  statusEl.textContent = text;
  statusEl.classList.toggle("error", isError);
}

function setState(state) {
  document.body.dataset.state = state;
}

function setBusy(busy) {
  document.querySelectorAll(".tile, #url-form button, #url, #file").forEach((b) => (b.disabled = busy || !ready));
  setState(!ready ? document.body.dataset.state : busy ? "busy" : "ready");
}

function markTile(tile) {
  document.querySelectorAll(".tile").forEach((t) => t.classList.remove("running", "chosen"));
  activeTile = tile;
  if (tile) tile.classList.add("running");
}

function analyze(bytes, name, truth = null, label = name) {
  if (!ready) return;
  const id = nextId++;
  pending = { id, label, started: performance.now() };
  setBusy(true);
  setStatus(`Analyzing ${label}`);
  sieve.scan(`Reading ${label}`);
  $("#sieve-label").textContent = `Running ${label}`;
  $("#sieve-hint").textContent = "Cleaning, then testing every pair of columns";
  if (window.innerWidth < 960) $("#sieve").scrollIntoView({ behavior: "smooth", block: "center" });
  else window.scrollTo({ top: 0, behavior: "smooth" });
  worker.postMessage({ type: "run", id, bytes, name, truth }, [bytes.buffer]);
}

async function fetchTable(url, label, truthUrl = null) {
  try {
    setStatus(`Fetching ${label}`);
    setBusy(true);
    const res = await fetch(url);
    if (!res.ok) throw new Error(`the server answered ${res.status}`);
    const bytes = new Uint8Array(await res.arrayBuffer());
    const truth = truthUrl ? await (await fetch(truthUrl)).text() : null;
    const name = new URL(url, location.href).pathname.split("/").pop() || "table.csv";
    analyze(bytes, name, truth, label);
  } catch (err) {
    const hint =
      err instanceof TypeError
        ? " The server may block requests from other sites. Download the file and drop it in instead."
        : "";
    setStatus(`Could not fetch ${label} because ${err.message}.${hint}`, true);
    markTile(null);
    setBusy(false);
  }
}

function fmt(x, digits = 2) {
  if (x == null) return "–";
  if (typeof x !== "number") return String(x);
  return Number.isInteger(x) ? x.toLocaleString() : x.toFixed(digits);
}

// ---------- charts ----------

function theme() {
  const ink = css("--ink");
  const mute = css("--mute");
  const line = css("--line");
  const font = css("--font");
  return {
    background: null,
    font,
    view: { stroke: null },
    axis: {
      labelColor: mute,
      titleColor: mute,
      gridColor: line,
      gridDash: [2, 4],
      domainColor: line,
      tickColor: line,
      labelFont: font,
      titleFont: font,
      titleFontWeight: 500,
      labelFontSize: 12,
      titleFontSize: 12,
    },
    legend: { labelColor: mute, titleColor: mute, labelFont: font, titleFont: font },
    title: { color: ink, font },
    range: {
      category: [css("--keep"), css("--found"), css("--lead"), css("--drop"), "#c9b6f2", "#9fd4ef", mute],
      ramp: [css("--keep-soft"), css("--keep-ink")],
      heatmap: [css("--keep-soft"), css("--keep-ink")],
    },
    mark: { color: css("--keep") },
    bar: { color: css("--keep"), cornerRadiusEnd: 4 },
    point: { color: css("--keep-ink"), filled: true, opacity: 0.55, size: 26 },
    circle: { color: css("--keep-ink"), opacity: 0.55 },
    line: { color: css("--keep-ink"), strokeWidth: 2.2 },
    area: { color: css("--keep") },
    rect: { color: css("--keep") },
    tick: { color: css("--keep-ink") },
    rule: { color: mute },
  };
}

const TOKENS = { "@ink": "--ink", "@ink2": "--ink-2", "@keep": "--keep", "@keepink": "--keep-ink", "@soft": "--keep-soft", "@drop": "--drop", "@mute": "--mute", "@lead": "--lead" };

// The engine's specs carry their own blue accent, so swap it for the page palette.
function recolor(node) {
  if (Array.isArray(node)) return node.map(recolor);
  if (node && typeof node === "object") {
    const out = {};
    for (const [k, v] of Object.entries(node)) {
      if (k === "scheme" && v === "blues") {
        out.range = [css("--keep-soft"), css("--keep-ink")];
        continue;
      }
      out[k] = recolor(v);
    }
    return out;
  }
  if (typeof node === "string") {
    if (node === "@series") return [css("--keep"), css("--lead"), css("--ink-2"), css("--found"), css("--danger"), css("--drop-ink"), "#9b7fd4", "#3fa7c9"];
    if (node.startsWith("@") && TOKENS[node]) return css(TOKENS[node]);
    const low = node.toLowerCase();
    if (low === "#2f6fdf") return css("--keep-ink");
    if (low === "#9aa3ad") return css("--drop");
  }
  return node;
}

function embed(spec, holder) {
  if (!spec || !window.vegaEmbed) return;
  const base = recolor(spec);
  const s = { ...base, background: "transparent", config: { ...(base.config || {}), ...theme() } };
  if ((typeof s.width === "number" || s.width === "container") && !s.hconcat && !s.vconcat && !s.concat && !s.facet && !s.repeat) {
    s.width = "container";
    s.autosize = { type: "fit-x", contains: "padding" };
  }
  holder.replaceChildren();
  window
    .vegaEmbed(holder, s, { actions: false, renderer: "svg" })
    .catch((e) => holder.append(el("p", { class: "empty", text: `This chart could not be drawn because ${e.message}` })));
}

document.addEventListener("themechange", () => charts.forEach(({ spec, holder }) => embed(spec, holder)));

function insightCards(items, lead = false) {
  return items.map((ins, i) => {
    const holder = el("div", { class: "chart" });
    const cols = (ins.columns || []).map((c) => el("span", { class: "chip", text: c }));
    const node = el(
      "article",
      { class: `insight${lead ? " lead-card" : ""}`, style: `animation-delay:${120 + i * 90}ms` },
      el("div", { class: "cols" }, lead ? el("span", { class: "chip lead", text: "Unconfirmed lead" }) : el("span", { class: "chip keep", text: "Confirmed" }), cols),
      el("h4", { text: ins.headline }),
      ins.takeaway ? el("p", { class: "takeaway", text: ins.takeaway }) : null,
      ins.related && ins.related.length ? el("p", { class: "related", text: `Also linked ${ins.related.join(" ")}` }) : null,
      holder,
    );
    if (ins.spec) {
      charts.push({ spec: ins.spec, holder });
      queueMicrotask(() => embed(ins.spec, holder));
    }
    return node;
  });
}

function dataTable(headers, rows, numeric = []) {
  return el(
    "div",
    { class: "table-wrap" },
    el(
      "table",
      {},
      el("thead", {}, el("tr", {}, headers.map((h, i) => el("th", { class: numeric.includes(i) ? "num" : null }, h)))),
      el("tbody", {}, rows.map((r) => el("tr", {}, r.map((c, i) => el("td", { class: numeric.includes(i) ? "num" : null }, c))))),
    ),
  );
}

const STATUS_WORDS = {
  confirmed: "Confirmed",
  leakage: "Likely leakage",
  explained_by_time: "Explained by time",
  zero_artifact: "Rests on blank zeros",
  exploratory: "Unconfirmed lead",
};

// ---------- dashboard ----------

function arrow(change, text) {
  const up = change >= 0;
  return el("span", { class: `delta ${up ? "up" : "down"}` }, el("i", { "aria-hidden": "true", text: up ? "▲" : "▼" }), el("b", { text: text ?? `${Math.abs(change * 100).toFixed(Math.abs(change) < 0.1 ? 1 : 0)}%` }));
}

function kpiTile(k, i) {
  const notes = (k.notes || []).map((n) => el("span", { class: "kpi-note", text: n }));
  let delta = null;
  if (k.delta) {
    const d = k.delta;
    const shown = d.change != null ? arrow(d.change) : arrow(d.diff, d.diff_text);
    delta = el("span", { class: "kpi-note" }, shown, ` ${d.label}`);
  }
  return el(
    "div",
    { class: `kpi-tile${k.text ? " text" : ""}`, style: `--i:${i}` },
    el("span", { class: "kpi-label", text: k.label }),
    el("b", { class: "kpi-value", text: k.value }),
    delta,
    notes,
  );
}

function ranked(items) {
  const max = Math.max(...items.map((x) => x.share));
  return el(
    "ol",
    { class: "ranked" },
    items.map((x, i) =>
      el(
        "li",
        { style: `--i:${i}` },
        el("span", { class: "rk-name", text: x.name }),
        el("span", { class: "rk-value", text: x.value }),
        x.change != null ? arrow(x.change) : el("span", { class: "delta none" }),
        el("span", { class: "rk-bar" }, el("span", { style: `--w:${Math.max(1.5, (x.share / max) * 100)}%` })),
      ),
    ),
  );
}

function panelCard(p) {
  const body = [];
  if (p.ranked) body.push(ranked(p.ranked));
  if (p.spec) {
    const holder = el("div", { class: "chart dash-chart" });
    charts.push({ spec: p.spec, holder });
    queueMicrotask(() => embed(p.spec, holder));
    body.push(holder);
  }
  const table = p.table
    ? el(
        "details",
        { class: "numbers" },
        el("summary", { text: "Show the numbers as a table" }),
        p.table_note ? el("p", { class: "note", text: p.table_note }) : null,
        dataTable(p.table.columns, p.table.rows, p.table.columns.map((_, i) => i).slice(1)),
      )
    : null;
  return el("article", { class: "panel-card" }, el("h4", { text: p.title }), el("p", { class: "takeaway", text: p.takeaway }), body, table);
}

function dashboard(ov) {
  if (!ov || !ov.kpis) return null;
  return el(
    "section",
    { class: "dash", "aria-label": "The table at a glance" },
    el("div", { class: "dash-head" }, el("h3", { class: "subhead", text: "The table at a glance" }), el("p", { class: "note", text: "Descriptive numbers first, before any check. Every figure is computed from the table in this tab." })),
    el("div", { class: "kpi-row" }, ov.kpis.map(kpiTile)),
    ov.notes && ov.notes.length ? el("p", { class: "note dash-note", text: ov.notes.join(". ") + "." }) : null,
    ov.panels.length ? el("div", { class: "panels" }, ov.panels.map(panelCard)) : null,
  );
}

// ---------- results ----------

function render(result, label, ms) {
  charts.length = 0;
  output.replaceChildren();
  if (result.error) {
    setStatus(result.error, true);
    sieve.counts = null;
    sieve.mode = "idle";
    sieve.dots = [];
    sieve.draw();
    return;
  }

  const counts = result.measures ? null : countsFromResult(result);
  const kept = result.measures
    ? result.measures.reduce((a, m) => a + m.insights.length, 0)
    : (result.findings || []).filter((f) => f.status === "confirmed").length;

  if (counts) sieve.play(counts);
  else sieve.play({ tests: result.tests || kept, gates: [Math.max(0, (result.tests || kept) - kept), 0, 0, 0, 0, 0], kept, leads: 0 });
  $("#sieve-label").textContent = label;
  $("#sieve-hint").textContent = `${fmt(result.tests || 0)} tests in ${(ms / 1000).toFixed(1)} seconds`;

  const secs = (ms / 1000).toFixed(1);
  output.append(
    el(
      "div",
      { class: "result-title" },
      el("h2", { text: label }),
      el("p", { text: `${fmt(result.rows)} rows and ${fmt(result.columns)} columns, analyzed in ${secs} seconds inside your browser` }),
    ),
  );

  let checksSection = null;
  const tests = result.tests ?? 0;
  const leadCount = (result.leads || []).length;
  let sentence;
  const cards = result.insights ? result.insights.length : kept;
  if (kept > 0) {
    sentence = [`Savant ran ${fmt(tests)} tests on this table and `, el("b", { text: `${kept} finding${kept === 1 ? "" : "s"} held up` }), ` through every check.`];
    if (cards > 0 && cards < kept) sentence.push(` Findings that share a column are grouped, so they appear as ${cards} insight${cards === 1 ? "" : "s"} below.`);
  } else if (leadCount > 0)
    sentence = [`Savant ran ${fmt(tests)} tests. The table is too small to confirm anything, so it shows `, el("b", { text: `${leadCount} lead${leadCount === 1 ? "" : "s"}` }), " worth a second look instead."];
  else sentence = [`Savant ran ${fmt(tests)} tests and `, el("b", { text: "nothing held up" }), ", so it reports nothing rather than guessing."];
  output.append(el("p", { class: "headline" }, sentence));

  const stat = (value, text, cls = "", digits = 0) => {
    const b = el("b", { text: "0" });
    queueMicrotask(() => ticker(b, value, { digits }));
    return el("div", { class: `stat ${cls}` }, b, el("span", { text }));
  };
  const statCard = el(
    "div",
    { class: "card" },
    el("h3", { text: "The run in numbers" }),
    el("p", { class: "note", text: "Every number here comes from code that ran in this tab." }),
    el(
      "div",
      { class: "stats" },
      stat(result.rows, "Rows read"),
      stat(result.columns, "Columns"),
      stat(tests, "Tests run"),
      stat(kept, kept === 1 ? "Finding kept" : "Findings kept", "keep"),
    ),
  );
  const overview = el("div", { class: "overview" });
  if (counts && counts.tests > 0) {
    const max = Math.max(1, counts.tests);
    const row = (cls, labelText, n, i) =>
      el(
        "li",
        { class: `${cls}${n === 0 ? " zero" : ""}` },
        el("span", { class: "lbl", text: labelText }),
        el("span", { class: "track" }, el("span", { class: "fill", style: `--w:${Math.max(n ? 1.5 : 0, (n / max) * 100)}%;--i:${i}` })),
        el("span", { class: "n", text: fmt(n) }),
      );
    overview.append(
      el(
        "div",
        { class: "card" },
        el("h3", { text: "Where the tests went" }),
        el("p", { class: "note", text: "Each check removes the tests that fail it. Gold is what survived all of them." }),
        el(
          "ol",
          { class: "funnel" },
          row("total", "Tests run", counts.tests, 0),
          GATES.map((g, i) => row("", g.label, counts.gates[i], i + 1)),
          counts.leads ? row("leads", "Leads, not confirmed", counts.leads, 7) : null,
          row("kept", "Held up", counts.kept, 8),
        ),
      ),
      statCard,
    );
  } else overview.append(statCard);
  checksSection = overview;

  if (result.truth) {
    const t = result.truth;
    const share = t.planted ? t.found / t.planted : t.false_findings === 0 ? 1 : 0;
    const R = 26;
    const C = 2 * Math.PI * R;
    const ring = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    ring.setAttribute("viewBox", "0 0 64 64");
    ring.setAttribute("class", "ring");
    ring.setAttribute("aria-hidden", "true");
    ring.innerHTML = `<circle class="track" cx="32" cy="32" r="${R}"/><circle class="fill" cx="32" cy="32" r="${R}" stroke-dasharray="${C}" stroke-dashoffset="${C}"/>`;
    requestAnimationFrame(() => requestAnimationFrame(() => (ring.querySelector(".fill").style.strokeDashoffset = String(C * (1 - share)))));
    const falseText = `${t.false_findings} false finding${t.false_findings === 1 ? "" : "s"}`;
    const summary =
      t.planted === 0
        ? `Nothing was planted in this table, and Savant reported ${falseText}. Staying quiet is the right answer here.`
        : `Savant found ${t.found} of the ${t.planted} relationships planted in this table and reported ${falseText}.`;
    output.append(
      el(
        "div",
        { class: `verdict${share < 1 ? " miss" : ""}` },
        ring,
        el(
          "div",
          {},
          el("span", { class: "key", text: "Graded against the hidden answer key" }),
          el("p", { text: summary }),
          t.plants.length
            ? el(
                "div",
                { class: "plants" },
                t.plants.map((p) =>
                  el("span", { class: `chip ${p.found ? "found" : "missed"}`, text: `${p.found ? "Found" : "Missed"} ${p.kind} in ${p.columns.join(" and ")}` }),
                ),
              )
            : null,
        ),
      ),
    );
  }

  const dash = dashboard(result.overview);
  if (dash) output.append(dash);

  if (result.measures) {
    output.append(
      el("h3", { class: "subhead", text: "What Savant found" }),
      el("p", { class: "note", text: `This is a ${result.layout}, so Savant analyzed each measure on its own.` }),
    );
    for (const m of result.measures) {
      output.append(el("h3", { class: "subhead", text: m.measure }));
      if (m.notes.length) output.append(el("p", { class: "note", text: m.notes.join(". ") }));
      output.append(
        m.insights.length
          ? el("div", { class: "insights" }, insightCards(m.insights))
          : el("p", { class: "empty", text: "No finding for this measure survived the checks." }),
      );
    }
  } else {
    output.append(el("h3", { class: "subhead", text: "What held up through every check" }));
    if (result.insights.length) output.append(el("div", { class: "insights" }, insightCards(result.insights)));
    else
      output.append(
        el("p", {
          class: "empty",
          text: result.confirmed_split
            ? "No relationship in this table survived the checks, so Savant reports nothing rather than guessing."
            : "This table is too small to hold rows back for a second check, so nothing could be confirmed.",
        }),
      );
    if (result.leads && result.leads.length) {
      output.append(
        el("h3", { class: "subhead", text: "Leads worth a second look" }),
        el("p", { class: "note", text: result.leads_note }),
        el("div", { class: "insights" }, insightCards(result.leads, true)),
      );
    }
    if (result.findings && result.findings.length) {
      output.append(
        el(
          "details",
          { class: "more" },
          el("summary", { text: `Every finding that reached the final checks (${result.findings.length})` }),
          el(
            "div",
            { class: "body" },
            dataTable(
              ["Outcome", "Kind", "Columns", "Effect", "p value", "Note"],
              result.findings.map((f) => [
                el("span", { class: `chip ${f.status === "confirmed" ? "keep" : "lead"}`, text: STATUS_WORDS[f.status] || f.status.replaceAll("_", " ") }),
                f.kind,
                f.columns.join(", "),
                `${f.effect_name} ${fmt(f.effect, 3)}`,
                fmt(f.p_value, 3),
                f.note,
              ]),
              [4],
            ),
          ),
        ),
      );
    }
  }

  if (checksSection) output.append(el("h3", { class: "subhead", text: "How Savant checked it" }), checksSection);

  const lines = String(result.cleaning || "")
    .split("\n")
    .map((s) => s.replace(/^- /, "").trim())
    .filter(Boolean);
  output.append(
    el(
      "details",
      { class: "more" },
      el("summary", { text: "How Savant cleaned the table" }),
      el("div", { class: "body" }, el("ul", { class: "cleaning" }, lines.map((l) => el("li", { text: l[0].toUpperCase() + l.slice(1) })))),
    ),
  );

  output.hidden = false;
  if (activeTile) {
    activeTile.classList.remove("running");
    activeTile.classList.add("chosen");
  }
  setStatus(`Done. ${label} took ${(ms / 1000).toFixed(1)} seconds.`);
  setTimeout(() => output.scrollIntoView({ behavior: "smooth", block: "start" }), counts ? 2600 : 600);
}

// ---------- start ----------

function tile(attrs, name, about, planted = null) {
  const dots =
    planted == null
      ? null
      : el(
          "span",
          { class: "dotline", "aria-hidden": "true" },
          Array.from({ length: 3 }, (_, i) => el("i", { class: i < planted ? "k" : null })),
          el("span", { text: planted ? `${planted} relationships planted` : "Nothing planted, so the right answer is silence" }),
        );
  const t = el("button", { class: "tile", type: "button", ...attrs }, el("span", { class: "name", text: name }), el("span", { class: "about", text: about }), dots);
  t.disabled = true;
  t.addEventListener("pointermove", (e) => {
    const r = t.getBoundingClientRect();
    t.style.setProperty("--mx", `${e.clientX - r.left}px`);
    t.style.setProperty("--my", `${e.clientY - r.top}px`);
  });
  return t;
}

function tabs() {
  const seg = $(".seg");
  const thumb = seg.querySelector(".thumb");
  const buttons = [...seg.querySelectorAll("[role=tab]")];
  const place = (btn) => {
    thumb.style.width = `${btn.offsetWidth}px`;
    thumb.style.transform = `translateX(${btn.offsetLeft}px)`;
  };
  const select = (btn, focus = false) => {
    for (const b of buttons) {
      const on = b === btn;
      b.setAttribute("aria-selected", String(on));
      b.tabIndex = on ? 0 : -1;
      document.getElementById(b.getAttribute("aria-controls")).hidden = !on;
    }
    place(btn);
    if (focus) btn.focus();
  };
  buttons.forEach((b, i) => {
    b.addEventListener("click", () => select(b));
    b.addEventListener("keydown", (e) => {
      const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
      if (d) select(buttons[(i + d + buttons.length) % buttons.length], true);
    });
  });
  new ResizeObserver(() => place(buttons.find((b) => b.getAttribute("aria-selected") === "true"))).observe(seg);
  select(buttons[0]);
}

async function main() {
  initChrome();
  splitWords($("#hero-title"));
  tabs();
  sieve.play(EXAMPLE);
  const manifest = await (await fetch("manifest.json")).json();
  $("#build").textContent = `Engine build ${manifest.commit || "local"} from ${manifest.built}`;

  for (const d of manifest.demos) {
    const t = tile({ "data-demo": d.id }, d.label, d.about, d.planted ?? null);
    t.addEventListener("click", () => {
      markTile(t);
      fetchTable(d.file, d.label, d.truth);
    });
    $("#demos").append(t);
  }
  for (const p of manifest.public) {
    const t = tile({ "data-public": p.url }, p.label, p.about || "");
    t.addEventListener("click", () => {
      markTile(t);
      fetchTable(p.url, p.label);
    });
    $("#public").append(t);
  }
  $("#url-form").addEventListener("submit", (ev) => {
    ev.preventDefault();
    const url = $("#url").value.trim();
    if (url) {
      markTile(null);
      fetchTable(url, new URL(url).pathname.split("/").pop() || url);
    }
  });
  const readFile = async (f) => {
    if (!f) return;
    markTile(null);
    analyze(new Uint8Array(await f.arrayBuffer()), f.name, null, f.name);
  };
  $("#file").addEventListener("change", async (ev) => {
    await readFile(ev.target.files[0]);
    ev.target.value = "";
  });
  const drop = $("#drop");
  ["dragenter", "dragover"].forEach((n) => drop.addEventListener(n, () => drop.classList.add("over")));
  ["dragleave", "drop"].forEach((n) => drop.addEventListener(n, () => drop.classList.remove("over")));

  const bootLine = $("#boot-line");
  const bootSteps = { "Starting Python": 25, "Loading polars, numpy and scipy": 60, "Installing the Savant engine": 90 };
  bootLine.style.width = "8%";

  setBusy(true);
  worker = new Worker("worker.js", { type: "module" });
  worker.onmessage = (ev) => {
    const msg = ev.data;
    if (msg.type === "progress") {
      setStatus(`${msg.text} in your browser`);
      bootLine.style.width = `${bootSteps[msg.text] || 50}%`;
    } else if (msg.type === "ready") {
      ready = true;
      bootLine.style.width = "100%";
      setState("ready");
      setBusy(false);
      setStatus(`The engine is ready, running Python ${msg.python} in your browser. Pick a table.`);
    } else if (msg.type === "result" && pending && msg.id === pending.id) {
      const label = pending.label;
      pending = null;
      setBusy(false);
      render(JSON.parse(msg.json), label, msg.ms);
    } else if (msg.type === "error") {
      pending = null;
      markTile(null);
      if (ready) {
        setBusy(false);
        setStatus(`The analysis stopped because ${msg.text}`, true);
      } else {
        setState("error");
        setStatus(`The engine could not load because ${msg.text}`, true);
      }
    }
  };
  worker.onerror = (e) => {
    setState("error");
    setStatus(`The engine could not start because ${e.message}`, true);
  };
  worker.postMessage({ type: "boot", manifest });
}

main().catch((e) => {
  setState("error");
  setStatus(`The page could not start because ${e.message}`, true);
});
