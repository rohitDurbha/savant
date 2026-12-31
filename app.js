// The Try page. The engine itself runs in worker.js under Pyodide.
import { initChrome, el, ticker, css, splitWords, tieAll } from "./common.js";
import { countsFromResult, GATES } from "./checks.js";

const $ = (sel) => document.querySelector(sel);
const statusEl = $("#status");
const output = $("#output");
const charts = [];

let worker = null;
let ready = false;
let pending = null;
let nextId = 1;
let activeTile = null;

// The Superstore run through this same engine, so the hero shows a real run before any table is picked.
const EXAMPLE = {
  clean: [6, "fixes", "806 stray rows set aside"],
  understand: [21, "columns", "1 time, 4 measures, 7 groups"],
  dashboard: [8, "charts", "plus 4 headline numbers"],
  forecast: [1, "forecast", "Sales, three months out"],
  predict: [1, "model", "What predicts Sales"],
  verify: [11, "kept", "of 46 tests"],
};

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
  stagesWorking(label);
  if (window.innerWidth < 960) $("#run").scrollIntoView({ behavior: "smooth", block: "center" });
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

// ---------- the run card ----------

const STAGES = ["clean", "understand", "dashboard", "forecast", "predict", "verify"];
let stageTimer = null;

function stageRow(name) {
  return document.querySelector(`#stages [data-stage="${name}"]`);
}

function showStages(values, label, hint) {
  clearInterval(stageTimer);
  $("#run-label").textContent = label;
  $("#run-hint").textContent = hint;
  const card = $("#run");
  card.classList.remove("working");
  STAGES.forEach((name, i) => {
    const row = stageRow(name);
    const [n, unit, note] = values[name] || [null, "", ""];
    row.classList.remove("on", "busy", "skip");
    const val = row.querySelector(".val");
    val.replaceChildren();
    setTimeout(() => {
      row.classList.add(n == null ? "skip" : "on");
      if (n == null) {
        val.append(el("small", { text: note }));
        return;
      }
      const b = el("b", { text: "0" });
      val.append(b, el("span", { class: "unit", text: ` ${unit}` }), el("small", { text: note }));
      ticker(b, n, { ms: 700 });
    }, 140 * i);
  });
}

function stagesWorking(label) {
  $("#run-label").textContent = `Running ${label}`;
  $("#run-hint").textContent = "Each stage is marked as the engine completes it.";
  $("#run").classList.add("working");
  STAGES.forEach((name) => {
    const row = stageRow(name);
    row.classList.remove("on", "skip");
    row.querySelector(".val").replaceChildren();
  });
  let i = 0;
  clearInterval(stageTimer);
  const step = () => {
    STAGES.forEach((n, j) => stageRow(n).classList.toggle("busy", j === i % STAGES.length));
    i += 1;
  };
  step();
  stageTimer = setInterval(step, 900);
}

const ROLE_WORDS = {
  time: "Time",
  measure_sum: "Summed measures",
  measure_level: "Averaged measures",
  group: "Grouping columns",
  entity: "Repeated entities",
  id: "Identifiers",
  text: "Text",
};

function isAhead(p) {
  return p.id.startsWith("forecast") || p.id.startsWith("predict");
}

function stageValues(result) {
  const ov = result.overview || {};
  const roles = ov.roles || {};
  const count = (r) => Object.values(roles).filter((x) => r.includes(x)).length;
  const lines = cleaningLines(result);
  const panels = (ov.panels || []).filter((p) => !isAhead(p));
  const fc = (ov.panels || []).filter((p) => p.id.startsWith("forecast"));
  const pr = (ov.panels || []).filter((p) => p.id.startsWith("predict"));
  const kept = result.measures
    ? result.measures.reduce((a, m) => a + m.insights.length, 0)
    : (result.findings || []).filter((f) => f.status === "confirmed").length;
  const ncols = Object.keys(roles).length || result.columns;
  const measures = count(["measure_sum", "measure_level"]);
  const groups = count(["group"]);
  return {
    clean: [Math.max(0, lines.length - 1), lines.length - 1 === 1 ? "fix" : "fixes", lines[1] ? short(lines[1]) : "No defects found"],
    understand: [ncols, "columns", `${count(["time"])} time, ${measures} measure${measures === 1 ? "" : "s"}, ${groups} group${groups === 1 ? "" : "s"}`],
    dashboard: [panels.length, panels.length === 1 ? "chart" : "charts", `plus ${(ov.kpis || []).length} headline numbers`],
    forecast: fc.length ? [fc.length, fc.length === 1 ? "forecast" : "forecasts", fc[0].title.replace(/^Forecast of /, "")] : [null, "", "No measure observed over time"],
    predict: pr.length ? [pr.length, pr.length === 1 ? "model" : "models", pr[0].title] : [null, "", "No suitable target column"],
    verify: [kept, "kept", result.tests ? `of ${fmt(result.tests)} tests` : "after five checks"],
  };
}

function short(line) {
  const t = line.replace(/^- /, "");
  const head = t.split(/[,(]/)[0];
  return head.length > 46 ? `${head.slice(0, 44)}…` : head;
}

function cleaningLines(result) {
  return String(result.cleaning || "")
    .split("\n")
    .map((s) => s.trim())
    .filter(Boolean);
}

// ---------- results ----------

function step(n, title, note) {
  return el(
    "header",
    { class: "step-head" },
    el("span", { class: "step-n", text: String(n), "aria-hidden": "true" }),
    el("div", {}, el("h3", { class: "subhead", text: title }), note ? el("p", { class: "note", text: note }) : null),
  );
}

function rolesBlock(roles) {
  const by = {};
  for (const [col, r] of Object.entries(roles || {})) (by[r] ||= []).push(col);
  const order = ["time", "measure_sum", "measure_level", "group", "entity", "id", "text"];
  return el(
    "div",
    { class: "roles" },
    order
      .filter((r) => by[r])
      .map((r) =>
        el(
          "div",
          { class: `role role-${r}` },
          el("span", { class: "role-name", text: ROLE_WORDS[r] }),
          el(
            "div",
            { class: "role-cols" },
            by[r].map((c) => el("span", { class: "col-chip", text: c })),
          ),
        ),
      ),
  );
}

function render(result, label, ms) {
  charts.length = 0;
  output.replaceChildren();
  if (result.error) {
    setStatus(result.error, true);
    showStages(EXAMPLE, "Example run on the Superstore sales table", "Select a table below to replace this example with your own run.");
    return;
  }
  const secs = (ms / 1000).toFixed(1);
  const values = stageValues(result);
  showStages(values, label, `Completed in ${secs} seconds in this browser tab.`);

  const ov = result.overview || {};
  const kept = values.verify[0];
  output.append(
    el(
      "div",
      { class: "result-title" },
      el("h2", { text: label }),
      el("p", { text: `${fmt(result.rows)} rows and ${fmt(result.columns)} columns, analyzed in ${secs} seconds in this browser tab` }),
    ),
  );
  const panels = (ov.panels || []).filter((p) => !isAhead(p));
  const ahead = (ov.panels || []).filter(isAhead);
  output.append(
    el("p", { class: "headline" }, [
      `Savant applied ${values.clean[0]} cleaning ${values.clean[0] === 1 ? "fix" : "fixes"}, assigned roles to ${values.understand[0]} columns and built `,
      el("b", { text: `${panels.length} ${panels.length === 1 ? "chart" : "charts"}` }),
      ahead.length ? ` with ${ahead.length} ${ahead.length === 1 ? "forecast or prediction" : "forecasts and predictions"}. ` : ". ",
      el("b", { text: `${kept} ${kept === 1 ? "relationship" : "relationships"}` }),
      " passed all five statistical checks.",
    ]),
  );
  if (ov.planner === "rules")
    output.append(el("p", { class: "note planner", text: "The plan for this run was produced by the built-in rules. The language model planner replaces the rules once it scores higher on both benchmarks described on the Learn page." }));

  if (result.truth) output.append(verdict(result.truth));

  // 1. Cleaning
  const lines = cleaningLines(result).slice(1);
  output.append(
    el(
      "section",
      { class: "step" },
      step(1, "Cleaning", "Every change made to the data is listed below, with the number of values it affected."),
      lines.length
        ? el("ul", { class: "cleaning" }, lines.map((l) => el("li", { text: l.replace(/^- /, "").replace(/^./, (c) => c.toUpperCase()) })))
        : el("p", { class: "empty", text: "The table contained no defects that required a change." }),
    ),
  );

  // 2. Understanding
  if (ov.roles && Object.keys(ov.roles).length)
    output.append(el("section", { class: "step" }, step(2, "Column roles", "The role of a column determines whether it is summed, averaged, compared across groups or tracked over time."), rolesBlock(ov.roles)));

  // 3. Dashboard
  if (ov.kpis)
    output.append(
      el(
        "section",
        { class: "step dash" },
        step(3, "Dashboard", "Headline measures appear first, followed by the charts selected for this table."),
        el("div", { class: "kpi-row" }, ov.kpis.map(kpiTile)),
        ov.notes && ov.notes.length ? el("p", { class: "note dash-note", text: ov.notes.join(". ") + "." }) : null,
        panels.length ? el("div", { class: "panels" }, panels.map(panelCard)) : null,
      ),
    );

  // 4. Looking ahead
  output.append(
    el(
      "section",
      { class: "step" },
      step(4, "Forecasts and predictions", "Each forecast is compared with a naive forecast on held-out periods, and each prediction lists the columns its target depends on."),
      ahead.length
        ? el("div", { class: "panels" }, ahead.map(panelCard))
        : el("p", { class: "empty", text: "This table has no measure observed over time and no suitable prediction target." }),
    ),
  );

  // 5. Verified findings
  const verify = el("section", { class: "step" }, step(5, "Verified relationships", "Each relationship passed false discovery control, an effect size threshold, a leakage screen, holdout confirmation and bootstrap resampling."));
  findingsInto(verify, result);
  output.append(verify);

  output.hidden = false;
  if (activeTile) {
    activeTile.classList.remove("running");
    activeTile.classList.add("chosen");
  }
  tieAll(output);
  setStatus(`Finished ${label} in ${secs} seconds.`);
  setTimeout(() => output.scrollIntoView({ behavior: "smooth", block: "start" }), 1100);
}

function verdict(t) {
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
      ? `Against the hidden answer key, this table contains no planted relationship, and Savant reported ${falseText}.`
      : `Against the hidden answer key, Savant found ${t.found} of the ${t.planted} planted relationships and reported ${falseText}.`;
  return el(
    "div",
    { class: `verdict${share < 1 ? " miss" : ""}` },
    ring,
    el(
      "div",
      {},
      el("p", { text: summary }),
      t.plants.length
        ? el(
            "div",
            { class: "plants" },
            t.plants.map((p) => el("span", { class: `chip ${p.found ? "found" : "missed"}`, text: `${p.found ? "Found" : "Missed"} ${p.kind} in ${p.columns.join(" and ")}` })),
          )
        : null,
    ),
  );
}

function findingsInto(box, result) {
  if (result.measures) {
    box.append(el("p", { class: "note", text: `The table is a ${result.layout}, so each measure was tested separately.` }));
    for (const m of result.measures) {
      box.append(el("h4", { class: "measure-name", text: m.measure }));
      if (m.notes.length) box.append(el("p", { class: "note", text: m.notes.join(". ") }));
      box.append(m.insights.length ? el("div", { class: "insights" }, insightCards(m.insights)) : el("p", { class: "empty", text: "No relationship for this measure passed all five checks." }));
    }
    return;
  }
  if (result.insights.length) box.append(el("div", { class: "insights" }, insightCards(result.insights)));
  else
    box.append(
      el("p", {
        class: "empty",
        text: result.confirmed_split
          ? "No relationship in this table passed all five checks, so none is reported."
          : "The table is too small to hold out rows for confirmation, so no relationship could be confirmed.",
      }),
    );
  if (result.leads && result.leads.length)
    box.append(el("h4", { class: "measure-name", text: "Unconfirmed leads" }), el("p", { class: "note", text: result.leads_note }), el("div", { class: "insights" }, insightCards(result.leads, true)));

  const counts = countsFromResult(result);
  if (counts.tests > 0) {
    const max = Math.max(1, counts.tests);
    const row = (cls, labelText, n, i) =>
      el(
        "li",
        { class: `${cls}${n === 0 ? " zero" : ""}` },
        el("span", { class: "lbl", text: labelText }),
        el("span", { class: "track" }, el("span", { class: "fill", style: `--w:${Math.max(n ? 1.5 : 0, (n / max) * 100)}%;--i:${i}` })),
        el("span", { class: "n", text: fmt(n) }),
      );
    box.append(
      el(
        "details",
        { class: "more" },
        el("summary", { text: `Outcome of all ${fmt(counts.tests)} tests` }),
        el(
          "div",
          { class: "body" },
          el(
            "ol",
            { class: "funnel" },
            row("total", "Tests run", counts.tests, 0),
            GATES.map((g, i) => row("", g.label, counts.gates[i], i + 1)),
            counts.leads ? row("leads", "Leads, not confirmed", counts.leads, 7) : null,
            row("kept", "Held up", counts.kept, 8),
          ),
        ),
      ),
    );
  }
  if (result.findings && result.findings.length)
    box.append(
      el(
        "details",
        { class: "more" },
        el("summary", { text: `All ${result.findings.length} candidates that reached the final checks` }),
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
  showStages(EXAMPLE, "Example run on the Superstore sales table", "Select a table below to replace this example with your own run.");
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
  for (const r of manifest.real || []) {
    const t = tile({ "data-real": r.url }, r.label, r.about || "");
    t.addEventListener("click", () => {
      markTile(t);
      fetchTable(r.url, r.label);
    });
    $("#real").append(t);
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
      setStatus(`The engine is ready and runs Python ${msg.python} in this browser tab.`);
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
