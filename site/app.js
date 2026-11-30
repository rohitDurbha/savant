// Page logic for the Savant demo. The engine itself runs in worker.js.
const $ = (sel) => document.querySelector(sel);
const statusEl = $("#status");
const output = $("#output");
const dark = window.matchMedia("(prefers-color-scheme: dark)").matches;

let worker = null;
let ready = false;
let pending = null;
let nextId = 1;

function setStatus(text, isError = false) {
  statusEl.textContent = text;
  statusEl.classList.toggle("error", isError);
  document.body.dataset.state = isError ? "error" : ready ? "ready" : "loading";
}

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else node.setAttribute(k, v);
  }
  for (const c of children.flat()) {
    if (c == null) continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return node;
}

function setBusy(busy) {
  document.querySelectorAll("button, input").forEach((b) => (b.disabled = busy || !ready));
}

function analyze(bytes, name, truth = null, label = name) {
  if (!ready) return;
  const id = nextId++;
  pending = { id, label, started: performance.now() };
  setBusy(true);
  setStatus(`Analyzing ${label}…`);
  output.hidden = true;
  worker.postMessage({ type: "run", id, bytes, name, truth }, [bytes.buffer]);
}

async function fetchTable(url, label, truthUrl = null) {
  try {
    setStatus(`Fetching ${label}…`);
    const res = await fetch(url);
    if (!res.ok) throw new Error(`the server answered ${res.status}`);
    const bytes = new Uint8Array(await res.arrayBuffer());
    const truth = truthUrl ? await (await fetch(truthUrl)).text() : null;
    const name = new URL(url, location.href).pathname.split("/").pop() || "table.csv";
    analyze(bytes, name, truth, label);
  } catch (err) {
    const hint =
      err instanceof TypeError
        ? " The server may not allow cross-origin requests. Download the file and choose it under Your own file instead."
        : "";
    setStatus(`Could not fetch ${label}: ${err.message}.${hint}`, true);
    setBusy(false);
  }
}

function fmt(x, digits = 2) {
  if (x == null) return "–";
  if (typeof x !== "number") return String(x);
  return Number.isInteger(x) ? String(x) : x.toFixed(digits);
}

function pct(x) {
  return x == null ? "–" : `${Math.round(x * 100)}%`;
}

function chart(spec, holder) {
  if (!spec || !window.vegaEmbed) return;
  const s = { ...spec, background: "transparent" };
  window
    .vegaEmbed(holder, s, { actions: false, theme: dark ? "dark" : undefined, renderer: "svg" })
    .catch((e) => holder.append(el("p", { class: "hint", text: `Chart could not render: ${e.message}` })));
}

function insightList(items, statusTag) {
  return items.map((ins) => {
    const holder = el("div", { class: "chart" });
    const node = el(
      "div",
      { class: "insight" },
      el("h4", {}, ins.headline, statusTag ? el("span", { class: "tag warn", text: "lead" }) : null),
      ins.related.length ? el("div", { class: "related" }, "Related: ", ins.related.join(" ")) : null,
      holder,
    );
    queueMicrotask(() => chart(ins.spec, holder));
    return node;
  });
}

function table(headers, rows, numeric = []) {
  return el(
    "div",
    { class: "table-wrap" },
    el(
      "table",
      {},
      el("thead", {}, el("tr", {}, headers.map((h, i) => el("th", { class: numeric.includes(i) ? "num" : "" }, h)))),
      el(
        "tbody",
        {},
        rows.map((r) => el("tr", {}, r.map((c, i) => el("td", { class: numeric.includes(i) ? "num" : "" }, c)))),
      ),
    ),
  );
}

function render(result, label, ms) {
  output.replaceChildren();
  if (result.error) {
    setStatus(result.error, true);
    return;
  }
  const facts = el(
    "div",
    { class: "facts" },
    el("span", {}, el("b", { text: result.rows.toLocaleString() }), " rows"),
    el("span", {}, el("b", { text: result.columns }), " columns"),
    result.tests != null ? el("span", {}, el("b", { text: result.tests }), " tests run") : null,
    el("span", {}, el("b", { text: (ms / 1000).toFixed(1) }), " seconds in your browser"),
  );
  output.append(el("h3", { text: label }), facts);

  if (result.truth) {
    const t = result.truth;
    const summary =
      t.planted === 0
        ? `No relationship was planted in this table. The engine reported ${t.false_findings} false finding${t.false_findings === 1 ? "" : "s"}.`
        : `The engine found ${t.found} of ${t.planted} planted relationships and reported ${t.false_findings} false finding${t.false_findings === 1 ? "" : "s"}.`;
    output.append(el("h3", { text: "Score against the planted truth" }), el("p", { text: summary }));
    if (t.plants.length) {
      output.append(
        table(
          ["Planted", "Columns", "Strength", "Found"],
          t.plants.map((p) => [
            p.kind,
            p.columns.join(" and "),
            fmt(p.strength),
            el("span", { class: `tag ${p.found ? "good" : "bad"}`, text: p.found ? "found" : "missed" }),
          ]),
          [2],
        ),
      );
    }
  }

  if (result.measures) {
    output.append(el("p", { class: "hint", text: `This is a ${result.layout}, so each measure is analyzed on its own.` }));
    for (const m of result.measures) {
      output.append(el("h3", { text: m.measure }));
      if (m.notes.length) output.append(el("p", { class: "hint", text: m.notes.join("; ") }));
      output.append(...(m.insights.length ? insightList(m.insights) : [el("p", { text: "No finding survived the checks." })]));
    }
  } else {
    output.append(el("h3", { text: "Insights" }));
    if (result.insights.length) output.append(...insightList(result.insights));
    else
      output.append(
        el("p", {
          text: result.confirmed_split
            ? "No finding survived the checks."
            : "Nothing could be confirmed, because the table is too small to hold rows back for a check.",
        }),
      );
    if (result.leads && result.leads.length) {
      output.append(
        el("h3", { text: "Leads that could not be confirmed" }),
        el("p", { class: "hint", text: result.leads_note }),
        ...insightList(result.leads, true),
      );
    }
    if (result.findings && result.findings.length) {
      const d = el("details", {}, el("summary", { text: `Every guarded finding (${result.findings.length})` }));
      d.append(
        table(
          ["Status", "Kind", "Columns", "Effect", "p", "Note"],
          result.findings.map((f) => [
            f.status.replaceAll("_", " "),
            f.kind,
            f.columns.join(", "),
            `${f.effect_name} ${fmt(f.effect, 3)}`,
            fmt(f.p_value, 3),
            f.note,
          ]),
          [4],
        ),
      );
      output.append(d);
    }
  }
  output.append(el("details", {}, el("summary", { text: "Cleaning report" }), el("pre", { text: result.cleaning })));
  output.hidden = false;
  setStatus(`Done. ${label} took ${(ms / 1000).toFixed(1)} seconds.`);
}

function renderBench(b) {
  const body = $("#bench-body");
  body.replaceChildren();
  const e = b.engine;
  body.append(
    el("h3", { text: "The statistics engine alone" }),
    table(
      ["Measure", "Held-out bench"],
      [
        ["Easy null tables with any false finding", `${e.null_files_with_any_false_finding} of ${e.null_files}`],
        ["Hard null tables with any false finding", `${e.hard_null_files_with_any_false_finding} of ${e.hard_null_files}`],
        ["Recall on planted tables", pct(e.recall)],
        ["Planted leaks flagged", e.leaks_flagged],
        ["Seconds for all 150 tables", e.seconds],
      ],
      [1],
    ),
    el(
      "p",
      { class: "hint" },
      "Recall by kind: ",
      Object.entries(e.recall_by_kind)
        .map(([k, v]) => `${k} ${pct(v)}`)
        .join(", "),
      ". Source: ",
      el("code", { text: b.sources.engine }),
    ),
  );

  const names = Object.keys(b.models);
  const label = (n) => (n === "base" ? "Base model" : n === b.chosen ? "Round two adapter" : "Round one adapter");
  const rows = [
    ["Confirmed pairs named", "confirmed_named", pct],
    ["Recall on planted pairs", "recall", pct],
    ["Mean rounds", "mean_rounds", (x) => fmt(x)],
    ["Failed code steps", "failed_step_share", pct],
    ["False pairs per null table", "false_per_null_table", (x) => fmt(x)],
    ["False pairs per hard null table", "false_per_hard_null_table", (x) => fmt(x)],
  ];
  body.append(
    el("h3", { text: "The model in guided mode, on 30 tables it had never seen" }),
    el(
      "p",
      { class: "hint" },
      "The model plans the analysis, writes code and explains the guarded findings. It is never allowed to type a number. These are the fresh bench tables, which no model had answered before this run.",
    ),
    table(
      ["Measure", ...names.map(label)],
      rows.map(([title, key, f]) => [title, ...names.map((n) => f(b.models[n].fresh?.[key]))]),
      names.map((_, i) => i + 1),
    ),
    el("p", { class: "hint" }, "The model-backed demo comes later. Source: ", el("code", { text: b.sources.models })),
  );
}

async function main() {
  const manifest = await (await fetch("manifest.json")).json();
  $("#build").textContent = `Engine build ${manifest.commit || "local"}, ${manifest.built}, running on Pyodide ${manifest.pyodide}.`;

  for (const d of manifest.demos) {
    const b = el("button", { type: "button", title: d.about, "data-demo": d.id, text: d.label });
    b.addEventListener("click", () => fetchTable(d.file, d.label, d.truth));
    $("#demos").append(b);
  }
  for (const p of manifest.public) {
    const b = el("button", { type: "button", "data-public": p.url, text: p.label });
    b.addEventListener("click", () => fetchTable(p.url, p.label));
    $("#public").append(b);
  }
  $("#url-form").addEventListener("submit", (ev) => {
    ev.preventDefault();
    const url = $("#url").value.trim();
    if (url) fetchTable(url, new URL(url).pathname.split("/").pop() || url);
  });
  $("#file").addEventListener("change", async (ev) => {
    const f = ev.target.files[0];
    if (!f) return;
    analyze(new Uint8Array(await f.arrayBuffer()), f.name, null, f.name);
    ev.target.value = "";
  });

  fetch("data/bench.json")
    .then((r) => r.json())
    .then(renderBench)
    .catch((e) => ($("#bench-body").textContent = `Results could not load: ${e.message}`));

  setBusy(true);
  worker = new Worker("worker.js", { type: "module" });
  worker.onmessage = (ev) => {
    const msg = ev.data;
    if (msg.type === "progress") setStatus(`${msg.text}…`);
    else if (msg.type === "ready") {
      ready = true;
      setBusy(false);
      setStatus(`The engine is ready, running Python ${msg.python} in your browser. Pick a table.`);
    } else if (msg.type === "result" && pending && msg.id === pending.id) {
      const label = pending.label;
      pending = null;
      setBusy(false);
      render(JSON.parse(msg.json), label, msg.ms);
    } else if (msg.type === "error") {
      pending = null;
      setBusy(false);
      setStatus(
        ready ? `The analysis failed: ${msg.text}` : `The engine could not load: ${msg.text}`,
        true,
      );
    }
  };
  worker.onerror = (e) => setStatus(`The engine could not start: ${e.message}`, true);
  worker.postMessage({ type: "boot", manifest });
}

main().catch((e) => setStatus(`The page could not start: ${e.message}`, true));
