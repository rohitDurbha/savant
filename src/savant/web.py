"""Entry point for the in-browser demo, which runs this package under Pyodide.

The page hands over the raw bytes of a file and gets back one JSON document with the
cleaning report, ranked insights with their Vega-Lite specs, every guarded finding and,
for the bundled demo tables, a grade against the planted truth.
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import polars as pl

from .clean import clean_file
from .engine import Analysis, Finding, Settings, analyze
from .grade import grade
from .insights import Insight, leads, rank
from .longform import detect, split
from .overview import overview, takeaway
from .plan import execute, public, rule_plan
from .planted import Plant, Task
from .profile import build_card
from .report_html import leads_note, payload

SUFFIXES = (".csv", ".tsv", ".json", ".jsonl", ".parquet")
MAX_BYTES = 20 * 1024 * 1024  # the browser holds the file and the engine in one tab


def _items(insights: list[Insight], df: pl.DataFrame) -> list[dict]:
    out = []
    for ins in insights:
        try:
            item = payload(ins, df)
            t = ins.lead.test
            sentence = takeaway(t.kind, list(t.columns), t.note, df)
            if sentence:
                item["takeaway"] = sentence
            out.append(item)
        except ValueError as e:  # a chart that breaks the lint rules is left out, not drawn
            out.append(
                {
                    "headline": ins.headline,
                    "related": [],
                    "status": ins.lead.status,
                    "columns": list(ins.lead.test.columns),
                    "spec": None,
                    "chart_error": str(e),
                }
            )
    return out


def _finding(f: Finding) -> dict:
    t = f.test
    return {
        "status": f.status,
        "kind": t.kind,
        "columns": list(t.columns),
        "method": t.method,
        "effect_name": t.effect_name,
        "effect": round(t.effect, 4),
        "p_value": float(f"{t.p_value:.3g}"),
        "note": t.note,
    }


def _grade(truth: dict, df: pl.DataFrame, res: Analysis) -> dict:
    plants = [Plant(p["kind"], tuple(p["columns"]), p["strength"]) for p in truth["plants"]]
    score = grade(Task(truth.get("id", "demo"), df, plants), res)
    reported = {frozenset(f.test.columns) for f in res.reported}
    flagged = {frozenset(f.test.columns) for f in res.findings if f.status == "leakage"}
    return {
        "plants": [
            {
                "kind": p.kind,
                "columns": list(p.columns),
                "strength": round(p.strength, 3),
                "found": frozenset(p.columns) in (flagged if p.kind == "leak" else reported),
            }
            for p in plants
        ],
        "found": score.found,
        "planted": score.planted,
        "false_findings": score.false_findings,
        "derived": score.derived,
    }


def run(data: bytes, name: str, truth: str | None = None, stability_runs: int = 100) -> str:
    """Clean, scan and rank one file, and return the result as a JSON string."""
    started = time.time()
    suffix = Path(name).suffix.lower()
    if suffix not in SUFFIXES:
        return json.dumps(
            {
                "error": f"{suffix or 'This file type'} cannot be read in the browser. "
                "Save the table as CSV, TSV, JSON, JSON Lines or Parquet and try again."
            }
        )
    if len(data) > MAX_BYTES:
        return json.dumps(
            {"error": f"The file is {len(data) / 1e6:.1f} MB, above the 20 MB browser limit."}
        )
    s = Settings(stability_runs=stability_runs)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"table{suffix}"
        path.write_bytes(data)
        try:
            df, cleaning = clean_file(path)
        except Exception as e:  # any reader error goes back to the page as text
            return json.dumps({"error": f"The file could not be read: {e}"})
    if df.height == 0 or df.width < 2:
        return json.dumps({"error": "The table needs at least two columns and one row."})

    out: dict = {
        "name": name,
        "rows": df.height,
        "columns": df.width,
        "cleaning": cleaning.to_text(),
    }
    try:
        # The engine executes an analysis plan. The built-in rules write it for now, and
        # the trained model will write it once it beats them on the analyst bench.
        plan = rule_plan(df)
        out["overview"] = public(execute(plan, df))
        out["overview"]["planner"] = "rules"
        out["overview"]["roles"] = plan.get("roles", {})
    except Exception as e:  # noqa: BLE001 - fall back to the direct dashboard
        out["overview_error"] = str(e)
        try:
            out["overview"] = overview(df, build_card(df))
        except Exception as e2:  # noqa: BLE001 - the dashboard is extra, the checks still run
            out["overview_error"] += f"; {e2}"
    layout = detect(df)
    if layout is not None:
        out["layout"] = layout.describe()
        out["measures"] = []
        for measure, (sub, notes) in split(df, layout).items():
            res = analyze(sub, s)
            ranked = rank(res.findings, limit=4, time_column=res.card.time_column)
            out["measures"].append(
                {"measure": measure, "notes": notes, "insights": _items(ranked, sub)}
            )
        out["seconds"] = round(time.time() - started, 1)
        return json.dumps(out, default=str)

    res = analyze(df, s)
    out["tests"] = len(res.ledger)
    out["dropped"] = res.dropped
    out["confirmed_split"] = res.confirmed_split
    out["insights"] = _items(rank(res.findings, time_column=res.card.time_column), df)
    out["leads"] = (
        []
        if res.confirmed_split
        else _items(leads(res.findings, time_column=res.card.time_column), df)
    )
    if out["leads"]:
        out["leads_note"] = leads_note(df.height, s)
    order = {"confirmed": 0, "leakage": 1, "explained_by_time": 2, "zero_artifact": 3}
    shown = sorted(res.findings, key=lambda f: (order.get(f.status, 4), -f.test.effect))
    out["findings"] = [_finding(f) for f in shown[:40]]
    if truth:
        out["truth"] = _grade(json.loads(truth), df, res)
    out["seconds"] = round(time.time() - started, 1)
    return json.dumps(out, default=str)
