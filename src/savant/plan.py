"""The analysis plan: what an analyst decides, written down so the engine can carry it out.

A planner, which is the trained model or the built-in rules, writes one JSON plan for a raw
table. It never writes a number. The engine validates the plan, sends back plain errors
when something is wrong, and then computes every value itself.

    {
      "clean": [{"fix": "missing_code", "column": "c", "value": -999},
                {"fix": "zero_is_missing", "column": "c"},
                {"fix": "dedupe"}],
      "roles": {"column": "id | time | measure_sum | measure_level | group | entity | text"},
      "headline": ["measure", "measure"],
      "panels": [{"type": "trend", "measure": "m"},
                 {"type": "season", "measure": "m"},
                 {"type": "top", "group": "g", "measure": "m"},
                 {"type": "compare", "group": "g", "measure": "m"},
                 {"type": "series", "group": "g", "measure": "m"},
                 {"type": "distribution", "measure": "m"}],
      "forecast": [{"measure": "m", "agg": "sum | mean | count", "grain": "month", "horizon": 3}],
      "predict": [{"target": "m"}]
    }

A measure of null in a trend, top or forecast entry means counting rows.
"""

from __future__ import annotations

import json

import polars as pl

from .atasks import ROLES
from .clean import clean
from .forecast import forecast as run_forecast
from .forecast import panel as forecast_panel
from .overview import (
    Plan,
    _by_group,
    _cadence,
    _distribution,
    _monthly,
    _rhythm,
    _series,
    _top,
    _yearly,
    kpis,
    money_like,
    trim_time,
)
from .overview import (
    plan as rule_layout,
)
from .profile import build_card

PANELS = ("trend", "season", "top", "compare", "series", "distribution")
FIXES = ("missing_code", "zero_is_missing", "dedupe")
GRAINS = ("month", "quarter", "week", "day", "year")
MAX_PANELS = 8


# ---------------------------------------------------------------- validation


def validate(plan: dict, df: pl.DataFrame) -> list[str]:
    """Plain problems with a plan, in words a model can act on."""
    errs: list[str] = []
    if not isinstance(plan, dict):
        return ["The plan must be one JSON object."]
    cols = set(df.columns)
    shapes = {
        "clean": '{"fix": "dedupe"}',
        "panels": '{"type": "trend", "measure": "column"}',
        "forecast": '{"measure": "column", "agg": "sum", "grain": "month", "horizon": 3}',
        "predict": '{"target": "column"}',
    }
    for key, example in shapes.items():
        items = plan.get(key)
        if items is None:
            continue
        if not isinstance(items, list):
            errs.append(f"{key} must be a list.")
            plan[key] = []
            continue
        bad = [x for x in items if not isinstance(x, dict)]
        if bad:
            errs.append(
                f"Each entry in {key} must be an object such as {example}, "
                f"not {json.dumps(bad[0])[:60]}."
            )
            plan[key] = [x for x in items if isinstance(x, dict)]
    head = plan.get("headline")
    if head is not None and (
        not isinstance(head, list) or not all(isinstance(x, str) for x in head)
    ):
        errs.append('headline must be a list of column names, such as ["column"].')
        plan["headline"] = [x for x in head if isinstance(x, str)] if isinstance(head, list) else []
    roles = plan.get("roles") or {}
    if isinstance(roles, dict) and roles and set(roles) <= set(ROLES) and not set(roles) & cols:
        errs.append(
            "roles maps each column to its role, such as "
            f'{{"{df.columns[0]}": "time"}}, not a role to a column.'
        )
        roles = {}
    if not isinstance(roles, dict) or not roles:
        errs.append("Give a role for every column under roles.")
        roles = {}
    for c, r in roles.items():
        if not isinstance(r, str):
            errs.append(f"The role of {c} must be one word, such as measure_sum.")
        elif c not in cols:
            errs.append(f"roles names {c}, which is not a column.")
        elif r not in ROLES:
            errs.append(f"{c} has role {r}. Use one of {', '.join(ROLES)}.")
    missing = [c for c in df.columns if c not in roles]
    if missing:
        errs.append(f"These columns have no role: {', '.join(missing[:8])}.")
    times = [c for c, r in roles.items() if r == "time"]
    if len(times) > 1:
        errs.append("Mark at most one column as time.")
    numeric = {c for c in df.columns if df[c].dtype.is_numeric()}

    def measure_ok(m, where: str, allow_none: bool = False) -> None:
        if m is None and allow_none:
            return
        if m not in cols:
            errs.append(f"{where} uses {m}, which is not a column.")
        elif m not in numeric:
            errs.append(f"{where} uses {m}, which is not numeric.")

    for i, f in enumerate(plan.get("clean") or []):
        fix = f.get("fix")
        if fix is None and set(f) & set(FIXES):
            errs.append(
                f"clean step {i + 1} must name its fix under the key fix, "
                'such as {"fix": "missing_code", "column": "c", "value": -999}.'
            )
            continue
        if fix not in FIXES:
            errs.append(f"clean step {i + 1} has fix {fix}. Use one of {', '.join(FIXES)}.")
        elif fix != "dedupe":
            measure_ok(f.get("column"), f"clean step {i + 1}")
            if fix == "missing_code" and not isinstance(f.get("value"), (int, float)):
                errs.append(f"clean step {i + 1} needs the missing code as a number in value.")
    for m in plan.get("headline") or []:
        if m not in cols and (" " in m or any(ch.isdigit() for ch in m)):
            errs.append("headline lists column names only, never sentences or numbers.")
            break
        measure_ok(m, "headline")
    panels = plan.get("panels") or []
    if len(panels) > MAX_PANELS:
        errs.append(f"Keep to {MAX_PANELS} panels or fewer.")
    for i, p in enumerate(panels):
        kind = p.get("type")
        where = f"panel {i + 1} ({kind})"
        if kind not in PANELS:
            errs.append(f"panel {i + 1} has type {kind}. Use one of {', '.join(PANELS)}.")
            continue
        if kind in ("trend", "season", "series") and not times:
            errs.append(f"{where} needs a column with role time.")
        measure_ok(p.get("measure"), where, allow_none=kind in ("trend", "top"))
        if kind in ("top", "compare", "series"):
            g = p.get("group")
            if g not in cols:
                errs.append(f"{where} needs a group that is a column, not {g}.")
    for i, f in enumerate(plan.get("forecast") or []):
        if not times:
            errs.append("A forecast needs a column with role time.")
        measure_ok(f.get("measure"), f"forecast {i + 1}", allow_none=True)
        if f.get("agg", "sum") not in ("sum", "mean", "count"):
            errs.append(f"forecast {i + 1} needs agg of sum, mean or count.")
        if f.get("grain", "month") not in GRAINS:
            errs.append(f"forecast {i + 1} needs a grain from {', '.join(GRAINS)}.")
        if not 1 <= int(f.get("horizon", 3) or 0) <= 12:
            errs.append(f"forecast {i + 1} needs a horizon from 1 to 12.")
    for i, f in enumerate(plan.get("predict") or []):
        if f.get("target") not in cols:
            errs.append(f"predict {i + 1} needs a target that is a column.")
    return errs


def parse(text: str) -> tuple[dict | None, str]:
    """The plan inside a reply, tolerant of code fences and text around it."""
    t = text.strip()
    if "```" in t:
        parts = t.split("```")
        t = max(parts, key=len)
        t = t[t.find("{") :] if "{" in t else t
    start, end = t.find("{"), t.rfind("}")
    if start < 0 or end <= start:
        return None, "The reply holds no JSON object."
    try:
        return json.loads(t[start : end + 1]), ""
    except json.JSONDecodeError as e:
        return None, f"The plan is not valid JSON: {e.msg} at character {e.pos}."


# ---------------------------------------------------------------- execution


def apply_cleaning(raw: pl.DataFrame, steps: list[dict]) -> tuple[pl.DataFrame, list[str]]:
    df, report = clean(raw, drop_duplicates=False)
    notes = [line.lstrip("- ") for line in report.to_text().splitlines() if line.strip()]
    for f in steps:
        fix, c = f.get("fix"), f.get("column")
        if fix == "dedupe":
            before = df.height
            df = df.unique(maintain_order=True)
            notes.append(f"removed {before - df.height} repeated rows")
        elif fix == "missing_code" and c in df.columns:
            v = f.get("value")
            hit = int((df[c] == v).sum())
            df = df.with_columns(pl.when(pl.col(c) == v).then(None).otherwise(pl.col(c)).alias(c))
            notes.append(f"treated {hit} values of {v} in {c} as missing")
        elif fix == "zero_is_missing" and c in df.columns:
            hit = int((df[c] == 0).sum())
            df = df.with_columns(pl.when(pl.col(c) == 0).then(None).otherwise(pl.col(c)).alias(c))
            notes.append(f"treated {hit} zeros in {c} as missing")
    return df, notes


def _layout(df: pl.DataFrame, plan: dict) -> Plan:
    """The dashboard layout implied by the planner's roles, with no guessing from names."""
    roles = plan.get("roles") or {}
    time = next((c for c, r in roles.items() if r == "time"), None)
    yearly_only = False
    notes: list[str] = []
    if time is not None:
        dt = df[time].dtype
        if dt.is_numeric():
            yearly_only = True
        elif dt not in (pl.Date, pl.Datetime):
            time = None
    measures = [m for m in plan.get("headline") or [] if m in df.columns]
    measures += [c for c, r in roles.items() if r.startswith("measure") and c not in measures]
    named = [p.get("group") for p in plan.get("panels") or [] if p.get("group")]
    groups = [c for c, r in roles.items() if r == "group"]
    groups = [g for g in dict.fromkeys(named) if g in groups] + [
        g for g in groups if g not in named
    ]
    entity = next((c for c, r in roles.items() if r == "entity"), None)
    series = next(
        (p.get("group") for p in plan.get("panels") or [] if p.get("type") == "series"), None
    )
    has_clock = bool(time and df[time].dtype == pl.Datetime)
    cadence = _cadence(df[time]) if time else None
    panel = False
    if time:
        for g in [series, entity]:
            if g and g in df.columns:
                per = df.select(time, g).drop_nulls()
                if (
                    per.height
                    and per.unique().height >= 0.97 * per.height
                    and per.height >= 1.8 * per[time].n_unique()
                ):
                    panel = True
    return Plan(
        time,
        yearly_only,
        has_clock,
        measures[:4],
        groups[:3],
        cadence,
        series,
        panel,
        entity,
        notes,
        adds={c: r == "measure_sum" for c, r in roles.items() if r.startswith("measure")},
    )


def _predict_panel(df: pl.DataFrame, target: str) -> dict | None:
    try:
        from .drivers import drivers  # needs pandas and scikit-learn, absent in the browser
    except ImportError:
        return None
    sub = df.select([c for c in df.columns if df[c].null_count() < df.height])
    res = drivers(sub, target)
    if not res.reliable:
        return {
            "id": f"predict-{target}",
            "title": f"Can {target} be predicted",
            "takeaway": (
                f"No. A model of {target} from the other columns did no better "
                f"than a simple baseline on rows it never saw. {res.note}"
            ).strip(),
            "ranked": [],
        }
    lift = res.score - res.baseline
    word = "accuracy" if res.task == "classification" else "R squared"
    top = res.drivers[:6]
    total = sum(d.importance for d in top) or 1
    items = [
        {"name": d.feature, "value": f"{d.importance:.3f}", "share": d.importance / total}
        for d in top
    ]
    names = ", ".join(d.feature for d in top[:3]) or "no single column"
    take = (
        f"Yes. On rows it never saw, a model of {target} reached {word} "
        f"{res.score:.2f}, against {res.baseline:.2f} for a simple baseline, "
        f"a gain of {lift:.2f}. The columns it leans on most are {names}."
    )
    if res.leaks:
        take += (
            f" {', '.join(res.leaks)} predicted it almost perfectly alone, "
            "so they were set aside as likely leaks."
        )
    return {
        "id": f"predict-{target}",
        "title": f"What predicts {target}",
        "takeaway": take,
        "ranked": items,
        "predictable": True,
        "score": round(res.score, 3),
        "baseline": round(res.baseline, 3),
    }


def execute(plan: dict, raw: pl.DataFrame) -> dict:
    """Clean, lay out and compute everything a valid plan asks for."""
    df, clean_notes = apply_cleaning(raw, plan.get("clean") or [])
    time = next((c for c, r in (plan.get("roles") or {}).items() if r == "time"), None)
    trimmed: list[str] = []
    if time in df.columns and df[time].dtype in (pl.Date, pl.Datetime):
        df, trimmed, _ = trim_time(df, time)
    p = _layout(df, plan)
    p.notes = trimmed + (p.notes or [])
    built: list[dict] = []
    failed: list[str] = []

    def add(kind: str, fn) -> None:
        try:
            x = fn()
        except Exception as e:  # noqa: BLE001 - one failed panel is reported, not fatal
            failed.append(f"{kind} could not be built because {e}")
            return
        if x is None:
            failed.append(f"{kind} had too little data to draw")
        elif all(x["id"] != b["id"] for b in built):
            built.append(x)

    for spec in (plan.get("panels") or [])[:MAX_PANELS]:
        kind, m, g = spec.get("type"), spec.get("measure"), spec.get("group")
        if kind == "trend" and p.time:
            grain = spec.get("grain") or ("year" if _span_years(df, p.time) >= 3 else "month")
            yearly = p.yearly_only or grain == "year"
            add(
                "trend",
                (lambda m=m: _yearly(df, p, m)) if yearly else (lambda m=m: _monthly(df, p, m)),
            )
        elif kind == "season" and p.time:
            add("season", lambda m=m: _rhythm(df, p, m))
        elif kind == "series" and p.time and g:
            q = Plan(**{**p.__dict__, "series": g})
            add("series", lambda m=m, q=q: _series(df, q, m))
        elif kind == "top" and g:
            add("top", lambda g=g, m=m: _top(df, p, g, m))
        elif kind == "compare" and g and m:
            add("compare", lambda g=g, m=m: _by_group(df, g, m))
        elif kind == "distribution" and m:
            add("distribution", lambda m=m: _distribution(df, m))
    forecasts = []
    for f in (plan.get("forecast") or [])[:2]:
        if not p.time:
            continue
        m = f.get("measure")
        agg = f.get("agg", "sum" if (m is None or p.adds.get(m)) else "mean")
        fc = run_forecast(df, p.time, m, agg, f.get("grain", "month"), int(f.get("horizon", 3)))
        forecasts.append(fc)
        add("forecast", lambda fc=fc, m=m: forecast_panel(fc, bool(m) and money_like(m)))
    predictions = []
    for f in (plan.get("predict") or [])[:1]:
        t = f.get("target")
        if t in df.columns:
            x = None
            try:
                x = _predict_panel(df, t)
            except Exception as e:  # noqa: BLE001
                failed.append(f"prediction of {t} failed because {e}")
            if x:
                built.append(x)
                predictions.append(x)
    return {
        "time": p.time,
        "measures": p.measures,
        "dimensions": p.dims,
        "notes": (p.notes or []),
        "cleaning": clean_notes,
        "kpis": kpis(df, p),
        "panels": built,
        "failed": failed,
        "forecasts": forecasts,
        "predictions": predictions,
        "table": df,
    }


def _span_years(df: pl.DataFrame, time: str) -> float:
    t = df[time].drop_nulls()
    if not len(t):
        return 0
    if t.dtype.is_numeric():
        return float(t.max() - t.min())
    return (t.max() - t.min()).days / 365.25


def public(result: dict) -> dict:
    """The parts of an executed plan that go to the page."""
    return {k: v for k, v in result.items() if k not in ("forecasts", "predictions", "table")}


# ---------------------------------------------------------------- the rule-based planner


def rule_plan(raw: pl.DataFrame) -> dict:
    """The plan today's hand-written rules would write. This is the baseline to beat."""
    df, _ = clean(raw, drop_duplicates=False)
    card = build_card(df)
    lay, _ = rule_layout(df, card)
    roles: dict[str, str] = {}
    kind_role = {
        "id": "id",
        "datetime": "time",
        "categorical": "group",
        "boolean": "group",
        "entity": "entity",
        "text": "text",
        "code": "group",
    }
    for c in card.columns:
        if c.name == lay.time:
            roles[c.name] = "time"
        elif c.name == lay.entity:
            roles[c.name] = "entity"
        elif c.kind == "numeric":
            from .overview import additive

            roles[c.name] = "measure_sum" if additive(c.name, df[c.name]) else "measure_level"
        else:
            roles[c.name] = kind_role.get(c.kind, "text")
            if roles[c.name] == "time" and c.name != lay.time:
                roles[c.name] = "text"
    fixes: list[dict] = []
    if df.height != df.unique().height:
        fixes.append({"fix": "dedupe"})
    for c in df.columns:
        s = df[c]
        if s.dtype.is_numeric():
            for code in (-999, -99, 9999, 99999, -1):
                share = float((s == code).mean())
                if share > 0.005 and (
                    code < 0 < float(s.median() or 0) or code >= 9999 > float(s.quantile(0.9) or 0)
                ):
                    fixes.append({"fix": "missing_code", "column": c, "value": code})
                    break
    m = lay.measures[0] if lay.measures else None
    m2 = lay.measures[1] if len(lay.measures) > 1 else None
    panels: list[dict] = []
    if lay.time:
        if lay.series and m:
            panels.append({"type": "series", "group": lay.series, "measure": m})
        else:
            grains = ["year"] if lay.yearly_only else ["year", "month"]
            if not lay.cadence and not lay.panel:
                panels += [{"type": "trend", "measure": None, "grain": g} for g in grains]
            if m:
                panels += [{"type": "trend", "measure": m, "grain": g} for g in grains]
                panels.append({"type": "season", "measure": m})
    for g in lay.dims[:2]:
        panels.append({"type": "top", "group": g, "measure": m})
        if m:
            panels.append({"type": "compare", "group": g, "measure": m})
    if lay.entity and m:
        panels.append({"type": "top", "group": lay.entity, "measure": m})
    if m:
        panels.append({"type": "distribution", "measure": m})
    plan = {
        "clean": fixes,
        "roles": roles,
        "headline": [x for x in (m, m2) if x],
        "panels": panels[:MAX_PANELS],
        "forecast": [
            {
                "measure": m,
                "agg": "sum" if roles.get(m) == "measure_sum" else "mean",
                "grain": "year" if lay.yearly_only else "month",
                "horizon": 3,
            }
        ]
        if lay.time and m
        else [],
        "predict": [{"target": m}] if m else [],
    }
    return plan
