"""Grades for the analyst skills, each from 0 to 1, against the truth of an analyst task.

* clean: planted damage that the plan fixed, with wrong fixes counted against it.
* roles: columns given the right role. Mixing up a summed and a level measure, or a group
  and an entity, earns half credit, because the column was still understood as that kind.
* dashboard: whether the headline leads with the measure that matters and the panels show
  the planted season, trend and leading group, times the share of panels that could be built.
* forecast: whether the plan forecast the right measure, scored by how much it beat
  repeating the last value on the real future that was held back from the table.
* predict: whether the plan asked to predict the column that can be predicted, and the
  engine confirmed it on held-out rows.

The relationship skill keeps its own grade in grade.py, on the planted pair tables.
"""

from __future__ import annotations

from .atasks import AnalystTask
from .forecast import score_against

SKILLS = ("clean", "roles", "dashboard", "forecast", "predict")
NEAR = {
    frozenset({"measure_sum", "measure_level"}),
    frozenset({"group", "entity"}),
    frozenset({"id", "entity"}),
}


def grade_clean(plan: dict, task: AnalystTask) -> float:
    steps = plan.get("clean") or []
    want = set()
    for d in task.damage:
        want.add(("dedupe", None) if d["kind"] == "duplicate_rows" else (d["kind"], d["column"]))
    got = {
        ("dedupe", None) if s.get("fix") == "dedupe" else (s.get("fix"), s.get("column"))
        for s in steps
    }
    hit = len(want & got)
    wrong = len(got - want)
    return hit / (len(want) + wrong) if want or wrong else 1.0


def grade_roles(plan: dict, task: AnalystTask) -> float:
    roles = plan.get("roles") or {}
    total = 0.0
    for c, r in task.roles.items():
        g = roles.get(c)
        if g == r:
            total += 1
        elif g and frozenset({g, r}) in NEAR:
            total += 0.5
    return total / len(task.roles)


def _panels_on(
    plan: dict, kinds: tuple[str, ...], measure: str | None = None, group: str | None = None
) -> bool:
    for p in plan.get("panels") or []:
        if p.get("type") not in kinds:
            continue
        if measure is not None and p.get("measure") != measure:
            continue
        if group is not None and p.get("group") != group:
            continue
        return True
    return False


def grade_dashboard(plan: dict, task: AnalystTask, result: dict | None) -> float:
    st = task.story
    checks = []
    head = (plan.get("headline") or [])[:2]
    checks.append(1.0 if st["key_measure"] in head else 0.0)
    season = st.get("season") or {}
    if season.get("measure"):
        checks.append(1.0 if _panels_on(plan, ("season",), season["measure"]) else 0.0)
    trend = st.get("trend") or {}
    if trend.get("measure"):
        checks.append(1.0 if _panels_on(plan, ("trend", "series"), trend["measure"]) else 0.0)
    top = st.get("top_group") or {}
    if top.get("value"):
        checks.append(
            1.0 if _panels_on(plan, ("top", "compare", "series"), group=top["group"]) else 0.0
        )
    asked = (
        len((plan.get("panels") or [])[:8])
        + len(plan.get("forecast") or [])
        + len(plan.get("predict") or [])
    )
    built = len(result["panels"]) if result else 0
    quality = built / asked if asked else 0.0
    return round(sum(checks) / len(checks) * min(1.0, quality), 4)


def grade_forecast(plan: dict, task: AnalystTask, result: dict | None) -> tuple[float, dict]:
    truth = task.forecast
    want = [f for f in plan.get("forecast") or [] if f.get("measure") == truth["measure"]]
    if not want or not result:
        return 0.0, {}
    fc = next((f for f in result.get("forecasts", []) if f.measure == truth["measure"]), None)
    if fc is None or not fc.future:
        return 0.0, {}
    detail = score_against(fc, truth["future"])
    skill = detail.get("skill")
    agg_ok = want[0].get("agg", "sum") == truth["agg"]
    if skill is None:
        return 0.0, detail
    return round(max(0.0, min(1.0, skill)) * (1.0 if agg_ok else 0.5), 4), detail


def grade_predict(plan: dict, task: AnalystTask, result: dict | None) -> float:
    targets = [f.get("target") for f in plan.get("predict") or []]
    if task.predict["target"] not in targets:
        return 0.0
    hit = next(
        (
            p
            for p in (result or {}).get("predictions", [])
            if p["id"] == f"predict-{task.predict['target']}"
        ),
        None,
    )
    return 1.0 if hit and hit.get("predictable") else 0.5


def _objects(plan: dict) -> dict:
    """The plan with any entry that is not an object dropped, so grading never crashes."""
    out = dict(plan)
    for key in ("clean", "panels", "forecast", "predict"):
        v = out.get(key)
        out[key] = [x for x in v if isinstance(x, dict)] if isinstance(v, list) else []
    head = out.get("headline")
    out["headline"] = [x for x in head if isinstance(x, str)] if isinstance(head, list) else []
    if not isinstance(out.get("roles"), dict):
        out["roles"] = {}
    return out


def grade(plan: dict | None, task: AnalystTask, result: dict | None) -> dict:
    if isinstance(plan, dict):
        plan = _objects(plan)
    if not plan:
        return {s: 0.0 for s in SKILLS} | {"overall": 0.0, "valid": False}
    fc, detail = grade_forecast(plan, task, result)
    out = {
        "clean": round(grade_clean(plan, task), 4),
        "roles": round(grade_roles(plan, task), 4),
        "dashboard": grade_dashboard(plan, task, result),
        "forecast": fc,
        "predict": grade_predict(plan, task, result),
    }
    out["overall"] = round(sum(out[s] for s in SKILLS) / len(SKILLS), 4)
    out["valid"] = result is not None
    out["forecast_detail"] = detail
    return out


def summarize(grades: list[dict], tasks: list[AnalystTask]) -> dict:
    def mean(xs):
        xs = list(xs)
        return round(sum(xs) / len(xs), 4) if xs else None

    out = {"tasks": len(grades)}
    for label, keep in (
        ("named", lambda t: not t.id.endswith("-r")),
        ("renamed", lambda t: t.id.endswith("-r")),
        ("all", lambda t: True),
    ):
        sel = [g for g, t in zip(grades, tasks, strict=True) if keep(t)]
        out[label] = {s: mean(g[s] for g in sel) for s in (*SKILLS, "overall")} | {
            "tasks": len(sel)
        }
    shapes = sorted({t.shape for t in tasks})
    out["by_shape"] = {
        sh: mean(g["overall"] for g, t in zip(grades, tasks, strict=True) if t.shape == sh)
        for sh in shapes
    }
    return out
