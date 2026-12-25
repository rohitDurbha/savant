"""Grades for the analyst skills, each from 0 to 1, against the truth of an analyst task.

* clean: planted damage that the plan fixed, with wrong fixes counted against it.
* roles: columns given the right role. Mixing up a summed and a level measure, or a group
  and an entity, earns half credit, because the column was still understood as that kind.
* dashboard: whether the headline leads with the measure that matters and the panels show
  the planted season, trend and leading group, times the share of panels that could be built.
* forecast: whether the plan forecast the right measure, scored by how much it beat
  repeating the last value on the real future that was held back from the table. On real
  tables half of this grade is for the choice and half for the skill.
* predict: whether the plan asked to predict the column that can be predicted, and the
  engine confirmed it on held-out rows.

Real tables from realbench.py use the same grades with a few allowances. A key may accept
several answers, such as two defensible roles for a column or any of four columns that cut
the table well. A measure may be a derived metric, matched by what it computes and not by
its name. The forecast is scored on rows held back from the end of the real table.

The relationship skill keeps its own grade in grade.py, on the planted pair tables.
"""

from __future__ import annotations

from .atasks import AnalystTask
from .evalstats import cluster_of, mean_ci, rename_gap
from .forecast import _series, score_against

SKILLS = ("clean", "roles", "dashboard", "forecast", "predict")
NEAR = {
    frozenset({"measure_sum", "measure_level"}),
    frozenset({"group", "entity"}),
    frozenset({"id", "entity"}),
}


def _opts(x) -> list:
    return x if isinstance(x, list) else [x]


def _step_key(s: dict) -> tuple:
    fix = s.get("fix")
    if fix == "dedupe":
        return ("dedupe", None)
    if fix == "make_date":
        cols = s.get("columns") or [None]
        return ("make_date", cols[0])
    return (fix, s.get("column"))


def canon(plan: dict, name: str | None, depth: int = 0) -> str | None:
    """What a measure in a plan computes, such as ratio(Profit|Sales), whatever its name."""
    if name is None:
        return "rows"
    if depth > 4:
        return name
    for d in plan.get("derive") or []:
        if isinstance(d, dict) and d.get("name") == name:
            cols = d.get("columns") or []
            if len(cols) != 2:
                return name
            a, b = (canon(plan, c, depth + 1) for c in cols)
            if d.get("op") in ("add", "multiply"):
                a, b = sorted((a, b))
            return f"{d.get('op')}({a}|{b})"
    return name


def _norm(opt: str | None) -> str | None:
    """A key's measure option in the same form canon gives, with add and multiply sorted."""
    if opt is None or not (opt.endswith(")") and "(" in opt):
        return opt
    op, inner = opt[:-1].split("(", 1)
    depth = 0
    for i, ch in enumerate(inner):
        depth += (ch == "(") - (ch == ")")
        if ch == "|" and depth == 0:
            a, b = _norm(inner[:i]), _norm(inner[i + 1 :])
            if op in ("add", "multiply"):
                a, b = sorted((a, b))
            return f"{op}({a}|{b})"
    return opt


def grade_clean(plan: dict, task: AnalystTask) -> float:
    steps = plan.get("clean") or []
    got = {_step_key(s) for s in steps}
    need: list[set] = []
    allowed: set = set()
    for d in task.damage:
        kind = "dedupe" if d["kind"] in ("duplicate_rows", "dedupe") else d["kind"]
        keys = {(kind, None)} if kind == "dedupe" else {(kind, c) for c in _opts(d["column"])}
        allowed |= keys
        if not d.get("optional"):
            need.append(keys)
    hit = sum(1 for keys in need if keys & got)
    wrong = len(got - allowed)
    return hit / (len(need) + wrong) if need or wrong else 1.0


def grade_roles(plan: dict, task: AnalystTask) -> float:
    roles = plan.get("roles") or {}
    dropped = {s.get("column") for s in plan.get("clean") or [] if s.get("fix") == "drop_column"}
    total = 0.0
    for c, r in task.roles.items():
        ok = r.split("|")
        g = "drop" if c in dropped else roles.get(c)
        if g in ok:
            total += 1
        elif g and any(frozenset({g, x}) in NEAR for x in ok):
            total += 0.5
    return total / len(task.roles)


def _panels_on(plan: dict, kinds: tuple[str, ...], measure=None, group=None) -> bool:
    """Whether a panel of one of these kinds shows any accepted measure and group."""
    measures = {_norm(m) for m in _opts(measure)} if measure is not None else None
    groups = set(_opts(group)) if group is not None else None
    for p in plan.get("panels") or []:
        if p.get("type") not in kinds:
            continue
        if measures is not None and canon(plan, p.get("measure")) not in measures:
            continue
        if groups is not None and p.get("group") not in groups:
            continue
        return True
    return False


def _story_part(st: dict, key: str, field: str):
    """A story entry from either bench: a synthetic dict or a real list of options."""
    v = st.get(key)
    if isinstance(v, dict):
        return v.get(field) if (key != "top_group" or v.get("value")) else None
    return v or None


def grade_dashboard(plan: dict, task: AnalystTask, result: dict | None) -> float:
    st = task.story
    checks = []
    key = st.get("key_measure")
    if key:
        head = {canon(plan, m) for m in (plan.get("headline") or [])[:2]}
        checks.append(1.0 if head & {_norm(k) for k in _opts(key)} else 0.0)
    season = _story_part(st, "season", "measure")
    if season:
        checks.append(1.0 if _panels_on(plan, ("season",), season) else 0.0)
    trend = _story_part(st, "trend", "measure")
    if trend:
        checks.append(1.0 if _panels_on(plan, ("trend", "series"), trend) else 0.0)
    top = _story_part(st, "top_group", "group")
    if top:
        checks.append(1.0 if _panels_on(plan, ("top", "compare", "series"), group=top) else 0.0)
    derived = st.get("derived")
    if derived:
        made = {canon(plan, d.get("name")) for d in plan.get("derive") or []}
        checks.append(1.0 if made & {_norm(x) for x in derived} else 0.0)
    if not checks:
        checks.append(1.0)
    asked = (
        len((plan.get("panels") or [])[:8])
        + len(plan.get("forecast") or [])
        + len(plan.get("predict") or [])
    )
    built = len(result["panels"]) if result else 0
    quality = built / asked if asked else 0.0
    return round(sum(checks) / len(checks) * min(1.0, quality), 4)


def _real_actuals(plan: dict, task: AnalystTask, fc, spec: dict) -> list[float]:
    """The held-back rows, cleaned by the key and measured the plan's way, per period."""
    from .plan import prepare

    truth = task.forecast
    steps = list(truth.get("clean") or [])
    steps += [s for s in plan.get("clean") or [] if s.get("fix") == "make_date"]
    df, _, _ = prepare(truth["holdout"], {"clean": steps, "derive": plan.get("derive") or []})
    time = next((c for c, r in (plan.get("roles") or {}).items() if r == "time"), None)
    m = spec.get("measure")
    if time not in df.columns or (m is not None and m not in df.columns):
        return []
    g = _series(df, time, m, spec.get("agg", "sum"), fc.grain)
    got = {p.isoformat(): float(v) for p, v in zip(g["p"], g["v"], strict=True)}
    out = []
    for p, *_ in fc.future:
        if p not in got:
            break
        out.append(got[p])
    return out


def _grade_real_forecast(plan: dict, task: AnalystTask, result: dict | None):
    truth = task.forecast
    if not truth:
        return (1.0 if not plan.get("forecast") else 0.5), {}
    want = {_norm(m) for m in truth["measures"]}
    specs = [f for f in plan.get("forecast") or [] if canon(plan, f.get("measure")) in want]
    if not specs or not result:
        return 0.0, {}
    f = specs[0]
    if f.get("grain", "month") not in truth["grains"]:
        return 0.0, {"note": f"grain {f.get('grain')} is not one of {truth['grains']}"}
    fc = next(
        (x for x in result.get("forecasts", []) if x.measure == (f.get("measure") or "records")),
        None,
    )
    if fc is None or not fc.future:
        return 0.0, {}
    actual = _real_actuals(plan, task, fc, f)
    detail = score_against(fc, actual)
    skill = detail.get("skill")
    if skill is None:
        return 0.0, detail
    # Half the grade is for choosing the right measure, grain and sum or mean. The other
    # half is how far the forecast beat repeating the last value on the held-back rows.
    # On a real series that wanders like a random walk, nothing beats that, so the choice
    # still earns its half.
    agg_ok = f.get("agg", "sum") == truth["agg"]
    score = (0.5 + 0.5 * max(0.0, min(1.0, skill))) * (1.0 if agg_ok else 0.5)
    return round(score, 4), detail


def grade_forecast(plan: dict, task: AnalystTask, result: dict | None) -> tuple[float, dict]:
    truth = task.forecast
    if not truth or "holdout" in truth:
        return _grade_real_forecast(plan, task, result)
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
    if "targets" in task.predict:
        ok = [t for t in targets if t in task.predict["targets"]]
        if not task.predict["targets"]:
            return 1.0 if not targets else 0.5
        if not ok:
            return 0.0
        target = ok[0]
    else:
        target = task.predict["target"]
        if target not in targets:
            return 0.0
    hit = next(
        (p for p in (result or {}).get("predictions", []) if p["id"] == f"predict-{target}"),
        None,
    )
    return 1.0 if hit and hit.get("predictable") else 0.5


def _objects(plan: dict) -> dict:
    """The plan with any entry that is not an object dropped, so grading never crashes."""
    out = dict(plan)
    for key in ("clean", "derive", "panels", "forecast", "predict"):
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
    out["ci"] = {}
    for label, keep in (
        ("named", lambda t: not t.id.endswith("-r")),
        ("renamed", lambda t: t.id.endswith("-r")),
        ("all", lambda t: True),
    ):
        pairs = [(g, t) for g, t in zip(grades, tasks, strict=True) if keep(t)]
        sel = [g for g, _ in pairs]
        out[label] = {s: mean(g[s] for g in sel) for s in (*SKILLS, "overall")} | {
            "tasks": len(sel)
        }
        # 95% intervals clustered by table, so a named and a renamed copy count as one draw.
        out["ci"][label] = {
            s: mean_ci([g[s] for g in sel], [cluster_of(t.id) for _, t in pairs])
            for s in (*SKILLS, "overall")
        }
    out["rename_gap"] = rename_gap(grades, [t.id for t in tasks])
    shapes = sorted({t.shape for t in tasks})
    out["by_shape"] = {
        sh: mean(g["overall"] for g, t in zip(grades, tasks, strict=True) if t.shape == sh)
        for sh in shapes
    }
    return out
