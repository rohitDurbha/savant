"""The analysis plan: what an analyst decides, written down so the engine can carry it out.

A planner, which is the trained model or the built-in rules, writes one JSON plan for a raw
table. It never writes a number. The engine validates the plan, sends back plain errors
when something is wrong, and then computes every value itself.

    {
      "clean": [{"fix": "missing_code", "column": "c", "value": -999},
                {"fix": "zero_is_missing", "column": "c"},
                {"fix": "dedupe"}, {"fix": "dedupe", "key": ["c"]},
                {"fix": "drop_missing", "column": "c"},
                {"fix": "drop_column", "column": "c"},
                {"fix": "range", "column": "c", "min": 0, "max": 1000},
                {"fix": "flag", "column": "c", "value": "Yes"},
                {"fix": "make_date", "columns": ["year", "month", "day"], "name": "d"}],
      "derive": [{"name": "n", "op": "add | subtract | multiply | ratio",
                  "columns": ["a", "b"]}],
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
from datetime import date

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
FIXES = (
    "missing_code",
    "zero_is_missing",
    "dedupe",
    "drop_missing",
    "drop_column",
    "range",
    "flag",
    "make_date",
)
OPS = ("add", "subtract", "multiply", "ratio")
MONTH_NAMES = {
    date(2000, i, 1).strftime("%B").lower(): i for i in range(1, 13)
}  # january -> 1, read in English whatever the locale
GRAINS = ("month", "quarter", "week", "day", "year")
MAX_PANELS = 8


# ---------------------------------------------------------------- validation


def normalize_roles(roles: dict) -> dict[str, str]:
    """Accept both column-to-role and role-to-columns formats, return column-to-role.

    The compact format maps a role name to a list of columns that share it, which
    saves tokens on wide tables:
        {"measure_sum": ["revenue", "units"], "group": ["region"], "time": "date"}
    The standard format maps each column to its role:
        {"revenue": "measure_sum", "units": "measure_sum", "region": "group", "date": "time"}
    """
    if not isinstance(roles, dict) or not roles:
        return {}
    # Detect compact format: any list value is a sure sign; otherwise, more keys being
    # known roles than values means role-to-columns rather than column-to-role.
    has_list_value = any(isinstance(v, list) for v in roles.values())
    role_keys = set(roles) & set(ROLES)
    role_values = {v for v in roles.values() if isinstance(v, str)} & set(ROLES)
    if has_list_value or len(role_keys) > len(role_values):
        # Compact format: every key is a role, every value is a column or list of columns
        out: dict[str, str] = {}
        for role, columns in roles.items():
            if isinstance(columns, str):
                out[columns] = role
            elif isinstance(columns, list):
                for c in columns:
                    if isinstance(c, str):
                        out[c] = role
        return out
    # Standard format: column -> role
    return {c: r for c, r in roles.items() if isinstance(r, str)}


def _dropped_columns(plan: dict) -> set[str]:
    """Column names that the plan's clean steps will drop."""
    dropped: set[str] = set()
    for f in plan.get("clean") or []:
        if (
            isinstance(f, dict)
            and f.get("fix") == "drop_column"
            and isinstance(f.get("column"), str)
        ):
            dropped.add(f["column"])
    return dropped


def validate(plan: dict, df: pl.DataFrame) -> list[str]:
    """Plain problems with a plan, in words a model can act on.

    df is the table after the engine's automatic cleaning. The plan's own cleaning and
    derived columns are applied first, so roles and panels are checked against the table
    the plan really produces.
    """
    errs: list[str] = []
    if not isinstance(plan, dict):
        return ["The plan must be one JSON object."]
    shapes = {
        "clean": '{"fix": "dedupe"}',
        "derive": '{"name": "margin", "op": "ratio", "columns": ["profit", "sales"]}',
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
    for i, f in enumerate(plan.get("clean") or []):
        if f.get("fix") is None and set(f) & set(FIXES):
            errs.append(
                f"clean step {i + 1} must name its fix under the key fix, "
                'such as {"fix": "missing_code", "column": "c", "value": -999}.'
            )
    # Normalize roles from compact format before prepare runs, so _layout sees them
    raw_roles = plan.get("roles") or {}
    if isinstance(raw_roles, dict):
        normalized = normalize_roles(raw_roles)
        if normalized != raw_roles:
            plan["roles"] = normalized
    df, _, prep_errs = prepare(df, plan)
    errs += prep_errs
    cols = set(df.columns)
    dropped = _dropped_columns(plan)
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
        elif c not in cols and c not in dropped:
            errs.append(f"roles names {c}, which is not a column.")
        elif isinstance(r, str) and r not in ROLES:
            errs.append(
                f"{c} has role {r}, which does not exist. The valid roles are {', '.join(ROLES)}."
            )
    # Columns that were dropped do not need a role
    missing = [c for c in df.columns if c not in roles and c not in dropped]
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
        measure_ok(p.get("measure"), where, allow_none=kind in ("trend", "top", "season"))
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


NEW_PREFIX = "new_"  # columns a plan creates, so a grammar can tell them from table columns
NEW_NAME = {"type": "string", "pattern": f"^{NEW_PREFIX}[a-z0-9_]{{1,30}}$"}


def _could_be_measure(s: pl.Series) -> bool:
    """Numeric already, or a yes or no column that a flag step can turn into 1 and 0."""
    if s.dtype.is_numeric():
        return True
    return s.dtype in (pl.String, pl.Boolean) and 1 <= s.drop_nulls().n_unique() <= 3


def plan_schema(df: pl.DataFrame) -> dict:
    """A JSON Schema that only admits plans naming this table's real columns.

    df is the table after the engine's automatic cleaning, the same table validate reads.
    Every column reference is an enum of real column names, and roles must give a role to
    every column. Columns a plan creates (derived measures and built dates) must start with
    new_, so references can admit them without admitting invented table columns. The schema
    keeps to keywords that grammar backends enforce (enum, const, anyOf, required, pattern,
    item counts), and the validator still runs afterwards, because numeric checks such as
    whether a measure is numeric after cleaning cannot be written as a grammar.
    """
    cols = list(df.columns)
    measures = [c for c in cols if _could_be_measure(df[c])]
    numeric = [c for c in cols if df[c].dtype.is_numeric()]

    def ref(names: list[str], new: bool = False, null: bool = False) -> dict:
        opts: list[dict] = [{"enum": names}] if names else []
        if new:
            opts.append(NEW_NAME)
        if null:
            opts.append({"type": "null"})
        return opts[0] if len(opts) == 1 else {"anyOf": opts}

    any_col = {"enum": cols}
    measure = ref(measures, new=True)

    def obj(props: dict, required: list[str]) -> dict:
        return {
            "type": "object",
            "properties": props,
            "required": required,
            "additionalProperties": False,
        }

    def fix(name: str, props: dict | None = None, required: tuple = ()) -> dict:
        return obj({"fix": {"const": name}, **(props or {})}, ["fix", *required])

    num_col = {"enum": numeric} if numeric else any_col
    cleans = [
        fix("missing_code", {"column": num_col, "value": {"type": "number"}}, ("column", "value")),
        fix("zero_is_missing", {"column": num_col}, ("column",)),
        fix(
            "dedupe",
            {"key": {"type": "array", "items": any_col, "minItems": 1, "maxItems": 4}},
        ),
        fix("drop_missing", {"column": any_col}, ("column",)),
        fix("drop_column", {"column": any_col}, ("column",)),
        fix(
            "range",
            {"column": num_col, "min": {"type": "number"}, "max": {"type": "number"}},
            ("column",),
        ),
        fix(
            "flag",
            {"column": any_col, "value": {"type": ["string", "number", "boolean"]}},
            ("column", "value"),
        ),
        fix(
            "make_date",
            {
                "columns": {"type": "array", "items": any_col, "minItems": 2, "maxItems": 3},
                "name": NEW_NAME,
            },
            ("columns", "name"),
        ),
    ]
    derive = obj(
        {
            "name": NEW_NAME,
            "op": {"enum": list(OPS)},
            "columns": {
                "type": "array",
                "items": ref(measures, new=True),
                "minItems": 2,
                "maxItems": 2,
            },
        },
        ["name", "op", "columns"],
    )
    role = {"enum": list(ROLES)}
    roles = {
        "type": "object",
        "properties": {c: role for c in cols},
        "required": cols,
        # Derived measures and built dates need a role too, under their new_ names.
        "additionalProperties": role,
    }
    group = any_col

    def panel(kind: str, props: dict, required: list[str]) -> dict:
        return obj({"type": {"const": kind}, **props}, ["type", *required])

    count_or_measure = ref(measures, new=True, null=True)
    panels = [
        panel(
            "trend",
            {"measure": count_or_measure, "grain": {"enum": ["year", "month"]}},
            ["measure", "grain"],
        ),
        panel("season", {"measure": count_or_measure}, ["measure"]),
        panel("top", {"group": group, "measure": count_or_measure}, ["group", "measure"]),
        panel("compare", {"group": group, "measure": measure}, ["group", "measure"]),
        panel("series", {"group": group, "measure": measure}, ["group", "measure"]),
        panel("distribution", {"measure": measure}, ["measure"]),
    ]
    forecast = obj(
        {
            "measure": count_or_measure,
            "agg": {"enum": ["sum", "mean", "count"]},
            "grain": {"enum": list(GRAINS)},
            "horizon": {"enum": list(range(1, 13))},
        },
        ["measure", "agg", "grain", "horizon"],
    )
    predict = obj({"target": ref(cols, new=True)}, ["target"])

    def arr(item: dict, most: int, least: int = 0) -> dict:
        return {"type": "array", "items": item, "minItems": least, "maxItems": most}

    return obj(
        {
            "clean": arr({"anyOf": cleans}, 12),
            "derive": arr(derive, 4),
            "roles": roles,
            "headline": arr(measure, 3),
            "panels": arr({"anyOf": panels}, MAX_PANELS, 1),
            "forecast": arr(forecast, 2),
            "predict": arr(predict, 1),
        },
        ["clean", "derive", "roles", "headline", "panels", "forecast", "predict"],
    )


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


def _month_number(s: pl.Series) -> pl.Series:
    if s.dtype.is_numeric():
        return s.cast(pl.Int32)
    names = {**MONTH_NAMES, **{k[:3]: v for k, v in MONTH_NAMES.items()}}
    return pl.Series(
        s.name,
        [names.get(str(v).strip().lower()) if v is not None else None for v in s],
        dtype=pl.Int32,
    )


def _step(df: pl.DataFrame, i: int, f: dict) -> tuple[pl.DataFrame, str | None, str | None]:
    """One cleaning step on an already cleaned table: the table, a note and an error."""
    fix, c = f.get("fix"), f.get("column")
    where = f"clean step {i + 1} ({fix})"
    if fix not in FIXES:
        return df, None, f"clean step {i + 1} has fix {fix}. Use one of {', '.join(FIXES)}."
    if fix == "dedupe":
        key = f.get("key")
        if key is not None:
            if not isinstance(key, list) or not key or any(k not in df.columns for k in key):
                return df, None, f"{where} needs key to be a list of columns."
            out = df.unique(subset=key, keep="first", maintain_order=True)
            return (
                out,
                f"kept one row per {', '.join(key)}, removing {df.height - out.height}",
                None,
            )
        out = df.unique(maintain_order=True)
        return out, f"removed {df.height - out.height} repeated rows", None
    if fix == "make_date":
        parts, name = f.get("columns"), f.get("name")
        if not isinstance(parts, list) or len(parts) not in (2, 3):
            return df, None, f"{where} needs columns as [year, month] or [year, month, day]."
        if any(x not in df.columns for x in parts):
            return df, None, f"{where} names a column that does not exist."
        if not isinstance(name, str) or not name or name in df.columns:
            return df, None, f"{where} needs a new column name under name."
        y = df[parts[0]].cast(pl.Int32, strict=False)
        mo = _month_number(df[parts[1]])
        d = df[parts[2]].cast(pl.Int32, strict=False) if len(parts) == 3 else pl.lit(1)
        out = df.with_columns(
            pl.date(y, mo, d if len(parts) == 2 else pl.Series(d.name, d)).alias(name)
        )
        if out[name].null_count() > 0.5 * out.height:
            return df, None, f"{where} could not read most of those values as a date."
        return out, f"built the date {name} from {', '.join(parts)}", None
    if c not in df.columns:
        return df, None, f"{where} uses {c}, which is not a column."
    if fix == "drop_column":
        return df.drop(c), f"dropped the column {c}", None
    if fix == "drop_missing":
        out = df.filter(pl.col(c).is_not_null())
        return out, f"dropped {df.height - out.height} rows with no {c}", None
    if fix == "flag":
        v = f.get("value")
        if v is None:
            return df, None, f'{where} needs the value that means yes, such as "Yes".'
        out = df.with_columns(
            pl.when(pl.col(c).is_null())
            .then(None)
            .otherwise((pl.col(c).cast(pl.String) == str(v)).cast(pl.Int8))
            .alias(c)
        )
        return out, f"turned {c} into 1 where it was {v} and 0 otherwise", None
    if not df[c].dtype.is_numeric():
        return df, None, f"{where} uses {c}, which is not numeric."
    if fix == "range":
        lo, hi = f.get("min"), f.get("max")
        if not any(isinstance(x, (int, float)) for x in (lo, hi)):
            return df, None, f"{where} needs a number under min, max or both."
        bad = pl.lit(False)
        if isinstance(lo, (int, float)):
            bad = bad | (pl.col(c) < lo)
        if isinstance(hi, (int, float)):
            bad = bad | (pl.col(c) > hi)
        hit = int(df.select(bad.fill_null(False).sum()).item())
        out = df.with_columns(pl.when(bad).then(None).otherwise(pl.col(c)).alias(c))
        return out, f"set {hit} values of {c} outside the plausible range to missing", None
    if fix == "missing_code":
        v = f.get("value")
        if not isinstance(v, (int, float)):
            return df, None, f"clean step {i + 1} needs the missing code as a number in value."
        hit = int((df[c] == v).sum())
        out = df.with_columns(pl.when(pl.col(c) == v).then(None).otherwise(pl.col(c)).alias(c))
        return out, f"treated {hit} values of {v} in {c} as missing", None
    hit = int((df[c] == 0).sum())
    out = df.with_columns(pl.when(pl.col(c) == 0).then(None).otherwise(pl.col(c)).alias(c))
    return out, f"treated {hit} zeros in {c} as missing", None


def _derive(df: pl.DataFrame, i: int, f: dict) -> tuple[pl.DataFrame, str | None, str | None]:
    name, op, parts = f.get("name"), f.get("op"), f.get("columns")
    where = f"derive {i + 1}"
    if not isinstance(name, str) or not name or name in df.columns:
        return df, None, f"{where} needs a new column name under name."
    if op not in OPS:
        return df, None, f"{where} has op {op}. Use one of {', '.join(OPS)}."
    if not isinstance(parts, list) or len(parts) != 2:
        return df, None, f"{where} needs exactly two columns under columns."
    for x in parts:
        if x not in df.columns:
            return df, None, f"{where} uses {x}, which is not a column."
        if not df[x].dtype.is_numeric():
            return df, None, f"{where} uses {x}, which is not numeric."
    a, b = (pl.col(x).cast(pl.Float64) for x in parts)
    expr = {
        "add": a + b,
        "subtract": a - b,
        "multiply": a * b,
        "ratio": pl.when(b != 0).then(a / b).otherwise(None),
    }[op]
    return (
        df.with_columns(expr.alias(name)),
        f"derived {name} as {op} of {parts[0]} and {parts[1]}",
        None,
    )


def prepare(df: pl.DataFrame, plan: dict) -> tuple[pl.DataFrame, list[str], list[str]]:
    """The plan's cleaning steps, then its derived columns, on an automatically cleaned table."""
    notes: list[str] = []
    errs: list[str] = []
    for key, fn in (("clean", _step), ("derive", _derive)):
        items = plan.get(key) or []
        if not isinstance(items, list):
            continue
        for i, f in enumerate(items):
            if not isinstance(f, dict):
                continue
            df, note, err = fn(df, i, f)
            if note:
                notes.append(note)
            if err:
                errs.append(err)
    return df, notes, errs


def apply_cleaning(raw: pl.DataFrame, steps: list[dict]) -> tuple[pl.DataFrame, list[str]]:
    df, report = clean(raw, drop_duplicates=False)
    notes = [line.lstrip("- ") for line in report.to_text().splitlines() if line.strip()]
    df, more, _ = prepare(df, {"clean": steps})
    return df, notes + more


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


def execute(plan: dict, raw: pl.DataFrame, cleaned: pl.DataFrame | None = None) -> dict:
    """Clean, lay out and compute everything a valid plan asks for.

    cleaned, when given, is raw after the engine's automatic cleaning, which saves cleaning
    a large table twice.
    """
    if cleaned is None:
        cleaned, report = clean(raw, drop_duplicates=False)
        auto = [ln.lstrip("- ") for ln in report.to_text().splitlines() if ln.strip()]
    else:
        auto = []
    df, more, _ = prepare(cleaned, plan)
    clean_notes = auto + more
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
            return
        ids = {b["id"] for b in built}
        if x["id"] in ids:  # the same chart for another measure, such as two top lists
            n = 2
            while f"{x['id']}-{n}" in ids:
                n += 1
            x = {**x, "id": f"{x['id']}-{n}"}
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
        try:
            fc = run_forecast(df, p.time, m, agg, f.get("grain", "month"), int(f.get("horizon", 3)))
        except Exception as e:  # noqa: BLE001 - one failed forecast is reported, not fatal
            failed.append(f"forecast of {m or 'rows'} failed because {e}")
            continue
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
