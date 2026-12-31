"""Analyst mode: the model reads a raw table and writes the plan, and the engine does the rest.

The model sees the engine's data card and a few plain facts about the raw values, such as
repeated rows and values that occur suspiciously often. It may run short code to look
closer, then replies with one JSON plan. The engine validates the plan, sends back plain
errors at most twice, and executes it. The model never types a number.

Self-play uses the same loop. Each development table has known truth, every run is graded
on the five analyst skills, and only runs that grade well are kept for training, in the
model's own words, as in ReST-EM.
"""

from __future__ import annotations

import json
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from . import sandbox
from .agent import ACTION, Step, execute_message, window
from .agrade import grade
from .atasks import ROLES, AnalystTask, make_analyst_task
from .clean import clean
from .llm import Client
from .plan import (
    FIXES,
    MONTH_NAMES,
    NEW_PREFIX,
    OPS,
    PANELS,
    execute,
    parse,
    plan_schema,
    rule_plan,
    validate,
)
from .profile import build_card
from .selfplay import learnable

ANALYST_SEED = 7_000_000  # development tables for self-play, far from every bench seed
BENCH_SEED = 20261212  # the analyst bench, never used to choose a setting

EXAMPLE = {
    "clean": [{"fix": "missing_code", "column": "price", "value": -999}, {"fix": "dedupe"}],
    "roles": {
        "sale_id": "id",
        "sold_on": "time",
        "shop": "group",
        "customer": "entity",
        "units": "measure_sum",
        "price": "measure_level",
        "amount": "measure_sum",
    },
    "headline": ["amount", "units"],
    "panels": [
        {"type": "trend", "measure": "amount", "grain": "year"},
        {"type": "trend", "measure": "amount", "grain": "month"},
        {"type": "season", "measure": "amount"},
        {"type": "top", "group": "shop", "measure": "amount"},
        {"type": "compare", "group": "shop", "measure": "price"},
        {"type": "distribution", "measure": "amount"},
    ],
    "forecast": [{"measure": "amount", "agg": "sum", "grain": "month", "horizon": 3}],
    "predict": [{"target": "amount"}],
}

SYSTEM = f"""You are Savant, a careful data analyst. You are handed a raw table and you decide
how to clean it, what each column is, which numbers matter, which charts to show, what to
forecast and what to predict. A statistics engine computes every number from your plan, so
you never write a number yourself.

The table is already loaded as a pandas DataFrame named df. Do not read any file. To look at
the data, reply with Python code inside Code tags, for example
<Code>emit("top prices", df["price"].value_counts().head(5).to_dict())</Code>
pandas is pd and numpy is np, each step starts fresh, and emit("name", value) shows a value.

When you are ready, reply with <Plan>, one JSON object, then </Plan>, and nothing after it.
Here is a complete plan for a small sales table with the columns sale_id, sold_on, shop,
customer, units, price and amount.
<Plan>{json.dumps(EXAMPLE)}</Plan>

The parts of a plan.
- clean is a list of objects, each with fix from {", ".join(FIXES)}. Only list damage
  you can see in the raw value checks or your own code.
  missing_code: column, value (e.g. -999). zero_is_missing: column.
  dedupe: removes repeated rows; with key (list of columns), keeps one row per key.
  drop_missing: column, drops rows where it is empty. drop_column: column, for a constant.
  range: column, min and/or max, treats impossible values as missing.
  flag: column, value, turns yes/no into 1/0 so the average is a rate.
  make_date: columns (year, month, day in order), name (new time column).
- derive is an optional list of new measures, each with name, op and columns. op is one of
  {", ".join(OPS)} and columns holds two numeric columns, such as a margin from profit and
  sales, or nights from weekday and weekend nights. Give each derived column a role too.
- roles maps every column to its role, one of {", ".join(ROLES)}.
  Standard format: {{"col": "role"}}. On wide tables you may use the compact format instead,
  mapping each role to its columns: {{"measure_sum": ["revenue", "units"], "group": "region"}}.
  Columns that a drop_column step removes do not need a role.
  measure_sum adds up across rows (revenue, counts). measure_level averages (price, rating,
  temperature). group has a handful of values to compare. entity is a repeated name or key.
  id is different on every row.
- headline lists one to three measure column names, the one that matters most first. It holds
  column names only, never sentences or numbers.
- panels is a list of up to eight objects. type is one of {", ".join(PANELS)}. trend takes a
  measure and a grain of year or month, and a measure of null counts rows. season takes a
  measure. top takes a group and a measure. compare takes a group and a measure. series takes
  a group and a measure. distribution takes a measure. trend, season and series need a time
  column.
- forecast is a list of objects with measure, agg of sum, mean or count, grain and horizon.
- predict is a list with one object holding target, a column worth predicting.

Column names may be meaningless, such as col_3, so judge each column by its values."""


_LOOP_PART = SYSTEM[
    SYSTEM.index("The table is already loaded") : SYSTEM.index("The parts of a plan.")
]
# The same instructions for a single JSON reply, used with and without a grammar so the two
# differ only in the grammar. There is no code step, because a schema-constrained reply can
# hold nothing but the plan, and every column a plan creates starts with new_.
SYSTEM_JSON = (
    SYSTEM.replace(
        _LOOP_PART,
        "Reply with the plan as one JSON object and nothing else, no tags and no code. Here is a "
        "complete plan for a small sales table with the columns sale_id, sold_on, shop, customer, "
        f"units, price and amount.\n{json.dumps(EXAMPLE)}\n\n",
    )
    .replace(
        "Give each derived column a role too.",
        f"Give each derived column a role too. The name of every new column, here and in "
        f"make_date, starts with {NEW_PREFIX}, such as {NEW_PREFIX}margin.",
    )
    .replace(
        "you can see in the raw value checks or your own code",
        "you can see in the raw value checks",
    )
)
MODES = ("loop", "json", "schema")


@dataclass
class AnalystRun:
    plan: dict | None = None
    result: dict | None = None
    errors: list[str] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)
    rounds: int = 0
    transcript: list[dict[str, str]] = field(default_factory=list)


def tidy_code(code: str) -> str:
    """Code as the model meant it, without markdown fences or a stray language label."""
    lines = [x for x in code.strip().splitlines() if not x.strip().startswith("```")]
    while lines and lines[0].strip().lower() in ("python", "py", "python3"):
        lines = lines[1:]
    return "\n".join(lines).strip() or "emit('note', 'empty step')"


def facts(raw: pl.DataFrame) -> str:
    """Plain facts about the raw values that an analyst would check before planning."""
    if all(dt == pl.String for dt in raw.dtypes):
        raw, _ = clean(raw, drop_duplicates=False)
    lines = []
    blank = raw.select((pl.sum_horizontal(pl.all().is_null()) >= 0.6 * raw.width).sum()).item()
    if blank:
        lines.append(f"{blank} rows are empty in most columns")
    for c in raw.columns:
        s = raw[c]
        n = s.n_unique()
        if n == 1 and raw.height > 1:
            lines.append(f"{c}: the same value on every row")
            continue
        if s.dtype == pl.String and n <= 3:
            vals = sorted(str(v) for v in s.drop_nulls().unique().to_list())
            if {v.lower() for v in vals} <= {"yes", "no", "y", "n", "true", "false"}:
                lines.append(f"{c}: only the values {' and '.join(vals)}")
        if s.dtype == pl.String and n <= 12:
            low = {str(v).lower() for v in s.drop_nulls().unique().to_list()}
            if low and low <= set(MONTH_NAMES):
                lines.append(f"{c}: month names")
    shares: dict[str, list[str]] = {}
    for c in raw.columns:
        miss = raw[c].null_count() / max(1, raw.height)
        if miss > 0.005:
            shares.setdefault(f"{miss:.1%}", []).append(c)
    for share, cols in shares.items():
        if len(cols) >= 4:
            lines.append(f"{len(cols)} columns, such as {cols[0]}, are empty on {share} of rows")
        else:
            lines += [f"{c}: empty on {share} of rows" for c in cols]
    dupes = raw.height - raw.unique().height
    if dupes:
        lines.append(f"{dupes} rows repeat another row exactly")
    for c in raw.columns:
        s = raw[c]
        if not s.dtype.is_numeric() or s.null_count() == s.len():
            continue
        vc = s.drop_nulls().value_counts(sort=True)
        top_v, top_n = vc.row(0)
        share = top_n / max(1, s.len())
        if share > 0.02 and vc.height > 20:
            lines.append(f"{c}: the value {top_v} appears in {share:.1%} of rows")
        zeros = float((s == 0).mean())
        if 0.01 < zeros < 0.5:
            lines.append(f"{c}: {zeros:.1%} of rows are zero")
    return "\n".join(lines) or "nothing unusual in the raw values"


def opening(raw: pl.DataFrame, mode: str = "loop") -> list[dict[str, str]]:
    df, _ = clean(raw, drop_duplicates=False)
    card = build_card(df)
    user = (
        f"Data card\n{card.to_text()}\n\nRaw value checks\n{facts(raw)}\n\nWrite "
        "the plan for this table."
    )
    system = SYSTEM if mode == "loop" else SYSTEM_JSON
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def plan_run(
    raw: pl.DataFrame,
    client: Client,
    max_rounds: int = 6,
    keep_messages: int = 6,
    step_timeout: int = 30,
    fixes_allowed: int = 2,
    mode: str = "loop",
) -> AnalystRun:
    """One plan for a raw table.

    mode loop lets the model run code before it replies with a tagged plan. Modes json and
    schema ask for the plan alone as one JSON object, and schema also constrains decoding to
    plan_schema of the table, so every reply parses and names only real columns.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}, not {mode}")
    run = AnalystRun()
    messages = opening(raw, mode)
    df, _ = clean(raw, drop_duplicates=False)
    schema = plan_schema(df) if mode == "schema" else None
    corrections = 0
    with tempfile.TemporaryDirectory(prefix="savant-analyst-") as tmp:
        data_path = Path(tmp) / "data.parquet"
        df.write_parquet(data_path)
        for round_no in range(1, max_rounds + 1):
            run.rounds = round_no
            if round_no == max_rounds and mode == "loop":
                messages.append(
                    {"role": "user", "content": "This is the last step. Reply with <Plan>."}
                )
            if schema is None:
                reply = client.complete(window(messages, keep_messages))
            else:
                reply = client.complete(window(messages, keep_messages), schema=schema)
            messages.append({"role": "assistant", "content": reply})
            actions = [(m.group(1), m.group(2).strip()) for m in ACTION.finditer(reply)]
            code = next((v for k, v in reversed(actions) if k == "Code"), None)
            if mode != "loop":
                code = None
            has_plan = "<Plan>" in reply or ("{" in reply and code is None)
            if code is not None and not has_plan:
                code = tidy_code(code)
                step_id = f"r{len(run.steps) + 1}"
                ex = sandbox.run(code, data_path, timeout=step_timeout)
                tail = ex.stderr.strip().splitlines()
                error = "timed out" if ex.timed_out else (tail[-1] if tail else "")
                run.steps.append(Step(step_id, code, ex.ok, ex.results, "" if ex.ok else error))
                messages.append(execute_message(step_id, ex, error))
                continue
            body = (
                reply.split("<Plan>", 1)[1].split("</Plan>", 1)[0] if "<Plan>" in reply else reply
            )
            plan, problem = parse(body)
            errs = [problem] if plan is None else validate(plan, df)
            if errs and corrections < fixes_allowed and round_no < max_rounds:
                corrections += 1
                listed = "\n".join(f"- {e}" for e in errs[:8])
                again = "<Plan>" if mode == "loop" else "plan as one JSON object"
                messages.append(
                    {
                        "role": "user",
                        "content": f"The plan has problems.\n{listed}\nSend the corrected {again}.",
                    }
                )
                continue
            run.plan, run.errors = plan, errs
            if plan is not None and not errs:
                run.result = execute(plan, raw, cleaned=df)
            break
    run.transcript = messages
    return run


def judge(
    run: AnalystRun, task: AnalystTask, keep_at: float = 0.75, keep_messages: int = 6
) -> dict:
    g = grade(run.plan if not run.errors else None, task, run.result)
    uncut = len(run.transcript) <= keep_messages + 3
    keep = bool(g["valid"] and g["overall"] >= keep_at and g["roles"] >= 0.8 and uncut)
    return {k: v for k, v in g.items() if k != "forecast_detail"} | {"uncut": uncut, "keep": keep}


def dev_tasks(n: int, seed: int = ANALYST_SEED, rename_share: float = 0.5) -> list[AnalystTask]:
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        rows = int(rng.integers(800, 3000))
        rename = bool(rng.random() < rename_share)
        out.append(
            make_analyst_task(
                f"dev-{seed + i}{'-r' if rename else ''}", seed + i, rows, None, rename
            )
        )
    return out


def collect(
    tasks: list[AnalystTask],
    client_factory: Callable[[], Client],
    samples: int = 4,
    workers: int = 16,
    keep_at: float = 0.75,
    on_record: Callable[[dict], None] | None = None,
    mode: str = "loop",
) -> list[dict]:
    """Every table samples times, each run graded and marked for keeping."""

    def one(job: tuple[int, int]) -> dict:
        i, s = job
        task = tasks[i]
        t0 = time.time()
        try:
            run, error = plan_run(task.table, client_factory(), mode=mode), ""
        except Exception as e:  # a server timeout loses one sample, never the batch
            run, error = AnalystRun(), repr(e)[:300]
        record = {
            "task": task.id,
            "shape": task.shape,
            "renamed": task.id.endswith("-r"),
            "sample": s,
            "mode": mode,
            "rounds": run.rounds,
            "steps": len(run.steps),
            "failed": sum(not st.ok for st in run.steps),
            "plan": json.dumps(run.plan) if run.plan else None,
            "errors": run.errors,
            "seconds": round(time.time() - t0, 1),
            "error": error,
            **judge(run, task, keep_at),
            "messages": run.transcript,
            "learn": learnable(run.transcript),
        }
        if on_record:
            on_record(record)
        return record

    jobs = [(i, s) for i in range(len(tasks)) for s in range(samples)]
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(one, jobs))


def select(records: list[dict], per_table: int = 2) -> list[dict]:
    """The best kept runs per table, highest grade and fewest turns first."""
    by_task: dict[str, list[dict]] = {}
    for r in records:
        if r["keep"]:
            by_task.setdefault(r["task"], []).append(r)
    chosen = []
    for task in sorted(by_task):
        seen: set[str] = set()
        for r in sorted(by_task[task], key=lambda r: (-r["overall"], r["rounds"])):
            if r["plan"] in seen:
                continue
            seen.add(r["plan"])
            chosen.append(r)
            if len(seen) == per_table:
                break
    return chosen


class RulePlanner:
    """A client that answers with the rule-based plan, for tests and as the baseline."""

    def __init__(self, raw: pl.DataFrame):
        self.raw = raw

    def complete(self, messages: list[dict[str, str]]) -> str:
        return f"<Plan>{json.dumps(rule_plan(self.raw))}</Plan>"
