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
from .plan import FIXES, PANELS, execute, parse, rule_plan, validate
from .profile import build_card
from .selfplay import learnable

ANALYST_SEED = 7_000_000  # development tables for self-play, far from every bench seed
BENCH_SEED = 20261212  # the analyst bench, never used to choose a setting

SYSTEM = f"""You are Savant, a careful data analyst. You are handed a raw table and you decide
how to clean it, what each column is, which numbers matter, which charts to show, what to
forecast and what to predict. A statistics engine computes every number from your plan.

You may reply with <Code>python</Code> to look at the data first. A pandas DataFrame named df
is loaded, with pandas as pd and numpy as np, and each step starts fresh. Call
emit("name", value) for anything you want to see. Keep each step short.

When you are ready, reply with <Plan>one JSON object</Plan> and nothing after it.
- clean: fixes the engine cannot guess, each one of {", ".join(FIXES)}.
  missing_code needs column and value, zero_is_missing needs column, dedupe removes repeated rows.
- roles: every column, each one of {", ".join(ROLES)}.
  measure_sum adds up across rows, such as revenue or counts. measure_level is averaged, such
  as a price, a rating or a temperature. group has a handful of values to compare, entity is
  a repeated name or key such as a store or a customer, id is unique per row.
- headline: one to three measures, the one that matters most first.
- panels: up to eight, each with type one of {", ".join(PANELS)}, and measure or group.
  trend and season need a time column. top and compare and series need a group.
  A trend or top with measure null counts rows.
- forecast: measures worth projecting, with agg sum, mean or count, grain month and horizon.
- predict: one column worth predicting from the others, as target.

Never type a number except a missing code in clean. Column names may be meaningless, such as
col_3, so judge each column by its values."""


@dataclass
class AnalystRun:
    plan: dict | None = None
    result: dict | None = None
    errors: list[str] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)
    rounds: int = 0
    transcript: list[dict[str, str]] = field(default_factory=list)


def facts(raw: pl.DataFrame) -> str:
    """Plain facts about the raw values that an analyst would check before planning."""
    lines = []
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


def opening(raw: pl.DataFrame) -> list[dict[str, str]]:
    df, _ = clean(raw, drop_duplicates=False)
    card = build_card(df)
    user = (
        f"Data card\n{card.to_text()}\n\nRaw value checks\n{facts(raw)}\n\nWrite "
        "the plan for this table."
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def plan_run(
    raw: pl.DataFrame,
    client: Client,
    max_rounds: int = 6,
    keep_messages: int = 6,
    step_timeout: int = 30,
    fixes_allowed: int = 2,
) -> AnalystRun:
    run = AnalystRun()
    messages = opening(raw)
    df, _ = clean(raw, drop_duplicates=False)
    corrections = 0
    with tempfile.TemporaryDirectory(prefix="savant-analyst-") as tmp:
        data_path = Path(tmp) / "data.parquet"
        df.write_parquet(data_path)
        for round_no in range(1, max_rounds + 1):
            run.rounds = round_no
            if round_no == max_rounds:
                messages.append(
                    {"role": "user", "content": "This is the last step. Reply with <Plan>."}
                )
            reply = client.complete(window(messages, keep_messages))
            messages.append({"role": "assistant", "content": reply})
            actions = [(m.group(1), m.group(2).strip()) for m in ACTION.finditer(reply)]
            code = next((v for k, v in reversed(actions) if k == "Code"), None)
            has_plan = "<Plan>" in reply or ("{" in reply and code is None)
            if code is not None and not has_plan:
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
            errs = [problem] if plan is None else validate(plan, raw)
            if errs and corrections < fixes_allowed and round_no < max_rounds:
                corrections += 1
                listed = "\n".join(f"- {e}" for e in errs[:8])
                messages.append(
                    {
                        "role": "user",
                        "content": f"The plan has problems.\n{listed}\nSend the corrected <Plan>.",
                    }
                )
                continue
            run.plan, run.errors = plan, errs
            if plan is not None and not errs:
                run.result = execute(plan, raw)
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
) -> list[dict]:
    """Every table samples times, each run graded and marked for keeping."""

    def one(job: tuple[int, int]) -> dict:
        i, s = job
        task = tasks[i]
        t0 = time.time()
        try:
            run, error = plan_run(task.table, client_factory()), ""
        except Exception as e:  # a server timeout loses one sample, never the batch
            run, error = AnalystRun(), repr(e)[:300]
        record = {
            "task": task.id,
            "shape": task.shape,
            "renamed": task.id.endswith("-r"),
            "sample": s,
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
