"""Grade the built-in rules on the generated analyst bench, with clustered intervals.

    python scripts/generated_bench.py [--tasks 60] [--seed 20261212]
                                      [--out results/analyst-baseline.json]

The bench at seed 20261212 is the development bench every analyst evaluation has read. The
frozen test seed in docs/PLAN.md must not be passed here until a decision is ready to confirm.
Each generated task has its own table, so every task is its own cluster and the interval is
the usual one. The named minus renamed gap compares two different sets of tables, so it is a
difference of means with a Welch interval.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from savant.agrade import SKILLS, grade, summarize  # noqa: E402
from savant.analyst import BENCH_SEED  # noqa: E402
from savant.atasks import make_analyst_suite  # noqa: E402
from savant.plan import execute, rule_plan, validate  # noqa: E402

FROZEN_TEST_SEED = 20261225


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=int, default=60)
    ap.add_argument("--seed", type=int, default=BENCH_SEED)
    ap.add_argument("--out", default="results/analyst-baseline.json")
    a = ap.parse_args()
    if a.seed == FROZEN_TEST_SEED:
        sys.exit("That is the frozen test seed. Log the read in the research log before using it.")
    tasks = make_analyst_suite(a.tasks, a.seed)
    per_task = []
    for t in tasks:
        p = rule_plan(t.table)
        errs = validate(p, t.table)
        g = grade(p, t, None if errs else execute(p, t.table))
        g.pop("forecast_detail", None)
        per_task.append({"id": t.id} | g | {"errors": errs})
    summary = summarize(per_task, tasks)
    report = {"planner": "rules", "bench_seed": a.seed, "summary": summary, "per_task": per_task}
    Path(a.out).write_text(json.dumps(report, indent=1, default=str))
    for s in (*SKILLS, "overall"):
        ci = summary["ci"]["all"][s]
        print(f"{s:9} {ci['mean']:.4f}  95% CI {ci['ci']}  clusters {ci['clusters']}")
    print("rename gap", summary["rename_gap"])


if __name__ == "__main__":
    main()
