"""Grade the gold plans and the built-in rules on the real-table bench.

    python scripts/real_bench.py [--only superstore hotels] [--out results/real-baseline.json]
    python scripts/real_bench.py --split test --planners gold      # checks the test keys only
    python scripts/real_bench.py --split test --burn "confirm R3"  # a logged test read

The gold plans should score close to 1 on every table, which checks the keys and the grader.
The default split is dev. Grading the gold plans on test only checks the hand-written keys,
so it is allowed. Running any other planner on test is a read that burns the split, and it
needs --burn with the reason, which is stored in the report so the read can be logged.
The rules are the baseline a trained model has to beat. Every mean comes with a 95% interval
clustered by table, and every pair of planners is compared on the same tasks with a sign-flip
test over tables (see src/savant/evalstats.py).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from savant.agrade import SKILLS, grade, summarize  # noqa: E402
from savant.clean import clean  # noqa: E402
from savant.evalstats import compare  # noqa: E402
from savant.plan import execute, rule_plan, validate  # noqa: E402
from savant.realbench import gold_plan, make_real_suite, rename_plan, spec  # noqa: E402


def run(planner: str, task) -> dict:
    t0 = time.time()
    cleaned, _ = clean(task.table, drop_duplicates=False)
    if planner == "gold":
        sp = spec(task.id.removeprefix("real-").removesuffix("-r"))
        rn = {v: k for k, v in task.names.items()} if task.names else {}
        plan = rename_plan(gold_plan(sp), rn) if rn else gold_plan(sp)
    else:
        plan = rule_plan(task.table)
    errs = validate(plan, cleaned)
    result = execute(plan, task.table, cleaned=cleaned) if not errs else None
    g = grade(plan, task, result)
    g.pop("forecast_detail", None)
    return g | {
        "errors": errs,
        "failed": (result or {}).get("failed", []),
        "seconds": round(time.time() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--planners", nargs="*", default=["gold", "rules"])
    ap.add_argument("--out", default="results/real-baseline.json")
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--burn", help="why a planner other than gold may read the test split")
    a = ap.parse_args()
    if a.split != "dev" and set(a.planners) != {"gold"} and not a.burn:
        ap.error("only the gold plans may read the test split without --burn and a reason")
    tasks = make_real_suite(only=a.only, split=a.split)
    report = {"split": a.split, "burn": a.burn, "tables": [t.id for t in tasks]}
    by_planner = {}
    for planner in a.planners:
        grades = []
        for t in tasks:
            g = run(planner, t)
            grades.append(g)
            cells = " ".join(f"{s[:4]}={g[s]:.2f}" for s in (*SKILLS, "overall"))
            print(f"{planner:5} {t.id:22} {cells} {g['seconds']}s", flush=True)
            for e in g["errors"] + g["failed"]:
                print("      ", e[:160])
        by_planner[planner] = grades
        report[planner] = {
            "summary": summarize(grades, tasks),
            "per_table": dict(zip([t.id for t in tasks], grades, strict=True)),
        }
    # Every pair of planners, paired on the same tasks and clustered by table.
    ids = [t.id for t in tasks]
    report["compare"] = {
        f"{x}_minus_{y}": compare(by_planner[x], by_planner[y], ids, SKILLS)
        for i, x in enumerate(a.planners)
        for y in a.planners[i + 1 :]
    }
    Path(a.out).write_text(json.dumps(report, indent=1, default=str))
    for planner in a.planners:
        sm = report[planner]["summary"]
        ci = sm["ci"]["all"]["overall"]
        print(planner, "overall", ci["mean"], "95% CI", ci["ci"], "rename gap", sm["rename_gap"])
    for name, c in report["compare"].items():
        o = c["overall"]
        print(name, "overall", o["mean"], "95% CI", o["ci"], "sign-flip p", o["p_sign_flip"])


if __name__ == "__main__":
    main()
