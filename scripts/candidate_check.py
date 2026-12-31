"""Measure the cleaning candidates the engine proposes against the bench keys.

    python scripts/candidate_check.py [--out results/candidates-dev.json]

For each task this counts the required fixes that some candidate covers, and grades three
cleaning plans with the clean skill. accept_all takes every candidate, oracle takes only the
candidates the key allows, which is the best an accept or reject planner can reach, and the
rules are the baseline. The real bench is read on its dev split only, and the generated
bench uses the development seed 20261212, never the frozen seed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from savant.agrade import _opts, _step_key, grade_clean  # noqa: E402
from savant.analyst import BENCH_SEED  # noqa: E402
from savant.atasks import make_analyst_suite  # noqa: E402
from savant.candidates import candidates  # noqa: E402
from savant.evalstats import cluster_of, mean_ci, paired  # noqa: E402
from savant.plan import rule_plan  # noqa: E402
from savant.realbench import make_real_suite  # noqa: E402


def allowed_and_needed(task) -> tuple[set, list[set]]:
    allowed: set = set()
    need: list[set] = []
    for d in task.damage:
        kind = "dedupe" if d["kind"] in ("duplicate_rows", "dedupe") else d["kind"]
        keys = {(kind, None)} if kind == "dedupe" else {(kind, c) for c in _opts(d["column"])}
        allowed |= keys
        if not d.get("optional"):
            need.append(keys)
    return allowed, need


def measure(task) -> dict:
    t0 = time.time()
    cands = candidates(task.table)
    steps = [c.step for c in cands]
    allowed, need = allowed_and_needed(task)
    keys = {_step_key(s) for s in steps}
    oracle = [s for s in steps if _step_key(s) in allowed]
    return {
        "candidates": len(steps),
        "needed": len(need),
        "covered": sum(1 for k in need if k & keys),
        "wrong": sum(1 for s in steps if _step_key(s) not in allowed),
        "accept_all": grade_clean({"clean": steps}, task),
        "oracle": grade_clean({"clean": oracle}, task),
        "rules": grade_clean(rule_plan(task.table), task),
        "steps": [c.step | {"reason": c.reason} for c in cands],
        "seconds": round(time.time() - t0, 2),
    }


def summary(rows: dict) -> dict:
    ids = list(rows)
    cl = [cluster_of(i) for i in ids]
    need = sum(r["needed"] for r in rows.values())
    out = {
        "tasks": len(ids),
        "needed": need,
        "covered": sum(r["covered"] for r in rows.values()),
        "coverage": round(sum(r["covered"] for r in rows.values()) / need, 3) if need else None,
        "mean_candidates": round(sum(r["candidates"] for r in rows.values()) / len(ids), 2),
        "wrong_candidates": sum(r["wrong"] for r in rows.values()),
    }
    for k in ("accept_all", "oracle", "rules"):
        out[k] = mean_ci([rows[i][k] for i in ids], cl)
    for a in ("oracle", "accept_all"):
        out[f"{a}_minus_rules"] = paired(
            [rows[i][a] for i in ids], [rows[i]["rules"] for i in ids], ids
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/candidates-dev.json")
    a = ap.parse_args()
    report = {}
    for name, tasks in (
        ("real_dev", make_real_suite(split="dev")),
        ("generated", make_analyst_suite(60, BENCH_SEED)),
    ):
        rows = {}
        for t in tasks:
            rows[t.id] = measure(t)
            r = rows[t.id]
            print(
                f"{name:9} {t.id:26} cands={r['candidates']} need={r['needed']} "
                f"cov={r['covered']} wrong={r['wrong']} all={r['accept_all']:.2f} "
                f"oracle={r['oracle']:.2f} rules={r['rules']:.2f}",
                flush=True,
            )
        report[name] = {"summary": summary(rows), "per_task": rows}
        print(name, json.dumps(report[name]["summary"], default=str), flush=True)
    Path(a.out).write_text(json.dumps(report, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
