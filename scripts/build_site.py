"""Assemble the static demo site: page, wheel, demo tables and measured results.

Usage: python scripts/build_site.py _site
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from savant.planted import make_hard_suite, make_suite, write_suite  # noqa: E402
from savant.realbench import RAW, SPECS  # noqa: E402

PYODIDE = "314.0.8"
DEMO_SEED = 7  # a development seed, far from the bench seed 20261105
DEMOS = [
    ("plant-000", "Planted table A", "2,000 orders with three planted relationships"),
    ("plant-001", "Planted table B", "2,000 orders with three different planted relationships"),
    ("null-000", "Null table", "2,000 orders where no two columns are related"),
    (
        "hard-null-000",
        "Hard null table",
        "Repeat customers, drifting sensors, heavy tails and no real relationship",
    ),
]
PUBLIC = [
    (
        "Seattle weather",
        "https://cdn.jsdelivr.net/npm/vega-datasets@2.8.0/data/seattle-weather.csv",
        "Daily rain, wind and temperature from 2012 to 2015",
    ),
    (
        "Bird strikes",
        "https://cdn.jsdelivr.net/npm/vega-datasets@2.8.0/data/birdstrikes.csv",
        "9,975 wildlife strikes on US aircraft, with costs, 1990 to 2002",
    ),
    (
        "Movies",
        "https://cdn.jsdelivr.net/npm/vega-datasets@2.8.0/data/movies.json",
        "3,201 films with budgets, box office, ratings and genres",
    ),
    (
        "CO₂ at Mauna Loa",
        "https://cdn.jsdelivr.net/npm/vega-datasets@2.8.0/data/co2-concentration.csv",
        "Monthly carbon dioxide readings since 1958",
    ),
    (
        "Gapminder",
        "https://cdn.jsdelivr.net/npm/vega-datasets@2.8.0/data/gapminder.json",
        "Population, life expectancy and fertility for 63 countries",
    ),
    (
        "Tech stocks",
        "https://cdn.jsdelivr.net/npm/vega-datasets@2.8.0/data/stocks.csv",
        "Monthly prices for Apple, Amazon, Google, IBM and Microsoft",
    ),
    (
        "Cars",
        "https://cdn.jsdelivr.net/npm/vega-datasets@2.8.0/data/cars.json",
        "406 cars from 1970 to 1982, too small to confirm anything",
    ),
    (
        "Palmer penguins",
        "https://cdn.jsdelivr.net/npm/vega-datasets@2.8.0/data/penguins.json",
        "Body measurements of three penguin species in Antarctica",
    ),
]
# Tables from the real-table bench that load quickly in a browser, with the dashboards
# analysts built on them. The larger ones (hotels, CO2, Netflix, Spotify) stay on Kaggle.
REAL = {
    "superstore": (
        "Superstore sales",
        "9,994 order lines behind Tableau's best-known sales dashboard",
    ),
    "telco": ("Telco churn", "7,043 phone customers, who left and what they paid"),
    "hr_attrition": ("HR attrition", "1,470 employees from IBM's attrition study"),
    "bikeshare": ("Capital Bikeshare", "Two years of daily rentals with the weather"),
    "walmart": ("Walmart weekly sales", "45 stores over three years of weekly sales"),
    "fremont": ("Fremont Bridge bikes", "Hourly bike counts on a Seattle bridge"),
    "global_temp": ("Global temperature", "Monthly anomalies from NASA and NOAA since 1850"),
    "sp500": ("S&P 500 since 1871", "Robert Shiller's monthly prices, earnings and dividends"),
}
# Short names for every table on the real-table bench, for the Learn page.
REAL_NAMES = {
    "superstore": "Superstore sales",
    "hotels": "Hotel bookings",
    "telco": "Telco churn",
    "hr_attrition": "HR attrition",
    "netflix": "Netflix titles",
    "spotify": "Spotify songs",
    "chocolate": "Chocolate ratings",
    "fremont": "Fremont Bridge bikes",
    "bikeshare": "Capital Bikeshare",
    "walmart": "Walmart weekly sales",
    "global_temp": "Global temperature",
    "sp500": "S&P 500",
    "owid_co2": "CO₂ by country",
}
PLANTED_COUNT = {"plant-000": 3, "plant-001": 3, "null-000": 0, "hard-null-000": 0}
BENCH_KEYS = [
    "confirmed_named",
    "recall",
    "mean_rounds",
    "failed_step_share",
    "false_per_null_table",
    "false_per_hard_null_table",
    "false_per_planted_table",
    "tables",
]


def _git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def build(out: Path) -> None:
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(ROOT / "site", out)

    wheel_dir = out / "wheel"
    subprocess.run(
        [sys.executable, "-m", "pip", "wheel", "--no-deps", "-q", "-w", str(wheel_dir), str(ROOT)],
        check=True,
    )
    wheel = next(wheel_dir.glob("savant-*.whl")).name

    tasks = make_suite(1, 2, 2000, DEMO_SEED) + make_hard_suite(1, 2000, DEMO_SEED + 50_000)
    write_suite(tasks, out / "demo")
    ids = {t.id for t in tasks}
    demos = [
        {
            "id": i,
            "label": label,
            "about": about,
            "file": f"demo/{i}.csv",
            "truth": f"demo/{i}.truth.json",
            "planted": PLANTED_COUNT.get(i),
        }
        for i, label, about in DEMOS
        if i in ids
    ]

    results = ROOT / "results"
    engine = json.loads((results / "bench-phase1.json").read_text())
    calibration = json.loads((results / "calibration-dev.json").read_text())
    evaluation = json.loads((results / "eval-04.json").read_text())
    models = {
        name: {part: {k: v.get(k) for k in BENCH_KEYS} for part, v in parts.items()}
        for name, parts in evaluation["bench"].items()
    }
    bench = {
        "engine": engine,
        "calibration_default": next(
            (r for r in calibration if r.get("q") == 0.05 and r.get("effect_scale") == 1.0), None
        ),
        "models": models,
        "chosen": evaluation.get("chosen"),
        "sources": {
            "engine": "results/bench-phase1.json",
            "calibration": "results/calibration-dev.json",
            "models": "results/eval-04.json",
        },
    }
    (out / "data").mkdir(exist_ok=True)
    (out / "data" / "bench.json").write_text(json.dumps(bench, indent=1))

    manifest = {
        "pyodide": PYODIDE,
        "wheel": f"wheel/{wheel}",
        "demos": demos,
        "public": [{"label": label, "url": url, "about": about} for label, url, about in PUBLIC],
        "real": [
            {
                "label": REAL[sp.id][0],
                "about": REAL[sp.id][1],
                "url": RAW.format(repo=sp.source.repo, sha=sp.source.sha, path=sp.source.path),
            }
            for sp in SPECS
            if sp.id in REAL
        ],
        "commit": _git("rev-parse", "--short", "HEAD"),
        "built": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (out / "data" / "progress.json").write_text(json.dumps(progress(results), indent=1))
    (out / "data" / "runs.json").write_text(json.dumps(kaggle_runs(), indent=1))
    (out / "data" / "landmarks.json").write_text(json.dumps(LANDMARKS, indent=1))
    (out / ".nojekyll").write_text("")
    print(f"built {out} with {wheel} and {len(demos)} demo tables")


def _pick(d: dict, keys: list[str]) -> dict:
    return {k: d.get(k) for k in keys}


MODEL_KEYS = [
    "tables",
    "recall",
    "confirmed_named",
    "failed_step_share",
    "mean_rounds",
    "false_per_null_table",
    "false_per_hard_null_table",
]


def progress(results: Path) -> dict:
    """Collect the measured numbers that the Learn page charts, straight from results/."""
    load = lambda name: json.loads((results / f"{name}.json").read_text())  # noqa: E731
    b0, b1 = load("baseline-00"), load("baseline-01")
    g2, f1, f2 = load("guided-02"), load("finetune-01"), load("finetune-02")
    e3, e4, e5, e6 = load("eval-03"), load("eval-04"), load("eval-05"), load("eval-06")
    phase1 = load("bench-phase1")

    # Guided mode on held-out bench tables, in the order the runs happened. The table
    # slices differ between runs, so each step names its slice.
    steps = [
        (
            "Nov 9",
            "Untrained, guided",
            "Blind and guided baseline, 10 tables",
            b1["agent"]["guided"],
        ),
        ("Nov 10", "Better prompts", "Guided fixes, 30 tables", g2["agent"]["base guided"]),
        ("Nov 10", "First adapter", "LoRA pilot, 10 tables", f1["agent"]["guided"]),
        (
            "Nov 10",
            "Second adapter",
            "Learned the planted mistakes, 30 tables",
            f2["agent"]["adapter guided"],
        ),
        (
            "Nov 11",
            "Self-play one",
            "Unseen bench, 40 tables",
            e3["bench"]["epoch-1.0"]["unseen"],
        ),
        (
            "Nov 12",
            "Self-play two",
            "Fresh bench, 30 tables",
            e4["bench"][e4["chosen"]]["fresh"],
        ),
        (
            "Dec 9",
            "Pair feedback",
            "Same fresh bench, 30 tables",
            e5["bench"][e5["adapter"]]["fresh"],
        ),
        (
            "Dec 13",
            "Self-play three",
            "Same fresh bench, 30 tables",
            e6["bench"][e6["chosen"]]["fresh"],
        ),
    ]
    journey = [{"date": d, "name": n, "slice": sl, **_pick(m, MODEL_KEYS)} for d, n, sl, m in steps]

    fresh = {
        "base": _pick(e4["bench"]["base"]["fresh"], MODEL_KEYS),
        "round1": _pick(e4["bench"]["round1-epoch-1.0"]["fresh"], MODEL_KEYS),
        "round2": _pick(e4["bench"][e4["chosen"]]["fresh"], MODEL_KEYS),
        "feedback": _pick(e5["bench"][e5["adapter"]]["fresh"], MODEL_KEYS),
    }
    losses = {}
    for name, label in [("train-03", "Round one"), ("train-04", "Round two")]:
        t = load(name)
        losses[label] = {
            "curve": t["loss_curve"],
            "checkpoints": t["checkpoints"],
            "hours": round(t.get("seconds", 0) / 3600, 1),
        }
    selfplay = []
    for name, label in [
        ("selfplay-probe", "Probe"),
        ("selfplay-full", "Round one"),
        ("selfplay-round2", "Round two"),
    ]:
        sp = load(name)
        selfplay.append(
            {
                "label": label,
                "tables": sp["tables"],
                # The probe file has no run count, and the run log records 71 of 96 runs kept.
                "kept_share": round(sp["kept_runs"] / sp.get("runs", 96), 3),
                "failed_step_share": sp["failed_step_share"],
                "fidelity": sp["mean_fidelity_planted"],
                "chosen": sp["chosen"],
            }
        )
    engine = {
        "phase0": {
            "recall": b1["engine"]["recall"],
            "hard_null_any": b1["engine"]["hard_null_files_with_any_false_finding"],
            "null_any": b0["engine"]["null_files_with_any_false_finding"],
        },
        "phase1": {
            "recall": phase1["recall"],
            "hard_null_any": phase1["hard_null_files_with_any_false_finding"],
            "null_any": phase1["null_files_with_any_false_finding"],
        },
        "recall_by_kind": phase1["recall_by_kind"],
        "leaks_flagged": phase1["leaks_flagged"],
        "seconds": phase1["seconds"],
        "null_files": phase1["null_files"],
        "hard_null_files": phase1["hard_null_files"],
    }
    # Pooled over the seen, unseen and fresh bench groups of the newest evaluation.
    groups = [e5["bench"][e5["adapter"]][g] for g in ("seen", "unseen", "fresh")]
    confirmed = sum(g["confirmed_pairs"] for g in groups)
    named = sum(round(g["confirmed_named"] * g["confirmed_pairs"]) for g in groups)
    tables = sum(g["tables"] for g in groups)
    latest = {
        "named": named,
        "confirmed": confirmed,
        "tables": tables,
        # The Phase 2 gate asks for every target on every group, so the page names the gaps.
        "groups": {
            g: _pick(e5["bench"][e5["adapter"]][g], MODEL_KEYS) for g in ("seen", "unseen", "fresh")
        },
    }
    return {
        "analyst": analyst(results),
        "real": real(results),
        "latest": latest,
        "journey": journey,
        "fresh": fresh,
        "losses": losses,
        "selfplay": selfplay,
        "engine": engine,
        "chosen": e4["chosen"],
    }


SKILLS = ["clean", "roles", "dashboard", "forecast", "predict", "overall"]


def _skills(d: dict) -> dict:
    return {k: d.get(k) for k in SKILLS}


def _newest(results: Path, key: str) -> dict | None:
    """The newest analyst evaluation that holds a key, so a new run shows up on its own."""
    for f in sorted(results.glob("analyst-eval-*.json"), reverse=True):
        d = json.loads(f.read_text())
        if key in d:
            return d
    return None


def analyst(results: Path) -> dict:
    """The analyst bench of generated tables, the rules against the untrained model."""
    d = _newest(results, "base")
    out = {"tables": d["tasks"]}
    for who in ("rules", "base"):
        out[who] = {g: _skills(d[who][g]) for g in ("named", "renamed", "all")}
    return out


def real(results: Path) -> dict:
    """The real-table bench, worked answers against the rules, and the model once run."""
    d = json.loads((results / "real-baseline.json").read_text())
    out = {
        "gold": _skills(d["gold"]["summary"]["all"]),
        "rules": {g: _skills(d["rules"]["summary"][g]) for g in ("named", "renamed", "all")},
        "tables": [],
    }
    model = _newest(results, "real_base")
    if model:
        out["base"] = {g: _skills(model["real_base"][g]) for g in ("named", "renamed", "all")}
    per = d["rules"]["per_table"]
    for sp in SPECS:
        if f"real-{sp.id}" not in per or sp.split != "dev":
            continue
        row = {
            "name": REAL_NAMES[sp.id],
            "reference": sp.reference,
            "rules": round(
                (per[f"real-{sp.id}"]["overall"] + per[f"real-{sp.id}-r"]["overall"]) / 2, 3
            ),
            "gold": d["gold"]["per_table"][f"real-{sp.id}"]["overall"],
        }
        if model and "real_per_table" in model:
            pt = model["real_per_table"]
            row["base"] = round(
                (pt[f"real-{sp.id}"]["base"] + pt[f"real-{sp.id}-r"]["base"]) / 2, 3
            )
        out["tables"].append(row)
    return out


# The experiments that changed the course of the project, for the Learn page. Each names the
# problem, the change, the measured result and whether it fixed or broke something.
LANDMARKS = json.loads((ROOT / "docs" / "landmarks.json").read_text())


def kaggle_runs() -> list[dict]:
    """Read the run log in docs/kaggle-runs.md into rows for the timeline."""
    rows = []
    for line in (ROOT / "docs" / "kaggle-runs.md").read_text().splitlines():
        parts = [p.strip() for p in line.strip().strip("|").split("|")]
        if len(parts) == 3 and parts[0][:4].isdigit():
            date, notebook, reason = parts
            low = reason.lower()
            if low.startswith("pending"):
                state = "wait"
            elif low.startswith("completed"):
                state = "ok"
            else:
                state = "bad"
            rows.append({"date": date, "notebook": notebook, "reason": reason, "state": state})
    return rows


if __name__ == "__main__":
    build(Path(sys.argv[1] if len(sys.argv) > 1 else "_site"))
