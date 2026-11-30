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
        "Seattle weather, 2012 to 2015",
        "https://cdn.jsdelivr.net/npm/vega-datasets@2.8.0/data/seattle-weather.csv",
    ),
    ("Cars, 1970 to 1982", "https://cdn.jsdelivr.net/npm/vega-datasets@2.8.0/data/cars.json"),
    (
        "Palmer penguins",
        "https://cdn.jsdelivr.net/npm/vega-datasets@2.8.0/data/penguins.json",
    ),
]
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
        "public": [{"label": label, "url": url} for label, url in PUBLIC],
        "commit": _git("rev-parse", "--short", "HEAD"),
        "built": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (out / ".nojekyll").write_text("")
    print(f"built {out} with {wheel} and {len(demos)} demo tables")


if __name__ == "__main__":
    build(Path(sys.argv[1] if len(sys.argv) > 1 else "_site"))
