import json

import numpy as np
import polars as pl

from savant.planted import make_task
from savant.web import run


def _small_linked(n: int = 300, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    return pl.DataFrame({"horsepower": x * 30 + 100, "mpg": -x * 5 + 25 + rng.normal(size=n) * 5})


def test_web_run_returns_insights_charts_and_grades_planted_truth():
    task = make_task("plant-x", 2000, 3, seed=7)
    data = task.table.write_csv().encode()
    out = json.loads(run(data, "plant-x.csv", json.dumps(task.truth()), stability_runs=20))
    assert out["rows"] == 2000 and out["confirmed_split"]
    assert out["insights"] and all("headline" in i for i in out["insights"])
    assert any(i["spec"] for i in out["insights"])
    truth = out["truth"]
    assert len(truth["plants"]) == 3 and all("found" in p for p in truth["plants"])
    assert truth["false_findings"] == 0


def test_web_run_reads_api_style_json_records():
    records = _small_linked().to_dicts()
    out = json.loads(run(json.dumps(records).encode(), "cars.json", stability_runs=20))
    assert out["rows"] == 300 and out["leads"]


def test_web_run_explains_an_unsupported_file_instead_of_failing():
    out = json.loads(run(b"PK\x03\x04", "book.xlsx"))
    assert "error" in out and "CSV" in out["error"]
