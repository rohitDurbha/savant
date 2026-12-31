"""Cleaning fixes the engine proposes from the values alone."""

from __future__ import annotations

import polars as pl

from savant.candidates import candidates


def _steps(df: pl.DataFrame) -> list[dict]:
    return [c.step for c in candidates(df)]


def test_sentinel_code_far_outside_the_range_is_proposed():
    vals = [float(x % 50 + 10) for x in range(400)]
    vals[::20] = [-999.0] * len(vals[::20])
    steps = _steps(pl.DataFrame({"a": vals, "b": list(range(400))}))
    assert {"fix": "missing_code", "column": "a", "value": -999} in steps
    assert not any(s.get("column") == "b" and s["fix"] == "missing_code" for s in steps)


def test_zero_is_missing_only_when_zero_sits_apart():
    years = [1950 + x % 60 for x in range(300)]
    years[::30] = [0] * len(years[::30])
    counts = [x % 7 for x in range(300)]  # zero is an ordinary count here
    steps = _steps(pl.DataFrame({"year_built": years, "n": counts}))
    assert {"fix": "zero_is_missing", "column": "year_built"} in steps
    assert {"fix": "zero_is_missing", "column": "n"} not in steps


def test_constant_columns_flags_and_repeated_rows():
    df = pl.DataFrame(
        {
            "k": [1, 2, 3, 3] * 25,
            "same": ["x"] * 100,
            "left": ["Yes", "No", "No", "No"] * 25,
            "v": [1.0, 2.0, 3.0, 3.0] * 25,
        }
    )
    steps = _steps(df)
    assert {"fix": "dedupe"} in steps
    assert {"fix": "drop_column", "column": "same"} in steps
    assert {"fix": "flag", "column": "left", "value": "Yes"} in steps


def test_date_parts_are_assembled_with_a_new_name():
    n = 120
    df = pl.DataFrame(
        {
            "yr": [2010 + i // 12 for i in range(n)],
            "mo": [i % 12 + 1 for i in range(n)],
            "sales": [float(i) for i in range(n)],
        }
    )
    steps = _steps(df)
    make = [s for s in steps if s["fix"] == "make_date"]
    assert make and make[0]["columns"] == ["yr", "mo"]
    assert make[0]["name"].startswith("new_")


def test_rows_missing_a_text_key_are_proposed_for_dropping():
    codes = [f"C{i:03d}" for i in range(200)] + [None] * 5
    df = pl.DataFrame({"code": codes, "v": [float(i) for i in range(205)]})
    assert {"fix": "drop_missing", "column": "code"} in _steps(df)


def test_a_clean_table_gets_no_candidates():
    df = pl.DataFrame({"g": ["a", "b", "c", "d"] * 30, "v": [float(i) for i in range(120)]})
    assert _steps(df) == []
