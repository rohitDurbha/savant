"""The dashboard layer reads a table the way an analyst would, with numbers from code."""

from __future__ import annotations

import json
from datetime import date, timedelta

import numpy as np
import polars as pl

from savant.overview import additive, fmt, overview, plan, takeaway
from savant.profile import build_card
from savant.web import run


def _daily(days: int = 1100) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    start = date(2020, 1, 1)
    dates = [start + timedelta(days=i) for i in range(days)]
    doy = np.array([d.timetuple().tm_yday for d in dates])
    temp = 12 + 9 * np.sin((doy - 100) / 365 * 2 * np.pi) + rng.normal(0, 1.5, days)
    return pl.DataFrame(
        {
            "date": dates,
            "temp_max": temp,
            "weather": rng.choice(["sun", "rain", "fog", "snow"], days),
        }
    )


def _events(n: int = 4000) -> pl.DataFrame:
    rng = np.random.default_rng(1)
    start = date(2015, 1, 1)
    dates = [start + timedelta(days=int(d)) for d in rng.integers(0, 2000, n)]
    cost = np.where(rng.random(n) < 0.05, rng.lognormal(9, 1.5, n), 0.0)
    return pl.DataFrame(
        {
            "Event Date": dates,
            "Phase": rng.choice(["Climb", "Approach", "Landing", "Taxi", "Parked"], n),
            "Species": rng.choice([f"bird {i}" for i in range(12)], n),
            "Cost Total $": cost,
        }
    )


def _stocks() -> pl.DataFrame:
    rows = []
    for k, (sym, growth) in enumerate([("AAA", 1.02), ("BBB", 1.005), ("CCC", 0.995)]):
        price = 50.0 + 10 * k
        for i in range(60):
            rows.append(
                {"symbol": sym, "date": date(2010 + i // 12, i % 12 + 1, 1), "price": price}
            )
            price *= growth
    return pl.DataFrame(rows)


def test_fmt_reads_like_a_dashboard():
    assert fmt(1_234_567, money=True) == "$1.23M"
    assert fmt(5_010_000_000) == "5.01B"
    assert fmt(8.84) == "8.84"
    assert fmt(0) == "0"


def test_money_and_counts_add_up_but_temperatures_do_not():
    assert additive("Cost Total $", pl.Series([0.0, 10.0]))
    assert not additive("temp_max", pl.Series([1.0, 2.0]))
    assert not additive("price", pl.Series([1.0, 2.0]))


def test_daily_series_gets_a_typical_year_and_absolute_changes():
    df = _daily()
    ov = overview(df, build_card(df))
    ids = [p["id"] for p in ov["panels"]]
    assert "rhythm" in ids
    rhythm = next(p for p in ov["panels"] if p["id"] == "rhythm")
    assert "typical year" in rhythm["takeaway"]
    assert ov["kpis"][0]["notes"][0].startswith("One row per day")
    yearly = next(p for p in ov["panels"] if p["id"] == "yearly-temp_max")
    assert "%" not in yearly["takeaway"]  # a temperature change is given in degrees


def test_event_log_leads_with_how_many_events_happen():
    df = _events()
    ov = overview(df, build_card(df))
    assert ov["panels"][0]["id"] == "yearly-None"
    cost = next(k for k in ov["kpis"] if "Cost" in k["label"])
    assert "Only" in cost["notes"][0]  # most rows have no cost, so the median is not shown
    dist = next(p for p in ov["panels"] if p["id"].startswith("dist-"))
    assert "are zero" in dist["takeaway"]


def test_parallel_series_get_one_line_each():
    df = _stocks()
    p, _ = plan(df, build_card(df))
    assert p.series == "symbol"
    ov = overview(df, build_card(df))
    series = ov["panels"][0]
    assert series["id"] == "series-price"
    assert "AAA grew the most" in series["takeaway"]


def test_findings_get_a_size_in_the_table_units():
    df = pl.DataFrame({"g": ["a"] * 50 + ["b"] * 50, "x": [10.0] * 50 + [2.0] * 50})
    text = takeaway("segment", ["g", "x"], "g=a stands out", df)
    assert "averages 10" in text and "5.0 times" in text


def test_browser_payload_carries_the_dashboard():
    df = _daily(400)
    out = json.loads(run(df.write_csv().encode(), "weather.csv", None, 20))
    assert out["overview"]["kpis"]
    assert all("takeaway" in p for p in out["overview"]["panels"])
