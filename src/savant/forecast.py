"""Forecasts that have to earn their place against simple baselines.

A measure is rolled up to a regular grain, usually months. Three methods are compared on
the most recent stretch of history, which they never see while fitting.

* Naive repeats the last value.
* Seasonal naive repeats the value from the same month a year earlier.
* Trend and season fits a straight trend plus one effect per calendar month by least
  squares, which handles both growth and a yearly cycle.

The method with the lowest backtest error is refitted on all the history and projects the
horizon. Its skill is how much it beats naive on the backtest, and a forecast with no skill
is reported as such. The interval comes from the backtest errors, not from a formula.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import polars as pl

METHODS = ("naive", "seasonal_naive", "seasonal_drift", "trend_season")
RECENT_SEASONS = 5  # fit the trend on recent years, so a curving history is not forced straight
MIN_POINTS = 18  # a year and a half of months, so the yearly cycle is seen at least once


@dataclass
class Forecast:
    measure: str
    grain: str
    method: str
    history: list[tuple[str, float]]
    future: list[tuple[str, float, float, float]]  # period, value, low, high
    backtest_mae: dict[str, float] = field(default_factory=dict)
    skill: float = 0.0  # 1 minus the best error over the naive error
    note: str = ""

    @property
    def useful(self) -> bool:
        return self.skill > 0.05


def _series(df: pl.DataFrame, time: str, measure: str | None, agg: str, grain: str) -> pl.DataFrame:
    every = {"month": "1mo", "week": "1w", "day": "1d", "quarter": "3mo", "year": "1y"}[grain]
    if measure is None or agg == "count":
        expr = pl.len().alias("v")
    else:
        expr = (pl.col(measure).mean() if agg == "mean" else pl.col(measure).sum()).alias("v")
    t = pl.col(time)
    if df[time].dtype not in (pl.Date, pl.Datetime):
        t = pl.date(pl.col(time).cast(pl.Int32), 1, 1)
    g = (
        df.drop_nulls(time)
        .with_columns(t.cast(pl.Date).dt.truncate(every).alias("p"))
        .group_by("p")
        .agg(expr, pl.len().alias("n"))
        .drop_nulls()
        .sort("p")
    )
    # A cut-off newest period would look like a sudden drop, so it is left out.
    if g.height > 3 and g["n"][-1] < 0.5 * g["n"][:-1].median():
        g = g[:-1]
    return g


def _season_length(grain: str) -> int:
    return {"month": 12, "quarter": 4, "week": 52, "day": 7, "year": 1}[grain]


def _design(t: np.ndarray, phase: np.ndarray, m: int) -> np.ndarray:
    cols = [np.ones_like(t, dtype=float), t.astype(float)]
    if m > 1:
        for k in range(1, m):
            cols.append((phase == k).astype(float))
    return np.column_stack(cols)


def _predict(method: str, y: np.ndarray, phase: np.ndarray, h: int, m: int) -> np.ndarray:
    n = len(y)
    if method == "naive":
        return np.repeat(y[-1], h)
    if method in ("seasonal_naive", "seasonal_drift"):
        if n < m:
            return np.repeat(y[-1], h)
        base = np.array([y[n - m + (i % m)] for i in range(h)])
        if method == "seasonal_naive" or n < 2 * m:
            return base
        step = float(np.mean(y[n - m :] - y[n - 2 * m : n - m]))  # change over the last year
        return base + step * (np.arange(h) // m + 1)
    start = max(0, n - RECENT_SEASONS * max(m, 1)) if m > 1 else 0
    t = np.arange(start, n)
    X = _design(t, phase[start:n], m)
    coef, *_ = np.linalg.lstsq(X, y[start:], rcond=None)
    tf = np.arange(n, n + h)
    return _design(tf, phase[n : n + h], m) @ coef


def forecast(
    df: pl.DataFrame,
    time: str,
    measure: str | None,
    agg: str = "sum",
    grain: str = "month",
    horizon: int = 3,
) -> Forecast:
    g = _series(df, time, measure, agg, grain)
    label = measure or "records"
    if g.height < MIN_POINTS:
        return Forecast(
            label, grain, "none", [], [], note=f"Only {g.height} periods, too few to forecast."
        )
    y = g["v"].to_numpy().astype(float)
    periods = g["p"].to_list()
    m = _season_length(grain)
    if grain == "month":
        phase_all = np.array(
            [(p.month - 1) for p in periods]
            + [((periods[-1].month - 1 + i + 1) % 12) for i in range(horizon)]
        )
    else:
        phase_all = np.arange(len(y) + horizon) % max(m, 1)
    hold = min(max(horizon, 6), len(y) // 4)
    train, test = y[:-hold], y[-hold:]
    maes = {}
    for meth in METHODS:
        pred = _predict(meth, train, phase_all, hold, m)
        maes[meth] = float(np.mean(np.abs(pred - test)))
    best = min(METHODS, key=lambda k: maes[k])
    skill = 1 - maes[best] / maes["naive"] if maes["naive"] > 0 else 0.0
    resid = np.abs(_predict(best, train, phase_all, hold, m) - test)
    spread = float(np.quantile(resid, 0.8)) if len(resid) else 0.0
    ahead = _predict(best, y, phase_all, horizon, m)
    if agg in ("sum", "count") and y.min() >= 0:
        ahead = np.maximum(ahead, 0)
    future_periods = _future_periods(periods[-1], grain, horizon)
    fut = [
        (p.isoformat(), float(v), float(v - spread), float(v + spread))
        for p, v in zip(future_periods, ahead, strict=True)
    ]
    hist = [(p.isoformat(), float(v)) for p, v in zip(periods, y, strict=True)]
    note = (
        ""
        if skill > 0.05
        else "No method beat repeating the last value, so treat this as a rough guide."
    )
    return Forecast(
        label,
        grain,
        best,
        hist,
        fut,
        {k: round(v, 4) for k, v in maes.items()},
        round(skill, 3),
        note,
    )


def _future_periods(last, grain: str, h: int) -> list:
    from datetime import date, timedelta

    out = []
    for i in range(1, h + 1):
        if grain == "month":
            k = last.month - 1 + i
            out.append(date(last.year + k // 12, k % 12 + 1, 1))
        elif grain == "quarter":
            k = last.month - 1 + 3 * i
            out.append(date(last.year + k // 12, k % 12 + 1, 1))
        elif grain == "year":
            out.append(date(last.year + i, 1, 1))
        elif grain == "week":
            out.append(last + timedelta(weeks=i))
        else:
            out.append(last + timedelta(days=i))
    return out


METHOD_WORDS = {
    "naive": "repeating the last value",
    "seasonal_naive": "repeating last year's pattern",
    "seasonal_drift": "last year's pattern plus its recent growth",
    "trend_season": "a trend plus a yearly cycle",
}


def panel(fc: Forecast, money: bool = False) -> dict | None:
    """A dashboard panel with history, the forecast and its band."""
    from .overview import AX, SCHEMA, fmt

    if not fc.future:
        return None
    hist = fc.history[-48:]
    rows = [{"t": t, "v": v, "kind": "history"} for t, v in hist]
    rows += [{"t": t, "v": v, "lo": lo, "hi": hi, "kind": "forecast"} for t, v, lo, hi in fc.future]
    bridge = {
        "t": hist[-1][0],
        "v": hist[-1][1],
        "lo": hist[-1][1],
        "hi": hist[-1][1],
        "kind": "forecast",
    }
    rows.insert(len(hist), bridge)
    first, last = fc.future[0], fc.future[-1]
    take = (
        f"Using {METHOD_WORDS[fc.method]}, {fc.measure} is projected at "
        f"{fmt(first[1], money)} next {fc.grain}"
    )
    if len(fc.future) > 1:
        take += f" and {fmt(last[1], money)} by {_month(last[0])}"
    take += "."
    if fc.useful:
        take += (
            f" On the most recent stretch of history this method was {round(fc.skill * 100)}% "
            "more accurate than repeating the last value."
        )
    else:
        take += " " + fc.note
    x = {"field": "t", "type": "temporal", "title": None}
    y = {"field": "v", "type": "quantitative", "title": None, "axis": AX, "scale": {"zero": False}}
    spec = {
        "$schema": SCHEMA,
        "width": "container",
        "height": 240,
        "data": {"values": rows},
        "layer": [
            {
                "transform": [{"filter": "datum.kind == 'forecast'"}],
                "mark": {"type": "area", "color": "@keep", "opacity": 0.18},
                "encoding": {
                    "x": x,
                    "y": {"field": "lo", "type": "quantitative"},
                    "y2": {"field": "hi"},
                },
            },
            {
                "transform": [{"filter": "datum.kind == 'history'"}],
                "mark": {"type": "line", "color": "@ink2", "strokeWidth": 1.5},
                "encoding": {"x": x, "y": y},
            },
            {
                "transform": [{"filter": "datum.kind == 'forecast'"}],
                "mark": {
                    "type": "line",
                    "color": "@keep",
                    "strokeWidth": 2.2,
                    "strokeDash": [5, 4],
                    "point": {"filled": True, "color": "@keep"},
                },
                "encoding": {
                    "x": x,
                    "y": y,
                    "tooltip": [
                        {"field": "t", "type": "temporal", "format": "%b %Y"},
                        {"field": "v", "format": ",.4~r", "title": "forecast"},
                    ],
                },
            },
        ],
    }
    table = {
        "columns": ["Period", "Forecast", "Range"],
        "rows": [
            [t[:7], fmt(v, money), f"{fmt(lo, money)} to {fmt(hi, money)}"]
            for t, v, lo, hi in fc.future
        ],
    }
    return {
        "id": f"forecast-{fc.measure}",
        "title": f"Forecast of {fc.measure}",
        "takeaway": take,
        "spec": spec,
        "table": table,
    }


def _month(iso: str) -> str:
    from .overview import MONTHS

    return f"{MONTHS[int(iso[5:7]) - 1]} {iso[:4]}"


def score_against(fc: Forecast, actual: list[float]) -> dict:
    """How the forecast did against what really happened, next to naive."""
    if not fc.future or not actual:
        return {"mae": None, "naive_mae": None, "skill": None}
    h = min(len(actual), len(fc.future))
    pred = np.array([v for _, v, _, _ in fc.future[:h]])
    act = np.array(actual[:h])
    naive = np.repeat(fc.history[-1][1], h)
    mae = float(np.mean(np.abs(pred - act)))
    nmae = float(np.mean(np.abs(naive - act)))
    return {"mae": mae, "naive_mae": nmae, "skill": None if nmae == 0 else round(1 - mae / nmae, 3)}


def finite(v: float) -> bool:
    return v is not None and math.isfinite(v)
