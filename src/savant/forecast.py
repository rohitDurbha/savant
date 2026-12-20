"""Forecasts that have to earn their place against simple baselines.

A measure is rolled up to a regular grain, usually months. Six methods are compared on
the most recent stretch of history, which they never see while fitting.

* Naive repeats the last value.
* Seasonal naive repeats the value from the same month a year earlier.
* Seasonal drift adds the recent year-over-year change to last year's pattern.
* Trend and season fits a straight trend plus one effect per calendar month by least
  squares, which handles both growth and a yearly cycle.
* Damped trend uses Holt's linear method with a damping factor (phi=0.9), so the forecast
  levels off instead of projecting a straight line forever. This handles series whose
  growth rate is slowing, such as stock indices and emissions.
* Holt-Winters additive uses exponential smoothing with level, trend and seasonal
  components that adapt over time, which catches shifting seasonal patterns that the
  fixed least-squares model misses.

The method with the lowest backtest error is refitted on all the history and projects the
horizon. Its skill is how much it beats naive on the backtest, and a forecast with no skill
is reported as such. The interval comes from the backtest errors, not from a formula.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import polars as pl

METHODS = ("naive", "seasonal_naive", "seasonal_drift", "trend_season", "damped_trend", "hw_add")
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


def _predict_any(method: str, y: np.ndarray, phase: np.ndarray, h: int, m: int) -> np.ndarray:
    """Dispatch to the right forecasting method."""
    if method == "damped_trend":
        return _predict_damped_trend(y, h)
    if method == "hw_add":
        return _predict_hw_additive(y, m, h)
    return _predict(method, y, phase, h, m)


def _predict_damped_trend(y: np.ndarray, h: int) -> np.ndarray:
    """Holt's linear method with a damped trend.

    The damped trend pulls long-horizon forecasts toward a flat line, which beats an
    unbounded straight trend on many real series. Alpha, beta and phi are found by a
    grid search on in-sample one-step errors, with phi ranging from 0.8 to 0.98 so the
    method can be very conservative (phi near 0.8 flattens quickly) or nearly linear
    (phi near 0.98).
    """
    best_alpha, best_beta, best_phi, best_err = 0.3, 0.1, 0.9, float("inf")
    for phi_100 in (80, 85, 90, 95, 98):
        phi = phi_100 / 100.0
        for a10 in range(1, 10):
            for b10 in (1, 2, 3, 5):
                alpha, beta = a10 / 10.0, b10 / 10.0
                level, trend = y[0], 0.0
                err = 0.0
                for i in range(1, len(y)):
                    forecast_val = level + phi * trend
                    err += abs(forecast_val - y[i])
                    new_level = alpha * y[i] + (1 - alpha) * (level + phi * trend)
                    trend = beta * (new_level - level) + (1 - beta) * phi * trend
                    level = new_level
                if err < best_err:
                    best_err = err
                    best_alpha, best_beta, best_phi = alpha, beta, phi
    # Refit on the full series
    level, trend = y[0], 0.0
    for i in range(1, len(y)):
        new_level = best_alpha * y[i] + (1 - best_alpha) * (level + best_phi * trend)
        trend = best_beta * (new_level - level) + (1 - best_beta) * best_phi * trend
        level = new_level
    out = np.empty(h)
    cumulative_phi = 0.0
    for j in range(h):
        cumulative_phi += best_phi ** (j + 1)
        out[j] = level + cumulative_phi * trend
    return out


def _predict_hw_additive(y: np.ndarray, m: int, h: int) -> np.ndarray:
    """Holt-Winters additive method with grid-searched smoothing parameters.

    This handles series with both trend and additive seasonality, which the linear
    trend_season model misses when the trend changes slope or when the seasonal pattern
    adapts over time.
    """
    if len(y) < 2 * m:
        return np.repeat(y[-1], h)
    # Initialize: level and trend from first two seasons, seasonal from first season
    season = np.zeros(m)
    first_season_avg = np.mean(y[:m])
    for i in range(m):
        season[i] = y[i] - first_season_avg
    level = first_season_avg
    if len(y) >= 2 * m:
        second_season_avg = np.mean(y[m : 2 * m])
        trend = (second_season_avg - first_season_avg) / m
    else:
        trend = 0.0

    best_alpha, best_beta, best_gamma, best_err = 0.3, 0.1, 0.1, float("inf")
    for a10 in range(1, 10):
        for b10 in (1, 2, 3):
            for g10 in (1, 2, 3):
                alpha, beta, gamma = a10 / 10.0, b10 / 10.0, g10 / 10.0
                lv, tr = level, trend
                sn = season.copy()
                err = 0.0
                for i in range(m, len(y)):
                    si = i % m
                    forecast_val = lv + tr + sn[si]
                    err += abs(forecast_val - y[i])
                    new_lv = alpha * (y[i] - sn[si]) + (1 - alpha) * (lv + tr)
                    new_tr = beta * (new_lv - lv) + (1 - beta) * tr
                    sn[si] = gamma * (y[i] - new_lv) + (1 - gamma) * sn[si]
                    lv, tr = new_lv, new_tr
                if err < best_err:
                    best_err = err
                    best_alpha, best_beta, best_gamma = alpha, beta, gamma

    # Refit on the full series with best parameters
    lv, tr = level, trend
    sn = season.copy()
    for i in range(m, len(y)):
        si = i % m
        new_lv = best_alpha * (y[i] - sn[si]) + (1 - best_alpha) * (lv + tr)
        new_tr = best_beta * (new_lv - lv) + (1 - best_beta) * tr
        sn[si] = best_gamma * (y[i] - new_lv) + (1 - best_gamma) * sn[si]
        lv, tr = new_lv, new_tr

    out = np.empty(h)
    for j in range(h):
        out[j] = lv + (j + 1) * tr + sn[(len(y) + j) % m]
    return out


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
    # Damped trend has no seasonal component, so it should only compete on data with no
    # yearly cycle (yearly grain, or series shorter than two seasons). On seasonal data it
    # can win a backtest that covers a rising stretch and then miss the seasonal drop.
    eligible = [m for m in METHODS if m != "damped_trend" or _season_length(grain) <= 1]
    maes = {}
    for meth in eligible:
        pred = _predict_any(meth, train, phase_all, hold, m)
        maes[meth] = float(np.mean(np.abs(pred - test)))
    best = min(eligible, key=lambda k: maes[k])
    skill = 1 - maes[best] / maes["naive"] if maes["naive"] > 0 else 0.0
    resid = np.abs(_predict_any(best, train, phase_all, hold, m) - test)
    spread = float(np.quantile(resid, 0.8)) if len(resid) else 0.0
    ahead = _predict_any(best, y, phase_all, horizon, m)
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
    "damped_trend": "a damped trend that levels off over time",
    "hw_add": "exponential smoothing with trend and seasonality",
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
