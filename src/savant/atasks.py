"""Analyst tasks: raw tables whose structure is known, so every analyst skill can be graded.

Each task holds a raw table, as a person would hand it over, and the truth about it.

* The role of every column, such as a time column, a measure that adds up, a level such as
  a temperature, a group, an entity or an id.
* Damage that automatic cleaning cannot see, such as -999 used as a missing code, zeros that
  stand for missing values and repeated rows.
* The story an analyst should find, such as the measure that matters, a seasonal peak, a
  trend and the group that leads.
* The real future of one measure, held back from the table, so a forecast can be scored on
  what actually happened.
* Whether one column can be predicted from the others.

With rename on, every column becomes col_1, col_2 and so on, so a planner has to read the
values. The relationship skill keeps its own planted tables in planted.py.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

ROLES = ("id", "time", "measure_sum", "measure_level", "group", "entity", "text")
SHAPES = ("orders", "daily", "panel")
DAMAGE = ("missing_code", "zero_is_missing", "duplicate_rows")
MONTHS = 12


@dataclass
class AnalystTask:
    id: str
    shape: str
    table: pl.DataFrame  # raw, with damage, and renamed when rename is on
    roles: dict[str, str]
    damage: list[dict] = field(default_factory=list)
    story: dict = field(default_factory=dict)
    forecast: dict = field(default_factory=dict)
    predict: dict = field(default_factory=dict)
    names: dict[str, str] = field(default_factory=dict)  # shown name -> original name

    def truth(self) -> dict:
        return {
            "id": self.id,
            "shape": self.shape,
            "roles": self.roles,
            "damage": self.damage,
            "story": self.story,
            "forecast": self.forecast,
            "predict": self.predict,
            "names": self.names,
        }


def _season(month: np.ndarray, peak: int, amp: float) -> np.ndarray:
    return 1 + amp * np.cos((month - peak) / MONTHS * 2 * np.pi)


def _months_between(start: date, n_months: int) -> list[date]:
    return [
        date(start.year + (start.month - 1 + i) // 12, (start.month - 1 + i) % 12 + 1, 1)
        for i in range(n_months)
    ]


# ---------------------------------------------------------------- shapes


def _orders(rng: np.random.Generator, rows: int):
    """An event log of orders, where how many happen and what they earn is the story."""
    n_months = int(rng.integers(24, 48))
    start = date(int(rng.integers(2015, 2022)), 1, 1)
    peak = int(rng.integers(1, 13))
    growth = rng.choice([-0.012, 0.0, 0.015, 0.025])
    regions = ["north", "south", "east", "west", "central"]
    lead = str(rng.choice(regions))
    weights = np.full(len(regions), 1.0)
    weights[regions.index(lead)] = 2.6
    weights /= weights.sum()
    months = _months_between(start, n_months + 3)
    # Rows per month follow the season and the trend, with the last three months held back.
    rate = np.array(
        [
            _season(np.array([m.month]), peak, 0.45)[0] * (1 + growth) ** i
            for i, m in enumerate(months)
        ]
    )
    per_month = rng.poisson(rate / rate[:n_months].sum() * rows)
    dates, future_rows = [], per_month[n_months:]
    for m, k in zip(months[:n_months], per_month[:n_months], strict=True):
        days = (date(m.year + m.month // 12, m.month % 12 + 1, 1) - m).days
        dates += [m + timedelta(days=int(d)) for d in rng.integers(0, days, k)]
    n = len(dates)
    region = rng.choice(regions, n, p=weights)
    channel = rng.choice(["web", "store", "phone"], n, p=[0.5, 0.35, 0.15])
    qty = rng.poisson(2, n) + 1
    price = np.round(rng.lognormal(3.4, 0.5, n), 2)
    discount = np.round(rng.uniform(0, 0.25, n), 3)
    revenue = np.round(qty * price * (1 - discount), 2)
    customers = rng.integers(1, max(30, n // 6), n)
    rating = np.clip(np.round(rng.normal(4.1, 0.6, n), 1), 1, 5)
    df = pl.DataFrame(
        {
            "order_id": np.arange(100_001, 100_001 + n),
            "order_date": dates,
            "customer_id": customers,
            "region": region,
            "channel": channel,
            "quantity": qty,
            "unit_price": price,
            "discount": discount,
            "revenue": revenue,
            "rating": rating,
        }
    ).sort("order_date")
    roles = {
        "order_id": "id",
        "order_date": "time",
        "customer_id": "entity",
        "region": "group",
        "channel": "group",
        "quantity": "measure_sum",
        "unit_price": "measure_level",
        "discount": "measure_level",
        "revenue": "measure_sum",
        "rating": "measure_level",
    }
    mean_order = float(revenue.mean())
    future = [round(float(k) * mean_order, 2) for k in future_rows]
    story = {
        "key_measure": "revenue",
        "cadence": "event",
        "season": {"measure": "revenue", "peak_month": peak},
        "trend": {
            "measure": "revenue",
            "direction": "up" if growth > 0 else "down" if growth < 0 else "flat",
        },
        "top_group": {"group": "region", "value": lead, "measure": "revenue"},
    }
    forecast = {
        "measure": "revenue",
        "agg": "sum",
        "grain": "month",
        "horizon": 3,
        "future": future,
        "future_months": [m.isoformat() for m in months[n_months:]],
    }
    predict = {
        "target": "revenue",
        "predictable": True,
        "drivers": ["quantity", "unit_price", "discount"],
    }
    return df, roles, story, forecast, predict


def _daily(rng: np.random.Generator, rows: int):
    """A regular daily series, such as a sensor or a weather station."""
    days = max(500, min(rows, 1600))
    start = date(int(rng.integers(2012, 2021)), 1, 1)
    peak = int(rng.integers(1, 13))
    slope = rng.choice([-0.002, 0.0, 0.003])
    t = np.arange(days + 92)
    dates = [start + timedelta(days=int(i)) for i in t]
    month = np.array([d.month for d in dates]) + np.array([d.day for d in dates]) / 31
    base = rng.uniform(8, 20)
    level = (
        base + 8 * np.cos((month - peak) / 12 * 2 * np.pi) + slope * t + rng.normal(0, 1.6, len(t))
    )
    load = np.maximum(0, 300 + 12 * level + rng.normal(0, 25, len(t)))
    rain = np.where(rng.random(len(t)) < 0.3, rng.gamma(1.4, 4, len(t)), 0.0)
    kinds = np.where(
        rain > 6, "storm", np.where(rain > 0, "rain", rng.choice(["sun", "cloud"], len(t)))
    )
    df = pl.DataFrame(
        {
            "reading_date": dates[:days],
            "temperature": np.round(level[:days], 1),
            "energy_load": np.round(load[:days], 1),
            "rainfall": np.round(rain[:days], 1),
            "condition": kinds[:days],
        }
    )
    roles = {
        "reading_date": "time",
        "temperature": "measure_level",
        "energy_load": "measure_level",
        "rainfall": "measure_sum",
        "condition": "group",
    }
    fut = (
        pl.DataFrame({"d": dates[days:], "v": level[days:]})
        .with_columns(pl.col("d").dt.truncate("1mo"))
        .group_by("d")
        .agg(pl.col("v").mean(), pl.len().alias("n"))
        .sort("d")
    )
    fut = fut.filter(pl.col("n") >= 25).head(3)
    story = {
        "key_measure": "temperature",
        "cadence": "day",
        "season": {"measure": "temperature", "peak_month": peak},
        "trend": {
            "measure": "temperature",
            "direction": "up" if slope > 0 else "down" if slope < 0 else "flat",
        },
        "top_group": {"group": "condition", "value": None, "measure": None},
    }
    forecast = {
        "measure": "temperature",
        "agg": "mean",
        "grain": "month",
        "horizon": fut.height,
        "future": [round(float(v), 3) for v in fut["v"]],
        "future_months": [d.isoformat() for d in fut["d"]],
    }
    predict = {"target": "energy_load", "predictable": True, "drivers": ["temperature"]}
    return df, roles, story, forecast, predict


def _panel(rng: np.random.Generator, rows: int):
    """Several stores tracked side by side, one row per store and month."""
    stores = [f"store_{c}" for c in "ABCDEFGH"[: int(rng.integers(4, 9))]]
    n_months = int(rng.integers(30, 60))
    start = date(int(rng.integers(2014, 2021)), 1, 1)
    months = _months_between(start, n_months + 3)
    peak = int(rng.integers(1, 13))
    lead = str(rng.choice(stores))
    recs = []
    future = np.zeros(3)
    for s in stores:
        size = rng.uniform(80, 160) * (1.9 if s == lead else 1)
        g = rng.uniform(-0.004, 0.012)
        for i, m in enumerate(months):
            sales = (
                size
                * _season(np.array([m.month]), peak, 0.3)[0]
                * (1 + g) ** i
                * rng.lognormal(0, 0.06)
            )
            staff = max(3, int(round(sales / 12 + rng.normal(0, 1))))
            if i >= n_months:
                future[i - n_months] += sales * 1000
                continue
            recs.append(
                {
                    "month": m,
                    "store": s,
                    "units_sold": int(round(sales * 10)),
                    "sales": round(sales * 1000, 2),
                    "staff": staff,
                    "visits": int(round(sales * 40 * rng.lognormal(0, 0.05))),
                }
            )
    df = pl.DataFrame(recs)
    roles = {
        "month": "time",
        "store": "entity",
        "units_sold": "measure_sum",
        "sales": "measure_sum",
        "staff": "measure_level",
        "visits": "measure_sum",
    }
    story = {
        "key_measure": "sales",
        "cadence": "month",
        "season": {"measure": "sales", "peak_month": peak},
        "trend": {"measure": "sales", "direction": None},
        "top_group": {"group": "store", "value": lead, "measure": "sales"},
    }
    forecast = {
        "measure": "sales",
        "agg": "sum",
        "grain": "month",
        "horizon": 3,
        "future": [round(float(v), 2) for v in future],
        "future_months": [m.isoformat() for m in months[n_months:]],
    }
    predict = {"target": "sales", "predictable": True, "drivers": ["units_sold", "visits", "staff"]}
    return df, roles, story, forecast, predict


BUILD = {"orders": _orders, "daily": _daily, "panel": _panel}


# ---------------------------------------------------------------- damage


def _damage(
    df: pl.DataFrame, roles: dict[str, str], rng: np.random.Generator
) -> tuple[pl.DataFrame, list[dict]]:
    """Damage that a cleaner cannot fix on its own, because only context says it is damage."""
    out = []
    measures = [c for c, r in roles.items() if r.startswith("measure") and c in df.columns]
    kinds = list(rng.choice(DAMAGE, size=int(rng.integers(1, 3)), replace=False))
    used: set[str] = set()
    for kind in map(str, kinds):
        if kind == "duplicate_rows":
            k = max(5, df.height // 50)
            df = pl.concat([df, df.sample(k, seed=int(rng.integers(1 << 30)))]).sort(df.columns[0])
            out.append({"kind": kind, "column": None, "rows": k})
            continue
        free = [c for c in measures if c not in used and df[c].dtype.is_float()]
        if not free:
            continue
        col = str(rng.choice(free))
        used.add(col)
        mask = rng.random(df.height) < rng.uniform(0.03, 0.08)
        if kind == "missing_code":
            code = float(rng.choice([-999.0, -1.0, 9999.0]))
            df = df.with_columns(
                pl.when(pl.Series(mask)).then(code).otherwise(pl.col(col)).alias(col)
            )
            out.append({"kind": kind, "column": col, "value": code})
        else:
            df = df.with_columns(
                pl.when(pl.Series(mask)).then(0.0).otherwise(pl.col(col)).alias(col)
            )
            out.append({"kind": kind, "column": col})
    return df, out


# ---------------------------------------------------------------- tasks


def make_analyst_task(
    task_id: str, seed: int, rows: int = 2000, shape: str | None = None, rename: bool = False
) -> AnalystTask:
    rng = np.random.default_rng(seed)
    shape = shape or str(rng.choice(SHAPES))
    df, roles, story, forecast, predict = BUILD[shape](rng, rows)
    df, damage = _damage(df, roles, rng)
    # Columns arrive in a shuffled order, as they often do in exports.
    order = list(df.columns)
    rng.shuffle(order)
    df = df.select(order)
    names = {c: c for c in df.columns}
    if rename:
        new = {c: f"col_{i + 1}" for i, c in enumerate(df.columns)}
        df = df.rename(new)
        names = {v: k for k, v in new.items()}
        back = {v: k for k, v in names.items()}  # original -> shown
        roles = {back[c]: r for c, r in roles.items()}
        damage = [
            {**d, "column": back.get(d["column"]) if d.get("column") else None} for d in damage
        ]
        story = _rename_story(story, back)
        forecast = {**forecast, "measure": back[forecast["measure"]]}
        predict = {
            **predict,
            "target": back[predict["target"]],
            "drivers": [back[c] for c in predict["drivers"]],
        }
    return AnalystTask(task_id, shape, df, roles, damage, story, forecast, predict, names)


def _rename_story(story: dict, back: dict[str, str]) -> dict:
    out = dict(story)
    out["key_measure"] = back[story["key_measure"]]
    for k in ("season", "trend", "top_group"):
        v = dict(story[k])
        for f in ("measure", "group"):
            if v.get(f):
                v[f] = back[v[f]]
        out[k] = v
    return out


def make_analyst_suite(
    n: int, seed: int, rows: int = 2000, rename_share: float = 0.5
) -> list[AnalystTask]:
    """n tasks that cycle through the shapes, with about half of them renamed."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        shape = SHAPES[i % len(SHAPES)]
        rename = bool(rng.random() < rename_share)
        out.append(
            make_analyst_task(
                f"{shape}-{i:03d}{'-r' if rename else ''}", seed + 1 + i, rows, shape, rename
            )
        )
    return out


def write_analyst_suite(tasks: list[AnalystTask], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for t in tasks:
        t.table.write_csv(out / f"{t.id}.csv")
        (out / f"{t.id}.truth.json").write_text(json.dumps(t.truth(), indent=1, default=str))
