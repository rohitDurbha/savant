"""A dashboard of any table, written the way an analyst would brief someone on it.

The guarded engine decides which relationships are real. This module answers the
questions that come first: how big the table is, what its key measures add up to, how
they move over time and across the main groups, and what a typical value looks like.
Every panel carries one plain sentence with the numbers that matter, and every number
comes from the table by code.

Colors in the specs are written as "@ink", "@keep" and so on, and the page swaps them for
its own palette, so the same spec works in light and dark mode.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date

import polars as pl

from .profile import DataCard

SCHEMA = "https://vega.github.io/schema/vega-lite/v5.json"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
NOW_YEAR = date.today().year
AX = {"labelExpr": "replace(format(datum.value, '~s'), 'G', 'B')"}  # billions, not giga

MONEY = {"cost", "price", "gross", "budget", "revenue", "sales", "spend", "income", "salary"}
MONEY |= {"pay", "fee", "fees", "usd", "dollars", "amount", "profit", "earnings"}
COUNT = {"count", "number", "qty", "quantity", "units", "calls", "visits", "votes", "deaths"}
COUNT |= {"population", "pop", "cases", "orders", "generation", "jobs", "nonfarm"}
LEVEL = {"temp", "temperature", "rating", "score", "rate", "price", "co2", "speed", "delay"}
LEVEL |= {"expect", "fertility", "age", "time", "min", "minutes", "duration", "precipitation"}
LEVEL |= {"mpg", "miles", "horsepower", "power", "efficiency", "mass", "weight", "length", "gross"}
AVOID = {"id", "code", "zip", "lat", "latitude", "lon", "lng", "longitude", "year", "cluster"}
AVOID |= {"index", "row", "fips", "perc", "pct"}
STRONG_DIMS = {"type", "category", "genre", "species", "symbol", "source", "location", "department"}
DIM_HINTS = {"type", "category", "genre", "species", "state", "origin", "department", "phase"}
DIM_HINTS |= {"region", "source", "weather", "symbol", "rating", "size", "sex", "gender"}
DIM_HINTS |= {"location", "entity", "group", "class", "status", "kind", "airline", "destination"}


def _tokens(name: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", name.lower()) if t}


def money_like(name: str) -> bool:
    return "$" in name or bool(_tokens(name) & MONEY)


def additive(name: str, s: pl.Series) -> bool:
    """Whether adding the values up makes sense, as with money or counts."""
    t = _tokens(name)
    if t & {"price", "rate", "rating", "avg", "average", "mean", "pct", "perc", "share"}:
        return False
    if not (money_like(name) or t & COUNT):
        return False
    low = s.drop_nulls().min()
    return low is not None and low >= 0


def fmt(v: float | None, money: bool = False) -> str:
    """A number written the way a dashboard shows it, such as 1.2K or $3.4M."""
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "n/a"
    sign = "-" if v < 0 else ""
    a = abs(float(v))
    pre = "$" if money else ""
    if a >= 10_000:
        for div, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
            if a >= div:
                x = a / div
                text = f"{x:.3g}" if x < 99.95 else f"{x:.0f}"
                return f"{sign}{pre}{text}{suffix}"
    if a >= 100:
        return f"{sign}{pre}{a:,.0f}"
    if a == int(a):
        return f"{sign}{pre}{int(a)}"
    if a >= 10:
        return f"{sign}{pre}{a:.1f}"
    if a >= 1:
        return f"{sign}{pre}{a:.2f}".rstrip("0").rstrip(".")
    return f"{sign}{pre}{a:.2g}"


def pct(v: float) -> str:
    return f"{abs(v) * 100:.1f}%" if abs(v) < 0.1 else f"{abs(v) * 100:.0f}%"


# ---------------------------------------------------------------- choosing columns


@dataclass
class Plan:
    time: str | None
    yearly_only: bool  # time is a plain year column, so there are no months
    has_clock: bool  # timestamps carry a time of day
    measures: list[str]
    dims: list[str]
    cadence: str | None = None  # "day", "month" and so on when rows arrive on a fixed beat
    series: str | None = None  # a group column that splits a measure into parallel series
    panel: bool = False  # each group appears once per period, as countries by year
    entity: str | None = None  # a repeated name column, such as country
    notes: list[str] | None = None
    adds: dict[str, bool] | None = None  # set by a written plan, otherwise guessed from names


def adds(p: Plan, m: str, df: pl.DataFrame) -> bool:
    """Whether measure m adds up, as the plan says or as its name and values suggest."""
    if p.adds and m in p.adds:
        return p.adds[m]
    return additive(m, df[m])


def _year_column(df: pl.DataFrame, card: DataCard) -> str | None:
    for c in card.columns:
        if c.kind != "numeric" or not (_tokens(c.name) & {"year", "yr", "season"}):
            continue
        s = df[c.name].drop_nulls()
        whole = s.dtype.is_numeric() and len(s) and s.min() >= 1800 and s.max() <= 2100
        if (
            whole
            and (s.cast(pl.Float64) == s.cast(pl.Float64).round(0)).all()
            and s.n_unique() >= 3
        ):
            return c.name
    return None


def _measure_score(df: pl.DataFrame, name: str, missing: float) -> float:
    t = _tokens(name)
    s = df[name].drop_nulls().cast(pl.Float64)
    if len(s) < 10 or t & AVOID:
        return -1
    if s.n_unique() <= 3 or (s.std() or 0) == 0:
        return -1
    score = 1.0 - missing
    if money_like(name):
        score += 3
    if t & COUNT:
        score += 2
    if t & LEVEL:
        score += 1.5
    if "total" in t:
        score += 1
    if t & {"adjusted", "seasonally", "normalized", "index"}:
        score -= 1
    if df[name].dtype.is_integer() and s.n_unique() <= 12:
        score -= 2
    if (s == 0).mean() > 0.6:  # mostly zero, such as a rarely used cost column
        score -= 1.5
    return score


def _parts_of_totals(names: list[str]) -> set[str]:
    """Columns that look like one part of a total column, such as Cost Other and Cost Total."""
    out = set()
    for total in names:
        tt = _tokens(total)
        if "total" not in tt:
            continue
        stem = tt - {"total"}
        for n in names:
            if n != total and stem and stem & _tokens(n):
                out.add(n)
    return out


def _cadence(t: pl.Series) -> str | None:
    """The beat of a regular series, or None when rows arrive whenever events happen."""
    u = t.drop_nulls().unique().sort()
    if len(u) < 6 or len(t.drop_nulls()) > 1.3 * len(u):  # several rows per moment are events
        return None
    if u.dtype in (pl.Int64, pl.Int32, pl.Int16, pl.Float64):
        gaps = u.diff().drop_nulls()
        return "year" if gaps.median() >= 1 else None
    gaps = u.cast(pl.Datetime).diff().drop_nulls().dt.total_hours() / 24
    med = gaps.median()
    if med is None:
        return None
    for name, days in (("year", 365), ("quarter", 91), ("month", 30.4), ("week", 7), ("day", 1)):
        if abs(med - days) <= days * 0.12:
            spread = ((gaps - med).abs() <= days * 0.2).mean()
            return name if spread > 0.8 else None
    return None


def trim_time(df: pl.DataFrame, time: str) -> tuple[pl.DataFrame, list[str], bool]:
    """Leave out future and stray dates, and spot a date that only ever holds a year."""
    notes: list[str] = []
    yearly_only = False
    t = df[time]
    if t.dtype == pl.Datetime or t.dtype == pl.Date:
        late = t.drop_nulls().dt.year() > NOW_YEAR
        if late.any():
            notes.append(f"{int(late.sum())} rows dated after {NOW_YEAR} were left out")
            df = df.filter(pl.col(time).is_null() | (pl.col(time).dt.year() <= NOW_YEAR))
        tt = df[time].drop_nulls()
        if len(tt) > 200:
            # A few stray dates far from the rest, such as typos, would stretch every chart.
            secs = tt.cast(pl.Datetime).dt.epoch("s")
            lo, hi = secs.quantile(0.005), secs.quantile(0.995)
            span = (secs.max() - secs.min()) or 1
            col = pl.col(time).cast(pl.Datetime).dt.epoch("s")
            before = df.height
            for keep, edge in ((col >= lo, lo - secs.min()), (col <= hi, secs.max() - hi)):
                if edge > 0.1 * span:
                    df = df.filter(pl.col(time).is_null() | keep)
            if df.height < before:
                notes.append(
                    f"{before - df.height} rows with dates far from the rest were left out"
                )
            tt = df[time].drop_nulls()
        if len(tt) and ((tt.dt.month() == 1) & (tt.dt.day() == 1)).all():
            df = df.with_columns(pl.col(time).dt.year().alias(time))
            yearly_only = True
    return df, notes, yearly_only


def plan(df: pl.DataFrame, card: DataCard) -> tuple[Plan, pl.DataFrame]:
    notes: list[str] = []
    time = card.time_column
    yearly_only = False
    if time is not None:
        df, more, yearly_only = trim_time(df, time)
        notes += more
    else:
        time = _year_column(df, card)
        yearly_only = time is not None
    has_clock = False
    if time and not yearly_only and df[time].dtype == pl.Datetime:
        t = df[time].drop_nulls()
        has_clock = (
            bool(len(t))
            and int((t.dt.hour().cast(pl.Int64) + t.dt.minute().cast(pl.Int64)).sum()) > 0
        )
    nums = [n for n in card.testable("numeric") if n != time]
    miss = {c.name: c.missing_share for c in card.columns}
    scored = sorted(((_measure_score(df, n, miss[n]), n) for n in nums), reverse=True)
    measures = [n for sc, n in scored if sc > 0]
    parts = _parts_of_totals(measures)
    measures = [n for n in measures if n not in parts] + [n for n in measures if n in parts]

    def dim_score(c) -> float:
        t = _tokens(c.name)
        if c.unique < 2 or c.unique > 60 or c.missing_share > 0.5:
            return -1
        sc = 1.0 + (3 if t & STRONG_DIMS else 2 if t & DIM_HINTS else 0) - c.missing_share
        sc -= abs(math.log(max(c.unique, 2) / 8)) * 0.3  # a handful to a few dozen groups
        return sc

    child = {b for a, b in card.dependencies}
    cands = [c for c in card.columns if c.kind == "categorical" and c.name != time]
    dims = [c.name for c in sorted(cands, key=dim_score, reverse=True) if dim_score(c) > 0]
    dims = [d for d in dims if d not in child] + [d for d in dims if d in child]

    entity = None
    for c in card.columns:
        named = c.kind in ("text", "entity", "categorical") and c.name not in (time, *dims[:1])
        if named and 8 <= c.unique <= 400 and df.height / max(c.unique, 1) >= 3:
            entity = c.name
            break

    cadence = _cadence(df[time]) if time else None
    series = None
    panel = False
    if time:
        for g in [*dims, *([entity] if entity else [])]:
            groups = df[g].n_unique()
            if groups < 2:
                continue
            per = df.select(time, g).drop_nulls()
            times = per[time].n_unique()
            if not per.height or times < 4:
                continue
            coverage = per.height / (times * groups)  # share of group and period cells filled
            if (
                per.unique().height >= 0.97 * per.height
                and coverage >= 0.6
                and per.height >= 1.8 * times
            ):
                # every group has one row per period, so the rows are parallel series
                panel = True
                if groups <= 8 and g in dims:
                    series = g
                elif entity is None:
                    entity = g
                break
    plan_ = Plan(
        time, yearly_only, has_clock, measures[:4], dims[:3], cadence, series, panel, entity, notes
    )
    return plan_, df


# ---------------------------------------------------------------- helpers


def _with_year(df: pl.DataFrame, p: Plan) -> pl.DataFrame:
    if p.yearly_only:
        return df.with_columns(pl.col(p.time).cast(pl.Int64).alias("_year"))
    return df.with_columns(
        pl.col(p.time).dt.year().alias("_year"), pl.col(p.time).dt.month().alias("_month")
    )


def _agg(name: str, add: bool) -> pl.Expr:
    return pl.col(name).sum() if add else pl.col(name).mean()


def _table(columns: list[str], rows: list[list]) -> dict:
    return {"columns": columns, "rows": rows}


def label(m: str, add: bool) -> str:
    """How a measure is named once it is added up or averaged."""
    if add:
        return m if "total" in _tokens(m) else f"total {m}"
    return f"average {m}"


def ratio_scale(m: str) -> bool:
    """Whether a percent change means something, which is not true of a temperature."""
    t = _tokens(m)
    return money_like(m) or bool(t & COUNT) or not bool(t & {"temp", "temperature", "c", "f"})


def change_text(a: float, b: float, m: str, money: bool, add: bool) -> str:
    """How a value moved from a to b, as a percent or in the measure's own units."""
    if a and (
        add
        or (ratio_scale(m) and a > 0 and b > 0 and not (_tokens(m) & {"rating", "score", "expect"}))
    ):
        ch = (b - a) / abs(a)
        return f"{'rose' if ch > 0 else 'fell'} {pct(ch)}"
    return (
        f"{'rose' if b > a else 'fell'} by {fmt(abs(b - a), money)}, from "
        f"{fmt(a, money)} to {fmt(b, money)}"
    )


def _zero_heavy(s: pl.Series) -> float:
    s = s.drop_nulls()
    return float((s == 0).mean()) if len(s) else 0.0


def _latest_comparison(dfy: pl.DataFrame, p: Plan) -> dict | None:
    """The newest period against the one before, over the same months when it is partial."""
    years = sorted(dfy["_year"].drop_nulls().unique().to_list())
    if len(years) < 2:
        return None
    last, prev = years[-1], years[-2]
    if p.yearly_only:
        return {"last": last, "prev": prev, "months": None}
    if prev != last - 1:
        return None
    months = set(dfy.filter(pl.col("_year") == last)["_month"].drop_nulls().unique().to_list())
    full = set(dfy.filter(pl.col("_year") == prev)["_month"].drop_nulls().unique().to_list())
    if len(months) < 12 and len(full) >= 11:
        if len(months) < 2:  # one month of a new year says little, so use the last full year
            if len(years) >= 3 and years[-3] == prev - 1:
                return {"last": prev, "prev": years[-3], "months": None}
            return None
        return {"last": last, "prev": prev, "months": sorted(months)}
    return {"last": last, "prev": prev, "months": None}


def _value(dfy: pl.DataFrame, cmp: dict, year: int, expr: pl.Expr):
    sub = dfy.filter(pl.col("_year") == year)
    if cmp["months"]:
        sub = sub.filter(pl.col("_month").is_in(cmp["months"]))
    return sub.select(expr).item() if sub.height else None


def _delta(dfy: pl.DataFrame, cmp: dict, expr: pl.Expr, relative: bool = True) -> dict | None:
    a, b = _value(dfy, cmp, cmp["last"], expr), _value(dfy, cmp, cmp["prev"], expr)
    if a is None or b is None or (relative and b == 0):
        return None
    if cmp["months"]:
        label_ = f"so far in {cmp['last']}, through {MONTHS[max(cmp['months']) - 1]}"
    else:
        label_ = f"vs {cmp['prev']}"
    out = {"now": a, "label": label_}
    if relative:
        out["change"] = round((a - b) / abs(b), 4)
    else:
        out["diff"] = a - b
    return out


def _spec(title: str, data: list[dict], **rest) -> dict:
    return {
        "$schema": SCHEMA,
        "width": "container",
        "height": 240,
        "data": {"values": data},
        "description": title,
        **rest,
    }


def _x_year(years: list[str] | None = None) -> dict:
    axis = {"labelAngle": 0, "labelOverlap": "greedy"}
    if years and len(years) > 14:
        step = math.ceil(len(years) / 10)
        axis["values"] = [y for i, y in enumerate(years) if i % step == 0]
    return {"field": "year", "type": "ordinal", "title": None, "sort": "ascending", "axis": axis}


# ---------------------------------------------------------------- headline numbers


def kpis(df: pl.DataFrame, p: Plan) -> list[dict]:
    out = []
    dfy = _with_year(df, p) if p.time else None
    cmp = _latest_comparison(dfy, p) if dfy is not None else None

    span = ""
    if p.time:
        t = df[p.time].drop_nulls()
        span = (
            f"{int(t.min())} to {int(t.max())}"
            if p.yearly_only
            else f"{t.min():%b %Y} to {t.max():%b %Y}"
        )
    if p.cadence or p.panel:
        beat = (
            f"One row per {p.cadence}"
            if p.cadence and not p.panel
            else "One row per group and period"
        )
        groups = p.series or p.entity
        k = {
            "label": "Records",
            "value": fmt(df.height),
            "notes": [f"{beat}, {span}" if span else beat],
        }
        if groups:
            k["notes"].append(f"{df[groups].n_unique()} {groups} values tracked side by side")
        out.append(k)
    else:
        k = {"label": "Records", "value": fmt(df.height), "notes": [span] if span else []}
        if cmp:
            d = _delta(dfy, cmp, pl.len())
            if d:
                k = {
                    "label": f"Records in {cmp['last']}",
                    "value": fmt(d["now"]),
                    "delta": d,
                    "notes": [f"{fmt(df.height)} in all, {span}"],
                }
        out.append(k)

    if p.series and p.measures:
        m = p.measures[0]
        money = money_like(m)
        last = (
            df.drop_nulls(m)
            .sort(p.time)
            .group_by(p.series, maintain_order=True)
            .agg(pl.col(m).first().alias("first"), pl.col(m).last().alias("last"))
        )
        last = last.with_columns(
            ((pl.col("last") - pl.col("first")) / pl.col("first").abs()).alias("ch")
        ).sort("last", descending=True)
        for name, first, final, ch in last.head(3).iter_rows():
            k = {
                "label": f"{name}, latest {m}",
                "value": fmt(final, money),
                "notes": [f"Started at {fmt(first, money)}"],
            }
            if ch is not None and math.isfinite(ch) and ratio_scale(m):
                k["delta"] = {"change": round(ch, 4), "label": "over the whole period"}
            out.append(k)
        return out[:4]

    for m in p.measures[:2]:
        s = df[m].drop_nulls().cast(pl.Float64)
        add = adds(p, m, df)
        money = money_like(m)
        name = label(m, add)
        k: dict = {"label": name[0].upper() + name[1:], "notes": []}
        if cmp:
            d = _delta(dfy, cmp, _agg(m, add), relative=add or ratio_scale(m))
            if d:
                k["label"] = f"{k['label']} in {cmp['last']}"
                k["value"] = fmt(d["now"], money)
                if "diff" in d:
                    d["diff_text"] = ("+" if d["diff"] >= 0 else "-") + fmt(abs(d["diff"]), money)
                k["delta"] = d
        if "value" not in k:
            k["value"] = fmt(s.sum() if add and not p.panel else s.mean(), money)
            if add and p.panel:
                k["label"] = f"Average {m} per row"
        z = _zero_heavy(s)
        if z > 0.5:
            nz = s.filter(s != 0)
            k["notes"].append(
                f"Only {pct(1 - z)} of rows have one, typically {fmt(nz.median(), money)}"
            )
        else:
            q1, med, q3 = s.quantile(0.25), s.median(), s.quantile(0.75)
            k["notes"].append(
                f"Typical row {fmt(med, money)}, middle half {fmt(q1, money)} to {fmt(q3, money)}"
            )
        out.append(k)

    if p.dims and len(out) < 4:
        d = p.dims[0]
        vc = df[d].drop_nulls().cast(pl.String).value_counts(sort=True)
        top, n = vc.row(0)
        out.append(
            {
                "label": f"Most common {d}",
                "value": str(top),
                "notes": [f"{pct(n / vc['count'].sum())} of rows, out of {vc.height} groups"],
                "text": True,
            }
        )
    return out[:4]


# ---------------------------------------------------------------- panels over time


def _yearly(df: pl.DataFrame, p: Plan, m: str | None) -> dict | None:
    dfy = _with_year(df, p)
    add = adds(p, m, df) if m else True
    expr = (_agg(m, add) if m else pl.len()).alias("value")
    g = dfy.group_by("_year").agg(expr).drop_nulls().sort("_year")
    if g.height < 3:
        return None
    long = g.height > 60  # a century of bars is unreadable, so long histories become a line
    partial = set()
    if not p.yearly_only:
        mc = dfy.group_by("_year").agg(pl.col("_month").n_unique().alias("mc"))
        full = mc["mc"].max()
        if full and full >= 11:
            partial = set(mc.filter(pl.col("mc") < full - 1)["_year"].to_list())
    rows = [{"year": str(y), "value": v, "partial": y in partial} for y, v in g.iter_rows()]
    complete = [r for r in rows if not r["partial"]]
    if len(complete) < 3:
        return None
    money = bool(m) and money_like(m)
    what = label(m, add) if m else "number of records"
    peak = max(complete, key=lambda r: r["value"])
    low = min(complete, key=lambda r: r["value"])
    a, b = complete[0], complete[-1]
    take = (
        f"The {what} peaked in {peak['year']} at {fmt(peak['value'], money)} "
        f"and was lowest in {low['year']} at {fmt(low['value'], money)}."
    )
    moved = change_text(a["value"], b["value"], m or "records", money, add)
    take += f" From {a['year']} to {b['year']} it {moved}."
    if not m:
        take = (
            take.replace("The number of records peaked", "Records peaked")
            .replace("and was lowest", "and were lowest")
            .replace(" it rose", " they rose")
            .replace(" it fell", " they fell")
        )
    if partial:
        take += (
            " A lighter column marks a year that is still partial."
            if add
            else " The newest year is still partial."
        )
    bar = add and not long
    title = (
        (f"{m[0].upper() + m[1:]}, every year" if m else "Records every year")
        if add
        else f"Average {m}, every year"
    )
    y = {"field": "value", "type": "quantitative", "title": None, "axis": AX}
    tip = [{"field": "year"}, {"field": "value", "format": ",.4~r", "title": what}]
    if bar:
        spec = _spec(
            title,
            rows,
            mark={"type": "bar", "cornerRadiusTopLeft": 3, "cornerRadiusTopRight": 3},
            encoding={
                "x": _x_year([r["year"] for r in rows]),
                "y": y,
                "tooltip": tip,
                "color": {
                    "condition": {"test": "datum.partial", "value": "@drop"},
                    "value": "@ink2",
                },
            },
        )
    else:
        y["scale"] = {"zero": False}
        spec = _spec(
            title,
            rows,
            mark={
                "type": "line",
                "color": "@keep",
                "strokeWidth": 2 if long else 2.5,
                **({} if long else {"point": {"filled": True, "color": "@keep", "size": 28}}),
            },
            encoding={"x": _x_year([r["year"] for r in rows]), "y": y, "tooltip": tip},
        )
    table = _table(
        ["Year", what[0].upper() + what[1:]], [[r["year"], fmt(r["value"], money)] for r in rows]
    )
    return {"id": f"yearly-{m}", "title": title, "takeaway": take, "spec": spec, "table": table}


def _monthly(df: pl.DataFrame, p: Plan, m: str | None) -> dict | None:
    if p.yearly_only:
        return None
    add = adds(p, m, df) if m else True
    expr = (_agg(m, add) if m else pl.len()).alias("value")
    g = (
        df.drop_nulls(p.time)
        .with_columns(pl.col(p.time).cast(pl.Date).dt.truncate("1mo").alias("month"))
        .group_by("month")
        .agg(expr, pl.len().alias("n"))
        .drop_nulls()
        .sort("month")
    )
    if g.height < 8:
        return None
    if g["n"][-1] < 0.5 * g["n"][:-1].median():  # a cut-off newest month is left out
        g = g[:-1]
    g = g.tail(480)
    rows = [{"month": d.isoformat(), "value": v} for d, v, _ in g.iter_rows()]
    money = bool(m) and money_like(m)
    what = label(m, add) if m else "records"
    hi = max(rows, key=lambda r: r["value"])
    lo = min(rows, key=lambda r: r["value"])
    mo = lambda r: f"{MONTHS[int(r['month'][5:7]) - 1]} {r['month'][:4]}"  # noqa: E731
    take = (
        f"Monthly {what} ranged from {fmt(lo['value'], money)} in {mo(lo)} "
        f"to {fmt(hi['value'], money)} in {mo(hi)}."
    )
    if not add and len(rows) >= 24:
        first = sum(r["value"] for r in rows[:12]) / 12
        last = sum(r["value"] for r in rows[-12:]) / 12
        moved = change_text(first, last, m, money, False)
        take += f" Comparing the first and last twelve months, it {moved}."
    title = f"{m[0].upper() + m[1:]}, month by month" if m else "Records, month by month"
    x = {"field": "month", "type": "temporal", "title": None}
    y = {"field": "value", "type": "quantitative", "title": None, "axis": AX}
    if not add:
        y["scale"] = {"zero": False}
    layers = []
    if add:
        layers.append(
            {
                "mark": {
                    "type": "area",
                    "color": "@keep",
                    "opacity": 0.14,
                    "interpolate": "monotone",
                },
                "encoding": {"x": x, "y": y},
            }
        )
    layers.append(
        {
            "mark": {
                "type": "line",
                "color": "@ink2",
                "strokeWidth": 1.5,
                "interpolate": "monotone",
            },
            "encoding": {
                "x": x,
                "y": y,
                "tooltip": [
                    {"field": "month", "type": "temporal", "format": "%b %Y"},
                    {"field": "value", "format": ",.4~r", "title": what},
                ],
            },
        }
    )
    layers.append(
        {
            "transform": [
                {"window": [{"op": "row_number", "as": "rn"}]},
                {"joinaggregate": [{"op": "max", "field": "rn", "as": "last"}]},
                {"filter": "datum.rn == datum.last"},
            ],
            "mark": {"type": "point", "filled": True, "color": "@keep", "size": 50},
            "encoding": {"x": x, "y": y},
        }
    )
    spec = _spec(title, rows, layer=layers)
    table = _table(
        ["Month", what[0].upper() + what[1:]], [[mo(r), fmt(r["value"], money)] for r in rows[-24:]]
    )
    return {
        "id": f"monthly-{m}",
        "title": title,
        "takeaway": take,
        "spec": spec,
        "table": table,
        "table_note": "The last 24 months.",
    }


def _series(df: pl.DataFrame, p: Plan, m: str) -> dict | None:
    """One line per group, for tables that track several things side by side."""
    g = p.series
    sub = df.select(p.time, g, m).drop_nulls().with_columns(pl.col(g).cast(pl.String))
    if p.yearly_only:
        sub = sub.rename({p.time: "t"}).with_columns(pl.col("t").cast(pl.Int64))
        xenc = {
            "field": "t",
            "type": "ordinal",
            "title": None,
            "axis": {"labelAngle": 0, "labelOverlap": "greedy"},
        }
    else:
        sub = (
            sub.with_columns(pl.col(p.time).cast(pl.Date).dt.truncate("1mo").alias("t"))
            .group_by("t", g)
            .agg(pl.col(m).mean())
            .sort("t")
        )
        sub = sub.with_columns(pl.col("t").cast(pl.String))
        xenc = {"field": "t", "type": "temporal", "title": None}
    money = money_like(m)
    ends = (
        sub.sort("t")
        .group_by(g, maintain_order=True)
        .agg(
            pl.col(m).first().alias("a"),
            pl.col(m).last().alias("b"),
            pl.col("t").first().alias("t0"),
            pl.col("t").last().alias("t1"),
        )
    )
    ends = ends.with_columns(((pl.col("b") - pl.col("a")) / pl.col("a").abs()).alias("ch"))
    rows = [{"t": t, "group": k, "value": v} for t, k, v in sub.select("t", g, m).iter_rows()]
    best = ends.sort("ch", descending=True).row(0, named=True)
    worst = ends.sort("ch").row(0, named=True)
    if ratio_scale(m):
        take = (
            f"{best[g]} grew the most, from {fmt(best['a'], money)} to "
            f"{fmt(best['b'], money)} ({'+' if best['ch'] >= 0 else '-'}{pct(best['ch'])})."
        )
        if worst[g] != best[g]:
            take += (
                f" {worst[g]} changed least, from {fmt(worst['a'], money)} "
                f"to {fmt(worst['b'], money)}."
            )
    else:
        take = f"Each line is one {g}. {best[g]} ends highest relative to where it started."
    title = f"{m[0].upper() + m[1:]} by {g} over time"
    spec = _spec(
        title,
        rows,
        height=260,
        mark={"type": "line", "strokeWidth": 2, "interpolate": "monotone"},
        encoding={
            "x": xenc,
            "y": {
                "field": "value",
                "type": "quantitative",
                "title": None,
                "axis": AX,
                "scale": {"zero": False},
            },
            "color": {
                "field": "group",
                "type": "nominal",
                "title": None,
                "scale": {"range": "@series"},
                "legend": {"orient": "top", "direction": "horizontal"},
            },
            "tooltip": [
                {"field": "group", "title": g},
                {"field": "t", "title": "when"},
                {"field": "value", "format": ",.4~r", "title": m},
            ],
        },
    )
    table = _table(
        [g, "First", "Latest", "Change"],
        [
            [
                r[g],
                fmt(r["a"], money),
                fmt(r["b"], money),
                (("+" if r["ch"] >= 0 else "-") + pct(r["ch"])) if r["ch"] is not None else "",
            ]
            for r in ends.iter_rows(named=True)
        ],
    )
    return {"id": f"series-{m}", "title": title, "takeaway": take, "spec": spec, "table": table}


def _hour(h: int) -> str:
    return "12am" if h == 0 else f"{h}am" if h < 12 else "12pm" if h == 12 else f"{h - 12}pm"


def _rhythm(df: pl.DataFrame, p: Plan, m: str | None) -> dict | None:
    """When things happen: hour by weekday for events, the shape of a typical year for levels."""
    if p.yearly_only:
        return None
    sub = df.drop_nulls(p.time)
    if p.has_clock and m is None:
        return _heat(sub, p, None)
    out = _year_profile(sub, p, m, df) if sub[p.time].dt.year().n_unique() >= 2 else None
    if out is None and p.has_clock:
        return _heat(sub, p, m)
    if out is None:
        return _week_profile(sub, p, m, df)
    return out


def _year_profile(sub: pl.DataFrame, p: Plan, m: str | None, df: pl.DataFrame) -> dict | None:
    t = pl.col(p.time)
    add = adds(p, m, df) if m else True
    money = bool(m) and money_like(m)
    expr = (_agg(m, add) if m else pl.len()).alias("value")
    g = sub.group_by(t.dt.year().alias("y"), t.dt.month().alias("mo")).agg(expr).drop_nulls()
    # Each month is set against its own year's average, so a long trend hides no season.
    g = g.with_columns((pl.col("value") - pl.col("value").mean().over("y")).alias("dev"))
    prof = (
        g.group_by("mo")
        .agg(pl.col("dev").mean(), pl.col("value").mean().alias("avg"), pl.len().alias("n"))
        .filter(pl.col("n") >= 2)
        .sort("mo")
    )
    if prof.height < 10:
        return None
    rows = [{"month": MONTHS[mo - 1], "dev": d, "up": d >= 0} for mo, d, _, _ in prof.iter_rows()]
    hi = prof.sort("dev", descending=True).row(0)
    lo = prof.sort("dev").row(0)
    swing = hi[1] - lo[1]
    what = m or "records"
    dev_var = g["dev"].var() or 0
    seasonal = g.join(prof.select("mo", pl.col("dev").alias("pm")), on="mo")["pm"].var() or 0
    if not dev_var or seasonal / dev_var < 0.25:
        take = (
            "There is little seasonal pattern. The gap between the highest "
            f"month, {MONTHS[hi[0] - 1]}, and the lowest, {MONTHS[lo[0] - 1]}, "
            f"is only {fmt(swing, money)}."
        )
    else:
        take = (
            f"In a typical year, {what} runs {fmt(hi[1], money)} above "
            f"that year's average in {MONTHS[hi[0] - 1]} and {fmt(abs(lo[1]), money)} "
            f"below it in {MONTHS[lo[0] - 1]}."
        )
    title = f"A typical year of {what}"
    spec = _spec(
        title,
        rows,
        height=200,
        mark={"type": "bar", "cornerRadius": 2},
        encoding={
            "x": {
                "field": "month",
                "type": "ordinal",
                "title": None,
                "sort": MONTHS,
                "axis": {"labelAngle": 0},
            },
            "y": {"field": "dev", "type": "quantitative", "title": None, "axis": AX},
            "color": {"condition": {"test": "datum.up", "value": "@keep"}, "value": "@lead"},
            "tooltip": [
                {"field": "month"},
                {"field": "dev", "format": "+,.3~r", "title": "vs yearly average"},
            ],
        },
    )
    table = _table(
        ["Month", "Average", "Vs yearly average"],
        [
            [MONTHS[mo - 1], fmt(avg, money), ("+" if d >= 0 else "-") + fmt(abs(d), money)]
            for mo, d, avg, _ in prof.iter_rows()
        ],
    )
    return {
        "id": "rhythm",
        "title": title,
        "takeaway": take + " Bars above the line are above the yearly average.",
        "spec": spec,
        "table": table,
    }


def _week_profile(sub: pl.DataFrame, p: Plan, m: str | None, df: pl.DataFrame) -> dict | None:
    """The average day of the week, for daily data too short to show a typical year."""
    add = adds(p, m, df) if m else True
    expr = (_agg(m, add) if m else pl.len()).alias("value")
    daily = sub.group_by(pl.col(p.time).cast(pl.Date).alias("day")).agg(expr).drop_nulls()
    if daily.height < 28:
        return None
    prof = (
        daily.group_by(pl.col("day").dt.weekday().alias("d")).agg(pl.col("value").mean()).sort("d")
    )
    if prof.height < 7:
        return None
    money = bool(m) and money_like(m)
    what = m or "records"
    rows = [{"day": DAYS[d - 1], "value": v} for d, v in prof.iter_rows()]
    hi = max(rows, key=lambda r: r["value"])
    lo = min(rows, key=lambda r: r["value"])
    take = (
        f"On an average {hi['day']}, {what} reached {fmt(hi['value'], money)}, "
        f"against {fmt(lo['value'], money)} on an average {lo['day']}."
    )
    title = f"A typical week of {what}"
    spec = _spec(
        title,
        rows,
        height=200,
        mark={"type": "bar", "cornerRadiusTopLeft": 3, "cornerRadiusTopRight": 3},
        encoding={
            "x": {"field": "day", "type": "ordinal", "title": None, "sort": DAYS},
            "y": {"field": "value", "type": "quantitative", "title": None, "axis": AX},
            "color": {"value": "@ink2"},
            "tooltip": [{"field": "day"}, {"field": "value", "format": ",.4~r", "title": what}],
        },
    )
    table = _table(["Day", what], [[r["day"], fmt(r["value"], money)] for r in rows])
    return {"id": "rhythm", "title": title, "takeaway": take, "spec": spec, "table": table}


def _heat(sub: pl.DataFrame, p: Plan, m: str | None) -> dict | None:
    """Hour by weekday, as a count of records or the average of a measure."""
    t = pl.col(p.time)
    cell = pl.len() if m is None else pl.col(m).mean()
    g = (
        sub.group_by(t.dt.weekday().alias("d"), t.dt.hour().alias("h"))
        .agg(cell.alias("value"))
        .drop_nulls()
        .sort("d", "h")
    )
    rows = [{"day": DAYS[d - 1], "hour": h, "value": v} for d, h, v in g.iter_rows()]
    top = max(rows, key=lambda r: r["value"])
    quiet = min(rows, key=lambda r: r["value"])
    unit = "records" if m is None else f"{m} on average"
    take = (
        f"The busiest hour was {top['day']} from {_hour(top['hour'])}, "
        f"with {fmt(top['value'])} {unit}. The quietest was {quiet['day']} "
        f"from {_hour(quiet['hour'])}."
    )
    title = "When records come in" if m is None else f"When {m} peaks, hour by weekday"
    spec = _spec(
        title,
        rows,
        height=190,
        mark={"type": "rect", "cornerRadius": 2},
        encoding={
            "x": {
                "field": "hour",
                "type": "ordinal",
                "title": None,
                "sort": "ascending",
                "axis": {"labelAngle": 0, "values": [0, 6, 12, 18]},
            },
            "y": {"field": "day", "type": "ordinal", "title": None, "sort": DAYS},
            "color": {
                "field": "value",
                "type": "quantitative",
                "scale": {"range": ["@soft", "@keepink"]},
                "legend": None,
            },
            "tooltip": [
                {"field": "day"},
                {"field": "hour"},
                {"field": "value", "title": unit, "format": ",.4~r"},
            ],
        },
        config={"view": {"stroke": None}},
    )
    return {
        "id": "rhythm",
        "title": title,
        "takeaway": take + " Darker cells are busier.",
        "spec": spec,
    }


# ---------------------------------------------------------------- panels across groups


def _top(df: pl.DataFrame, p: Plan, d: str, m: str | None) -> dict | None:
    sub = df.drop_nulls(d).with_columns(pl.col(d).cast(pl.String))
    if sub[d].n_unique() < 4:
        return None
    add = bool(m) and adds(p, m, df) and _zero_heavy(df[m]) < 0.97
    money = add and money_like(m)
    note = ""
    if p.panel and p.time and add:
        latest = sub[p.time].max()
        sub = sub.filter(pl.col(p.time) == latest)
        note = f" in {latest if p.yearly_only else f'{latest:%b %Y}'}"
    expr = (pl.col(m).sum() if add else pl.len()).alias("value")
    g = sub.group_by(d).agg(expr).sort("value", descending=True)
    total = g["value"].sum()
    if not total:
        return None
    prev_map: dict = {}
    cmp_label = None
    if p.time and not p.panel:
        dfy = _with_year(sub, p)
        cmp = _latest_comparison(dfy, p)
        if cmp:

            def by(year):
                s = dfy.filter(pl.col("_year") == year)
                if cmp["months"]:
                    s = s.filter(pl.col("_month").is_in(cmp["months"]))
                return dict(s.group_by(d).agg(expr).iter_rows())

            now, before = by(cmp["last"]), by(cmp["prev"])
            if sum(now.values()) and sum(before.values()):
                prev_map = {k: (now.get(k, 0), before.get(k)) for k in set(now) | set(before)}
                cmp_label = cmp["last"]
    items = []
    for name, v in g.head(10).iter_rows():
        item = {"name": name, "value": fmt(v, money), "share": v / total}
        if name in prev_map:
            a, b = prev_map[name]
            if b and b >= 20:
                item["change"] = round((a - b) / b, 4)
        items.append(item)
    what = f"{label(m, True)}{note}" if add else "rows"
    take = f"{items[0]['name']} leads with {pct(items[0]['share'])} of {what}."
    if g.height > 3:
        take += (
            f" The top three make up {pct(sum(x['share'] for x in items[:3]))}, "
            f"out of {g.height} groups."
        )
    if cmp_label and any("change" in x for x in items):
        take += f" Arrows compare {cmp_label} with the year before."
    title = f"Largest {d} by {m}{note}" if add else f"Most common {d}"
    table = _table(
        [d, what[0].upper() + what[1:], "Share"],
        [[x["name"], x["value"], pct(x["share"])] for x in items],
    )
    return {"id": f"top-{d}", "title": title, "takeaway": take, "ranked": items, "table": table}


def _distribution(df: pl.DataFrame, m: str) -> dict | None:
    s = df[m].drop_nulls().cast(pl.Float64)
    s = s.filter(s.is_finite())
    if len(s) < 20 or s.n_unique() < 5:
        return None
    money = money_like(m)
    z = _zero_heavy(s)
    view = s.filter(s != 0) if z > 0.3 else s
    if len(view) < 15:
        return None
    med, p90 = view.median(), view.quantile(0.9)
    lo, hi = view.quantile(0.005), view.quantile(0.995)
    log = False
    if view.min() > 0 and med > 0 and hi / med > 40:
        log = True  # a long tail, such as costs, reads better on a log scale
        view = view.log10()
        lo, hi = view.quantile(0.005), view.quantile(0.995)
    view = view.filter((view >= lo) & (view <= hi))
    if view.max() == view.min():
        return None
    bins = 28
    width = (view.max() - view.min()) / bins
    idx = ((view - view.min()) / width).floor().clip(0, bins - 1).cast(pl.Int64)
    cmap = dict(idx.value_counts().iter_rows())
    mid = math.log10(med) if log else med
    med_bin = min(bins - 1, max(0, int((mid - view.min()) / width)))
    edge = lambda i: view.min() + i * width  # noqa: E731
    rows = [
        {"x0": edge(i), "x1": edge(i + 1), "count": cmap.get(i, 0), "median": i == med_bin}
        for i in range(bins)
    ]
    if z > 0.3:
        take = (
            f"{pct(z)} of rows are zero. Among the rest, half are below "
            f"{fmt(med, money)} and nine in ten below {fmt(p90, money)}."
        )
    else:
        take = (
            f"Half of the rows are below {fmt(med, money)}, and nine in "
            f"ten are below {fmt(p90, money)}."
        )
    take += " The gold bar holds the median."
    if log:
        take += " The axis is logarithmic because a few very large values stretch the range."
    xaxis = AX
    if log:
        ticks = list(range(math.ceil(view.min()), math.floor(view.max()) + 1))
        xaxis = {
            "labelExpr": "replace(format(pow(10, datum.value), '~s'), 'G', 'B')",
            "values": ticks,
        }
    spec = _spec(
        f"How {m} is spread",
        rows,
        mark={"type": "bar", "binSpacing": 1, "cornerRadiusEnd": 0},
        encoding={
            "x": {
                "field": "x0",
                "type": "quantitative",
                "bin": {"binned": True},
                "title": None,
                "axis": xaxis,
            },
            "x2": {"field": "x1"},
            "y": {"field": "count", "type": "quantitative", "title": None, "axis": AX},
            "color": {"condition": {"test": "datum.median", "value": "@keep"}, "value": "@ink2"},
            "tooltip": [
                {"field": "lo", "format": ",.3~r", "title": "from"},
                {"field": "hi", "format": ",.3~r", "title": "to"},
                {"field": "count", "title": "rows"},
            ],
        },
    )
    for r in rows:
        r["lo"], r["hi"] = (10 ** r["x0"], 10 ** r["x1"]) if log else (r["x0"], r["x1"])
    return {"id": f"dist-{m}", "title": f"How {m} is spread", "takeaway": take, "spec": spec}


def _by_group(df: pl.DataFrame, d: str, m: str) -> dict | None:
    sub = df.select(d, m).drop_nulls().with_columns(pl.col(d).cast(pl.String))
    money = money_like(m)
    z = _zero_heavy(sub[m])
    if z > 0.5:  # mostly zero, so compare how often each group has a value at all
        g = (
            sub.group_by(d)
            .agg((pl.col(m) != 0).mean().alias("v"), pl.len().alias("n"))
            .filter(pl.col("n") >= 20)
        )
        stat, word, fmt_v = "share with a value", "share", (lambda v: pct(v))
    else:
        g = (
            sub.group_by(d)
            .agg(pl.col(m).median().alias("v"), pl.len().alias("n"))
            .filter(pl.col("n") >= 5)
        )
        stat, word, fmt_v = f"median {m}", "typical", (lambda v: fmt(v, money))
    g = g.sort("n", descending=True).head(12).sort("v", descending=True)
    if g.height < 2:
        return None
    overall = float((sub[m] != 0).mean()) if z > 0.5 else sub[m].median()
    rows = [
        {"group": a, "v": v, "n": n, "top": i == 0} for i, (a, v, n) in enumerate(g.iter_rows())
    ]
    a, b = rows[0], rows[-1]
    if z > 0.5:
        title = f"How often {d} has any {m}"
        take = (
            f"{a['group']} rows have a {m} {fmt_v(a['v'])} of the time, "
            f"against {fmt_v(b['v'])} for {b['group']} and {fmt_v(overall)} "
            "overall."
        )
    else:
        title = f"Typical {m} by {d}"
        take = (
            f"{a['group']} has the highest typical {m}, {fmt_v(a['v'])}, "
            f"against {fmt_v(b['v'])} for {b['group']}. The median of all "
            f"rows is {fmt_v(overall)}."
        )
    spec = _spec(
        title,
        rows,
        height=max(120, 28 * len(rows)),
        layer=[
            {
                "mark": {"type": "bar", "cornerRadiusEnd": 3, "height": {"band": 0.62}},
                "encoding": {
                    "y": {
                        "field": "group",
                        "type": "nominal",
                        "title": None,
                        "sort": {"field": "v", "order": "descending"},
                    },
                    "x": {
                        "field": "v",
                        "type": "quantitative",
                        "title": None,
                        "axis": {"format": ".0%" if z > 0.5 else "~s"},
                    },
                    "color": {
                        "condition": {"test": "datum.top", "value": "@keep"},
                        "value": "@ink2",
                    },
                    "tooltip": [
                        {"field": "group", "title": d},
                        {"field": "v", "format": ".1%" if z > 0.5 else ",.4~r", "title": stat},
                        {"field": "n", "title": "rows"},
                    ],
                },
            },
            {
                "data": {"values": [{"overall": overall}]},
                "mark": {"type": "rule", "strokeDash": [4, 4], "color": "@mute"},
                "encoding": {"x": {"field": "overall", "type": "quantitative"}},
            },
        ],
    )
    table = _table(
        [d, stat[0].upper() + stat[1:], "Rows"], [[r["group"], fmt_v(r["v"]), r["n"]] for r in rows]
    )
    return {
        "id": f"group-{d}-{m}",
        "title": title,
        "takeaway": take + " The dashed line is the figure for all rows.",
        "spec": spec,
        "table": table,
        "word": word,
    }


# ---------------------------------------------------------------- the whole dashboard


def _near_copy(df: pl.DataFrame, a: str, b: str) -> bool:
    sub = df.select(a, b).drop_nulls()
    if sub.height < 10:
        return False
    r = sub.select(pl.corr(a, b, method="spearman")).item()
    return r is not None and abs(r) > 0.98


def overview(df: pl.DataFrame, card: DataCard) -> dict:
    """Headline numbers and dashboard panels for one table."""
    p, df = plan(df, card)
    if len(p.measures) > 1 and _near_copy(df, p.measures[0], p.measures[1]):
        p.measures = [p.measures[0], *p.measures[2:]]
    m = p.measures[0] if p.measures else None
    m2 = p.measures[1] if len(p.measures) > 1 else None
    time_b: list = []
    if p.time:
        if p.series and m:
            time_b.append(lambda: _series(df, p, m))
            if m2:
                time_b.append(lambda: _series(df, p, m2))
        else:
            if not p.cadence and not p.panel:  # rows are events, so how many happen is the story
                time_b += [lambda: _yearly(df, p, None), lambda: _monthly(df, p, None)]
                if p.has_clock:
                    time_b.append(lambda: _rhythm(df, p, None))
            if m:
                time_b += [lambda: _yearly(df, p, m), lambda: _monthly(df, p, m)]
                if not adds(p, m, df) or p.cadence:
                    time_b.append(lambda: _rhythm(df, p, m))
            if m2 and not adds(p, m2, df):
                time_b.append(lambda: _yearly(df, p, m2))
    group_b: list = []
    dims = [d for d in p.dims if d != p.series]
    if dims:
        group_b.append(lambda: _top(df, p, dims[0], m))
        if m:
            group_b.append(lambda: _by_group(df, dims[0], m))
    if p.series and m:
        group_b.append(lambda: _by_group(df, p.series, m))
    if p.entity and p.entity not in p.dims and m:
        group_b.append(lambda: _top(df, p, p.entity, m))
    if m and not p.series:
        group_b.append(lambda: _distribution(df, m))
    if len(dims) > 1:
        group_b.append(lambda: _top(df, p, dims[1], m))
        if m:
            group_b.append(lambda: _by_group(df, dims[1], m))
    if dims and m2:
        group_b.append(lambda: _by_group(df, dims[0], m2))

    def build(bs: list, limit: int) -> list:
        out = []
        for b in bs:
            try:
                x = b()
            except Exception:  # noqa: BLE001 - a panel that cannot be built is left out
                x = None
            if x and x["id"] not in seen and len(out) < limit:
                seen.add(x["id"])
                out.append(x)
        return out

    seen: set = set()
    panels = build(time_b, 4)
    panels += build(group_b, 8 - len(panels))
    return {
        "time": p.time,
        "measures": p.measures,
        "dimensions": p.dims,
        "notes": p.notes or [],
        "kpis": kpis(df, p),
        "panels": panels,
    }


# ---------------------------------------------------------------- sizes of confirmed findings

STANDOUT = re.compile(r"^(.*?)=(.*) stands out")
SHIFT = re.compile(r"level shift around ([0-9-]+)")


def takeaway(kind: str, columns: list[str], note: str, df: pl.DataFrame) -> str | None:
    """One sentence that gives a confirmed finding its size, in the table's own units."""
    try:
        if kind == "correlation":
            a, b = columns
            sub = df.select(a, b).drop_nulls()
            lo_cut, hi_cut = sub[a].quantile(0.25), sub[a].quantile(0.75)
            low = sub.filter(pl.col(a) <= lo_cut)[b].median()
            high = sub.filter(pl.col(a) >= hi_cut)[b].median()
            word = "typical"
            if low == high:  # mostly zero, so medians hide the gap and averages show it
                low = sub.filter(pl.col(a) <= lo_cut)[b].mean()
                high = sub.filter(
                    pl.col(a) > max(lo_cut, sub[a].quantile(0.9) if lo_cut == hi_cut else hi_cut)
                )[b].mean()
                word = "average"
            money = money_like(b)
            text = (
                f"Rows in the top quarter of {a} have an {word} {b} of {fmt(high, money)}, "
                f"against {fmt(low, money)} in the bottom quarter."
            ).replace("an typical", "a typical")
            ta, tb = _tokens(a), _tokens(b)
            if ("total" in ta or "total" in tb) and (ta - {"total"}) & (tb - {"total"}):
                text += " One looks like a part of the other, so some of this link is built in."
            return text
        if kind == "segment":
            cat, num = columns
            m = STANDOUT.match(note)
            if not m:
                return None
            group = m.group(2)
            sub = df.select(cat, num).drop_nulls().with_columns(pl.col(cat).cast(pl.String))
            inside = sub.filter(pl.col(cat) == group)[num]
            rest = sub.filter(pl.col(cat) != group)[num]
            if not len(inside) or not len(rest):
                return None
            money = money_like(num)
            a, b = inside.mean(), rest.mean()
            text = (
                f"When {cat} is {group}, {num} averages {fmt(a, money)}, "
                f"against {fmt(b, money)} in all other rows"
            )
            if b and a > 0 and b > 0 and ratio_scale(num):
                r = a / b
                text += (
                    f", about {r:.1f} times as much"
                    if r >= 1.5
                    else f", {pct(r - 1)} {'more' if r > 1 else 'less'}"
                )
            return text + "."
        if kind in ("trend", "shift"):
            time, num = columns
            sub = df.select(time, num).drop_nulls().sort(time)
            if sub.height < 10:
                return None
            money = money_like(num)
            m = SHIFT.search(note)
            if kind == "shift" and m:
                cut = m.group(1)
                tcol = pl.col(time).cast(pl.Date).cast(pl.String)
                before = sub.filter(tcol < cut)[num].mean()
                after = sub.filter(tcol >= cut)[num].mean()
                return (
                    f"{num} averaged {fmt(before, money)} before {cut} and "
                    f"{fmt(after, money)} after it."
                )
            n = max(5, sub.height // 10)
            first, last = sub.head(n)[num].mean(), sub.tail(n)[num].mean()
            t0, t1 = sub[time][0], sub[time][-1]
            span = lambda t: f"{t:%b %Y}" if hasattr(t, "strftime") else str(t)  # noqa: E731
            return (
                f"{num} {change_text(first, last, num, money, False)} between "
                f"the earliest and latest tenth of the table, {span(t0)} "
                f"to {span(t1)}."
            )
        if kind == "association":
            a, b = columns
            sub = (
                df.select(a, b)
                .drop_nulls()
                .with_columns(pl.col(a).cast(pl.String), pl.col(b).cast(pl.String))
            )
            overall = sub.group_by(b).len().with_columns((pl.col("len") / sub.height).alias("base"))
            cells = (
                sub.group_by(a, b)
                .len()
                .with_columns((pl.col("len") / pl.col("len").sum().over(a)).alias("share"))
            )
            cells = cells.join(overall.select(b, "base"), on=b).filter(pl.col("len") >= 10)
            cells = cells.with_columns((pl.col("share") - pl.col("base")).alias("lift")).sort(
                "lift", descending=True
            )
            if not cells.height:
                return None
            r = cells.row(0, named=True)
            return (
                f"{pct(r['share'])} of rows where {a} is {r[a]} have {b} "
                f"{r[b]}, against {pct(r['base'])} across the whole table."
            )
    except Exception:  # noqa: BLE001 - a missing sentence never stops the report
        return None
    return None
