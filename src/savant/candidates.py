"""Cleaning fixes the engine proposes, so a planner only has to accept or reject each one.

The model used to write every cleaning step from scratch, and on real tables it almost never
did (clean 0.02 for the base model on December 13). Here the engine turns plain checks of
the values into concrete plan steps, each with the reason it was proposed. The checks read
values only, never column names, so they behave the same on renamed tables.

The checks follow the kinds of disguised missing values in FAHES (Qahtan et al., KDD 2018),
namely codes outside the range of the other values and frequent placeholder values, plus
the structural fixes the plan language has (repeated rows, constant columns, yes or no
flags, dates split across columns and rows that lack a key). A candidate is a proposal and
not a decision, because CleanML (Li et al., 2021) found that wrong cleaning, such as
duplicate removal with false positives, often hurts more than it helps.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from .clean import clean
from .plan import MONTH_NAMES, NEW_PREFIX

SENTINELS = (-999999, -99999, -9999, -999, -99, -9, -1, 999, 9999, 99999, 999999)
YES = {"yes", "y", "true", "t", "1", "pass"}
NO = {"no", "n", "false", "f", "0", "fail"}


@dataclass
class Candidate:
    step: dict
    reason: str


def _sentinel(s: pl.Series) -> tuple[float, float] | None:
    """A frequent code far outside the range of the other values, with its share."""
    vals = s.drop_nulls()
    if vals.len() < 20:
        return None
    best = None
    for code in SENTINELS:
        share = float((vals == code).mean())
        if share < 0.005:
            continue
        rest = vals.filter(vals != code)
        if rest.len() < 10:
            continue
        lo, hi = float(rest.quantile(0.01)), float(rest.quantile(0.99))
        spread = max(hi - lo, 1e-9)
        outside = code < 0 <= lo or code > hi + 2 * spread or code < lo - 2 * spread
        if outside and (best is None or share > best[1]):
            best = (code, share)
    return best


def _zero_missing(s: pl.Series) -> float | None:
    """The share of zeros when zero looks like a placeholder and not a real value.

    Two tests from FAHES. Zero is out of range when it sits well below a positive column
    (years, sizes). Zero is a frequent inlier when a column with many distinct values holds
    zero far more often than any other single value (prices, sales, rates).
    """
    vals = s.drop_nulls()
    n_zero = int((vals == 0).sum()) if vals.len() else 0
    zeros = n_zero / max(1, vals.len())
    if n_zero < 3 or zeros > 0.8:
        return None
    rest = vals.filter(vals != 0)
    if rest.len() < 10 or float(rest.min()) < 0:
        return None
    lo, hi = float(rest.quantile(0.01)), float(rest.quantile(0.99))
    if lo > 0 and lo > 0.5 * (hi - lo):
        return zeros
    top = int(rest.value_counts(sort=True).row(0)[1])
    many = rest.n_unique() >= 30
    return zeros if many and zeros <= 0.5 and n_zero >= 5 * top else None


def _yes_value(s: pl.Series) -> str | None:
    """The value that means yes in a column that only holds yes and no answers."""
    if s.dtype == pl.Boolean:
        return "true"
    if s.dtype != pl.String:
        return None
    vals = {str(v).strip() for v in s.drop_nulls().unique().to_list()}
    low = {v.lower() for v in vals}
    if len(vals) != 2 or not (low & YES and low & NO and low <= YES | NO):
        return None
    return next(v for v in vals if v.lower() in YES)


def _int_range(s: pl.Series) -> tuple[int, int, int] | None:
    if not s.dtype.is_integer() and not s.dtype.is_float():
        return None
    v = s.drop_nulls()
    if v.len() == 0 or (s.dtype.is_float() and bool((v != v.round()).any())):
        return None
    return int(v.min()), int(v.max()), v.n_unique()


def _date_parts(df: pl.DataFrame) -> list[str] | None:
    """Year, month and day columns that together name a date."""
    years, months, days = [], [], []
    for c in df.columns:
        s = df[c]
        if s.dtype == pl.String:
            low = {str(v).strip().lower() for v in s.drop_nulls().unique().to_list()}
            names = set(MONTH_NAMES) | {m[:3] for m in MONTH_NAMES}
            if low and low <= names and len(low) >= 10:
                months.append(c)
            continue
        r = _int_range(s)
        if r is None:
            continue
        lo, hi, n = r
        if lo >= 1700 and hi <= 2100 and n >= 2:
            years.append(c)
        elif lo >= 1 and hi <= 12 and n >= 10:
            months.append(c)
        elif lo >= 1 and hi <= 31 and n >= 28:
            days.append(c)
    if len(years) != 1 or len(months) != 1:
        return None
    return [years[0], months[0], *days[:1]] if len(days) == 1 else [years[0], months[0]]


def candidates(raw: pl.DataFrame) -> list[Candidate]:
    """Every fix the engine would propose for this raw table, in plan step form."""
    df, _ = clean(raw, drop_duplicates=False)
    out: list[Candidate] = []
    dupes = df.height - df.unique().height
    if dupes:
        out.append(Candidate({"fix": "dedupe"}, f"{dupes} rows repeat another row exactly"))
    for c in df.columns:
        s = df[c]
        if df.height > 1 and s.drop_nulls().n_unique() <= 1:
            out.append(
                Candidate({"fix": "drop_column", "column": c}, f"{c} holds one value on every row")
            )
            continue
        yes = _yes_value(s)
        if yes is not None:
            out.append(
                Candidate(
                    {"fix": "flag", "column": c, "value": yes},
                    f"{c} only holds yes and no answers",
                )
            )
            continue
        if s.dtype.is_numeric():
            hit = _sentinel(s)
            if hit:
                code = int(hit[0])
                out.append(
                    Candidate(
                        {"fix": "missing_code", "column": c, "value": code},
                        f"{c} holds {code} on {hit[1]:.1%} of rows, far outside its other values",
                    )
                )
            z = _zero_missing(s)
            if z:
                out.append(
                    Candidate(
                        {"fix": "zero_is_missing", "column": c},
                        f"{c} is zero on {z:.1%} of rows, far below all its other values",
                    )
                )
    parts = _date_parts(df)
    if parts:
        out.append(
            Candidate(
                {"fix": "make_date", "columns": parts, "name": f"{NEW_PREFIX}date"},
                f"{', '.join(parts)} read as year, month{' and day' if len(parts) == 3 else ''}",
            )
        )
    out += _keyless_rows(df)
    return out


def _keyless_rows(df: pl.DataFrame) -> list[Candidate]:
    """Rows that lack a value which nearly every other row has, such as total rows.

    A column qualifies when a few rows (at least three, at most 20 percent) is empty in it and
    those rows are also empty in most other columns, or the column is a text key with many
    distinct values, as country codes are where aggregate rows have none.
    """
    out = []
    width = max(1, df.width)
    for c in df.columns:
        s = df[c]
        miss = s.null_count() / max(1, df.height)
        if s.null_count() < 3 or miss > 0.2:
            continue
        gone = df.filter(pl.col(c).is_null())
        empty = gone.select(pl.sum_horizontal(pl.all().is_null())).to_series().mean() / width
        key = s.dtype == pl.String and s.n_unique() > 50
        if empty >= 0.5 or key:
            why = "mostly empty rows" if empty >= 0.5 else "rows without this key"
            out.append(
                Candidate(
                    {"fix": "drop_missing", "column": c},
                    f"{c} is empty on {miss:.1%} of rows, {why}",
                )
            )
    return out[:3]
