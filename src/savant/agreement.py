"""Agreement between two annotators of column roles on the real bench.

The key for each bench table lists the roles a careful analyst could defend, the first being
the one its author would pick. A second annotator labels the same columns from a profile of
the raw values alone, without seeing the key, and this module measures how far the two agree.

Role labels are skewed, with most columns a measure or a group, and under skewed prevalence
Cohen's kappa can fall far below the observed agreement (the paradoxes described by Feinstein
and Cicchetti, and discussed by Shankar and Bangdiwala 2014). So every report gives raw
agreement, Cohen's kappa and Gwet's AC1 together. Lenient agreement counts the second label
as a match when it is any role the key accepts, which is how the grader scores a plan.
Columns sit inside tables, so the interval resamples whole tables.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence

import numpy as np


def _stats(pairs: Sequence[tuple[str, str]]) -> dict:
    n = len(pairs)
    if n == 0:
        return {"n": 0, "raw": None, "kappa": None, "ac1": None}
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    cats = set(ca) | set(cb)
    pe = sum(ca[k] / n * cb[k] / n for k in cats)
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    q = len(cats)
    if q > 1:
        pi = {k: (ca[k] + cb[k]) / (2 * n) for k in cats}
        pe1 = sum(p * (1 - p) for p in pi.values()) / (q - 1)
        ac1 = (po - pe1) / (1 - pe1)
    else:
        ac1 = 1.0
    return {"n": n, "raw": round(po, 4), "kappa": round(kappa, 4), "ac1": round(ac1, 4)}


def agreement(
    key: Mapping[str, Mapping[str, str]],
    second: Mapping[str, Mapping[str, str]],
    reps: int = 2000,
    seed: int = 0,
) -> dict:
    """Strict and lenient agreement, with a 95% percentile interval over resampled tables.

    key maps table to column to accepted roles joined by |, the first being the primary one.
    second maps table to column to one role. Columns the second annotator skipped are left out
    and counted under missing.
    """
    per: dict[str, list[tuple[str, str, bool]]] = {}
    missing = 0
    for t, cols in key.items():
        rows = []
        for c, opts in cols.items():
            b = (second.get(t) or {}).get(c)
            if b is None:
                missing += 1
                continue
            ok = opts.split("|")
            rows.append((ok[0], b, b in ok))
        per[t] = rows
    tables = [t for t in per if per[t]]
    flat = [r for t in tables for r in per[t]]
    out = _stats([(a, b) for a, b, _ in flat])
    out["lenient"] = round(sum(x for *_, x in flat) / len(flat), 4) if flat else None
    # Most disagreement is over whether a column is worth keeping at all, so agreement on the
    # role is also given for the columns neither annotator would drop.
    out["kept"] = _stats([(a, b) for a, b, _ in flat if "drop" not in (a, b)])
    out["misses"] = [
        f"{t}.{c}"
        for t in tables
        for c, (a, b, x) in zip(
            [c for c in key[t] if (second.get(t) or {}).get(c) is not None], per[t], strict=True
        )
        if not x
    ]
    out["tables"] = len(tables)
    out["missing"] = missing
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {"raw": [], "kappa": [], "ac1": [], "lenient": []}
    for _ in range(reps if len(tables) > 1 else 0):
        pick = rng.choice(len(tables), len(tables), replace=True)
        rows = [r for i in pick for r in per[tables[i]]]
        s = _stats([(a, b) for a, b, _ in rows])
        for k in ("raw", "kappa", "ac1"):
            draws[k].append(s[k])
        draws["lenient"].append(sum(x for *_, x in rows) / len(rows))
    out["ci"] = {
        k: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
        for k, v in draws.items()
        if v
    }
    out["confusion"] = dict(Counter(f"{a}->{b}" for a, b, _ in flat if a != b).most_common())
    return out
