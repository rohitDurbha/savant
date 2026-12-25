"""Intervals and paired tests for the analyst benches, clustered by table.

A bench score is a mean over tasks, and tasks are not independent. On the real bench every
table appears twice, once named and once renamed, so the two tasks share a table and their
grades move together. Treating 26 tasks as 26 independent draws would make every interval too
narrow. Everything here therefore treats the table as the unit of sampling (Miller 2024,
"Adding Error Bars to Evals", arXiv 2411.00640). A task belongs to the cluster named by its id
with any trailing "-r" removed, so on the generated bench, where each task has its own table,
every task is its own cluster.

With only 13 tables, a plain cluster bootstrap and the usual cluster-robust standard error are
both known to be too optimistic (Cameron, Gelbach and Miller 2008 report standard tests
rejecting about twice as often as they should with 5 to 30 clusters). So the main interval is
a t interval on G - 1 degrees of freedom with the G / (G - 1) small-sample factor on the
clustered variance, and the percentile cluster bootstrap is reported beside it for reference.
Paired comparisons use an exact sign-flip randomization test over table-level differences,
which needs no normality and is exact for any number of tables up to 16 (2 ** 16 sign
patterns are enumerated), with a seeded Monte Carlo version beyond that.

McNemar's test is given for pass or fail outcomes such as plan validity, using the mid-p
version that Fagerland, Lydersen and Laake (2013) recommend over the exact conditional test.
It assumes independent pairs, so on the real bench it reads as a descriptive check beside the
clustered sign-flip test, which accounts for the shared tables.

Everything is deterministic for a given seed.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence

import numpy as np
from scipy import stats

LEVEL = 0.95
BOOT = 4000
EXACT_MAX = 16
FLIPS = 20000


def cluster_of(task_id: str) -> str:
    """The table a task was built from, which is its id without a trailing -r."""
    return task_id.removesuffix("-r")


def _groups(values: Sequence[float], clusters: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Per-cluster sums and sizes, in a stable order."""
    if len(values) != len(clusters):
        raise ValueError("values and clusters differ in length")
    keys = sorted(set(clusters))
    idx = {k: i for i, k in enumerate(keys)}
    sums = np.zeros(len(keys))
    sizes = np.zeros(len(keys))
    for v, c in zip(values, clusters, strict=True):
        sums[idx[c]] += float(v)
        sizes[idx[c]] += 1
    return sums, sizes


def _r(x: float | None, digits: int = 4) -> float | None:
    return None if x is None or not np.isfinite(x) else round(float(x), digits)


def _p(x: float | None) -> float | None:
    """A p value to three significant figures, so a tiny one never prints as zero."""
    return None if x is None else float(f"{x:.3g}")


def clustered_se(values: Sequence[float], clusters: Sequence[str]) -> float | None:
    """The clustered standard error of the item mean with the G / (G - 1) factor."""
    sums, sizes = _groups(values, clusters)
    g, n = len(sums), sizes.sum()
    if g < 2:
        return None
    mean = sums.sum() / n
    resid = sums - mean * sizes  # each cluster's summed deviation from the overall mean
    var = (g / (g - 1)) * float((resid**2).sum()) / n**2
    return float(np.sqrt(var))


def _boot_means(sums: np.ndarray, sizes: np.ndarray, reps: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    g = len(sums)
    pick = rng.integers(0, g, size=(reps, g))
    return sums[pick].sum(axis=1) / sizes[pick].sum(axis=1)


def mean_ci(
    values: Sequence[float],
    clusters: Sequence[str],
    level: float = LEVEL,
    reps: int = BOOT,
    seed: int = 0,
) -> dict:
    """The mean with a clustered t interval and a percentile cluster bootstrap interval."""
    values = [float(v) for v in values]
    if not values:
        return {"mean": None, "ci": None, "ci_boot": None, "se": None, "n": 0, "clusters": 0}
    sums, sizes = _groups(values, clusters)
    g, n = len(sums), int(sizes.sum())
    mean = float(sums.sum() / n)
    out = {"mean": _r(mean), "n": n, "clusters": g}
    se = clustered_se(values, clusters)
    if se is None:
        return out | {"ci": None, "ci_boot": None, "se": None}
    t = stats.t.ppf(0.5 + level / 2, g - 1)
    boots = _boot_means(sums, sizes, reps, seed)
    a = (1 - level) / 2
    return out | {
        "se": _r(se),
        "ci": [_r(mean - t * se), _r(mean + t * se)],
        "ci_boot": [_r(np.quantile(boots, a)), _r(np.quantile(boots, 1 - a))],
    }


def sign_flip_p(diffs: Sequence[float], flips: int = FLIPS, seed: int = 0) -> float | None:
    """Two-sided p for a zero mean of cluster-level differences, by flipping their signs.

    Exact when there are at most EXACT_MAX clusters. Ties at zero carry no sign and are kept.
    """
    d = np.asarray(diffs, dtype=float)
    g = len(d)
    if g == 0:
        return None
    obs = abs(d.sum())
    tol = 1e-12 * max(1.0, obs)
    if g <= EXACT_MAX:
        signs = np.array(list(itertools.product((1.0, -1.0), repeat=g)))
        tot = np.abs(signs @ d)
        return float((tot >= obs - tol).mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice((1.0, -1.0), size=(flips, g))
    hits = int((np.abs(signs @ d) >= obs - tol).sum())
    return (hits + 1) / (flips + 1)


def paired(
    a: Sequence[float],
    b: Sequence[float],
    ids: Sequence[str],
    level: float = LEVEL,
    seed: int = 0,
) -> dict:
    """A minus b on the same tasks, with a clustered interval and a sign-flip p over tables."""
    diffs = [float(x) - float(y) for x, y in zip(a, b, strict=True)]
    cl = [cluster_of(i) for i in ids]
    out = mean_ci(diffs, cl, level=level, seed=seed)
    sums, sizes = _groups(diffs, cl)
    # Each table's mean difference, so a table counts once however many tasks it has.
    out["p_sign_flip"] = _p(sign_flip_p(sums / sizes, seed=seed))
    out["tables_better"] = int((sums > 0).sum())
    out["tables_worse"] = int((sums < 0).sum())
    out["tables_tied"] = int((sums == 0).sum())
    return out


def mcnemar_midp(a: Sequence[bool], b: Sequence[bool]) -> dict:
    """McNemar's mid-p test for paired pass or fail outcomes (Fagerland et al. 2013)."""
    a = [bool(x) for x in a]
    b = [bool(x) for x in b]
    n12 = sum(x and not y for x, y in zip(a, b, strict=True))
    n21 = sum(y and not x for x, y in zip(a, b, strict=True))
    n = n12 + n21
    if n == 0:
        p = 1.0
    else:
        k = min(n12, n21)
        f = stats.binom.pmf(k, n, 0.5)
        # Two-sided exact p less the point probability, with the equal-count case as in
        # their equation 6.
        p = 1 - 0.5 * f if n12 == n21 else 2 * stats.binom.cdf(k, n, 0.5) - f
    return {
        "a_only": n12,
        "b_only": n21,
        "both": sum(x and y for x, y in zip(a, b, strict=True)),
        "p_mid": _p(min(1.0, max(0.0, p))),
    }


def rename_gap(grades: Sequence[dict], ids: Sequence[str], key: str = "overall") -> dict:
    """Named minus renamed score, a sign that a model leans on familiar column names.

    Paired by table where a table has both versions, as on the real bench. Otherwise the two
    groups are different tables, so the gap is a difference of means with a Welch interval.
    """
    named = {
        cluster_of(i): float(g[key])
        for g, i in zip(grades, ids, strict=True)
        if not i.endswith("-r")
    }
    renamed = {
        cluster_of(i): float(g[key]) for g, i in zip(grades, ids, strict=True) if i.endswith("-r")
    }
    both = sorted(set(named) & set(renamed))
    if len(both) >= 2:
        d = np.array([named[c] - renamed[c] for c in both])
        se = d.std(ddof=1) / np.sqrt(len(d))
        t = stats.t.ppf(0.5 + LEVEL / 2, len(d) - 1)
        m = float(d.mean())
        return {
            "paired": True,
            "gap": _r(m),
            "ci": [_r(m - t * se), _r(m + t * se)],
            "p_sign_flip": _p(sign_flip_p(d)),
            "tables": len(d),
        }
    x, y = np.array(list(named.values())), np.array(list(renamed.values()))
    if len(x) < 2 or len(y) < 2:
        return {"paired": False, "gap": None, "ci": None, "p_welch": None}
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    se = np.sqrt(vx + vy)
    df = (vx + vy) ** 2 / (vx**2 / (len(x) - 1) + vy**2 / (len(y) - 1)) if se > 0 else 1
    m = float(x.mean() - y.mean())
    t = stats.t.ppf(0.5 + LEVEL / 2, df)
    p = 2 * stats.t.sf(abs(m) / se, df) if se > 0 else (1.0 if m == 0 else 0.0)
    return {
        "paired": False,
        "gap": _r(m),
        "ci": [_r(m - t * se), _r(m + t * se)],
        "p_welch": _p(p),
        "named": len(x),
        "renamed": len(y),
    }


def compare(
    a: Sequence[dict],
    b: Sequence[dict],
    ids: Sequence[str],
    skills: Sequence[str],
    passed: Callable[[dict], bool] = lambda g: g["overall"] >= 0.75,
) -> dict:
    """Planner a against planner b on the same tasks, skill by skill and on pass or fail."""
    out = {"tasks": len(ids), "tables": len({cluster_of(i) for i in ids})}
    for s in (*skills, "overall"):
        out[s] = paired([g[s] for g in a], [g[s] for g in b], ids)
    out["valid"] = mcnemar_midp(
        [g.get("valid", True) for g in a], [g.get("valid", True) for g in b]
    )
    out["pass_0_75"] = mcnemar_midp([passed(g) for g in a], [passed(g) for g in b])
    return out
