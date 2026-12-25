"""Clustered intervals, sign-flip tests and McNemar's mid-p for the analyst benches."""

from __future__ import annotations

import numpy as np
import pytest

from savant.agrade import SKILLS, summarize
from savant.atasks import AnalystTask
from savant.evalstats import (
    cluster_of,
    clustered_se,
    compare,
    mcnemar_midp,
    mean_ci,
    paired,
    rename_gap,
    sign_flip_p,
)


def test_cluster_drops_only_a_trailing_rename_suffix():
    assert cluster_of("real-hotels-r") == "real-hotels"
    assert cluster_of("real-hotels") == "real-hotels"
    assert cluster_of("orders-003-r") == "orders-003"
    assert cluster_of("r-table") == "r-table"


def test_singleton_clusters_match_the_textbook_standard_error():
    rng = np.random.default_rng(1)
    x = rng.random(40)
    ids = [f"t{i}" for i in range(40)]
    assert clustered_se(x, ids) == pytest.approx(x.std(ddof=1) / np.sqrt(40))


def test_duplicated_tasks_widen_the_interval_against_naive_counting():
    rng = np.random.default_rng(2)
    x = rng.random(13)
    vals = np.repeat(x, 2)  # named and renamed scored the same, as if fully correlated
    clustered = [cluster_of(f"real-{i}{s}") for i in range(13) for s in ("", "-r")]
    naive = [f"t{i}" for i in range(26)]
    assert clustered_se(vals, clustered) > 1.3 * clustered_se(vals, naive)


def test_t_interval_is_wider_than_the_bootstrap_with_few_clusters():
    rng = np.random.default_rng(3)
    vals = rng.random(26)
    ids = [cluster_of(f"real-{i}{s}") for i in range(13) for s in ("", "-r")]
    ci = mean_ci(vals, ids)
    assert ci["clusters"] == 13 and ci["n"] == 26
    assert ci["ci"][0] < ci["mean"] < ci["ci"][1]
    assert ci["ci"][1] - ci["ci"][0] > ci["ci_boot"][1] - ci["ci_boot"][0]
    assert mean_ci(vals, ids) == ci  # seeded, so it repeats exactly


def test_sign_flip_is_exact_for_small_tables():
    assert sign_flip_p([0.1, 0.2, 0.3, 0.4, 0.5]) == pytest.approx(2 / 32)
    assert sign_flip_p([0.0, 0.0, 0.0]) == 1.0
    assert sign_flip_p([0.3, -0.3]) == 1.0


def test_sign_flip_falls_back_to_a_seeded_monte_carlo_past_sixteen_tables():
    p = sign_flip_p([0.1] * 20, flips=5000, seed=0)
    assert p == pytest.approx(1 / 5001, abs=2 / 5001)


def test_mcnemar_mid_p_matches_the_binomial_formula():
    a = [True] * 10 + [False] * 2 + [True] * 5
    b = [False] * 10 + [True] * 2 + [True] * 5
    out = mcnemar_midp(a, b)
    assert (out["a_only"], out["b_only"], out["both"]) == (10, 2, 5)
    exact = 2 * (1 + 12 + 66) / 4096
    assert out["p_mid"] == pytest.approx(exact - 66 / 4096, abs=1e-4)
    assert mcnemar_midp([True, False], [True, False])["p_mid"] == 1.0
    assert mcnemar_midp([True, False], [False, True])["p_mid"] == pytest.approx(0.75)


def test_paired_counts_each_table_once():
    ids = [f"real-{i}{s}" for i in range(6) for s in ("", "-r")]
    a = [1.0] * 12
    b = [0.5] * 12
    out = paired(a, b, ids)
    assert out["mean"] == 0.5 and out["tables_better"] == 6
    assert out["p_sign_flip"] == pytest.approx(2 / 64, rel=1e-2)


def test_rename_gap_pairs_tables_when_both_versions_exist():
    ids = [f"real-{i}{s}" for i in range(5) for s in ("", "-r")]
    grades = [{"overall": 0.8 if not i.endswith("-r") else 0.5} for i in ids]
    gap = rename_gap(grades, ids)
    assert gap["paired"] and gap["gap"] == 0.3 and gap["tables"] == 5


def test_rename_gap_is_unpaired_on_the_generated_bench():
    ids = ["a-000", "a-001-r", "a-002", "a-003-r", "a-004", "a-005-r"]
    grades = [{"overall": v} for v in (0.9, 0.4, 0.8, 0.5, 0.7, 0.6)]
    gap = rename_gap(grades, ids)
    assert not gap["paired"] and gap["gap"] == pytest.approx(0.3)
    assert gap["ci"][0] < 0.3 < gap["ci"][1]


def _grade(v: float, valid: bool = True) -> dict:
    return {s: v for s in SKILLS} | {"overall": v, "valid": valid}


def test_compare_reports_every_skill_and_both_pass_tests():
    ids = [f"real-{i}{s}" for i in range(4) for s in ("", "-r")]
    a = [_grade(0.9) for _ in ids]
    b = [_grade(0.4, valid=i % 2 == 0) for i in range(len(ids))]
    out = compare(a, b, ids, SKILLS)
    assert out["tables"] == 4 and out["tasks"] == 8
    assert all(out[s]["mean"] == 0.5 for s in (*SKILLS, "overall"))
    assert out["valid"]["a_only"] == 4 and out["pass_0_75"]["a_only"] == 8
    same = compare(a, a, ids, SKILLS)
    assert same["overall"]["p_sign_flip"] == 1.0 and same["valid"]["p_mid"] == 1.0


def test_summarize_adds_intervals_and_the_rename_gap():
    ids = [f"real-{i}{s}" for i in range(5) for s in ("", "-r")]
    tasks = [AnalystTask(i, "orders", None, {}, [], {}, {}, {}) for i in ids]
    grades = [_grade(0.2 * k % 1) for k in range(len(ids))]
    out = summarize(grades, tasks)
    assert out["all"]["overall"] == round(np.mean([g["overall"] for g in grades]), 4)
    ci = out["ci"]["all"]["overall"]
    assert ci["clusters"] == 5 and ci["ci"][0] <= out["all"]["overall"] <= ci["ci"][1]
    assert set(out["ci"]) == {"named", "renamed", "all"}
    assert out["rename_gap"]["paired"]
