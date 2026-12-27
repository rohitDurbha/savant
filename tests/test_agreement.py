import pytest

from savant.agreement import _stats, agreement


def test_perfect_agreement_scores_one():
    s = _stats([("group", "group"), ("time", "time"), ("id", "id")])
    assert s["raw"] == s["kappa"] == s["ac1"] == 1.0


def test_kappa_matches_a_hand_worked_two_by_two():
    # 20 agree on a, 15 agree on b, 10 a->b, 5 b->a, so po 0.7 and pe 0.5.
    pairs = [("a", "a")] * 20 + [("b", "b")] * 15 + [("a", "b")] * 10 + [("b", "a")] * 5
    s = _stats(pairs)
    assert s["raw"] == pytest.approx(0.7)
    assert s["kappa"] == pytest.approx(0.4)
    # Gwet: pi_a = 0.55, pe = 2 * 0.55 * 0.45 = 0.495, so AC1 = 0.205 / 0.505.
    assert s["ac1"] == pytest.approx(0.205 / 0.505, abs=1e-4)


def test_ac1_stays_near_raw_agreement_under_skewed_prevalence():
    # The kappa paradox, high observed agreement with one dominant label.
    pairs = [("m", "m")] * 90 + [("m", "g")] * 5 + [("g", "m")] * 5
    s = _stats(pairs)
    assert s["raw"] == 0.9
    assert s["kappa"] < 0 < s["ac1"] and s["ac1"] > 0.85


def test_lenient_counts_any_accepted_role_and_kept_ignores_drops():
    key = {"t": {"a": "group|drop", "b": "measure_sum", "c": "text"}, "u": {"x": "time"}}
    second = {"t": {"a": "drop", "b": "measure_sum", "c": "entity"}, "u": {"x": "time"}}
    r = agreement(key, second, reps=50)
    assert r["n"] == 4 and r["raw"] == 0.5 and r["lenient"] == 0.75
    assert r["kept"]["n"] == 3 and r["misses"] == ["t.c"] and r["tables"] == 2
    assert set(r["ci"]) == {"raw", "kappa", "ac1", "lenient"}


def test_skipped_columns_count_as_missing():
    r = agreement({"t": {"a": "group", "b": "time"}}, {"t": {"a": "group"}}, reps=0)
    assert r["n"] == 1 and r["missing"] == 1
