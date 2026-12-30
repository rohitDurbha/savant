"""The plan steps real tables need, the real-key grader, and the bench keys themselves.

None of these tests download anything. The keys are checked for consistency, and the tables
are only read when a cached copy is already present.
"""

from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from savant.agrade import canon, grade_clean, grade_dashboard, grade_roles
from savant.atasks import AnalystTask
from savant.clean import clean
from savant.plan import execute, prepare, validate
from savant.realbench import CACHE, SPECS, _canon_opt, gold_plan, make_real_task, rename_plan


def _raw() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "yr": ["2020", "2020", "2021", "2021", None],
            "mon": ["January", "March", "Feb", "December", None],
            "day": ["5", "6", "7", "8", None],
            "left": ["Yes", "No", "No", "Yes", None],
            "price": ["10", "20", "-5", "5000", None],
            "qty": ["1", "2", "3", "4", None],
            "same": ["1", "1", "1", "1", "1"],
        }
    )


def test_steps_build_dates_flags_ranges_and_drops():
    df, _ = clean(_raw(), drop_duplicates=False)
    plan = {
        "clean": [
            {"fix": "drop_missing", "column": "qty"},
            {"fix": "make_date", "columns": ["yr", "mon", "day"], "name": "when"},
            {"fix": "flag", "column": "left", "value": "Yes"},
            {"fix": "range", "column": "price", "min": 0, "max": 1000},
            {"fix": "drop_column", "column": "same"},
        ],
        "derive": [{"name": "spend", "op": "multiply", "columns": ["price", "qty"]}],
    }
    out, notes, errs = prepare(df, plan)
    assert errs == []
    assert out.height == 4 and "same" not in out.columns
    assert out["when"].to_list() == [
        date(2020, 1, 5),
        date(2020, 3, 6),
        date(2021, 2, 7),
        date(2021, 12, 8),
    ]
    assert out["left"].to_list() == [1, 0, 0, 1]
    assert out["price"].to_list() == [10, 20, None, None]
    assert out["spend"].to_list() == [10.0, 40.0, None, None]
    assert len(notes) == 6


def test_dedupe_by_key_keeps_first_row():
    df = pl.DataFrame({"k": ["a", "a", "b"], "v": [1, 2, 3]})
    out, _, errs = prepare(df, {"clean": [{"fix": "dedupe", "key": ["k"]}]})
    assert errs == [] and out["v"].to_list() == [1, 3]


def test_validate_checks_roles_on_the_prepared_table():
    df, _ = clean(_raw(), drop_duplicates=False)
    plan = {
        "clean": [
            {"fix": "make_date", "columns": ["yr", "mon", "day"], "name": "when"},
            {"fix": "drop_column", "column": "same"},
        ],
        "derive": [{"name": "spend", "op": "multiply", "columns": ["price", "qty"]}],
        "roles": {
            "yr": "group",
            "mon": "group",
            "day": "group",
            "left": "group",
            "price": "measure_level",
            "qty": "measure_sum",
            "when": "time",
            "spend": "measure_sum",
        },
        "headline": ["spend"],
        "panels": [{"type": "trend", "measure": "spend"}],
    }
    assert validate(plan, df) == []
    bad = {**plan, "derive": [{"name": "x", "op": "power", "columns": ["price", "qty"]}]}
    assert any("op power" in e for e in validate(bad, df))
    nodate = {**plan, "clean": [{"fix": "make_date", "columns": ["left", "qty"], "name": "w"}]}
    assert any("could not read" in e for e in validate(nodate, df))


def test_canon_names_derived_metrics_by_what_they_compute():
    plan = {
        "derive": [
            {"name": "nights", "op": "add", "columns": ["wk", "we"]},
            {"name": "rev", "op": "multiply", "columns": ["nights", "adr"]},
        ]
    }
    assert canon(plan, "rev") == "multiply(add(we|wk)|adr)" or canon(plan, "rev") == (
        "multiply(adr|add(we|wk))"
    )
    assert canon(plan, None) == "rows" and canon(plan, "adr") == "adr"


def _task(**kw) -> AnalystTask:
    base = dict(
        id="real-x",
        shape="real:orders",
        table=pl.DataFrame({"a": [1]}),
        roles={"a": "measure_sum|measure_level", "b": "id|drop", "c": "group"},
        damage=[
            {"kind": "drop_missing", "column": ["a", "c"]},
            {"kind": "drop_column", "column": "b", "optional": True},
        ],
        story={"key_measure": ["a"], "top_group": ["c"], "derived": ["ratio(a|d)"]},
        forecast={},
        predict={"targets": []},
    )
    base.update(kw)
    return AnalystTask(**base)


def test_real_clean_accepts_any_listed_column_and_optional_fixes():
    t = _task()
    assert grade_clean({"clean": [{"fix": "drop_missing", "column": "c"}]}, t) == 1.0
    both = [{"fix": "drop_missing", "column": "a"}, {"fix": "drop_column", "column": "b"}]
    assert grade_clean({"clean": both}, t) == 1.0
    extra = [{"fix": "drop_missing", "column": "a"}, {"fix": "dedupe"}]
    assert grade_clean({"clean": extra}, t) == 0.5
    assert grade_clean({"clean": []}, t) == 0.0


def test_real_roles_accept_alternatives_and_drops():
    t = _task()
    plan = {
        "roles": {"a": "measure_level", "c": "entity"},
        "clean": [{"fix": "drop_column", "column": "b"}],
    }
    assert grade_roles(plan, t) == pytest.approx((1 + 1 + 0.5) / 3)


def test_real_dashboard_matches_derived_metrics_whatever_their_name():
    t = _task()
    plan = {
        "derive": [{"name": "share", "op": "ratio", "columns": ["a", "d"]}],
        "headline": ["a"],
        "panels": [{"type": "top", "group": "c", "measure": "share"}],
    }
    assert grade_dashboard(plan, t, {"panels": [{}]}) == 1.0
    renamed = {**plan, "derive": [{"name": "z", "op": "ratio", "columns": ["d", "a"]}]}
    assert grade_dashboard(renamed, t, {"panels": [{}]}) == pytest.approx(2 / 3, abs=1e-3)


def test_keys_are_consistent():
    for s in SPECS:
        gold = gold_plan(s)
        assert set(gold["roles"]) >= {c for c in s.roles if "drop" not in s.roles[c]}, s.id
        named = {c for c in s.roles} | {d["name"] for d in gold.get("derive") or []}
        named |= {x["name"] for x in gold["clean"] if x["fix"] == "make_date"}
        for p in gold["panels"]:
            assert p.get("measure") is None or p["measure"] in named, (s.id, p)
            assert p.get("group") is None or p["group"] in named, (s.id, p)
        for d in s.damage:
            cols = d["column"] if isinstance(d["column"], list) else [d["column"]]
            assert all(c is None or c in s.roles for c in cols), (s.id, d)
        if s.forecast:
            assert s.forecast["agg"] in ("sum", "mean", "count")
            assert gold.get("forecast"), s.id
        assert len(s.source.sha) == 40 and len(s.source.sha256) == 64, s.id


def test_rename_reaches_nested_derived_options():
    rn = {"adr": "col_1", "wk": "col_2", "we": "col_3"}
    assert _canon_opt("multiply(adr|add(wk|we))", rn) == "multiply(col_1|add(col_2|col_3))"
    plan = rename_plan(
        {"clean": [{"fix": "dedupe", "key": ["adr"]}], "panels": [{"type": "x", "group": "wk"}]},
        rn,
    )
    assert plan["clean"][0]["key"] == ["col_1"] and plan["panels"][0]["group"] == "col_2"


cached = pytest.mark.skipif(
    not (CACHE / "bikeshare.csv").exists(), reason="the bench tables are not cached here"
)


@cached
def test_bikeshare_gold_plan_runs_and_holds_back_the_last_quarter():
    s = next(x for x in SPECS if x.id == "bikeshare")
    t = make_real_task(s)
    assert t.forecast["holdout"].height == 92
    assert t.table.height == 731 - 92
    cleaned, _ = clean(t.table, drop_duplicates=False)
    plan = gold_plan(s)
    assert validate(plan, cleaned) == []
    r = execute(plan, t.table, cleaned=cleaned)
    assert not r["failed"] and r["forecasts"]


def test_dev_and_test_never_share_a_publisher():
    from savant.realbench import V1, split_for

    assert len({s.id for s in SPECS}) == len(SPECS)
    dev = {s.group for s in SPECS if s.split == "dev"}
    test = {s.group for s in SPECS if s.split == "test"}
    assert all(s.group for s in SPECS) and not dev & test
    for s in SPECS:
        # The first thirteen tables were read many times, so they stay dev whatever the hash.
        assert s.split == ("dev" if s.id in V1 else split_for(s.group)), s.id


def test_fresh_tables_carry_their_publication_date():
    from savant.realbench import FRESH, V1

    for s in SPECS:
        if s.id not in V1:
            assert s.published is not None, s.id
    assert sum(s.published is not None and s.published >= FRESH for s in SPECS) >= 5


def test_suite_refuses_an_unknown_split():
    from savant.realbench import make_real_suite

    with pytest.raises(ValueError):
        make_real_suite(split="holdout")


def test_split_dates_reads_numeric_months_and_year_month_pairs():
    from savant.realbench import Source, Spec, _split_dates

    raw = pl.DataFrame({"y": ["2024", "2024", None], "m": ["3", "December", "1"]})
    sp = Spec(
        "x", "monthly", Source("r", "s", "p", ""), "", {}, forecast={"split": ("parts", ["y", "m"])}
    )
    got = _split_dates(sp, raw).to_list()
    assert got == [date(2024, 3, 1), date(2024, 12, 1), None]


def test_split_dates_reads_us_style_dates_for_the_judges_table():
    from savant.realbench import Source, Spec, _split_dates

    raw = pl.DataFrame({"d": ["03/23/2012", "01/14/1880", None]})
    sp = Spec(
        "x", "events", Source("r", "s", "p", ""), "", {}, forecast={"split": ("d", "%m/%d/%Y")}
    )
    assert _split_dates(sp, raw).to_list() == [date(2012, 3, 23), date(1880, 1, 14), None]


def test_part_four_holds_fourteen_tables_with_the_hashed_split():
    from savant.realbench import split_for

    part4 = [
        "sydney_beaches",
        "netflix_movies",
        "billboard",
        "fide",
        "penguins",
        "palmtrees",
        "monsters",
        "bl_funding",
        "roundabouts",
        "nsf_terminations",
        "munros",
        "judges",
        "allrecipes",
        "agencies",
    ]
    got = {s.id: s for s in SPECS if s.id in part4}
    assert len(got) == 14 and len(SPECS) >= 49
    assert {i for i, s in got.items() if s.split == "test"} == {
        "sydney_beaches",
        "fide",
        "monsters",
    }
    assert all(s.split == split_for(s.group) for s in got.values())


def test_part_five_reaches_sixty_tables_from_three_more_collections():
    from savant.realbench import split_for

    part5 = [
        "seattle_weather",
        "taxis",
        "diamonds",
        "titanic",
        "air_passengers",
        "births",
        "bechdel",
        "marvel",
        "congress",
        "daily_show",
        "us_employment",
        "mpg",
    ]
    got = {s.id: s for s in SPECS if s.id in part5}
    assert len(got) == 12 and len(SPECS) >= 60
    assert {i for i, s in got.items() if s.split == "test"} == {"marvel", "daily_show"}
    assert all(s.split == split_for(s.group) for s in got.values())
    # The NOAA weather joins the global temperature table's group, so both stay in dev.
    assert got["seattle_weather"].group == next(x.group for x in SPECS if x.id == "global_temp")
    # Alive repeats survived as yes or no, so the titanic key requires dropping it.
    titanic = got["titanic"]
    assert any(d["column"] == ["alive"] and not d.get("optional") for d in titanic.damage)
    assert titanic.roles["alive"] == "drop"
