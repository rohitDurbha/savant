"""The analyst skills: tasks with known truth, the plan, the engine that runs it and the grades."""

from __future__ import annotations

import json

from savant.agrade import grade, grade_clean, grade_roles
from savant.analyst import RulePlanner, judge, plan_run, select
from savant.atasks import SHAPES, make_analyst_suite, make_analyst_task
from savant.forecast import forecast, score_against
from savant.plan import (
    _dropped_columns,
    apply_cleaning,
    execute,
    normalize_roles,
    parse,
    rule_plan,
    validate,
)


def test_tasks_carry_truth_and_rename_hides_names():
    t = make_analyst_task("t", 11, shape="orders", rename=True)
    assert all(c.startswith("col_") for c in t.table.columns)
    assert set(t.roles) == set(t.table.columns)
    assert t.story["key_measure"] in t.table.columns
    assert t.names[t.story["key_measure"]] == "revenue"
    assert len(t.forecast["future"]) == 3


def test_every_shape_builds():
    suite = make_analyst_suite(6, 5)
    assert {t.shape for t in suite} == set(SHAPES)


def test_forecast_beats_naive_on_a_seasonal_series():
    t = make_analyst_task("f", 3, shape="panel")
    df, _ = apply_cleaning(
        t.table,
        [{"fix": "dedupe"}]
        + [
            {"fix": d["kind"], "column": d["column"], "value": d.get("value")}
            for d in t.damage
            if d["column"]
        ],
    )
    time = next(c for c, r in t.roles.items() if r == "time")
    fc = forecast(df, time, t.forecast["measure"], "sum", "month", 3)
    assert fc.method in ("seasonal_naive", "trend_season", "hw_add")
    assert fc.skill > 0.2
    assert score_against(fc, t.forecast["future"])["skill"] > 0


def test_validation_speaks_plainly():
    t = make_analyst_task("v", 4, shape="daily")
    errs = validate({"roles": {"nope": "id"}, "panels": [{"type": "pie"}]}, t.table)
    text = " ".join(errs)
    assert "not a column" in text and "pie" in text and "no role" in text


def test_parse_finds_json_inside_fences():
    plan, problem = parse('Here it is\n```json\n{"roles": {}}\n```')
    assert plan == {"roles": {}} and problem == ""


def test_rule_plan_runs_end_to_end_and_is_graded():
    t = make_analyst_task("r", 9, shape="orders")
    p = rule_plan(t.table)
    assert validate(p, t.table) == []
    res = execute(p, t.table)
    assert res["kpis"] and res["panels"]
    g = grade(p, t, res)
    assert 0 <= g["overall"] <= 1 and g["valid"]


def test_perfect_cleaning_and_roles_score_one():
    t = make_analyst_task("p", 21, shape="daily")
    fixes = [
        {"fix": "dedupe"}
        if d["kind"] == "duplicate_rows"
        else {"fix": d["kind"], "column": d["column"], "value": d.get("value")}
        for d in t.damage
    ]
    plan = {"clean": fixes, "roles": dict(t.roles)}
    assert grade_clean(plan, t) == 1.0
    assert grade_roles(plan, t) == 1.0


class Scripted:
    """A model that looks at the data, sends a broken plan, then fixes it."""

    def __init__(self, good: dict):
        self.good = good
        self.turn = 0

    def complete(self, messages):
        self.turn += 1
        if self.turn == 1:
            return '<Code>emit("rows", len(df))</Code>'
        if self.turn == 2:
            return '<Plan>{"roles": {"x": "id"}}</Plan>'
        return f"<Plan>{json.dumps(self.good)}</Plan>"


def test_loop_inspects_corrects_and_executes():
    t = make_analyst_task("l", 31, shape="panel")
    run = plan_run(t.table, Scripted(rule_plan(t.table)))
    assert run.steps and run.steps[0].ok
    assert run.errors == [] and run.result is not None
    assert any(
        "The plan has problems" in m["content"] for m in run.transcript if m["role"] == "user"
    )
    verdict = judge(run, t, keep_at=0.0)
    assert verdict["valid"]


def test_select_keeps_the_best_run_per_table():
    tasks = make_analyst_suite(3, 77)
    records = []
    for t in tasks:
        run = plan_run(t.table, RulePlanner(t.table))
        records.append(
            {
                "task": t.id,
                "plan": json.dumps(run.plan),
                "rounds": run.rounds,
                **judge(run, t, keep_at=0.0),
            }
        )
    chosen = select(records, per_table=1)
    assert len(chosen) == len({r["task"] for r in records if r["keep"]})


def test_entries_that_are_not_objects_get_a_plain_correction():
    t = make_analyst_task("s", 41, shape="orders")
    plan = rule_plan(t.table)
    plan["predict"] = ["revenue"]
    plan["clean"] = ["dedupe"]
    errs = validate(plan, t.table)
    assert any("predict must be an object" in e for e in errs)
    assert any("clean must be an object" in e for e in errs)
    g = grade({"predict": ["x"], "panels": "trend", "roles": []}, t, None)
    assert g["overall"] == 0.0 or g["overall"] >= 0


class StringsFirst:
    """A model that writes entries as plain strings, then follows the correction."""

    def __init__(self, good: dict):
        self.good = good
        self.turn = 0

    def complete(self, messages):
        self.turn += 1
        if self.turn == 1:
            bad = dict(self.good, predict=["revenue"])
            return f"<Plan>{json.dumps(bad)}</Plan>"
        return f"<Plan>{json.dumps(self.good)}</Plan>"


def test_loop_survives_string_entries_and_recovers():
    t = make_analyst_task("s2", 43, shape="orders")
    run = plan_run(t.table, StringsFirst(rule_plan(t.table)))
    assert run.errors == [] and run.result is not None


def test_common_slips_get_pointed_corrections():
    t = make_analyst_task("c", 51, shape="panel")
    plan = {
        "roles": {"time": "time"},
        "clean": [{"missing_code": {"column": "x", "value": -1}}],
        "headline": ["Sales average $152,700 per month"],
    }
    text = " ".join(validate(plan, t.table))
    assert "not a role to a column" in text
    assert "under the key fix" in text
    assert "never sentences or numbers" in text


def test_code_is_tidied_before_it_runs():
    from savant.analyst import tidy_code

    assert tidy_code("python") == "emit('note', 'empty step')"
    assert tidy_code("```python\nemit('a', 1)\n```") == "emit('a', 1)"
    assert tidy_code("python\nemit('a', 1)") == "emit('a', 1)"


def test_the_example_plan_in_the_prompt_is_valid_on_its_own_table():
    import polars as pl

    from savant.analyst import EXAMPLE

    df = pl.DataFrame(
        {
            "sale_id": [1, 2],
            "sold_on": ["2024-01-01", "2024-02-01"],
            "shop": ["a", "b"],
            "customer": ["x", "y"],
            "units": [1, 2],
            "price": [1.5, 2.5],
            "amount": [1.5, 5.0],
        }
    )
    assert validate(json.loads(json.dumps(EXAMPLE)), df) == []


def test_normalize_roles_standard_format_passes_through():
    standard = {"revenue": "measure_sum", "region": "group", "date": "time"}
    assert normalize_roles(standard) == standard


def test_normalize_roles_compact_format_expands():
    compact = {"measure_sum": ["revenue", "units"], "group": "region", "time": "date"}
    result = normalize_roles(compact)
    expected = {"revenue": "measure_sum", "units": "measure_sum", "region": "group", "date": "time"}
    assert result == expected


def test_normalize_roles_empty_and_invalid():
    assert normalize_roles({}) == {}
    assert normalize_roles(None) == {}


def test_dropped_columns_finds_drop_column_fixes():
    plan = {
        "clean": [
            {"fix": "dedupe"},
            {"fix": "drop_column", "column": "notes"},
            {"fix": "drop_column", "column": "junk"},
            {"fix": "missing_code", "column": "price", "value": -999},
        ]
    }
    assert _dropped_columns(plan) == {"notes", "junk"}
    assert _dropped_columns({}) == set()
    assert _dropped_columns({"clean": []}) == set()


def test_validate_accepts_compact_roles():
    import polars as pl

    df = pl.DataFrame(
        {
            "id": [1, 2, 3],
            "date": ["2024-01-01", "2024-02-01", "2024-03-01"],
            "region": ["A", "B", "A"],
            "revenue": [100, 200, 150],
            "units": [10, 20, 15],
        }
    )
    compact_plan = {
        "roles": {
            "id": "id",
            "time": "date",
            "group": "region",
            "measure_sum": ["revenue", "units"],
        },
        "headline": ["revenue"],
        "panels": [{"type": "top", "group": "region", "measure": "revenue"}],
    }
    errs = validate(compact_plan, df)
    assert errs == [], f"unexpected errors: {errs}"
    # After validation, roles should be normalized to column-to-role format
    assert compact_plan["roles"]["revenue"] == "measure_sum"
    assert compact_plan["roles"]["units"] == "measure_sum"


def test_validate_skips_roles_for_dropped_columns():
    import polars as pl

    df = pl.DataFrame(
        {
            "id": [1, 2],
            "notes": ["a", "a"],
            "value": [10, 20],
        }
    )
    plan = {
        "clean": [{"fix": "drop_column", "column": "notes"}],
        "roles": {"id": "id", "value": "measure_sum"},
        "headline": ["value"],
        "panels": [],
    }
    errs = validate(plan, df)
    # Should not complain about "notes" missing a role
    assert not any("notes" in e for e in errs), f"should not mention notes: {errs}"


def test_validate_error_message_lists_valid_roles():
    import polars as pl

    df = pl.DataFrame({"x": [1, 2], "y": [3, 4]})
    plan = {"roles": {"x": "banana", "y": "measure_sum"}, "headline": ["y"], "panels": []}
    errs = validate(plan, df)
    role_err = [e for e in errs if "banana" in e]
    assert role_err, "expected an error about the invented role"
    assert "valid roles are" in role_err[0]


def _schema_ok(plan, schema):
    import jsonschema

    return not list(jsonschema.Draft202012Validator(schema).iter_errors(plan))


def test_plan_schema_admits_the_rule_plan_and_refuses_invented_columns():
    from savant.clean import clean
    from savant.plan import plan_schema

    for shape in ("orders", "panel"):
        t = make_analyst_task("s", 21, shape=shape, rename=True)
        df, _ = clean(t.table, drop_duplicates=False)
        schema = plan_schema(df)
        plan = rule_plan(t.table)
        plan.setdefault("derive", [])
        assert _schema_ok(plan, schema)
        assert set(schema["properties"]["roles"]["required"]) == set(df.columns)
        bad = json.loads(json.dumps(plan))
        bad["headline"] = ["revenue_total"]
        assert not _schema_ok(bad, schema)
        bad = json.loads(json.dumps(plan))
        bad["roles"].pop(df.columns[0])
        assert not _schema_ok(bad, schema)
        bad = json.loads(json.dumps(plan))
        bad["roles"][df.columns[0]] = "measure"
        assert not _schema_ok(bad, schema)


def test_plan_schema_admits_new_columns_only_with_the_prefix():
    from savant.clean import clean
    from savant.plan import plan_schema

    t = make_analyst_task("s", 22, shape="orders")
    df, _ = clean(t.table, drop_duplicates=False)
    schema = plan_schema(df)
    num = [c for c in df.columns if df[c].dtype.is_numeric()][:2]
    plan = rule_plan(t.table)
    plan["derive"] = [{"name": "new_ratio", "op": "ratio", "columns": num}]
    plan["roles"]["new_ratio"] = "measure_level"
    plan["headline"] = ["new_ratio"]
    assert _schema_ok(plan, schema)
    plan["derive"][0]["name"] = "ratio"
    assert not _schema_ok(plan, schema)


class _JsonOnly:
    """A client that answers with bare JSON and records whether a schema was sent."""

    def __init__(self, raw):
        self.raw, self.schemas = raw, []

    def complete(self, messages, schema=None):
        self.schemas.append(schema)
        return json.dumps(rule_plan(self.raw))


def test_json_and_schema_modes_plan_in_one_reply():
    t = make_analyst_task("j", 5, shape="orders")
    for mode in ("json", "schema"):
        c = _JsonOnly(t.table)
        run = plan_run(t.table, c, mode=mode)
        assert run.plan is not None and not run.errors and run.rounds == 1
        assert (c.schemas[0] is not None) == (mode == "schema")
        assert "<Plan>" not in run.transcript[0]["content"]
        assert "new_" in run.transcript[0]["content"]


def test_schema_request_body_uses_response_format(monkeypatch):
    import io

    from savant import llm

    sent = {}

    def fake(req, timeout):
        sent.update(json.loads(req.data))
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": "{}"}}]}).encode())

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake)
    c = llm.OpenAICompatible("http://x/v1", "m")
    assert c.complete([], schema={"type": "object"}) == "{}"
    assert sent["response_format"]["json_schema"]["schema"] == {"type": "object"}
    assert "stop" not in sent
    sent.clear()
    c.complete([])
    assert "response_format" not in sent and sent["stop"]
