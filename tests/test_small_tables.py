import numpy as np
import polars as pl

from savant.clean import clean
from savant.engine import Settings, analyze
from savant.insights import leads
from savant.report_html import write_report

FAST = Settings(stability_runs=20)


def _small_linked(n: int = 300, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    return pl.DataFrame({"horsepower": x * 30 + 100, "mpg": -x * 5 + 25 + rng.normal(size=n) * 5})


def test_parsed_date_examples_are_real_values_not_digit_masks():
    df = pl.DataFrame({"day": ["2012-01-01", "2012-01-02", "03/25/2013", "2012-01-04"] * 3})
    _, report = clean(df, drop_duplicates=False)
    change = next(c for c in report.changes if c.action.startswith("parsed dates"))
    assert "9999-99-99" not in change.examples
    assert "2012-01-01" in change.examples and "03/25/2013" in change.examples


def test_small_table_keeps_strong_links_as_labeled_leads_not_insights():
    res = analyze(_small_linked(), FAST)
    assert not res.confirmed_split and not res.reported
    found = leads(res.findings)
    assert [set(i.lead.test.columns) for i in found] == [{"horsepower", "mpg"}]
    assert found[0].lead.status == "exploratory"


def test_small_table_report_shows_leads_under_their_own_heading(tmp_path):
    page = write_report(_small_linked(), tmp_path / "r.html", "small", settings=FAST).read_text()
    assert "Leads that could not be confirmed" in page
    assert "fewer than 500 rows" in page
