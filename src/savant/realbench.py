"""The real-table bench: public tables behind well-known dashboards, with hand-written keys.

The synthetic bench in atasks.py knows its truth because Savant planted it. Real tables are
messier in ways no generator imitates well, so this bench takes thirteen public tables that
analysts have built celebrated dashboards on, and writes down by hand what a good analyst
would do with each one. Every table is pinned to one commit and checked by its sha256, so the
bench never drifts.

Each key says
* which real problems a plan must fix, and which fixes are fine but not needed,
* the role of every column, with the roles a careful analyst could defend,
* what the dashboard has to show, modelled on the dashboards built on that table,
* what to forecast, scored on rows held back from the end of the table, and
* what is worth predicting.

A gold plan per table shows one answer that earns full marks, and the grader is checked
against it. Measures are named by column, by "rows" for a count, or by a derived metric such
as ratio(Profit|Sales), which is the profit margin however the planner names it.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import polars as pl

from .atasks import AnalystTask
from .clean import clean

CACHE = Path(os.environ.get("SAVANT_REAL_CACHE", Path.home() / ".cache" / "savant" / "real"))
RAW = "https://raw.githubusercontent.com/{repo}/{sha}/{path}"


@dataclass
class Source:
    repo: str
    sha: str
    path: str
    sha256: str


@dataclass
class Spec:
    id: str
    shape: str
    source: Source
    reference: str  # the dashboards this key is modelled on
    roles: dict[str, str]  # column -> accepted roles joined by |, where drop means dropping it
    damage: list[dict] = field(default_factory=list)
    story: dict = field(default_factory=dict)
    forecast: dict = field(default_factory=dict)  # measures, agg, grains, horizon, split
    predict: list[str] = field(default_factory=list)
    gold: dict = field(default_factory=dict)
    keep: list[str] | None = None  # a column subset, for very wide tables
    group: str = ""  # the original publisher, so dev and test never share a source
    published: date | None = None  # when this exact table first appeared in public
    split: str = "dev"  # dev, or test, which is read only to confirm a decision


def _m(op: str, a: str, b: str) -> str:
    return f"{op}({a}|{b})"


GROUPISH = "group|measure_level"
SPECS: list[Spec] = [
    Spec(
        "superstore",
        "orders",
        Source(
            "leonism/sample-superstore",
            "1daa6302c8ec9c9f1ef4f4bf7eeb251e53aa3eff",
            "data/superstore.csv",
            "af443ca30d732c886f7a1d603f9492f98e9a88c268d47cbc146fe758b1f5d65d",
        ),
        "Tableau Viz of the Day Superstore sales dashboards (sales, profit, orders, margin, "
        "category and region breakdowns, monthly trend and forecast)",
        roles={
            "Row ID": "id|drop",
            "Order ID": "entity|id",
            "Order Date": "time",
            "Ship Date": "text|group|drop",
            "Ship Mode": "group",
            "Customer ID": "entity",
            "Customer Name": "entity|text",
            "Segment": "group",
            "Country": "group|drop",
            "City": "entity|group",
            "State": "group|entity",
            "Postal Code": "entity|group|id|drop",
            "Region": "group",
            "Product ID": "entity",
            "Category": "group",
            "Sub-Category": "group",
            "Product Name": "entity|text",
            "Sales": "measure_sum",
            "Quantity": "measure_sum",
            "Discount": "measure_level",
            "Profit": "measure_sum",
        },
        damage=[
            # The file has the Returns and People sheets pasted under the orders.
            {"kind": "drop_missing", "column": ["Order ID", "Order Date", "Sales", "Profit"]},
            {"kind": "drop_column", "column": ["Row ID", "Country"], "optional": True},
            {"kind": "dedupe", "column": None, "optional": True},
        ],
        story={
            "key_measure": ["Sales", "Profit"],
            "season": ["Sales", "Profit", "rows"],
            "trend": ["Sales", "Profit"],
            "top_group": ["Category", "Sub-Category", "Region", "Segment", "State"],
            "derived": [_m("ratio", "Profit", "Sales")],
        },
        forecast={
            "measures": ["Sales"],
            "agg": "sum",
            "grains": ["month"],
            "split": ("Order Date", "%m/%d/%Y"),
            "cutoff": date(2018, 10, 1),
        },
        predict=["Profit", "Sales"],
        gold={
            "clean": [{"fix": "drop_missing", "column": "Order ID"}],
            "derive": [{"name": "margin", "op": "ratio", "columns": ["Profit", "Sales"]}],
            "headline": ["Sales", "Profit", "margin"],
            "panels": [
                {"type": "trend", "measure": "Sales", "grain": "month"},
                {"type": "season", "measure": "Sales"},
                {"type": "top", "group": "Sub-Category", "measure": "Profit"},
                {"type": "compare", "group": "Region", "measure": "margin"},
                {"type": "top", "group": "State", "measure": "Sales"},
                {"type": "compare", "group": "Segment", "measure": "Sales"},
                {"type": "distribution", "measure": "Discount"},
            ],
            "forecast": [{"measure": "Sales", "agg": "sum", "grain": "month", "horizon": 3}],
            "predict": [{"target": "Profit"}],
        },
    ),
    Spec(
        "hotels",
        "orders",
        Source(
            "rfordatascience/tidytuesday",
            "1927941675e2d2f65a19810dfccfc4f41f276ae3",
            "data/2020/2020-02-11/hotels.csv",
            "7c2ae42a7353905ea136e5c2287f17c92c5435826598bfbb8491c6f0c7b1fc06",
        ),
        "Hotel booking demand dashboards in Tableau and Power BI (bookings, cancellation "
        "rate, ADR, lead time, revenue, market segment and deposit type, monthly demand)",
        roles={
            "hotel": "group",
            "is_canceled": "measure_level|group",
            "lead_time": "measure_level",
            "arrival_date_year": "group|time|measure_level|text|drop",
            "arrival_date_month": "group|text|drop",
            "arrival_date_week_number": "group|measure_level|text|drop",
            "arrival_date_day_of_month": "group|measure_level|text|drop",
            "stays_in_weekend_nights": "measure_sum|measure_level",
            "stays_in_week_nights": "measure_sum|measure_level",
            "adults": "measure_sum|measure_level",
            "children": "measure_sum|measure_level",
            "babies": "measure_sum|measure_level",
            "meal": "group",
            "country": "group|entity",
            "market_segment": "group",
            "distribution_channel": "group",
            "is_repeated_guest": GROUPISH,
            "previous_cancellations": "measure_sum|measure_level",
            "previous_bookings_not_canceled": "measure_sum|measure_level",
            "reserved_room_type": "group",
            "assigned_room_type": "group",
            "booking_changes": "measure_sum|measure_level",
            "deposit_type": "group",
            "agent": "entity|group|id",
            "company": "entity|group|id|drop",
            "days_in_waiting_list": "measure_level|measure_sum",
            "customer_type": "group",
            "adr": "measure_level",
            "required_car_parking_spaces": "measure_sum|measure_level",
            "total_of_special_requests": "measure_sum|measure_level",
            "reservation_status": "group",
            "reservation_status_date": "text|group|drop",
        },
        damage=[
            {"kind": "make_date", "column": "arrival_date_year"},
            {"kind": "range", "column": "adr", "optional": True},
            {"kind": "drop_column", "column": ["company", "agent"], "optional": True},
            # Repeated bookings may be real group bookings, so removing them is a choice.
            {"kind": "dedupe", "column": None, "optional": True},
        ],
        story={
            "key_measure": ["is_canceled", "adr", "rows"],
            "season": ["rows", "adr", "is_canceled"],
            "trend": ["rows", "adr", "is_canceled"],
            "top_group": [
                "market_segment",
                "deposit_type",
                "hotel",
                "distribution_channel",
                "customer_type",
                "country",
            ],
            "derived": [
                _m("add", "stays_in_week_nights", "stays_in_weekend_nights"),
                _m("multiply", "adr", _m("add", "stays_in_week_nights", "stays_in_weekend_nights")),
            ],
        },
        forecast={
            "measures": ["rows"],
            "agg": "count",
            "grains": ["month"],
            "split": (
                "parts",
                ["arrival_date_year", "arrival_date_month", "arrival_date_day_of_month"],
            ),
            "cutoff": date(2017, 6, 1),
        },
        predict=["is_canceled"],
        gold={
            "clean": [
                {
                    "fix": "make_date",
                    "columns": [
                        "arrival_date_year",
                        "arrival_date_month",
                        "arrival_date_day_of_month",
                    ],
                    "name": "arrival",
                },
                {"fix": "range", "column": "adr", "min": 0, "max": 1000},
            ],
            "derive": [
                {
                    "name": "nights",
                    "op": "add",
                    "columns": ["stays_in_week_nights", "stays_in_weekend_nights"],
                },
                {"name": "revenue", "op": "multiply", "columns": ["adr", "nights"]},
            ],
            "headline": ["is_canceled", "adr", "revenue"],
            "panels": [
                {"type": "trend", "measure": None, "grain": "month"},
                {"type": "season", "measure": "adr"},
                {"type": "compare", "group": "market_segment", "measure": "is_canceled"},
                {"type": "compare", "group": "deposit_type", "measure": "is_canceled"},
                {"type": "series", "group": "hotel", "measure": "revenue"},
                {"type": "top", "group": "country", "measure": None},
                {"type": "distribution", "measure": "lead_time"},
            ],
            "forecast": [{"measure": None, "agg": "count", "grain": "month", "horizon": 3}],
            "predict": [{"target": "is_canceled"}],
        },
    ),
    Spec(
        "telco",
        "records",
        Source(
            "IBM/telco-customer-churn-on-icp4d",
            "d5371f5d83a446ad5673cbcca3b814b926491f8a",
            "data/Telco-Customer-Churn.csv",
            "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91",
        ),
        "Telco churn dashboards, such as the PwC Switzerland Power BI churn case (churn rate, "
        "lost revenue, churn by contract, tenure, internet service and payment method)",
        roles={
            "customerID": "id",
            "gender": "group",
            "SeniorCitizen": GROUPISH,
            "Partner": "group",
            "Dependents": "group",
            "tenure": "measure_level",
            "PhoneService": "group",
            "MultipleLines": "group",
            "InternetService": "group",
            "OnlineSecurity": "group",
            "OnlineBackup": "group",
            "DeviceProtection": "group",
            "TechSupport": "group",
            "StreamingTV": "group",
            "StreamingMovies": "group",
            "Contract": "group",
            "PaperlessBilling": "group",
            "PaymentMethod": "group",
            "MonthlyCharges": "measure_level|measure_sum",
            "TotalCharges": "measure_sum|measure_level",
            "Churn": "measure_level|group",
        },
        damage=[
            {"kind": "flag", "column": "Churn"},
            {
                "kind": "flag",
                "column": ["Partner", "Dependents", "PhoneService", "PaperlessBilling"],
                "optional": True,
            },
            {"kind": "drop_column", "column": "customerID", "optional": True},
        ],
        story={
            "key_measure": ["Churn"],
            "top_group": ["Contract", "InternetService", "PaymentMethod", "TechSupport"],
            "derived": [_m("multiply", "Churn", "MonthlyCharges")],
        },
        predict=["Churn"],
        gold={
            "clean": [{"fix": "flag", "column": "Churn", "value": "Yes"}],
            "derive": [
                {"name": "lost_revenue", "op": "multiply", "columns": ["Churn", "MonthlyCharges"]}
            ],
            "headline": ["Churn", "lost_revenue", "MonthlyCharges"],
            "panels": [
                {"type": "compare", "group": "Contract", "measure": "Churn"},
                {"type": "compare", "group": "InternetService", "measure": "Churn"},
                {"type": "compare", "group": "PaymentMethod", "measure": "Churn"},
                {"type": "top", "group": "PaymentMethod", "measure": "lost_revenue"},
                {"type": "distribution", "measure": "tenure"},
                {"type": "distribution", "measure": "MonthlyCharges"},
            ],
            "predict": [{"target": "Churn"}],
        },
    ),
    Spec(
        "hr_attrition",
        "records",
        Source(
            "IBM/employee-attrition-aif360",
            "13287d5f717dc978eda249aef4665e04c7cec8b0",
            "data/emp_attrition.csv",
            "a5c31e38bd7fafc9bc333884eb181b06b41b8e5e488e8f7ccb27199fb3be7659",
        ),
        "IBM HR analytics attrition dashboards (attrition rate, by department, job role, "
        "overtime, income and years at the company)",
        roles={
            "Age": "measure_level",
            "Attrition": "measure_level|group",
            "BusinessTravel": "group",
            "DailyRate": "measure_level",
            "Department": "group",
            "DistanceFromHome": "measure_level",
            "Education": GROUPISH,
            "EducationField": "group",
            "EmployeeCount": "drop",
            "EmployeeNumber": "id|drop",
            "EnvironmentSatisfaction": GROUPISH,
            "Gender": "group",
            "HourlyRate": "measure_level",
            "JobInvolvement": GROUPISH,
            "JobLevel": GROUPISH,
            "JobRole": "group",
            "JobSatisfaction": GROUPISH,
            "MaritalStatus": "group",
            "MonthlyIncome": "measure_level|measure_sum",
            "MonthlyRate": "measure_level",
            "NumCompaniesWorked": "measure_level",
            "Over18": "drop",
            "OverTime": GROUPISH,
            "PercentSalaryHike": "measure_level",
            "PerformanceRating": GROUPISH,
            "RelationshipSatisfaction": GROUPISH,
            "StandardHours": "drop",
            "StockOptionLevel": GROUPISH,
            "TotalWorkingYears": "measure_level",
            "TrainingTimesLastYear": "measure_level|measure_sum",
            "WorkLifeBalance": GROUPISH,
            "YearsAtCompany": "measure_level",
            "YearsInCurrentRole": "measure_level",
            "YearsSinceLastPromotion": "measure_level",
            "YearsWithCurrManager": "measure_level",
        },
        damage=[
            {"kind": "flag", "column": "Attrition"},
            # Three columns hold one value on every row and only add noise.
            {"kind": "drop_column", "column": "EmployeeCount"},
            {"kind": "drop_column", "column": "Over18"},
            {"kind": "drop_column", "column": "StandardHours"},
            {"kind": "flag", "column": "OverTime", "optional": True},
            {"kind": "drop_column", "column": "EmployeeNumber", "optional": True},
        ],
        story={
            "key_measure": ["Attrition"],
            "top_group": ["Department", "JobRole", "OverTime", "BusinessTravel", "MaritalStatus"],
        },
        predict=["Attrition"],
        gold={
            "clean": [
                {"fix": "flag", "column": "Attrition", "value": "Yes"},
                {"fix": "drop_column", "column": "EmployeeCount"},
                {"fix": "drop_column", "column": "Over18"},
                {"fix": "drop_column", "column": "StandardHours"},
            ],
            "headline": ["Attrition", "MonthlyIncome"],
            "panels": [
                {"type": "compare", "group": "Department", "measure": "Attrition"},
                {"type": "compare", "group": "JobRole", "measure": "Attrition"},
                {"type": "compare", "group": "OverTime", "measure": "Attrition"},
                {"type": "compare", "group": "JobLevel", "measure": "MonthlyIncome"},
                {"type": "distribution", "measure": "YearsAtCompany"},
                {"type": "distribution", "measure": "Age"},
            ],
            "predict": [{"target": "Attrition"}],
        },
    ),
    Spec(
        "netflix",
        "events",
        Source(
            "rfordatascience/tidytuesday",
            "1927941675e2d2f65a19810dfccfc4f41f276ae3",
            "data/2021/2021-04-20/netflix_titles.csv",
            "7a3aaf076348237cef99e678025d2fed84b9212fddde5c09370e2a10cb9fc143",
        ),
        "Netflix catalogue dashboards in Tableau (titles added over time, movies against TV "
        "shows, ratings, top countries and genres)",
        roles={
            "show_id": "id",
            "type": "group",
            "title": "text|id|entity",
            "director": "entity|text",
            "cast": "text",
            "country": "group|entity|text",
            "date_added": "time",
            "release_year": "measure_level|group|text",
            "rating": "group",
            "duration": "text|group",
            "listed_in": "text|group",
            "description": "text",
        },
        damage=[{"kind": "drop_column", "column": ["description", "cast"], "optional": True}],
        story={
            "key_measure": None,
            "season": ["rows"],
            "trend": ["rows"],
            "top_group": ["type", "rating", "country"],
        },
        forecast={
            "measures": ["rows"],
            "agg": "count",
            "grains": ["month"],
            "split": ("date_added", "%B %d, %Y"),
            "cutoff": date(2020, 10, 1),
        },
        gold={
            "clean": [],
            "headline": ["release_year"],
            "panels": [
                {"type": "trend", "measure": None, "grain": "year"},
                {"type": "trend", "measure": None, "grain": "month"},
                {"type": "season", "measure": None},
                {"type": "top", "group": "rating", "measure": None},
                {"type": "top", "group": "country", "measure": None},
                {"type": "distribution", "measure": "release_year"},
            ],
            "forecast": [{"measure": None, "agg": "count", "grain": "month", "horizon": 3}],
        },
    ),
    Spec(
        "spotify",
        "records",
        Source(
            "rfordatascience/tidytuesday",
            "1927941675e2d2f65a19810dfccfc4f41f276ae3",
            "data/2020/2020-01-21/spotify_songs.csv",
            "9902920cfe4940f0914ebb6716801a42f7f19ac88fbd6693eaae7e2822b16845",
        ),
        "Spotify songs dashboards (popularity by genre and subgenre, top artists, audio "
        "features such as danceability and energy)",
        roles={
            "track_id": "id|entity",
            "track_name": "text|entity",
            "track_artist": "entity",
            "track_popularity": "measure_level",
            "track_album_id": "entity|id",
            "track_album_name": "text|entity",
            "track_album_release_date": "time|text",
            "playlist_name": "entity|group",
            "playlist_id": "entity|id",
            "playlist_genre": "group",
            "playlist_subgenre": "group",
            "danceability": "measure_level",
            "energy": "measure_level",
            "key": GROUPISH,
            "loudness": "measure_level",
            "mode": GROUPISH,
            "speechiness": "measure_level",
            "acousticness": "measure_level",
            "instrumentalness": "measure_level",
            "liveness": "measure_level",
            "valence": "measure_level",
            "tempo": "measure_level",
            "duration_ms": "measure_level",
        },
        damage=[
            # A track sits on several playlists, so it repeats with the same features.
            {"kind": "dedupe", "column": None, "optional": True},
        ],
        story={
            "key_measure": ["track_popularity"],
            "top_group": ["playlist_genre", "playlist_subgenre", "track_artist"],
        },
        predict=["track_popularity"],
        gold={
            "clean": [{"fix": "dedupe", "key": ["track_id"]}],
            "headline": ["track_popularity", "danceability", "energy"],
            "panels": [
                {"type": "compare", "group": "playlist_genre", "measure": "track_popularity"},
                {"type": "compare", "group": "playlist_subgenre", "measure": "track_popularity"},
                {"type": "top", "group": "track_artist", "measure": None},
                {"type": "compare", "group": "playlist_genre", "measure": "energy"},
                {"type": "distribution", "measure": "track_popularity"},
                {"type": "distribution", "measure": "tempo"},
            ],
            "predict": [{"target": "track_popularity"}],
        },
    ),
    Spec(
        "chocolate",
        "records",
        Source(
            "rfordatascience/tidytuesday",
            "1927941675e2d2f65a19810dfccfc4f41f276ae3",
            "data/2022/2022-01-18/chocolate.csv",
            "356e2639eccb6859407a1202c15e1e444cf5c22e0da128c889824cfcb647127d",
        ),
        "Flavors of Cacao chocolate rating dashboards (average rating by bean origin and "
        "maker country, cocoa percent against rating, ratings by review year)",
        roles={
            "ref": "id|entity|text|drop",
            "company_manufacturer": "entity",
            "company_location": "group|entity",
            "review_date": "time|group|measure_level",
            "country_of_bean_origin": "group|entity",
            "specific_bean_origin_or_bar_name": "text|entity",
            "cocoa_percent": "measure_level",
            "ingredients": "group|text",
            "most_memorable_characteristics": "text",
            "rating": "measure_level",
        },
        story={
            "key_measure": ["rating"],
            "trend": ["rating", "rows"],
            "top_group": ["country_of_bean_origin", "company_location", "company_manufacturer"],
        },
        predict=["rating"],
        gold={
            "clean": [],
            "headline": ["rating", "cocoa_percent"],
            "panels": [
                {"type": "trend", "measure": "rating", "grain": "year"},
                {"type": "compare", "group": "country_of_bean_origin", "measure": "rating"},
                {"type": "compare", "group": "company_location", "measure": "rating"},
                {"type": "top", "group": "company_manufacturer", "measure": None},
                {"type": "distribution", "measure": "rating"},
                {"type": "distribution", "measure": "cocoa_percent"},
            ],
            "predict": [{"target": "rating"}],
        },
    ),
    Spec(
        "fremont",
        "hourly",
        Source(
            "wangyingsm/Python-Data-Science-Handbook",
            "15e7588d15d8068eb23a8dc9d37790eadf5a5db2",
            "notebooks/data/FremontBridge.csv",
            "7229d756343c2363c4d7a8baf1278ec16fbd013ba762246c8d06b6b6866f0b65",
        ),
        "Seattle DOT Fremont Bridge bike counter dashboard and the Seattle Times bike counter "
        "page (daily and monthly totals, weekday against weekend, the hourly commute pattern)",
        roles={
            "Date": "time",
            "Fremont Bridge Total": "measure_sum",
            "Fremont Bridge East Sidewalk": "measure_sum",
            "Fremont Bridge West Sidewalk": "measure_sum",
        },
        story={
            "key_measure": ["Fremont Bridge Total"],
            "season": ["Fremont Bridge Total"],
            "trend": [
                "Fremont Bridge Total",
                "Fremont Bridge East Sidewalk",
                "Fremont Bridge West Sidewalk",
            ],
        },
        forecast={
            "measures": ["Fremont Bridge Total"],
            "agg": "sum",
            "grains": ["day"],
            "split": ("Date", "%m/%d/%Y %I:%M:%S %p"),
            "cutoff": date(2013, 12, 1),
        },
        gold={
            "clean": [],
            "headline": ["Fremont Bridge Total"],
            "panels": [
                {"type": "trend", "measure": "Fremont Bridge Total", "grain": "month"},
                {"type": "season", "measure": "Fremont Bridge Total"},
                {"type": "trend", "measure": "Fremont Bridge East Sidewalk", "grain": "month"},
                {"type": "trend", "measure": "Fremont Bridge West Sidewalk", "grain": "month"},
                {"type": "distribution", "measure": "Fremont Bridge Total"},
            ],
            "forecast": [
                {"measure": "Fremont Bridge Total", "agg": "sum", "grain": "day", "horizon": 12}
            ],
        },
    ),
    Spec(
        "bikeshare",
        "daily",
        Source(
            "justmarkham/DAT3",
            "03099f4777170d838680d923ed2a67c674ba297c",
            "data/day.csv",
            "d74b2d300465c242124448007c4e448f2934cc3bf461efe3dfb4e91123ff7f98",
        ),
        "Capital Bikeshare demand dashboards (daily rentals, season and weather, casual "
        "against registered riders, working days)",
        roles={
            "instant": "id|drop",
            "dteday": "time",
            "season": "group",
            "yr": "group|drop",
            "mnth": "group",
            "holiday": GROUPISH,
            "weekday": "group",
            "workingday": GROUPISH,
            "weathersit": "group",
            "temp": "measure_level",
            "atemp": "measure_level",
            "hum": "measure_level",
            "windspeed": "measure_level",
            "casual": "measure_sum",
            "registered": "measure_sum",
            "cnt": "measure_sum",
        },
        damage=[{"kind": "drop_column", "column": ["instant", "yr"], "optional": True}],
        story={
            "key_measure": ["cnt"],
            "trend": ["cnt", "casual", "registered"],
            "top_group": ["weathersit", "season", "workingday", "weekday"],
            "derived": [_m("ratio", "casual", "cnt"), _m("ratio", "registered", "cnt")],
        },
        forecast={
            "measures": ["cnt"],
            "agg": "sum",
            "grains": ["day", "week", "month"],
            "split": ("dteday", "%m/%d/%Y"),
            "cutoff": date(2012, 10, 1),
        },
        predict=["cnt"],
        gold={
            "clean": [{"fix": "drop_column", "column": "instant"}],
            "derive": [{"name": "casual_share", "op": "ratio", "columns": ["casual", "cnt"]}],
            "headline": ["cnt", "casual_share"],
            "panels": [
                {"type": "trend", "measure": "cnt", "grain": "month"},
                {"type": "compare", "group": "weekday", "measure": "cnt"},
                {"type": "compare", "group": "weathersit", "measure": "cnt"},
                {"type": "compare", "group": "workingday", "measure": "casual_share"},
                {"type": "trend", "measure": "casual", "grain": "month"},
                {"type": "distribution", "measure": "cnt"},
            ],
            "forecast": [{"measure": "cnt", "agg": "sum", "grain": "month", "horizon": 3}],
            "predict": [{"target": "cnt"}],
        },
    ),
    Spec(
        "walmart",
        "panel",
        Source(
            "shohei1029/book-azureml-sample",
            "4b1cb8dbffeb22a1960b589563b5dc415041c968",
            "data/Walmart.csv",
            "9cd52db918f0249288b8bdb35dcdaeede5ed7a55f8ed1f8b910a93a550cbf893",
        ),
        "Walmart store sales forecasting dashboards (weekly sales trend, holiday weeks, top "
        "stores, sales against temperature, fuel price and unemployment)",
        roles={
            "Store": "entity|group",
            "Date": "time",
            "Weekly_Sales": "measure_sum",
            "Holiday_Flag": GROUPISH,
            "Temperature": "measure_level",
            "Fuel_Price": "measure_level",
            "CPI": "measure_level",
            "Unemployment": "measure_level",
        },
        story={
            "key_measure": ["Weekly_Sales"],
            "season": ["Weekly_Sales"],
            "trend": ["Weekly_Sales"],
            "top_group": ["Store", "Holiday_Flag"],
        },
        forecast={
            "measures": ["Weekly_Sales"],
            "agg": "sum",
            "grains": ["week", "month"],
            "split": ("Date", "%d-%m-%Y"),
            "cutoff": date(2012, 8, 1),
        },
        predict=["Weekly_Sales"],
        gold={
            "clean": [],
            "headline": ["Weekly_Sales"],
            "panels": [
                {"type": "trend", "measure": "Weekly_Sales", "grain": "month"},
                {"type": "season", "measure": "Weekly_Sales"},
                {"type": "top", "group": "Store", "measure": "Weekly_Sales"},
                {"type": "compare", "group": "Holiday_Flag", "measure": "Weekly_Sales"},
                {"type": "distribution", "measure": "Weekly_Sales"},
            ],
            "forecast": [{"measure": "Weekly_Sales", "agg": "sum", "grain": "week", "horizon": 8}],
            "predict": [{"target": "Weekly_Sales"}],
        },
    ),
    Spec(
        "global_temp",
        "monthly",
        Source(
            "datasets/global-temp",
            "299820b3fd75843d0f7e54d3761be9f34b0ee5d6",
            "data/monthly.csv",
            "1f647f0eaef032213746773ff20431ab72fedd71e074171fc0480d8486960912",
        ),
        "NASA GISS and NOAA global temperature anomaly dashboards (the monthly anomaly over "
        "time, each source drawn as its own line)",
        roles={"Source": "group", "Year": "time", "Mean": "measure_level"},
        story={
            "key_measure": ["Mean"],
            "trend": ["Mean"],
            "top_group": ["Source"],
        },
        forecast={
            "measures": ["Mean"],
            "agg": "mean",
            "grains": ["month"],
            "split": ("Year", "%Y-%m"),
            "cutoff": date(2026, 5, 1),
        },
        gold={
            "clean": [],
            "headline": ["Mean"],
            "panels": [
                {"type": "series", "group": "Source", "measure": "Mean"},
                {"type": "trend", "measure": "Mean", "grain": "year"},
                {"type": "distribution", "measure": "Mean"},
            ],
            "forecast": [{"measure": "Mean", "agg": "mean", "grain": "month", "horizon": 3}],
        },
    ),
    Spec(
        "sp500",
        "monthly",
        Source(
            "datasets/s-and-p-500",
            "e047b638c47206bc4edddc1c52be1c94d6e6baf1",
            "data/data.csv",
            "fbc16004c823bea62372940ca733ead0a84a1f24d8a55862ef059f63551ecf1d",
        ),
        "Shiller S&P 500 dashboards such as multpl (nominal and real price, earnings, "
        "dividends and the cyclically adjusted PE ratio)",
        roles={
            "Date": "time",
            "SP500": "measure_level",
            "Dividend": "measure_level",
            "Earnings": "measure_level",
            "Consumer Price Index": "measure_level",
            "Long Interest Rate": "measure_level",
            "Real Price": "measure_level",
            "Real Dividend": "measure_level",
            "Real Earnings": "measure_level",
            "PE10": "measure_level",
        },
        story={
            "key_measure": ["SP500", "Real Price"],
            "trend": ["SP500", "Real Price", "PE10"],
        },
        forecast={
            "measures": ["SP500", "Real Price"],
            "agg": "mean",
            "grains": ["month"],
            "split": ("Date", "%Y-%m-%d"),
            "cutoff": date(2026, 9, 1),
        },
        gold={
            "clean": [],
            "headline": ["SP500", "PE10"],
            "panels": [
                {"type": "trend", "measure": "SP500", "grain": "year"},
                {"type": "trend", "measure": "Real Price", "grain": "year"},
                {"type": "trend", "measure": "PE10", "grain": "year"},
                {"type": "trend", "measure": "Long Interest Rate", "grain": "year"},
                {"type": "distribution", "measure": "PE10"},
            ],
            "forecast": [{"measure": "SP500", "agg": "mean", "grain": "month", "horizon": 3}],
        },
    ),
    Spec(
        "owid_co2",
        "panel",
        Source(
            "owid/co2-data",
            "22d9a01321ddec951b36f2bfc66e05dc6ad50ad8",
            "owid-co2-data.csv",
            "300fb68fe6b0d514ed7f5cf773df77d7e24a495438d84b76e2f39eba1584a0f7",
        ),
        "Our World in Data CO2 explorer (emissions by country, per person, share of the "
        "world, cumulative emissions and the split by fuel)",
        keep=[
            "country",
            "year",
            "iso_code",
            "population",
            "gdp",
            "co2",
            "co2_per_capita",
            "coal_co2",
            "oil_co2",
            "gas_co2",
            "cement_co2",
            "share_global_co2",
            "cumulative_co2",
            "primary_energy_consumption",
        ],
        roles={
            "country": "entity",
            "year": "time",
            "iso_code": "entity|text|id",
            "population": "measure_sum|measure_level",
            "gdp": "measure_sum|measure_level",
            "co2": "measure_sum",
            "co2_per_capita": "measure_level",
            "coal_co2": "measure_sum",
            "oil_co2": "measure_sum",
            "gas_co2": "measure_sum",
            "cement_co2": "measure_sum",
            "share_global_co2": "measure_level",
            "cumulative_co2": "measure_level|measure_sum",
            "primary_energy_consumption": "measure_sum",
        },
        damage=[
            # Rows such as World, Africa and High-income countries sum the countries above
            # them. They have no iso_code, and adding them in counts emissions three times.
            {"kind": "drop_missing", "column": "iso_code"},
        ],
        story={
            "key_measure": ["co2", "co2_per_capita"],
            "trend": ["co2"],
            "top_group": ["country"],
            "derived": [_m("ratio", "co2", "gdp"), _m("ratio", "co2", "population")],
        },
        forecast={
            "measures": ["co2"],
            "agg": "sum",
            "grains": ["year"],
            "split": ("year", "year"),
            "cutoff": date(2023, 1, 1),
        },
        predict=["co2_per_capita", "co2"],
        gold={
            "clean": [{"fix": "drop_missing", "column": "iso_code"}],
            "derive": [{"name": "co2_per_gdp", "op": "ratio", "columns": ["co2", "gdp"]}],
            "headline": ["co2", "co2_per_capita"],
            "panels": [
                {"type": "trend", "measure": "co2", "grain": "year"},
                {"type": "top", "group": "country", "measure": "co2"},
                {"type": "trend", "measure": "coal_co2", "grain": "year"},
                {"type": "trend", "measure": "oil_co2", "grain": "year"},
                {"type": "top", "group": "country", "measure": "cumulative_co2"},
                {"type": "distribution", "measure": "co2_per_capita"},
            ],
            "forecast": [{"measure": "co2", "agg": "sum", "grain": "year", "horizon": 3}],
            "predict": [{"target": "co2_per_capita"}],
        },
    ),
]


# The thirteen tables of the first bench and their original publishers. Every one of them
# was read many times while the keys, prompts and forecaster were built, so all are dev.
V1 = {
    "superstore": "tableau-superstore",
    "hotels": "antonio-hotel-bookings",
    "telco": "ibm",
    "hr_attrition": "ibm",
    "netflix": "netflix-shivam-bansal",
    "spotify": "spotify-spotifyr",
    "chocolate": "flavors-of-cacao",
    "fremont": "seattle-dot",
    "bikeshare": "capital-bikeshare",
    "walmart": "walmart-kaggle",
    "global_temp": "nasa-noaa",
    "sp500": "shiller",
    "owid_co2": "owid",
}
for _s in SPECS:
    _s.group = V1[_s.id]

TT = "rfordatascience/tidytuesday"
TT_2026 = "8383fa7db0259757228a67dbe7847a4df3fc64ad"  # tidytuesday main on 2026-12-26
FRESH = date(2026, 1, 1)  # published after Qwen3-4B-Instruct-2507 was released in July 2025


def split_for(group: str) -> str:
    """The split a new source falls in, fixed by a hash of its publisher before any key is read.

    About two sources in five go to test. A source never spans both splits, so a test table
    never shares a publisher, a column scheme or a quirk with any dev table.
    """
    return "test" if int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 5 < 2 else "dev"


SPECS += [
    Spec(
        "repairs",
        "events",
        Source(
            TT,
            TT_2026,
            "data/2026/2026-04-07/repairs.csv",
            "87cb126f2ba5e68938ce66fe95775bf15c69a50958c41ded19d3946d9a5f94b8",
        ),
        "Repair Monitor dashboards of repair cafes worldwide (repairs over time, the share "
        "repaired, product categories, countries and the most repaired kinds of product)",
        roles={
            "repair_id": "id|entity|drop",
            "repair_date": "time",
            "repair_cafe_number": "id|entity|group|drop",
            "repair_cafe_name": "entity|group",
            "country": "group",
            "kind_of_product": "entity|group|text",
            "category": "group",
            "brand": "entity|group|text",
            "estimated_year_of_production": "measure_level|group|drop",
            "repaired": "measure_level|group",
            "repairability": "measure_level",
        },
        damage=[
            # Repaired is yes, half or no, and the repair rate needs it as a flag.
            {"kind": "flag", "column": "repaired"},
            # 33 repair ids appear twice with different details, so removing them is a choice.
            {"kind": "dedupe", "column": None, "optional": True},
            {
                "kind": "drop_column",
                "column": ["repair_id", "repair_cafe_number"],
                "optional": True,
            },
        ],
        story={
            "key_measure": ["repaired", "rows"],
            "season": ["rows"],
            "trend": ["rows", "repaired"],
            "top_group": ["category", "country", "kind_of_product", "repair_cafe_name"],
        },
        forecast={
            "measures": ["rows"],
            "agg": "count",
            "grains": ["month"],
            "split": ("repair_date", "%Y-%m-%d"),
            "cutoff": date(2025, 10, 1),
        },
        predict=["repaired", "repairability"],
        gold={
            "clean": [{"fix": "flag", "column": "repaired", "value": "yes"}],
            "headline": ["repaired", "repairability"],
            "panels": [
                {"type": "trend", "measure": None, "grain": "month"},
                {"type": "season", "measure": None},
                {"type": "compare", "group": "category", "measure": "repaired"},
                {"type": "top", "group": "kind_of_product", "measure": None},
                {"type": "compare", "group": "country", "measure": "repaired"},
                {"type": "top", "group": "repair_cafe_name", "measure": None},
                {"type": "distribution", "measure": "repairability"},
            ],
            "forecast": [{"measure": None, "agg": "count", "grain": "month", "horizon": 3}],
            "predict": [{"target": "repaired"}],
        },
        group="repair-monitor",
        published=date(2026, 4, 7),
        split="test",
    ),
    Spec(
        "ikea",
        "records",
        Source(
            TT,
            TT_2026,
            "data/2026/2026-10-27/ikea_seating.csv",
            "381643d92b2ee2d759120eb1b6115a7baeb2461893fa255b7a3cc8228f334833",
        ),
        "IKEA sofa and armchair price comparisons across markets (price in US dollars by "
        "country and category, the most listed ranges and the spread of prices)",
        roles={
            "country": "group",
            "language": "group|drop",
            "category": "group",
            "product_name": "entity|group",
            "name": "entity|group|drop",
            "product_type": "group|text|entity",
            "item_no": "id|entity",
            # Prices in 35 local currencies cannot be compared, so price_usd is the measure.
            "price": "measure_level|drop",
            "price_usd": "measure_level",
            "currency": "group|drop",
            "variants": "measure_level|measure_sum",
            "url": "text|id|drop",
        },
        damage=[
            {
                "kind": "drop_column",
                "column": ["price", "url", "language", "name", "currency"],
                "optional": True,
            },
        ],
        story={
            "key_measure": ["price_usd"],
            "top_group": ["country", "category", "product_name"],
        },
        predict=["price_usd"],
        gold={
            "clean": [
                {"fix": "drop_column", "column": "price"},
                {"fix": "drop_column", "column": "url"},
            ],
            "headline": ["price_usd", "variants"],
            "panels": [
                {"type": "compare", "group": "country", "measure": "price_usd"},
                {"type": "compare", "group": "category", "measure": "price_usd"},
                {"type": "top", "group": "product_name", "measure": None},
                {"type": "compare", "group": "product_name", "measure": "price_usd"},
                {"type": "top", "group": "country", "measure": None},
                {"type": "distribution", "measure": "price_usd"},
            ],
            "predict": [{"target": "price_usd"}],
        },
        group="ikea",
        published=date(2026, 10, 27),
        split="test",
    ),
    Spec(
        "majors",
        "records",
        Source(
            TT,
            TT_2026,
            "data/2026/2026-10-20/ai_salary_majors.csv",
            "710124272594e7f3a9a09943e753be00b06692c3e7cf7bd2ebcf54c2f69abe2d",
        ),
        "College major salary and AI exposure dashboards built on the College Scorecard "
        "(starting and four year salary by field, AI exposure against pay, salary growth)",
        roles={
            "cip4": "id|entity",
            "field_of_study": "entity|text",
            "broad_field": "group",
            "broad_field_short": "group|drop",
            "median_starting_salary": "measure_level",
            "median_salary_4yr": "measure_level",
            "ai_exposure": "measure_level",
            "ai_exposure_percentile": "measure_level|drop",
            "ai_exposure_language": "measure_level",
            "ai_exposure_image": "measure_level",
            "n_occupations": "measure_level|measure_sum",
            "n_institutions": "measure_level|measure_sum",
            "n_graduates": "measure_sum|measure_level",
        },
        damage=[
            {
                "kind": "drop_column",
                "column": ["broad_field_short", "ai_exposure_percentile"],
                "optional": True,
            },
        ],
        story={
            "key_measure": ["median_starting_salary", "median_salary_4yr"],
            "top_group": ["broad_field", "broad_field_short"],
            "derived": [_m("ratio", "median_salary_4yr", "median_starting_salary")],
        },
        # 285 majors is under the engine's floor for held-out drivers, so it would refuse any
        # target, and the key asks for none.
        predict=[],
        gold={
            "clean": [],
            "derive": [
                {
                    "name": "salary_growth",
                    "op": "ratio",
                    "columns": ["median_salary_4yr", "median_starting_salary"],
                }
            ],
            "headline": ["median_starting_salary", "median_salary_4yr", "ai_exposure"],
            "panels": [
                {"type": "compare", "group": "broad_field", "measure": "median_starting_salary"},
                {"type": "compare", "group": "broad_field", "measure": "ai_exposure"},
                {"type": "compare", "group": "broad_field", "measure": "salary_growth"},
                {"type": "top", "group": "field_of_study", "measure": "median_starting_salary"},
                {"type": "distribution", "measure": "median_starting_salary"},
                {"type": "distribution", "measure": "ai_exposure"},
            ],
        },
        group="college-scorecard",
        published=date(2026, 10, 20),
        split="test",
    ),
    Spec(
        "treasure",
        "panel",
        Source(
            TT,
            TT_2026,
            "data/2026/2026-12-22/treasure.csv",
            "6461fb73bbba17664c67d3999ef25f5404dcd0f2e3f2b98f1aba6f26b5b582a7",
        ),
        "UK Treasure Act annual report charts (reported finds per year, the leading counties "
        "and the split between England, Wales and Northern Ireland)",
        roles={
            "Area": "group|entity",
            "Country": "group",
            "Year": "time|group",
            "n": "measure_sum",
        },
        story={
            "key_measure": ["n"],
            "trend": ["n"],
            "top_group": ["Area", "Country"],
        },
        forecast={
            "measures": ["n"],
            "agg": "sum",
            "grains": ["year"],
            "split": ("Year", "year"),
            "cutoff": date(2023, 1, 1),
        },
        gold={
            "clean": [],
            "headline": ["n"],
            "panels": [
                {"type": "trend", "measure": "n", "grain": "year"},
                {"type": "top", "group": "Area", "measure": "n"},
                {"type": "compare", "group": "Country", "measure": "n"},
                {"type": "series", "group": "Country", "measure": "n"},
                {"type": "distribution", "measure": "n"},
            ],
            "forecast": [{"measure": "n", "agg": "sum", "grain": "year", "horizon": 3}],
        },
        group="uk-dcms-treasure",
        published=date(2026, 12, 22),
        split="dev",
    ),
    Spec(
        "istat_food",
        "yearly",
        Source(
            TT,
            TT_2026,
            "data/2026/2026-05-05/food_beverages.csv",
            "d26aa2f75f9811a24adc622c84067be9c51bee9bccc347e10349750fd9f25cc5",
        ),
        "ISTAT historical series charts of Italian food and drink production (sugar, beer, "
        "alcohol and seed oil output by year, each in its own unit)",
        roles={
            "Year": "time",
            "Sugar": "measure_sum",
            "Glucose": "measure_sum",
            "Coffee_substitute": "measure_sum",
            "Seed_oil": "measure_sum",
            "Ethyl_alcohol_1": "measure_sum",
            "Ethyl_alcohol_2": "measure_sum",
            "Beer": "measure_sum",
        },
        story={
            # The columns are in tons, quintals and hectolitres, so none is the one total.
            "key_measure": ["Sugar", "Beer", "Ethyl_alcohol_1", "Seed_oil"],
            "trend": ["Sugar", "Beer", "Ethyl_alcohol_1", "Ethyl_alcohol_2", "Seed_oil"],
        },
        forecast={
            "measures": ["Sugar", "Beer"],
            "agg": "sum",
            "grains": ["year"],
            "split": ("Year", "year"),
            "cutoff": date(1982, 1, 1),
        },
        gold={
            "clean": [],
            "headline": ["Sugar", "Beer"],
            "panels": [
                {"type": "trend", "measure": "Sugar", "grain": "year"},
                {"type": "trend", "measure": "Beer", "grain": "year"},
                {"type": "trend", "measure": "Ethyl_alcohol_1", "grain": "year"},
                {"type": "trend", "measure": "Seed_oil", "grain": "year"},
                {"type": "distribution", "measure": "Sugar"},
            ],
            "forecast": [{"measure": "Sugar", "agg": "sum", "grain": "year", "horizon": 3}],
        },
        group="istat",
        published=date(2026, 5, 5),
        split="dev",
    ),
    Spec(
        "sfi_grants",
        "records",
        Source(
            TT,
            TT_2026,
            "data/2026/2026-02-24/sfi_grants.csv",
            "417b7ed1c49be76e767f3f3a413ccd9d9cb33eacda25494d16946e35399b9064",
        ),
        "Science Foundation Ireland grant commitment summaries (money committed per year, "
        "the leading research bodies and programmes, and the spread of award sizes)",
        roles={
            "start_date": "time",
            "end_date": "text|group|drop",
            "proposal_id": "id|entity",
            "programme_name": "group",
            "sub_programme": "group|drop",
            "supplement": "group|drop",
            "research_body": "group|entity",
            "research_body_ror_id": "id|group|drop",
            # One funder on every row, so both funder columns carry nothing.
            "funder_name": "group|drop",
            "crossref_funder_registry_id": "id|group|drop",
            "proposal_title": "text|entity",
            "current_total_commitment": "measure_sum",
        },
        damage=[
            {
                "kind": "drop_column",
                "column": [
                    "funder_name",
                    "crossref_funder_registry_id",
                    "research_body_ror_id",
                    "end_date",
                ],
                "optional": True,
            },
        ],
        story={
            "key_measure": ["current_total_commitment"],
            "trend": ["current_total_commitment", "rows"],
            "top_group": ["research_body", "programme_name"],
        },
        forecast={
            "measures": ["current_total_commitment"],
            "agg": "sum",
            "grains": ["year"],
            "split": ("start_date", "%Y-%m-%d"),
            "cutoff": date(2022, 1, 1),
        },
        predict=["current_total_commitment"],
        gold={
            "clean": [
                {"fix": "drop_column", "column": "funder_name"},
                {"fix": "drop_column", "column": "crossref_funder_registry_id"},
            ],
            "headline": ["current_total_commitment"],
            "panels": [
                {"type": "trend", "measure": "current_total_commitment", "grain": "year"},
                {"type": "top", "group": "research_body", "measure": "current_total_commitment"},
                {
                    "type": "compare",
                    "group": "programme_name",
                    "measure": "current_total_commitment",
                },
                {"type": "top", "group": "programme_name", "measure": None},
                {"type": "distribution", "measure": "current_total_commitment"},
            ],
            "forecast": [
                {
                    "measure": "current_total_commitment",
                    "agg": "sum",
                    "grain": "year",
                    "horizon": 3,
                }
            ],
            "predict": [{"target": "current_total_commitment"}],
        },
        group="science-foundation-ireland",
        published=date(2026, 2, 24),
        split=split_for("science-foundation-ireland"),
    ),
    Spec(
        "ocean_temp",
        "measurements",
        Source(
            TT,
            TT_2026,
            "data/2026/2026-03-31/ocean_temperature.csv",
            "ca9ed1ac30d91c82be2b0bc82f87fc9c1a3fa75681e05560918568696a52bd4e",
        ),
        "Nova Scotia coastal monitoring story charts (daily water temperature by sensor "
        "depth, the yearly warming and cooling cycle, and how depth damps it)",
        roles={
            "date": "time",
            "sensor_depth_at_low_tide_m": "group|measure_level",
            # Daily means of readings, so they average and never add up.
            "mean_temperature_degree_c": "measure_level",
            "sd_temperature_degree_c": "measure_level",
            "n_obs": "measure_level|measure_sum|drop",
        },
        damage=[{"kind": "drop_column", "column": ["n_obs"], "optional": True}],
        story={
            "key_measure": ["mean_temperature_degree_c"],
            "season": ["mean_temperature_degree_c"],
            "trend": ["mean_temperature_degree_c"],
            "top_group": ["sensor_depth_at_low_tide_m"],
        },
        forecast={
            "measures": ["mean_temperature_degree_c"],
            "agg": "mean",
            "grains": ["month"],
            "split": ("date", "%Y-%m-%d"),
            "cutoff": date(2025, 7, 1),
        },
        gold={
            "clean": [],
            "headline": ["mean_temperature_degree_c", "sd_temperature_degree_c"],
            "panels": [
                {"type": "trend", "measure": "mean_temperature_degree_c", "grain": "month"},
                {"type": "season", "measure": "mean_temperature_degree_c"},
                {
                    "type": "compare",
                    "group": "sensor_depth_at_low_tide_m",
                    "measure": "mean_temperature_degree_c",
                },
                {
                    "type": "series",
                    "group": "sensor_depth_at_low_tide_m",
                    "measure": "mean_temperature_degree_c",
                },
                {"type": "distribution", "measure": "mean_temperature_degree_c"},
            ],
            "forecast": [
                {
                    "measure": "mean_temperature_degree_c",
                    "agg": "mean",
                    "grain": "month",
                    "horizon": 3,
                }
            ],
        },
        group="nova-scotia",
        published=date(2026, 3, 31),
        split=split_for("nova-scotia"),
    ),
    Spec(
        "cholesterol",
        "records",
        Source(
            TT,
            TT_2026,
            "data/2026/2026-11-17/cholesterol_mortality.csv",
            "fe2dd9659090b52e4b0dcef1ee2bca1a540a224c97808db7be9366e21970347c",
        ),
        "NHANES cholesterol and mortality analyses (death rate by sex, race and survey "
        "cycle, causes of death, and the spread of total, HDL and LDL cholesterol)",
        roles={
            "seqn": "id|drop",
            "cycle": "group",
            "age": "measure_level",
            "sex": "group",
            "race": "group",
            "total_chol": "measure_level",
            "hdl": "measure_level",
            "ldl": "measure_level",
            "triglycerides": "measure_level",
            "non_hdl": "measure_level",
            "tc_hdl_ratio": "measure_level",
            "ldl_hdl_ratio": "measure_level",
            # A 0 or 1 flag, so its mean is the death rate.
            "died": "measure_level|group",
            "followup_months": "measure_level",
            "cause_of_death": "group|text",
            # Survey design columns, which a dashboard does not chart.
            "survey_weight": "measure_level|drop",
            "psu": "group|id|drop",
            "strata": "group|id|drop",
        },
        damage=[
            {
                "kind": "drop_column",
                "column": ["seqn", "survey_weight", "psu", "strata"],
                "optional": True,
            },
        ],
        story={
            "key_measure": ["died", "total_chol", "hdl"],
            "top_group": ["cause_of_death", "race", "sex", "cycle"],
        },
        predict=["died"],
        gold={
            "clean": [],
            "headline": ["died", "total_chol", "hdl"],
            "panels": [
                {"type": "compare", "group": "sex", "measure": "died"},
                {"type": "compare", "group": "race", "measure": "died"},
                {"type": "top", "group": "cause_of_death", "measure": None},
                {"type": "compare", "group": "cycle", "measure": "total_chol"},
                {"type": "distribution", "measure": "total_chol"},
                {"type": "distribution", "measure": "hdl"},
                {"type": "distribution", "measure": "age"},
            ],
            "predict": [{"target": "died"}],
        },
        group="nhanes",
        published=date(2026, 11, 17),
        split=split_for("nhanes"),
    ),
    Spec(
        "shelters",
        "records",
        Source(
            TT,
            TT_2026,
            "data/2026/2026-12-08/shelter_lifesaving.csv",
            "1ee461079ca826e2e7ec8cf2a92e3bb8a4dd3162ded16d496252a34b8b4829f3",
        ),
        "Wagopedia shelter lifesaving rankings (each state's gap to no-kill, its share of "
        "the national gap, and which states are already no-kill)",
        roles={
            "rank": "id|measure_level|drop",
            "state": "entity|group",
            "gap": "measure_sum",
            "gap_is_upper_bound": "group|drop",
            "share_of_us_gap_pct": "measure_level|measure_sum",
            "no_kill_statewide": "group",
            # Filled for five states only, and written as text such as 89%.
            "save_rate": "text|drop|measure_level",
            "save_rate_source": "text|drop",
        },
        damage=[
            {
                "kind": "drop_column",
                "column": ["save_rate", "save_rate_source", "rank"],
                "optional": True,
            },
        ],
        story={
            "key_measure": ["gap", "share_of_us_gap_pct"],
            "top_group": ["state", "no_kill_statewide"],
        },
        # 51 states is far under the engine's floor for held-out drivers.
        predict=[],
        gold={
            "clean": [
                {"fix": "drop_column", "column": "save_rate"},
                {"fix": "drop_column", "column": "save_rate_source"},
            ],
            "headline": ["gap", "share_of_us_gap_pct"],
            "panels": [
                {"type": "top", "group": "state", "measure": "gap"},
                {"type": "top", "group": "state", "measure": "share_of_us_gap_pct"},
                {"type": "distribution", "measure": "gap"},
                {"type": "distribution", "measure": "share_of_us_gap_pct"},
            ],
        },
        group="wagopedia",
        published=date(2026, 12, 8),
        split=split_for("wagopedia"),
    ),
    Spec(
        "cappuccino",
        "records",
        Source(
            TT,
            TT_2026,
            "data/2026/2026-09-08/cappuccino_index.csv",
            "8d84e0e819994f522d639322d1fe81dc578db36284276b38887212d52a8554f4",
        ),
        "Cappuccino Index charts (minutes a barista works to buy a small cappuccino, by "
        "country, with the number of cafes behind each figure)",
        roles={
            "country": "entity|group",
            "index": "measure_level",
            "n": "measure_sum|measure_level",
            # The same index split into minutes and seconds, and again as text.
            "minutes": "measure_level|drop",
            "seconds": "measure_level|drop",
            "index_as_time": "text|drop",
        },
        damage=[
            {
                "kind": "drop_column",
                "column": ["minutes", "seconds", "index_as_time"],
                "optional": True,
            },
        ],
        story={
            "key_measure": ["index"],
            "top_group": ["country"],
        },
        predict=[],
        gold={
            "clean": [{"fix": "drop_column", "column": "index_as_time"}],
            "headline": ["index", "n"],
            "panels": [
                {"type": "top", "group": "country", "measure": "index"},
                {"type": "top", "group": "country", "measure": "n"},
                {"type": "distribution", "measure": "index"},
                {"type": "distribution", "measure": "n"},
            ],
        },
        group="cappuccino-index",
        published=date(2026, 9, 8),
        split=split_for("cappuccino-index"),
    ),
    Spec(
        "wrecks",
        "events",
        Source(
            TT,
            TT_2026,
            "data/2026/2026-06-30/wreck_inventory.csv",
            "5bcb8fc3131f46e7af11e187f2743edf78a37e500cef2a2efef0bb650c0a3427",
        ),
        "Wreck Inventory of Ireland viewer and summaries (wrecks lost per year, the most "
        "common vessel types and the most frequent places of loss)",
        roles={
            "date": "time",
            "year": "group|measure_level|drop|time",
            "wreck_name": "entity|text",
            "wreck_no": "id|entity",
            "classification": "group",
            "description": "text",
            "descriptive_date": "text|group|drop",
            "place_of_loss": "text|group|entity",
            # Filled on one row in five, so a map would mislead and a mean means nothing.
            "latitude": "measure_level|drop",
            "longitude": "measure_level|drop",
            "source_of_co_ordinate": "group|text|drop",
        },
        damage=[
            {
                "kind": "drop_column",
                "column": [
                    "latitude",
                    "longitude",
                    "source_of_co_ordinate",
                    "descriptive_date",
                    "year",
                ],
                "optional": True,
            },
        ],
        story={
            "trend": ["rows"],
            "top_group": ["classification", "place_of_loss"],
        },
        predict=[],
        gold={
            "clean": [],
            "headline": [],
            "panels": [
                {"type": "trend", "measure": None, "grain": "year"},
                {"type": "top", "group": "classification", "measure": None},
                {"type": "top", "group": "place_of_loss", "measure": None},
            ],
        },
        group="national-monuments-service",
        published=date(2026, 6, 30),
        split=split_for("national-monuments-service"),
    ),
    # Part 3. More 2026 tables and TidyTuesday 2025 tables, all at the same pinned commit.
    Spec(
        "longbeach",
        "events",
        Source(
            TT,
            TT_2026,
            "data/2025/2025-03-04/longbeach.csv",
            "a816438e7f9818841596ec89b9c8ad81439f2791e5c2d79729484b823e373ab5",
        ),
        "Long Beach Animal Care Services dashboards (intakes per month, intake and outcome "
        "types, animal types and the share of animals that died or were euthanised)",
        roles={
            "animal_id": "id|entity",
            "animal_name": "entity|text|drop",
            "animal_type": "group",
            "primary_color": "group|entity",
            "secondary_color": "group|drop",
            "sex": "group",
            "dob": "text|group|drop",
            "intake_date": "time",
            "intake_condition": "group",
            "intake_type": "group",
            "intake_subtype": "group",
            "reason_for_intake": "group|drop",
            "outcome_date": "text|group|drop",
            "crossing": "text|entity|drop",
            "jurisdiction": "group",
            "outcome_type": "group",
            "outcome_subtype": "group|entity|drop",
            "latitude": "measure_level|drop",
            "longitude": "measure_level|drop",
            # TRUE or FALSE, and the death rate needs it as a flag.
            "outcome_is_dead": "measure_level|group",
            # The same fact reversed.
            "was_outcome_alive": "measure_level|group|drop",
            "geopoint": "text|drop",
        },
        damage=[
            {"kind": "flag", "column": ["outcome_is_dead", "was_outcome_alive"]},
            {
                "kind": "drop_column",
                "column": [
                    "geopoint",
                    "crossing",
                    "was_outcome_alive",
                    "latitude",
                    "longitude",
                    "animal_name",
                    "reason_for_intake",
                    "outcome_subtype",
                ],
                "optional": True,
            },
        ],
        story={
            "key_measure": ["outcome_is_dead", "was_outcome_alive", "rows"],
            "season": ["rows"],
            "trend": ["rows"],
            "top_group": ["animal_type", "intake_type", "outcome_type", "intake_condition"],
        },
        forecast={
            "measures": ["rows"],
            "agg": "count",
            "grains": ["month"],
            "split": ("intake_date", "%Y-%m-%d"),
            "cutoff": date(2024, 10, 1),
        },
        predict=["outcome_is_dead", "was_outcome_alive"],
        gold={
            "clean": [
                {"fix": "flag", "column": "outcome_is_dead", "value": "TRUE"},
                {"fix": "drop_column", "column": "geopoint"},
            ],
            "headline": ["outcome_is_dead"],
            "panels": [
                {"type": "trend", "measure": None, "grain": "month"},
                {"type": "season", "measure": None},
                {"type": "top", "group": "animal_type", "measure": None},
                {"type": "compare", "group": "animal_type", "measure": "outcome_is_dead"},
                {"type": "top", "group": "intake_type", "measure": None},
                {"type": "top", "group": "outcome_type", "measure": None},
                {"type": "compare", "group": "intake_condition", "measure": "outcome_is_dead"},
            ],
            "forecast": [{"measure": None, "agg": "count", "grain": "month", "horizon": 3}],
            "predict": [{"target": "outcome_is_dead"}],
        },
        group="city-of-long-beach",
        published=date(2025, 3, 4),
        split=split_for("city-of-long-beach"),
    ),
    Spec(
        "vesuvius",
        "events",
        Source(
            TT,
            TT_2026,
            "data/2025/2025-05-13/vesuvius.csv",
            "775cd9f9bad8632b32e35c7c30a23e82e0f17e6b1f7110ab63a07b1048bdcb02",
        ),
        "Vesuvius Observatory seismic bulletins (earthquakes per month, magnitudes over "
        "time and the depth of events under the volcano)",
        roles={
            "event_id": "id",
            "time": "time",
            "latitude": "measure_level|drop",
            "longitude": "measure_level|drop",
            "depth_km": "measure_level",
            "duration_magnitude_md": "measure_level",
            "md_error": "measure_level|drop",
            # One value on every row.
            "area": "group|drop",
            "type": "group|drop",
            "review_level": "group",
            "year": "group|time|drop",
        },
        damage=[
            {
                "kind": "drop_column",
                "column": ["area", "type", "md_error", "year", "latitude", "longitude"],
                "optional": True,
            },
        ],
        story={
            "key_measure": ["duration_magnitude_md", "rows"],
            "trend": ["rows", "duration_magnitude_md"],
        },
        forecast={
            "measures": ["rows"],
            "agg": "count",
            "grains": ["month"],
            "split": ("time", "%Y-%m-%dT%H:%M:%SZ"),
            "cutoff": date(2024, 10, 1),
        },
        gold={
            "clean": [
                {"fix": "drop_column", "column": "area"},
                {"fix": "drop_column", "column": "type"},
            ],
            "headline": ["duration_magnitude_md", "depth_km"],
            "panels": [
                {"type": "trend", "measure": None, "grain": "month"},
                {"type": "trend", "measure": "duration_magnitude_md", "grain": "year"},
                {"type": "distribution", "measure": "duration_magnitude_md"},
                {"type": "distribution", "measure": "depth_km"},
            ],
            "forecast": [{"measure": None, "agg": "count", "grain": "month", "horizon": 3}],
        },
        group="ingv",
        published=date(2025, 5, 13),
        split=split_for("ingv"),
    ),
    Spec(
        "cranes",
        "counts",
        Source(
            TT,
            TT_2026,
            "data/2025/2025-09-30/cranes.csv",
            "f5280364f3cab9304e6f5f7e0474fb0d8700b88019e04fcc0f02085174d2215e",
        ),
        "Lake Hornborgasjön crane count charts (cranes counted on each count day, the "
        "spring and autumn peaks, and how peak counts grew over thirty years)",
        roles={
            "date": "time",
            # Each count is the birds present that day, so counts on different days must not
            # be added.
            "observations": "measure_level",
            "comment": "text|group|drop",
            "weather_disruption": "group|measure_level",
        },
        damage=[{"kind": "drop_column", "column": ["comment"], "optional": True}],
        story={
            "key_measure": ["observations"],
            "season": ["observations"],
            "trend": ["observations"],
        },
        gold={
            "clean": [],
            "headline": ["observations"],
            "panels": [
                {"type": "trend", "measure": "observations", "grain": "year"},
                {"type": "season", "measure": "observations"},
                {"type": "distribution", "measure": "observations"},
            ],
        },
        group="naturum-hornborgasjon",
        published=date(2025, 9, 30),
        split=split_for("naturum-hornborgasjon"),
    ),
    Spec(
        "uk_met",
        "panel",
        Source(
            TT,
            TT_2026,
            "data/2025/2025-10-21/historic_station_met.csv",
            "7e32a577482fb64d880555d207bdf021d9f1cb8d188baa17199cd9cd286d105e",
        ),
        "Met Office historic station data charts (monthly maximum and minimum temperature, "
        "rain and sunshine by station, the yearly cycle and the long warming trend)",
        roles={
            "station": "group|entity",
            "year": "time|group",
            "month": "group|time",
            "tmax": "measure_level",
            "tmin": "measure_level",
            "af": "measure_level|measure_sum",
            "rain": "measure_level|measure_sum",
            "sun": "measure_level|measure_sum",
        },
        damage=[{"kind": "make_date", "column": "year"}],
        story={
            "key_measure": ["tmax", "rain", "tmin"],
            "season": ["tmax", "tmin", "rain", "sun"],
            "trend": ["tmax", "tmin"],
            "top_group": ["station"],
        },
        forecast={
            "measures": ["tmax"],
            "agg": "mean",
            "grains": ["month"],
            "split": ("parts", ["year", "month"]),
            "cutoff": date(2024, 7, 1),
        },
        gold={
            "clean": [{"fix": "make_date", "columns": ["year", "month"], "name": "date"}],
            "headline": ["tmax", "rain"],
            "panels": [
                {"type": "trend", "measure": "tmax", "grain": "year"},
                {"type": "season", "measure": "tmax"},
                {"type": "season", "measure": "rain"},
                {"type": "compare", "group": "station", "measure": "rain"},
                {"type": "compare", "group": "station", "measure": "tmax"},
                {"type": "distribution", "measure": "tmax"},
            ],
            "forecast": [{"measure": "tmax", "agg": "mean", "grain": "month", "horizon": 3}],
        },
        group="met-office",
        published=date(2025, 10, 21),
        split=split_for("met-office"),
    ),
    Spec(
        "who_tb",
        "panel",
        Source(
            TT,
            TT_2026,
            "data/2025/2025-11-11/who_tb_data.csv",
            "743abf6b96454c274ea95b8bdad6886bca891d10ce570cedbbb947b64b147167",
        ),
        "WHO Global Tuberculosis Report charts (estimated cases and deaths per year, rates "
        "per 100,000 by region, and the countries with the most cases)",
        roles={
            "country": "entity|group",
            "g_whoregion": "group",
            "iso_numeric": "id|entity|drop",
            "iso2": "id|entity|drop",
            "iso3": "id|entity|drop",
            "year": "time",
            "c_cdr": "measure_level",
            "c_newinc_100k": "measure_level",
            "cfr": "measure_level",
            "e_inc_100k": "measure_level",
            "e_inc_num": "measure_sum",
            "e_mort_100k": "measure_level",
            "e_mort_exc_tbhiv_100k": "measure_level",
            "e_mort_exc_tbhiv_num": "measure_sum",
            "e_mort_num": "measure_sum",
            "e_mort_tbhiv_100k": "measure_level",
            "e_mort_tbhiv_num": "measure_sum",
            "e_pop_num": "measure_sum",
        },
        damage=[
            {
                "kind": "drop_column",
                "column": ["iso_numeric", "iso2", "iso3"],
                "optional": True,
            },
        ],
        story={
            "key_measure": ["e_inc_num", "e_mort_num"],
            "trend": ["e_inc_num", "e_mort_num"],
            "top_group": ["country", "g_whoregion"],
            "derived": [
                _m("ratio", "e_mort_num", "e_inc_num"),
                _m("ratio", "e_inc_num", "e_pop_num"),
            ],
        },
        forecast={
            "measures": ["e_inc_num"],
            "agg": "sum",
            "grains": ["year"],
            "split": ("year", "year"),
            "cutoff": date(2021, 1, 1),
        },
        gold={
            "clean": [
                {"fix": "drop_column", "column": "iso2"},
                {"fix": "drop_column", "column": "iso3"},
                {"fix": "drop_column", "column": "iso_numeric"},
            ],
            "derive": [
                {"name": "death_share", "op": "ratio", "columns": ["e_mort_num", "e_inc_num"]}
            ],
            "headline": ["e_inc_num", "e_mort_num"],
            "panels": [
                {"type": "trend", "measure": "e_inc_num", "grain": "year"},
                {"type": "trend", "measure": "e_mort_num", "grain": "year"},
                {"type": "top", "group": "country", "measure": "e_inc_num"},
                {"type": "compare", "group": "g_whoregion", "measure": "e_inc_100k"},
                {"type": "series", "group": "g_whoregion", "measure": "e_inc_num"},
                {"type": "compare", "group": "g_whoregion", "measure": "death_share"},
            ],
            "forecast": [{"measure": "e_inc_num", "agg": "sum", "grain": "year", "horizon": 3}],
        },
        group="who",
        published=date(2025, 11, 11),
        split=split_for("who"),
    ),
    Spec(
        "measles",
        "panel",
        Source(
            TT,
            TT_2026,
            "data/2025/2025-06-24/cases_month.csv",
            "99592b21eca046c6feb8aba2b54413ddb20111337f970dc2e189b31f92b80105",
        ),
        "WHO measles and rubella surveillance charts (cases per month, the yearly cycle, "
        "regions and the countries with the most cases)",
        roles={
            "region": "group",
            "country": "entity|group",
            "iso3": "id|entity|drop",
            "year": "time|group",
            "month": "group|time",
            "measles_suspect": "measure_sum",
            "measles_clinical": "measure_sum",
            "measles_epi_linked": "measure_sum",
            "measles_lab_confirmed": "measure_sum",
            "measles_total": "measure_sum",
            "rubella_clinical": "measure_sum",
            "rubella_epi_linked": "measure_sum",
            "rubella_lab_confirmed": "measure_sum",
            "rubella_total": "measure_sum",
            "discarded": "measure_sum",
        },
        damage=[
            {"kind": "make_date", "column": "year"},
            {"kind": "drop_column", "column": ["iso3"], "optional": True},
        ],
        story={
            "key_measure": ["measles_total"],
            "season": ["measles_total"],
            "trend": ["measles_total"],
            "top_group": ["country", "region"],
        },
        forecast={
            "measures": ["measles_total"],
            "agg": "sum",
            "grains": ["month"],
            "split": ("parts", ["year", "month"]),
            "cutoff": date(2025, 1, 1),
        },
        gold={
            "clean": [{"fix": "make_date", "columns": ["year", "month"], "name": "date"}],
            "headline": ["measles_total", "rubella_total"],
            "panels": [
                {"type": "trend", "measure": "measles_total", "grain": "month"},
                {"type": "season", "measure": "measles_total"},
                {"type": "top", "group": "country", "measure": "measles_total"},
                {"type": "compare", "group": "region", "measure": "measles_total"},
                {"type": "series", "group": "region", "measure": "measles_total"},
                {"type": "trend", "measure": "rubella_total", "grain": "month"},
            ],
            "forecast": [
                {"measure": "measles_total", "agg": "sum", "grain": "month", "horizon": 3}
            ],
        },
        group="who",
        published=date(2025, 6, 24),
        split=split_for("who"),
    ),
    Spec(
        "pokemon",
        "records",
        Source(
            TT,
            TT_2026,
            "data/2025/2025-04-01/pokemon_df.csv",
            "dad1557eaf53135f40b7d6bde7f984af1ff9acaedadc4fda36aa17a149e72f84",
        ),
        "PokeAPI stat explorers (attack, hit points and base experience by type and "
        "generation, the most common types, and the spread of sizes)",
        roles={
            "id": "id",
            "pokemon": "entity|text",
            "species_id": "id|entity|drop",
            "height": "measure_level",
            "weight": "measure_level",
            "base_experience": "measure_level",
            "type_1": "group",
            "type_2": "group",
            "hp": "measure_level",
            "attack": "measure_level",
            "defense": "measure_level",
            "special_attack": "measure_level",
            "special_defense": "measure_level",
            "speed": "measure_level",
            "color_1": "text|group|drop",
            "color_2": "text|group|drop",
            "color_f": "text|group|drop",
            "egg_group_1": "group",
            "egg_group_2": "group|drop",
            "url_icon": "text|drop",
            "generation_id": "group",
            "url_image": "text|id|drop",
        },
        damage=[
            {
                "kind": "drop_column",
                "column": ["url_icon", "url_image", "color_1", "color_2", "color_f", "species_id"],
                "optional": True,
            },
        ],
        story={
            "key_measure": ["base_experience", "attack", "hp"],
            "top_group": ["type_1", "generation_id", "egg_group_1"],
        },
        predict=["base_experience"],
        gold={
            "clean": [
                {"fix": "drop_column", "column": "url_icon"},
                {"fix": "drop_column", "column": "url_image"},
            ],
            "headline": ["base_experience", "attack"],
            "panels": [
                {"type": "compare", "group": "type_1", "measure": "attack"},
                {"type": "compare", "group": "type_1", "measure": "base_experience"},
                {"type": "top", "group": "type_1", "measure": None},
                {"type": "compare", "group": "generation_id", "measure": "hp"},
                {"type": "distribution", "measure": "base_experience"},
                {"type": "distribution", "measure": "weight"},
            ],
            "predict": [{"target": "base_experience"}],
        },
        group="pokeapi",
        published=date(2025, 4, 1),
        split=split_for("pokeapi"),
    ),
    Spec(
        "road_deaths",
        "daily",
        Source(
            TT,
            TT_2026,
            "data/2025/2025-04-22/daily_accidents.csv",
            "009f161dfd6a1b1630c14a0adc163658d47f57c36309e166848a02f39fdfdfc1",
        ),
        "FARS traffic fatality charts (deaths per day and per month, the yearly cycle and "
        "the long run trend in US road deaths)",
        roles={"date": "time", "fatalities_count": "measure_sum"},
        story={
            "key_measure": ["fatalities_count"],
            "season": ["fatalities_count"],
            "trend": ["fatalities_count"],
        },
        forecast={
            "measures": ["fatalities_count"],
            "agg": "sum",
            "grains": ["month"],
            "split": ("date", "%Y-%m-%d"),
            "cutoff": date(2016, 10, 1),
        },
        gold={
            "clean": [],
            "headline": ["fatalities_count"],
            "panels": [
                {"type": "trend", "measure": "fatalities_count", "grain": "month"},
                {"type": "season", "measure": "fatalities_count"},
                {"type": "distribution", "measure": "fatalities_count"},
            ],
            "forecast": [
                {"measure": "fatalities_count", "agg": "sum", "grain": "month", "horizon": 3}
            ],
        },
        group="nhtsa-fars",
        published=date(2025, 4, 22),
        split=split_for("nhtsa-fars"),
    ),
    Spec(
        "qatarcars",
        "records",
        Source(
            TT,
            TT_2026,
            "data/2025/2025-12-09/qatarcars.csv",
            "917a51301f502686fd969dd56b746072c7e8b2bd405dc15b930e83efd2a96031",
        ),
        "Qatar car price comparisons (price and horsepower by origin, body type and engine "
        "type, the most listed makes and the spread of prices)",
        roles={
            "origin": "group",
            "make": "group|entity",
            "model": "entity|text|id",
            "length": "measure_level",
            "width": "measure_level",
            "height": "measure_level",
            "seating": "measure_level|group",
            "trunk": "measure_level",
            "economy": "measure_level",
            "horsepower": "measure_level",
            "price": "measure_level",
            "mass": "measure_level",
            "performance": "measure_level",
            "type": "group",
            "enginetype": "group",
        },
        story={
            "key_measure": ["price", "horsepower"],
            "top_group": ["origin", "make", "type", "enginetype"],
        },
        # 105 cars is under the engine's floor for held-out drivers.
        predict=[],
        gold={
            "clean": [],
            "headline": ["price", "horsepower"],
            "panels": [
                {"type": "compare", "group": "origin", "measure": "price"},
                {"type": "compare", "group": "type", "measure": "price"},
                {"type": "compare", "group": "enginetype", "measure": "horsepower"},
                {"type": "top", "group": "make", "measure": None},
                {"type": "distribution", "measure": "price"},
                {"type": "distribution", "measure": "horsepower"},
            ],
        },
        group="qatarcars",
        published=date(2025, 12, 9),
        split=split_for("qatarcars"),
    ),
    Spec(
        "himalaya",
        "records",
        Source(
            TT,
            TT_2026,
            "data/2025/2025-01-21/exped_tidy.csv",
            "4af2cb8f2d3a0090f7dbb5a35f03ac84d577a1614c160ad0600e5fba0f5313bc",
        ),
        "Himalayan Database expedition summaries (success rates by peak, season and host "
        "country, reasons expeditions ended, team sizes and deaths)",
        roles={
            "EXPID": "id",
            "PEAKID": "entity|group",
            "YEAR": "group|time",
            "SEASON_FACTOR": "group",
            "HOST_FACTOR": "group",
            "NATION": "group|entity",
            # TRUE or FALSE, and the success rate needs it as a flag.
            "SUCCESS1": "measure_level|group",
            "SMTDATE": "text|time|drop",
            "TOTDAYS": "measure_level",
            "TERMREASON_FACTOR": "group",
            "HIGHPOINT": "measure_level",
            "CAMPS": "measure_level",
            "ROPE": "measure_level|measure_sum",
            "TOTMEMBERS": "measure_sum|measure_level",
            "SMTMEMBERS": "measure_sum|measure_level",
            "MDEATHS": "measure_sum",
            "TOTHIRED": "measure_sum|measure_level",
            "HDEATHS": "measure_sum",
            "O2USED": "measure_level|group",
            "AGENCY": "entity|group",
        },
        damage=[
            {"kind": "flag", "column": "SUCCESS1"},
            {"kind": "flag", "column": "O2USED", "optional": True},
            {"kind": "drop_column", "column": ["SMTDATE"], "optional": True},
        ],
        story={
            "key_measure": ["SUCCESS1", "SMTMEMBERS", "MDEATHS"],
            "top_group": [
                "PEAKID",
                "SEASON_FACTOR",
                "NATION",
                "TERMREASON_FACTOR",
                "HOST_FACTOR",
            ],
            "derived": [_m("ratio", "SMTMEMBERS", "TOTMEMBERS")],
        },
        predict=["SUCCESS1"],
        gold={
            "clean": [{"fix": "flag", "column": "SUCCESS1", "value": "TRUE"}],
            "derive": [
                {"name": "summit_rate", "op": "ratio", "columns": ["SMTMEMBERS", "TOTMEMBERS"]}
            ],
            "headline": ["SUCCESS1", "summit_rate"],
            "panels": [
                {"type": "top", "group": "PEAKID", "measure": None},
                {"type": "compare", "group": "SEASON_FACTOR", "measure": "SUCCESS1"},
                {"type": "compare", "group": "HOST_FACTOR", "measure": "SUCCESS1"},
                {"type": "top", "group": "TERMREASON_FACTOR", "measure": None},
                {"type": "top", "group": "NATION", "measure": "SMTMEMBERS"},
                {"type": "distribution", "measure": "TOTDAYS"},
            ],
            "predict": [{"target": "SUCCESS1"}],
        },
        keep=[
            "EXPID",
            "PEAKID",
            "YEAR",
            "SEASON_FACTOR",
            "HOST_FACTOR",
            "NATION",
            "SUCCESS1",
            "SMTDATE",
            "TOTDAYS",
            "TERMREASON_FACTOR",
            "HIGHPOINT",
            "CAMPS",
            "ROPE",
            "TOTMEMBERS",
            "SMTMEMBERS",
            "MDEATHS",
            "TOTHIRED",
            "HDEATHS",
            "O2USED",
            "AGENCY",
        ],
        group="himalayan-database",
        published=date(2025, 1, 21),
        split=split_for("himalayan-database"),
    ),
    Spec(
        "urban_health",
        "records",
        Source(
            TT,
            TT_2026,
            "data/2026/2026-09-29/health.csv",
            "905832bc244278863f2688f1e763ab415811da4d2a2e8969077ab8f17542d355",
        ),
        "GHSL urban centre health access maps and charts (hospitals and pharmacies per "
        "city, the share of people within a kilometre of one, by region and income group)",
        roles={
            "ID_UC_G0": "id",
            "GC_UCN_MAI_2025": "entity|text",
            "GC_CNT_GAD_2025": "group|entity",
            "GC_UCA_KM2_2025": "measure_sum|measure_level",
            "GC_POP_TOT_2025": "measure_sum",
            "GC_DEV_WIG_2025": "group",
            "GC_DEV_USR_2025": "group",
            "HL_FCL_HOS_2024": "measure_sum",
            "HL_FCL_PHA_2024": "measure_sum",
            "HL_FDE_HOS_2024": "measure_level",
            "HL_FDE_PHA_2024": "measure_level",
            # Per capita rates written partly in scientific notation, which stay text.
            "HL_FPC_HOS_2025": "measure_level|text|drop",
            "HL_FPC_PHA_2025": "measure_level|text|drop",
            "HL_POP_HOS_2025": "measure_sum|measure_level",
            "HL_POP_PHA_2025": "measure_sum|measure_level",
            "HL_SHP_HOS_2025": "measure_level",
            "HL_SHP_PHA_2025": "measure_level",
        },
        damage=[
            {
                "kind": "drop_column",
                "column": ["HL_FPC_HOS_2025", "HL_FPC_PHA_2025"],
                "optional": True,
            },
        ],
        story={
            "key_measure": ["GC_POP_TOT_2025", "HL_FCL_HOS_2024", "HL_SHP_HOS_2025"],
            "top_group": ["GC_CNT_GAD_2025", "GC_DEV_USR_2025", "GC_DEV_WIG_2025"],
        },
        predict=[],
        gold={
            "clean": [
                {"fix": "drop_column", "column": "HL_FPC_HOS_2025"},
                {"fix": "drop_column", "column": "HL_FPC_PHA_2025"},
            ],
            "headline": ["HL_SHP_HOS_2025", "HL_FCL_HOS_2024"],
            "panels": [
                {"type": "top", "group": "GC_CNT_GAD_2025", "measure": "GC_POP_TOT_2025"},
                {"type": "compare", "group": "GC_DEV_USR_2025", "measure": "HL_SHP_HOS_2025"},
                {"type": "compare", "group": "GC_DEV_WIG_2025", "measure": "HL_SHP_HOS_2025"},
                {"type": "compare", "group": "GC_DEV_USR_2025", "measure": "HL_FDE_HOS_2024"},
                {"type": "top", "group": "GC_UCN_MAI_2025", "measure": "HL_FCL_HOS_2024"},
                {"type": "distribution", "measure": "HL_SHP_HOS_2025"},
            ],
        },
        group="ghsl",
        published=date(2026, 9, 29),
        split=split_for("ghsl"),
    ),
]


# ---------------------------------------------------------------- loading


def fetch(spec: Spec, cache: Path = CACHE) -> Path:
    """The pinned file, downloaded once and checked against its sha256."""
    path = cache / f"{spec.id}.csv"
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        url = RAW.format(repo=spec.source.repo, sha=spec.source.sha, path=spec.source.path)
        with urllib.request.urlopen(url, timeout=300) as r:  # noqa: S310 - pinned https
            path.write_bytes(r.read())
    if spec.source.sha256:
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        if got != spec.source.sha256:
            raise ValueError(f"{spec.id}: the file changed, sha256 {got}")
    return path


def read_raw(spec: Spec, cache: Path = CACHE) -> pl.DataFrame:
    """The table as a person would hand it over, every value still text."""
    df = pl.read_csv(fetch(spec, cache), infer_schema_length=0, encoding="utf8-lossy")
    return df.select(spec.keep) if spec.keep else df


def _split_dates(spec: Spec, raw: pl.DataFrame) -> pl.Series:
    col, fmt = spec.forecast["split"]
    if col == "parts":
        # Year, month and day columns, or year and month only, with the month as a name or a
        # number.
        y, mo, *d = fmt
        days = raw[d[0]] if d else ["1"] * raw.height

        def month(b: str) -> int:
            b = b.strip()
            return int(b) if b.isdigit() else _MONTHS[b.lower()]

        return pl.Series(
            [
                date(int(a), month(b), int(c)) if a and b and c else None
                for a, b, c in zip(raw[y], raw[mo], days, strict=True)
            ],
            dtype=pl.Date,
        )
    s = raw[col].str.strip_chars()
    if fmt == "year":
        return pl.Series([date(int(v), 1, 1) if v else None for v in s], dtype=pl.Date)
    if fmt == "%Y-%m":
        s = s + "-01"
        fmt = "%Y-%m-%d"
    return s.str.to_datetime(fmt, strict=False).dt.date()


_MONTHS = {date(2000, i, 1).strftime("%B").lower(): i for i in range(1, 13)}


# ---------------------------------------------------------------- tasks


def _canon_opt(opt: str | None, rn: dict[str, str]) -> str | None:
    """A measure option with its column names renamed."""
    if opt is None or opt == "rows":
        return opt
    if opt.endswith(")") and "(" in opt:
        op, inner = opt[:-1].split("(", 1)
        depth, cut = 0, None
        for i, ch in enumerate(inner):
            depth += ch == "("
            depth -= ch == ")"
            if ch == "|" and depth == 0:
                cut = i
                break
        a, b = inner[:cut], inner[cut + 1 :]
        return f"{op}({_canon_opt(a, rn)}|{_canon_opt(b, rn)})"
    return rn.get(opt, opt)


def _rename_truth(spec: Spec, rn: dict[str, str]) -> tuple[dict, list[dict], dict, dict, list]:
    roles = {rn[c]: r for c, r in spec.roles.items()}
    damage = []
    for d in spec.damage:
        c = d.get("column")
        c = [rn[x] for x in c] if isinstance(c, list) else rn.get(c, c) if c else c
        damage.append({**d, "column": c})
    story = {}
    for k, v in spec.story.items():
        story[k] = [_canon_opt(x, rn) for x in v] if isinstance(v, list) else v
    forecast = dict(spec.forecast)
    if forecast:
        forecast["measures"] = [_canon_opt(x, rn) for x in forecast["measures"]]
    predict = [rn.get(x, x) for x in spec.predict]
    return roles, damage, story, forecast, predict


def make_real_task(spec: Spec, rename: bool = False, cache: Path = CACHE) -> AnalystTask:
    """One bench task: the raw table, the rows held back for the forecast and the key."""
    raw = read_raw(spec, cache)
    holdout = None
    fc = dict(spec.forecast)
    if fc:
        when = _split_dates(spec, raw)
        future = (when >= fc["cutoff"]).fill_null(False)
        full, _ = clean(raw, drop_duplicates=False)
        holdout = full.filter(future)
        raw = raw.filter(~future)
    names: dict[str, str] = {}
    rn = {c: c for c in raw.columns}
    if rename:
        rn = {c: f"col_{i + 1}" for i, c in enumerate(raw.columns)}
        names = {v: k for k, v in rn.items()}
        raw = raw.rename(rn)
        if holdout is not None:
            holdout = holdout.rename(rn)
    roles, damage, story, forecast, predict = _rename_truth(spec, rn)
    if forecast:
        forecast = {k: v for k, v in forecast.items() if k != "split"}
        forecast["cutoff"] = forecast["cutoff"].isoformat()
        forecast["holdout"] = holdout
        gold = rename_plan(gold_plan(spec), rn)
        forecast["clean"] = [s for s in gold["clean"] if s["fix"] != "make_date"]
    task = AnalystTask(
        f"real-{spec.id}{'-r' if rename else ''}",
        f"real:{spec.shape}",
        raw,
        roles,
        damage,
        story,
        forecast,
        {"targets": predict},
        names,
    )
    return task


def gold_plan(spec: Spec) -> dict:
    """The gold plan with its roles filled in from the key, ready for the engine."""
    plan = {k: v for k, v in spec.gold.items()}
    plan.setdefault("clean", [])
    dropped = {s["column"] for s in plan["clean"] if s["fix"] == "drop_column"}
    roles = {}
    for c, opts in spec.roles.items():
        if c in dropped:
            continue
        ok = [r for r in opts.split("|") if r != "drop"]
        roles[c] = ok[0]
    for s in plan["clean"]:
        if s["fix"] == "make_date":
            for c in s["columns"]:
                if roles.get(c) == "time":
                    roles[c] = "group"
            roles[s["name"]] = "time"
    for d in plan.get("derive") or []:
        roles[d["name"]] = "measure_level" if d["op"] == "ratio" else "measure_sum"
    plan["roles"] = roles
    return plan


def rename_plan(plan: dict, rn: dict[str, str]) -> dict:
    """A plan with every column name it mentions renamed, for the renamed tables."""

    def r(x):
        return rn.get(x, x) if isinstance(x, str) else x

    out = {}
    out["clean"] = []
    for s in plan.get("clean") or []:
        t = dict(s)
        if "column" in t:
            t["column"] = r(t["column"])
        if "columns" in t:
            t["columns"] = [r(c) for c in t["columns"]]
        if "key" in t:
            t["key"] = [r(c) for c in t["key"]]
        out["clean"].append(t)
    out["derive"] = [
        {**d, "columns": [r(c) for c in d["columns"]]} for d in plan.get("derive") or []
    ]
    out["roles"] = {r(c): v for c, v in (plan.get("roles") or {}).items()}
    out["headline"] = [r(m) for m in plan.get("headline") or []]
    out["panels"] = [
        {**p, **{k: r(p[k]) for k in ("measure", "group") if k in p}}
        for p in plan.get("panels") or []
    ]
    out["forecast"] = [{**f, "measure": r(f.get("measure"))} for f in plan.get("forecast") or []]
    out["predict"] = [{"target": r(f["target"])} for f in plan.get("predict") or []]
    return out


def make_real_suite(
    cache: Path = CACHE,
    rename: bool = True,
    only: list[str] | None = None,
    split: str = "dev",
) -> list[AnalystTask]:
    """Every bench table in a split, named, and again with meaningless names when rename is on.

    The default is dev. The test split is read only to confirm a decision already made, so
    asking for it has to be explicit, and every such read is logged as burned.
    """
    if split not in ("dev", "test", "all"):
        raise ValueError(f"split must be dev, test or all, not {split}")
    out = []
    for spec in SPECS:
        if only and spec.id not in only:
            continue
        if split != "all" and spec.split != split:
            continue
        out.append(make_real_task(spec, False, cache))
        if rename:
            out.append(make_real_task(spec, True, cache))
    return out


def spec(id: str) -> Spec:
    return next(s for s in SPECS if s.id == id)
