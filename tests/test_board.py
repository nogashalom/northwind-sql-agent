"""Tests for ui/board.py, on the real database."""

import json

import pytest

from agent import tools
from ui import board


def test_totals_of_the_database():
    assert board.load_totals() == {
        "orders": 16282, "customers": 93, "first": "10/07/2012", "last": "28/10/2023"}


# Expected values from the reference queries in eval/questions.json, not from the board.
def test_rows_of_the_charts():
    years = {row["name"]: row["value"] for row in board.load_rows("years")}
    assert len(years) == 7
    assert [years[y] for y in ("2019", "2020", "2021", "2022")] == [1362, 1376, 1420, 1352]
    assert [row["name"] for row in board.load_rows("countries")] == [
        "USA", "France", "Germany", "Brazil", "UK"]
    top = board.load_rows("categories")[0]
    assert (top["name"], top["label"], round(top["value"], 1)) == ("Beverages", "משקאות", 92.2)


def test_every_category_has_a_hebrew_name():
    names = tools.run_select_query("SELECT CategoryName FROM Categories")["rows"]
    assert {name for name, in names} == set(board.CATEGORY_LABELS)


@pytest.mark.parametrize("chart, name, expected", [
    ("years", "2021", "כמה הזמנות היו בכל חודש בשנת 2021?"),
    ("countries", "UK", "מי חמשת הלקוחות עם הכי הרבה הכנסות ב-UK?"),
    ("categories", "Seafood", "מהם חמשת המוצרים עם הכי הרבה הכנסות בקטגוריה Seafood?"),
])
def test_a_click_on_a_bar_becomes_a_question(chart, name, expected):
    assert board.make_question(chart, {"pick": [{"name": name}]}) == expected


def test_a_click_outside_the_bars_asks_nothing():
    assert board.make_question("years", {"pick": []}) is None
    assert board.make_question("years", {}) is None


@pytest.mark.parametrize("chart", list(board.CHARTS))
def test_bars_start_at_zero(chart):
    spec = board.build_chart(chart, board.load_rows(chart))
    json.dumps(spec)
    axis = "x" if board.CHARTS[chart]["horizontal"] else "y"
    assert spec["encoding"][axis]["scale"]["domain"][0] == 0


def test_failed_query_leaves_the_chart_empty(monkeypatch):
    monkeypatch.setattr(tools, "run_select_query", lambda sql: {"error": "disk"})
    assert board.load_rows("years") == [] and board.load_totals() == {}
