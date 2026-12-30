"""Tests for ui/charts.py. Most results come from the real database."""

import json

import pytest

from agent.tools import run_select_query
from ui import charts


def plan(sql):
    result = run_select_query(sql)
    assert "error" not in result, result
    return charts.plan_view(result["columns"], result["rows"])


def test_countries_are_a_ranking():
    view = plan("SELECT Country, COUNT(*) AS customers FROM Customers GROUP BY 1 ORDER BY 2 DESC LIMIT 3")
    assert (view["kind"], view["title"]) == ("ranking", "מדינה")
    assert view["labels"] == ["USA", "Germany", "France"]
    assert view["measures"] == {"לקוחות": [13, 11, 11]}


# Expected values from the reference queries in eval/questions.json.
@pytest.mark.parametrize("order", ["", "DESC"])
def test_years_are_shown_from_the_first_to_the_last(order):
    view = plan("SELECT strftime('%Y', OrderDate) AS year, COUNT(*) AS orders FROM Orders "
                "WHERE OrderDate >= '2019-01-01' AND OrderDate < '2023-01-01' "
                f"GROUP BY 1 ORDER BY 1 {order}")
    assert view["kind"] == "time"
    assert view["labels"] == ["2019", "2020", "2021", "2022"]
    assert view["measures"] == {"הזמנות": [1362, 1376, 1420, 1352]}


def test_months_from_the_best_to_the_worst_stay_a_ranking():
    view = charts.plan_view(["month", "orders"], [["12", 139], ["03", 130], ["07", 120]])
    assert view["kind"] == "ranking"
    assert view["labels"] == ["דצמבר", "מרץ", "יולי"]


def test_months_as_numbers_are_in_order():
    view = charts.plan_view(["month", "orders"], [[9, 1], [10, 2], [11, 3]])
    assert (view["kind"], view["labels"]) == ("time", ["ספטמבר", "אוקטובר", "נובמבר"])


def test_year_and_month_in_two_columns():
    view = charts.plan_view(["year", "month", "revenue"], [[2021, 12, 5.0], [2022, 1, 6.0]])
    assert (view["kind"], view["labels"]) == ("time", ["2021 · דצמבר", "2022 · ינואר"])


def test_month_as_text():
    view = charts.plan_view(["order_month", "orders"], [["2021-01", 5], ["2021-02", 6]])
    assert (view["kind"], view["labels"]) == ("time", ["01/2021", "02/2021"])


def test_one_value_is_a_number():
    view = plan("SELECT COUNT(*) AS customers FROM Customers")
    assert view == {"kind": "number", "title": "", "labels": [""], "measures": {"לקוחות": [93]}}


def test_id_is_not_shown_next_to_a_name():
    view = charts.plan_view(["CustomerID", "CompanyName", "revenue"],
                            [["ALFKI", "Alfreds", 3.5], ["ANATR", "Ana", 2.5]])
    assert view["labels"] == ["Alfreds", "Ana"]


def test_id_is_shown_when_there_is_no_name():
    view = charts.plan_view(["OrderID", "revenue"], [[10248, 3.5], [10249, 2.5]])
    assert (view["kind"], view["labels"]) == ("ranking", ["10248", "10249"])


def test_first_and_last_name_are_one_name():
    view = charts.plan_view(["FirstName", "LastName", "revenue"],
                            [["Nancy", "Davolio", 2], ["Janet", "Leverling", 1]])
    assert (view["title"], view["labels"]) == ("שם", ["Nancy Davolio", "Janet Leverling"])


def test_two_quantities_can_be_chosen():
    view = charts.plan_view(["CompanyName", "revenue", "orders"], [["a", 2.5, 1], ["b", 1.5, 3]])
    assert view["measures"] == {"הכנסות": [2.5, 1.5], "הזמנות": [1, 3]}


@pytest.mark.parametrize("columns, rows", [
    (["CompanyName", "revenue"], []),
    (["CompanyName", "revenue"], [["a", None], ["b", 2]]),
    (["CompanyName", "revenue"], [["a", -1], ["b", 2]]),
    (["CompanyName", "revenue"], [["a", 1], ["a", 2]]),
    (["CompanyName", "City"], [["a", "x"], ["b", "y"]]),
    (["CompanyName", "City", "Country", "revenue"], [["a", "x", "z", 1], ["b", "y", "z", 2]]),
    (["revenue", "orders"], [[1, 2], [3, 4]]),
])
def test_result_that_does_not_fit_a_chart_stays_a_table(columns, rows):
    assert charts.plan_view(columns, rows) is None


@pytest.mark.parametrize("horizontal, axis", [(True, "x"), (False, "y")])
def test_bars_start_at_zero(horizontal, axis):
    spec = charts.build_bars(["a", "b"], [0, 5], horizontal, charts.GREEN)
    json.dumps(spec)
    for layer in spec["layer"]:
        assert layer["encoding"][axis]["scale"]["domain"] == [0, 5]
    assert [row["number"] for row in spec["data"]["values"]] == [0, 5]


def test_all_zeros_do_not_break_the_bars():
    spec = charts.build_bars(["a", "b"], [0, 0], True, charts.GREEN)
    assert spec["layer"][0]["encoding"]["x"]["scale"]["domain"] == [0, 1]


def test_line_starts_at_zero_and_keeps_the_values():
    spec = charts.build_line(["2019", "2020"], [1362, 1376])
    json.dumps(spec)
    assert spec["layer"][0]["encoding"]["y"]["scale"]["zero"] is True
    assert [row["number"] for row in spec["data"]["values"]] == [1362, 1376]


@pytest.mark.parametrize("numbers, form", [
    ([1362, 1420], ",.2~f"),  # with "," alone, the axis showed 1.5e+3 and not 1,500
    ([1.2, 2.4], ",.2~f"),
    ([2_610_000, 3_720_000], ",.2~s"),
])
def test_axis_of_the_line_is_readable(numbers, form):
    spec = charts.build_line(["2021", "2022"], numbers)
    assert spec["layer"][0]["encoding"]["y"]["axis"]["format"] == form


@pytest.mark.parametrize("number, text", [
    (93, "93"), (16282, "16,282"), (29123.62657, "29,123.63"), (5.0, "5"), (-1.5, "-1.50")])
def test_number_is_written_in_full(number, text):
    assert charts.format_number(number) == text


@pytest.mark.parametrize("numbers, form", [
    ([1362, 1376.0], ",.0f"), ([280565.35, 2.5], ",.0f"), ([248.59, 7.1], ",.2f")])
def test_format_of_the_values(numbers, form):
    assert charts.choose_format(numbers) == form


def test_long_numbers_are_short_only_in_narrow_bars():
    numbers = [3_591_353.4] * 12
    names = [str(n) for n in range(12)]
    narrow = charts.build_bars(names, numbers, False, charts.BLUE)["transform"]
    wide = charts.build_bars(names, numbers, True, charts.GREEN)["transform"]
    assert ".3~s" in narrow[0]["calculate"] and ".3~s" not in narrow[1]["calculate"]
    assert ".3~s" not in wide[0]["calculate"]
