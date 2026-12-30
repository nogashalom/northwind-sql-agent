"""Tests for ui/results.py. The database is real; there is no model."""

import csv
import io
import json

import pytest

from agent import tools
from agent.llm import LLMError
from ui import results


def make_step(sql, tool="run_select_query"):
    return {"tool": tool, "arguments": json.dumps({"sql": sql}), "result": tools.run_select_query(sql)}


def test_models_are_split_by_commas(monkeypatch):
    monkeypatch.setenv("LLM_MODELS", "small, large,")
    assert results.get_models() == ["small", "large"]


def test_one_model_is_enough(monkeypatch):
    monkeypatch.delenv("LLM_MODELS", raising=False)
    monkeypatch.setenv("LLM_MODEL", "only")
    assert results.get_models() == ["only"]
    monkeypatch.delenv("LLM_MODEL")
    assert results.get_models() == []


@pytest.mark.parametrize("status, text", [(429, "מגבלת"), (401, "LLM_API_KEY"), (500, "500"), (None, "להתחבר")])
def test_provider_errors_are_explained_in_hebrew(status, text):
    error = LLMError("English text")
    error.__cause__ = Exception()
    error.__cause__.status_code = status
    assert text in results.describe_error(error)
    assert "English" not in results.describe_error(error)


def test_empty_response_is_not_called_a_connection_problem():
    message = results.describe_error(LLMError("The provider returned an empty response."))
    assert "תשובה ריקה" in message


def test_missing_setting_is_named():
    assert "LLM_API_KEY" in results.describe_error(ValueError("LLM_API_KEY is missing"))


@pytest.mark.parametrize("text, expected", [
    ("2\u202f280", "2,280"),
    ("92\u2009163\u2009184.18", "92,163,184.18"),
    ("2022 123", "2022 123"),
    ("5\u00a0לקוחות", "5\u00a0לקוחות"),
    ("$5", r"\$5"),
])
def test_format_answer(text, expected):
    assert results.format_answer(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("29\u202f123,626", "29,123.626"),  # was shown as 29,123,626, which is 1,000 times more
    ("29\u202f123,62657746477", "29,123.62657746477"),
    ("10\u202f532\u202f773,62", "10,532,773.62"),
    ("29.123,626", "29,123.626"),
    ("29\u202f123,626.", "29,123.626."),
])
def test_a_comma_before_the_decimals_becomes_a_point(text, expected):
    assert results.format_answer(text) == expected


@pytest.mark.parametrize("text", ["29,123,626", "29,123.626", "123,626", "2019,2020", "1.5, 2.5"])
def test_a_comma_that_is_not_before_decimals_stays(text):
    assert results.format_answer(text) == text


@pytest.mark.parametrize("text, expected", [
    ("שינוי של -5.2% בשנה", "שינוי של \u2066-5.2%\u2069 בשנה"),
    ("(-1,234)", "(\u2066-1,234\u2069)"),
    ("ירידה: \u221212%", "ירידה: \u2066\u221212%\u2069"),
    ("**-5%**", "**\u2066-5%\u2069**"),
    ("מ-2019 עד 2022, 10-20, 2023-10-28", "מ-2019 עד 2022, 10-20, 2023-10-28"),
    ("- 5 לקוחות", "- 5 לקוחות"),
])
def test_minus_stays_on_the_left_of_the_number(text, expected):
    assert results.format_answer(text) == expected


@pytest.mark.parametrize("sql, tables", [
    ("SELECT COUNT(*) FROM Orders", ["Orders"]),
    ('SELECT 1 AS Orders FROM "Order Details" JOIN Products USING (ProductID)',
     ["Order Details", "Products"]),
    ("WITH t AS (SELECT City FROM Customers) SELECT * FROM t", ["Customers"]),
    (('SELECT Orders.OrderID FROM Orders JOIN "Order Details" USING (OrderID) '
      "JOIN Customers USING (CustomerID)"), ["Customers", "Order Details", "Orders"]),
    ("SELECT 'Orders'", []), ("SELECT nope FROM Orders", []), ("DELETE FROM Orders", []),
])
def test_tables_that_a_query_reads(sql, tables):
    assert results.find_tables(sql) == tables


def test_two_numbers_with_a_comma_between_them_stay_apart():
    assert results.format_answer("1\u202f234,5\u202f678") == "1,234,5,678"
    assert results.format_answer("1\u202f234, 5\u202f678") == "1,234, 5,678"


@pytest.mark.parametrize("image", [
    "![x](https://example.com/?d=ALFKI)",
    "![](https://example.com/a.png)",
    "![x][1]",
    "![1]",
    "![two\nlines](https://example.com/a.png)",
])
def test_an_image_in_the_answer_is_removed(image):
    shown = results.format_answer(f"לפני {image} אחרי")
    assert shown == "לפני (תמונה הוסרה) אחרי"


def test_a_link_and_an_exclamation_mark_stay():
    text = "שלום! [קישור](https://example.com)"
    assert results.format_answer(text) == text


def test_date_is_written_day_first():
    assert results.format_date("2023-10-28") == "28/10/2023"


def test_period_of_the_data(monkeypatch):
    assert results.load_period() == ("10/07/2012", "28/10/2023")
    monkeypatch.setattr(results.tools, "run_select_query", lambda sql: {"error": "disk"})
    assert results.load_period() is None


def test_last_successful_query_is_found():
    good = make_step("SELECT COUNT(*) FROM Orders")
    steps = [good, make_step("SELECT nope FROM Orders")]
    assert results.find_last_query(steps) == ("SELECT COUNT(*) FROM Orders", good["result"])
    assert results.find_last_query(steps[1:]) is None
    assert results.find_last_query([]) is None


def test_repeated_column_names_are_numbered():
    assert results.make_unique(["a", "a", "b", "a"]) == ["a", "a (2)", "b", "a (3)"]


@pytest.mark.parametrize("column, expected", [
    ("Revenue", True),
    ("orders_count", True),
    ("amount_paid", True),
    ("orders_per_year", True),
    ("OrderID", False),
    ("customer_id", False),
    ("year", False),
    ("OrderYear", False),
    ("CAST(strftime('%Y', OrderDate) AS INTEGER)", False),
    ("שנה", False),
])
def test_only_quantities_get_a_thousands_separator(column, expected):
    assert results.has_separator(column) is expected


@pytest.mark.parametrize("column, expected", [
    ("Revenue", "הכנסות"),
    ("total_revenue", "סך הכנסות"),
    ("CompanyName", "שם חברה"),
    ("orders_count", "מספר הזמנות"),
    ("הכנסות", "הכנסות"),
    ("something_else", "something_else"),
])
def test_known_columns_have_a_hebrew_label(column, expected):
    assert results.get_column_label(column) == expected


def test_every_database_column_has_a_hebrew_label():
    for table in tools.list_tables()["tables"]:
        for column in tools.describe_table(table)["columns"]:
            assert results.get_column_label(column["name"]) != column["name"], column["name"]


def test_csv_has_all_the_rows_and_not_only_50():
    export = results.export_csv("SELECT CustomerID, CompanyName FROM Customers")
    rows = list(csv.reader(io.StringIO(export["csv"].removeprefix("\ufeff"))))
    assert rows[0] == ["CustomerID", "CompanyName"]
    assert len(rows) == 1 + 93
    assert export["truncated"] is False


def test_csv_of_a_large_table_is_cut():
    export = results.export_csv('SELECT OrderID FROM "Order Details"')
    assert export["truncated"] is True
    assert len(export["csv"].splitlines()) == 1 + results.MAX_CSV_ROWS


@pytest.mark.parametrize("sql", ["DELETE FROM Orders", "SELECT nope FROM Orders"])
def test_csv_returns_an_error_and_does_not_raise(sql):
    assert "error" in results.export_csv(sql)


def test_history_keeps_the_system_prompt_and_the_last_questions():
    messages = [{"role": "system", "content": "s"}]
    for number in range(5):
        messages += [{"role": "user", "content": str(number)}, {"role": "assistant", "content": "a"}]
    kept = results.trim_history(messages)
    assert kept[0]["role"] == "system"
    assert [m["content"] for m in kept if m["role"] == "user"] == ["2", "3", "4"]
    assert results.trim_history(messages[:3]) == messages[:3]


def test_every_table_has_a_hebrew_name():
    assert set(tools.list_tables()["tables"]) == set(results.TABLE_LABELS)
