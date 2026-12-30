"""Tests for agent/tools.py, against the real database file."""

import json
import sqlite3

import pytest

from agent import tools


def test_list_tables_returns_real_tables():
    names = tools.list_tables()["tables"]
    assert "Orders" in names and "Order Details" in names
    assert not any(name.startswith("sqlite_") for name in names)


def test_describe_table_with_space_in_name():
    result = tools.describe_table("order details")
    assert result["table"] == "Order Details"
    assert [c["name"] for c in result["columns"]][:2] == ["OrderID", "ProductID"]
    assert len(result["sample_rows"]) == 3


def test_every_table_description_is_json():
    for name in tools.list_tables()["tables"]:
        result = tools.describe_table(name)
        assert "error" not in result
        json.dumps(result)


def test_describe_unknown_table_returns_error():
    assert "error" in tools.describe_table("inventory")


def test_connection_itself_is_read_only():
    conn = tools._connect()
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        conn.execute("DELETE FROM Shippers")
    conn.close()


@pytest.mark.parametrize("sql", [
    "SELECT COUNT(*) FROM Orders",
    "  select count(*) from Orders ;  ",
    "SELECT\nCOUNT(*)\nFROM Orders",
    "WITH o AS (SELECT * FROM Orders) SELECT COUNT(*) FROM o",
])
def test_select_queries_run(sql):
    assert tools.run_select_query(sql).get("rows") == [[16282]]


@pytest.mark.parametrize("sql", [
    "",
    "   ",
    "DELETE FROM Orders",
    "update Products set UnitPrice = 0",
    "INSERT INTO Shippers VALUES (9, 'x', 'y')",
    "DROP TABLE Orders",
    "SELECT 1; DROP TABLE Orders",
    "WITH x AS (SELECT 1) DELETE FROM Orders",
])
def test_check_rejects_everything_else(sql):
    reason = tools.check_select_only(sql)
    assert reason and "not implemented" not in reason


# The expected results in the next two tests were decided by a person, from the rule in spec.md:
# only a single SELECT statement runs.
@pytest.mark.parametrize("sql, reason", [
    ("SELECT 1; SELECT 2", "without ; in the middle"),  # The ; ends the first query, so there are two
    ("CREATE TABLE test (id)", "Start with SELECT"),  # Changes the database
    ("PRAGMA table_info(Orders)", "Start with SELECT"),  # Some PRAGMA commands change settings
])
def test_only_one_select_is_allowed(sql, reason):
    assert reason in tools.run_select_query(sql)["error"]


def test_command_hidden_in_a_table_name_is_rejected():
    result = tools.describe_table('Orders"; DROP TABLE Orders; --')
    assert "Call list_tables" in result["error"]
    assert tools.describe_table("Orders")["row_count"] == 16282


def test_rows_are_capped():
    result = tools.run_select_query("SELECT OrderID FROM Orders")
    assert len(result.get("rows", [])) == 50 and result["truncated"] is True


def test_wrong_column_returns_error_the_model_can_use():
    assert "no such column" in tools.run_select_query("SELECT quantity FROM Orders")["error"]


def test_slow_query_is_stopped(monkeypatch):
    monkeypatch.setattr(tools, "TIMEOUT_SECONDS", 0.2)
    sql = 'SELECT COUNT(*) FROM "Order Details" a, "Order Details" b'
    assert "stopped" in tools.run_select_query(sql)["error"]


@pytest.mark.parametrize("sql", [None, 5, True, ["SELECT 1"], {"query": "SELECT 1"}])
def test_sql_that_is_not_text_returns_error(sql):
    """The model can send {"sql": null}. The error must tell it what to send instead."""
    assert "text" in tools.run_select_query(sql)["error"]


@pytest.mark.parametrize("sql", ["SELECT '\ud800'", "SELECT 1 \0"])
def test_text_that_sqlite_cannot_read_returns_error(sql):
    assert "error" in tools.run_select_query(sql)
