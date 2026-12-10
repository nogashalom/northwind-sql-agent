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


def test_rows_are_capped():
    result = tools.run_select_query("SELECT OrderID FROM Orders")
    assert len(result.get("rows", [])) == 50 and result["truncated"] is True


def test_wrong_column_returns_error_the_model_can_use():
    assert "no such column" in tools.run_select_query("SELECT quantity FROM Orders")["error"]


def test_slow_query_is_stopped(monkeypatch):
    monkeypatch.setattr(tools, "TIMEOUT_SECONDS", 0.2)
    sql = 'SELECT COUNT(*) FROM "Order Details" a, "Order Details" b'
    assert "stopped" in tools.run_select_query(sql)["error"]
