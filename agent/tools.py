"""The agent's three tools. Each returns a JSON-serializable dict and never raises."""

import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "northwind.db"
MAX_ROWS = 50
SAMPLE_ROWS = 3
TIMEOUT_SECONDS = 15


def _connect() -> sqlite3.Connection:
    """Open the database read-only, with a time limit on each query."""
    conn = sqlite3.connect(DB_PATH.as_uri() + "?mode=ro", uri=True)
    deadline = time.monotonic() + TIMEOUT_SECONDS
    conn.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
    return conn


def _clean(value: Any) -> Any:
    """Make a cell safe for JSON: pictures are stored as bytes."""
    return "<binary>" if isinstance(value, bytes) else value


def _table_names(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute(
        "SELECT name FROM sqlite_master "
        "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    )
    return [row[0] for row in rows]


def list_tables() -> dict[str, Any]:
    """Return the names of the tables in the database."""
    try:
        with closing(_connect()) as conn:
            return {"tables": _table_names(conn)}
    except sqlite3.Error as exc:
        return {"error": str(exc)}


def describe_table(table: str) -> dict[str, Any]:
    """Return a table's columns, foreign keys, row count and sample rows."""
    try:
        with closing(_connect()) as conn:
            # A table name cannot be a query parameter, so accept only known names.
            known = {name.lower(): name for name in _table_names(conn)}
            name = known.get(str(table).strip().lower())
            if name is None:
                return {"error": f"no such table: {table}. Call list_tables."}
            info = conn.execute(f'PRAGMA table_info("{name}")').fetchall()
            keys = conn.execute(f'PRAGMA foreign_key_list("{name}")').fetchall()
            count = conn.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
            sample = conn.execute(f'SELECT * FROM "{name}" LIMIT {SAMPLE_ROWS}')
            return {
                "table": name,
                "row_count": count,
                "columns": [{"name": c[1], "type": c[2]} for c in info],
                "foreign_keys": [f"{k[3]} -> {k[2]}.{k[4] or k[3]}" for k in keys],
                "sample_rows": [[_clean(v) for v in row] for row in sample],
            }
    except sqlite3.Error as exc:
        return {"error": str(exc)}


def check_select_only(sql: str) -> str | None:
    """Return None if sql is one read-only query, otherwise the reason it is rejected.

    The reason goes back to the model as an observation, so write it as something
    the model can act on.
    """
    # The arguments come from the model, so sql can be null, a number or a list.
    if not isinstance(sql, str):
        return "sql must be text. Send one SELECT query as a string."

    body = sql.strip().rstrip(";").strip()
    if not body:
        return "The query is empty. Send one SELECT query."

    # 1. more than one statement
    if ";" in body:
        return "Send only one statement, without ; in the middle."

    # 2. does not start with SELECT or WITH
    first_word = body.split()[0].upper()
    if first_word not in ("SELECT", "WITH"):
        return "Only read queries are allowed. Start with SELECT or WITH."
    # 3. contains a forbidden word
    for word in body.upper().split():
        if word in ("INSERT", "UPDATE", "DELETE", "DROP"):
            return f"{word} is not allowed. The database is read-only."
    return None

def run_select_query(sql: str) -> dict[str, Any]:
    """Run one SELECT query and return up to MAX_ROWS rows."""
    reason = check_select_only(sql)
    if reason is not None:
        return {"error": reason}
    try:
        with closing(_connect()) as conn:
            cursor = conn.execute(sql)
            columns = [col[0] for col in cursor.description or []]
            rows = cursor.fetchmany(MAX_ROWS + 1)
            return {
                "columns": columns,
                "rows": [[_clean(v) for v in row] for row in rows[:MAX_ROWS]],
                "truncated": len(rows) > MAX_ROWS,
            }
    except sqlite3.Error as exc:
        if str(exc) == "interrupted":
            return {"error": f"query stopped after {TIMEOUT_SECONDS} seconds. Simplify it."}
        return {"error": str(exc)}
    except UnicodeEncodeError:
        return {"error": "The query contains a character that is not valid text."}
