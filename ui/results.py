"""Prepare the agent's results for the screen. No Streamlit calls and no model calls here."""

import csv
import io
import json
import os
import re
import sqlite3
from contextlib import closing
from typing import Any

from agent import tools

MAX_CSV_ROWS = 10_000
HISTORY_TURNS = 3

TABLE_LABELS = {
    "Categories": "קטגוריות",
    "CustomerCustomerDemo": "שיוך לקוחות לפלחים",
    "CustomerDemographics": "פלחי לקוחות",
    "Customers": "לקוחות",
    "EmployeeTerritories": "אזורי מכירה של עובדים",
    "Employees": "עובדים",
    "Order Details": "שורות הזמנה",
    "Orders": "הזמנות",
    "Products": "מוצרים",
    "Regions": "מחוזות",
    "Shippers": "חברות משלוחים",
    "Suppliers": "ספקים",
    "Territories": "אזורי מכירה",
}

STATUS_MESSAGES = {
    401: "המפתח של ספק המודל לא תקין. צריך לבדוק את ההגדרה LLM_API_KEY.",
    404: "המודל שנבחר לא נמצא אצל הספק. אפשר לבחור מודל אחר בסרגל הצד.",
    413: "השיחה ארוכה מדי עבור המודל. לחצו על ״שיחה חדשה״ ושאלו שוב.",
    429: "הגענו למגבלת השימוש של ספק המודל. חכו דקה ונסו שוב, או בחרו מודל אחר.",
}


# The browser loads an image by itself, so its address could carry data out of the app.
_IMAGE = re.compile(r"!\[[^\]]*\](?:\([^)]*\)|\[[^\]]*\])?")


# 2021 and order 10248 are names, not quantities. "orders_per_year" is a quantity.
_YEAR_OR_ID = re.compile(
    r"I[Dd]$|(?:^|_)id$|(?:^|_)(?<!per_)year$|(?<!Per)Year$|%Y|^שנה$|^מזהה"
)


def get_models() -> list[str]:
    """Return the models to choose from: LLM_MODELS, separated by commas, or LLM_MODEL."""
    names = os.getenv("LLM_MODELS") or os.getenv("LLM_MODEL") or ""
    return [name.strip() for name in names.split(",") if name.strip()]


def describe_error(error: Exception) -> str:
    """Return a message in Hebrew for an error raised by create_chat or chat."""
    if isinstance(error, ValueError):
        return f"חסרה הגדרה באפליקציה: {error}"
    status = getattr(error.__cause__, "status_code", None)
    if status is None:
        return "לא הצלחנו להתחבר לספק המודל. נסו שוב בעוד רגע."
    return STATUS_MESSAGES.get(status, f"ספק המודל לא הצליח לענות (שגיאה {status}). נסו שוב.")


def format_answer(text: str) -> str:
    """Make the model's text safe for Markdown and for right-to-left display."""
    text = _IMAGE.sub("(תמונה הוסרה)", text)
    # A thin space between digits reverses the number in Hebrew text: 2 280 becomes 280 2.
    text = re.sub(r"(?<=\d)[\u00a0\u2007-\u2009\u202f](?=\d{3}(?!\d))", ",", text)
    return text.replace("$", r"\$")


def find_last_query(steps: list[dict[str, Any]]) -> tuple[str, dict[str, Any]] | None:
    """Return the SQL and the result of the last query that succeeded."""
    for step in reversed(steps):
        if step["tool"] == "run_select_query" and "error" not in step["result"]:
            return json.loads(step["arguments"])["sql"], step["result"]
    return None


def make_unique(columns: list[str]) -> list[str]:
    """Number repeated column names, because a table on screen needs unique names."""
    unique: list[str] = []
    for column in columns:
        name, number = column, 2
        while name in unique:
            name, number = f"{column} ({number})", number + 1
        unique.append(name)
    return unique


def has_separator(column: str) -> bool:
    """Return True for a quantity (1,420), and False for a year or an ID (2021)."""
    return _YEAR_OR_ID.search(column) is None


def export_csv(sql: str) -> dict[str, Any]:
    """Run the query again without the 50-row limit and return "csv" and "truncated"."""
    reason = tools.check_select_only(sql)
    if reason is not None:
        return {"error": reason}
    try:
        with closing(tools._connect()) as conn:
            cursor = conn.execute(sql)
            columns = [col[0] for col in cursor.description or []]
            rows = cursor.fetchmany(MAX_CSV_ROWS + 1)
    except sqlite3.Error as exc:
        return {"error": str(exc)}
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(columns)
    writer.writerows([tools._clean(value) for value in row] for row in rows[:MAX_CSV_ROWS])
    # The BOM at the start tells Excel that the file is UTF-8.
    return {"csv": "\ufeff" + output.getvalue(), "truncated": len(rows) > MAX_CSV_ROWS}


def trim_history(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the system prompt and the last few questions, to stay inside the token limit."""
    starts = [i for i, message in enumerate(messages) if message["role"] == "user"]
    if len(starts) <= HISTORY_TURNS:
        return messages
    return messages[:1] + messages[starts[-HISTORY_TURNS]:]
