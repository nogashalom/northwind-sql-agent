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

# Keys are lower case without signs, so TotalRevenue and total_revenue are the same.
COLUMN_LABELS = {
    # columns of the database
    "address": "כתובת",
    "birthdate": "תאריך לידה",
    "categoryid": "מזהה קטגוריה",
    "categoryname": "קטגוריה",
    "city": "עיר",
    "companyname": "שם חברה",
    "contactname": "איש קשר",
    "contacttitle": "תפקיד איש קשר",
    "country": "מדינה",
    "customerdesc": "תיאור פלח",
    "customerid": "מזהה לקוח",
    "customertypeid": "מזהה פלח",
    "description": "תיאור",
    "discontinued": "הופסק",
    "discount": "הנחה",
    "employeeid": "מזהה עובד",
    "extension": "שלוחה",
    "fax": "פקס",
    "firstname": "שם פרטי",
    "freight": "דמי משלוח",
    "hiredate": "תאריך העסקה",
    "homepage": "אתר",
    "homephone": "טלפון בבית",
    "lastname": "שם משפחה",
    "notes": "הערות",
    "orderdate": "תאריך הזמנה",
    "orderid": "מזהה הזמנה",
    "phone": "טלפון",
    "photo": "תמונה",
    "photopath": "נתיב תמונה",
    "picture": "תמונה",
    "postalcode": "מיקוד",
    "productid": "מזהה מוצר",
    "productname": "מוצר",
    "quantity": "כמות",
    "quantityperunit": "כמות ביחידה",
    "region": "אזור",
    "regiondescription": "מחוז",
    "regionid": "מזהה מחוז",
    "reorderlevel": "רמת הזמנה מחדש",
    "reportsto": "מזהה מנהל",
    "requireddate": "תאריך נדרש",
    "shipaddress": "כתובת למשלוח",
    "shipcity": "עיר למשלוח",
    "shipcountry": "מדינה למשלוח",
    "shipname": "שם למשלוח",
    "shippostalcode": "מיקוד למשלוח",
    "shipregion": "אזור למשלוח",
    "shipvia": "מזהה משלח",
    "shippeddate": "תאריך משלוח",
    "shipperid": "מזהה משלח",
    "supplierid": "מזהה ספק",
    "territorydescription": "אזור מכירה",
    "territoryid": "מזהה אזור מכירה",
    "title": "תפקיד",
    "titleofcourtesy": "תואר",
    "unitprice": "מחיר ליחידה",
    "unitsinstock": "יחידות במלאי",
    "unitsonorder": "יחידות בהזמנה",
    # names that a model often gives to a calculated column
    "revenue": "הכנסות",
    "totalrevenue": "סך הכנסות",
    "sales": "מכירות",
    "totalsales": "סך מכירות",
    "year": "שנה",
    "orderyear": "שנה",
    "month": "חודש",
    "ordermonth": "חודש",
    "quarter": "רבעון",
    "count": "מספר",
    "orders": "הזמנות",
    "ordercount": "מספר הזמנות",
    "orderscount": "מספר הזמנות",
    "numorders": "מספר הזמנות",
    "numberoforders": "מספר הזמנות",
    "totalorders": "מספר הזמנות",
    "customer": "לקוח",
    "customername": "לקוח",
    "customers": "לקוחות",
    "customercount": "מספר לקוחות",
    "customerscount": "מספר לקוחות",
    "employee": "עובד",
    "employeename": "עובד",
    "fullname": "שם מלא",
    "product": "מוצר",
    "products": "מוצרים",
    "productcount": "מספר מוצרים",
    "productscount": "מספר מוצרים",
    "supplier": "ספק",
    "suppliername": "ספק",
    "supplierscount": "מספר ספקים",
    "shipper": "חברת משלוחים",
    "shippername": "חברת משלוחים",
    "category": "קטגוריה",
    "unitssold": "יחידות שנמכרו",
    "totalunits": "סך יחידות",
    "totalquantity": "סך כמות",
    "quantitysold": "כמות שנמכרה",
    "avgordervalue": "שווי הזמנה ממוצע",
    "averageordervalue": "שווי הזמנה ממוצע",
    "avgorderrevenue": "הכנסה ממוצעת להזמנה",
    "avgfreight": "דמי משלוח ממוצעים",
    "totaldiscount": "סך הנחות",
    "percent": "אחוז",
    "percentage": "אחוז",
    "percentchange": "אחוז שינוי",
    "pctchange": "אחוז שינוי",
}

STATUS_MESSAGES = {
    401: "המפתח של ספק המודל לא תקין. צריך לבדוק את ההגדרה LLM_API_KEY.",
    404: "המודל שנבחר לא נמצא אצל הספק. אפשר לבחור מודל אחר בסרגל הצד.",
    413: "השיחה ארוכה מדי עבור המודל. לחצו על ״שיחה חדשה״ ושאלו שוב.",
    429: "הגענו למגבלת השימוש של ספק המודל. חכו דקה ונסו שוב, או בחרו מודל אחר.",
}


# The browser loads an image by itself, so its address could carry data out of the app.
_IMAGE = re.compile(r"!\[[^\]]*\](?:\([^)]*\)|\[[^\]]*\])?")


# Special spaces that models put between thousands.
_SPACE = r"\u00a0\u2007-\u2009\u202f"

# A comma before the decimals, after a space or a point between thousands: 29 123,626.
_DECIMAL_COMMA = re.compile(
    rf"(?<![\d.,])(\d{{1,3}}(?:[{_SPACE}.]\d{{3}})+),(\d+)(?!\d|[{_SPACE}.,]\d)"
)


# A minus that opens a number: -5.2% but not the hyphen in 10-20 or before a year in Hebrew.
_NEGATIVE = re.compile(r"(?<![\w.,-])[-\u2212]\$?\d[\d.,]*(?<![.,])%?")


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
    if error.__cause__ is None:
        return "ספק המודל החזיר תשובה ריקה. נסו לשאול שוב."
    status = getattr(error.__cause__, "status_code", None)
    if status is None:
        return "לא הצלחנו להתחבר לספק המודל. נסו שוב בעוד רגע."
    return STATUS_MESSAGES.get(status, f"ספק המודל לא הצליח לענות (שגיאה {status}). נסו שוב.")


def format_answer(text: str) -> str:
    """Make the model's text safe for Markdown and for right-to-left display."""
    text = _IMAGE.sub("(תמונה הוסרה)", text)
    # Must come first: with only the next rule, 29 123,626 becomes 29,123,626.
    text = _DECIMAL_COMMA.sub(lambda m: re.sub(r"\D", ",", m[1]) + "." + m[2], text)
    # A thin space between digits reverses the number in Hebrew text: 2 280 becomes 280 2.
    text = re.sub(rf"(?<=\d)[{_SPACE}](?=\d{{3}}(?!\d))", ",", text)
    # In Hebrew text the minus moves to the other side. The two signs keep the number as it is.
    text = _NEGATIVE.sub("\u2066\\g<0>\u2069", text)
    return text.replace("$", r"\$")


def format_date(day: str) -> str:
    """Return 2023-10-28 as 28/10/2023."""
    return "/".join(reversed(day.split("-")))


def load_period() -> tuple[str, str] | None:
    """Return the first and the last order date in the database."""
    result = tools.run_select_query("SELECT MIN(date(OrderDate)), MAX(date(OrderDate)) FROM Orders")
    if "error" in result:
        return None
    first, last = result["rows"][0]
    return format_date(first), format_date(last)


def find_last_query(steps: list[dict[str, Any]]) -> tuple[str, dict[str, Any]] | None:
    """Return the SQL and the result of the last query that succeeded."""
    for step in reversed(steps):
        if step["tool"] == "run_select_query" and "error" not in step["result"]:
            return json.loads(step["arguments"])["sql"], step["result"]
    return None


def find_tables(sql: str) -> list[str]:
    """Return the tables that a query reads, from SQLite's own plan. Does not run the query."""
    if tools.check_select_only(sql) is not None:
        return []
    try:
        with closing(tools._connect()) as conn:
            # A table and its indexes start at different pages, and the plan names the page.
            pages = dict(conn.execute("SELECT rootpage, tbl_name FROM sqlite_master"))
            plan = conn.execute(f"EXPLAIN {sql}").fetchall()
    except sqlite3.Error:
        return []
    return sorted({pages[row[3]] for row in plan if row[1] == "OpenRead" and row[3] in pages})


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


def get_column_label(column: str) -> str:
    """Return the Hebrew name of a column, or the name itself if it is not known."""
    return COLUMN_LABELS.get(re.sub(r"[^a-z0-9]", "", column.lower()), column)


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
