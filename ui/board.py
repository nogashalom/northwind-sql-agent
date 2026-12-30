"""The board of the first screen: its queries, its charts and the question behind every bar."""

from typing import Any

from agent import tools
from ui import results

CATEGORY_LABELS = {
    "Beverages": "משקאות",
    "Condiments": "רטבים",
    "Confections": "ממתקים",
    "Dairy Products": "מוצרי חלב",
    "Grains/Cereals": "דגנים",
    "Meat/Poultry": "בשר ועוף",
    "Produce": "פירות וירקות",
    "Seafood": "מאכלי ים",
}

# "name" is the value in the database. Only full years: the data starts and ends in mid-year.
CHARTS: dict[str, dict[str, Any]] = {
    "years": {
        "title": "הזמנות בכל שנה",
        "sql": "SELECT strftime('%Y', OrderDate) AS name, COUNT(*) FROM Orders "
               "WHERE OrderDate >= '2016-01-01' AND OrderDate < '2023-01-01' GROUP BY name",
        "question": "כמה הזמנות היו בכל חודש בשנת {name}?",
        "colors": ("#8cc4f2", "#2468ad"), "horizontal": False, "format": ",",
    },
    "countries": {
        "title": "המדינות עם הכי הרבה הזמנות",
        "sql": "SELECT c.Country, COUNT(*) AS number FROM Orders o "
               "JOIN Customers c ON c.CustomerID = o.CustomerID "
               "GROUP BY c.Country ORDER BY number DESC LIMIT 5",
        "question": "מי חמשת הלקוחות עם הכי הרבה הכנסות ב-{name}?",
        "colors": ("#96d3ad", "#2f8a5b"), "horizontal": True, "format": ",",
    },
    "categories": {
        "title": "הקטגוריות המובילות בהכנסות, במיליונים",
        "sql": "SELECT c.CategoryName, "
               "SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) / 1000000 AS revenue "
               'FROM "Order Details" od JOIN Products p ON p.ProductID = od.ProductID '
               "JOIN Categories c ON c.CategoryID = p.CategoryID "
               "GROUP BY c.CategoryName ORDER BY revenue DESC LIMIT 5",
        "question": "מהם חמשת המוצרים עם הכי הרבה הכנסות בקטגוריה {name}?",
        "colors": ("#a3b5c8", "#46698c"), "horizontal": True, "format": ",.1f",
    },
}


def load_rows(chart: str) -> list[dict[str, Any]]:
    """Run the query of one chart and return "name", "label" and "value" for every bar."""
    rows = tools.run_select_query(CHARTS[chart]["sql"]).get("rows", [])
    return [
        {"name": name, "label": CATEGORY_LABELS.get(name, name), "value": value}
        for name, value in rows
    ]


def load_totals() -> dict[str, Any]:
    """Return the number of orders and customers, and the first and the last order date."""
    result = tools.run_select_query(
        "SELECT COUNT(*), (SELECT COUNT(*) FROM Customers), "
        "MIN(date(OrderDate)), MAX(date(OrderDate)) FROM Orders"
    )
    if "error" in result:
        return {}
    orders, customers, first, last = result["rows"][0]
    return {
        "orders": orders, "customers": customers,
        "first": results.format_date(first), "last": results.format_date(last),
    }


def make_question(chart: str, selection: dict[str, Any]) -> str | None:
    """Return the question behind the bar that was clicked, or None if the click was elsewhere."""
    picked = selection.get("pick") or []
    if not picked:
        return None
    return CHARTS[chart]["question"].format(name=picked[0]["name"])


def build_chart(chart: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Return a Vega-Lite chart. Bars start at 0, and the largest one is darker."""
    config = CHARTS[chart]
    light, dark = config["colors"]
    largest = max(row["value"] for row in rows)
    names = {
        "field": "label", "type": "nominal", "sort": None, "title": None,
        "axis": {"domain": False, "ticks": False, "labelAngle": 0, "labelFontSize": 13,
                 "labelPadding": 8, "labelLimit": 160,
                 "orient": "right" if config["horizontal"] else "bottom"},
    }
    # In a horizontal chart the bars grow to the left, as Hebrew is read.
    values = {
        "field": "value", "type": "quantitative", "axis": None,
        "scale": {"domain": [0, largest], "reverse": config["horizontal"]},
    }
    x, y = (values, names) if config["horizontal"] else (names, values)
    # The numbers are inside the bars, so they can be read in the light and in the dark mode.
    inside = {"align": "left", "dx": 8} if config["horizontal"] else {"baseline": "top", "dy": 8}
    is_dark = [{"param": "over", "empty": False}, {"test": f"datum.value === {largest}"}]
    return {
        "height": 128,
        "background": "transparent",
        "data": {"values": rows},
        "encoding": {"x": x, "y": y},
        "layer": [
            {
                "params": [
                    {"name": "pick", "select": {"type": "point", "fields": ["name"]}},
                    {"name": "over", "select": {"type": "point", "on": "pointerover",
                                                "clear": "pointerout", "fields": ["name"]}},
                ],
                "mark": {"type": "bar", "cornerRadius": 8, "cursor": "pointer"},
                "encoding": {
                    "color": {
                        "condition": [{**when, "value": dark} for when in is_dark],
                        "value": light,
                    },
                    "tooltip": {"value": "לחיצה שואלת את הסוכן"},
                },
            },
            {
                "mark": {"type": "text", "fontSize": 13, "cursor": "pointer", **inside},
                "encoding": {
                    "text": {"field": "value", "format": config["format"]},
                    "color": {
                        "condition": [{**when, "value": "#ffffff"} for when in is_dark],
                        "value": "#15304c",
                    },
                },
            },
        ],
    }
