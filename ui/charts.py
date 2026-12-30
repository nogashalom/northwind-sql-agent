"""Turn the result of a query into a chart, when a chart fits it. No Streamlit calls here.

Every value comes from the query. The chart only compares them on the screen.
"""

import re
from typing import Any

from ui import results

MAX_BARS = 12
MONTHS = ["ינואר", "פברואר", "מרץ", "אפריל", "מאי", "יוני", "יולי", "אוגוסט", "ספטמבר",
          "אוקטובר", "נובמבר", "דצמבר"]

# Light bar, dark bar, and the track behind the bars.
BLUE = ("#8cc4f2", "#2468ad", "#d4e8f9")
GREEN = ("#96d3ad", "#2f8a5b", "#d2ebdc")

_DATE = re.compile(r"\d{4}(-\d{2}){0,2}$")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_quantity(name: str, values: list[Any]) -> bool:
    """Return True for revenue or a count, and False for a year, a month, an ID or a name."""
    return (all(_is_number(value) for value in values) and results.has_separator(name)
            and _get_time_part(name) is None)


def _get_time_part(name: str) -> str | None:
    """Return "year", "quarter", "month" or "date" if the column is a time."""
    label = results.get_column_label(name)
    parts = {"שנה": "year", "רבעון": "quarter", "חודש": "month", "תאריך הזמנה": "date"}
    if label in parts:
        return parts[label]
    return "date" if re.search(r"(^|_)(day|date|period|yearmonth|year_month)$", name.lower()) else None


def _write_time(part: str, value: Any) -> str:
    text = str(value)
    if part == "month" and text.isdigit() and 1 <= int(text) <= 12:
        return MONTHS[int(text) - 1]
    if part == "quarter" and text.isdigit():
        return f"רבעון {text}"
    if re.fullmatch(r"\d{4}-\d{2}", text):
        return f"{text[5:]}/{text[:4]}"
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return results.format_date(text)
    return text


def _is_time(name: str, values: list[Any]) -> bool:
    return _get_time_part(name) is not None or all(
        isinstance(value, str) and _DATE.match(value) for value in values)


def _make_labels(columns: list[str], rows: list[list[Any]], names: list[int]) -> list[str]:
    """Join the columns that name a row: a first and a last name, or a product and its category."""
    parts = [results.get_column_label(columns[i]) for i in names]
    between = " " if set(parts) == {"שם פרטי", "שם משפחה"} else " · "
    return [
        between.join(_write_time(_get_time_part(columns[i]) or "date", row[i]) for i in names)
        for row in rows
    ]


def plan_view(columns: list[str], rows: list[list[Any]]) -> dict[str, Any] | None:
    """Choose how to show a result: "number", "time" or "ranking". None means only a table.

    Returns "kind", "title", "labels", and "measures": the values of every quantity column.
    """
    if not rows or any(value is None for row in rows for value in row):
        return None
    values = [[row[i] for row in rows] for i in range(len(columns))]
    quantities = [i for i, name in enumerate(columns) if _is_quantity(name, values[i])]
    names = [i for i in range(len(columns)) if i not in quantities]
    # The ID of a customer says less than the name, so it is used only if there is nothing else.
    without_ids = [i for i in names if not re.search(r"(I[Dd]|_id)$|^מזהה", columns[i])]
    names = without_ids or names
    if not quantities or len(names) > 2:
        return None
    # The same column twice cannot be chosen by its name.
    measures = dict(zip(
        results.make_unique([results.get_column_label(columns[i]) for i in quantities]),
        [values[i] for i in quantities]))
    labels = _make_labels(columns, rows, names)
    title = " · ".join(results.get_column_label(columns[i]) for i in names)
    title = {"שם פרטי · שם משפחה": "שם", "שם משפחה · שם פרטי": "שם"}.get(title, title)
    if len(rows) == 1:
        return {"kind": "number", "title": title, "labels": labels, "measures": measures}
    if not names or len(set(labels)) < len(labels):
        return None
    if any(value < 0 for numbers in measures.values() for value in numbers):
        return None  # a bar from 0 cannot show it well, and the table can
    order = [tuple(_sort_key(row[i]) for i in names) for row in rows]
    if all(_is_time(columns[i], values[i]) for i in names):
        # Months from the best to the worst are a ranking. Only months in order are a line.
        if order == sorted(order, reverse=True):
            labels = labels[::-1]
            measures = {name: numbers[::-1] for name, numbers in measures.items()}
            order = order[::-1]
        if order == sorted(order) and (len(names) == 1 or _get_time_part(columns[names[0]]) == "year"):
            return {"kind": "time", "title": title, "labels": labels, "measures": measures}
    return {"kind": "ranking", "title": title, "labels": labels, "measures": measures}


def _sort_key(value: Any) -> tuple[int, Any]:
    text = str(value)
    return (0, int(text)) if text.isdigit() else (1, text)


def choose_format(numbers: list[float]) -> str:
    """Return how to write the values: 1,420 or 280,565 or 248.59."""
    if all(float(number).is_integer() for number in numbers):
        return ",.0f"
    return ",.0f" if max(numbers) >= 10_000 else ",.2f"


def format_number(number: float) -> str:
    """Return one value in full, with up to two decimals."""
    return f"{number:,.0f}" if float(number).is_integer() else f"{number:,.2f}"


def _make_rows(labels: list[str], numbers: list[float]) -> list[dict[str, Any]]:
    return [{"name": name, "number": number} for name, number in zip(labels, numbers)]


def _compare(form: str, short: str) -> list[dict[str, Any]]:
    """After a click on a bar, the others show how far they are from it: -16%."""
    chosen = "pick.number && pick.number[0]"
    return [
        {"calculate": f"{chosen} && pick.name[0] !== datum.name "
                      f"? format(datum.number / pick.number[0] - 1, '+.1%') "
                      f": format(datum.number, '{short}')", "as": "text"},
        {"calculate": f"format(datum.number, '{form}')", "as": "full"},
    ]


def build_bars(
    labels: list[str], numbers: list[float], horizontal: bool, colors: tuple[str, str, str]
) -> dict[str, Any]:
    """Return bars that start at 0. Hovering marks a bar, and a click compares the others to it."""
    light, dark, track = colors
    form = choose_format(numbers)
    # Twelve narrow bars have no room for 3,591,353, so it is 3.59M there and full on hovering.
    is_long = max(numbers) >= 10_000 and len(numbers) > 6
    short = ".3~s" if is_long and not horizontal else form
    largest = max(numbers) or 1
    names = {
        "field": "name", "type": "nominal", "sort": None, "title": None,
        "axis": {"domain": False, "ticks": False, "labelAngle": 0, "labelFontSize": 13,
                 "labelPadding": 8, "labelLimit": 170, "labelOverlap": False,
                 "orient": "right" if horizontal else "bottom"},
    }
    # Horizontal bars grow to the left, as Hebrew is read.
    values = {
        "type": "quantitative", "axis": None,
        "scale": {"domain": [0, largest], "reverse": horizontal},
    }
    across, along = ("y", "x") if horizontal else ("x", "y")
    chosen = "(pick.name ? pick.name[0] === datum.name : datum.number === " + str(largest) + ")"
    is_dark = [{"param": "over", "empty": False}, {"test": chosen}]
    # Close to the largest value, the bar is behind the number and not only the track.
    behind = f"datum.number > {largest * 0.85}"
    text = {"align": "left", "dx": 9} if horizontal else {"baseline": "top", "dy": 9}
    tooltip = [{"field": "name", "title": "שם"}, {"field": "full", "title": "ערך"}]
    return {
        "height": 36 * len(labels) if horizontal else 200,
        "background": "transparent",
        "data": {"values": _make_rows(labels, numbers)},
        "transform": _compare(form, short),
        "encoding": {across: names, "tooltip": tooltip},
        "layer": [
            {"mark": {"type": "bar", "cornerRadius": 9, "color": track, "cursor": "pointer"},
             "encoding": {along: {**values, "datum": largest}}},
            {
                "params": [
                    {"name": "pick", "select": {"type": "point", "fields": ["name", "number"]}},
                    {"name": "over", "select": {"type": "point", "on": "pointerover",
                                                "clear": "pointerout", "fields": ["name"]}},
                ],
                "mark": {"type": "bar", "cornerRadius": 9, "cursor": "pointer"},
                "encoding": {
                    along: {**values, "field": "number"},
                    "color": {"condition": [{**when, "value": dark} for when in is_dark],
                              "value": light},
                },
            },
            {
                "mark": {"type": "text", "fontSize": 14, "fontWeight": 500, "cursor": "pointer",
                         **text},
                "encoding": {
                    along: {**values, "datum": largest},
                    "text": {"field": "text"},
                    "color": {
                        "condition": {"test": f"{behind} && {chosen}", "value": "#ffffff"},
                        "value": "#15304c",
                    },
                },
            },
        ],
    }


def build_line(labels: list[str], numbers: list[float]) -> dict[str, Any]:
    """Return a line over time. The nearest point follows the pointer and shows its value."""
    light, dark, _ = BLUE
    x = {"field": "name", "type": "nominal", "sort": None, "title": None,
         "axis": {"domain": False, "ticks": False, "labelAngle": 0, "labelFontSize": 12,
                  "labelPadding": 10, "labelOverlap": "greedy"}}
    y = {"field": "number", "type": "quantitative", "title": None,
         "scale": {"zero": True, "nice": True},
         "axis": {"domain": False, "ticks": False, "tickCount": 4, "labelFontSize": 12,
                  "gridOpacity": 0.35, "format": ",.2~s" if max(numbers) >= 1_000_000 else ",.2~f"}}
    near = {"param": "near", "empty": False}
    return {
        "height": 210,
        "background": "transparent",
        "data": {"values": _make_rows(labels, numbers)},
        "transform": [
            {"calculate": f"format(datum.number, '{choose_format(numbers)}')", "as": "full"}],
        "encoding": {"x": x},
        "layer": [
            {"mark": {"type": "area", "interpolate": "monotone", "line": {"color": dark, "strokeWidth": 3},
                      "color": {"gradient": "linear", "x1": 0, "x2": 0, "y1": 0, "y2": 1,
                                "stops": [{"offset": 0, "color": "rgba(76,155,222,0.55)"},
                                          {"offset": 1, "color": "rgba(76,155,222,0.03)"}]}},
             "encoding": {"y": y}},
            {"params": [{"name": "near", "select": {
                "type": "point", "nearest": True, "on": "pointerover", "clear": "pointerout",
                "fields": ["name"]}}],
             "mark": {"type": "point", "filled": True, "stroke": "#ffffff", "strokeWidth": 2,
                      "opacity": 1},
             "encoding": {
                 "y": y,
                 "size": {"condition": {**near, "value": 260},
                          "value": 70 if len(labels) <= 24 else 0},
                 "color": {"condition": {**near, "value": "#2f8a5b"}, "value": light},
                 "tooltip": [{"field": "name", "title": "זמן"}, {"field": "full", "title": "ערך"}]}},
            {"mark": {"type": "rule", "strokeDash": [4, 4], "color": "#2f8a5b"},
             "encoding": {"opacity": {"condition": {**near, "value": 0.8}, "value": 0}}},
        ],
    }
