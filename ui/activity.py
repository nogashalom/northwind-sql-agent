"""What the agent is doing, in words: every tool call as a step that a manager can follow."""

import html
import json
from typing import Any

from agent import tools
from ui import results

THINKING = "חושב מה הצעד הבא"


def read_steps(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the tool calls since the last question. "result" is None while a tool runs."""
    start = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=0)
    outputs = {m["tool_call_id"]: json.loads(m["content"])
               for m in messages[start:] if m["role"] == "tool"}
    return [
        {"tool": call["function"]["name"], "arguments": call["function"]["arguments"],
         "result": outputs.get(call["id"])}
        for message in messages[start:] for call in message.get("tool_calls") or []
    ]


def _read_argument(step: dict[str, Any], name: str) -> str:
    try:
        return str(json.loads(step["arguments"] or "{}").get(name) or "")
    except (json.JSONDecodeError, AttributeError):  # the model wrote broken JSON
        return ""


def describe_step(step: dict[str, Any]) -> dict[str, str]:
    """Return "title", "detail" and "sql" in Hebrew for one step, running or finished."""
    result, tool = step["result"], step["tool"]
    running = result is None
    table = _read_argument(step, "table")
    titles = {
        "list_tables": ("בודק אילו טבלאות יש", "בדק אילו טבלאות יש"),
        "describe_table": (f"קורא את הטבלה {results.TABLE_LABELS.get(table, table)}",
                           f"קרא את הטבלה {results.TABLE_LABELS.get(table, table)}"),
        "run_select_query": ("מריץ שאילתה", "הריץ שאילתה"),
    }
    now, done = titles.get(tool, ("מפעיל כלי לא מוכר", "ניסה כלי לא מוכר"))
    if running:
        detail = ""
    elif "error" in result:
        detail = "הצעד נכשל. הסוכן קיבל את השגיאה, ויכול לתקן."
    elif tool == "list_tables":
        detail = f"מצא {len(result['tables'])} טבלאות"
    elif tool == "describe_table":
        detail = f"{result['row_count']:,} שורות, {len(result['columns'])} עמודות"
    elif result["truncated"]:
        detail = f"קיבל את {tools.MAX_ROWS} השורות הראשונות"
    else:
        rows = len(result["rows"])
        detail = {0: "לא התקבלו שורות", 1: "קיבל שורה אחת"}.get(rows, f"קיבל {rows} שורות")
    return {"title": now if running else done, "detail": detail, "sql": _read_argument(step, "sql")}


def get_status(steps: list[dict[str, Any]]) -> str:
    """Return in a few words what the agent is doing now."""
    if steps and steps[-1]["result"] is None:
        return describe_step(steps[-1])["title"]
    return THINKING


def describe_time(seconds: int) -> str:
    """Return a time in Hebrew: one second is a word."""
    return "שנייה אחת" if seconds == 1 else f"{seconds} שניות"


def render_steps(steps: list[dict[str, Any]], end: str | None = None) -> str:
    """Return the panel as HTML. end is the last line of a finished run, or None while it works."""
    items = []
    for step in steps:
        words = describe_step(step)
        state = "now" if step["result"] is None else "failed" if "error" in step["result"] else "done"
        sql = f"<code>{html.escape(words['sql'])}</code>" if words["sql"] else ""
        detail = f"<p>{html.escape(words['detail'])}</p>" if words["detail"] else ""
        items.append(f'<li class="{state}"><b>{html.escape(words["title"])}</b>{detail}{sql}</li>')
    if end is not None:
        items.append(f'<li class="done"><b>{html.escape(end)}</b></li>')
    elif get_status(steps) == THINKING:
        items.append(f'<li class="now"><b>{THINKING}</b></li>')
    title = "מה הסוכן עושה עכשיו" if end is None else "מה הסוכן עשה"
    state = "working" if end is None else "finished"
    return f'<div class="activity {state}"><h3>{title}</h3><ol>{"".join(items)}</ol></div>'
