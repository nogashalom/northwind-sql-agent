"""Tests for ui/activity.py. The results come from the real tools."""

import json

import pytest

from agent import tools
from agent.loop import call_tool
from ui import activity


def make_step(tool, arguments, running=False):
    text = json.dumps(arguments)
    return {"tool": tool, "arguments": text, "result": None if running else call_tool(tool, text)}


@pytest.mark.parametrize("tool, arguments, title, detail", [
    ("list_tables", {}, "בדק אילו טבלאות יש", "מצא 13 טבלאות"),
    ("describe_table", {"table": "Orders"}, "קרא את הטבלה הזמנות", "16,282 שורות, 14 עמודות"),
    ("run_select_query", {"sql": "SELECT 1"}, "הריץ שאילתה", "קיבל שורה אחת"),
    ("run_select_query", {"sql": "SELECT 1 WHERE 0"}, "הריץ שאילתה", "לא התקבלו שורות"),
    ("run_select_query", {"sql": "SELECT * FROM Orders"}, "הריץ שאילתה", "קיבל את 50 השורות הראשונות"),
    ("run_select_query", {"sql": "SELECT nope"}, "הריץ שאילתה", "הצעד נכשל. הסוכן קיבל את השגיאה, ויכול לתקן."),
    ("drop_table", {}, "ניסה כלי לא מוכר", "הצעד נכשל. הסוכן קיבל את השגיאה, ויכול לתקן."),
])
def test_finished_step_in_words(tool, arguments, title, detail):
    words = activity.describe_step(make_step(tool, arguments))
    assert (words["title"], words["detail"]) == (title, detail)


def test_running_step_has_no_result_yet():
    step = make_step("run_select_query", {"sql": "SELECT 1"}, running=True)
    assert activity.describe_step(step) == {"title": "מריץ שאילתה", "detail": "", "sql": "SELECT 1"}
    assert activity.get_status([step]) == "מריץ שאילתה"
    assert activity.get_status([]) == activity.THINKING


@pytest.mark.parametrize("arguments", ["{broken", "[]", "null", "", '{"sql": null}'])
def test_broken_arguments_do_not_break_the_panel(arguments):
    step = {"tool": "run_select_query", "arguments": arguments, "result": {"error": "x"}}
    assert activity.describe_step(step)["sql"] == ""


def test_steps_are_read_only_from_the_last_question():
    def ask(number):
        return {"role": "assistant", "tool_calls": [
            {"id": number, "function": {"name": "list_tables", "arguments": "{}"}}]}
    messages = [
        {"role": "system", "content": ""}, {"role": "user", "content": "a"}, ask("1"),
        {"role": "tool", "tool_call_id": "1", "content": "{}"}, {"role": "user", "content": "b"},
        ask("2"), {"role": "tool", "tool_call_id": "2", "content": json.dumps(tools.list_tables())},
        ask("3"),
    ]
    assert [step["result"] is None for step in activity.read_steps(messages)] == [False, True]
    assert activity.read_steps(messages[:1]) == []


def test_text_from_the_model_cannot_become_html():
    step = make_step("run_select_query", {"sql": "SELECT '<img src=x>'"})
    table = make_step("describe_table", {"table": "<script>"})
    shown = activity.render_steps([step, table], end="<b>")
    assert "<img" not in shown and "<script" not in shown


def test_time_in_hebrew():
    assert [activity.describe_time(n) for n in (1, 6)] == ["שנייה אחת", "6 שניות"]
