"""The Streamlit app: a sales manager asks, the agent answers and shows its work.

Settings: LLM_API_KEY, LLM_BASE_URL, and LLM_MODELS (names separated by commas) or LLM_MODEL.
Streamlit also reads them from .streamlit/secrets.toml, or from Secrets in the cloud.
"""

import html
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from agent import tools
from agent.llm import LLMError, create_chat
from agent.loop import run_agent
from ui import activity, charts, results

# Each question has an icon.
EXAMPLES = {
    "מהן חמש המדינות עם הכי הרבה הזמנות?": ":material/public:",
    "מי חמשת הלקוחות עם הכי הרבה הכנסות ברבעון האחרון?": ":material/groups:",
    "מה היו ההכנסות בכל חודש בשנת 2022?": ":material/show_chart:",
    "כמה לקוחות יש לנו?": ":material/tag:",
}

MAX_NARROW = 5
PLACEHOLDER = "כתבו שאלה, למשל: מה היו ההכנסות בשנת 2022?"
INTERRUPTED = "השאלה הופסקה לפני שהגיעה תשובה. אפשר לשאול שוב."
STYLE = Path(__file__).resolve().parent / "ui" / "style.css"


def start_conversation() -> None:
    """Open an empty conversation. It joins the list in the sidebar with its first question."""
    st.session_state.conversation = {
        "id": len(st.session_state.conversations), "turns": [], "history": None}


def open_conversation(past: dict[str, Any]) -> None:
    """Return to an earlier conversation: what is on screen and what the model sees."""
    st.session_state.conversation = past


def choose_example(question: str) -> None:
    """Remember the example that was clicked, so this run answers it."""
    st.session_state.example = question


def choose_first() -> None:
    """Remember the question that was written on the first screen."""
    choose_example(st.session_state["first-question"])


def answer_question(
    question: str, model: str, show: Callable[[list[dict[str, Any]]], None]
) -> dict[str, Any]:
    """Run the agent and return "answer" or "error" in Hebrew, with "steps".

    show(steps) is called before every request to the model and before every tool.
    """
    steps: list[dict[str, Any]] = []

    def watch(messages: list[dict[str, Any]], tool_list: list[dict[str, Any]]) -> Any:
        steps[:] = activity.read_steps(messages)
        show(steps)
        reply = chat(messages, tool_list)
        if reply.tool_calls:
            show(activity.read_steps([*messages, reply.model_dump(exclude_none=True)]))
        return reply

    try:
        chat = create_chat(model)
        result = run_agent(question, watch, st.session_state.conversation["history"])
    except (LLMError, ValueError) as exc:
        return {"error": results.describe_error(exc), "steps": steps}
    if "error" in result:
        error = "הסוכן לא הגיע לתשובה במספר הצעדים המותר. נסו לנסח את השאלה אחרת."
        return {"error": error, "steps": result["steps"]}
    if not result["answer"]:
        return {"error": "המודל החזיר תשובה ריקה. נסו שוב.", "steps": result["steps"]}
    st.session_state.conversation["history"] = results.trim_history(result["messages"])
    return {"answer": result["answer"], "steps": result["steps"]}


@st.cache_data(show_spinner=False, max_entries=50)
def load_csv(sql: str) -> dict[str, Any]:
    """Return the full result as CSV. Cached, because the screen is redrawn on every click."""
    return results.export_csv(sql)


def configure_columns(table: pd.DataFrame, columns: list[str]) -> dict[str, Any]:
    """Return how to show each column: a Hebrew header, bars for quantities, and the year 2021."""
    labels = results.make_unique([results.get_column_label(column) for column in columns])
    config = {}
    for name, column, label in zip(table.columns, columns, labels):
        values = table[name]
        if not pd.api.types.is_numeric_dtype(values):
            config[name] = st.column_config.Column(label)
        elif not results.has_separator(column):
            # "plain" can show 2019 as 2019.0000000000002, so years and IDs use %d.
            config[name] = st.column_config.NumberColumn(label, format="%d")
        elif len(table) > 1 and len(columns) <= MAX_NARROW and values.min() >= 0 < values.max():
            # Bars start at 0, so their length is the true ratio between the rows.
            config[name] = st.column_config.ProgressColumn(
                label, format="localized", min_value=0, max_value=float(values.max()))
        else:
            config[name] = st.column_config.NumberColumn(label, format="localized")
    return config


def show_chart(view: dict[str, Any], key: str) -> None:
    """Show the result as a chart. Changing the view or the measure does not ask the agent again."""
    titles, numbers = view["labels"], view["measures"]
    if view["kind"] == "number":
        with st.container(key=f"number-{key}"):
            if titles[0]:
                st.markdown(f"**{results.format_answer(titles[0])}**")
            for name, column in zip(numbers, st.columns(len(numbers))):
                value = html.escape(charts.format_number(numbers[name][0]))
                column.html(f'<div class="total"><bdi>{value}</bdi></div>')
                column.markdown(results.format_answer(name))
        return
    over_time = view["kind"] == "time"
    with st.container(key=f"{view['kind']}-{key}"):
        with st.container(key=f"choices-{key}", horizontal=True):
            measure = st.segmented_control(
                "מה להציג", list(numbers), default=next(iter(numbers)), required=True,
                key=f"measure-{key}", label_visibility="collapsed",
            ) if len(numbers) > 1 else next(iter(numbers))
            form = st.segmented_control(
                "צורת הגרף", ["קו", "עמודות"], default="קו", required=True,
                key=f"form-{key}", label_visibility="collapsed",
            ) if over_time and len(titles) <= charts.MAX_BARS else "קו"
        st.markdown(f"**{results.format_answer(measure)} לפי {results.format_answer(view['title'])}**")
        values = numbers[measure]
        if over_time and form == "קו":
            spec = charts.build_line(titles, values)
        else:
            colors = charts.BLUE if over_time else charts.GREEN
            spec = charts.build_bars(titles[:charts.MAX_BARS], values[:charts.MAX_BARS],
                                     horizontal=not over_time, colors=colors)
            st.caption("לחצו על עמודה כדי להשוות אליה את האחרות. לחיצה נוספת מבטלת.")
        st.vega_lite_chart(spec=spec, key=f"chart-{key}-{form}")
        if not over_time and len(titles) > charts.MAX_BARS:
            st.caption(f"בגרף מופיעות {charts.MAX_BARS} השורות הראשונות. הכול מופיע בטבלה.")


def show_rows(result: dict[str, Any]) -> None:
    """Show the rows of a result as a table."""
    table = pd.DataFrame(result["rows"], columns=results.make_unique(result["columns"]))
    config = configure_columns(table, result["columns"])
    # The first column goes on the right. A wide table keeps its order, because it scrolls.
    order = list(table.columns)[::-1] if len(table.columns) <= MAX_NARROW else None
    st.dataframe(table, hide_index=True, column_config=config, column_order=order)
    if result["truncated"]:
        st.caption(f"מוצגות {tools.MAX_ROWS} השורות הראשונות בלבד.")


def show_result(result: dict[str, Any], key: str) -> bool:
    """Show the last query as a chart if one fits, or as a table. Return True for a chart."""
    if not result["rows"]:
        st.caption("השאילתה לא החזירה שורות.")
        return False
    view = charts.plan_view(result["columns"], result["rows"])
    if view is None:
        show_rows(result)
        return False
    show_chart(view, key)
    return True


def show_steps(steps: list[dict[str, Any]]) -> None:
    """Show every tool the agent used, with its arguments and what it returned."""
    for number, step in enumerate(steps, start=1):
        failed = "error" in step["result"]
        st.markdown(f"**{number}.** `{step['tool']}` {'❌ נכשל' if failed else '✅'}")
        st.code(step["arguments"], language="json", wrap_lines=True)
        st.json(step["result"], expanded=failed)


def show_details(turn: dict[str, Any], query: Any, has_chart: bool, key: str) -> None:
    """Show one line of buttons that open what the answer is based on."""
    with st.container(key=f"details-{key}", horizontal=True):
        if has_chart:
            with st.popover("הטבלה", icon=":material/table:"):
                show_rows(query[1])
        if query:
            with st.popover("SQL", icon=":material/code:"):
                st.code(query[0], language="sql")
        if turn["steps"]:
            with st.popover(f"הצעדים ({len(turn['steps'])})", icon=":material/route:"):
                show_steps(turn["steps"])
        export = load_csv(query[0]) if query and query[1]["rows"] else {}
        if "csv" in export:
            st.download_button(
                "הורדת CSV", export["csv"], "result.csv", "text/csv",
                key=f"csv-{key}", icon=":material/download:",
            )
    if export.get("truncated"):
        st.caption(f"הקובץ כולל את {results.MAX_CSV_ROWS:,} השורות הראשונות.")


def show_question(question: str, key: str) -> None:
    """Show the user's question."""
    with st.container(key=f"question-{key}"):
        st.markdown(results.format_answer(question))


def show_answer(turn: dict[str, Any], key: str) -> None:
    """Show the answer or the error, with everything that belongs to it."""
    query, has_chart = None, False
    if "error" in turn:
        st.error(turn["error"], icon=":material/error:")
    else:
        with st.container(key=f"text-{key}"):
            st.markdown(results.format_answer(turn["answer"]))
        query = results.find_last_query(turn["steps"])
        if query:
            has_chart = show_result(query[1], key)
        else:
            st.caption("לא הורצה שאילתה שהחזירה תוצאה, ולכן אין טבלה לבדיקה.")
    show_details(turn, query, has_chart, key)
    st.caption(f"מודל: {turn['model']}")


def show_sidebar(models: list[str]) -> str:
    """Show the choice of model and what the database holds, and return the chosen model."""
    with st.sidebar:
        model = st.selectbox("מודל", models, format_func=lambda name: name.split("/")[-1])
        period = results.load_period()
        if period:
            st.markdown("**תקופת הנתונים**")
            st.caption(f"הזמנות מ-{period[0]} עד {period[1]}. ״היום״ הוא תאריך ההזמנה האחרונה.")
        names = tools.list_tables().get("tables", [])
        with st.expander(f"הטבלאות במסד ({len(names)})", icon=":material/database:"):
            for name in names:
                label = results.TABLE_LABELS.get(name)
                st.markdown(f"{label}  \n`{name}`" if label else f"`{name}`")
    return model


def show_history() -> None:
    """List the conversations of this visit in the sidebar, the newest first."""
    if not st.session_state.conversations:
        return
    with st.sidebar, st.container(key="history"):
        st.markdown("**השיחות שלי**")
        for past in reversed(st.session_state.conversations):
            # The open one cannot be clicked: during the wait, a click would stop the answer.
            st.button(results.format_answer(past["turns"][0]["question"]), key=f"past-{past['id']}",
                      on_click=open_conversation, args=(past,), type="tertiary", width="stretch",
                      disabled=past is st.session_state.conversation)


def show_top(started: bool) -> None:
    """Show the name of the app, and the button that starts again."""
    with st.container(key="top", horizontal=True, vertical_alignment="center"):
        st.title("סוכן המכירות", anchor=False)
        if started:
            st.button("שיחה חדשה", on_click=start_conversation, type="primary",
                      icon=":material/add_comment:")


def show_start() -> None:
    """Show the first screen: only a place to write, and example questions."""
    with st.container(key="start"):
        st.header("מה תרצו לדעת על המכירות?", anchor=False)
        st.markdown("כתבו לי שאלה בעברית. אבדוק בנתוני ההזמנות, הלקוחות והמוצרים, "
                    "ואחזור עם תשובה, גרף והדרך שבה הגעתי אליה.")
        # Inside a container. An input at the bottom of the window makes Streamlit scroll down,
        # and on a small screen the page would open without its title.
        with st.container(key="first"):
            st.chat_input(PLACEHOLDER, key="first-question", on_submit=choose_first)
        st.markdown("או התחילו מאחת השאלות האלה:")
        with st.container(key="examples"):
            for example, icon in EXAMPLES.items():
                st.button(example, icon=icon, on_click=choose_example, args=(example,),
                          width="stretch")


def render_activity(turn: dict[str, Any]) -> str:
    """Return the panel of a finished question."""
    if turn.get("error") == INTERRUPTED:
        end = "נעצר באמצע"
    elif "error" in turn:
        end = "נעצר בלי תשובה"
    else:
        end = f"ניסח תשובה, אחרי {activity.describe_time(turn['seconds'])}"
    return activity.render_steps(turn["steps"], end)


def ask_agent(question: str, model: str, wait: Any, panel: Any) -> dict[str, Any]:
    """Answer a question while the page shows every step as it happens."""
    def show(steps: list[dict[str, Any]]) -> None:
        wait.html(f'<div class="wait">{html.escape(activity.get_status(steps))}...</div>')
        panel.html(activity.render_steps(steps))

    show([])
    began = time.monotonic()
    outcome = answer_question(question, model, show)
    return {"question": question, "model": model, **outcome,
            "seconds": max(1, round(time.monotonic() - began))}


st.set_page_config(page_title="סוכן המכירות", page_icon="📊", layout="wide",
                   initial_sidebar_state=230)
st.html(STYLE)
if "conversations" not in st.session_state:
    st.session_state.conversations = []
    start_conversation()

conversation = st.session_state.conversation
turns = conversation["turns"]
new_question = st.session_state.pop("example", None)
started = bool(turns or new_question)
if started:
    new_question = st.chat_input(PLACEHOLDER) or new_question

available = results.get_models()
if not available:
    st.error("חסרה הגדרה באפליקציה: LLM_MODELS")
    st.stop()
chosen_model = show_sidebar(available)
if new_question:
    if not turns:
        st.session_state.conversations.append(conversation)
    # Saved before the wait: a click on the page restarts it and loses everything else.
    turns.append({"question": new_question, "model": chosen_model, "steps": [], "error": INTERRUPTED})
show_history()
show_top(started)

# The empty place removes the first screen at once. Without it, it stays on screen until the answer comes.
start = st.empty()
if not started:
    with start.container():
        show_start()
else:
    talk, side = st.columns([1.75, 1], gap="large")
    with side, st.container(key="panel"):
        activity_place = st.empty()
    if not new_question:
        activity_place.html(render_activity(turns[-1]))
    with talk, st.container(key="talk"):
        for index, past_turn in enumerate(turns[:-1] if new_question else turns):
            # With the conversation in the key, a choice in one chart does not move to another.
            show_question(past_turn["question"], f"{conversation['id']}-{index}")
            show_answer(past_turn, f"{conversation['id']}-{index}")
        if new_question:
            number = f"{conversation['id']}-{len(turns) - 1}"
            show_question(new_question, number)
            wait_place = st.empty()
            turns[-1] = ask_agent(new_question, chosen_model, wait_place, activity_place)
            wait_place.empty()
            show_answer(turns[-1], number)
            activity_place.html(render_activity(turns[-1]))
