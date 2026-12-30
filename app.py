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
from ui import activity, board, results

# Each question has an icon. The last one has no answer in the data, on purpose.
EXAMPLES = {
    "מהן חמש המדינות עם הכי הרבה הזמנות?": ":material/public:",
    "מי חמשת הלקוחות עם הכי הרבה הכנסות ברבעון האחרון?": ":material/groups:",
    "כמה הזמנות היו בכל שנה מ-2019 עד 2022?": ":material/calendar_month:",
    "מה שולי הרווח לכל מוצר?": ":material/percent:",
}

MAX_NARROW = 5
PLACEHOLDER = "כתבו שאלה, למשל: מה היו ההכנסות בשנת 2022?"
TOTAL_QUESTION = "מי חמשת הלקוחות עם הכי הרבה הזמנות?"
INTERRUPTED = "השאלה הופסקה לפני שהגיעה תשובה. אפשר לשאול שוב."
STYLE = Path(__file__).resolve().parent / "ui" / "style.css"


def start_conversation() -> None:
    """Forget the conversation: what is on screen and what the model sees."""
    st.session_state.turns = []
    st.session_state.history = None


def choose_example(question: str) -> None:
    """Remember the example that was clicked, so this run answers it."""
    st.session_state.example = question


def choose_first() -> None:
    """Remember the question that was written on the first screen."""
    choose_example(st.session_state["first-question"])


def choose_bar(chart: str) -> None:
    """Turn a click on a bar into a question to the agent."""
    question = board.make_question(chart, st.session_state[f"chart-{chart}"].selection)
    if question:
        choose_example(question)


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
        result = run_agent(question, watch, st.session_state.history)
    except (LLMError, ValueError) as exc:
        return {"error": results.describe_error(exc), "steps": steps}
    if "error" in result:
        error = "הסוכן לא הגיע לתשובה במספר הצעדים המותר. נסו לנסח את השאלה אחרת."
        return {"error": error, "steps": result["steps"]}
    if not result["answer"]:
        return {"error": "המודל החזיר תשובה ריקה. נסו שוב.", "steps": result["steps"]}
    st.session_state.history = results.trim_history(result["messages"])
    return {"answer": result["answer"], "steps": result["steps"]}


@st.cache_data(show_spinner=False)
def load_board() -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Return the numbers of the first screen. Cached, because the database never changes."""
    return board.load_totals(), {chart: board.load_rows(chart) for chart in board.CHARTS}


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


def show_path(sql: str) -> None:
    """Show which tables the answer came from, between the question and the answer."""
    names = [results.TABLE_LABELS.get(name, name) for name in results.find_tables(sql)]
    if names:
        tables = "".join(f"<b>{html.escape(name)}</b>" for name in names)
        st.html(f'<div class="path">השאלה<i></i>{tables}<i></i>התשובה</div>')


def show_table(sql: str, result: dict[str, Any], key: str) -> None:
    """Show the rows of the last query, the CSV button and the SQL."""
    show_path(sql)
    if result["rows"]:
        table = pd.DataFrame(result["rows"], columns=results.make_unique(result["columns"]))
        config = configure_columns(table, result["columns"])
        # The first column goes on the right. A wide table keeps its order, because it scrolls.
        order = list(table.columns)[::-1] if len(table.columns) <= MAX_NARROW else None
        st.dataframe(table, hide_index=True, column_config=config, column_order=order)
        if result["truncated"]:
            st.caption(f"מוצגות {tools.MAX_ROWS} השורות הראשונות בלבד.")
        export = load_csv(sql)
        if "csv" in export:
            st.download_button(
                "הורדת התוצאה כ-CSV", export["csv"], "result.csv", "text/csv",
                key=f"csv-{key}", icon=":material/download:",
            )
            if export["truncated"]:
                st.caption(f"הקובץ כולל את {results.MAX_CSV_ROWS:,} השורות הראשונות.")
    else:
        st.caption("השאילתה לא החזירה שורות.")
    with st.expander("SQL שהורץ", icon=":material/code:"):
        st.code(sql, language="sql")


def show_steps(steps: list[dict[str, Any]]) -> None:
    """Show every tool the agent used, with its arguments and what it returned."""
    with st.expander(f"הצעדים של הסוכן ({len(steps)})", icon=":material/route:"):
        for number, step in enumerate(steps, start=1):
            failed = "error" in step["result"]
            st.markdown(f"**{number}.** `{step['tool']}` {'❌ נכשל' if failed else '✅'}")
            st.code(step["arguments"], language="json", wrap_lines=True)
            st.json(step["result"], expanded=failed)


def show_question(question: str, key: str) -> None:
    """Show the user's question."""
    with st.container(key=f"question-{key}"):
        st.markdown(results.format_answer(question))


def show_answer(turn: dict[str, Any], key: str) -> None:
    """Show the answer or the error, with everything that belongs to it."""
    if "error" in turn:
        st.error(turn["error"], icon=":material/error:")
    else:
        with st.container(key=f"text-{key}"):
            st.markdown(results.format_answer(turn["answer"]))
        query = results.find_last_query(turn["steps"])
        if query:
            show_table(*query, key)
        else:
            st.caption("לא הורצה שאילתה שהחזירה תוצאה, ולכן אין טבלה לבדיקה.")
    if turn["steps"]:
        show_steps(turn["steps"])
    st.caption(f"מודל: {turn['model']}")


def show_top(models: list[str], totals: dict[str, Any], started: bool) -> str:
    """Show the title, the model and the tables in one line, and return the chosen model."""
    with st.container(key="top", horizontal=True, vertical_alignment="center"):
        st.title("סוכן המכירות", anchor=False)
        if started:
            st.button("שיחה חדשה", on_click=start_conversation, type="primary",
                      icon=":material/add_comment:")
        with st.popover("מה יש במסד", icon=":material/database:"):
            if totals:
                st.caption(f"הזמנות מ-{totals['first']} עד {totals['last']}. "
                           "״היום״ הוא תאריך ההזמנה האחרונה.")
            for name in tools.list_tables().get("tables", []):
                label = results.TABLE_LABELS.get(name)
                st.markdown(f"{label} `{name}`" if label else f"`{name}`")
        return st.selectbox("מודל", models, format_func=lambda name: name.split("/")[-1],
                            label_visibility="collapsed", width=165)


def show_chart(chart: str, rows: list[dict[str, Any]]) -> None:
    """Show one chart of the board. A click on a bar asks the agent about it."""
    with st.container(key=f"tile-{chart}"):
        st.markdown(f"**{board.CHARTS[chart]['title']}**")
        if rows:
            st.vega_lite_chart(
                spec=board.build_chart(chart, rows), key=f"chart-{chart}",
                on_select=lambda: choose_bar(chart), selection_mode="pick")


def show_board(totals: dict[str, Any], charts: dict[str, list[dict[str, Any]]]) -> None:
    """Show the first screen: numbers from the database, and example questions."""
    st.header("מה תרצו לדעת על המכירות?", anchor=False)
    st.markdown("אני קורא את נתוני ההזמנות, הלקוחות והמוצרים, ועונה לכם בעברית. "
                "כתבו לי שאלה, או לחצו על עמודה בגרף, ותראו גם איך הגעתי לתשובה.")
    # Inside a container. An input at the bottom of the window makes Streamlit scroll down, and
    # on a small screen the page would open without its title.
    with st.container(key="first"):
        st.chat_input(PLACEHOLDER, key="first-question", on_submit=choose_first)
    # The first column is on the right.
    number, years = st.columns([1, 1.9])
    with number, st.container(key="tile-total"):
        if totals:
            st.markdown(f"**הזמנות מאז {totals['first'][-4:]}**")
            st.html(f'<div class="total">{totals["orders"]:,}</div>')
            st.markdown(f"מ-{totals['customers']} לקוחות. ההזמנה האחרונה: {totals['last']}")
        st.button(TOTAL_QUESTION, on_click=choose_example, args=(TOTAL_QUESTION,),
                  icon=":material/arrow_back:")
    with years:
        show_chart("years", charts["years"])
    countries, categories = st.columns(2)
    with countries:
        show_chart("countries", charts["countries"])
    with categories:
        show_chart("categories", charts["categories"])
    with st.container(key="examples", horizontal=True):
        for example, icon in EXAMPLES.items():
            st.button(example, icon=icon, on_click=choose_example, args=(example,))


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


st.set_page_config(page_title="סוכן המכירות", page_icon="📊", layout="wide")
st.html(STYLE)
if "turns" not in st.session_state:
    start_conversation()

turns = st.session_state.turns
new_question = st.session_state.pop("example", None)
started = bool(turns or new_question)
if started:
    new_question = st.chat_input(PLACEHOLDER) or new_question

available = results.get_models()
if not available:
    st.error("חסרה הגדרה באפליקציה: LLM_MODELS")
    st.stop()
all_totals, all_charts = load_board()
chosen_model = show_top(available, all_totals, started)

# The empty place removes the board at once. Without it, it stays on screen until the answer comes.
start = st.empty()
if not started:
    with start.container():
        show_board(all_totals, all_charts)
else:
    talk, side = st.columns([1.75, 1], gap="large")
    with side, st.container(key="panel"):
        activity_place = st.empty()
    if turns:
        activity_place.html(render_activity(turns[-1]))
    with talk, st.container(key="talk"):
        for index, past_turn in enumerate(turns):
            show_question(past_turn["question"], str(index))
            show_answer(past_turn, str(index))
        if new_question:
            number = str(len(turns))
            show_question(new_question, number)
            # Saved before the wait: a click on the page restarts it and loses everything else.
            turns.append({"question": new_question, "model": chosen_model, "steps": [],
                          "error": INTERRUPTED})
            wait_place = st.empty()
            turns[-1] = ask_agent(new_question, chosen_model, wait_place, activity_place)
            wait_place.empty()
            show_answer(turns[-1], number)
            activity_place.html(render_activity(turns[-1]))
