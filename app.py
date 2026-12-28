"""The Streamlit app: a sales manager asks, the agent answers and shows its work.

Settings: LLM_API_KEY, LLM_BASE_URL, and LLM_MODELS (names separated by commas) or LLM_MODEL.
Streamlit also reads them from .streamlit/secrets.toml, or from Secrets in the cloud.
"""

import html
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from agent import tools
from agent.llm import LLMError, create_chat
from agent.loop import run_agent
from ui import results

# Each question has an icon. The last one has no answer in the data, on purpose.
EXAMPLES = {
    "מהן חמש המדינות עם הכי הרבה הזמנות?": ":material/public:",
    "מי חמשת הלקוחות עם הכי הרבה הכנסות ברבעון האחרון?": ":material/groups:",
    "כמה הזמנות היו בכל שנה מ-2019 עד 2022?": ":material/calendar_month:",
    "מה שולי הרווח לכל מוצר?": ":material/percent:",
}

MAX_NARROW = 5
INTERRUPTED = "השאלה הופסקה לפני שהגיעה תשובה. אפשר לשאול שוב."
STYLE = Path(__file__).resolve().parent / "ui" / "style.css"


def start_conversation() -> None:
    """Forget the conversation: what is on screen and what the model sees."""
    st.session_state.turns = []
    st.session_state.history = None


def choose_example(question: str) -> None:
    """Remember the example that was clicked, so this run answers it."""
    st.session_state.example = question


def answer_question(question: str, model: str) -> dict[str, Any]:
    """Run the agent and return "answer" or "error" in Hebrew, with "steps"."""
    try:
        result = run_agent(question, create_chat(model), st.session_state.history)
    except (LLMError, ValueError) as exc:
        return {"error": results.describe_error(exc), "steps": []}
    if "error" in result:
        error = "הסוכן לא הגיע לתשובה במספר הצעדים המותר. נסו לנסח את השאלה אחרת."
        return {"error": error, "steps": result["steps"]}
    if not result["answer"]:
        return {"error": "המודל החזיר תשובה ריקה. נסו שוב.", "steps": result["steps"]}
    st.session_state.history = results.trim_history(result["messages"])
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


def show_sidebar(models: list[str]) -> str:
    """Show the settings and the tables, and return the chosen model."""
    with st.sidebar:
        st.button("שיחה חדשה", on_click=start_conversation, width="stretch", type="primary",
                  icon=":material/add_comment:")
        model = st.selectbox("מודל", models, format_func=lambda name: name.split("/")[-1])
        dates = tools.run_select_query("SELECT MIN(date(OrderDate)), MAX(date(OrderDate)) FROM Orders")
        if "rows" in dates:
            first, last = (pd.Timestamp(day).strftime("%d/%m/%Y") for day in dates["rows"][0])
            st.markdown("**תקופת הנתונים**")
            st.caption(f"הזמנות מ-{first} עד {last}. ״היום״ הוא תאריך ההזמנה האחרונה.")
        names = tools.list_tables().get("tables", [])
        with st.expander(f"הטבלאות במסד ({len(names)})", icon=":material/database:"):
            for name in names:
                label = results.TABLE_LABELS.get(name)
                st.markdown(f"{label}  \n`{name}`" if label else f"`{name}`")
    return model


def show_header(small: bool) -> None:
    """Show the title. It is small during a conversation, to leave room for the answers."""
    with st.container(key="header-small" if small else "header"):
        st.title("שאלות על המכירות, בלי SQL", anchor=False)
        # The empty place removes the text at once, also while the agent works.
        text = st.empty()
        if not small:
            text.markdown("שואלים בעברית, והסוכן בודק במסד הנתונים. ליד כל תשובה "
                          "מופיעים הטבלה והשאילתה, כדי שאפשר יהיה לבדוק אותה.")


def show_examples() -> None:
    """Show the example questions as cards, two in a row."""
    st.markdown("**אפשר להתחיל מאחת השאלות האלה**")
    with st.container(key="examples"):
        for example, icon in EXAMPLES.items():
            st.button(example, icon=icon, on_click=choose_example, args=(example,), width="stretch")


st.set_page_config(page_title="סוכן SQL למנהל מכירות", page_icon="📊")
st.html(STYLE)
if "turns" not in st.session_state:
    start_conversation()

typed = st.chat_input("שאלו שאלה, לדוגמה: מה היו ההכנסות בשנת 2022?")
new_question = st.session_state.pop("example", None) or typed
turns = st.session_state.turns
show_header(small=bool(turns or new_question))

available = results.get_models()
if not available:
    st.error("חסרה הגדרה באפליקציה: LLM_MODELS")
    st.stop()
chosen_model = show_sidebar(available)

# The empty place removes the cards at once. Without it they stay on screen until the answer comes.
start = st.empty()
if not turns and not new_question:
    with start.container():
        show_examples()

for index, past_turn in enumerate(turns):
    show_question(past_turn["question"], str(index))
    show_answer(past_turn, str(index))

if new_question:
    number = str(len(turns))
    show_question(new_question, number)
    turn = {"question": new_question, "model": chosen_model, "steps": [], "error": INTERRUPTED}
    # Saved before the wait: a click on the sidebar restarts the page and loses everything else.
    turns.append(turn)
    with st.spinner("הסוכן בודק במסד הנתונים..."):
        outcome = answer_question(new_question, chosen_model)
    turns[-1] = {"question": new_question, "model": chosen_model, **outcome}
    show_answer(turns[-1], number)
