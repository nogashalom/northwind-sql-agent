"""The Streamlit app: a sales manager asks, the agent answers and shows its work.

Settings: LLM_API_KEY, LLM_BASE_URL, and LLM_MODELS (names separated by commas) or LLM_MODEL.
Streamlit also reads them from .streamlit/secrets.toml, or from Secrets in the cloud.
"""

from typing import Any

import pandas as pd
import streamlit as st

from agent import tools
from agent.llm import LLMError, create_chat
from agent.loop import run_agent
from ui import results

EXAMPLES = [
    "מהן חמש המדינות עם הכי הרבה הזמנות?",
    "מי חמשת הלקוחות עם הכי הרבה הכנסות ברבעון האחרון?",
    "כמה הזמנות היו בכל שנה מ-2019 עד 2022?",
    "מה שולי הרווח לכל מוצר?",
]

# Hebrew runs right to left; code, SQL and JSON stay left to right.
STYLE = """<style>
.stMainBlockContainer, .stSidebar [data-testid="stSidebarContent"], .stChatInput textarea,
[data-testid="stSelectboxVirtualDropdown"] { direction: rtl; text-align: right; }
.stMarkdown, .stMarkdown :is(p, li, h1, h2, h3), .stHeading, .stHeading *,
.stCaptionContainer, .stCaptionContainer *,
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * { text-align: right; }
.stHeading h1 { font-size: 2rem; }
.stCode, .stCode *, .stJson { direction: ltr; text-align: left; }
.stMarkdown ul, .stMarkdown ol { padding-right: 1.5rem; padding-left: 0; }
</style>"""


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
    """Return how to show each column: a Hebrew header, and 1,420 orders but the year 2021."""
    labels = results.make_unique([results.get_column_label(column) for column in columns])
    config = {}
    for name, column, label in zip(table.columns, columns, labels):
        if pd.api.types.is_numeric_dtype(table[name]):
            # "plain" can show 2019 as 2019.0000000000002, so years and IDs use %d.
            number_format = "localized" if results.has_separator(column) else "%d"
            config[name] = st.column_config.NumberColumn(label, format=number_format)
        else:
            config[name] = st.column_config.Column(label)
    return config


def show_table(sql: str, result: dict[str, Any], key: str) -> None:
    """Show the rows of the last query, the CSV button and the SQL."""
    if result["rows"]:
        table = pd.DataFrame(result["rows"], columns=results.make_unique(result["columns"]))
        config = configure_columns(table, result["columns"])
        st.dataframe(table, hide_index=True, column_config=config)
        if result["truncated"]:
            st.caption(f"מוצגות {tools.MAX_ROWS} השורות הראשונות בלבד.")
        export = load_csv(sql)
        if "csv" in export:
            st.download_button(
                "הורדת התוצאה כ-CSV", export["csv"], "result.csv", "text/csv", key=f"csv-{key}"
            )
            if export["truncated"]:
                st.caption(f"הקובץ כולל את {results.MAX_CSV_ROWS:,} השורות הראשונות.")
    else:
        st.caption("השאילתה לא החזירה שורות.")
    with st.expander("SQL שהורץ"):
        st.code(sql, language="sql")


def show_steps(steps: list[dict[str, Any]]) -> None:
    """Show every tool the agent used, with its arguments and what it returned."""
    with st.expander(f"הצעדים של הסוכן ({len(steps)})"):
        for number, step in enumerate(steps, start=1):
            failed = "error" in step["result"]
            st.markdown(f"**{number}.** `{step['tool']}` {'❌ נכשל' if failed else '✅'}")
            st.code(step["arguments"], language="json", wrap_lines=True)
            st.json(step["result"], expanded=failed)


def show_turn(turn: dict[str, Any], key: str) -> None:
    """Show one question and everything that belongs to its answer."""
    with st.chat_message("user"):
        st.markdown(results.format_answer(turn["question"]))
    with st.chat_message("assistant"):
        if "error" in turn:
            st.error(turn["error"])
        else:
            st.markdown(results.format_answer(turn["answer"]))
            query = results.find_last_query(turn["steps"])
            if query:
                show_table(*query, key)
            else:
                st.caption("לא הורצה שאילתה, ולכן התשובה לא מבוססת על נתונים מהמסד.")
        if turn["steps"]:
            show_steps(turn["steps"])
        st.caption(f"מודל: {turn['model']}")


def show_sidebar(models: list[str]) -> str:
    """Show the settings and the tables, and return the chosen model."""
    with st.sidebar:
        st.button("שיחה חדשה", on_click=start_conversation, width="stretch")
        model = st.selectbox("מודל", models)
        st.subheader("מה יש במסד")
        dates = tools.run_select_query("SELECT MIN(date(OrderDate)), MAX(date(OrderDate)) FROM Orders")
        if "rows" in dates:
            first, last = (pd.Timestamp(day).strftime("%d/%m/%Y") for day in dates["rows"][0])
            st.caption(f"הזמנות מ-{first} עד {last}. ״היום״ הוא תאריך ההזמנה האחרונה.")
        for name in tools.list_tables().get("tables", []):
            label = results.TABLE_LABELS.get(name)
            st.markdown(f"- {label} (`{name}`)" if label else f"- `{name}`")
    return model


st.set_page_config(page_title="סוכן SQL למנהל מכירות", page_icon="📊")
st.markdown(STYLE, unsafe_allow_html=True)
if "turns" not in st.session_state:
    start_conversation()

st.title("שאלות על המכירות, בלי SQL")
st.write("שאלו שאלה עסקית. הסוכן בודק את מסד הנתונים, ומציג את התשובה ואת השאילתה שהריץ.")

available = results.get_models()
if not available:
    st.error("חסרה הגדרה באפליקציה: LLM_MODELS")
    st.stop()
chosen_model = show_sidebar(available)

typed = st.chat_input("לדוגמה: מה היו ההכנסות בשנת 2022?")
new_question = st.session_state.pop("example", None) or typed

if not st.session_state.turns and not new_question:
    for example in EXAMPLES:
        st.button(example, on_click=choose_example, args=(example,), width="stretch")

for index, past_turn in enumerate(st.session_state.turns):
    show_turn(past_turn, str(index))

if new_question:
    with st.spinner("הסוכן בודק במסד הנתונים..."):
        outcome = answer_question(new_question, chosen_model)
    st.session_state.turns.append({"question": new_question, "model": chosen_model, **outcome})
    show_turn(st.session_state.turns[-1], str(len(st.session_state.turns) - 1))
