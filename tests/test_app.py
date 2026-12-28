"""Tests for app.py. The page runs without a browser; the model is fake and the tools are real."""

import json
from pathlib import Path

import pytest
from openai.types.chat import ChatCompletionMessage
from streamlit.runtime.scriptrunner import StopException
from streamlit.testing.v1 import AppTest

from agent.llm import LLMError

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def reply(content=None, sql=None):
    """Return a message in the real format of the openai library."""
    call = {"id": "c1", "type": "function",
            "function": {"name": "run_select_query", "arguments": json.dumps({"sql": sql})}}
    return ChatCompletionMessage.model_validate(
        {"role": "assistant", "content": content, "tool_calls": [call] if sql else None}
    )


@pytest.fixture
def model(monkeypatch):
    """A fake provider: replies are given in order, and requests are recorded."""

    class Model:
        replies, requests = [], []

        def create_chat(self, name):
            def chat(messages, tools):
                self.requests.append((name, list(messages)))
                answer = self.replies.pop(0)
                if isinstance(answer, Exception):
                    raise answer
                return answer
            return chat

    fake = Model()
    fake.replies, fake.requests = [], []
    monkeypatch.setattr("agent.llm.create_chat", fake.create_chat)
    monkeypatch.setenv("LLM_MODELS", "small,large")
    return fake


@pytest.fixture
def app(model):
    page = AppTest.from_file(APP, default_timeout=20).run()
    assert not page.exception
    return page



def texts(page):
    return " ".join(item.value for item in [*page.markdown, *page.caption])


def test_first_screen_has_examples_models_and_tables(app):
    assert len(app.main.button) == 4
    assert app.selectbox[0].options == ["small", "large"]
    assert "Order Details" in texts(app)
    assert "28/10/2023" in texts(app)


def test_answer_shows_the_table_the_sql_and_the_steps(app, model):
    sql = "SELECT COUNT(*) AS customers FROM Customers"
    model.replies = [reply(sql=sql), reply("יש 93 לקוחות")]
    app.chat_input[0].set_value("כמה לקוחות?").run()
    assert not app.exception
    assert "יש 93 לקוחות" in texts(app)
    assert app.dataframe[0].value["customers"].tolist() == [93]
    assert [box.label for box in app.main.expander] == ["SQL שהורץ", "הצעדים של הסוכן (1)"]
    assert app.code[0].value == sql
    assert len(app.get("download_button")) == 1


def test_table_shows_separators_in_quantities_but_not_in_years(app, model):
    sql = "SELECT 2021 AS year, 41355549.74 AS revenue, 'abc' AS CompanyName"
    model.replies = [reply(sql=sql), reply("תשובה")]
    app.chat_input[0].set_value("שאלה").run()
    assert not app.exception
    columns = json.loads(app.dataframe[0].proto.columns)
    assert columns["revenue"]["type_config"]["format"] == "localized"
    assert columns["year"]["type_config"]["format"] == "%d"
    assert "type_config" not in columns.get("CompanyName", {})


def test_table_headers_are_in_hebrew_and_not_repeated(app, model):
    sql = "SELECT 'a' AS CompanyName, 'b' AS CompanyName, 5 AS revenue"
    model.replies = [reply(sql=sql), reply("תשובה")]
    app.chat_input[0].set_value("שאלה").run()
    assert not app.exception
    columns = json.loads(app.dataframe[0].proto.columns)
    labels = [columns[name]["label"] for name in app.dataframe[0].value.columns]
    assert labels == ["שם חברה", "שם חברה (2)", "הכנסות"]


def test_example_button_asks_its_question(app, model):
    model.replies = [reply("אין במסד עלות מוצר")]
    app.main.button[3].click().run()
    assert model.requests[0][1][-1]["content"] == "מה שולי הרווח לכל מוצר?"
    assert "לא הורצה שאילתה" in texts(app)
    assert len(app.main.button) == 0


def test_second_question_continues_and_new_conversation_forgets(app, model):
    model.replies = [reply("א"), reply("ב"), reply("ג")]
    app.chat_input[0].set_value("ראשונה").run()
    app.chat_input[0].set_value("שנייה").run()
    assert "ראשונה" in [m["content"] for m in model.requests[1][1]]
    app.sidebar.button[0].click().run()
    assert len(app.main.button) == 4
    app.chat_input[0].set_value("שלישית").run()
    assert "ראשונה" not in [m["content"] for m in model.requests[2][1]]


def test_first_column_is_on_the_right_only_in_a_narrow_table(app, model):
    narrow, wide = "SELECT 1 AS a, 2 AS b", "SELECT 1 a, 2 b, 3 c, 4 d, 5 e, 6 f"
    model.replies = [reply(sql=narrow), reply("א"), reply(sql=wide), reply("ב")]
    app.chat_input[0].set_value("צרה").run()
    app.chat_input[0].set_value("רחבה").run()
    assert not app.exception
    assert [list(table.proto.column_order) for table in app.dataframe] == [["b", "a"], []]


def test_header_explains_the_app_only_before_the_first_question(app, model):
    model.replies = [reply("א")]
    assert "שואלים בעברית" in texts(app)
    app.chat_input[0].set_value("שאלה").run()
    assert "שואלים בעברית" not in texts(app)


def test_number_with_a_decimal_comma_is_right_on_the_page(app, model):
    model.replies = [reply("הממוצע הוא 29\u202f123,626")]
    app.chat_input[0].set_value("שאלה").run()
    assert "29,123.626" in texts(app)


def test_the_chosen_model_is_used(app, model):
    model.replies = [reply("א")]
    app.selectbox[0].select("large").run()
    app.chat_input[0].set_value("שאלה").run()
    assert model.requests[0][0] == "large"


def test_provider_error_is_shown_and_the_conversation_continues(app, model):
    model.replies = [reply("א"), LLMError("English text"), reply("ב")]
    for question in ("ראשונה", "נכשלת", "שלישית"):
        app.chat_input[0].set_value(question).run()
    assert not app.exception
    assert len(app.error) == 1 and "English" not in app.error[0].value
    asked = [m["content"] for m in model.requests[2][1] if m["role"] == "user"]
    assert asked == ["ראשונה", "שלישית"]


def test_question_that_was_interrupted_does_not_disappear(app, model):
    """Choosing another model during the wait restarts the page in the middle of the question."""
    model.replies = [StopException(), reply("ב")]
    app.chat_input[0].set_value("נקטעה").run()
    app.selectbox[0].select("large").run()
    assert "נקטעה" in texts(app)
    assert "הופסקה" in app.error[0].value
    app.chat_input[0].set_value("הבאה").run()
    assert not app.exception
    assert [m["content"] for m in model.requests[1][1] if m["role"] == "user"] == ["הבאה"]


def test_answer_without_a_table_does_not_claim_that_nothing_was_read(app, model):
    model.replies = [reply(sql="SELECT nope FROM Orders"), reply("תשובה")]
    app.chat_input[0].set_value("שאלה").run()
    assert "לא מבוססת על נתונים" not in texts(app)
    assert "אין טבלה לבדיקה" in texts(app)


def test_quantities_have_bars_but_a_single_row_does_not(app, model):
    many = "SELECT 'a' AS CompanyName, 2 AS revenue UNION ALL SELECT 'b', 4"
    model.replies = [reply(sql=many), reply("א"), reply(sql="SELECT 7 AS revenue"), reply("ב")]
    app.chat_input[0].set_value("הרבה").run()
    app.chat_input[0].set_value("אחת").run()
    kinds = [json.loads(t.proto.columns)["revenue"]["type_config"] for t in app.dataframe]
    assert [kind["type"] for kind in kinds] == ["progress", "number"]
    assert (kinds[0]["min_value"], kinds[0]["max_value"]) == (0, 4)


@pytest.mark.parametrize("values", ["-3 AS revenue UNION ALL SELECT 4", "0 AS revenue UNION ALL SELECT 0",
                                    "NULL AS revenue UNION ALL SELECT 5"])
def test_negative_zero_or_missing_values_do_not_break_the_table(app, model, values):
    model.replies = [reply(sql=f"SELECT {values}"), reply("תשובה")]
    app.chat_input[0].set_value("שאלה").run()
    assert not app.exception and len(app.dataframe) == 1


def test_step_limit_and_empty_answer_are_explained(app, model):
    model.replies = [reply(sql="SELECT 1")] * 10 + [reply("")]
    app.chat_input[0].set_value("אין סוף").run()
    app.chat_input[0].set_value("ריקה").run()
    assert not app.exception
    assert ["הצעדים" in app.error[0].value, "ריקה" in app.error[1].value] == [True, True]


def test_missing_model_setting_is_explained(monkeypatch):
    monkeypatch.delenv("LLM_MODELS", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    page = AppTest.from_file(APP, default_timeout=20).run()
    assert not page.exception
    assert "LLM_MODELS" in page.error[0].value
