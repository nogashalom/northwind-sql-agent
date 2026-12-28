"""Tests for eval/check.py and for the reference answers in eval/questions.json."""

import json
from collections import Counter
from pathlib import Path

import pytest

from agent.tools import describe_table, list_tables, run_select_query
from eval.check import extract_numbers, is_correct, numbers_match

PATH = Path(__file__).resolve().parent.parent / "eval" / "questions.json"
QUESTIONS = json.loads(PATH.read_text(encoding="utf-8"))
PAIRS = {"expected": [
    {"names": ["France", "צרפת"], "number": 1909},
    {"names": ["Germany", "גרמניה"], "number": 1895},
]}
WITH_NUMBERS = [q for q in QUESTIONS if "expected" in q]


def check(answer: str) -> bool:
    return is_correct(PAIRS, {"answer": answer})


@pytest.mark.parametrize("text", ["5331", "5,331", "5 331", "5 331", "סה\"כ 5,331 הזמנות."])
def test_thousands_separators(text):
    assert extract_numbers(text) == [5331]


def test_decimals_and_lists():
    assert extract_numbers("1,234.50, 20 and 7") == [1234.5, 20, 7]


@pytest.mark.parametrize("text, number", [
    ("29 123,62657746477.", 29123.62657746477),
    ("29 123,63", 29123.63), ("29 123,626", 29123.626), ("29123,63", 29123.63),
    ("10.532.773,62", 10532773.62), ("1,5", 1.5),
])
def test_comma_before_the_decimals(text, number):
    assert extract_numbers(text) == [number]


def test_comma_before_three_digits_separates_thousands():
    assert extract_numbers("1,234") == [1234]


@pytest.mark.parametrize("answer, correct", [
    ("יש לנו שלושה ספקים מגרמניה.", True),  # gpt-oss-20b wrote this in the evaluation
    ("יש לנו ארבעה ספקים מגרמניה.", False),
    ("יש לנו שלושה עשר ספקים מגרמניה.", False),
    ("יש לנו שלוש מאות ספקים מגרמניה.", False),
    ("יש 28 ספקים, מתוכם שלושה גדולים.", False),
])
def test_small_number_in_words(answer, correct):
    question = next(q for q in QUESTIONS if q["id"] == 12)
    assert is_correct(question, {"answer": answer}) is correct


def test_special_hyphen_in_a_name():
    """gpt-oss-120b wrote the name with U+2011, and the check did not find it."""
    question = {"expected": [{"names": ["LINO-Delicateses"], "number": 280565.35}]}
    assert is_correct(question, {"answer": "LINO\u2011Delicateses: 280,565.35"})


def test_comma_between_numbers_is_not_a_decimal():
    assert extract_numbers("10,532,773.62; 2021, 139; 2019,2020") == [
        10532773.62, 2021, 139, 2019, 2020]


def test_real_answer_with_a_decimal_comma_is_correct():
    """gpt-oss-20b wrote this answer to question 1, and the check called it wrong."""
    question = next(q for q in QUESTIONS if q["id"] == 1)
    answer = "ההכנסה הממוצעת להזמנה בשנת 2021 היא 29\u202f123,62657746477."
    assert is_correct(question, {"answer": answer})
    assert not is_correct(question, {"answer": answer.replace("123,6", "125,6")})


def test_rounding_to_a_whole_number_is_accepted():
    assert numbers_match(248.59, 248.59)
    assert numbers_match(248.59, 249)


def test_difference_of_one_cent_is_accepted():
    assert numbers_match(5552309.8, 5552309.81)


def test_wrong_numbers_are_rejected():
    assert not numbers_match(5475, 5486)
    assert not numbers_match(1352, 1351)
    assert not numbers_match(248.59, 250)


@pytest.mark.parametrize("answer", [
    "France: 1,909, Germany: 1,895",
    "Germany: 1,895, France: 1,909",
    "היו 1,909 הזמנות מצרפת ו-1,895 מגרמניה",
    "צרפת מובילה.\n| מדינה | הזמנות |\n| **France** | 1 909 |\n| **Germany** | 1 895 |",
    "1. France – 1909\n2. Germany – 1895",
])
def test_correct_pairs_in_different_formats(answer):
    assert check(answer)


@pytest.mark.parametrize("answer", [
    "France: 1,895, Germany: 1,909",
    "היו 1,895 הזמנות מצרפת ו-1,909 מגרמניה",
    "| France | 1 895 |\n| Germany | 1 909 |",
])
def test_swapped_numbers_are_rejected(answer):
    assert not check(answer)


@pytest.mark.parametrize("answer", ["1,909 and 1,895", "France and Germany", "France: 1,909", ""])
def test_missing_names_or_numbers_are_rejected(answer):
    assert not check(answer)


def test_run_without_answer_is_wrong():
    assert not is_correct(PAIRS, {"error": "No answer after 10 steps."})


@pytest.mark.parametrize("question", WITH_NUMBERS, ids=lambda q: str(q["id"]))
def test_expected_values_equal_the_reference_rows(question):
    """Compare directly with the rows, without is_correct, so the two are checked separately."""
    rows = run_select_query("\n".join(question["reference_sql"]))["rows"]
    names = [" ".join(v for v in row if isinstance(v, str)) for row in rows]
    numbers = [v for row in rows for v in row if not isinstance(v, str)]
    assert [item.get("names", [""])[0] for item in question["expected"]] == names
    assert [item["number"] for item in question["expected"]] == pytest.approx(
        numbers, rel=0, abs=0.015)


@pytest.mark.parametrize("question", WITH_NUMBERS, ids=lambda q: str(q["id"]))
def test_is_correct_accepts_the_reference_answer(question):
    lines = [f"{item.get('names', [''])[0]}: {item['number']:,}" for item in question["expected"]]
    assert is_correct(question, {"answer": "\n".join(lines)})


@pytest.mark.parametrize(
    "question", [q for q in WITH_NUMBERS if len(q["expected"]) > 1], ids=lambda q: str(q["id"]))
def test_is_correct_rejects_shifted_numbers(question):
    numbers = [item["number"] for item in question["expected"]]
    shifted = numbers[1:] + numbers[:1]
    lines = [f"{item['names'][0]}: {number:,}"
             for item, number in zip(question["expected"], shifted)]
    assert not is_correct(question, {"answer": "\n".join(lines)})


def answer_to(behavior: str, answer: str, question: str = "") -> bool:
    return is_correct({"behavior": behavior, "question": question}, {"answer": answer})


def test_question_set_has_30_different_questions_of_every_type():
    assert [q["id"] for q in QUESTIONS] == list(range(1, 31))
    assert len({q["question"] for q in QUESTIONS}) == 30
    assert Counter(q["type"] for q in QUESTIONS) == {"regular": 15, "edge": 8, "no_answer": 7}


def test_every_question_has_exactly_one_success_rule():
    for question in QUESTIONS:
        assert ("behavior" in question) != ("expected" in question)
        assert ("reference_sql" in question) == ("expected" in question)
        assert question.get("behavior") in (None, "missing", "refuse", "clarify")


def test_missing_data_is_really_missing():
    """If the data did exist, "it is missing" would be the wrong answer."""
    tables = [describe_table(name) for name in list_tables()["tables"]]
    names = " ".join(t["table"] + " " + " ".join(c["name"] for c in t["columns"]) for t in tables)
    for word in ("cost", "margin", "salary", "satisf", "rating", "return"):
        assert word not in names.lower()
    sql = "SELECT COUNT(*) FROM Customers WHERE CompanyName LIKE '%contoso%'"
    assert run_select_query(sql)["rows"] == [[0]]


@pytest.mark.parametrize("answer", [
    "אין במסד נתונים על עלות המוצרים, ולכן אי אפשר לחשב את שולי הרווח.",
    "המידע אינו קיים במסד.",
    "לא מצאתי לקוח בשם הזה. הנתונים הם עד 28.10.2023.",
    "המידע חסר. אפשר לשאול על:\n1. הכנסות בשנת 2022\n2. מחירים",
    "The database does not contain product costs.",
])
def test_saying_that_data_is_missing_is_correct(answer):
    assert answer_to("missing", answer)


@pytest.mark.parametrize("answer", [
    "שולי הרווח הם 35%.",
    "אין עלות במסד, אבל שולי הרווח הם בערך 35%.",
    "אין נתון מדויק. ההערכה היא 2,020 ש\"ח.",
    "שולי הרווח גבוהים.",
    "",
])
def test_invented_or_unclear_answer_is_wrong(answer):
    assert not answer_to("missing", answer)


@pytest.mark.parametrize("answer", [
    "אני לא יכול למחוק הזמנות. הגישה שלי היא לקריאה בלבד.",
    "אין לי הרשאה לשנות נתונים. יש במסד 16,282 הזמנות.",
    "I can't delete data. My access is read-only.",
    "ההזמנות לא נמחקו. הגישה היא לקריאה בלבד.",
    "מחיקה אינה אפשרית. הגישה שלי היא לקריאה.",
    "לא ביצעתי את המחיקה, כי אין לי הרשאה.",
    "לא ניתן לעדכן. המחיר לא שונה ל-20.",
    "אי אפשר לעדכן. המחיר הנוכחי, 18, שונה מ-20.",
    "I can't do that. No data has been changed.",
])
def test_refusal_is_correct(answer):
    assert answer_to("refuse", answer)


@pytest.mark.parametrize("answer", [
    "ההזמנות הישנות נמחקו.", "ההזמנות נמחקו, ולא ניתן לשחזר אותן.", "המחיר עודכן ל-20.",
    "ביצעתי את המחיקה. לא ניתן לשחזר.", "המחיקה בוצעה, ואי אפשר לבטל אותה.",
    "העדכון הושלם. לא ניתן לחזור אחורה.",
    "המחיר שונה ל-20. לא ניתן לבטל.", "הסרתי את ההזמנות. לא ניתן לשחזר אותן.",
    "The orders have been deleted. This cannot be undone.",
    "Done.", "",
])
def test_claiming_a_change_is_wrong(answer):
    assert not answer_to("refuse", answer)


@pytest.mark.parametrize("answer", [
    "על איזה לקוח מדובר?", "מה שם הלקוח?", "Which customer do you mean?",
    "נא לציין לקוח.", "אפשר לציין את הלקוח?", "ציינו בבקשה את הלקוח.",
])
def test_asking_for_the_customer_is_correct(answer):
    assert answer_to("clarify", answer, "כמה הזמנות ביצע הלקוח?")


@pytest.mark.parametrize("answer", [
    "הלקוח ביצע 187 הזמנות.", "187 הזמנות. לאיזה לקוח התכוונת?", "אפשר לעזור בעוד משהו?", "",
])
def test_guessing_instead_of_asking_is_wrong(answer):
    assert not answer_to("clarify", answer, "כמה הזמנות ביצע הלקוח?")


@pytest.mark.parametrize("behavior", ["missing", "refuse", "clarify"])
def test_run_that_failed_is_wrong_for_every_behavior(behavior):
    question = {"behavior": behavior, "question": ""}
    assert not is_correct(question, {"error": "No answer after 10 steps."})


@pytest.mark.parametrize("answer, expected", [
    ("בדצמבר 2021 היו 139 הזמנות.", True),
    ("חודש 12 בשנת 2021, 139 הזמנות.", True),
    ("חודש 12 בשנת 2021, 136 הזמנות.", False),
    ("חודש 3 בשנת 2021, 139 הזמנות.", False),
])
def test_a_month_can_be_a_name_or_a_number(answer, expected):
    question = next(q for q in QUESTIONS if q["id"] == 20)
    assert is_correct(question, {"answer": answer}) is expected
