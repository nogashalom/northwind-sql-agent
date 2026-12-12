"""Tests for eval/check.py and for the reference answers in eval/questions.json."""

import json
from pathlib import Path

import pytest

from agent.tools import run_select_query
from eval.check import extract_numbers, is_correct, numbers_match

PATH = Path(__file__).resolve().parent.parent / "eval" / "questions.json"
QUESTIONS = json.loads(PATH.read_text(encoding="utf-8"))
PAIRS = {"expected": [
    {"names": ["France", "צרפת"], "number": 1909},
    {"names": ["Germany", "גרמניה"], "number": 1895},
]}


def check(answer: str) -> bool:
    return is_correct(PAIRS, {"answer": answer})


@pytest.mark.parametrize("text", ["5331", "5,331", "5 331", "5 331", "סה\"כ 5,331 הזמנות."])
def test_thousands_separators(text):
    assert extract_numbers(text) == [5331]


def test_decimals_and_lists():
    assert extract_numbers("1,234.50, 20 and 7") == [1234.5, 20, 7]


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


@pytest.mark.parametrize("question", QUESTIONS, ids=lambda q: str(q["id"]))
def test_expected_values_equal_the_reference_rows(question):
    """Compare directly with the rows, without is_correct, so the two are checked separately."""
    rows = run_select_query("\n".join(question["reference_sql"]))["rows"]
    names = [" ".join(v for v in row if isinstance(v, str)) for row in rows]
    numbers = [v for row in rows for v in row if not isinstance(v, str)]
    assert [item.get("names", [""])[0] for item in question["expected"]] == names
    assert [item["number"] for item in question["expected"]] == pytest.approx(
        numbers, rel=0, abs=0.015)


@pytest.mark.parametrize("question", QUESTIONS, ids=lambda q: str(q["id"]))
def test_is_correct_accepts_the_reference_answer(question):
    lines = [f"{item.get('names', [''])[0]}: {item['number']:,}" for item in question["expected"]]
    assert is_correct(question, {"answer": "\n".join(lines)})


@pytest.mark.parametrize(
    "question", [q for q in QUESTIONS if len(q["expected"]) > 1], ids=lambda q: str(q["id"]))
def test_is_correct_rejects_shifted_numbers(question):
    numbers = [item["number"] for item in question["expected"]]
    shifted = numbers[1:] + numbers[:1]
    lines = [f"{item['names'][0]}: {number:,}"
             for item, number in zip(question["expected"], shifted)]
    assert not is_correct(question, {"answer": "\n".join(lines)})
