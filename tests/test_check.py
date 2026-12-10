"""Tests for eval/check.py and for the reference answers in eval/questions.json."""

import json
from pathlib import Path

import pytest

from agent.tools import run_select_query
from eval.check import extract_numbers, is_correct, numbers_match

PATH = Path(__file__).resolve().parent.parent / "eval" / "questions.json"
QUESTIONS = json.loads(PATH.read_text(encoding="utf-8"))


@pytest.mark.parametrize("text", ["5331", "5,331", "5 331", "5 331", "סה\"כ 5,331 הזמנות."])
def test_thousands_separators(text):
    assert extract_numbers(text) == [5331]


def test_decimals_and_lists():
    assert extract_numbers("1,234.50, 20 and 7") == [1234.5, 20, 7]


def test_rounding_to_a_whole_number_is_accepted():
    assert numbers_match(248.59, 248.59)
    assert numbers_match(248.59, 249)


def test_wrong_numbers_are_rejected():
    assert not numbers_match(5475, 5486)
    assert not numbers_match(1352, 1351)
    assert not numbers_match(248.59, 250)


def test_every_requirement_is_needed():
    question = {"expected": [[5475], ["Beverages", "משקאות"]]}
    assert is_correct(question, {"answer": "משקאות: 5,475"})
    assert not is_correct(question, {"answer": "5,475"})


def test_run_without_answer_is_wrong():
    assert not is_correct({"expected": [[5]]}, {"error": "No answer after 10 steps."})


@pytest.mark.parametrize("question", QUESTIONS, ids=lambda q: str(q["id"]))
def test_expected_values_match_the_reference_query(question):
    result = run_select_query("\n".join(question["reference_sql"]))
    text = " | ".join(str(value) for row in result["rows"] for value in row)
    assert is_correct(question, {"answer": text})
