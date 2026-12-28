"""Tests for eval/run.py. No request leaves this computer."""

import pytest
from openai import APIConnectionError, APIStatusError, BadRequestError, RateLimitError
from test_llm import FakeClient, make_response

from eval import run

MODEL = "some/model"
USAGE = {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}
Q1 = {"id": 1, "type": "regular", "question": "How many customers?", "expected": [{"number": 93}]}
Q2 = {"id": 2, "type": "edge", "question": "How many suppliers?", "expected": [{"number": 29}]}


def provider_error(kind, status=None, code=None):
    """Build an error of the openai library with only the fields that eval/run.py reads."""
    error = kind.__new__(kind)
    error.status_code, error.code, error.body = status, code, {"code": code}
    return error


QUOTA = provider_error(RateLimitError, 429, "rate_limit_exceeded")
BAD_TOOL_CALL = provider_error(BadRequestError, 400, "tool_use_failed")
BAD_SETTING = provider_error(BadRequestError, 400, "model_decommissioned")
TOO_LARGE = provider_error(APIStatusError, 413, "rate_limit_exceeded")
NO_CONNECTION = provider_error(APIConnectionError)


def answer(text):
    return make_response(text, usage=USAGE)


def run_all(path, *replies, questions=(Q1, Q2)):
    client = FakeClient(*replies)
    run.run_all(list(questions), MODEL, path, client, sleep=lambda seconds: None)
    return run.load_results(path)


@pytest.fixture
def path(tmp_path):
    return tmp_path / "results" / "model.jsonl"


# Expected values from the slides, not from the code: session 7 slide 46, session 10 slide 81.
@pytest.mark.parametrize("correct, runs, low, high", [
    (5, 6, 0.44, 0.97), (45, 50, 0.79, 0.96), (0, 20, 0.0, 0.161),
])
def test_wilson_interval_equals_the_slides(correct, runs, low, high):
    assert run.wilson_interval(correct, runs) == pytest.approx((low, high), abs=0.005)


@pytest.mark.parametrize("error, status", [
    (QUOTA, "stopped"), (NO_CONNECTION, "stopped"), (BAD_SETTING, "stopped"),
    (BAD_TOOL_CALL, "failed"), (TOO_LARGE, "skipped"),
])
def test_error_is_counted_only_if_the_model_is_at_fault(error, status):
    result = run.run_question(Q1, MODEL, FakeClient(error))
    assert (result["status"], result["correct"]) == (status, False)


def test_invalid_tool_name_is_a_failure_without_an_error_code():
    """The text is from a real run: gpt-oss-20b added a tag to the name of the tool."""
    error = provider_error(BadRequestError, 400)
    error.args = (
        "Error code: 400 - Tool call validation failed: tool call validation failed: attempted to "
        "call tool 'describe_table<|channel|>commentary' which was not in request.tools",
    )
    assert run.run_question(Q1, MODEL, FakeClient(error))["status"] == "failed"


def test_model_without_tools_is_a_wrong_setting_and_not_a_failure():
    error = provider_error(BadRequestError, 400)
    error.args = ("Error code: 400 - tool calling is not supported with this model",)
    assert run.run_question(Q1, MODEL, FakeClient(error))["status"] == "stopped"


def test_account_id_is_not_saved():
    error = provider_error(RateLimitError, 429)
    error.body = {"message": "Rate limit reached in organization `org_01abc` on requests"}
    details = run.run_question(Q1, MODEL, FakeClient(error))["details"]
    assert "org_01abc" not in details and "Rate limit reached" in details


def test_no_answer_after_the_step_limit_is_a_failure():
    calls = [make_response(calls=[("c", "list_tables", "{}")]) for _ in range(10)]
    result = run.run_question(Q1, MODEL, FakeClient(*calls), sleep=lambda seconds: None)
    assert result["status"] == "failed"


def test_empty_response_is_a_failure_and_does_not_block_the_run(path):
    empty = make_response("a")
    empty.choices = []
    results = run_all(path, empty, answer("29"))
    assert [r["status"] for r in results] == ["failed", "answered"]


def test_steps_before_an_error_are_saved():
    sql = '{"sql": "SELECT COUNT(*) FROM Customers"}'
    first = make_response(calls=[("a", "run_select_query", sql)], usage=USAGE)
    second = make_response(calls=[("b", "no_such_tool", "{}")], usage=USAGE)
    client = FakeClient(first, second, BAD_TOOL_CALL)
    steps = run.run_question(Q1, MODEL, client, sleep=lambda seconds: None)["steps"]
    assert [step["tool"] for step in steps] == ["run_select_query", "no_such_tool"]
    assert steps[0]["arguments"] == sql
    assert steps[0]["result"]["rows"] == [[93]]


def test_answers_are_checked_and_saved_with_their_tokens(path):
    first, second = run_all(path, answer("93"), answer("30"))
    assert (first["correct"], second["correct"]) == (True, False)
    assert first["answer"] == "93"
    assert first["usage"] == [{"prompt_tokens": 100, "completion_tokens": 20}]


def test_run_stops_at_the_quota_and_continues_later(path):
    assert [r["status"] for r in run_all(path, answer("93"), QUOTA)] == ["answered", "stopped"]
    # Only the second question is sent again. One reply is enough.
    results = run_all(path, answer("29"))
    assert [r["id"] for r in run.get_counted(results)] == [1, 2]


def test_failure_of_the_model_does_not_stop_the_run(path):
    results = run_all(path, BAD_TOOL_CALL, answer("29"))
    assert [r["correct"] for r in run.get_counted(results)] == [False, True]


def test_skipped_question_is_not_sent_again(path):
    assert [r["status"] for r in run_all(path, TOO_LARGE, answer("29"))] == ["skipped", "answered"]
    # No reply is prepared, so sending any question would fail.
    assert len(run_all(path)) == 2


def save_two_models(tmp_path, monkeypatch, version="same"):
    """Save results where only question 1 counts for both models. Return the questions."""
    monkeypatch.setattr(run, "RESULTS_FOLDER", tmp_path)
    base = {"type": "regular", "agent_version": "same"}
    for model, question, status, correct in [
        ("a", Q1, "answered", True), ("a", Q2, "answered", True),
        ("b", Q1, "answered", False), ("b", Q2, "skipped", False),
    ]:
        result = {
            **base, "question": question["question"], "status": status, "correct": correct,
            "answer": "93" if correct else "94",
        }
        if model == "b":
            result["agent_version"] = version
        run.save_result(run.get_results_path(model), result)
    return [Q1, Q2]


def test_models_are_compared_on_the_same_questions(tmp_path, monkeypatch, capsys):
    run.compare("a", "b", save_two_models(tmp_path, monkeypatch))
    output = capsys.readouterr().out
    assert "1 shared" in output
    assert "all: 1/1" in output and "all: 0/1" in output


def test_models_with_different_agents_are_not_compared(tmp_path, monkeypatch):
    questions = save_two_models(tmp_path, monkeypatch, version="changed")
    with pytest.raises(SystemExit, match="different"):
        run.compare("a", "b", questions)


def test_saved_answers_are_checked_again_and_failures_stay():
    saved = [
        {"question": Q1["question"], "status": "answered", "answer": "93", "correct": False},
        {"question": Q2["question"], "status": "failed", "answer": None, "correct": False},
    ]
    assert [r["correct"] for r in run.rescore(saved, [Q1, Q2])] == [True, False]


def test_results_of_two_agent_versions_are_not_mixed(path, monkeypatch):
    run_all(path, answer("93"), answer("29"))
    monkeypatch.setattr(run, "get_agent_version", lambda: "changed")
    with pytest.raises(SystemExit, match="changed"):
        run_all(path)


def test_wait_covers_both_limits_of_a_minute():
    waits = []
    for tokens in (100, 4_000):
        usage = [{"prompt_tokens": tokens}]
        chat = run.slow_down(lambda messages, tools: None, usage, waits.append)
        chat([], [])
    assert waits == [6.5, 30]


def test_summary_counts_by_type_and_ignores_the_quota(monkeypatch):
    monkeypatch.setattr(run, "wilson_interval", lambda correct, runs: (0, 1))
    results = [
        {"type": "regular", "status": "answered", "correct": True},
        {"type": "edge", "status": "failed", "correct": False},
        {"type": "edge", "status": "stopped", "correct": False},
    ]
    lines = [line.split(",")[0] for line in run.summarize(results)]
    assert lines == ["all: 1/2", "regular: 1/1", "edge: 0/1"]
