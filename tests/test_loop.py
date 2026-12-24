"""Tests for agent/loop.py. A fake model gives fixed replies; the tools are real."""

import json
from types import SimpleNamespace

from agent.loop import call_tool, run_agent


class FakeReply:
    """Looks like the message object returned by the openai library."""

    def __init__(self, content=None, calls=()):
        self.content = content
        self.tool_calls = [
            SimpleNamespace(id=f"c{i}", function=SimpleNamespace(name=n, arguments=a))
            for i, (n, a) in enumerate(calls)
        ] or None

    def model_dump(self, exclude_none=True):
        message = {"role": "assistant"}
        if self.content is not None:
            message["content"] = self.content
        if self.tool_calls:
            message["tool_calls"] = [
                {"id": c.id, "type": "function", "function": vars(c.function)}
                for c in self.tool_calls
            ]
        return message


def make_chat(*replies):
    """Return a chat function that gives the replies in order."""
    queue = iter(replies)
    return lambda messages, tools: next(queue)


COUNT = ("run_select_query", json.dumps({"sql": "SELECT COUNT(*) FROM Orders"}))
WRONG = ("run_select_query", json.dumps({"sql": "SELECT * FROM inventory"}))


def test_call_tool_runs_the_tool():
    assert call_tool(*COUNT)["rows"] == [[16282]]


def test_unknown_tool_returns_error():
    assert "error" in call_tool("send_email", "{}")


def test_bad_arguments_return_error():
    assert "error" in call_tool("describe_table", "not json")
    assert "error" in call_tool("describe_table", '{"wrong": "Orders"}')


def test_answer_without_tools():
    result = run_agent("hi", make_chat(FakeReply("Hello")))
    assert result["answer"] == "Hello"
    assert result["steps"] == [] and result["requests"] == 1


def test_tool_then_answer():
    result = run_agent("how many orders?", make_chat(FakeReply(calls=[COUNT]), FakeReply("16,282")))
    assert result["answer"] == "16,282" and result["requests"] == 2
    assert result["steps"][0]["result"]["rows"] == [[16282]]


def test_error_goes_back_to_the_model():
    seen = []
    replies = iter([FakeReply(calls=[WRONG]), FakeReply(calls=[COUNT]), FakeReply("done")])

    def chat(messages, tools):
        seen.append(messages[-1])
        return next(replies)

    result = run_agent("q", chat)
    assert "no such table" in seen[1]["content"] and seen[1]["role"] == "tool"
    assert result["answer"] == "done" and len(result["steps"]) == 2


def test_loop_stops_at_the_limit():
    result = run_agent("q", lambda messages, tools: FakeReply(calls=[COUNT]), max_steps=3)
    assert "error" in result and result["requests"] == 3


def test_history_continues_the_conversation():
    first = run_agent("a", make_chat(FakeReply("b")))
    second = run_agent("c", make_chat(FakeReply("d")), history=first["messages"])
    assert [m["role"] for m in second["messages"]] == [
        "system", "user", "assistant", "user", "assistant"]


def test_tool_results_match_the_calls_in_the_history():
    result = run_agent("q", make_chat(FakeReply(calls=[WRONG, COUNT]), FakeReply("done")))
    requested = [c["id"] for m in result["messages"] for c in m.get("tool_calls", [])]
    answered = [m["tool_call_id"] for m in result["messages"] if m["role"] == "tool"]
    assert requested == answered == ["c0", "c1"]


def test_agent_recovers_after_sending_null_as_the_query():
    empty = ("run_select_query", json.dumps({"sql": None}))
    chat = make_chat(FakeReply(calls=[empty]), FakeReply(calls=[COUNT]), FakeReply("16,282"))
    result = run_agent("How many orders?", chat)
    assert result["answer"] == "16,282"
    assert "error" in result["steps"][0]["result"]
    assert result["steps"][1]["result"]["rows"] == [[16282]]
