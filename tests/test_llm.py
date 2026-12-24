"""Tests for agent/llm.py. No request leaves this computer."""

import copy
import inspect
import json
import os
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
from openai import OpenAIError
from openai.types.chat import ChatCompletion

from agent.llm import LLMError, create_chat, create_client
from agent.loop import TOOLS, run_agent

MESSAGES = [{"role": "user", "content": "hello"}]


def make_response(content=None, calls=(), usage=None):
    """Build a response in the real format of the openai library."""
    tool_calls = [
        {"id": i, "type": "function", "function": {"name": n, "arguments": a}}
        for i, n, a in calls
    ] or None
    message = {"role": "assistant", "content": content, "tool_calls": tool_calls}
    return ChatCompletion.model_validate({
        "id": "fake", "object": "chat.completion", "created": 0, "model": "fake",
        "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
        "usage": usage,
    })


class FakeClient:
    """Gives the replies in order and keeps a copy of every request."""

    def __init__(self, *replies):
        self.replies, self.sent = list(replies), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **request):
        self.sent.append(copy.deepcopy(request))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture
def provider(monkeypatch):
    """A local server that answers every request with server.status."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            body = b'{"error": {"message": "secret provider details"}}'
            self.send_response(self.server.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def ask_provider(port):
    """Send one real HTTP request to a local port, without retries."""
    client = create_client("test-key", f"http://127.0.0.1:{port}/v1")
    return create_chat("some-model", client.with_options(max_retries=0))(MESSAGES, TOOLS)


@pytest.fixture
def settings(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://provider.test/v1")
    monkeypatch.setenv("LLM_MODEL", "default-model")


def test_client_uses_the_environment(settings):
    client = create_client()
    assert client.api_key == "test-key"
    assert str(client.base_url).rstrip("/") == "https://provider.test/v1"


@pytest.mark.parametrize("name", ["LLM_API_KEY", "LLM_BASE_URL"])
def test_client_names_the_missing_setting(settings, monkeypatch, name):
    monkeypatch.delenv(name)
    with pytest.raises(ValueError, match=name):
        create_client()


def test_settings_are_read_from_the_env_file(tmp_path):
    """Run a copy in its own folder, so the real .env is never read or changed."""
    (tmp_path / "agent").mkdir()
    source = Path(__file__).resolve().parent.parent / "agent" / "llm.py"
    shutil.copy(source, tmp_path / "agent" / "llm.py")
    (tmp_path / ".env").write_text("LLM_API_KEY=from-file\nLLM_BASE_URL=https://file.test/v1\n")
    script = tmp_path / "main.py"
    script.write_text("from agent.llm import create_client\nprint(create_client().api_key)")
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLM_")}
    result = subprocess.run(
        [sys.executable, str(script)], env=env, capture_output=True, text=True, check=False
    )
    assert result.stdout.strip() == "from-file", result.stderr


def test_missing_model_is_reported(settings, monkeypatch):
    monkeypatch.delenv("LLM_MODEL")
    with pytest.raises(ValueError, match="LLM_MODEL"):
        create_chat(client=FakeClient())


def test_chat_has_the_signature_the_loop_expects(settings):
    assert list(inspect.signature(create_chat(client=FakeClient())).parameters) == [
        "messages", "tools",
    ]


def test_chat_sends_the_request_and_returns_the_message(settings):
    response = make_response(calls=[("c1", "list_tables", "{}")])
    client = FakeClient(response)
    reply = create_chat("some-model", client)(MESSAGES, TOOLS)
    assert reply is response.choices[0].message
    assert client.sent == [{"model": "some-model", "messages": MESSAGES, "tools": TOOLS}]


def test_token_usage_of_every_request_is_saved(settings):
    first = {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}
    second = {"prompt_tokens": 150, "completion_tokens": 5, "total_tokens": 155}
    replies = [make_response("a", usage=first), make_response("b", usage=second)]
    usage = []
    chat = create_chat(client=FakeClient(*replies), usage=usage)
    assert chat(MESSAGES, TOOLS) is replies[0].choices[0].message
    chat(MESSAGES, TOOLS)
    assert usage == [
        {"prompt_tokens": 100, "completion_tokens": 20},
        {"prompt_tokens": 150, "completion_tokens": 5},
    ]


def test_missing_token_usage_is_not_invented(settings):
    usage = []
    create_chat(client=FakeClient(make_response("a")), usage=usage)(MESSAGES, TOOLS)
    assert usage == []


def test_default_model_comes_from_the_environment(settings):
    client = FakeClient(make_response("hi"))
    create_chat(client=client)(MESSAGES, TOOLS)
    assert client.sent[0]["model"] == "default-model"


@pytest.mark.parametrize("status, text", [
    (429, "rate limit"), (401, "LLM_API_KEY"), (400, "400"), (500, "500"),
])
def test_provider_errors_become_a_clear_message(provider, status, text):
    provider.status = status
    with pytest.raises(LLMError, match=text) as caught:
        ask_provider(provider.server_port)
    assert "secret" not in str(caught.value)


def test_no_connection_becomes_a_clear_message(provider):
    provider.server_close()
    with pytest.raises(LLMError, match="reach"):
        ask_provider(provider.server_port)


def test_other_library_errors_become_a_clear_message(settings):
    client = FakeClient(OpenAIError("secret provider details"))
    with pytest.raises(LLMError, match="failed"):
        create_chat(client=client)(MESSAGES, TOOLS)


def test_response_without_choices_becomes_a_clear_message(settings):
    response = make_response("a")
    response.choices = []
    with pytest.raises(LLMError, match="empty"):
        create_chat(client=FakeClient(response))(MESSAGES, TOOLS)


def test_agent_answers_through_create_chat(settings):
    sql = json.dumps({"sql": "SELECT COUNT(*) FROM Customers"})
    client = FakeClient(
        make_response(calls=[("c1", "run_select_query", sql)]), make_response("93")
    )
    result = run_agent("How many customers?", create_chat(client=client))
    assert result["answer"] == "93"
    assert result["steps"][0]["result"]["rows"] == [[93]]
    call, tool_result = client.sent[1]["messages"][-2:]
    assert call["tool_calls"][0]["id"] == tool_result["tool_call_id"] == "c1"
