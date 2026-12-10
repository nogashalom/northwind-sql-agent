"""The agent loop: ask the model, run the tool it requests, return the result to it."""

import json
from collections.abc import Callable
from typing import Any

from agent import tools

MAX_STEPS = 10

SYSTEM_PROMPT = """You answer a sales manager's questions from a Northwind SQLite database.
Read the schema with the tools before you write a query. Never guess table or column names.
Every number in your answer must come from a query result."""

FUNCTIONS: dict[str, Callable[..., dict[str, Any]]] = {
    "list_tables": tools.list_tables,
    "describe_table": tools.describe_table,
    "run_select_query": tools.run_select_query,
}


def _tool_schema(name: str, description: str, params: dict[str, str]) -> dict[str, Any]:
    """Describe one tool in the format the model API expects."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    key: {"type": "string", "description": text} for key, text in params.items()
                },
                "required": list(params),
            },
        },
    }


TOOLS = [
    _tool_schema("list_tables", "List the tables in the database.", {}),
    _tool_schema(
        "describe_table",
        "Show a table's columns, types, foreign keys, row count and 3 sample rows.",
        {"table": "Exact table name from list_tables"},
    ),
    _tool_schema(
        "run_select_query",
        "Run one read-only SQLite SELECT query. Returns up to 50 rows.",
        {"sql": "One SELECT statement. Quote names that contain a space."},
    ),
]


def call_tool(name: str, arguments: str) -> dict[str, Any]:
    """Run the tool the model asked for. A mistake by the model returns an error dict."""
    # 1. the tool does not exist
    if name not in FUNCTIONS:
        return {"error": f"Unknown tool: {name}. Use one of {list(FUNCTIONS)}."}

    try:
        args = json.loads(arguments or "{}")
        return FUNCTIONS[name](**args)
    except (json.JSONDecodeError, TypeError) as exc:
        return {"error": f"Bad arguments for {name}: {exc}"}


def run_agent(
    question: str,
    chat: Callable[[list[dict[str, Any]], list[dict[str, Any]]], Any],
    history: list[dict[str, Any]] | None = None,
    max_steps: int = MAX_STEPS,
) -> dict[str, Any]:
    """Answer one question. chat(messages, tools) sends one request and returns the model's message.

    Returns "answer" or "error", with "steps" (the tools that ran), "requests" (calls to the
    model) and "messages" (pass it as history to continue the conversation).
    """
    messages = list(history or [{"role": "system", "content": SYSTEM_PROMPT}])
    messages.append({"role": "user", "content": question})
    steps: list[dict[str, Any]] = []

    for request in range(1, max_steps + 1):
        reply = chat(messages, TOOLS)
        messages.append(reply.model_dump(exclude_none=True))

        # 2. no tool requested: this is the final answer
        if not reply.tool_calls:
            return {
                "answer": reply.content,
                "steps": steps, "requests": request, "messages": messages,
            }

        for call in reply.tool_calls or []:
            name, arguments = call.function.name, call.function.arguments
            result = call_tool(name, arguments)
            steps.append({"tool": name, "arguments": arguments, "result": result})
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(result, ensure_ascii=False),
            })

    return {
        "error": f"No answer after {max_steps} steps.",
        "steps": steps, "requests": max_steps, "messages": messages,
    }
