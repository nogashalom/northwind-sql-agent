"""Run the evaluation questions on one model, save every result and print the summary.

python -m eval.run openai/gpt-oss-20b
Stopped by the quota? Run the same command again: it continues where it stopped.

python -m eval.run openai/gpt-oss-20b --compare openai/gpt-oss-120b
Sends nothing. Compares the saved results, only on questions that count for both models.
"""

import argparse
import hashlib
import json
import re
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from agent import loop, tools
from agent.llm import LLMError, create_chat
from eval.check import is_correct

FOLDER = Path(__file__).resolve().parent
QUESTIONS_PATH = FOLDER / "questions.json"
RESULTS_FOLDER = FOLDER / "results"

# Free plan of Groq: 10 requests and 8,000 tokens a minute.
SECONDS_BETWEEN_REQUESTS = 6.5
TOKENS_PER_MINUTE = 8_000


def wilson_interval(correct: int, runs: int, z: float = 1.96) -> tuple[float, float]:
    """Return the low and high ends of the 95% Wilson interval for correct out of runs."""
    p = correct / runs
    center = p + z**2 / (2 * runs)
    margin = z * (p * (1 - p) / runs + z**2 / (4 * runs**2)) ** 0.5
    bottom = 1 + z**2 / runs
    return (center - margin) / bottom, (center + margin) / bottom


def classify_error(error: LLMError) -> str:
    """Return "failed" if the model is at fault, "skipped" or "stopped" if it is not."""
    cause = error.__cause__
    # The response had no message in it. For the user this is the same as no answer.
    if cause is None:
        return "failed"
    # The model wrote a tool call that the provider could not accept.
    if getattr(cause, "code", None) == "tool_use_failed" or (
        "tool call validation failed" in str(cause).lower()
    ):
        return "failed"
    # One request is larger than the quota of a minute, so trying again will not help.
    if getattr(cause, "status_code", None) == 413:
        return "skipped"
    # The quota ended, the connection was lost, or a setting is wrong.
    return "stopped"


def get_agent_version() -> str:
    """Return a short code that changes when the prompt or the tools change."""
    text = "".join(Path(module.__file__).read_text(encoding="utf-8") for module in (loop, tools))
    return hashlib.sha256(text.encode()).hexdigest()[:8]


def slow_down(chat: Callable, usage: list[dict[str, int]], sleep: Callable) -> Callable:
    """Wait after every request, long enough for both limits of a minute."""

    def slow_chat(messages: list[dict[str, Any]], tool_list: list[dict[str, Any]]) -> Any:
        reply = chat(messages, tool_list)
        tokens = sum(usage[-1].values()) if usage else 0
        sleep(max(SECONDS_BETWEEN_REQUESTS, tokens * 60 / TOKENS_PER_MINUTE))
        return reply

    return slow_chat


def get_steps(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the tools that ran, from the messages, in the same format as run_agent."""
    results = {m["tool_call_id"]: m["content"] for m in messages if m["role"] == "tool"}
    calls = [call for m in messages for call in m.get("tool_calls") or []]
    return [
        {
            "tool": call["function"]["name"],
            "arguments": call["function"]["arguments"],
            "result": json.loads(results[call["id"]]),
        }
        for call in calls if call["id"] in results
    ]


def run_question(
    question: dict[str, Any], model: str, client: Any = None, sleep: Callable = time.sleep
) -> dict[str, Any]:
    """Run the agent on one question and return everything that is worth saving."""
    usage: list[dict[str, int]] = []
    send = slow_down(create_chat(model, client, usage), usage, sleep)
    conversation: list[dict[str, Any]] = []

    def chat(messages: list[dict[str, Any]], tool_list: list[dict[str, Any]]) -> Any:
        # run_agent returns no steps when a request fails, so keep what was sent.
        conversation[:] = messages
        return send(messages, tool_list)

    try:
        result = loop.run_agent(question["question"], chat)
        status = "failed" if "error" in result else "answered"
    except LLMError as exc:
        details = getattr(exc.__cause__, "body", None)
        status = classify_error(exc)
        result = {
            "error": str(exc), "details": str(details), "steps": get_steps(conversation),
        }
    return {
        "id": question["id"],
        "type": question["type"],
        "question": question["question"],
        "status": status,
        "correct": status == "answered" and is_correct(question, result),
        "answer": result.get("answer"),
        "error": result.get("error"),
        # The provider writes the ID of our account in its errors, and this file is public.
        "details": re.sub(r"\borg_\w+", "org_***", result.get("details") or "") or None,
        "requests": len(usage),
        "usage": usage,
        "steps": result.get("steps", []),
        "model": model,
        "agent_version": get_agent_version(),
        "time": datetime.now().isoformat(timespec="seconds"),
    }


def get_results_path(model: str) -> Path:
    """Return the results file of a model."""
    return RESULTS_FOLDER / f"{model.replace('/', '_')}.jsonl"


def load_results(path: Path) -> list[dict[str, Any]]:
    """Return the saved results, one from each line."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def rescore(results: list[dict[str, Any]], questions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Check the saved answers again, so a fix in is_correct does not need a new run."""
    by_text = {question["question"]: question for question in questions}
    return [
        {**r, "correct": is_correct(by_text[r["question"]], r)} if r["status"] == "answered" else r
        for r in results
    ]


def save_result(path: Path, result: dict[str, Any]) -> None:
    """Add one result to the end of the file. Earlier results are never changed."""
    path.parent.mkdir(exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(result, ensure_ascii=False) + "\n")


def get_counted(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the results that count: an answer, or a failure of the model."""
    return [r for r in results if r["status"] in ("answered", "failed")]


def get_skipped(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the results of questions that were too large to send."""
    return [r for r in results if r["status"] == "skipped"]


def keep_shared(
    first: list[dict[str, Any]], second: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return the counted results of two models, only for questions that both of them have."""
    first, second = get_counted(first), get_counted(second)
    shared = {r["question"] for r in first} & {r["question"] for r in second}
    return (
        [r for r in first if r["question"] in shared],
        [r for r in second if r["question"] in shared],
    )


def summarize(results: list[dict[str, Any]]) -> list[str]:
    """Return one line for all the questions and one for each type."""
    counted, lines = get_counted(results), []
    for kind in ["all", *dict.fromkeys(r["type"] for r in counted)]:
        group = [r["correct"] for r in counted if kind in ("all", r["type"])]
        if group:
            low, high = wilson_interval(sum(group), len(group))
            low = max(low, 0.0)  # rounding can leave -0.00
            lines.append(f"{kind}: {sum(group)}/{len(group)}, 95% Wilson {low:.2f}-{high:.2f}")
    return lines


def run_all(
    questions: list[dict[str, Any]], model: str, path: Path,
    client: Any = None, sleep: Callable = time.sleep,
) -> None:
    """Run every question that has no counted result yet, and save after each one."""
    results = load_results(path)
    saved = get_counted(results) + get_skipped(results)
    if any(r["agent_version"] != get_agent_version() for r in saved):
        raise SystemExit(f"The prompt or tools changed. Move {path.name} away and start again.")
    done = {r["question"] for r in saved}
    for question in questions:
        if question["question"] in done:
            continue
        result = run_question(question, model, client, sleep)
        save_result(path, result)
        mark = "correct" if result["correct"] else "wrong"
        print(question["id"], mark if result["status"] == "answered" else result["status"],
              result["error"] or "")
        if result["status"] == "stopped":
            print("Stopped. This question is not counted. Run the same command later.")
            break


def compare(model: str, other: str, questions: list[dict[str, Any]]) -> None:
    """Print the summaries of two models on the questions that both of them have."""
    results = keep_shared(
        *(rescore(load_results(get_results_path(name)), questions) for name in (model, other))
    )
    versions = {r["agent_version"] for group in results for r in group}
    if len(versions) > 1:
        raise SystemExit("The two models ran with different prompts or tools.")
    print(f"Compared on {len(results[0])} shared questions.")
    for name, group in zip((model, other), results):
        print(f"\n{name}")
        print("\n".join(summarize(group)))


def main() -> None:
    """Read the command line, run the questions and print the summary."""
    parser = argparse.ArgumentParser(description="Run the evaluation on one model.")
    parser.add_argument("model", help="model name, as the provider writes it")
    parser.add_argument("--limit", type=int, help="run only the first questions")
    parser.add_argument("--compare", metavar="MODEL", help="compare saved results, run nothing")
    args = parser.parse_args()
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    if args.compare:
        return compare(args.model, args.compare, questions)
    path = get_results_path(args.model)
    run_all(questions[:args.limit], args.model, path)
    results = rescore(load_results(path), questions)
    print(f"Counted {len(get_counted(results))} of {len(questions)} questions. "
          f"Skipped, too large: {len(get_skipped(results))}.")
    print("\n".join(summarize(results)))


if __name__ == "__main__":
    main()
