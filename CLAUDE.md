# Project: AI SQL Agent

## Overview
One agent that answers a sales manager's questions from the Northwind SQLite database.
Course project: one user type, one task, three tools. The app is read-only.

## Stack
Python 3.11+, sqlite3 from the standard library, pytest.
The model is called through an OpenAI-compatible API. The UI is Streamlit.

## Code conventions
- Full type hints and a one-line docstring on every public function.
- snake_case, verb first (describe_table, not table_describe).
- Tools return JSON-serializable dicts. On failure they return {"error": "<reason>"} and never raise.

## Structure
- spec.md: required behavior. Read it before changing code.
- agent/tools.py: the three tools. No model calls here.
- agent/loop.py: the agent loop and the system prompt. The model is passed in as chat(messages, tools).
- agent/llm.py: connects to the provider and creates chat. Provider errors become LLMError.
- app.py: the Streamlit page. ui/results.py: prepares results and errors for the screen.
  ui/charts.py: chooses and builds the chart of an answer. ui/activity.py: the agent's steps in words.
  ui/style.css: the look of the page. The colors and the font are in .streamlit/config.toml.
- eval/: test questions with reference queries, and the success rule (is_correct).
  eval/run.py runs them on a model, saves the results and compares two models.
  eval/injection/: the prompt injection test, on a copy of the database, and its results.
- tests/: one test file per module.
- data/northwind.db: source data. Never modify it.

## Do / Don't
- Do: compute every number in SQL, never in the model.
- Do: enforce read-only access in code and in the connection, not only in the prompt.
- Don't: add a fourth tool or a dependency without asking.
- Don't: hardcode a provider, model name or key. They come from environment variables.
- Don't: commit to main. Work on a branch and open a Pull Request.
- Don't: change tool behavior without updating spec.md in the same commit.

## Testing
Every new function gets a test. Run `python -m pytest` before finishing.
