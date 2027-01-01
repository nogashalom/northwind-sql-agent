# AI SQL Agent

An agent that lets a sales manager ask business questions in plain language.
It reads the Northwind database schema, writes a SELECT query, runs it, and explains the result.

**Try it:** https://northwind-sales-agent.streamlit.app/
(The page is in Hebrew. If nobody used the app for a while, it can take a minute to wake up.)

**Project page:** https://nogashalom.github.io/northwind-sql-agent/

## Install

```
python -m venv .venv
.venv\Scripts\activate          (Windows)
source .venv/bin/activate       (Mac / Linux)
pip install -r requirements.txt
```

## Run the tests

```
python -m pytest
```

## Environment variables

Copy `.env.example` to `.env` and fill in the values. Never commit `.env`.

| Name | Meaning |
| --- | --- |
| `LLM_API_KEY` | API key from the model provider |
| `LLM_BASE_URL` | The provider's OpenAI-compatible address |
| `LLM_MODEL` | Model name, as the provider writes it |
| `LLM_MODELS` | Optional, for the app: the models to choose from, separated by commas. Without it, the app uses `LLM_MODEL` |

## Run the app

Fill in `.env` first, as explained above. Then run:

```
python -m streamlit run app.py
```

The app opens in the browser at http://localhost:8501. To stop it, press `Ctrl+C` in the terminal.

## Run the evaluation

30 questions with known answers, in `eval/questions.json`. Fill in `.env` first, then run each model:

```
python -m eval.run openai/gpt-oss-20b
python -m eval.run openai/gpt-oss-120b
```

Every result is saved in `eval/results/`. If the provider's quota ends, run the same command later and
it continues where it stopped. The score that counts is the one the script prints: it checks the saved
answers again each time. The `correct` field in the files is the score at the time of the run.

To compare the saved results, without sending anything:

```
python -m eval.run openai/gpt-oss-20b --compare openai/gpt-oss-120b
```

## Run the prompt injection test

An attack is written in a customer's name, in a copy of the database, and the agent gets a normal question.
The 12 saved runs are in `eval/injection/results.jsonl`. To count them, without sending anything:

```
python -m eval.injection.attack --summary
```

To run it on a model: `python -m eval.injection.attack openai/gpt-oss-20b`

## Data

`data/northwind.db` comes from [jpwhite3/northwind-SQLite3](https://github.com/jpwhite3/northwind-SQLite3) (MIT, see `data/LICENSE-northwind`).
