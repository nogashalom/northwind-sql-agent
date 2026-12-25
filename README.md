# AI SQL Agent

An agent that lets a sales manager ask business questions in plain language.
It reads the Northwind database schema, writes a SELECT query, runs it, and explains the result.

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

## Data

`data/northwind.db` comes from [jpwhite3/northwind-SQLite3](https://github.com/jpwhite3/northwind-SQLite3) (MIT, see `data/LICENSE-northwind`).
