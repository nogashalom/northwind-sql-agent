"""The connection to the model provider. Works with any OpenAI-compatible API."""

import os
from collections.abc import Callable
from typing import Any

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    OpenAI,
    OpenAIError,
    RateLimitError,
)

# Once, on import: a variable that is already set wins over the .env file.
load_dotenv()

TIMEOUT_SECONDS = 60


class LLMError(RuntimeError):
    """The model did not answer. The message is safe to show to the user."""


def _setting(name: str, value: str | None) -> str:
    """Return the value that was passed, or the environment variable with this name."""
    value = value or os.getenv(name)
    if not value:
        raise ValueError(f"{name} is missing")
    return value


def create_client(api_key: str | None = None, base_url: str | None = None) -> OpenAI:
    """Create the API client. Missing values come from LLM_API_KEY and LLM_BASE_URL."""
    return OpenAI(
        api_key=_setting("LLM_API_KEY", api_key),
        base_url=_setting("LLM_BASE_URL", base_url),
        timeout=TIMEOUT_SECONDS,
    )


def create_chat(
    model: str | None = None,
    client: Any = None,
    usage: list[dict[str, int]] | None = None,
) -> Callable[[list[dict[str, Any]], list[dict[str, Any]]], Any]:
    """Return the chat(messages, tools) function that run_agent expects.

    The model name comes from LLM_MODEL if it is not passed, so replacing the model
    is a change of settings and not of code. If a usage list is passed, the token
    counts of every request are added to it.
    """
    model = _setting("LLM_MODEL", model)
    client = client or create_client()

    def chat(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Any:
        """Send one request and return the model's message, including its tool calls."""
        # The client already retries twice on a rate limit or a lost connection.
        try:
            response = client.chat.completions.create(
                model=model, messages=messages, tools=tools
            )
        except RateLimitError as exc:
            raise LLMError("API rate limit reached. Please try again later.") from exc
        except AuthenticationError as exc:
            raise LLMError("The API key was rejected. Check LLM_API_KEY.") from exc
        except APIConnectionError as exc:
            raise LLMError("Could not reach the model provider.") from exc
        except APIStatusError as exc:
            raise LLMError(f"The provider rejected the request ({exc.status_code}).") from exc
        except OpenAIError as exc:
            raise LLMError("The model request failed.") from exc
        if usage is not None and response.usage:
            usage.append({
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
            })
        if not response.choices:
            raise LLMError("The provider returned an empty response.")
        return response.choices[0].message

    return chat
