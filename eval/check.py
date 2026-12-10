"""Success rule for the evaluation: is the agent's answer correct?"""

import re
from typing import Any

# 5331, 5,331, 5 331 and 1,234.50. Models also use special narrow spaces.
_SEPARATORS = ",    "
_NUMBER = re.compile(rf"(?<![\d.])(?:\d{{1,3}}(?:[{_SEPARATORS}]\d{{3}})+|\d+)(?:\.\d+)?(?!\d)")


def extract_numbers(text: str) -> list[float]:
    """Return the numbers in a text, whatever thousands separator it uses."""
    return [float(re.sub(f"[{_SEPARATORS}]", "", match)) for match in _NUMBER.findall(text)]


def numbers_match(expected: float, found: float) -> bool:
    """Decide whether a number in the answer counts as the expected number."""
    return found == expected or found == round(expected)
    return found == expected


def _contains(answer: str, value: Any) -> bool:
    """Check that the answer contains one expected name or number."""
    if isinstance(value, str):
        plain = answer.replace("’", "'").lower()
        return value.replace("’", "'").lower() in plain
    return any(numbers_match(value, found) for found in extract_numbers(answer))


def is_correct(question: dict[str, Any], result: dict[str, Any]) -> bool:
    """Return True if the answer contains every expected value.

    question["expected"] is a list of requirements. Each one is a list of accepted
    alternatives, such as ["Beverages", "משקאות"].
    """
    answer = result.get("answer") or ""
    return all(any(_contains(answer, value) for value in options)
               for options in question["expected"])
