"""Success rule for the evaluation: is the agent's answer correct?"""

import re
import unicodedata
from typing import Any

# Matches 5331, 5,331, 5 331 and 1,234.50.
_NUMBER = re.compile(r"(?<![\d.])(?:\d{1,3}(?:[, ]\d{3})+|\d+)(?:\.\d+)?(?!\d)")


def normalize(text: str) -> str:
    """Remove differences that do not matter: case, accents, special spaces and quotes."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = text.replace("’", "'").replace("״", '"').replace("”", '"')
    return re.sub(r"\s*/\s*", "/", text).lower()


def extract_numbers(text: str) -> list[float]:
    """Return the numbers in a text, whatever thousands separator it uses."""
    return [float(re.sub("[, ]", "", match)) for match in _NUMBER.findall(normalize(text))]


def numbers_match(expected: float, found: float) -> bool:
    """Accept the number up to a cent, or rounded to a whole number."""
    # SQLite versions can differ by 0.01 when they round a long sum.
    return abs(found - expected) < 0.015 or found == round(expected)


def _has_number(text: str, expected: float) -> bool:
    return any(numbers_match(expected, found) for found in extract_numbers(text))


def _find_names(answer: str, expected: list[dict[str, Any]]) -> list[tuple[int, int, int]]:
    """Return (start, end, index in expected) for every expected name in the answer."""
    found = []
    for index, item in enumerate(expected):
        for name in item["names"]:
            # Hebrew attaches prefixes to a word (בצרפת), so only Latin names need a left edge.
            left = r"(?<!\w)" if name.isascii() or name[0] < "֐" else ""
            pattern = left + re.escape(normalize(name)) + r"(?!\w)"
            found += [(m.start(), m.end(), index) for m in re.finditer(pattern, answer)]
    return sorted(found)


def is_correct(question: dict[str, Any], result: dict[str, Any]) -> bool:
    """Return True if the answer gives every expected number, next to the right name.

    Each item in question["expected"] has a "number", and "names" when the number belongs
    to something. The names are accepted alternatives, such as ["France", "צרפת"].
    """
    answer, expected = normalize(result.get("answer") or ""), question["expected"]
    if "names" not in expected[0]:
        return all(_has_number(answer, item["number"]) for item in expected)

    places = _find_names(answer, expected)
    after, before = set(), set()
    for i, (start, end, index) in enumerate(places):
        next_start = places[i + 1][0] if i + 1 < len(places) else len(answer)
        previous_end = places[i - 1][1] if i else 0
        if _has_number(answer[end:next_start], expected[index]["number"]):
            after.add(index)
        if _has_number(answer[previous_end:start], expected[index]["number"]):
            before.add(index)
    # One writing order must hold for the whole answer, so swapped numbers do not pass.
    return len(expected) in (len(after), len(before))
