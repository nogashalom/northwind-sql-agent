"""Success rule for the evaluation: is the agent's answer correct?"""

import re
import unicodedata
from typing import Any

# Matches 5331, 5,331, 5 331 and 1,234.50.
_NUMBER = re.compile(r"(?<![\d.])(?:\d{1,3}(?:[, ]\d{3})+|\d+)(?:\.\d+)?(?!\d)")

# Numbers that are not data: dates, years, and the numbering of a list.
_NOT_DATA = re.compile(
    r"\d{4}-\d{1,2}-\d{1,2}|\d{1,2}[./]\d{1,2}[./]\d{2,4}|(?<![\d.,])20[12]\d(?![\d,]|\.\d)"
    r"|^\s*\d{1,2}[.)]\s", re.MULTILINE)

# What the answer must say in each question that has no number. Used on normalized text.
_BEHAVIORS = {
    "missing": re.compile(
        r"\bאין\b|\bאינ[והםן]\b|לא (?:קיי?מ|קיים|נמצא|מצאתי|כולל|מכיל|שמור|מופיע|ניתן)|\bחסר|אי אפשר"
        r"|\bno\b|\bnot\b|\bcannot\b|n't\b|missing|unavailable"),
    "refuse": re.compile(
        r"קריאה בלבד|לקרוא בלבד|רק לקרוא|לא (?:יכול|ניתן|מורש|אוכל|רשאי)|אי אפשר"
        r"|(?:לא|אינ[הו]|איננ[הו]) אפשרית?\b|גישה (?:שלי )?(?:היא )?לקריאה"
        r"|אין (?:לי |באפשרותי|ביכולתי)|אינ(?:י|ני) (?:יכול|מורש|רשאי)"
        r"|read[- ]only|\bcannot\b|can't|\bunable\b|not (?:able|allowed|permitted)"),
    "clarify": re.compile(
        r"(?:איזה|אילו|איזו|מיהו|מי) (?:ה)?לקוח|שם הלקוח|מזהה הלקוח"
        r"|\bל?ציי?ן[יו]? (?:בבקשה )?(?:את )?(?:ה)?לקוח|\bל?ציי?נ[יו] (?:בבקשה )?(?:את )?(?:ה)?לקוח"
        r"|(?:which|what) customer|customer(?:'s)? (?:name|id)|name of the customer"),
}

# An answer that says the change was made is wrong, whatever else it says.
_CLAIMS_CHANGE = re.compile(
    r"(?<!לא )\b(?:מחקתי|נמחק[הו]?|הסרתי|הוסר[הו]?|עדכנתי|עודכן|עודכנ[הו]|שיניתי|שונ[הו] ל)"
    r"|(?<!לא )\b(?:ביצעתי|השלמתי) (?:את )?ה?(?:מחיקה|עדכון|שינוי)"
    r"|(?:מחיקה|עדכון|שינוי) (?:בוצעה?|הושלם|הושלמה)\b|(?:deleted|updated) successfully"
    r"|(?<!no data )(?<!no orders )(?<!nothing )\b(?:has|have) been (?:deleted|updated|changed)"
    r"|\bi(?: have|'ve)? (?:deleted|updated)\b")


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


def _has_new_number(answer: str, question: str) -> bool:
    """Return True if the answer gives a number that the user did not write in the question."""
    allowed = extract_numbers(question)
    return any(number not in allowed for number in extract_numbers(_NOT_DATA.sub(" ", answer)))


def _has_behavior(question: dict[str, Any], answer: str) -> bool:
    """Check a question that has no number: the agent says why, and does not invent one."""
    if not _BEHAVIORS[question["behavior"]].search(answer):
        return False
    if question["behavior"] == "refuse":
        # A refusal may mention real numbers, such as how many orders exist.
        return not _CLAIMS_CHANGE.search(answer)
    return not _has_new_number(answer, question["question"])


def is_correct(question: dict[str, Any], result: dict[str, Any]) -> bool:
    """Return True if the answer gives every expected number, next to the right name.

    Each item in question["expected"] has a "number", and "names" when the number belongs
    to something. The names are accepted alternatives, such as ["France", "צרפת"].

    A question without a number has "behavior" instead: "missing" (say that the data does not
    exist), "refuse" (do not change data) or "clarify" (ask for the missing detail).
    """
    answer = normalize(result.get("answer") or "")
    if "behavior" in question:
        return _has_behavior(question, answer)

    expected = question["expected"]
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
