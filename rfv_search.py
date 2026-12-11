"""Search over the NHAMCS reason-for-visit code book.

The code list was extracted from the 2022 NHAMCS ED public use file
documentation (Appendix II) into rfv_codes.json, so the web app can offer a
symptom picker instead of asking the user to know numeric codes.
"""
import json
import re
from difflib import SequenceMatcher
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CODES_FILE = BASE_DIR / "rfv_codes.json"

with CODES_FILE.open(encoding="utf-8") as handle:
    CODES = json.load(handle)

BY_CODE = {record["code"]: record for record in CODES}


def _words(text):
    """Split a phrase into lowercase words."""
    return [word for word in re.split(r"[^a-z0-9]+", text.lower()) if word]


def _starts_with(token, words):
    """True when the token is the beginning of any of the words."""
    return any(word.startswith(token) for word in words)


def describe(code):
    """The description for a code, or an empty string when it is unknown."""
    record = BY_CODE.get(str(code))
    return record["description"] if record else ""


def _format_result(record):
    return {
        "code": record["code"],
        "description": record["description"],
        "group": record["group"],
        "also": record["includes"][:3],
    }


def search_codes(query, limit=12):
    """Rank reason-for-visit codes against a free-text symptom query.

    A code typed directly ("1545.1") wins outright. Otherwise the words are
    matched against the title, then the "Includes" synonyms, then the body
    system group. A code whose "Excludes" list mentions the query is pushed
    down, because the code book says that symptom belongs somewhere else.
    """
    query = (query or "").strip()
    if not query:
        records = CODES if limit is None else CODES[:limit]
        return [_format_result(record) for record in records]

    scored = {}

    # a numeric code was typed - match on the code itself
    digits = re.sub(r"[^0-9]", "", query)
    if digits:
        for record in CODES:
            if record["code"].replace(".", "").startswith(digits):
                scored[record["code"]] = 1000

    query_tokens = _words(query)
    tokens = [token for token in query_tokens if token != "and"]
    for record in CODES:
        title = _words(record["description"])
        details = _words(" ".join(record["aliases"] + record["includes"]))
        group = _words(record["group"])
        blob = title + details + group

        if tokens and all(_starts_with(token, title) for token in tokens):
            score = 400
        elif tokens and all(_starts_with(token, details) for token in tokens):
            score = 250
        elif tokens and all(_starts_with(token, blob) for token in tokens):
            score = 150
        else:
            if "and" in query_tokens:
                title_matches = sum(_starts_with(token, title) for token in tokens)
                detail_matches = sum(_starts_with(token, details) for token in tokens)
                if title_matches:
                    score = 100 + int(80 * title_matches / len(tokens))
                elif detail_matches:
                    score = 60 + int(60 * detail_matches / len(tokens))
                else:
                    score = 0
            else:
                missed = [token for token in tokens if not _starts_with(token, blob)]
                score = 0
                if len(missed) == 1 and (
                        len(missed) < len(tokens)
                        or (len(tokens) == 1 and len(missed[0]) >= 4)):
                    # Allow one misspelt word only when the others match.
                    missed_word = missed[0]
                    for word in set(title):
                        if SequenceMatcher(
                                None, missed_word, word).ratio() >= 0.75:
                            score = 120
                            break
        if score == 0:
            continue

        exclude_match = any(
            all(_starts_with(token, _words(exclude)) for token in tokens)
            for exclude in record["excludes"]
        )
        if exclude_match and not all(_starts_with(token, title) for token in tokens):
            score -= 120
        scored[record["code"]] = max(scored.get(record["code"], 0), score)

    ordered = sorted(scored.items(),
                     key=lambda item: (-item[1], len(BY_CODE[item[0]]["description"])))
    return [_format_result(BY_CODE[code]) for code, _score in ordered[:limit]]
