"""Pure, dependency-free guards that run around the vector search.

Normalisation and the PII guard run before any lookup. The negation and numeric
guards compare the incoming question with the cached question of a candidate hit.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Literal

# --------------------------------------------------------------------------- #
# Normalisation
# --------------------------------------------------------------------------- #

_APOSTROPHES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u02bc": "'", "`": "'"})


def normalise(text: str) -> str:
    """Fold apostrophe variants, apply NFKC, lowercase and collapse whitespace.

    Idempotent, so every guard can call it without callers having to remember.
    """
    folded = unicodedata.normalize("NFKC", text.translate(_APOSTROPHES)).lower()
    return " ".join(folded.split())


# --------------------------------------------------------------------------- #
# PII guard
# --------------------------------------------------------------------------- #

# Order matters: each pattern masks its match before the next one runs, so an
# order ID or an email never gets re-reported as a card or phone number.
# The order-ID shape (ORD-12345678 / OD12345678) is an assumption for this
# domain and should move to config once a real tenant defines its own format.
_PII_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "email",
        re.compile(r"[a-z0-9._%+-]+@[a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,}", re.IGNORECASE),
        "[EMAIL]",
    ),
    ("order_id", re.compile(r"\b(?:ord|od)[-_]?[0-9]{6,}\b", re.IGNORECASE), "[ORDER_ID]"),
    # 13 to 19 digits, optionally grouped by single spaces or dashes.
    ("card", re.compile(r"(?<![0-9])(?:[0-9][ -]?){12,18}[0-9](?![0-9])"), "[CARD]"),
    # Indian mobile: starts 6-9, 10 digits, optional +91 / 91 / 0 prefix.
    (
        "phone",
        re.compile(r"(?<![0-9])(?:\+?91[\s-]?|0)?[6-9][0-9]{4}[\s-]?[0-9]{5}(?![0-9])"),
        "[PHONE]",
    ),
)


def _scan_pii(text: str) -> tuple[tuple[str, ...], str]:
    masked = normalise(text)
    kinds: list[str] = []
    for kind, pattern, placeholder in _PII_PATTERNS:
        masked, count = pattern.subn(placeholder, masked)
        if count:
            kinds.append(kind)
    return tuple(kinds), masked


def detect_pii(text: str) -> tuple[str, ...]:
    """Return the kinds of PII found, in a stable order. Empty means none."""
    return _scan_pii(text)[0]


def mask_pii(text: str) -> str:
    """Return the normalised text with PII replaced by placeholders, safe to log."""
    return _scan_pii(text)[1]


# --------------------------------------------------------------------------- #
# Negation guard
# --------------------------------------------------------------------------- #

NEGATION_WORDS: frozenset[str] = frozenset(
    {
        # English
        "not", "no", "never", "without", "cannot",
        "can't", "cant", "don't", "dont", "won't", "wont",
        "isn't", "isnt", "aren't", "arent", "wasn't", "wasnt", "weren't", "werent",
        "doesn't", "doesnt", "didn't", "didnt", "hasn't", "hasnt", "haven't", "havent",
        "hadn't", "hadnt", "wouldn't", "wouldnt", "couldn't", "couldnt",
        "shouldn't", "shouldnt",
        # Romanised Hinglish
        "nahi", "nahin", "nhi", "mat", "na", "bina",
    }
)  # fmt: skip

_TOKEN = re.compile(r"[\w']+")


def negation_tokens(text: str) -> tuple[str, ...]:
    """Negation words found in the text, in order of appearance."""
    tokens = (t.strip("'") for t in _TOKEN.findall(normalise(text)))
    return tuple(t for t in tokens if t in NEGATION_WORDS)


def has_negation(text: str) -> bool:
    return bool(negation_tokens(text))


def negation_mismatch(query: str, cached: str) -> bool:
    """True when exactly one of the two questions contains a negation word.

    This is presence, not count parity: "I didn't forget my password but can't
    log in" has two negations and still must not match a question with none.
    """
    return has_negation(query) != has_negation(cached)


# --------------------------------------------------------------------------- #
# Numeric guard
# --------------------------------------------------------------------------- #

# Grouped numbers first (1,500 / 1,50,000), then plain integers and decimals.
_NUMBER = re.compile(r"[0-9]{1,3}(?:,[0-9]{2,3})+(?:\.[0-9]+)?|[0-9]+(?:\.[0-9]+)?")


def extract_numbers(text: str) -> frozenset[str]:
    """ASCII-digit numbers in the text, with thousands separators removed."""
    return frozenset(m.replace(",", "") for m in _NUMBER.findall(normalise(text)))


def numbers_mismatch(query: str, cached: str) -> bool:
    """True when the two questions do not mention the same set of numbers."""
    return extract_numbers(query) != extract_numbers(cached)


# --------------------------------------------------------------------------- #
# Pair check used by the cache after a candidate clears the similarity threshold
# --------------------------------------------------------------------------- #

Conflict = Literal["negation", "number"]


def pair_conflict(query: str, cached: str) -> Conflict | None:
    """Reason to refuse serving `cached` for `query`, or None if the guards agree."""
    if negation_mismatch(query, cached):
        return "negation"
    if numbers_mismatch(query, cached):
        return "number"
    return None
