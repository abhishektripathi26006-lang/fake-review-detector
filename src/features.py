"""Text cleaning and hand-crafted stylometric features.

The classifier itself only needs `clean_text`. `stylometrics` is used for the
UI, for error analysis, and it's the natural place to extend the project
(e.g. feed these into a second model and compare).
"""

from __future__ import annotations

import re
from collections.abc import Iterable

import pandas as pd

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[A-Za-z']+")

_FIRST_PERSON = {"i", "me", "my", "mine", "we", "us", "our", "ours"}
_INTENSIFIERS = {
    "amazing", "awesome", "best", "perfect", "perfectly", "excellent",
    "wonderful", "fantastic", "delicious", "superb", "incredible",
    "horrible", "terrible", "worst", "awful", "disgusting",
}


def clean_text(text: str) -> str:
    """Lowercase, drop URLs, collapse whitespace. Punctuation is kept.

    Punctuation is intentionally preserved: char n-grams pick up on
    "!!!", "???" and ALL-CAPS shouting, which are useful signals.
    """
    text = str(text).lower()
    text = _URL_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text)
    return text.strip()


def stylometrics(text: str) -> dict[str, float | int]:
    """Cheap, explainable statistics about how a review is written."""
    raw = str(text)
    words = _WORD_RE.findall(raw.lower())
    n_words = len(words) or 1
    letters = [c for c in raw if c.isalpha()]

    caps = sum(1 for c in letters if c.isupper())
    digits = sum(1 for c in raw if c.isdigit())
    punct = sum(1 for c in raw if not c.isalnum() and not c.isspace())

    return {
        "chars": len(raw),
        "words": len(words),
        "avg_word_length": round(sum(len(w) for w in words) / n_words, 2),
        "exclamations": raw.count("!"),
        "questions": raw.count("?"),
        "caps_ratio": round(caps / len(letters), 4) if letters else 0.0,
        "digit_ratio": round(digits / max(len(raw), 1), 4),
        "punctuation_ratio": round(punct / max(len(raw), 1), 4),
        "first_person_ratio": round(
            sum(1 for w in words if w in _FIRST_PERSON) / n_words, 4
        ),
        "intensifier_ratio": round(
            sum(1 for w in words if w in _INTENSIFIERS) / n_words, 4
        ),
    }


def stylometric_frame(texts: Iterable[str]) -> pd.DataFrame:
    """Apply `stylometrics` to many reviews at once."""
    return pd.DataFrame([stylometrics(t) for t in texts])
