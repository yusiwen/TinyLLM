"""Deterministic programmatic verifier for Phase 3 constraint tasks (PLAN 15.3).

These checks measure constraint satisfaction, not truth. Every required check must
pass for reward 1.0; the per-check breakdown is always returned for diagnostics.
"""

from __future__ import annotations

import re

_WORD_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_SPLIT = re.compile(r"[.!?]+")


def _norm_words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def contains_phrase(text: str, phrase: str) -> bool:
    """Case-insensitive, punctuation-insensitive contiguous phrase match."""
    want = _norm_words(phrase)
    if not want:
        return False
    got = _norm_words(text)
    n = len(want)
    return any(got[i : i + n] == want for i in range(len(got) - n + 1))


def count_word(text: str, word: str) -> int:
    w = word.lower().strip()
    if not w:
        return 0
    return sum(1 for tok in _norm_words(text) if tok == w)


def sentence_count(text: str) -> int:
    return len([part for part in _SENTENCE_SPLIT.split(text) if part.strip()])


def distinct_ngram_ratio(text: str, n: int = 4) -> float:
    words = _norm_words(text)
    if len(words) < n:
        return 1.0
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return len(set(grams)) / len(grams)


def verify(response_text: str, checks: dict, tok=None) -> tuple[float, dict]:
    """Score one decoded response against `checks`.

    Required checks (always, for every family):
      nonempty, ends_punctuation, no_role_header, min_response_tokens (>= 32),
      no_repetition (distinct 4-gram ratio >= 0.80)
    Family checks (when the key is present and non-null in `checks`):
      subject / subject2 (case-folded phrase occurs),
      word (occurs 1-2 times; the cap blocks word-spam),
      sentences (sentence count == target)
    """
    text = (response_text or "").strip()
    breakdown: dict[str, bool] = {
        "nonempty": bool(text),
        "ends_punctuation": bool(text) and text[-1] in ".!?",
        "no_role_header": ("User:" not in text and "Assistant:" not in text),
    }
    n_tokens = len(tok.encode(text)) if tok is not None else len(text.split())
    breakdown["min_response_tokens"] = bool(text) and n_tokens >= 32
    breakdown["no_repetition"] = distinct_ngram_ratio(text, 4) >= 0.80
    if checks.get("subject"):
        breakdown["subject"] = contains_phrase(text, str(checks["subject"]))
    if checks.get("subject2"):
        breakdown["subject2"] = contains_phrase(text, str(checks["subject2"]))
    if checks.get("word"):
        c = count_word(text, str(checks["word"]))
        breakdown["target_word"] = 1 <= c <= 2
    if checks.get("sentences"):
        breakdown["sentence_count"] = sentence_count(text) == int(checks["sentences"])
    passed = all(breakdown.values())
    return (1.0 if passed else 0.0), breakdown
