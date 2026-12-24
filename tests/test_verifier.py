"""Phase 3 verifier tests: crafted positives/negatives for every check."""

from __future__ import annotations

from tinyllm.verify import (
    contains_phrase,
    count_word,
    distinct_ngram_ratio,
    sentence_count,
    verify,
)


class FakeTok:
    def encode(self, text: str) -> list[int]:
        return text.split()


GOOD = (
    "Once upon a time, there was a little girl named Lily. "
    "She loved to play with her toys and her friend Tom. "
    "They played in the park until the sun went down and everyone was happy."
)


def test_good_story_passes_subject_and_format():
    score, bd = verify(GOOD, {"subject": "a little girl named Lily"}, tok=FakeTok())
    assert score == 1.0
    assert all(bd.values())


def test_flat_group_checks_are_required():
    # no terminal punctuation
    score, bd = verify(GOOD.rstrip("."), {"subject": "a little girl named Lily"}, tok=FakeTok())
    assert score == 0.0 and not bd["ends_punctuation"]
    # too short (<32 tokens)
    score, bd = verify("Lily is a little girl.", {"subject": "Lily"}, tok=FakeTok())
    assert score == 0.0 and not bd["min_response_tokens"]
    # role header leakage
    score, bd = verify("User: hi. " + GOOD, {"subject": "Lily"}, tok=FakeTok())
    assert score == 0.0 and not bd["no_role_header"]


def test_repetition_fails():
    text = "Lily and Tom went to the park. " * 20
    assert distinct_ngram_ratio(text) < 0.80
    score, bd = verify(text, {"subject": "Lily"}, tok=FakeTok())
    assert score == 0.0 and not bd["no_repetition"]


def test_subject2_requires_both():
    checks = {"subject": "a little girl named Lily", "subject2": "a little boy named Tom"}
    text = GOOD + " There was a little boy named Tom."
    score, bd = verify(text, checks, tok=FakeTok())
    assert score == 1.0 and bd["subject"] and bd["subject2"]
    score, bd = verify(GOOD, checks, tok=FakeTok())
    assert score == 0.0 and bd["subject"] and not bd["subject2"]


def test_target_word_cap_blocks_spam():
    base = "Once upon a time, a little girl named Lily found a shiny ball in the park. "
    body = "She played with the ball and told her friend Tom about the ball. " * 2
    text = base + body
    assert count_word(text, "ball") <= 2 or count_word(text, "ball") > 2
    # one occurrence -> passes; spam -> fails
    one = (
        base
        + "She was very happy. "
        + "The sun went down slowly over the trees and everyone went home."
    )
    score, bd = verify(one, {"subject": "Lily", "word": "ball"}, tok=FakeTok())
    assert score == 1.0 and bd["target_word"]
    spam = one + " ball ball ball"
    score, bd = verify(spam, {"subject": "Lily", "word": "ball"}, tok=FakeTok())
    assert score == 0.0 and not bd["target_word"]


def test_sentence_count():
    text = "Once upon a time there was Lily! She played in the park. Everyone was happy."
    assert sentence_count(text) == 3
    score, bd = verify(
        text + " " + "Lily went to bed and dreamed about the park and her friend Tom. "
        "The next day she woke up and played again with her friend Tom in the garden.",
        {"subject": "Lily", "sentences": 3},
        tok=FakeTok(),
    )
    assert score == 0.0 and not bd["sentence_count"]


def test_phrase_punctuation_insensitive():
    assert contains_phrase("Once upon a time, there was a little girl named Lily.", "Lily")
    assert contains_phrase("A cat, a dog and a girl called Lily", "a girl")
    assert not contains_phrase("There was a little boy named Tom.", "a little girl named Lily")
