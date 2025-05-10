from __future__ import annotations

import random
from pathlib import Path

import pytest

from tinyllm.tokenizer import BOS_ID, EOS_ID, Tokenizer

LETTERS = "abcdefghijklmnopqrstuvwxyz"


def _story(rng: random.Random, n_words: int = 14) -> str:
    return " ".join(
        "".join(rng.choice(LETTERS) for _ in range(rng.randint(2, 7)))
        for _ in range(n_words)
    )


def _write_corpus(path: Path, n_stories: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    stories = [_story(rng) for _ in range(n_stories)]
    path.write_text("\n".join(stories) + "\n", encoding="utf-8")
    return stories


def test_train_encode_decode_roundtrip_bytes(tmp_path):
    corpus = tmp_path / "corpus.txt"
    stories = _write_corpus(corpus, 3000, seed=0)
    tok = Tokenizer.train(corpus, tmp_path / "tok", vocab_size=300)
    assert len(tok) == 300
    story = tok.encode_story("the cat")
    assert story[0] == BOS_ID and story[-1] == EOS_ID
    text = stories[0]
    ids = tok.encode(text)
    assert tok.count_unk(ids) == 0
    assert tok.decode(ids) == text


def test_1000_story_roundtrip_byte_equal_unk_zero(tmp_path):
    corpus = tmp_path / "corpus.txt"
    _write_corpus(corpus, 3000, seed=1)
    tok = Tokenizer.train(corpus, tmp_path / "tok", vocab_size=300)
    rng = random.Random(1234)
    for _ in range(1000):
        text = _story(rng)
        ids = tok.encode(text)
        assert tok.count_unk(ids) == 0
        assert tok.decode(ids) == text


def test_5k_val_stories_roundtrip_unk_zero():
    """Real Era A val shard: first 5,000 TinyStories-valid stories, tok512 byte-equal, unk = 0."""
    root = Path(__file__).resolve().parents[1]
    val = root / "data" / "processed" / "val.txt"
    model = root / "data" / "tok512.model"
    if not val.exists() or not model.exists():
        pytest.skip("Era A processed val / tok512.model not present")
    tok = Tokenizer.load(model)
    lines = val.read_text(encoding="utf-8").splitlines()[:5000]
    assert len(lines) == 5000
    for text in lines:
        ids = tok.encode(text)
        assert tok.count_unk(ids) == 0
        assert tok.decode(ids) == text
