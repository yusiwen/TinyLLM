from __future__ import annotations

import numpy as np
import torch

from tinyllm.model import Llama
from tinyllm.sample import (
    SAMPLE_PROMPTS,
    generate_samples,
    longest_train_match,
    memorization_probe,
    write_samples_md,
)


class DummyTokenizer:
    """Character-id tokenizer with invertible decode for sampling tests."""

    def encode(self, text: str) -> list[int]:
        return [min(120, 3 + (ord(c) % 120)) for c in text]

    def encode_story(self, text: str) -> list[int]:
        return [1, *self.encode(text), 2]

    def decode(self, ids: list[int]) -> str:
        return " ".join(str(int(i)) for i in ids)


def test_generate_samples_deterministic_and_prefix(make_cfg):
    cfg = make_cfg(
        model={"d_model": 64, "n_layer": 2, "n_head": 4, "n_kv_heads": 2,
               "vocab_size": 128, "max_seq_len": 96},
        train={"block_size": 16},
    )
    torch.manual_seed(0)
    model = Llama(cfg).eval()
    tok = DummyTokenizer()
    prompts = SAMPLE_PROMPTS[:2]
    a = generate_samples(model, tok, prompts=prompts, max_new_tokens=10, seed=7)
    b = generate_samples(model, tok, prompts=prompts, max_new_tokens=10, seed=7)
    assert a == b
    assert len(a) == 2
    for row in a:
        assert set(row["outputs"]) == {"greedy", "sample_T1.0_topp0.9"}
        for text in row["outputs"].values():
            ids = [int(x) for x in text.split()]
            assert len(ids) > 10  # prompt tokens + generated tokens
            # prompt ids (after BOS) are kept verbatim as the prefix
            prompt_ids = tok.encode(row["prompt"])
            assert ids[1 : 1 + len(prompt_ids)] == prompt_ids
    # a different seed changes sampling (greedy stays deterministic)
    c = generate_samples(model, tok, prompts=prompts, max_new_tokens=10, seed=99)
    assert a[0]["outputs"]["greedy"] == c[0]["outputs"]["greedy"]


def test_write_samples_md(tmp_path):
    rows = [
        {
            "prompt": "Once upon a time",
            "outputs": {"greedy": "1 2 3", "sample_T1.0_topp0.9": "4 5"},
        }
    ]
    p = tmp_path / "samples.md"
    write_samples_md(p, {"device": "cpu"}, rows)
    t = p.read_text()
    assert "# Samples" in t and "```text" in t and "Once upon a time" in t


def test_longest_train_match_finds_exact_run():
    # train contains the ascending run 10..39 embedded between unrelated tokens
    train = np.asarray([50, 51] + list(range(10, 40)) + [60, 61], dtype=np.uint16)
    sample = [99, *range(10, 40), 98]
    assert longest_train_match(sample, train, n=8) == 30
    # a sample with no 8-gram in train
    assert longest_train_match(list(range(70, 90)), train, n=8) == 0
    # shorter than n
    assert longest_train_match([10, 11, 12], train, n=8) == 0
    # special ids (BOS/EOS = 1/2) are ignored, not matched trivially
    sample_with_specials = [1, 2, *range(10, 40), 2]
    assert longest_train_match(sample_with_specials, train, n=8) == 30


def test_memorization_probe_summary():
    train = np.asarray(list(range(20, 120)), dtype=np.uint16)
    seqs = [
        [1] + list(range(30, 50)) + [2],  # 20-token match
        list(range(1, 10)),  # nothing (specials only, dropped)
        [200, 201, 202],  # out of train vocabulary -> no match
    ]
    res = memorization_probe(seqs, train, n=8)
    assert res["samples"] == 3
    assert res["per_sample"][0] == 20
    assert res["per_sample"][1] == 0
    assert res["per_sample"][2] == 0
    assert res["matches_ge_n"] == 1
    assert res["max_match"] == 20
