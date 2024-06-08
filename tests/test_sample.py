from __future__ import annotations

import torch

from tinyllm.model import Llama, sample_token
from tinyllm.sample import SAMPLE_PROMPTS, generate_samples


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
            assert len(ids) > 10
            prompt_ids = tok.encode(row["prompt"])
            assert ids[1 : 1 + len(prompt_ids)] == prompt_ids
    c = generate_samples(model, tok, prompts=prompts, max_new_tokens=10, seed=99)
    assert a[0]["outputs"]["greedy"] == c[0]["outputs"]["greedy"]


def test_sample_token_greedy_topk_topp():
    torch.manual_seed(0)
    logits = torch.randn(3, 40)
    greedy = sample_token(logits, temperature=0.0)
    assert torch.equal(greedy, logits.argmax(dim=-1, keepdim=True))
    assert torch.equal(sample_token(logits, temperature=1.0, top_k=1), greedy)
    assert torch.equal(sample_token(logits, temperature=1.0, top_p=1e-9), greedy)
    g1 = torch.Generator().manual_seed(11)
    g2 = torch.Generator().manual_seed(11)
    a = sample_token(logits, temperature=1.0, top_k=5, top_p=0.9, generator=g1)
    b = sample_token(logits, temperature=1.0, top_k=5, top_p=0.9, generator=g2)
    assert torch.equal(a, b) and int(a.max()) < 40
