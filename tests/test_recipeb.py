"""Recipe B helpers: SFT anchor masking/determinism and frozen-backbone optimizer."""

from __future__ import annotations

import json

import torch

from tinyllm.anchor import SFTAnchor, load_dev_baseline, validate_sft_file
from tinyllm.reward import RewardModel
from tinyllm.sft import make_example
from tinyllm.train import build_optimizer, seed_everything


class FakeTok:
    def encode(self, text: str) -> list[int]:
        out = [3 + (sum(ord(c) for c in w) % 90) for w in text.split() if w]
        return out or [3]

    def decode(self, ids) -> str:
        return " ".join(str(i) for i in ids)


def _write_pairs(tmp_path, n=4):
    p = tmp_path / "sft.jsonl"
    with open(p, "w", encoding="utf-8") as f:
        for i in range(n):
            f.write(
                json.dumps(
                    {
                        "question": f"Tell me a story about item {i}.",
                        "story": f"Once item {i} was small. It grew.",
                    }
                )
                + "\n"
            )
    return p


def test_sft_anchor_batch_uses_sft_mask_and_is_seeded(tmp_path):
    tok = FakeTok()
    path = _write_pairs(tmp_path)
    a = SFTAnchor(path, tok, block_size=64, batch_size=3, seed=7)
    b = SFTAnchor(path, tok, block_size=64, batch_size=3, seed=7)
    x1, l1 = a.next_batch(torch.device("cpu"))
    x2, l2 = b.next_batch(torch.device("cpu"))
    assert x1.shape == (3, 64) and l1.shape == (3, 64)
    assert torch.equal(x1, x2) and torch.equal(l1, l2)
    # every row has at least one scored token and a masked prompt
    for row in range(3):
        assert (l1[row] != -1).sum() > 0
        assert (l1[row][:10] == -1).any()  # prompt masked
    # deterministic across fresh objects with the same seed, different with another seed
    c = SFTAnchor(path, tok, block_size=64, batch_size=3, seed=8)
    x3, _ = c.next_batch(torch.device("cpu"))
    assert not torch.equal(x1, x3)


def test_sft_anchor_last_token_padding_mask(tmp_path):
    tok = FakeTok()
    path = _write_pairs(tmp_path, n=1)
    a = SFTAnchor(path, tok, block_size=64, batch_size=1, seed=0)
    x, labels = a.next_batch(torch.device("cpu"))
    ref_x, ref_l = make_example(tok, a.pairs[0]["question"], a.pairs[0]["story"], 64)
    assert torch.equal(x[0], torch.tensor(ref_x))
    assert torch.equal(labels[0], torch.tensor(ref_l))


def test_validate_sft_file_rejects_unknown_path():
    manifest = {
        "sft": {"variants": {"100k": {"dev": {"file": "data/processed/sft_dev_100k.jsonl"}}}}
    }
    assert validate_sft_file(manifest, "dev", "data/processed/sft_dev_100k.jsonl")
    try:
        validate_sft_file(manifest, "train", "data/processed/nope.jsonl")
    except SystemExit:
        pass
    else:
        raise AssertionError("expected SystemExit for unrecorded file")


def test_frozen_backbone_optimizer_only_updates_head(tiny_cfg):
    seed_everything(0)
    rm = RewardModel(tiny_cfg)
    for p in rm.llama.parameters():
        p.requires_grad_(False)
    opt = build_optimizer(rm, tiny_cfg)
    opt_ids = {id(p) for g in opt.param_groups for p in g["params"]}
    head_ids = {id(p) for p in rm.head.parameters()}
    assert opt_ids == head_ids
    before = [p.detach().clone() for p in rm.llama.parameters()]
    x = torch.randint(3, 100, (4, 16))
    labels = x.clone()
    labels[:, :6] = -1
    scores = rm.score(x, labels)
    loss = (scores[:2] - scores[2:4]).clamp(min=0).mean() + 0.1 * scores.mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    assert all(not p.grad for p in rm.llama.parameters())
    assert all(torch.equal(a, b) for a, b in zip(before, rm.llama.parameters()))
    assert any(p.grad is not None for p in rm.head.parameters())


def test_load_dev_baseline_reads_file(tmp_path):
    p = tmp_path / "dev_baseline.json"
    p.write_text(json.dumps({"s2_dev_sft_pair_loss": 1.0}), encoding="utf-8")
    assert load_dev_baseline(p)["s2_dev_sft_pair_loss"] == 1.0
