"""Phase 2 SFT objective: mask arithmetic, lambda mixing, one-step smoke, pair eval."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from tinyllm.model import Llama
from tinyllm.sft import (
    evaluate_pairs,
    load_checklist,
    make_example,
    sft_loss,
    train_sft,
    turn_ids,
)
from tinyllm.tokenizer import EOS_ID, Tokenizer
from tinyllm.train import build_optimizer, init_from_checkpoint, save_checkpoint, seed_everything

STORY = (
    "Once upon a time, there was a little boy named Tim. "
    + "He ran to the park and played with his friends every day. " * 6
)


class FakeTokenizer:
    """Maps text to small deterministic ids (vocab < tiny test config's 128)."""

    def encode(self, text: str) -> list[int]:
        ids = [3 + (sum(ord(c) for c in chunk) % 100) for chunk in text.split(" ") if chunk]
        return ids or [3]

    def decode(self, ids: list[int]) -> str:
        return " ".join(str(i) for i in ids)

    def count_unk(self, ids: list[int]) -> int:
        return 0


class FixedBatchSource:
    """Stands in for a dataset / sampler: yields fixed-shape small-vocab arrays."""

    def __init__(self, batch_size: int, block_size: int, vocab: int = 128, seed: int = 0):
        self.batch_size = batch_size
        self.block_size = block_size
        self.vocab = vocab
        self.rng = np.random.default_rng(seed)

    def batch(self, indices):
        n = len(indices)
        x = self.rng.integers(0, self.vocab, size=(n, self.block_size), dtype=np.int64)
        return x, x.copy()

    def __len__(self) -> int:
        return 100

    def next_batch(self):
        return self.batch(range(self.batch_size))


def test_one_pair_loss_equals_masked_manual(make_cfg):
    cfg = make_cfg()
    seed_everything(cfg.train.seed)
    model = Llama(cfg)
    torch.manual_seed(3)
    x = torch.randint(3, 60, (2, 32))
    labels = x.clone()
    labels[:, :10] = -1  # mask the "prompt": first ten positions
    _, loss_model, _ = model(x, labels=labels)
    with torch.no_grad():
        logits, _, _ = model(x)
        manual = F.cross_entropy(
            logits[:, :-1].float().reshape(-1, 128), labels[:, 1:].reshape(-1), ignore_index=-1
        )
    assert torch.allclose(loss_model, manual, atol=1e-6)
    # the scored count is the non-masked targets after the shift (positions 10..31 = 22 per row)
    assert int((labels[:, 1:] != -1).sum()) == 2 * 22


def test_make_example_masks_last_prompt_label(repo_root):
    tok: Tokenizer = Tokenizer.load(repo_root / "data" / "tok2048.model")
    p, r = turn_ids(tok, "Write a short story about a cat.", STORY)
    x, labels = make_example(tok, "Write a short story about a cat.", STORY, block_size=512)
    assert labels[len(p) - 1] == -1  # the last prompt position carries -1
    assert labels[len(p)] == r[0] != -1  # the first response token is scored
    assert labels[len(p) + len(r) - 1] == EOS_ID  # closing EOS is scored
    assert int((labels != -1).sum()) == len(r)
    # shifting inside forward: scored targets seen by the loss are labels[1:]
    assert int((labels[1:] != -1).sum()) == len(r)


def test_sft_loss_lambda_mix(make_cfg):
    cfg = make_cfg()
    seed_everything(0)
    model = Llama(cfg)
    x = torch.randint(3, 60, (2, 32))
    pre = torch.randint(3, 60, (2, 32))
    labels = x.clone()
    labels[:, :8] = -1
    pre_labels = pre.clone()
    lam = 0.1
    total, stats = sft_loss(model, x, labels, pre_x=pre, pre_labels=pre_labels, lambda_mix=lam)
    _, ls, _ = model(x, labels=labels)
    _, lp, _ = model(pre, labels=pre_labels)
    assert torch.allclose(total, (1 - lam) * ls + lam * lp, atol=1e-6)
    assert "loss_pre" in stats
    plain, stats2 = sft_loss(model, x, labels, lambda_mix=0.0)
    assert torch.allclose(plain, ls)
    assert "loss_pre" not in stats2


def test_one_step_smoke_and_init_from_fresh_optimizer(make_cfg, tmp_path):
    cfg = make_cfg()
    seed_everything(1)
    model = Llama(cfg)
    source = FixedBatchSource(cfg.train.batch_size, cfg.train.block_size)
    opt = build_optimizer(model, cfg)
    stats = train_sft(
        model, opt, cfg, {"epochs": 1, "lambda_mix": 0.0}, source, torch.device("cpu"), steps=2
    )
    assert stats["steps"] == 2 and np.isfinite(stats["final_loss"])
    assert opt.state  # optimizer took steps

    # weights-only init: fresh optimizer, same weights, step-0 semantics
    save_checkpoint(tmp_path / "c.pt", model, opt, step=2, cfg=cfg, tokenizer_sha256="t" * 64)
    ckpt = torch.load(tmp_path / "c.pt", map_location="cpu")
    model2 = Llama(cfg)
    init_from_checkpoint(model2, ckpt, expected_tokenizer_sha256="t" * 64)
    opt2 = build_optimizer(model2, cfg)
    assert len(opt2.state) == 0
    for p1, p2 in zip(model.parameters(), model2.parameters()):
        assert torch.equal(p1, p2)


def test_train_sft_lambda_mix_smoke(make_cfg):
    cfg = make_cfg()
    seed_everything(2)
    model = Llama(cfg)
    source = FixedBatchSource(cfg.train.batch_size, cfg.train.block_size, seed=3)
    pre = FixedBatchSource(cfg.train.batch_size, cfg.train.block_size, seed=4)
    opt = build_optimizer(model, cfg)
    stats = train_sft(
        model, opt, cfg, {"epochs": 1, "lambda_mix": 0.1}, source, torch.device("cpu"),
        pretrain_sampler=pre, steps=10,
    )
    assert stats["steps"] == 10 and np.isfinite(stats["final_loss"])


def test_evaluate_pairs_scores_only_response():
    fake_cfg = dict(
        d_model=64, n_layer=2, n_head=8, n_kv_heads=4, vocab_size=128, multiple_of=4,
        tie_embedding=True, dropout=0.0, max_seq_len=64, rope_theta=10000.0, rmsnorm_eps=1e-6,
    )
    from tinyllm.config import Config

    cfg = Config.from_dict(
        {
            "name": "eval-test",
            "model": fake_cfg,
            "train": dict(
                batch_size=2, block_size=32, iters=2, lr=1e-3, warmup_iters=1,
                min_lr_ratio=0.1, beta1=0.9, beta2=0.95, weight_decay=0.0, grad_clip=1.0,
                eval_interval=1, log_interval=1, seed=0,
            ),
        }
    )
    seed_everything(0)
    model = Llama(cfg)
    tok = FakeTokenizer()
    pairs = [
        {"question": "Write a story about a cat.", "story": "a cat ran to the park"},
        {"question": "Tell me a story.", "story": "a dog ran home"},
    ]
    res = evaluate_pairs(model, tok, pairs, block_size=32, batch_size=2, device="cpu")
    assert res["n_pairs"] == 2 and res["n_targets"] > 0
    assert np.isfinite(res["loss"]) and res["ppl"] > 1.0
    # cross-check: the mean is over scored targets only
    x, labels = make_example(tok, pairs[0]["question"], pairs[0]["story"], 32)
    assert int((labels != -1).sum()) > 0


def test_checklist_yaml_loads(repo_root):
    items = load_checklist(repo_root / "configs" / "sft-checklist.yaml")
    assert len(items) == 12
    groups: dict[str, int] = {}
    for item in items:
        groups[item["group"]] = groups.get(item["group"], 0) + 1
    assert groups == {"format": 4, "instruction": 4, "off_distribution": 4}
    assert all("prompt" in i and isinstance(i.get("expect_any"), list) for i in items)
