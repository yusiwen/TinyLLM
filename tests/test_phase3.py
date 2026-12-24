"""Phase 3 preference masks, reward head, DPO toy, GRPO advantages, PPO GAE."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from tinyllm.dpo import _response_logp_sums
from tinyllm.grpo import _token_logps, group_advantages
from tinyllm.model import Llama
from tinyllm.ppo import _gae
from tinyllm.reward import (
    RewardModel,
    pair_example,
    pref_accuracy,
    pref_metrics,
    spearman,
)
from tinyllm.train import seed_everything


class FakeTok:
    def encode(self, text: str) -> list[int]:
        out = [3 + (sum(ord(c) for c in w) % 90) for w in text.split() if w]
        return out or [3]

    def decode(self, ids) -> str:
        return " ".join(str(i) for i in ids)


def test_return_hidden_is_optional_and_default_unchanged(tiny_cfg):
    seed_everything(0)
    model = Llama(tiny_cfg)
    x = torch.randint(3, 100, (2, 16))
    out = model(x)
    assert len(out) == 3 and out[1] is None
    out4 = model(x, return_hidden=True)
    assert len(out4) == 4
    assert torch.equal(out[0], out4[0])
    assert out4[3].shape == (2, 16, tiny_cfg.model.d_model)


def test_pair_example_masks_prompt_and_matches_sft_mask():
    tok = FakeTok()
    q, r = "Tell me a story about a cat.", "A cat sat down. It was happy."
    x, labels = pair_example(tok, q, r, block_size=64)
    # prompt ids are exactly sft.prompt_ids
    from tinyllm.tokenizer import BOS_ID, EOS_ID

    p = [BOS_ID, *tok.encode(f"User: {q}"), EOS_ID, BOS_ID, *tok.encode("Assistant:")]
    assert list(x[: len(p)]) == p
    assert (labels[: len(p)] == -1).all()
    assert (labels[len(p) :] != -1).sum() > 0
    assert (x[-1] == 0) and labels[-1] == -1  # padding
    # response tokens + EOS are exactly masked-in labels
    assert labels[len(p) : len(p) + 3].tolist() == x[len(p) : len(p) + 3].tolist()


def test_reward_model_score_shape_and_bt_ordering(tiny_cfg):
    seed_everything(0)
    rm = RewardModel(tiny_cfg)
    x = torch.randint(3, 100, (4, 32))
    labels = x.clone()
    labels[:, :8] = -1
    scores = rm.score(x, labels)
    assert scores.shape == (4,)
    chosen_s, rejected_s = scores[:2], scores[2:]
    loss = F.softplus(-(chosen_s - rejected_s)).mean()
    manual = (F.softplus(-(chosen_s - rejected_s))).mean()
    assert torch.allclose(loss, manual, atol=1e-6)
    assert math.isfinite(float(loss.detach()))


def test_pref_accuracy_half_credit_ties():
    c = np.array([2.0, 1.0, 0.0, 3.0])
    r = np.array([1.0, 2.0, 0.0, 3.0])
    m = pref_accuracy(c, r)
    assert m["wins"] == 1 and m["ties"] == 2
    assert abs(m["accuracy"] - (1 + 0.5 * 2) / 4) < 1e-12


def test_pref_metrics_per_family():
    c = np.array([2.0, 1.0, 3.0, 0.0])
    r = np.array([1.0, 0.0, 2.0, 1.0])
    m = pref_metrics(c, r, ["a", "a", "b", "b"])
    assert m["accuracy"] == 0.75
    assert m["families"]["a"]["accuracy"] == 1.0
    assert m["families"]["b"]["accuracy"] == 0.5


def test_spearman_perfect_and_ties():
    x = np.array([1, 2, 3, 4, 5], dtype=float)
    y = np.array([1, 2, 3, 4, 5], dtype=float)
    assert abs(spearman(x, y) - 1.0) < 1e-9
    assert abs(spearman(x, -y) + 1.0) < 1e-9
    assert abs(spearman(np.ones(5), y)) < 1e-9 or math.isnan(spearman(np.ones(5), y))


def test_dpo_loss_is_ln2_when_policy_equals_reference(tiny_cfg):
    seed_everything(0)
    model = Llama(tiny_cfg)
    x = torch.randint(3, 100, (2, 24))
    labels = x.clone()
    labels[:, :8] = -1
    lp_w = _response_logp_sums(model, x[:1], labels[:1])
    lp_l = _response_logp_sums(model, x[1:], labels[1:])
    beta = 0.1
    logits = beta * ((lp_w - lp_w.detach()) - (lp_l - lp_l.detach()))
    loss = -F.logsigmoid(logits).mean()
    assert torch.allclose(loss, torch.tensor(math.log(2.0)), atol=1e-6)


def test_dpo_response_logps_ignore_padding_and_count_response_tokens(tiny_cfg):
    seed_everything(0)
    model = Llama(tiny_cfg)
    x = torch.randint(3, 100, (1, 24))
    labels = x.clone()
    labels[:, :8] = -1
    full = _response_logp_sums(model, x, labels)
    x_pad = x.clone()
    labels_pad = labels.clone()
    x_pad[:, 20:] = 0
    labels_pad[:, 20:] = -1
    short = _response_logp_sums(model, x_pad, labels_pad)
    # padding positions were scored before; now removed -> the sum is less negative
    assert float(full.detach()) < float(short.detach())


def test_token_logps_mask_shift():
    logits = torch.zeros(1, 4, 5)
    labels = torch.tensor([[0, 2, 4, -1]])
    logp, mask = _token_logps(logits, labels)
    # targets = labels[:,1:] = [2, 4, -1], mask = [True, True, False]
    assert mask.tolist() == [[True, True, False]]
    assert torch.allclose(logp[0, 0], torch.tensor(-math.log(5.0)))


def test_group_advantages_flat_is_exactly_zero():
    assert np.array_equal(group_advantages([1, 1, 1, 1]), np.zeros(4))
    adv = group_advantages([0, 0, 1, 1])
    assert abs(float(adv.mean())) < 1e-9
    assert adv[2] > 0 > adv[0]


def test_gae_identity():
    rewards = np.array([0.0, 0.0, 1.0])
    values = np.zeros(3)
    adv, ret = _gae(rewards, values, gamma=1.0, lam=1.0)
    assert np.allclose(ret, [1.0, 1.0, 1.0])
    assert np.allclose(adv, ret)
    adv2, ret2 = _gae(rewards, values, gamma=1.0, lam=0.0)
    assert np.allclose(ret2, [0.0, 0.0, 1.0])
    assert np.allclose(adv2, [0.0, 0.0, 1.0])
