"""Recipe L PPO stabilization helpers (PLAN §15.25)."""

from __future__ import annotations

import torch

from tinyllm.ppo import _normalize_advantages


def test_normalize_advantages_masks_and_scales():
    adv = torch.tensor([[1.0, 2.0, 100.0], [3.0, 4.0, -99.0]])
    mask = torch.tensor([[True, True, False], [True, False, False]])
    out = _normalize_advantages(adv, mask)
    active = out[mask]
    assert abs(float(active.mean())) < 1e-6
    assert abs(float(active.std(unbiased=False)) - 1.0) < 1e-5
    assert float(out[0, 2]) == 0.0 and float(out[1, 2]) == 0.0
    assert float(out[1, 1]) == 0.0


def test_normalize_advantages_empty_mask_is_identity():
    adv = torch.zeros((2, 3))
    out = _normalize_advantages(adv, torch.zeros((2, 3), dtype=torch.bool))
    assert torch.equal(out, adv)
