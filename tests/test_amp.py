from __future__ import annotations

import torch

from tinyllm.train import autocast_for_capability, autocast_policy


def test_autocast_policy_by_capability():
    # 2080 Ti (sm_75) has no native bf16 -> fp16 + GradScaler
    assert autocast_for_capability(7, 5) == ("float16", True)
    assert autocast_for_capability(7, 0) == ("float16", True)
    # Ampere (A2000 sm_86) and GB10 (sm_121) -> bf16, no scaler
    assert autocast_for_capability(8, 6) == ("bfloat16", False)
    assert autocast_for_capability(8, 0) == ("bfloat16", False)
    assert autocast_for_capability(12, 1) == ("bfloat16", False)


def test_autocast_policy_cpu():
    dtype, scaler = autocast_policy(torch.device("cpu"))
    assert dtype is None and scaler is False
