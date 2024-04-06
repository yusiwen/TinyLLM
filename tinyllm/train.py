"""Training helpers: autocast dtype selection for the available GPU and seeding."""

from __future__ import annotations

import random

import numpy as np
import torch


def autocast_for_capability(major: int, minor: int) -> tuple[str | None, bool]:
    """Autocast dtype name and GradScaler flag for a CUDA compute capability.

    sm_80+ (Ampere, Hopper, Blackwell / GB10) -> bf16, no scaler;
    sm_75 and older (Turing 2080 Ti) -> fp16 + GradScaler (no bf16 support).
    """
    if major >= 8:
        return "bfloat16", False
    return "float16", True


def autocast_policy(device: torch.device) -> tuple[torch.dtype | None, bool]:
    if device.type != "cuda":
        return None, False
    name, use_scaler = autocast_for_capability(*torch.cuda.get_device_capability(device))
    return getattr(torch, name), use_scaler


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
