"""Training helpers: autocast dtype selection for the available GPU and seeding."""

from __future__ import annotations

import random

import numpy as np
import torch

from tinyllm.config import Config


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


# --------------------------------------------------------------------------- optimizer


def build_optimizer(model: torch.nn.Module, cfg: Config) -> torch.optim.AdamW:
    t = cfg.train
    decay, no_decay = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    groups = [
        {"params": decay, "weight_decay": t.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=t.lr, betas=(t.beta1, t.beta2))
