"""Learning-rate schedule: linear warmup then cosine decay to a floor."""

from __future__ import annotations

import math


def lr_at(
    step: int, base_lr: float, warmup_iters: int, total_iters: int, min_lr_ratio: float = 0.1
) -> float:
    """Learning rate for 0-indexed `step` (before the optimizer step).

    - steps 0 .. warmup_iters-1: linear warmup from base_lr/warmup_iters to base_lr
    - steps warmup_iters .. total_iters: cosine decay from base_lr to base_lr * min_lr_ratio
    """
    if total_iters <= 0:
        raise ValueError("total_iters must be positive")
    if warmup_iters > 0 and step < warmup_iters:
        return base_lr * (step + 1) / warmup_iters
    decay_steps = max(1, total_iters - warmup_iters)
    progress = min(1.0, max(0.0, (step - warmup_iters) / decay_steps))
    min_lr = base_lr * min_lr_ratio
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
