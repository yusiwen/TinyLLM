"""Training helper: optimizer, autocast policy, synthetic batches and a minimal train loop."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch

from tinyllm.config import Config
from tinyllm.lr import lr_at
from tinyllm.model import Llama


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


# --------------------------------------------------------------------------- training


def synthetic_batch(
    batch_size: int,
    block_size: int,
    vocab_size: int,
    seed: int,
    step: int,
    device: torch.device,
) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed * 100_003 + step * 7 + 1)
    idx = torch.randint(0, vocab_size, (batch_size, block_size), generator=gen)
    return idx.to(device)


def train_steps(
    model: Llama,
    optimizer: torch.optim.Optimizer,
    cfg: Config,
    steps: int,
    device: torch.device,
    *,
    log_path: str | Path | None = None,
) -> dict:
    """Run `steps` optimisation steps on synthetic tokens; logs one JSON line per interval."""
    t = cfg.train
    dtype, use_scaler = autocast_policy(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None
    model.train()
    optimizer.zero_grad(set_to_none=True)

    loss_val = float("nan")
    first_loss = None
    grad_norm = 0.0
    log_f = open(log_path, "a", encoding="utf-8") if log_path else None
    try:
        for step in range(steps):
            lr = lr_at(step, t.lr, t.warmup_iters, t.iters, t.min_lr_ratio)
            for group in optimizer.param_groups:
                group["lr"] = lr
            idx = synthetic_batch(
                t.batch_size, t.block_size, cfg.model.vocab_size, t.seed, step, device
            )
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None):
                _, loss, _ = model(idx, labels=idx)
            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip))
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip))
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            loss_val = float(loss.detach())
            if first_loss is None:
                first_loss = loss_val
            if log_f is not None and (
                step == 0 or (step + 1) % t.log_interval == 0 or step == steps - 1
            ):
                log_f.write(
                    json.dumps(
                        {
                            "step": step,
                            "tokens": (step + 1) * t.batch_size * t.block_size,
                            "lr": lr,
                            "loss": loss_val,
                            "grad_norm": grad_norm,
                        }
                    )
                    + "\n"
                )
                log_f.flush()
    finally:
        if log_f is not None:
            log_f.close()
    return {
        "first_loss": first_loss,
        "final_loss": loss_val,
        "grad_norm": grad_norm,
        "tokens": steps * t.batch_size * t.block_size,
    }
