from __future__ import annotations

import torch

from tinyllm.model import Llama
from tinyllm.train import build_optimizer, seed_everything


def test_single_batch_overfit(make_cfg):
    """T7: 100 steps on 2 fixed batches on CPU -> loss < 0.05 (the bug-catcher)."""
    cfg = make_cfg(
        model={
            "d_model": 64,
            "n_layer": 2,
            "n_head": 8,
            "n_kv_heads": 4,
            "vocab_size": 128,
            "max_seq_len": 128,
            "dropout": 0.0,
        },
        train={
            "batch_size": 2,
            "block_size": 128,
            "iters": 100,
            "lr": 3e-3,
            "warmup_iters": 5,
            "beta1": 0.9,
            "beta2": 0.99,
            "weight_decay": 0.0,
            "grad_clip": 1.0,
            "seed": 0,
        },
    )
    seed_everything(0)
    model = Llama(cfg)
    opt = build_optimizer(model, cfg)
    torch.manual_seed(0)
    batches = [
        torch.randint(0, cfg.model.vocab_size, (2, 128)),
        torch.randint(0, cfg.model.vocab_size, (2, 128)),
    ]
    model.train()
    losses = []
    for step in range(100):
        idx = batches[step % 2]
        opt.zero_grad(set_to_none=True)
        _, loss, _ = model(idx, labels=idx)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()))
    assert losses[0] > 1.0
    assert losses[-1] < 0.05, f"overfit failed: final loss {losses[-1]:.4f}"
