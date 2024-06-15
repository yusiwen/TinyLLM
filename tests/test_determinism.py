from __future__ import annotations

import torch

from tinyllm.model import Llama
from tinyllm.train import build_optimizer, seed_everything, train_steps


def _run(cfg):
    seed_everything(cfg.train.seed)
    model = Llama(cfg)
    opt = build_optimizer(model, cfg)
    return train_steps(model, opt, cfg, steps=20, device=torch.device("cpu"), synthetic=True)


def test_determinism_smoke(make_cfg):
    """20-step CPU smoke with seed 0, run twice: same final loss to 1e-6, finite, decreased."""
    cfg = make_cfg(
        model={
            "d_model": 64,
            "n_layer": 2,
            "n_head": 8,
            "n_kv_heads": 4,
            "vocab_size": 128,
            "max_seq_len": 64,
        },
        train={
            "batch_size": 4,
            "block_size": 64,
            "iters": 20,
            "lr": 1e-3,
            "warmup_iters": 2,
            "seed": 0,
        },
    )
    r1 = _run(cfg)
    r2 = _run(cfg)
    assert abs(r1["final_loss"] - r2["final_loss"]) < 1e-6
    assert torch.isfinite(torch.tensor(r1["final_loss"]))
    assert r1["final_loss"] < r1["first_loss"]
    assert r1["tokens"] == 20 * 4 * 64
