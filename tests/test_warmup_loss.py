from __future__ import annotations

import pytest
import torch

from tinyllm.config import Config
from tinyllm.model import Llama
from tinyllm.train import build_optimizer, train_steps


def _cfg(warmup_iters: int) -> Config:
    return Config.from_dict(
        {
            "name": "t",
            "model": {
                "d_model": 64,
                "n_layer": 2,
                "n_head": 8,
                "n_kv_heads": 4,
                "vocab_size": 128,
                "multiple_of": 4,
                "tie_embedding": True,
                "dropout": 0.0,
                "max_seq_len": 64,
            },
            "train": {
                "batch_size": 2,
                "block_size": 8,
                "iters": 5,
                "lr": 1e-3,
                "warmup_iters": warmup_iters,
                "grad_accum": 1,
                "eval_interval": 100,
                "log_interval": 1,
                "seed": 3,
            },
        }
    )


def test_warmup_rows_excluded_from_loss_numerator():
    cfg = _cfg(2)
    model = Llama(cfg)
    opt = build_optimizer(model, cfg)
    stats = train_steps(model, opt, cfg, 5, torch.device("cpu"), synthetic=True)
    assert stats["warmup_steps_excluded"] == 2
    assert stats["loss_excl_warmup"] is not None
    # excluding the first two rows must change the numerator
    assert stats["loss_mean"] != stats["loss_excl_warmup"]


def test_all_steps_warmup_returns_none():
    cfg = _cfg(5)
    model = Llama(cfg)
    opt = build_optimizer(model, cfg)
    stats = train_steps(model, opt, cfg, 3, torch.device("cpu"), synthetic=True)
    assert stats["warmup_steps_excluded"] == 3
    assert stats["loss_excl_warmup"] is None
    assert stats["loss_mean"] > 0


def test_no_warmup_keeps_all_rows():
    cfg = _cfg(0)
    model = Llama(cfg)
    opt = build_optimizer(model, cfg)
    stats = train_steps(model, opt, cfg, 4, torch.device("cpu"), synthetic=True)
    assert stats["warmup_steps_excluded"] == 0
    assert stats["loss_excl_warmup"] is not None
    assert stats["loss_mean"] == pytest.approx(stats["loss_excl_warmup"])
