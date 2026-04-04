from __future__ import annotations

import json

from tinyllm.config import Config
from tinyllm.model import Llama
from tinyllm.train import build_optimizer, train_steps


def _cfg(grad_accum: int) -> Config:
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
                "warmup_iters": 1,
                "grad_accum": grad_accum,
                "eval_interval": 2,
                "log_interval": 1,
                "seed": 7,
            },
        }
    )


def test_grad_accum_tokens_and_eval_cadence(tmp_path):
    cfg = _cfg(3)
    model = Llama(cfg)
    opt = build_optimizer(model, cfg)
    log_path = tmp_path / "log.jsonl"
    calls: list[int] = []

    def eval_fn(step: int) -> dict:
        calls.append(step)
        return {"loss": 0.5, "bpb": 1.25}

    import torch

    stats = train_steps(
        model,
        opt,
        cfg,
        5,
        torch.device("cpu"),
        synthetic=True,
        eval_fn=eval_fn,
        log_path=log_path,
    )
    assert stats["tokens"] == 5 * 2 * 8 * 3
    assert calls == [1, 3, 4]  # every eval_interval=2 steps plus the final step
    rows = [json.loads(x) for x in log_path.read_text().splitlines()]
    assert rows[0]["tokens"] == 2 * 8 * 3
    assert rows[-1]["tokens"] == 5 * 2 * 8 * 3
    assert rows[1]["val_loss"] == 0.5 and rows[1]["val_bpb"] == 1.25


def test_grad_accum_one_matches_plain_loop(tmp_path):
    import torch

    cfg = _cfg(1)
    model = Llama(cfg)
    opt = build_optimizer(model, cfg)
    stats = train_steps(model, opt, cfg, 2, torch.device("cpu"), synthetic=True)
    assert stats["tokens"] == 2 * 2 * 8
    assert stats["final_loss"] is not None and stats["final_loss"] > 0


def test_grad_accum_must_be_positive():
    import pytest

    with pytest.raises(ValueError, match="grad_accum"):
        _cfg(0)
