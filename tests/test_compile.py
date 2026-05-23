from __future__ import annotations

import torch

from tinyllm.model import Llama
from tinyllm.train import wrap_model_for_compile


def _tiny_model():
    from tinyllm.config import Config

    cfg = Config.from_dict(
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
            "train": {"batch_size": 1, "block_size": 16, "iters": 1, "lr": 1e-3, "warmup_iters": 0},
        }
    )
    return Llama(cfg)


def test_compile_disabled_is_eager_identity():
    model = _tiny_model()
    assert wrap_model_for_compile(model, False) is model


def test_compile_enabled_calls_torch_compile(monkeypatch):
    model = _tiny_model()
    seen = {}

    def fake_compile(m):
        seen["model"] = m
        return ("compiled", m)

    monkeypatch.setattr(torch, "compile", fake_compile)
    out = wrap_model_for_compile(model, True)
    assert seen["model"] is model
    assert out == ("compiled", model)
