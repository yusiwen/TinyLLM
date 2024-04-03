from __future__ import annotations

from pathlib import Path

import torch

from tinyllm.config import Config, count_parameters_formula, load_config
from tinyllm.model import Llama, SwiGLU

ROOT = Path(__file__).resolve().parents[1]


def test_swiglu_hidden_dim_and_shape():
    cfg = load_config(ROOT / "configs" / "a260k.yaml")
    assert cfg.model.hidden_dim == 172
    mlp = SwiGLU(cfg.model)
    x = torch.randn(2, 5, cfg.model.d_model)
    y = mlp(x)
    assert y.shape == x.shape and torch.isfinite(y).all()


def test_llama_forward_backward_smoke():
    torch.manual_seed(0)
    cfg = load_config(ROOT / "configs" / "a260k.yaml")
    model = Llama(cfg)
    idx = torch.randint(0, cfg.model.vocab_size, (2, 16))
    logits, loss, _ = model(idx, labels=idx)
    assert logits.shape == (2, 16, cfg.model.vocab_size)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    assert model.tok_emb.weight.grad is not None


def test_param_count_a260k_tied_and_untied():
    cfg = load_config(ROOT / "configs" / "a260k.yaml")
    assert count_parameters_formula(cfg) == 260_032
    assert sum(p.numel() for p in Llama(cfg).parameters()) == 260_032
    raw = cfg.to_dict()
    raw["model"]["tie_embedding"] = False
    untied = Config.from_dict(raw)
    expected = 260_032 + 512 * 64
    assert count_parameters_formula(untied) == expected
    assert sum(p.numel() for p in Llama(untied).parameters()) == expected


def test_param_count_formula_matches_small_model():
    raw = {
        "name": "t",
        "model": {
            "d_model": 64, "n_layer": 2, "n_head": 8, "n_kv_heads": 4,
            "vocab_size": 128, "multiple_of": 4, "tie_embedding": True, "max_seq_len": 64,
        },
        "train": {"batch_size": 1, "block_size": 16, "iters": 1, "lr": 1e-3, "warmup_iters": 0},
    }
    cfg = Config.from_dict(raw)
    assert sum(p.numel() for p in Llama(cfg).parameters()) == count_parameters_formula(cfg)
