from __future__ import annotations

from pathlib import Path

import torch

from tinyllm.config import load_config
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
