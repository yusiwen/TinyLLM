from __future__ import annotations

import torch

from tinyllm.config import ModelConfig
from tinyllm.model import CausalSelfAttention, precompute_rope


def _attn() -> CausalSelfAttention:
    torch.manual_seed(0)
    cfg = ModelConfig(
        d_model=64,
        n_layer=2,
        n_head=8,
        n_kv_heads=4,
        vocab_size=128,
        multiple_of=4,
        dropout=0.0,
        max_seq_len=64,
    )
    return CausalSelfAttention(cfg).eval()


def test_attention_shape():
    attn = _attn()
    x = torch.randn(2, 10, 64)
    cos, sin = precompute_rope(10, 8)
    y, kv = attn(x, cos, sin)
    assert y.shape == (2, 10, 64) and torch.isfinite(y).all()
    assert kv[0].shape == (2, 4, 10, 8)


def test_attention_is_causal():
    attn = _attn()
    torch.manual_seed(1)
    x = torch.randn(1, 8, 64)
    cos, sin = precompute_rope(8, 8)
    y1, _ = attn(x, cos, sin)
    x2 = x.clone()
    x2[:, 5:] += 1.0
    y2, _ = attn(x2, cos, sin)
    assert torch.allclose(y1[:, :5], y2[:, :5], atol=1e-5)
    assert not torch.allclose(y1[:, :5], y2[:, :5] + 1e-3, atol=1e-9)
