from __future__ import annotations

import torch

from tinyllm.model import apply_rope, precompute_rope


def test_precompute_rope_shapes_and_range():
    cos, sin = precompute_rope(max_seq_len=16, head_dim=8)
    assert cos.shape == (16, 4) and sin.shape == (16, 4)
    assert cos.dtype == torch.float32
    assert cos.abs().max() <= 1.0 and sin.abs().max() <= 1.0
    # position 0 is the identity rotation
    assert torch.allclose(cos[0], torch.ones(4)) and torch.allclose(sin[0], torch.zeros(4))


def test_rope_relative_property():
    """T3: q_i . k_j after RoPE depends only on (i - j)."""
    torch.manual_seed(0)
    seq, heads, hd = 12, 3, 8
    q = torch.randn(1, heads, seq, hd)
    k = torch.randn(1, heads, seq, hd)
    cos, sin = precompute_rope(seq, hd)

    qr = apply_rope(q, cos, sin)
    kr = apply_rope(k, cos, sin)
    logits = qr @ kr.transpose(-1, -2)

    shift = 4
    n = seq - shift
    q_s = apply_rope(q[..., shift:, :], cos[:n], sin[:n])
    k_s = apply_rope(k[..., shift:, :], cos[:n], sin[:n])
    logits_s = q_s @ k_s.transpose(-1, -2)
    assert torch.allclose(logits_s, logits[..., shift:, shift:], atol=1e-5)


def test_rope_preserves_norm():
    torch.manual_seed(1)
    x = torch.randn(2, 2, 5, 8)
    cos, sin = precompute_rope(5, 8)
    y = apply_rope(x, cos, sin)
    assert torch.allclose(y.pow(2).sum(-1), x.pow(2).sum(-1), atol=1e-5)
