from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from tinyllm.model import Llama, apply_rope, precompute_rope


def test_causal_leakage(tiny_cfg):
    """T4: changing tokens at positions > t must not change logits at positions <= t."""
    torch.manual_seed(0)
    model = Llama(tiny_cfg).eval()
    idx = torch.randint(0, tiny_cfg.model.vocab_size, (1, 24))
    out1, _, _ = model(idx)
    idx2 = idx.clone()
    idx2[0, 18:] = (idx2[0, 18:] + 5) % tiny_cfg.model.vocab_size
    out2, _, _ = model(idx2)
    assert torch.allclose(out1[:, :18], out2[:, :18], atol=1e-5)
    assert not torch.allclose(out1[:, 18:], out2[:, 18:], atol=1e-4)


def _manual_attention(attn, x, cos, sin):
    b, t, _ = x.shape
    q = attn.wq(x).view(b, t, attn.n_head, attn.head_dim).transpose(1, 2)
    k = attn.wk(x).view(b, t, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
    v = attn.wv(x).view(b, t, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
    q = apply_rope(q, cos, sin)
    k = apply_rope(k, cos, sin)
    rep = attn.n_head // attn.n_kv_heads
    if rep > 1:
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    scores = (q @ k.transpose(-1, -2)) / math.sqrt(attn.head_dim)
    mask = torch.triu(torch.ones(t, t, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    y = probs @ v
    y = y.transpose(1, 2).contiguous().view(b, t, attn.n_head * attn.head_dim)
    return attn.wo(y)


def test_gqa_equivalence(tiny_cfg, make_cfg):
    """T5: attention equals the explicit repeat_interleave reference; n_kv == n_head equals MHA."""
    torch.manual_seed(1)
    cfg_gqa = make_cfg(model={"n_kv_heads": 4, "n_head": 8})
    model = Llama(cfg_gqa).eval()
    attn = model.blocks[0].attn
    x = torch.randn(2, 10, cfg_gqa.model.d_model)
    cos, sin = precompute_rope(10, cfg_gqa.model.head_dim, cfg_gqa.model.rope_theta)

    y, kv = attn(x, cos, sin)
    ref = _manual_attention(attn, x, cos, sin)
    assert torch.allclose(y, ref, atol=1e-5)
    assert kv[0].shape == (2, cfg_gqa.model.n_kv_heads, 10, cfg_gqa.model.head_dim)

    # MHA case: n_kv == n_head, contract with the same reference (rep == 1)
    cfg_mha = make_cfg(model={"n_kv_heads": 8, "n_head": 8})
    model_mha = Llama(cfg_mha).eval()
    attn_mha = model_mha.blocks[0].attn
    y_mha, _ = attn_mha(x, cos, sin)
    assert torch.allclose(y_mha, _manual_attention(attn_mha, x, cos, sin), atol=1e-5)


def test_attention_dropout_disabled_in_eval(tiny_cfg, make_cfg):
    cfg = make_cfg(model={"dropout": 0.5})
    model = Llama(cfg).eval()
    x = torch.randn(1, 8, cfg.model.d_model)
    cos, sin = precompute_rope(8, cfg.model.head_dim)
    attn = model.blocks[0].attn
    y1, _ = attn(x, cos, sin)
    y2, _ = attn(x, cos, sin)
    assert torch.allclose(y1, y2, atol=1e-6)


def test_sdpa_matches_manual_eval(tiny_cfg):
    """Sanity: causal path of SDPA equals an explicit softmax reference for the first block."""
    torch.manual_seed(2)
    model = Llama(tiny_cfg).eval()
    attn = model.blocks[0].attn
    x = torch.randn(1, 6, tiny_cfg.model.d_model)
    cos, sin = precompute_rope(6, tiny_cfg.model.head_dim)
    y, _ = attn(x, cos, sin)
    assert torch.isfinite(y).all()
    assert y.shape == x.shape
    # also check F.scaled_dot_product_attention parity for the causal case
    b, t, _ = x.shape
    q = attn.wq(x).view(b, t, attn.n_head, attn.head_dim).transpose(1, 2)
    k = attn.wk(x).view(b, t, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
    v = attn.wv(x).view(b, t, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
    q = apply_rope(q, cos, sin)
    k = apply_rope(k, cos, sin)
    rep = attn.n_head // attn.n_kv_heads
    k = k.repeat_interleave(rep, dim=1)
    v = v.repeat_interleave(rep, dim=1)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    ref = ref.transpose(1, 2).contiguous().view(b, t, -1)
    assert torch.allclose(y, attn.wo(ref), atol=1e-6)


def test_attention_passes_enable_gqa(make_cfg, monkeypatch):
    """Row 51: GQA is delegated to SDPA via enable_gqa=True, without repeat_interleave."""
    torch.manual_seed(0)
    cfg = make_cfg(model={"n_kv_heads": 4, "n_head": 8})
    attn = Llama(cfg).eval().blocks[0].attn
    x = torch.randn(1, 6, cfg.model.d_model)
    cos, sin = precompute_rope(6, cfg.model.head_dim, cfg.model.rope_theta)
    seen = {}
    orig = F.scaled_dot_product_attention

    def spy(q, k, v, *args, **kwargs):
        seen["enable_gqa"] = kwargs.get("enable_gqa")
        seen["k_heads"] = k.shape[1]
        return orig(q, k, v, *args, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", spy)
    y, _ = attn(x, cos, sin)
    assert torch.isfinite(y).all()
    assert seen["enable_gqa"] is True
    assert seen["k_heads"] == cfg.model.n_kv_heads
