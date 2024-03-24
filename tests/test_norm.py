from __future__ import annotations

import torch

from tinyllm.model import RMSNorm


def test_rmsnorm_matches_reference():
    torch.manual_seed(0)
    x = torch.randn(2, 5, 16)
    norm = RMSNorm(16, eps=1e-6)
    with torch.no_grad():
        norm.weight.copy_(torch.rand(16) + 0.5)

    y = norm(x)
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)
    ref = (normed * norm.weight.float()).to(x.dtype)
    assert torch.allclose(y, ref, atol=1e-6)


def test_rmsnorm_output_rms_scaled_by_gain():
    torch.manual_seed(1)
    x = torch.randn(3, 7, 32) * 5.0
    norm = RMSNorm(32)
    y = norm(x)  # weight == ones
    got = y.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(got, torch.ones_like(got), atol=1e-5)
    # with a non-uniform gain, output == normalised * gain elementwise
    with torch.no_grad():
        norm.weight.copy_(torch.rand(32) + 0.5)
    y2 = norm(x)
    ref = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)) * norm.weight
    assert torch.allclose(y2, ref, atol=1e-6)


def test_rmsnorm_eps_and_zero_input():
    norm = RMSNorm(8, eps=1e-6)
    z = torch.zeros(2, 8)
    assert torch.equal(norm(z), z)
    tiny = torch.full((2, 8), 1e-12)
    out = norm(tiny)
    assert torch.isfinite(out).all()
