from __future__ import annotations

import torch
import torch.nn.functional as F

from tinyllm.config import Config, count_parameters_formula
from tinyllm.model import Llama

CONFIGS = [
    # (name, d, n_layer, n_head, n_kv, vocab, multiple_of, hidden, params_tied, params_untied)
    ("a260k", 64, 5, 8, 4, 512, 4, 172, 260_032, 227_264 + 2 * 512 * 64),
    ("b1m", 128, 6, 4, 4, 2048, 64, 320, 1_394_304, 1_394_304 + 2048 * 128),
    ("c11m", 384, 6, 6, 6, 2048, 64, 1024, 11_408_256, 11_408_256 + 2048 * 384),
    ("d26m", 512, 8, 8, 8, 2048, 64, 1344, 25_960_960, 25_960_960 + 2048 * 512),
]


def _cfg(d, L, nh, nkv, vocab, mult, tie):
    return Config.from_dict(
        {
            "name": "t",
            "model": dict(
                d_model=d,
                n_layer=L,
                n_head=nh,
                n_kv_heads=nkv,
                vocab_size=vocab,
                multiple_of=mult,
                tie_embedding=tie,
                dropout=0.0,
                max_seq_len=64,
            ),
            "train": dict(batch_size=1, block_size=16, iters=1, lr=1e-3, warmup_iters=0),
        }
    )


def test_param_count_matches_formula_tiny():
    cfg = _cfg(64, 2, 8, 4, 128, 4, True)
    model = Llama(cfg)
    assert sum(p.numel() for p in model.parameters()) == count_parameters_formula(cfg)
    assert count_parameters_formula(cfg) == 2 * 45_440 + 64 + 128 * 64


def test_param_count_all_configs():
    """T1: sum(p.numel()) equals the closed-form formula for all four configs (tied and untied)."""
    for name, d, L, nh, nkv, vocab, mult, hidden, tied, untied in CONFIGS:
        for tie, expected in ((True, tied), (False, untied)):
            cfg = _cfg(d, L, nh, nkv, vocab, mult, tie)
            assert cfg.model.hidden_dim == hidden, name
            assert count_parameters_formula(cfg) == expected, (name, tie)
            if d <= 128:  # materialise the small models; formula is checked for the big ones
                n = sum(p.numel() for p in Llama(cfg).parameters())
                assert n == expected, (name, tie)


def test_forward_shapes_and_shifted_loss(tiny_cfg):
    torch.manual_seed(0)
    model = Llama(tiny_cfg).eval()
    idx = torch.randint(0, tiny_cfg.model.vocab_size, (2, 16))
    logits, loss, present = model(idx, labels=idx)
    assert logits.shape == (2, 16, tiny_cfg.model.vocab_size)
    assert present is None
    assert loss is not None
    flat = logits[:, :-1].reshape(-1, tiny_cfg.model.vocab_size).float()
    ref = F.cross_entropy(flat, idx[:, 1:].reshape(-1))
    assert torch.allclose(loss, ref, atol=1e-6)
    assert model(idx)[1] is None


def test_masked_labels_ignore_index(tiny_cfg):
    """`labels == -1` positions are excluded from the loss (prompt masking / padding)."""
    torch.manual_seed(1)
    model = Llama(tiny_cfg).eval()
    idx = torch.randint(0, tiny_cfg.model.vocab_size, (2, 12))
    labels = idx.clone()
    labels[:, :4] = -1
    logits, loss, _ = model(idx, labels=labels)
    tgt = labels[:, 1:]
    mask = tgt != -1
    # targets are labels[:, 1:]; labels[:, :4] = -1 masks 3 of the 11 target positions per row
    assert int(mask.sum()) == 2 * 8
    flat_logits = logits[:, :-1].reshape(-1, tiny_cfg.model.vocab_size).float()
    manual = F.cross_entropy(flat_logits[mask.reshape(-1)], tgt.reshape(-1)[mask.reshape(-1)])
    assert torch.allclose(loss, manual, atol=1e-6)


def test_bad_labels_shape(tiny_cfg):
    model = Llama(tiny_cfg).eval()
    idx = torch.randint(0, tiny_cfg.model.vocab_size, (1, 8))
    try:
        model(idx, labels=torch.zeros(1, 4, dtype=torch.long))
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for labels shape mismatch")
