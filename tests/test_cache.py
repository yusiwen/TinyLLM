from __future__ import annotations

import torch

from tinyllm.model import Llama


def test_kv_cache_matches_recompute(make_cfg):
    """T6: generate(use_cache=True) == generate(use_cache=False) token ids for 5 seeds."""
    cfg = make_cfg(
        model={"d_model": 64, "n_layer": 2, "n_head": 4, "n_kv_heads": 2, "vocab_size": 128}
    )
    torch.manual_seed(0)
    model = Llama(cfg).eval()
    prompt = torch.randint(0, cfg.model.vocab_size, (2, 5))

    for seed in range(5):
        a = model.generate(prompt, 12, temperature=1.0, seed=seed, use_cache=True)
        b = model.generate(prompt, 12, temperature=1.0, seed=seed, use_cache=False)
        assert a.shape == (2, 17)
        assert torch.equal(a, b), f"cache mismatch for seed {seed}"


def test_greedy_cache_matches_and_prompt_prefix(make_cfg):
    cfg = make_cfg(
        model={"n_layer": 2, "n_head": 4, "n_kv_heads": 2, "vocab_size": 128}
    )
    torch.manual_seed(1)
    model = Llama(cfg).eval()
    prompt = torch.randint(0, cfg.model.vocab_size, (1, 9))
    a = model.generate(prompt, 8, temperature=0.0, use_cache=True)
    b = model.generate(prompt, 8, temperature=0.0, use_cache=False)
    assert torch.equal(a, b)
    # the prompt is kept verbatim as the prefix of the output
    assert torch.equal(a[:, :9], prompt)


def test_kv_cache_shape(make_cfg):
    cfg = make_cfg(model={"n_kv_heads": 2, "n_head": 8})
    model = Llama(cfg).eval()
    idx = torch.randint(0, cfg.model.vocab_size, (1, 4))
    _, _, present = model(idx, use_cache=True)
    assert present is not None and len(present) == cfg.model.n_layer
    k, v = present[0]
    assert k.shape == (1, 2, 4, cfg.model.head_dim)
    # second token with past: total length grows to 5
    _, _, present2 = model(idx[:, -1:], past_kv=present, use_cache=True)
    assert present2[0][0].shape[2] == 5


def test_too_long_sequence_raises(make_cfg):
    cfg = make_cfg(model={"max_seq_len": 8}, train={"block_size": 8})
    model = Llama(cfg).eval()
    idx = torch.zeros(1, 9, dtype=torch.long)
    try:
        model(idx)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError past max_seq_len")
