from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from tinyllm.config import Config, load_config

ROOT = Path(__file__).resolve().parents[1]


def make(d, n_layer, n_head, n_kv, vocab, multiple_of, tie=True) -> Config:
    return Config.from_dict(
        {
            "name": "t",
            "model": dict(
                d_model=d,
                n_layer=n_layer,
                n_head=n_head,
                n_kv_heads=n_kv,
                vocab_size=vocab,
                multiple_of=multiple_of,
                tie_embedding=tie,
                dropout=0.0,
                max_seq_len=512,
                rope_theta=10000.0,
                rmsnorm_eps=1e-6,
            ),
            "train": dict(
                batch_size=4,
                block_size=64,
                iters=10,
                lr=1e-3,
                warmup_iters=2,
                min_lr_ratio=0.1,
                beta1=0.9,
                beta2=0.95,
                weight_decay=0.0,
                grad_clip=1.0,
                eval_interval=10,
                log_interval=10,
                seed=0,
            ),
        }
    )


def test_load_a260k():
    cfg = load_config(ROOT / "configs" / "a260k.yaml")
    assert cfg.name == "a260k"
    assert cfg.model.d_model == 64 and cfg.model.n_layer == 5
    assert cfg.model.hidden_dim == 172
    assert cfg.train.batch_size == 128 and cfg.train.block_size == 512
    assert cfg.train.iters == 100_000 and cfg.train.lr == 1e-3


def test_config_hash_deterministic_and_canonical():
    cfg = load_config(ROOT / "configs" / "a260k.yaml")
    h1 = cfg.config_hash
    h2 = load_config(ROOT / "configs" / "a260k.yaml").config_hash
    assert h1 == h2 and len(h1) == 64

    blob = json.dumps(cfg.to_dict(), sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(blob.encode()).hexdigest() == h1

    # any resolved field changes the hash
    other = make(64, 5, 8, 4, 512, 4).to_dict()
    other["train"]["lr"] = 2e-3
    assert Config.from_dict(other).config_hash != h1


def test_validation_rejects_bad_shapes():
    with pytest.raises(ValueError):
        make(63, 2, 8, 4, 128, 4)  # d_model not divisible by n_head
    with pytest.raises(ValueError):
        make(60, 2, 8, 3, 128, 4)  # n_head not divisible by n_kv_heads
    with pytest.raises(ValueError):
        make(30, 2, 2, 2, 128, 4)  # head_dim = 15 (odd) -> cannot do RoPE pairs
    with pytest.raises(ValueError):
        make(64, 2, 8, 4, 2, 4)  # vocab too small for the special tokens


def test_yaml_roundtrip(tmp_path: Path):
    cfg = load_config(ROOT / "configs" / "a260k.yaml")
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(cfg.to_dict()))
    assert load_config(p).config_hash == cfg.config_hash
