"""Shared test fixtures and helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tinyllm.config import Config  # noqa: E402

DEFAULT_MODEL = dict(
    d_model=64,
    n_layer=2,
    n_head=8,
    n_kv_heads=4,
    vocab_size=128,
    multiple_of=4,
    tie_embedding=True,
    dropout=0.0,
    max_seq_len=64,
    rope_theta=10000.0,
    rmsnorm_eps=1e-6,
)
DEFAULT_TRAIN = dict(
    batch_size=4,
    block_size=64,
    iters=20,
    lr=1e-3,
    warmup_iters=2,
    min_lr_ratio=0.1,
    beta1=0.9,
    beta2=0.95,
    weight_decay=0.0,
    grad_clip=1.0,
    eval_interval=20,
    log_interval=20,
    seed=0,
)


def make_config(
    model: dict | None = None, train: dict | None = None, name: str = "tiny-test"
) -> Config:
    m = dict(DEFAULT_MODEL)
    t = dict(DEFAULT_TRAIN)
    if model:
        m.update(model)
    if train:
        t.update(train)
    return Config.from_dict({"name": name, "model": m, "train": t})


@pytest.fixture
def tiny_cfg() -> Config:
    return make_config()


@pytest.fixture
def make_cfg():
    return make_config


@pytest.fixture
def repo_root() -> Path:
    return ROOT
