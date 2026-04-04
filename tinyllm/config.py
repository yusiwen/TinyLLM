"""Config loading, validation and the canonical config hash."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ModelConfig:
    d_model: int
    n_layer: int
    n_head: int
    n_kv_heads: int
    vocab_size: int
    multiple_of: int = 64
    tie_embedding: bool = True
    dropout: float = 0.0
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    rmsnorm_eps: float = 1e-6

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head

    @property
    def hidden_dim(self) -> int:
        """SwiGLU hidden size: 8d/3 rounded to a multiple of `multiple_of`."""
        return int(round((8 * self.d_model / 3) / self.multiple_of)) * self.multiple_of


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int
    block_size: int
    iters: int
    lr: float
    warmup_iters: int
    min_lr_ratio: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 5000
    log_interval: int = 50
    grad_accum: int = 1
    seed: int = 1234


@dataclass(frozen=True)
class Config:
    name: str
    model: ModelConfig
    train: TrainConfig

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Config:
        cfg = cls(
            name=str(raw["name"]),
            model=ModelConfig(**raw["model"]),
            train=TrainConfig(**raw["train"]),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        m, t = self.model, self.train
        if m.d_model % m.n_head != 0:
            raise ValueError(f"d_model {m.d_model} not divisible by n_head {m.n_head}")
        if m.head_dim % 2 != 0:
            raise ValueError(f"head_dim {m.head_dim} must be even for RoPE")
        if m.n_head % m.n_kv_heads != 0:
            raise ValueError(f"n_head {m.n_head} not divisible by n_kv_heads {m.n_kv_heads}")
        if m.d_model % m.n_kv_heads != 0:
            raise ValueError(f"d_model {m.d_model} not divisible by n_kv_heads {m.n_kv_heads}")
        if m.vocab_size < 4:
            raise ValueError("vocab_size must leave room for <unk>, <s>, </s>")
        if t.block_size > m.max_seq_len:
            raise ValueError(f"block_size {t.block_size} > max_seq_len {m.max_seq_len}")
        if t.batch_size < 1 or t.iters < 1:
            raise ValueError("batch_size and iters must be positive")
        if t.grad_accum < 1:
            raise ValueError("grad_accum must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def config_hash(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def load_config(path: str | Path) -> Config:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return Config.from_dict(raw)


def count_parameters_formula(cfg: Config) -> int:
    """Closed-form parameter count of the Llama model (see PLAN section 4.1)."""
    m = cfg.model
    d = m.d_model
    per_layer = (
        2 * d * d  # q, o
        + 2 * (d * m.n_kv_heads * m.head_dim)  # k, v
        + 3 * d * m.hidden_dim  # gate, up, down
        + 2 * d  # two RMSNorm gains
    )
    head = d + (m.vocab_size * d if m.tie_embedding else 2 * m.vocab_size * d)
    return m.n_layer * per_layer + head
