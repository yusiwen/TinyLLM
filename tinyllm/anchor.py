"""Recipe B helpers: SFT anchor batches and SFT dev/baseline lookups.

The anchor is a small, deterministic batch of SFT training pairs whose masked
response-token CE is added to the DPO/GRPO objective (PLAN §15.15).  It uses the
same template and mask as Phase 2 SFT through ``sft.make_example`` so the
regularizer protects exactly the held-out ruler's distribution.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from tinyllm.sft import make_example
from tinyllm.tokenizer import Tokenizer


def sft_variant_part(manifest: dict, part: str, path: str | Path) -> dict | None:
    """Return the ``sft.variants.100k.<part>`` record matching ``path`` if present."""
    variants = manifest.get("sft", {}).get("variants", {})
    try:
        rel = str(Path(path))
    except TypeError:
        return None
    for variant in variants.values():
        info = variant.get(part)
        if info and str(Path(info.get("file", ""))) == rel:
            return info
    return None


def validate_sft_file(manifest: dict, part: str, path: str | Path) -> dict:
    """Require an SFT-variant file recorded in the manifest with matching sha256."""
    info = sft_variant_part(manifest, part, path)
    if info is None:
        raise SystemExit(f"{path} not recorded in manifest sft variants ({part})")
    return info


class SFTAnchor:
    """Deterministically sample fixed-size SFT training batches for λ·CE anchoring."""

    def __init__(
        self,
        path: str | Path,
        tok: Tokenizer,
        *,
        block_size: int = 512,
        batch_size: int = 8,
        seed: int = 1234,
    ) -> None:
        self.path = Path(path)
        self.tok = tok
        self.block_size = int(block_size)
        self.batch_size = int(batch_size)
        self.rng = np.random.default_rng(int(seed))
        self.pairs = [
            json.loads(line) for line in open(self.path, encoding="utf-8") if line.strip()
        ]
        if not self.pairs:
            raise ValueError(f"{self.path}: no anchor pairs")
        if self.batch_size <= 0:
            raise ValueError("anchor_batch must be > 0")

    def __len__(self) -> int:
        return len(self.pairs)

    def next_batch(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        idx = self.rng.integers(0, len(self.pairs), size=self.batch_size)
        xs, ls = [], []
        for i in idx:
            p = self.pairs[int(i)]
            x, labels = make_example(self.tok, p["question"], p["story"], self.block_size)
            xs.append(x)
            ls.append(labels)
        return (
            torch.tensor(np.stack(xs), dtype=torch.long, device=device),
            torch.tensor(np.stack(ls), dtype=torch.long, device=device),
        )


def load_dev_baseline(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        raise SystemExit(
            f"{p} missing: run scripts/diagnose_phase3.py to record the S2 dev baseline"
        )
    return json.loads(p.read_text(encoding="utf-8"))
