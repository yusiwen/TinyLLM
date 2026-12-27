"""LoRA adapters for TinyLLM (PLAN §16.1).

The adapter is a thin wrapper around an existing ``nn.Linear``: the base matrix stays
frozen and a rank-``r`` correction ``scale * B @ A`` is added to its output. ``B`` starts
at zero and ``A`` at a standard fan-in init, so at step 0 the wrapped model computes
exactly the base model's function.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import torch
import torch.nn as nn

LORA_FORMAT = "tinyllm-lora-v1"
DEFAULT_TARGETS = ("wq", "wk", "wv", "wo")


class LoRALinear(nn.Module):
    """Frozen base Linear plus a trainable rank-r residual ``scale * B @ A``."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int,
        alpha: float,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"LoRALinear needs nn.Linear, got {type(base).__name__}")
        if rank < 1:
            raise ValueError("LoRA rank must be >= 1")
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / self.rank
        self.dropout = nn.Dropout(float(dropout)) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Parameter(
            torch.empty(self.rank, base.in_features, device=base.weight.device)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, self.rank, device=base.weight.device)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        for p in self.base.parameters():
            p.requires_grad_(False)

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = (self.dropout(x) @ self.lora_A.transpose(0, 1)) @ self.lora_B.transpose(0, 1)
        return out + self.scale * delta

    @torch.no_grad()
    def merged_weight(self) -> torch.Tensor:
        """Return ``W + scale * B @ A`` (same shape as the base weight)."""
        return self.base.weight + self.scale * (self.lora_B @ self.lora_A)


def _replace_linear(
    parent: nn.Module,
    *,
    rank: int,
    alpha: float,
    dropout: float,
    targets: tuple[str, ...],
    replaced: list[str],
    prefix: str = "",
) -> None:
    for name, child in list(parent.named_children()):
        full = f"{prefix}.{name}" if prefix else name
        if isinstance(child, nn.Linear) and name in targets:
            setattr(parent, name, LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout))
            replaced.append(full)
        else:
            _replace_linear(
                child,
                rank=rank,
                alpha=alpha,
                dropout=dropout,
                targets=targets,
                replaced=replaced,
                prefix=full,
            )


def apply_lora(
    model: nn.Module,
    *,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    targets: tuple[str, ...] | list[str] = DEFAULT_TARGETS,
) -> dict:
    """Freeze the model and attach LoRA adapters to every matching Linear.

    Returns a summary dict with module count, trainable/total parameter counts and
    the configured rank/alpha/targets.
    """
    target_tuple = tuple(str(t) for t in targets)
    for p in model.parameters():
        p.requires_grad_(False)
    replaced: list[str] = []
    _replace_linear(
        model,
        rank=int(rank),
        alpha=float(alpha),
        dropout=float(dropout),
        targets=target_tuple,
        replaced=replaced,
    )
    if not replaced:
        raise ValueError(f"no Linear modules matched LoRA targets {target_tuple}")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {
        "rank": int(rank),
        "alpha": float(alpha),
        "dropout": float(dropout),
        "targets": list(target_tuple),
        "modules": len(replaced),
        "trainable_params": trainable,
        "total_params": total,
        "trainable_fraction": trainable / total if total else 0.0,
        "replaced": replaced,
    }


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Only the adapter tensors from a wrapped model's state dict."""
    return {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if k.endswith(".lora_A") or k.endswith(".lora_B")
    }


def save_adapter(
    path: str | Path,
    model: nn.Module,
    *,
    step: int,
    lora: dict,
    base_checkpoint: str,
    base_checkpoint_sha256: str,
    tokenizer_sha256: str | None,
    manifest_sha256: str | None,
    config: dict | None = None,
) -> dict:
    """Save an adapter-only checkpoint and return {path, bytes, sha256}."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": LORA_FORMAT,
        "step": int(step),
        "lora": {
            "rank": int(lora["rank"]),
            "alpha": float(lora["alpha"]),
            "dropout": float(lora.get("dropout", 0.0)),
            "targets": list(lora["targets"]),
        },
        "base_checkpoint": str(base_checkpoint),
        "base_checkpoint_sha256": base_checkpoint_sha256,
        "tokenizer_sha256": tokenizer_sha256,
        "manifest_sha256": manifest_sha256,
        "config": config,
        "adapter_state_dict": lora_state_dict(model),
    }
    torch.save(payload, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest}


def load_adapter(model: nn.Module, path: str | Path) -> dict:
    """Attach the saved adapter spec to ``model`` and load its tensors.

    The caller is expected to have loaded ``base_checkpoint`` into ``model`` first;
    the returned metadata includes the recorded base checkpoint hash so a caller can
    verify that assumption.
    """
    payload = torch.load(path, map_location="cpu")
    if payload.get("format") != LORA_FORMAT:
        raise ValueError(f"{path}: not a {LORA_FORMAT} adapter checkpoint")
    lora = payload["lora"]
    apply_lora(
        model,
        rank=lora["rank"],
        alpha=lora["alpha"],
        dropout=lora.get("dropout", 0.0),
        targets=lora["targets"],
    )
    missing, unexpected = model.load_state_dict(payload["adapter_state_dict"], strict=False)
    missing_adapters = [k for k in missing if k.endswith((".lora_A", ".lora_B"))]
    if unexpected or missing_adapters:
        raise ValueError(f"{path}: adapter keys did not match the model")
    return {
        "step": payload.get("step"),
        "lora": lora,
        "base_checkpoint": payload.get("base_checkpoint"),
        "base_checkpoint_sha256": payload.get("base_checkpoint_sha256"),
        "tokenizer_sha256": payload.get("tokenizer_sha256"),
        "manifest_sha256": payload.get("manifest_sha256"),
        "n_tensors": len(payload["adapter_state_dict"]),
    }


def adapter_metadata(path: str | Path) -> dict:
    """Read an adapter checkpoint's JSON-able metadata without loading tensors."""
    payload = torch.load(path, map_location="cpu")
    return json.loads(
        json.dumps(
            {
                k: v
                for k, v in payload.items()
                if k not in ("adapter_state_dict", "config")
            }
        )
    )
