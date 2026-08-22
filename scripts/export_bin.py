"""Export a TinyLLM checkpoint to a llama2.c legacy fp32 .bin file.

The companion C runtime (``~/git/llama2.c/run.c``, karpathy MIT) reads a 7-int32 Config
header followed by fp32 weights in a fixed order. This exporter matches that layout and
converts our half-split HF RoPE q/k weights to the interleaved pair layout run.c expects.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tinyllm.config import Config  # noqa: E402
from tinyllm.model import precompute_rope  # noqa: E402
from tinyllm.train import load_checkpoint  # noqa: E402


def _interleave_rope_rows(weight: torch.Tensor, n_heads: int, head_dim: int) -> torch.Tensor:
    """Permute per-head rows from HF half-split order to adjacent-pair order for run.c."""
    if head_dim == 1:
        return weight
    half = head_dim // 2
    order = torch.stack([torch.arange(half), torch.arange(half, head_dim)], dim=1).reshape(-1)
    v = weight.view(n_heads, head_dim, -1)
    return v[:, order, :].reshape_as(weight)


def export_bin(ckpt_path: str | Path, out_path: str | Path) -> dict:
    ckpt = load_checkpoint(ckpt_path, map_location="cpu")
    cfg = Config.from_dict(ckpt["config"])
    m = cfg.model
    sd = ckpt["model_state_dict"]
    tied = bool(m.tie_embedding)
    header = struct.pack(
        "iiiiiii",
        m.d_model,
        m.hidden_dim,
        m.n_layer,
        m.n_head,
        m.n_kv_heads,
        m.vocab_size if tied else -m.vocab_size,
        m.max_seq_len,
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_written = 0

    with open(out_path, "wb") as f:
        f.write(header)

        def write(t: torch.Tensor) -> None:
            nonlocal n_written
            arr = t.detach().to(torch.float32).contiguous().view(-1)
            f.write(arr.numpy().tobytes())
            n_written += arr.numel()

        write(sd["tok_emb.weight"])
        for i in range(m.n_layer):
            write(sd[f"blocks.{i}.norm1.weight"])
        for i in range(m.n_layer):
            w = sd[f"blocks.{i}.attn.wq.weight"]
            write(_interleave_rope_rows(w, m.n_head, m.head_dim))
        for i in range(m.n_layer):
            w = sd[f"blocks.{i}.attn.wk.weight"]
            write(_interleave_rope_rows(w, m.n_kv_heads, m.head_dim))
        for i in range(m.n_layer):
            write(sd[f"blocks.{i}.attn.wv.weight"])
        for i in range(m.n_layer):
            write(sd[f"blocks.{i}.attn.wo.weight"])
        for i in range(m.n_layer):
            write(sd[f"blocks.{i}.norm2.weight"])
        for i in range(m.n_layer):
            write(sd[f"blocks.{i}.mlp.gate.weight"])
        for i in range(m.n_layer):
            write(sd[f"blocks.{i}.mlp.down.weight"])
        for i in range(m.n_layer):
            write(sd[f"blocks.{i}.mlp.up.weight"])
        write(sd["norm_f.weight"])
        cos, sin = precompute_rope(m.max_seq_len, m.head_dim, m.rope_theta)
        write(cos)
        write(sin)
        if not tied:
            write(sd["lm_head.weight"])
    blob = out_path.read_bytes()
    info = {
        "path": str(out_path),
        "bytes": len(blob),
        "sha256": hashlib.sha256(blob).hexdigest(),
        "dtype": "float32",
        "header": {
            "dim": m.d_model,
            "hidden_dim": m.hidden_dim,
            "n_layers": m.n_layer,
            "n_heads": m.n_head,
            "n_kv_heads": m.n_kv_heads,
            "vocab_size": m.vocab_size if tied else -m.vocab_size,
            "seq_len": m.max_seq_len,
            "shared_classifier": tied,
        },
        "floats": n_written,
        "config_hash": ckpt.get("config_hash"),
    }
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export TinyLLM ckpt to llama2.c .bin.")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    info = export_bin(args.ckpt, args.out)
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
