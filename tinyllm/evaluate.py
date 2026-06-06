"""Evaluation: fixed val protocol, bpb, per-position loss bins, markdown report writer.

Protocol (PLAN section 7.2): every document is cut into non-overlapping `block_size` windows
inside the document; a short document is one window, tail-padded with PAD_TOKEN_ID and padding
targets set to ignore_index=-1. Loss is the mean CE over all non-pad target positions (BOS/EOS
counted). `tokens_in_val` and `bytes_in_val` come from the manifest; bpb = loss/ln2 * tokens/bytes.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tinyllm.config import load_config
from tinyllm.data import PAD_TOKEN_ID, TokenizedSplit
from tinyllm.model import Llama

BINS = ((1, 64), (65, 256), (257, 512))


def iter_doc_windows(doc: np.ndarray, block_size: int = 512, pad_id: int = PAD_TOKEN_ID):
    """Yield (x, labels) int64 arrays of shape [block_size] per non-overlapping doc window."""
    doc = np.asarray(doc, dtype=np.int64)
    n = len(doc)
    for start in range(0, n, block_size):
        chunk = doc[start : start + block_size]
        m = len(chunk)
        x = np.full(block_size, pad_id, dtype=np.int64)
        labels = np.full(block_size, -1, dtype=np.int64)
        x[:m] = chunk
        labels[:m] = chunk
        yield x, labels


def iter_windows(split: TokenizedSplit, block_size: int = 512, pad_id: int = PAD_TOKEN_ID):
    """Yield (x, labels) for every window of every document in a split."""
    for doc_i in range(len(split)):
        yield from iter_doc_windows(split.document(doc_i), block_size=block_size, pad_id=pad_id)


@torch.no_grad()
def evaluate_tokens(
    model: Llama,
    split: TokenizedSplit,
    *,
    block_size: int = 512,
    batch_size: int = 64,
    device: torch.device | str = "cpu",
    pad_id: int = PAD_TOKEN_ID,
    max_docs: int | None = None,
) -> dict:
    """Score a token split; returns sums/means needed for loss, ppl, bpb and position bins."""
    device = torch.device(device)
    was_training = model.training
    model.eval()
    vocab = model.cfg.vocab_size
    total_loss = 0.0
    n_targets = 0
    n_windows = 0
    bin_sum = [0.0] * len(BINS)
    bin_cnt = [0] * len(BINS)
    t0 = time.perf_counter()

    xs: list[np.ndarray] = []
    ls: list[np.ndarray] = []

    def flush() -> None:
        nonlocal total_loss, n_targets, n_windows
        if not xs:
            return
        x = torch.tensor(np.stack(xs), device=device)
        labels = torch.tensor(np.stack(ls), device=device)
        logits, _, _ = model(x)
        shift_logits = logits[:, :-1].float()
        shift_labels = labels[:, 1:]
        t_len = shift_labels.shape[1]
        valid = shift_labels != -1
        safe = torch.where(valid, shift_labels, torch.zeros_like(shift_labels))
        ce = F.cross_entropy(
            shift_logits.reshape(-1, vocab), safe.reshape(-1), reduction="none"
        ).reshape(shift_labels.shape)
        masked = ce * valid
        total_loss += float(masked.sum())
        n_targets += int(valid.sum())
        n_windows += x.shape[0]
        pos = torch.arange(1, t_len + 1, device=device).unsqueeze(0)
        for b, (lo, hi) in enumerate(BINS):
            m = valid & (pos >= lo) & (pos <= hi)
            if m.any():
                bin_sum[b] += float(masked[m].sum())
                bin_cnt[b] += int(m.sum())
        xs.clear()
        ls.clear()

    limit = len(split) if max_docs is None else min(len(split), max_docs)
    for i in range(limit):
        doc = split.document(i)
        if len(doc) == 0:
            continue
        for x, labels in iter_doc_windows(doc, block_size=block_size, pad_id=pad_id):
            xs.append(x)
            ls.append(labels)
            if len(xs) >= batch_size:
                flush()
    flush()
    model.train(was_training)
    elapsed = time.perf_counter() - t0
    loss = total_loss / n_targets if n_targets else float("nan")
    bins = [
        {
            "lo": lo,
            "hi": hi,
            "loss": (bin_sum[b] / bin_cnt[b]) if bin_cnt[b] else None,
            "tokens": bin_cnt[b],
        }
        for b, (lo, hi) in enumerate(BINS)
    ]
    return {
        "loss": loss,
        "ppl": math.exp(min(loss, 50.0)) if math.isfinite(loss) else float("nan"),
        "n_targets": n_targets,
        "n_windows": n_windows,
        "bins": bins,
        "elapsed_s": elapsed,
    }


def add_bpb(metrics: dict, tokens_in_val: int, bytes_in_val: int) -> dict:
    metrics = dict(metrics)
    metrics["tokens_in_val"] = tokens_in_val
    metrics["bytes_in_val"] = bytes_in_val
    metrics["tokens_per_byte"] = tokens_in_val / bytes_in_val
    metrics["ppl"] = math.exp(min(metrics["loss"], 50.0))
    metrics["bpb"] = metrics["loss"] / math.log(2) * tokens_in_val / bytes_in_val
    return metrics


def split_meta_from_manifest(manifest_path: str | Path, vocab_size: int, split: str) -> dict:
    manifest = json.loads(Path(manifest_path).read_text())
    tok_name = "tok512" if vocab_size == 512 else "tok2048"
    return manifest["tokenizers"][tok_name]["splits"][split]


def write_report_md(path: str | Path, header: dict, metrics: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Evaluation report", ""]
    lines += [f"- {k}: {v}" for k, v in header.items()]
    lines += [
        "",
        "| metric | value |",
        "|---|---|",
        f"| val loss (nats/token) | {metrics['loss']:.4f} |",
        f"| val ppl | {metrics['ppl']:.2f} |",
        f"| **val bpb** | **{metrics['bpb']:.4f}** |",
        f"| tokens / bytes | {metrics['tokens_in_val']} / {metrics['bytes_in_val']}"
        f" ({metrics['tokens_per_byte']:.4f}) |",
        f"| scored targets | {metrics['n_targets']} |",
        f"| windows | {metrics['n_windows']} |",
        "",
        "## Per-position loss",
        "",
        "| positions (predicted token index within window) | loss | tokens |",
        "|---|---|---|",
    ]
    for b in metrics["bins"]:
        loss_txt = f"{b['loss']:.4f}" if b["loss"] is not None else "—"
        lines.append(f"| {b['lo']}–{b['hi']} | {loss_txt} | {b['tokens']} |")
    path.write_text("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate a checkpoint on a tokenized split.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--report", default=None)
    ap.add_argument("--max-docs", type=int, default=None)
    args = ap.parse_args(argv)

    from tinyllm.train import seed_everything

    cfg = load_config(args.config)
    data_dir = Path(args.data_dir)
    tok_name = "tok512" if cfg.model.vocab_size == 512 else "tok2048"
    split = TokenizedSplit(
        data_dir / "tokenized" / tok_name / f"{args.split}.bin",
        data_dir / "tokenized" / tok_name / f"{args.split}.offsets.npy",
    )
    meta = split_meta_from_manifest(data_dir / "manifest.json", cfg.model.vocab_size, args.split)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    seed_everything(cfg.train.seed)
    model = Llama(cfg).to(device)
    ckpt = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"], strict=True)

    res = evaluate_tokens(
        model, split, block_size=cfg.train.block_size, batch_size=args.batch_size,
        device=device, max_docs=args.max_docs,
    )
    metrics = add_bpb(res, meta["tokens"], meta["bytes"])
    print(json.dumps(metrics, indent=2))
    if args.report:
        header = {
            "split": args.split,
            "config": args.config,
            "config_hash": cfg.config_hash,
            "ckpt": args.ckpt,
            "device": torch.cuda.get_device_name(0) if str(device).startswith("cuda") else "cpu",
            "dtype": "fp32 eval (weights loaded from ckpt)",
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        }
        write_report_md(args.report, header, metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
