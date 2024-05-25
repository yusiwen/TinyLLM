"""Evaluation: document-window val protocol, masked CE (ignore_index=-1), loss/perplexity."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tinyllm.data import PAD_TOKEN_ID, TokenizedSplit
from tinyllm.model import Llama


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
        doc = split.document(doc_i)
        if len(doc) == 0:
            continue
        yield from iter_doc_windows(doc, block_size=block_size, pad_id=pad_id)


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
    """Score a token split with non-overlapping doc windows; padding targets are masked (-1)."""
    device = torch.device(device)
    was_training = model.training
    model.eval()
    vocab = model.cfg.vocab_size
    total_loss = 0.0
    n_targets = 0
    n_windows = 0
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
        valid = shift_labels != -1
        safe = torch.where(valid, shift_labels, torch.zeros_like(shift_labels))
        ce = F.cross_entropy(
            shift_logits.reshape(-1, vocab), safe.reshape(-1), reduction="none"
        ).reshape(shift_labels.shape)
        total_loss += float((ce * valid).sum())
        n_targets += int(valid.sum())
        n_windows += x.shape[0]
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
    loss = total_loss / n_targets if n_targets else float("nan")
    return {
        "loss": loss,
        "ppl": math.exp(min(loss, 50.0)),
        "n_targets": n_targets,
        "n_windows": n_windows,
        "elapsed_s": time.perf_counter() - t0,
    }



def add_bpb(metrics: dict, tokens_in_val: int, bytes_in_val: int) -> dict:
    """bpb = loss/ln2 * tokens/bytes on the frozen val bytes."""
    metrics = dict(metrics)
    metrics["tokens_in_val"] = tokens_in_val
    metrics["bytes_in_val"] = bytes_in_val
    metrics["tokens_per_byte"] = tokens_in_val / bytes_in_val
    metrics["bpb"] = metrics["loss"] / math.log(2) * tokens_in_val / bytes_in_val
    return metrics


def split_meta_from_manifest(manifest_path: str | Path, vocab_size: int, split: str) -> dict:
    manifest = json.loads(Path(manifest_path).read_text())
    tok_name = "tok512" if vocab_size == 512 else "tok2048"
    return manifest["tokenizers"][tok_name]["splits"][split]
