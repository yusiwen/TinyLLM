from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from tinyllm.data import TokenizedSplit
from tinyllm.evaluate import (
    BINS,
    add_bpb,
    evaluate_tokens,
    iter_doc_windows,
    iter_windows,
    write_report_md,
)
from tinyllm.model import Llama, cross_entropy


def _write_split(tmp_path, docs):
    tokens = np.concatenate([np.asarray(d, dtype=np.uint16) for d in docs])
    offsets = np.zeros(len(docs) + 1, dtype=np.int64)
    for i, d in enumerate(docs):
        offsets[i + 1] = offsets[i] + len(d)
    bin_path = tmp_path / "s.bin"
    off_path = tmp_path / "s.offsets.npy"
    tokens.tofile(bin_path)
    np.save(off_path, offsets)
    return TokenizedSplit(bin_path, off_path)


def test_cross_entropy_ignore_index_matches_manual():
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 32, requires_grad=False)
    labels = torch.randint(0, 32, (2, 5))
    labels[:, :2] = -1
    got = cross_entropy(logits, labels, ignore_index=-1)
    mask = labels.reshape(-1) != -1
    ref = F.cross_entropy(
        logits.reshape(-1, 32).float()[mask], labels.reshape(-1)[mask].long()
    )
    assert torch.allclose(got, ref, atol=1e-6)


def test_window_protocol_padding(tmp_path):
    split = _write_split(tmp_path, [[5, 6, 7], [8, 9, 10, 11, 12], [13, 14, 15, 16]])
    windows = list(iter_windows(split, block_size=4))
    assert len(windows) == 4
    x0, l0 = windows[0]
    assert list(x0[:3]) == [5, 6, 7]
    assert (x0[3:] == 0).all() and (l0[3:] == -1).all()
    assert (l0[:3] == x0[:3]).all()
    x2, l2 = windows[2]
    assert list(x2) == [12, 0, 0, 0] and l2.tolist() == [12, -1, -1, -1]
    single = list(iter_doc_windows(split.document(1), block_size=4))
    assert [a.tolist() for a, _ in single] == [a.tolist() for a, _ in windows[1:3]]


def test_evaluate_loss_matches_manual(make_cfg, tmp_path):
    cfg = make_cfg(model={"vocab_size": 128, "max_seq_len": 64})
    torch.manual_seed(0)
    model = Llama(cfg).eval()
    docs = [torch.randint(0, 128, (9,)).tolist(), torch.randint(0, 128, (4,)).tolist()]
    split = _write_split(tmp_path, docs)
    res = evaluate_tokens(model, split, block_size=6, batch_size=2)

    total, cnt = 0.0, 0
    for x, labels in iter_windows(split, block_size=6):
        with torch.no_grad():
            logits, _, _ = model(torch.tensor(x)[None])
        sl = logits[0, :-1].float()
        tl = torch.tensor(labels[1:])
        for j in range(1, 6):
            if tl[j - 1] != -1:
                total += float(F.cross_entropy(sl[j - 1 : j], tl[j - 1 : j].long()))
                cnt += 1
    assert res["n_targets"] == cnt
    assert math.isclose(res["loss"], total / cnt, rel_tol=1e-5)
    assert math.isclose(res["ppl"], math.exp(res["loss"]), rel_tol=1e-9)


def test_tiny_config_eval_ppl_finite(make_cfg, tmp_path):
    cfg = make_cfg(model={"vocab_size": 128, "max_seq_len": 64})
    torch.manual_seed(1)
    model = Llama(cfg).eval()
    split = _write_split(tmp_path, [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
    res = evaluate_tokens(model, split, block_size=16, batch_size=4)
    assert math.isfinite(res["loss"]) and res["ppl"] > 1.0


def test_add_bpb_formula():
    m = add_bpb({"loss": 1.2, "n_targets": 10, "n_windows": 1, "elapsed_s": 0.0, "ppl": 3.32},
                1000, 4000)
    assert m["tokens_per_byte"] == 0.25
    assert math.isclose(m["bpb"], 1.2 / math.log(2) * 0.25)


def test_bins_partition_scored_targets(make_cfg, tmp_path):
    cfg = make_cfg(model={"vocab_size": 128, "max_seq_len": 64})
    torch.manual_seed(0)
    model = Llama(cfg).eval()
    docs = [torch.randint(0, 128, (40,)).tolist(), torch.randint(0, 128, (10,)).tolist()]
    split = _write_split(tmp_path, docs)
    res = evaluate_tokens(model, split, block_size=32, batch_size=2)
    assert [b["lo"] for b in res["bins"]] == [lo for lo, _ in BINS]
    assert sum(b["tokens"] for b in res["bins"]) == res["n_targets"]
    for b in res["bins"]:
        if b["tokens"]:
            assert b["loss"] is not None
        else:
            assert b["loss"] is None


def test_write_report_includes_bins(tmp_path):
    metrics = {
        "loss": 1.5, "ppl": 4.48, "bpb": 0.8, "tokens_in_val": 100, "bytes_in_val": 250,
        "tokens_per_byte": 0.4, "n_targets": 90, "n_windows": 3,
        "bins": [{"lo": 1, "hi": 64, "loss": 2.0, "tokens": 40},
                 {"lo": 65, "hi": 256, "loss": None, "tokens": 0},
                 {"lo": 257, "hi": 512, "loss": 1.1, "tokens": 50}],
    }
    p = tmp_path / "report.md"
    write_report_md(p, {"split": "val"}, metrics)
    txt = p.read_text()
    assert "Per-position loss" in txt and "| 1–64 | 2.0000 | 40 |" in txt
    assert "| 65–256 | — | 0 |" in txt
