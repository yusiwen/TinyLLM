#!/usr/bin/env python3
"""Dev-only Recipe I4 probe: G1 RM margin + frozen S2 mean-NLL margin.

Diagnostic only; held-out is never loaded. The G1 RM is loaded from the Recipe G
selected checkpoint; the S2 mean-NLL feature comes from the frozen S2 SFT
checkpoint (not from G1's fine-tuned backbone), evaluated on `pref_dev.jsonl`.
A 5-fold cross-validated 1-D grid over the combination weight estimates whether
the score-level combination can push dev toward the 0.9735 held-out bar.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tinyllm.model import Llama  # noqa: E402
from tinyllm.reward import (  # noqa: E402
    evaluate_pref_pairs,
    load_pairs,
    load_phase_config,
    load_reward_model,
    pref_metrics,
)
from tinyllm.tokenizer import Tokenizer, sha256_file  # noqa: E402
from tinyllm.train import (  # noqa: E402
    configure_device_fallbacks,
    init_from_checkpoint,
    load_checkpoint,
)


def best_w(m1: np.ndarray, m2: np.ndarray, idx: np.ndarray) -> float:
    ws = [round(-3.0 + 0.1 * i, 2) for i in range(61)] + [-10.0, -5.0, 5.0, 10.0]
    best, best_acc = 0.0, -1.0
    for w in ws:
        pred = m1[idx] + w * m2[idx]
        acc = ((pred > 0).astype(np.float64) + 0.5 * (pred == 0)).mean()
        if acc > best_acc + 1e-12 or (abs(acc - best_acc) < 1e-12 and abs(w) < abs(best)):
            best, best_acc = w, float(acc)
    return best


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/recipeG-rm-g1.yaml")
    ap.add_argument("--ckpt", default="runs/2026-12-25-recipeG-rm-selected/ckpt.pt")
    ap.add_argument(
        "--s2-ckpt", default="runs/2026-12-24-sft-d26m-2b-100k/ckpt.pt"
    )
    ap.add_argument("--dev-file", default="data/processed/pref_dev.jsonl")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="runs/2026-12-25-recipeI4-probe/probe.json")
    ap.add_argument("--report", default="reports/2026-12-25-recipeI4-probe.md")
    args = ap.parse_args(argv)

    dev_path = Path(args.dev_file)
    assert "heldout" not in str(dev_path).lower(), "probe is dev-only"
    pairs = load_pairs(dev_path)
    families = [p["family"] for p in pairs]
    device = torch.device(args.device)
    print(f"SDPA_BACKEND {configure_device_fallbacks(device)}", flush=True)

    cfg, _ = load_phase_config(args.config, "reward")
    tok = Tokenizer.load(ROOT / "data" / "tok2048.model")
    tok_sha = sha256_file(ROOT / "data" / "tok2048.model")

    rm = load_reward_model(cfg, ROOT / args.ckpt, device=device)
    rm.eval()
    s2 = Llama(cfg).to(device)
    init_from_checkpoint(
        s2,
        load_checkpoint(ROOT / args.s2_ckpt, map_location="cpu"),
        expected_tokenizer_sha256=tok_sha,
    )
    s2.eval()

    with torch.no_grad():
        g_c, g_r = evaluate_pref_pairs(
            rm, tok, pairs, block_size=cfg.train.block_size, batch_size=64, device=device
        )
        n_c, n_r = evaluate_pref_pairs(
            s2,
            tok,
            pairs,
            block_size=cfg.train.block_size,
            batch_size=64,
            device=device,
            is_reward=False,
        )
    m1 = (g_c - g_r).astype(np.float64)
    m2 = (n_c - n_r).astype(np.float64)
    s1 = m1 / max(m1.std(), 1e-12)
    s2z = m2 / max(m2.std(), 1e-12)

    rng = np.random.default_rng(0)
    perm = rng.permutation(len(pairs))
    folds = np.array_split(perm, 5)
    cv_pred = np.zeros(len(pairs), dtype=np.float64)
    fold_ws = []
    for k in range(5):
        test_idx = folds[k]
        train_idx = np.concatenate([folds[j] for j in range(5) if j != k])
        w = best_w(s1, s2z, train_idx)
        fold_ws.append(w)
        cv_pred[test_idx] = s1[test_idx] + w * s2z[test_idx]

    def combo_metrics(pred: np.ndarray) -> dict:
        return pref_metrics(pred, np.zeros_like(pred), families)

    cv_m = combo_metrics(cv_pred)
    w_full = best_w(s1, s2z, np.arange(len(pairs)))
    full_m = combo_metrics(s1 + w_full * s2z)
    g1_m = pref_metrics(g_c, g_r, families)
    nll_m = pref_metrics(n_c, n_r, families)

    result = {
        "mode": "dev-only-recipeI4-probe",
        "dev_file": str(dev_path),
        "dev_file_sha256": sha256_file(dev_path),
        "pairs": len(pairs),
        "checkpoint": str(args.ckpt),
        "checkpoint_sha256": sha256_file(ROOT / args.ckpt),
        "s2_checkpoint": str(args.s2_ckpt),
        "s2_checkpoint_sha256": sha256_file(ROOT / args.s2_ckpt),
        "heldout_read": False,
        "g1": g1_m,
        "s2_mean_nll": nll_m,
        "combo_cv": {
            "accuracy": cv_m["accuracy"],
            "families": cv_m["families"],
            "fold_weights": fold_ws,
            "note": "5-fold CV on dev; weight chosen on 4 folds, scored on held-out fold",
        },
        "combo_full_dev_fit": {
            "accuracy": full_m["accuracy"],
            "families": full_m["families"],
            "best_w": w_full,
            "note": "in-sample on all dev pairs; optimistic reference only",
        },
        "bar_reference": {
            "best_baseline_heldout": 0.9235,
            "required_heldout_ge": 0.9735,
            "note": "RM bar is held-out; this probe reads no held-out",
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    def fam_line(m: dict) -> str:
        return ", ".join(f"{k} {v['accuracy']:.4f}" for k, v in m["families"].items())

    lines = [
        "# Dev-only probe: Recipe I4 G1 RM + frozen S2 mean-NLL combination",
        "",
        f"- dev file: `{dev_path}` ({len(pairs)} pairs, sha256 `{result['dev_file_sha256']}`)",
        f"- RM checkpoint: `{args.ckpt}` (G1 linear last, sha256 `{result['checkpoint_sha256']}`)",
        f"- S2 NLL checkpoint: `{args.s2_ckpt}` (frozen S2, "
        f"sha256 `{result['s2_checkpoint_sha256']}`)",
        "- held-out read: **no** (dev only); this is a diagnostic, not a new pre-registered arm",
        "- bar reference: held-out RM bar needs ≥ best baseline 0.9235 + 0.05 = **0.9735**",
        "",
        "| score | dev accuracy | families |",
        "|---|---|---|",
        f"| G1 RM | {g1_m['accuracy']:.4f} | {fam_line(g1_m)} |",
        f"| S2 mean NLL | {nll_m['accuracy']:.4f} | {fam_line(nll_m)} |",
        f"| G1 + w·NLL (5-fold CV) | **{cv_m['accuracy']:.4f}** | {fam_line(cv_m)} |",
        f"| G1 + w·NLL (full-dev fit, optimistic) | {full_m['accuracy']:.4f} | "
        f"{fam_line(full_m)} |",
        "",
        f"CV fold weights: {fold_ws}; full-dev best w = {w_full} "
        "(margins standardized by their dev std).",
    ]
    rep = Path(args.report)
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "g1": g1_m["accuracy"],
                "nll": nll_m["accuracy"],
                "combo_cv": cv_m["accuracy"],
                "combo_full": full_m["accuracy"],
                "w_full": w_full,
                "fold_ws": fold_ws,
                "cv_families": {k: round(v["accuracy"], 4) for k, v in cv_m["families"].items()},
            },
            indent=2,
        )
    )
    print("REPORT", rep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
