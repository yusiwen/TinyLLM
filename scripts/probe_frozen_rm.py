#!/usr/bin/env python3
"""Dev-only frozen-feature + S2-NLL combination probe (diagnostic, no held-out read).

Combines the selected Recipe C frozen-head RM (H2) pairwise margin with the
non-learned S2 mean-response-NLL margin on `pref_dev.jsonl`. A 5-fold
cross-validated 1-D grid over the combination weight estimates whether a
frozen-feature + NLL reward can approach the pre-registered RM bar before any
backbone unfreezing is attempted. Held-out is never loaded here.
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

from tinyllm.reward import (  # noqa: E402
    evaluate_pref_pairs,
    load_pairs,
    load_phase_config,
    load_reward_model,
    pref_metrics,
)
from tinyllm.tokenizer import Tokenizer, sha256_file  # noqa: E402


def best_w(m1: np.ndarray, m2: np.ndarray, idx: np.ndarray) -> float:
    """Pick the grid weight maximizing pairwise accuracy on the given rows."""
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
    ap.add_argument("--config", default="configs/recipeC-reward-h2.yaml")
    ap.add_argument("--ckpt", default="runs/2026-12-25-recipeC-rm-selected/ckpt.pt")
    ap.add_argument("--dev-file", default="data/processed/pref_dev.jsonl")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="runs/2026-12-25-frozen-rm-probe/probe.json")
    ap.add_argument("--report", default="reports/2026-12-25-frozen-rm-probe.md")
    args = ap.parse_args(argv)

    dev_path = Path(args.dev_file)
    assert "heldout" not in str(dev_path).lower(), "probe is dev-only"
    pairs = load_pairs(dev_path)
    families = [p["family"] for p in pairs]
    device = torch.device(args.device)

    cfg, _ = load_phase_config(args.config, "reward")
    tok = Tokenizer.load(ROOT / "data" / "tok2048.model")
    rm = load_reward_model(cfg, ROOT / args.ckpt, device=device)
    rm.eval()

    with torch.no_grad():
        h_c, h_r = evaluate_pref_pairs(
            rm, tok, pairs, block_size=cfg.train.block_size, batch_size=64, device=device
        )
        n_c, n_r = evaluate_pref_pairs(
            rm.llama,
            tok,
            pairs,
            block_size=cfg.train.block_size,
            batch_size=64,
            device=device,
            is_reward=False,
        )
    m1 = (h_c - h_r).astype(np.float64)
    m2 = (n_c - n_r).astype(np.float64)
    s1 = m1 / max(m1.std(), 1e-12)
    s2 = m2 / max(m2.std(), 1e-12)

    # 5-fold CV over dev rows; folds are deterministic and use only dev labels
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(pairs))
    folds = np.array_split(perm, 5)
    cv_pred = np.zeros(len(pairs), dtype=np.float64)
    fold_ws = []
    for k in range(5):
        test_idx = folds[k]
        train_idx = np.concatenate([folds[j] for j in range(5) if j != k])
        w = best_w(s1, s2, train_idx)
        fold_ws.append(w)
        cv_pred[test_idx] = s1[test_idx] + w * s2[test_idx]

    def combo_metrics(pred: np.ndarray) -> dict:
        return pref_metrics(pred, np.zeros_like(pred), families)

    cv_m = combo_metrics(cv_pred)
    # full-dev fitted weight (optimistic; reported for reference only)
    w_full = best_w(s1, s2, np.arange(len(pairs)))
    full_m = combo_metrics(s1 + w_full * s2)
    h2_m = pref_metrics(h_c, h_r, families)
    nll_m = pref_metrics(n_c, n_r, families)

    result = {
        "mode": "dev-only-frozen-rm-probe",
        "dev_file": str(dev_path),
        "dev_file_sha256": sha256_file(dev_path),
        "pairs": len(pairs),
        "checkpoint": str(args.ckpt),
        "checkpoint_sha256": sha256_file(ROOT / args.ckpt),
        "heldout_read": False,
        "h2": h2_m,
        "s2_mean_nll": nll_m,
        "combo_cv": {
            "accuracy": cv_m["accuracy"],
            "families": cv_m["families"],
            "fold_weights": fold_ws,
            "note": "5-fold CV on dev; weight chosen on 4 folds, scored on the held-out fold",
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
            "note": "RM bar is held-out; this probe reads no held-out and "
            "only checks whether dev can approach the target",
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    def fam_line(m: dict) -> str:
        return ", ".join(f"{k} {v['accuracy']:.4f}" for k, v in m["families"].items())

    lines = [
        "# Dev-only probe: frozen H2 reward + S2 mean-NLL combination",
        "",
        f"- dev file: `{dev_path}` ({len(pairs)} pairs, sha256 `{result['dev_file_sha256']}`)",
        f"- checkpoint: `{args.ckpt}` (H2 frozen last+mean MLP, "
        f"sha256 `{result['checkpoint_sha256']}`)",
        "- held-out read: **no** (dev only); this is a diagnostic, not a new pre-registered arm",
        "- bar reference: held-out RM bar needs ≥ best baseline 0.9235 + 0.05 = **0.9735**",
        "",
        "| score | dev accuracy | families |",
        "|---|---|---|",
        f"| H2 frozen head | {h2_m['accuracy']:.4f} | {fam_line(h2_m)} |",
        f"| S2 mean NLL | {nll_m['accuracy']:.4f} | {fam_line(nll_m)} |",
        f"| H2 + w·NLL (5-fold CV) | **{cv_m['accuracy']:.4f}** | {fam_line(cv_m)} |",
        f"| H2 + w·NLL (full-dev fit, optimistic) | {full_m['accuracy']:.4f} | "
        f"{fam_line(full_m)} |",
        "",
        f"CV fold weights: {fold_ws}; full-dev best w = {w_full} "
        "(margins standardized by their dev std).",
        "",
        "Reading: if the CV combination stays well below 0.9735 (and cannot fix "
        "`swap_last_two`/`wrong_story` together), a frozen-only RM is not a credible route and "
        "Recipe D must unfreeze part of the backbone with an SFT anchor.",
    ]
    rep = Path(args.report)
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "h2": h2_m["accuracy"],
                "nll": nll_m["accuracy"],
                "combo_cv": cv_m["accuracy"],
                "combo_full": full_m["accuracy"],
                "w_full": w_full,
                "fold_ws": fold_ws,
            },
            indent=2,
        )
    )
    print("REPORT", rep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
