#!/usr/bin/env python3
"""Recipe B P3.0 diagnostic and S2 dev baseline (PLAN §15.15).

No training: score the SFT dev split (`sft_dev_100k.jsonl`, 1,000 pairs) with
S2, the Phase 3 DPO checkpoint and the Phase 3 GRPO checkpoint, and split the
masked response-token CE into response-position bins plus the closing-EOS loss.
Also records the S2 dev pair loss that Recipe B candidate selection uses.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tinyllm.anchor import validate_sft_file  # noqa: E402
from tinyllm.model import Llama  # noqa: E402
from tinyllm.reward import load_pairs, load_phase_config  # noqa: E402
from tinyllm.sft import evaluate_pairs, make_example, turn_ids  # noqa: E402
from tinyllm.tokenizer import Tokenizer, sha256_file  # noqa: E402
from tinyllm.train import (  # noqa: E402
    configure_device_fallbacks,
    init_from_checkpoint,
    load_checkpoint,
)

BINS = ((0, 31), (32, 63), (64, 127), (128, 255), (256, 511))


@torch.no_grad()
def score_pairs(
    model: Llama,
    tok: Tokenizer,
    pairs: list[dict],
    *,
    block_size: int,
    batch_size: int,
    device: torch.device,
) -> dict:
    model.eval()
    bin_sum = [0.0] * len(BINS)
    bin_cnt = [0] * len(BINS)
    eos_sum, eos_cnt = 0.0, 0
    total_sum, total_cnt = 0.0, 0
    lengths: list[int] = []
    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start : start + batch_size]
        xs, ls, metas = [], [], []
        for p in chunk:
            x, labels = make_example(tok, p["question"], p["story"], block_size)
            p_ids, r_ids = turn_ids(tok, p["question"], p["story"])
            xs.append(x)
            ls.append(labels)
            metas.append((len(p_ids), len(r_ids)))
            lengths.append(len(r_ids))
        x = torch.tensor(np.stack(xs), device=device)
        labels = torch.tensor(np.stack(ls), device=device)
        logits, _, _ = model(x)
        shift_logits = logits[:, :-1].float()
        shift_labels = labels[:, 1:]
        vocab = shift_logits.shape[-1]
        valid = shift_labels != -1
        safe = torch.where(valid, shift_labels, torch.zeros_like(shift_labels))
        ce = F.cross_entropy(
            shift_logits.reshape(-1, vocab), safe.reshape(-1), reduction="none"
        ).reshape(shift_labels.shape)
        ce_np = ce.cpu().numpy()
        valid_np = valid.cpu().numpy()
        for row, (n_prompt, r_len) in enumerate(metas):
            idx = np.nonzero(valid_np[row])[0]
            vals = ce_np[row, idx]
            rel = idx - (n_prompt - 1)
            total_sum += float(vals.sum())
            total_cnt += len(vals)
            for j, (lo, hi) in enumerate(BINS):
                m = (rel >= lo) & (rel <= hi)
                if m.any():
                    bin_sum[j] += float(vals[m].sum())
                    bin_cnt[j] += int(m.sum())
            em = rel == (r_len - 1)
            if em.any():
                eos_sum += float(vals[em].sum())
                eos_cnt += int(em.sum())
    return {
        "loss": total_sum / total_cnt if total_cnt else float("nan"),
        "scored_tokens": total_cnt,
        "pairs": len(pairs),
        "eos_loss": eos_sum / eos_cnt if eos_cnt else float("nan"),
        "eos_tokens": eos_cnt,
        "mean_response_tokens": float(np.mean(lengths)) if lengths else float("nan"),
        "bins": [
            {
                "lo": BINS[j][0],
                "hi": BINS[j][1],
                "loss": (bin_sum[j] / bin_cnt[j]) if bin_cnt[j] else None,
                "tokens": bin_cnt[j],
            }
            for j in range(len(BINS))
        ],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--config", default="configs/dpo-d26m-pref.yaml")
    ap.add_argument("--s2", default="runs/2026-12-24-sft-d26m-2b-100k/ckpt.pt")
    ap.add_argument("--dpo", default="runs/2026-12-25-dpo-d26m-pref/ckpt.pt")
    ap.add_argument("--grpo", default="runs/2026-12-25-grpo-d26m-rlvr/ckpt.pt")
    ap.add_argument("--baseline-out", default="runs/2026-12-25-recipeB-baselines/dev_baseline.json")
    ap.add_argument("--report", default="reports/2026-12-25-recipeB-diagnostic.md")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    data_dir = Path(args.data_dir)
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tok = Tokenizer.load(data_dir / "tok2048.model")
    tok_sha = sha256_file(data_dir / "tok2048.model")
    cfg, _ = load_phase_config(args.config, "dpo")
    dev_path = Path("data/processed/sft_dev_100k.jsonl")
    info = validate_sft_file(manifest, "dev", dev_path)
    dev_sha = sha256_file(dev_path)
    if dev_sha != info["sha256"]:
        raise SystemExit(f"{dev_path}: sha256 differs from manifest")
    pairs = load_pairs(dev_path)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    print(f"SDPA_BACKEND {configure_device_fallbacks(device)}", flush=True)

    models = {
        "S2": args.s2,
        "DPO": args.dpo,
        "GRPO": args.grpo,
    }
    results: dict[str, dict] = {}
    for name, path in models.items():
        p = Path(path)
        if not p.exists():
            raise SystemExit(f"checkpoint missing: {p}")
        model = Llama(cfg).to(device)
        init_from_checkpoint(
            model, load_checkpoint(p, map_location="cpu"), expected_tokenizer_sha256=tok_sha
        )
        res = score_pairs(
            model,
            tok,
            pairs,
            block_size=cfg.train.block_size,
            batch_size=64,
            device=device,
        )
        if name == "S2":
            cross = evaluate_pairs(
                model,
                tok,
                pairs,
                block_size=cfg.train.block_size,
                batch_size=64,
                device=device,
            )
            if abs(cross["loss"] - res["loss"]) > 1e-4:
                raise AssertionError(
                    f"S2 diagnostic loss {res['loss']} != evaluate_pairs {cross['loss']}"
                )
            res["evaluate_pairs_loss"] = cross["loss"]
            res["scored_tokens_check"] = cross["n_targets"]
        results[name] = res

    baseline = {
        "file": str(dev_path),
        "sha256": dev_sha,
        "pairs": len(pairs),
        "scored_tokens": results["S2"]["scored_tokens"],
        "s2_dev_sft_pair_loss": results["S2"]["loss"],
        "s2_evaluate_pairs_loss": results["S2"]["evaluate_pairs_loss"],
        "config": args.config,
        "tokenizer_sha256": tok_sha,
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    }
    bout = Path(args.baseline_out)
    bout.parent.mkdir(parents=True, exist_ok=True)
    bout.write_text(json.dumps(baseline, indent=2), encoding="utf-8")
    (bout.parent / "diagnostic.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = [
        "# Recipe B P3.0 diagnostic — where the SFT dev loss moved",
        "",
        f"SFT dev split: `{dev_path}` ({len(pairs)} pairs, sha256 `{dev_sha}`; "
        f"S2 loss **{results['S2']['loss']:.6f}**). No training; descriptive only "
        "(PLAN §15.15). Response-position bins count response targets from the "
        "first response token; EOS is the closing response token.",
        "",
        "| model | overall loss | Δ vs S2 | EOS loss | mean response tokens |",
        "|---|---|---|---|---|",
    ]
    for name in ("S2", "DPO", "GRPO"):
        r = results[name]
        d = r["loss"] - results["S2"]["loss"]
        lines.append(
            f"| {name} | {r['loss']:.6f} | {d:+.6f} | {r['eos_loss']:.6f} | "
            f"{r['mean_response_tokens']:.1f} |"
        )
    lines += ["", "## Response-position bins", ""]
    for name in ("S2", "DPO", "GRPO"):
        r = results[name]
        lines.append(f"### {name}")
        lines.append("")
        lines.append("| response position | tokens | loss |")
        lines.append("|---|---|---|")
        for b in r["bins"]:
            loss = "—" if b["loss"] is None else f"{b['loss']:.6f}"
            lines.append(f"| {b['lo']}–{b['hi']} | {b['tokens']} | {loss} |")
        lines.append("")
    rp = Path(args.report)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({k: round(v["loss"], 6) for k, v in results.items()}))
    print(f"BASELINE {bout}")
    print(f"REPORT {rp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
