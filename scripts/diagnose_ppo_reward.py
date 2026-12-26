#!/usr/bin/env python3
"""Recipe L L0 — PPO reward-alignment diagnostic on RLVR dev (PLAN §15.25).

No optimizer and no training. Generates one sampled completion per selected
`rlvr_dev.jsonl` prompt with S2, scores it with the K4 reward model, and compares
the RM score with the true verifier pass and completion length. Never loads any
held-out split.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from tinyllm.grpo import rollout_group  # noqa: E402
from tinyllm.model import Llama  # noqa: E402
from tinyllm.ppo import _collate  # noqa: E402
from tinyllm.reward import load_phase_config, load_reward_model  # noqa: E402
from tinyllm.tokenizer import Tokenizer, sha256_file  # noqa: E402
from tinyllm.train import init_from_checkpoint, load_checkpoint, seed_everything  # noqa: E402
from tinyllm.verify import distinct_ngram_ratio, verify  # noqa: E402


def _rankdata(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    sorted_a = a[order]
    ranks = np.empty(len(a), dtype=np.float64)
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def _pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 2:
        return None
    return _pearson(_rankdata(x), _rankdata(y))


def _summary(items: list[dict]) -> dict:
    rm = np.array([r["rm_score"] for r in items], dtype=np.float64)
    passed = np.array([1.0 if r["pass"] else 0.0 for r in items], dtype=np.float64)
    length = np.array([r["tokens"] for r in items], dtype=np.float64)
    ngram = np.array([r["distinct_4gram"] for r in items], dtype=np.float64)
    q = np.quantile(rm, [0.25, 0.5, 0.75]).tolist()
    low = rm <= q[0]
    high = rm >= q[2]
    out = {
        "n": len(items),
        "pass_rate": float(passed.mean()),
        "rm_mean": float(rm.mean()),
        "rm_std": float(rm.std()),
        "rm_quantiles_25_50_75": q,
        "rm_min": float(rm.min()),
        "rm_max": float(rm.max()),
        "mean_rm_pass": float(rm[passed == 1].mean()) if passed.sum() else None,
        "mean_rm_fail": float(rm[passed == 0].mean()) if (passed == 0).sum() else None,
        "mean_rm_pass_minus_fail": (
            float(rm[passed == 1].mean() - rm[passed == 0].mean())
            if passed.sum() and (passed == 0).sum()
            else None
        ),
        "pass_rate_low_rm_quartile": float(passed[low].mean()) if low.any() else None,
        "pass_rate_high_rm_quartile": float(passed[high].mean()) if high.any() else None,
        "pearson_rm_pass": _pearson(rm, passed),
        "spearman_rm_pass": _spearman(rm, passed),
        "spearman_rm_length": _spearman(rm, length),
        "pearson_rm_length": _pearson(rm, length),
        "mean_tokens": float(length.mean()),
        "max_tokens": int(length.max()),
        "fraction_at_max_tokens": float((length >= 192).mean()),
        "mean_distinct_4gram": float(ngram.mean()),
        "fraction_4gram_below_0.80": float((ngram < 0.80).mean()),
    }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/recipeK-ppo.yaml")
    ap.add_argument("--init-from", default="runs/2026-12-24-sft-d26m-2b-100k/ckpt.pt")
    ap.add_argument("--reward-ckpt", default="runs/2026-12-25-recipeK-rm-selected/ckpt.pt")
    ap.add_argument("--prompts", default="data/processed/rlvr_dev.jsonl")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default="runs/2026-12-25-recipeL-l0/diagnose.json")
    args = ap.parse_args(argv)

    cfg, pcfg = load_phase_config(Path(args.config), "ppo")
    data_dir = ROOT / "data"
    tok = Tokenizer.load(data_dir / "tok2048.model")
    tok_sha = sha256_file(data_dir / "tok2048.model")
    device = torch.device(args.device)
    seed_everything(args.seed)
    policy = Llama(cfg).to(device)
    init_from_checkpoint(
        policy,
        load_checkpoint(Path(args.init_from), map_location="cpu"),
        expected_tokenizer_sha256=tok_sha,
    )
    policy.eval()
    reward_model = load_reward_model(
        cfg, Path(args.reward_ckpt), device=device, expected_tokenizer_sha256=tok_sha
    )
    reward_model.eval()
    for p in reward_model.parameters():
        p.requires_grad_(False)

    raw = [json.loads(line) for line in open(ROOT / args.prompts, encoding="utf-8")]
    by_fam: dict[str, list[dict]] = defaultdict(list)
    for r in raw:
        by_fam[r["family"]].append(r)
    fams = sorted(by_fam)
    per_fam = max(1, args.n // len(fams))
    selected: list[dict] = []
    for fam in fams:
        selected.extend(by_fam[fam][:per_fam])
    selected = selected[: args.n]

    records = []
    for i, item in enumerate(selected):
        p_ids, comps, texts = rollout_group(
            policy,
            tok,
            item["prompt"],
            group_size=1,
            max_new_tokens=192,
            temperature=0.9,
            top_p=0.95,
            device=device,
            seed=args.seed + i,
        )
        records.append(
            {
                "item": item,
                "prompt_ids": p_ids,
                "completion_ids": comps[0],
                "text": texts[0],
            }
        )
    x, labels = _collate(records)
    x, labels = x.to(device), labels.to(device)
    with torch.no_grad():
        rm_scores = reward_model.score(x, labels).detach().cpu().numpy()
    rows = []
    for i, rec in enumerate(records):
        item = rec["item"]
        text = rec["text"]
        passed, breakdown = verify(text, item["checks"], tok=tok)
        rows.append(
            {
                "id": item.get("id"),
                "family": item["family"],
                "prompt": item["prompt"],
                "rm_score": float(rm_scores[i]),
                "pass": bool(passed),
                "checks": breakdown,
                "tokens": len(rec["completion_ids"]),
                "distinct_4gram": float(distinct_ngram_ratio(text, 4)),
                "text_head": text[:160],
            }
        )
    summary = _summary(rows)
    per_family = {}
    for fam in fams:
        fs = [r for r in rows if r["family"] == fam]
        if fs:
            per_family[fam] = _summary(fs)
    decision = {
        "rule": (
            "mismatched if spearman_rm_pass < 0.20 or mean_rm_pass <= mean_rm_fail "
            "or spearman_rm_length > 0.50"
        ),
        "mismatched": bool(
            (summary["spearman_rm_pass"] is not None and summary["spearman_rm_pass"] < 0.20)
            or (
                summary["mean_rm_pass"] is not None
                and summary["mean_rm_fail"] is not None
                and summary["mean_rm_pass"] <= summary["mean_rm_fail"]
            )
            or (
                summary["spearman_rm_length"] is not None
                and summary["spearman_rm_length"] > 0.50
            )
        ),
    }
    result = {
        "split": str(args.prompts),
        "heldout_read": False,
        "n_prompts": len(rows),
        "device": str(device),
        "dtype": "bf16 autocast, fp32 score",
        "torch": torch.__version__,
        "config": args.config,
        "init_from": args.init_from,
        "reward_ckpt": args.reward_ckpt,
        "reward_ckpt_sha256": sha256_file(Path(args.reward_ckpt)),
        "prompts_sha256": sha256_file(ROOT / args.prompts),
        "seed": args.seed,
        "summary": summary,
        "decision": decision,
        "per_family": per_family,
        "rows": rows,
    }
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("L0_SUMMARY " + json.dumps({"summary": summary, "decision": decision}))
    print(f"L0_OUT {outp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
