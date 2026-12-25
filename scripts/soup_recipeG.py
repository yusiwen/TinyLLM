"""Recipe G checkpoint soups: weight average + dev-only evaluation (PLAN §15.20).

Held-out pairs are never loaded here; soups are scored on pref_dev and sft_dev only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from tinyllm.anchor import load_dev_baseline  # noqa: E402
from tinyllm.reward import (  # noqa: E402
    evaluate_pref_pairs,
    load_pairs,
    load_phase_config,
    load_reward_model,
    pref_metrics,
)
from tinyllm.sft import evaluate_pairs  # noqa: E402
from tinyllm.tokenizer import Tokenizer, sha256_file  # noqa: E402

E3 = "runs/2026-12-25-recipeE-rm-selected/ckpt.pt"
F4 = "runs/2026-12-25-recipeF-rm-selected/ckpt.pt"
D4 = "runs/2026-12-25-recipeD-rm-selected/ckpt.pt"
SOUPS = {
    "s1": [(E3, 0.5), (F4, 0.5)],
    "s2": [(E3, 0.25), (F4, 0.75)],
    "s3": [(E3, 0.75), (F4, 0.25)],
    "s4": [(D4, 1 / 3), (E3, 1 / 3), (F4, 1 / 3)],
}


def average_state_dicts(
    items: list[tuple[dict, float]],
) -> dict:
    """Weighted mean of floating-point tensors; non-floating entries copied from first."""
    keys = list(items[0][0].keys())
    out = {}
    for key in keys:
        first = items[0][0][key]
        if not torch.is_tensor(first) or not first.is_floating_point():
            out[key] = first
            continue
        acc = torch.zeros_like(first, dtype=torch.float64)
        total = 0.0
        for state, weight in items:
            acc += state[key].to(torch.float64) * float(weight)
            total += float(weight)
        out[key] = (acc / total).to(first.dtype)
    return out


def build_soup(paths: list[tuple[str, float]], out_ckpt: Path, mix: dict) -> dict:
    payloads = [torch.load(p, map_location="cpu") for p, _ in paths]
    items = [(pl["model_state_dict"], w) for pl, (_, w) in zip(payloads, paths)]
    averaged = average_state_dicts(items)
    base = dict(payloads[0])
    base["model_state_dict"] = averaged
    base["soup_mix"] = mix
    base["step"] = 0
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(base, out_ckpt)
    return base


def eval_dev(
    ckpt: Path,
    config: str,
    *,
    data_dir: str = "data",
    device: str = "cuda:0",
    baseline_json: str = "runs/2026-12-25-recipeB-baselines/dev_baseline.json",
) -> dict:
    cfg, rcfg = load_phase_config(config, "reward")
    tok = Tokenizer.load(Path(data_dir) / "tok2048.model")
    tok_sha = sha256_file(Path(data_dir) / "tok2048.model")
    dev = torch.device(device)
    model = load_reward_model(cfg, ckpt, device=dev, expected_tokenizer_sha256=tok_sha)
    dev_pairs = load_pairs(Path(rcfg["dev_file"]))
    with torch.no_grad():
        c, r = evaluate_pref_pairs(
            model,
            tok,
            dev_pairs,
            block_size=cfg.train.block_size,
            batch_size=int(rcfg.get("eval_batch_size", 64)),
            device=dev,
        )
    dev_metrics = pref_metrics(c, r, [p["family"] for p in dev_pairs])
    sft_dev_file = Path(rcfg.get("sft_dev_file", "data/processed/sft_dev_100k.jsonl"))
    with torch.no_grad():
        sft_dev = evaluate_pairs(
            model.llama,
            tok,
            load_pairs(sft_dev_file),
            block_size=cfg.train.block_size,
            batch_size=int(rcfg.get("eval_batch_size", 64)),
            device=dev,
        )
    dev_sft_loss = sft_dev["loss"]
    base = float(load_dev_baseline(baseline_json)["s2_dev_sft_pair_loss"])
    ratio = dev_sft_loss / base
    acc_min = float(rcfg.get("dev_accuracy_min", 0.95))
    fam_min = float(rcfg.get("dev_family_min", 0.70))
    ratio_limit = float(rcfg.get("dev_ratio_limit", 1.03))
    eligible = bool(
        dev_metrics["accuracy"] >= acc_min
        and all(v["accuracy"] >= fam_min for v in dev_metrics["families"].values())
        and ratio <= ratio_limit
    )
    return {
        "mode": "soup-dev-only",
        "dev": dev_metrics,
        "dev_sft_loss": dev_sft_loss,
        "dev_sft_loss_ratio": ratio,
        "unfreeze_last_n": 8,
        "anchor_weight": 0.0,
        "eligible": eligible,
        "train_wall_s": 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--config", default="configs/recipeE-rm-e3.yaml")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args(argv)
    runs = Path(args.runs_dir)
    for tag, mix in SOUPS.items():
        out = runs / f"2026-12-25-recipeG-rm-{tag}"
        paths = [(p, w) for p, w in mix]
        build_soup(paths, out / "ckpt.pt", {str(Path(p).parent.name): w for p, w in mix})
        metrics = eval_dev(out / "ckpt.pt", args.config, data_dir=args.data_dir, device=args.device)
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(
            "SOUP_DEV "
            + json.dumps(
                {
                    "tag": tag,
                    "dev_accuracy": metrics["dev"]["accuracy"],
                    "families": {
                        k: round(v["accuracy"], 4)
                        for k, v in metrics["dev"]["families"].items()
                    },
                    "dev_sft_loss_ratio": metrics["dev_sft_loss_ratio"],
                    "eligible": metrics["eligible"],
                }
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
