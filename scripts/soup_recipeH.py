"""Recipe H final RM soups: G1 interpolated with Phase 3 RM and F4 (PLAN §15.21).

Dev-only scoring; held-out pairs are never loaded here.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
for p in (ROOT, SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import soup_recipeG as sg  # noqa: E402

G1 = "runs/2026-12-25-recipeG-rm-selected/ckpt.pt"
F4 = "runs/2026-12-25-recipeF-rm-selected/ckpt.pt"
P3 = "runs/2026-12-25-reward-d26m-pref/ckpt.pt"
SOUPS = {
    "h1": [(G1, 0.95), (P3, 0.05)],
    "h2": [(G1, 0.90), (P3, 0.10)],
    "h3": [(G1, 0.85), (P3, 0.15)],
    "h4": [(G1, 0.80), (P3, 0.20)],
    "h5": [(G1, 0.50), (F4, 0.50)],
    "h6": [(G1, 0.75), (F4, 0.25)],
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--config", default="configs/recipeG-rm-g1.yaml")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args(argv)
    runs = Path(args.runs_dir)
    for tag, paths in SOUPS.items():
        out = runs / f"2026-12-25-recipeH-rm-{tag}"
        mix = {Path(p).parent.name: w for p, w in paths}
        sg.build_soup(paths, out / "ckpt.pt", mix)
        metrics = sg.eval_dev(
            out / "ckpt.pt", args.config, data_dir=args.data_dir, device=args.device
        )
        metrics["mix"] = mix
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
