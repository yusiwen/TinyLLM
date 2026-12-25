#!/usr/bin/env python3
"""Recipe B dev-grid selection (PLAN §15.15). Reads candidate metrics only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--out", default="runs/2026-12-25-recipeB-selection.json")
    args = ap.parse_args(argv)
    runs = Path(args.runs_dir)
    out: dict = {"rm": {}, "dpo": {}, "grpo": {}}

    rm = []
    for tag in ("r1", "r2"):
        m = load(runs / f"2026-12-25-recipeB-reward-{tag}" / "metrics.json")
        out["rm"][tag] = None if m is None else {
            "dev_accuracy": m["dev"]["accuracy"],
            "families": {f: v["accuracy"] for f, v in m["dev"]["families"].items()},
            "eligible": bool(m.get("eligible")),
            "train_wall_s": m.get("train_wall_s"),
        }
        if m is not None:
            rm.append((tag, m))
    elig_rm = [(t, m) for t, m in rm if m.get("eligible")]
    if elig_rm:
        elig_rm.sort(key=lambda tm: tm[1]["dev"]["accuracy"], reverse=True)
        out["rm"]["selected"] = elig_rm[0][0]
    else:
        out["rm"]["selected"] = None

    dpo = []
    for tag in ("d1", "d2", "d3", "d4"):
        m = load(runs / f"2026-12-25-recipeB-dpo-{tag}" / "metrics.json")
        out["dpo"][tag] = None if m is None else {
            "dev_implicit_acc": m["dev"]["implicit_accuracy"],
            "dev_sft_loss": m["dev_sft_loss"],
            "dev_sft_loss_ratio": m["dev_sft_loss_ratio"],
            "eligible": bool(m.get("eligible")),
            "train_wall_s": m.get("train_wall_s"),
        }
        if m is not None:
            dpo.append((tag, m))
    elig_dpo = [(t, m) for t, m in dpo if m.get("eligible")]
    if elig_dpo:
        elig_dpo.sort(
            key=lambda tm: (
                tm[1]["dev"]["implicit_accuracy"],
                -tm[1]["dev_sft_loss_ratio"],
            ),
            reverse=True,
        )
        out["dpo"]["selected"] = elig_dpo[0][0]
    else:
        out["dpo"]["selected"] = None

    grpo = []
    for tag in ("g1", "g2", "g3", "g4"):
        m = load(runs / f"2026-12-25-recipeB-grpo-{tag}" / "metrics.json")
        out["grpo"][tag] = None if m is None else {
            "dev_greedy": {f: v["pass_rate"] for f, v in m["dev_greedy"]["families"].items()},
            "mean_active_pass": m["mean_active_pass"],
            "improved_families": m["improved_families"],
            "dev_sft_loss": m["dev_sft_loss"],
            "dev_sft_loss_ratio": m["dev_sft_loss_ratio"],
            "eligible": bool(m.get("eligible")),
            "train_wall_s": m.get("train_wall_s"),
        }
        if m is not None:
            grpo.append((tag, m))
    elig_grpo = [(t, m) for t, m in grpo if m.get("eligible")]
    if elig_grpo:
        elig_grpo.sort(
            key=lambda tm: (
                tm[1]["mean_active_pass"],
                -tm[1]["dev_sft_loss_ratio"],
            ),
            reverse=True,
        )
        out["grpo"]["selected"] = elig_grpo[0][0]
    else:
        out["grpo"]["selected"] = None

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"SELECTION {outp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
