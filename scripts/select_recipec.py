#!/usr/bin/env python3
"""Recipe C dev-grid selection (PLAN §15.16). Reads candidate metrics only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

RM_TAGS = ("h1", "h2", "h3")
GRPO_TAGS = ("cg1", "cg2", "cg3", "cg4")


def load(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def select(runs: Path) -> dict:
    out: dict = {"rm": {}, "grpo": {}}

    rm = []
    for tag in RM_TAGS:
        m = load(runs / f"2026-12-25-recipeC-rm-{tag}" / "metrics.json")
        out["rm"][tag] = None if m is None else {
            "dev_accuracy": m["dev"]["accuracy"],
            "dev_margin": m["dev"].get("margin_mean"),
            "families": {f: v["accuracy"] for f, v in m["dev"]["families"].items()},
            "head_type": (m.get("reward_head") or {}).get("head_type"),
            "pool": (m.get("reward_head") or {}).get("pool"),
            "head_hidden": (m.get("reward_head") or {}).get("head_hidden"),
            "eligible": bool(m.get("eligible")),
            "train_wall_s": m.get("train_wall_s"),
        }
        if m is not None:
            rm.append((tag, m))
    elig_rm = [(t, m) for t, m in rm if m.get("eligible")]
    if elig_rm:
        elig_rm.sort(
            key=lambda tm: (tm[1]["dev"]["accuracy"], tm[1]["dev"].get("margin_mean", 0.0)),
            reverse=True,
        )
        out["rm"]["selected"] = elig_rm[0][0]
    else:
        out["rm"]["selected"] = None

    grpo = []
    for tag in GRPO_TAGS:
        m = load(runs / f"2026-12-25-recipeC-grpo-{tag}" / "metrics.json")
        out["grpo"][tag] = None if m is None else {
            "dev_greedy": {f: v["pass_rate"] for f, v in m["dev_greedy"]["families"].items()},
            "mean_active_pass": m["mean_active_pass"],
            "improved_families": m["improved_families"],
            "dev_sft_loss": m["dev_sft_loss"],
            "dev_sft_loss_ratio": m["dev_sft_loss_ratio"],
            "dev_ratio_limit": m.get("dev_ratio_limit"),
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
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--out", default="runs/2026-12-25-recipeC-selection.json")
    args = ap.parse_args(argv)
    out = select(Path(args.runs_dir))
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"SELECTION {outp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
