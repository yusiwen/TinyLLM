#!/usr/bin/env python3
"""Recipe G dev-grid selection (PLAN §15.20). Reads candidate metrics only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

TAGS = ("s1", "s2", "s3", "s4", "g1", "g2", "g3")


def load(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def select(runs: Path) -> dict:
    out: dict = {}
    rows = []
    for tag in TAGS:
        m = load(runs / f"2026-12-25-recipeG-rm-{tag}" / "metrics.json")
        out[tag] = None if m is None else {
            "dev_accuracy": m["dev"]["accuracy"],
            "families": {f: v["accuracy"] for f, v in m["dev"]["families"].items()},
            "dev_sft_loss": m.get("dev_sft_loss"),
            "dev_sft_loss_ratio": m.get("dev_sft_loss_ratio"),
            "unfreeze_last_n": m.get("unfreeze_last_n"),
            "anchor_weight": m.get("anchor_weight"),
            "eligible": bool(m.get("eligible")),
            "train_wall_s": m.get("train_wall_s"),
        }
        if m is not None:
            rows.append((tag, m))
    eligible = [(t, m) for t, m in rows if m.get("eligible")]
    if eligible:
        eligible.sort(
            key=lambda tm: (
                tm[1]["dev"]["accuracy"],
                -(
                    tm[1].get("dev_sft_loss_ratio")
                    if tm[1].get("dev_sft_loss_ratio") is not None
                    else 1e9
                ),
            ),
            reverse=True,
        )
        out["selected"] = eligible[0][0]
    else:
        out["selected"] = None
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--out", default="runs/2026-12-25-recipeG-selection.json")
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
