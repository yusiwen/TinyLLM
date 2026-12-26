#!/usr/bin/env python3
"""Recipe K dev-grid selection (PLAN §15.24). Reads dev metrics + checklist probe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

TAGS = ("k1", "k2", "k3", "k4")
ACC_MIN = 0.975
FAMILY_MIN = 0.70
RATIO_MAX = 1.03
CHECKLIST_LEN_RATIO_MAX = 1.10


def load(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def select(runs: Path) -> dict:
    out: dict = {}
    rows = []
    for tag in TAGS:
        base = runs / f"2026-12-25-recipeK-rm-{tag}"
        m = load(base / "metrics.json")
        c = load(base / "checklist.json")
        out[tag] = None
        if m is None:
            continue
        fam = {f: v["accuracy"] for f, v in m["dev"]["families"].items()}
        target_ok = bool(
            m["dev"]["accuracy"] >= ACC_MIN
            and all(v >= FAMILY_MIN for v in fam.values())
            and m.get("dev_sft_loss_ratio") is not None
            and m["dev_sft_loss_ratio"] <= RATIO_MAX
        )
        checklist_ok = bool(
            c is not None
            and c.get("eligible_checklist")
            and c.get("checklist_length_ratio") is not None
            and c["checklist_length_ratio"] <= CHECKLIST_LEN_RATIO_MAX
        )
        row = {
            "dev_accuracy": m["dev"]["accuracy"],
            "families": fam,
            "dev_sft_loss": m.get("dev_sft_loss"),
            "dev_sft_loss_ratio": m.get("dev_sft_loss_ratio"),
            "unfreeze_last_n": m.get("unfreeze_last_n"),
            "anchor_weight": m.get("anchor_weight"),
            "epochs": m.get("steps"),
            "train_wall_s": m.get("train_wall_s"),
            "target_ok": target_ok,
            "checklist_passed": None if c is None else c.get("checklist_passed"),
            "checklist_total": None if c is None else c.get("checklist_total"),
            "checklist_mean_tokens": None if c is None else c.get("checklist_mean_tokens"),
            "checklist_length_ratio": None
            if c is None
            else c.get("checklist_length_ratio"),
            "checklist_ok": checklist_ok,
            "eligible": bool(target_ok and checklist_ok),
        }
        out[tag] = row
        rows.append((tag, row))
    eligible = [(t, r) for t, r in rows if r["eligible"]]
    if eligible:
        eligible.sort(
            key=lambda tr: (
                tr[1]["dev_accuracy"],
                -(tr[1]["dev_sft_loss_ratio"] or 1e9),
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
    ap.add_argument("--out", default="runs/2026-12-25-recipeK-selection.json")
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
