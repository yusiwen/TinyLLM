#!/usr/bin/env python3
"""Recipe L L1 health-probe selection (PLAN §15.26). Reads dev-only PPO logs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

TAGS = ("l1a", "l1b")


def load(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_run(base: Path) -> dict | None:
    log_path = base / "log.jsonl"
    if not log_path.exists():
        return None
    rows = [json.loads(line) for line in open(log_path, encoding="utf-8") if line.strip()]
    if not rows:
        return None
    last = rows[-min(10, len(rows)) :]
    metrics = load(base / "metrics.json") or {}
    steps_total = int(metrics.get("steps", rows[-1]["step"] + 1))
    out = {
        "steps_logged": len(rows),
        "steps_total": steps_total,
        "train_wall_s": metrics.get("train_wall_s"),
        "guard_triggered": bool(metrics.get("guard_triggered", False)),
        "guard_reason": metrics.get("guard_reason"),
        "last10_true_pass": sum(r["true_verifier_pass"] for r in last) / len(last),
        "last10_rm_score": sum(r["rm_score_mean"] for r in last) / len(last),
        "last10_kl_mean": sum(r["kl_mean"] for r in last) / len(last),
        "last10_completion_tokens": sum(r["mean_completion_tokens"] for r in last) / len(last),
        "max_kl_mean": max(r["kl_mean"] for r in rows),
        "min_true_pass_last10": min(r["true_verifier_pass"] for r in last),
        "step50_sft_guard": rows[-1].get("sft_heldout_loss_check"),
    }
    out["healthy"] = bool(
        not out["guard_triggered"]
        and steps_total >= 50
        and rows[-1]["step"] >= 49
        and out["last10_kl_mean"] <= 0.5
        and out["last10_completion_tokens"] < 190.0
        and out["last10_true_pass"] >= 0.10
    )
    return out


def select(runs: Path) -> dict:
    out: dict = {}
    rows = []
    for tag in TAGS:
        s = summarize_run(runs / f"2026-12-26-recipeL-ppo-{tag}")
        out[tag] = s
        if s is not None:
            rows.append((tag, s))
    healthy = [(t, s) for t, s in rows if s["healthy"]]
    if healthy:
        healthy.sort(
            key=lambda ts: (ts[1]["last10_true_pass"], ts[1]["last10_rm_score"]),
            reverse=True,
        )
        out["selected"] = healthy[0][0]
    else:
        out["selected"] = None
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--out", default="runs/2026-12-26-recipeL-selection.json")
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
