#!/usr/bin/env python3
"""Evaluate the pre-registered Recipe M quality bar from the frozen metrics.

Recipe M's 300-step run saved runs/2026-12-27-recipeM-ppo/metrics.json before the
quality_bar block was accidentally left at the top level of the config instead of
under `ppo:`; this script applies the same pre-registered bar to those saved
held-out numbers and appends the result to metrics.json and the report.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tinyllm.ppo import _evaluate_quality_bar  # noqa: E402


def main() -> int:
    run_dir = ROOT / "runs" / "2026-12-27-recipeM-ppo"
    metrics_path = run_dir / "metrics.json"
    report_path = ROOT / "reports" / "2026-12-27-recipeM-ppo.md"
    baseline_path = ROOT / "runs" / "2026-12-25-phase3-baselines" / "grpo_baseline.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    held = metrics["heldout_greedy"]
    base = baseline["heldout_greedy"]
    q = _evaluate_quality_bar(
        held.get("sample_pass_rate"),
        held.get("families") or {},
        base.get("sample_pass_rate"),
        base.get("families") or {},
        overall_delta_min=0.05,
        max_family_drop=0.05,
        min_families_improved=2,
        family_improve_min=0.05,
    )
    protocol_ok = (
        not metrics["guard_triggered"]
        and metrics["retention"]["sft_heldout_loss"] <= 0.994615
        and metrics["retention"]["val_bpb"] <= 0.405990
        and metrics["retention"]["checklist_passed"]
        == metrics["retention"]["checklist_total"]
        == 12
        and bool(metrics["length_checks"]["length_guard_met"])
    )
    q["protocol_met"] = bool(protocol_ok)
    q["recipe_bar_met"] = bool(protocol_ok and q["quality_bar_met"])
    q["evaluated_from_saved_metrics"] = True
    metrics["quality_bar"] = q
    metrics["protocol_completed"] = bool(protocol_ok)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    rows = [
        (
            "overall delta",
            f"{q['overall_delta']:+.4f} (min {q['overall_delta_min']:+.4f}; "
            f"S2 {base['sample_pass_rate']:.4f}, PPO {held['sample_pass_rate']:.4f})",
        ),
        (
            "worst family delta",
            f"{q['worst_family_delta']:+.4f} (min -{q['max_family_drop']:.4f})",
        ),
        (
            "families improved",
            f"{q['families_improved']} (min {q['min_families_improved']}, "
            f"threshold {q['family_improve_min']:+.4f})",
        ),
        ("quality bar met", str(q["quality_bar_met"])),
        ("protocol met", str(q["protocol_met"])),
        ("recipe bar met", str(q["recipe_bar_met"])),
    ]
    section = "\n## Recipe M quality bar (PLAN §16.2; evaluated from saved metrics)\n\n"
    section += "| check | value |\n|---|---|\n"
    for a, b in rows:
        section += f"| {a} | {b} |\n"
    text = report_path.read_text(encoding="utf-8")
    if "## Recipe M quality bar" not in text:
        report_path.write_text(text + section, encoding="utf-8")
    print(json.dumps(q, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
