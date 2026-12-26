#!/usr/bin/env python3
"""Checklist-only dev probe for Recipe K (PLAN §15.24).

Loads a reward checkpoint and runs ONLY the 12 checklist prompts. It never loads or
evaluates the held-out preference pairs, so it is safe to run during dev selection.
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

from tinyllm.reward import (  # noqa: E402
    CHECKLIST_PATH,
    _checklist_ids_length,
    _run_checklist_safe,
    load_checklist,
    load_phase_config,
    load_reward_model,
)
from tinyllm.tokenizer import Tokenizer, sha256_file  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument(
        "--baseline-json",
        default="runs/2026-12-25-phase3-baselines/baseline.json",
    )
    args = ap.parse_args(argv)

    cfg, rcfg = load_phase_config(Path(args.config), "reward")
    tok = Tokenizer.load(ROOT / "data" / "tok2048.model")
    tok_sha = sha256_file(ROOT / "data" / "tok2048.model")
    device = torch.device(args.device)
    ckpt = Path(args.ckpt)
    model = load_reward_model(
        cfg, ckpt, device=device, expected_tokenizer_sha256=tok_sha
    )
    cpath = Path(CHECKLIST_PATH)
    if not cpath.is_absolute():
        cpath = ROOT / cpath
    items = load_checklist(cpath)
    rows = _run_checklist_safe(model.llama, tok, items, device=device)
    passed = sum(1 for r in rows if r["pass"])
    total = len(rows)
    mean_tokens = float(_checklist_ids_length(rows, tok))
    base = None
    bpath = Path(args.baseline_json)
    if bpath.exists():
        data = json.loads(bpath.read_text(encoding="utf-8"))
        base = float(data["retention"]["checklist_mean_tokens"])
    ratio = (mean_tokens / base) if base else None
    out = {
        "checkpoint": str(ckpt),
        "checkpoint_sha256": sha256_file(ckpt),
        "checklist_passed": passed,
        "checklist_total": total,
        "checklist_mean_tokens": mean_tokens,
        "baseline_checklist_mean_tokens": base,
        "checklist_length_ratio": ratio,
        "checklist_all_passed": passed == total == 12,
        "checklist_length_ok": bool(ratio is not None and ratio <= 1.10),
        "eligible_checklist": bool(passed == total == 12 and ratio is not None and ratio <= 1.10),
        "failed_rows": [
            {k: r.get(k) for k in ("id", "group", "prompt", "pass", "eos")}
            for r in rows
            if not r["pass"]
        ],
        "heldout_read": False,
    }
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("CHECKLIST_PROBE " + json.dumps(out), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
