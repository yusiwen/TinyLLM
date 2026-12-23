#!/usr/bin/env python3
"""Loss decomposition of SFT checkpoints on the held-out pairs, by response position.

For each model it scores the same 4,812 held-out pairs (reserved rows 5,000-9,999,
template v1, mask v1) and reports the mean CE in six response-relative position bins
plus the format contribution (positions 1-16) and the story contribution (positions 17+).
Used by the book's Phase 2 chapter to show where the SFT gain comes from.

    python3 scripts/analyze_sft_bins.py --out reports/2026-12-24-sft-bins.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tinyllm.config import load_config  # noqa: E402
from tinyllm.model import Llama  # noqa: E402
from tinyllm.sft import load_sft_config, make_example  # noqa: E402
from tinyllm.tokenizer import Tokenizer, sha256_file  # noqa: E402
from tinyllm.train import (  # noqa: E402
    configure_device_fallbacks,
    init_from_checkpoint,
    load_checkpoint,
    seed_everything,
)

BINS = ((1, 1), (2, 4), (5, 16), (17, 64), (65, 256), (257, 512))
FORMAT_HI = 16

MODELS = (
    ("base C-11M", "configs/c11m.yaml", "runs/archive/c11m-v0.1.pt", "pre"),
    ("R0 λ=0 (C-11M, 20k)", "configs/sft-c11m.yaml", "runs/2026-12-23-sft-c11m-l0/ckpt.pt", "sft"),
    ("D1 (C-11M, 100k)", "configs/sft-c11m-100k.yaml",
     "runs/2026-12-23-sft-c11m-100k/ckpt.pt", "sft"),
    ("S1 (D-26M 1B, 100k)", "configs/sft-d26m-1b-100k.yaml",
     "runs/2026-12-24-sft-d26m-1b-100k/ckpt.pt", "sft"),
    ("S2 (D-26M 2B, 100k)", "configs/sft-d26m-2b-100k.yaml",
     "runs/2026-12-24-sft-d26m-2b-100k/ckpt.pt", "sft"),
)


@torch.no_grad()
def analyze(model: Llama, tok: Tokenizer, pairs: list[dict], block_size: int,
            device: torch.device, batch: int = 64) -> dict:
    xs, ls = [], []
    bin_sum = np.zeros(len(BINS))
    bin_cnt = np.zeros(len(BINS), dtype=np.int64)
    fmt_sum, fmt_cnt = 0.0, 0
    story_sum, story_cnt = 0.0, 0
    eos_sum, eos_cnt = 0.0, 0
    tot, ntot = 0.0, 0

    def flush() -> None:
        nonlocal fmt_sum, fmt_cnt, story_sum, story_cnt, eos_sum, eos_cnt, tot, ntot
        if not xs:
            return
        x = torch.tensor(np.stack(xs), device=device)
        y = torch.tensor(np.stack(ls), device=device)
        logits, _, _ = model(x)
        logits = logits[:, :-1].float()
        targets = y[:, 1:]
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), targets.reshape(-1),
            ignore_index=-1, reduction="none",
        ).view(targets.shape)
        mask = targets != -1
        first = mask.float().argmax(dim=1)
        idx = torch.arange(targets.shape[1], device=device)[None, :]
        rel = idx - first[:, None] + 1
        for k, (lo, hi) in enumerate(BINS):
            sel = mask & (rel >= lo) & (rel <= hi)
            bin_sum[k] += float(loss[sel].sum())
            bin_cnt[k] += int(sel.sum())
        fsel = mask & (rel <= FORMAT_HI)
        ssel = mask & (rel > FORMAT_HI)
        fmt_sum += float(loss[fsel].sum())
        fmt_cnt += int(fsel.sum())
        story_sum += float(loss[ssel].sum())
        story_cnt += int(ssel.sum())
        esel = mask & (targets == 2)
        eos_sum += float(loss[esel].sum())
        eos_cnt += int(esel.sum())
        tot += float(loss[mask].sum())
        ntot += int(mask.sum())
        xs.clear()
        ls.clear()

    for p in pairs:
        x, labels = make_example(tok, p["question"], p["story"], block_size)
        xs.append(x)
        ls.append(labels)
        if len(xs) >= batch:
            flush()
    flush()
    return {
        "loss": tot / ntot,
        "n_targets": int(ntot),
        "bins": [(lo, hi, bin_sum[k] / max(bin_cnt[k], 1), int(bin_cnt[k]))
                 for k, (lo, hi) in enumerate(BINS)],
        "format_contrib": fmt_sum / ntot,
        "story_contrib": story_sum / ntot,
        "format_mean": fmt_sum / max(fmt_cnt, 1),
        "story_mean": story_sum / max(story_cnt, 1),
        "eos_mean": eos_sum / max(eos_cnt, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--heldout", default="data/processed/sft_heldout_100k.jsonl")
    ap.add_argument("--out", default="reports/2026-12-24-sft-bins.md")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    device = torch.device(
        args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    configure_device_fallbacks(device)
    tok = Tokenizer.load(ROOT / "data" / "tok2048.model")
    pairs = [
        json.loads(line)
        for line in open(ROOT / args.heldout, encoding="utf-8")
        if line.strip()
    ]
    results = []
    for name, cfg_path, ckpt_path, kind in MODELS:
        if kind == "sft":
            cfg, _ = load_sft_config(ROOT / cfg_path)
        else:
            cfg = load_config(ROOT / cfg_path)
        seed_everything(cfg.train.seed)
        model = Llama(cfg).to(device)
        ckpt = load_checkpoint(ROOT / ckpt_path, map_location="cpu")
        init_from_checkpoint(
            model, ckpt, expected_tokenizer_sha256=sha256_file(ROOT / "data" / "tok2048.model")
        )
        model.eval()
        res = analyze(model, tok, pairs, cfg.train.block_size, device)
        results.append((name, cfg_path, ckpt_path, res))
        print(f"{name}: held-out {res['loss']:.6f} format {res['format_contrib']:.4f} "
              f"story {res['story_contrib']:.4f}")
        del model

    lines = [
        "# SFT loss decomposition on the held-out pairs (by response position)",
        "",
        "- Date: 2026-12-24",
        f"- Device: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}",
        "- Dtype: fp32 eval (weights loaded from ckpt)",
        f"- Torch: {torch.__version__}",
        f"- Held-out pairs: `{args.heldout}` (4,812 pairs; sha256 "
        f"`{sha256_file(ROOT / args.heldout)}`)",
        "- Mask: template v1; labels=-1 on the prompt (incl. `Assistant:` role pieces); "
        "story + closing EOS scored",
        "- Bins: response-relative position = target index - first scored index + 1",
        "- Script: `scripts/analyze_sft_bins.py`",
        "",
        "## Contributions (nats/token of the whole held-out set)",
        "",
        "| model | held-out loss | format (pos 1-16) | story (pos 17+) | format mean "
        "| story mean | EOS mean |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, _, _, r in results:
        lines.append(
            f"| {name} | {r['loss']:.6f} | {r['format_contrib']:.4f} | "
            f"{r['story_contrib']:.4f} | {r['format_mean']:.4f} | "
            f"{r['story_mean']:.4f} | {r['eos_mean']:.4f} |"
        )
    lines += [
        "",
        "## Mean loss per response-position bin",
        "",
        "| model | " + " | ".join(f"{lo}-{hi}" for lo, hi, _, _ in results[0][3]["bins"]) + " |",
        "|---" * (len(BINS) + 1) + "|",
    ]
    for name, _, _, r in results:
        cells = " | ".join(f"{mean:.4f}" for _, _, mean, _ in r["bins"])
        lines.append(f"| {name} | {cells} |")
    lines += [
        "",
        "Token counts per bin: "
        + ", ".join(f"{lo}-{hi}: {cnt}" for lo, hi, _, cnt in results[0][3]["bins"])
        + f"; total scored targets {results[0][3]['n_targets']}.",
        "",
        "## Sources",
        "",
    ]
    for name, cfg_path, ckpt_path, _ in results:
        lines.append(
            f"- {name}: `{cfg_path}`, `{ckpt_path}` "
            f"(sha256 `{sha256_file(ROOT / ckpt_path)}`)"
        )
    out = Path(args.out)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
