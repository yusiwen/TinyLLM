#!/usr/bin/env python3
"""Train a sentencepiece BPE tokenizer on a deterministic sample of the train split.

Usage:
  python scripts/make_tokenizer.py --name tok512  --vocab-size 512
  python scripts/make_tokenizer.py --name tok2048 --vocab-size 2048 --byte-fallback
Writes data/<name>.model and data/<name>.checks.json (roundtrip / unk / tokens-per-byte checks).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tinyllm.tokenizer import Tokenizer, sha256_file  # noqa: E402

SAMPLE_SEED = 1234
SAMPLE_BYTES = 200 * 1024 * 1024

ARBITRARY_TEXT = [
    "Write a story about a Dragon!",
    "Once upon a time, 123 cats sat on 7 mats... and waited (quietly).",
    "UPPERCASE words, mixed Case, and digits 0-9; punctuation?!",
    "A small rabbit named Bob went to the park.",
]


def _line_offsets(path: Path) -> list[int]:
    offsets = [0]
    with open(path, "rb") as f:
        for line in f:
            offsets.append(offsets[-1] + len(line))
    return offsets


def make_sample(train_txt: Path, out: Path, target_bytes: int, seed: int) -> int:
    """Deterministically sample whole stories (~target_bytes) from the train split."""
    offsets = _line_offsets(train_txt)
    n = len(offsets) - 1
    total = offsets[-1]
    avg = total / max(1, n)
    k = min(n, max(1, int(target_bytes / avg)))
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(n), k))
    written = 0
    with open(train_txt, "rb") as fin, open(out, "wb") as fout:
        for i in idx:
            fin.seek(offsets[i])
            line = fin.read(offsets[i + 1] - offsets[i])
            fout.write(line)
            written += len(line)
    return written


def _check_split(tok: Tokenizer, jsonl: Path, limit: int, seed: int) -> dict:
    rows = [json.loads(line) for line in open(jsonl, encoding="utf-8")]
    rng = random.Random(seed)
    sample = rng.sample(rows, min(limit, len(rows)))
    unk = 0
    ok_roundtrip = True
    tokens = 0
    raw_bytes = 0
    for r in sample:
        text = r["text"]
        ids = tok.encode(text)
        unk += tok.count_unk(ids)
        if tok.decode(ids) != text:
            ok_roundtrip = False
        tokens += len(ids) + 2  # BOS/EOS counted like the tokenized stream
        raw_bytes += len(text.encode("utf-8"))
    return {
        "stories": len(sample),
        "unk": unk,
        "roundtrip_equal": ok_roundtrip,
        "tokens_per_byte": (tokens / raw_bytes) if raw_bytes else None,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", required=True, help="e.g. tok512 or tok2048")
    ap.add_argument("--vocab-size", type=int, required=True)
    ap.add_argument("--byte-fallback", action="store_true")
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--sample-bytes", type=int, default=SAMPLE_BYTES)
    ap.add_argument("--seed", type=int, default=SAMPLE_SEED)
    args = ap.parse_args(argv)

    processed = Path(args.processed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_path = processed / f"tok_sample_{args.seed}.txt"
    if not sample_path.exists():
        nbytes = make_sample(processed / "train.txt", sample_path, args.sample_bytes, args.seed)
        print(f"sample: {sample_path} ({nbytes / 1e6:.1f} MB)")
    else:
        nbytes = sample_path.stat().st_size
        print(f"sample (reuse): {sample_path} ({nbytes / 1e6:.1f} MB)")

    model_path = out_dir / f"{args.name}.model"
    tok = Tokenizer.train(
        sample_path,
        model_path.with_suffix(""),
        vocab_size=args.vocab_size,
        byte_fallback=args.byte_fallback,
    )
    if len(tok) != args.vocab_size:
        raise AssertionError(f"len(tokenizer)={len(tok)} != vocab_size={args.vocab_size}")

    val_checks = _check_split(tok, processed / "val.jsonl", 1000, args.seed)
    test_checks = _check_split(tok, processed / "test.jsonl", 1000, args.seed)
    arbitrary_ok = all(tok.decode(tok.encode(t)) == t for t in ARBITRARY_TEXT)
    arbitrary_unk = sum(tok.count_unk(tok.encode(t)) for t in ARBITRARY_TEXT)

    checks = {
        "name": args.name,
        "path": str(model_path),
        "vocab_size": len(tok),
        "byte_fallback": bool(args.byte_fallback),
        "byte_pieces": tok.byte_pieces,
        "sha256": sha256_file(model_path),
        "max_piece_id": len(tok) - 1,
        "sample": {"path": str(sample_path), "bytes": nbytes, "seed": args.seed},
        "val_1000": val_checks,
        "test_1000": test_checks,
        "arbitrary_text": {"roundtrip_equal": arbitrary_ok, "unk": arbitrary_unk},
        "all_ids_below_vocab": len(tok) == args.vocab_size,
    }
    checks_path = out_dir / f"{args.name}.checks.json"
    checks_path.write_text(json.dumps(checks, indent=2))
    keys = ("vocab_size", "byte_fallback", "byte_pieces", "val_1000", "test_1000", "arbitrary_text")
    summary = {k: checks[k] for k in keys}
    print(json.dumps(summary, indent=2))
    print(f"wrote {model_path} and {checks_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
