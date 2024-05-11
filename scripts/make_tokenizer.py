#!/usr/bin/env python3
"""Train the sentencepiece BPE-512 tokenizer on a deterministic sample of TinyStories-train.txt.

Usage:
  python scripts/make_tokenizer.py --name tok512 --vocab-size 512
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tinyllm.tokenizer import Tokenizer, sha256_file  # noqa: E402

SAMPLE_SEED = 1234
SAMPLE_BYTES = 200 * 1024 * 1024
EOT = "<|endoftext|>"
_ASCII_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2026": "...",
        "\u00a0": " ",
    }
)


def normalize_story(text: str) -> str:
    """Fold unicode punctuation to ASCII, drop remaining non-ASCII, collapse whitespace."""
    text = text.translate(_ASCII_MAP)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return " ".join(text.split())


def iter_raw_stories(path: Path):
    """Yield normalized stories from a TinyStories raw file (stories end with an EOT line)."""
    buf: list[str] = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if s == EOT:
                if buf:
                    text = normalize_story(" ".join(buf))
                    if text:
                        yield text
                buf = []
            elif s:
                buf.append(s)
    if buf:
        text = normalize_story(" ".join(buf))
        if text:
            yield text


def make_sample(
    raw_train: Path, out: Path, target_bytes: int, seed: int
) -> tuple[int, int]:
    """Deterministically sample whole stories (~target_bytes) from the raw train file."""
    n_stories = sum(1 for line in open(raw_train, "rb") if line.strip() == EOT.encode())
    raw_total = raw_train.stat().st_size
    k = min(
        n_stories,
        max(1, math.ceil(n_stories * target_bytes * 1.3 / raw_total)),
    )
    rng = random.Random(seed)
    chosen = set(rng.sample(range(n_stories), k))
    written = 0
    used = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fout:
        for idx, story in enumerate(iter_raw_stories(raw_train)):
            if idx not in chosen:
                continue
            line = story + "\n"
            fout.write(line)
            written += len(line.encode("utf-8"))
            used += 1
            if written >= target_bytes:
                break
    return written, used


def _check_val(tok: Tokenizer, raw_valid: Path, limit: int, seed: int) -> dict:
    rng = random.Random(seed)
    stories = []
    for i, story in enumerate(iter_raw_stories(raw_valid)):
        if i < 5000:
            stories.append(story)
        else:
            break
    sample = rng.sample(stories, min(limit, len(stories)))
    unk = 0
    roundtrip = True
    tokens = 0
    raw_bytes = 0
    for text in sample:
        ids = tok.encode(text)
        unk += tok.count_unk(ids)
        if tok.decode(ids) != text:
            roundtrip = False
        tokens += len(ids) + 2  # BOS/EOS counted like the tokenized stream
        raw_bytes += len(text.encode("utf-8"))
    return {
        "stories": len(sample),
        "unk": unk,
        "roundtrip_equal": roundtrip,
        "tokens_per_byte": (tokens / raw_bytes) if raw_bytes else None,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", default="tok512")
    ap.add_argument("--vocab-size", type=int, default=512)
    ap.add_argument("--raw-train", default="data/raw/TinyStories-train.txt")
    ap.add_argument("--raw-valid", default="data/raw/TinyStories-valid.txt")
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--sample-bytes", type=int, default=SAMPLE_BYTES)
    ap.add_argument("--seed", type=int, default=SAMPLE_SEED)
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_path = out_dir / f"tok_sample_{args.seed}.txt"
    if not sample_path.exists():
        nbytes, nstories = make_sample(
            Path(args.raw_train), sample_path, args.sample_bytes, args.seed
        )
        print(f"sample: {sample_path} ({nbytes / 1e6:.1f} MB, {nstories} stories)")
    else:
        nbytes = sample_path.stat().st_size
        nstories = None
        print(f"sample (reuse): {sample_path} ({nbytes / 1e6:.1f} MB)")

    model_path = out_dir / f"{args.name}.model"
    tok = Tokenizer.train(
        sample_path,
        model_path.with_suffix(""),
        vocab_size=args.vocab_size,
        byte_fallback=False,
    )
    if len(tok) != args.vocab_size:
        raise AssertionError(f"len(tokenizer)={len(tok)} != vocab_size={args.vocab_size}")

    val_checks = _check_val(tok, Path(args.raw_valid), 1000, args.seed)
    checks = {
        "name": args.name,
        "path": str(model_path),
        "vocab_size": len(tok),
        "byte_fallback": False,
        "byte_pieces": tok.byte_pieces,
        "sha256": sha256_file(model_path),
        "max_piece_id": len(tok) - 1,
        "sample": {
            "path": str(sample_path),
            "bytes": nbytes,
            "stories": nstories,
            "seed": args.seed,
        },
        "val_1000": val_checks,
        "all_ids_below_vocab": len(tok) == args.vocab_size,
    }
    checks_path = out_dir / f"{args.name}.checks.json"
    checks_path.write_text(json.dumps(checks, indent=2))
    print(json.dumps(checks, indent=2))
    print(f"wrote {model_path} and {checks_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
