#!/usr/bin/env python3
"""Corpus pipeline for roneneldan/TinyStories (Era A).

Subcommands:
  download  fetch TinyStories-train.txt + TinyStories-valid.txt into data/raw/ and print sha256
  prep      normalize raw text -> data/processed/{train,val}.txt (one story per line, ASCII)
  tokenize  encode a split with a tokenizer -> uint16 .bin + offsets.npy + stats.json (BOS/EOS per story)
  manifest  assemble data/manifest.json (schema 0) from prep/tokenizer stats and hashes
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from itertools import islice
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from make_tokenizer import iter_raw_stories  # noqa: E402  (scripts/ is sys.path[0])

from tinyllm.data import write_uint16_tokens  # noqa: E402
from tinyllm.tokenizer import BOS_ID, EOS_ID, Tokenizer, sha256_file  # noqa: E402

DATASET_ID = "roneneldan/TinyStories"
FILES = ("TinyStories-train.txt", "TinyStories-valid.txt")
SPLIT_FILES = (("train", "TinyStories-train.txt"), ("val", "TinyStories-valid.txt"))


def cmd_download(args) -> int:
    from huggingface_hub import HfApi, hf_hub_download

    raw_dir = Path(args.out)
    raw_dir.mkdir(parents=True, exist_ok=True)
    # anonymous access: the dataset is public, and an expired HF token in the env must not break it
    meta = HfApi(token=False).dataset_info(DATASET_ID, timeout=30)
    files = {}
    for name in FILES:
        local = hf_hub_download(
            repo_id=DATASET_ID,
            filename=name,
            repo_type="dataset",
            revision=meta.sha,
            local_dir=str(raw_dir),
            token=False,
        )
        p = Path(local)
        files[name] = {
            "path": str(p.relative_to(ROOT)),
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }
    out = {"dataset": DATASET_ID, "revision": meta.sha, "files": files}
    (raw_dir / "download.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out))
    return 0


def cmd_prep(args) -> int:
    raw_dir = Path(args.raw)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dl_meta = json.loads((raw_dir / "download.json").read_text())
    # drop train stories that also appear verbatim in val (the raw TinyStories valid split
    # overlaps train; without this the split-leakage test fails for real, not by a script bug)
    val_texts = set(iter_raw_stories(raw_dir / "TinyStories-valid.txt"))
    splits = {}
    dropped = 0
    for split, fname in SPLIT_FILES:
        src = raw_dir / fname
        dst = out / f"{split}.txt"
        h = hashlib.sha256()
        n = 0
        with open(dst, "wb") as fout:
            for story in iter_raw_stories(src):
                if not story.isascii():  # language guard, after ASCII punctuation folding
                    raise ValueError(f"non-ASCII story in {split}")
                if split == "train" and story in val_texts:
                    dropped += 1
                    continue
                line = (story + "\n").encode("utf-8")
                fout.write(line)
                h.update(line)
                n += 1
        info = {
            "path": str(dst),
            "stories": n,
            "bytes": dst.stat().st_size,
            "sha256": h.hexdigest(),
        }
        if split == "train":
            info["val_overlap_dropped"] = dropped
        splits[split] = info
        print(json.dumps({split: info}))
    stats = {
        "schema": 0,
        "dataset": dl_meta,
        "splits": splits,
        "ascii": {
            "rule": "fold unicode punctuation to ASCII, NFKD, drop non-ASCII, collapse whitespace",
            "all_ascii": True,
        },
        "split_leakage": {"val_stories": len(val_texts), "train_stories_dropped": dropped},
    }
    (out / "prep_stats.json").write_text(json.dumps(stats, indent=2))
    return 0


def cmd_tokenize(args) -> int:
    tok = Tokenizer.load(args.tok)
    name = Path(args.tok).stem
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    processed = Path(args.processed)
    splits = {}
    for split in args.splits.split(","):
        txt = processed / f"{split}.txt"
        if not txt.exists():
            raise FileNotFoundError(txt)
        bin_path = out / f"{split}.bin"
        off_path = out / f"{split}.offsets.npy"

        def chunks():
            with open(txt, encoding="utf-8") as f:
                while True:
                    batch = [line.rstrip("\n") for line in islice(f, 4096)]
                    batch = [line for line in batch if line]
                    if not batch:
                        break
                    for ids in tok.encode_batch(batch):
                        yield np.asarray([BOS_ID, *ids, EOS_ID], dtype=np.uint16)

        n_tokens, n_rows = write_uint16_tokens(bin_path, off_path, chunks())
        bytes_count = txt.stat().st_size
        splits[split] = {
            "rows": n_rows,
            "tokens": n_tokens,
            "bytes": bytes_count,
            "tokens_per_byte": n_tokens / bytes_count,
            "bin": str(bin_path),
            "sha256": sha256_file(bin_path),
            "offsets": str(off_path),
            "offsets_sha256": sha256_file(off_path),
        }
        print(json.dumps({split: {k: splits[split][k] for k in ("rows", "tokens", "tokens_per_byte")}}))
    stats = {"tokenizer": name, "tokenizer_path": args.tok, "splits": splits}
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    return 0


def cmd_manifest(args) -> int:
    data_dir = Path(args.data)
    prep = json.loads((data_dir / "processed" / "prep_stats.json").read_text())
    tok_path = Path(args.tok)
    stem = tok_path.stem
    checks = json.loads((data_dir / f"{stem}.checks.json").read_text())
    tok_stats = json.loads((data_dir / "tokenized" / stem / "stats.json").read_text())
    scripts = (
        "scripts/prep_corpus.py",
        "scripts/make_tokenizer.py",
        "tinyllm/data.py",
        "tinyllm/tokenizer.py",
    )
    manifest = {
        "schema": 0,
        "dataset": prep["dataset"],
        "processed": prep["splits"],
        "tokenizers": {
            stem: {
                "path": str(tok_path),
                "sha256": checks["sha256"],
                "vocab_size": checks["vocab_size"],
                "byte_fallback": checks["byte_fallback"],
                "byte_pieces": checks["byte_pieces"],
                "checks": checks,
                "splits": tok_stats["splits"],
            }
        },
        "scripts_sha256": {name: sha256_file(ROOT / name) for name in scripts},
    }
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {data_dir / 'manifest.json'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("download")
    p.add_argument("--out", default="data/raw")
    p.set_defaults(func=cmd_download)
    p = sub.add_parser("prep")
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--out", default="data/processed")
    p.set_defaults(func=cmd_prep)
    p = sub.add_parser("tokenize")
    p.add_argument("--tok", required=True)
    p.add_argument("--processed", default="data/processed")
    p.add_argument("--out", required=True)
    p.add_argument("--splits", default="train,val")
    p.set_defaults(func=cmd_tokenize)
    p = sub.add_parser("manifest")
    p.add_argument("--data", default="data")
    p.add_argument("--tok", default="data/tok512.model")
    p.set_defaults(func=cmd_manifest)
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
