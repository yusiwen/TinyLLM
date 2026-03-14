#!/usr/bin/env python3
"""Corpus pipeline for karpathy/tinystories-gpt4-clean.

Subcommands:
  download  fetch the parquet file into data/raw/ and print its sha256
  prep      fixed row split -> data/processed/{train,val,test}.txt + {val,test}.jsonl + stats
  tokenize  encode a split with one tokenizer -> uint16 .bin + offsets.npy + stats.json
  manifest  assemble data/manifest.json (schema 1) from the stats files and hashes
  check     verify data/manifest.json (same as `python -m tinyllm.data check`)

Row splits (fixed): 0-4,999 test | 5,000-9,999 RESERVED (Phase 2, never materialised here) |
10,000-19,999 val | 20,000+ train.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from tinyllm.tokenizer import BOS_ID, EOS_ID, Tokenizer, sha256_file  # noqa: E402

DATASET_ID = "karpathy/tinystories-gpt4-clean"
DATASET_FILE = "tinystories_gpt4_clean.parquet"

TEST_ROWS = (0, 5_000)
RESERVED_ROWS = (5_000, 10_000)
VAL_ROWS = (10_000, 20_000)
TRAIN_START = 20_000

SCRIPT_NAMES = (
    "scripts/prep_corpus.py",
    "scripts/make_tokenizer.py",
    "tinyllm/data.py",
    "tinyllm/tokenizer.py",
)



def read_parquet_text(path, column="text"):
    """Yield text values from a parquet file in batches (no full-file materialisation)."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    if column not in pf.schema_arrow.names:
        raise ValueError(f"column {column!r} not in {pf.schema_arrow.names}")
    for batch in pf.iter_batches(batch_size=65_536, columns=[column]):
        yield from batch.column(0).to_pylist()


def verify_manifest(manifest_path):
    """Check every recorded sha256 of the data artifacts and print a summary."""
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    root = manifest_path.parent.parent
    checks = []
    ds = manifest["dataset"]
    if ds.get("file"):
        checks.append((ds["file"], ds["sha256"]))
    for info in manifest["processed"].values():
        checks.append((info["path"], info["sha256"]))
        if info.get("jsonl"):
            checks.append((info["jsonl"], info["jsonl_sha256"]))
    for tok in manifest.get("tokenizers", {}).values():
        checks.append((tok["path"], tok["sha256"]))
        for split in tok["splits"].values():
            checks.append((split["bin"], split["sha256"]))
            checks.append((split["offsets"], split["offsets_sha256"]))
    for name, sha in manifest.get("scripts_sha256", {}).items():
        checks.append((name, sha))
    bad = []
    for rel, expected in checks:
        p = Path(rel) if Path(rel).is_absolute() else root / rel
        if not p.exists():
            bad.append((rel, "missing"))
            continue
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        if got != expected:
            bad.append((rel, f"sha mismatch {got[:12]} != {expected[:12]}"))
    if bad:
        for rel, why in bad:
            print(f"FAIL {rel}: {why}")
        return 1
    print(f"manifest OK: {len(checks)} files verified, schema {manifest.get('schema')}")
    return 0


def _sha(path: Path) -> str:
    return sha256_file(path)


def cmd_download(args) -> int:
    from huggingface_hub import HfApi, hf_hub_download

    raw_dir = Path(args.out)
    raw_dir.mkdir(parents=True, exist_ok=True)
    # anonymous access: the dataset is public, and an expired HF token in the env must not break it
    meta = HfApi(token=False).dataset_info(DATASET_ID, timeout=30)
    local = hf_hub_download(
        repo_id=DATASET_ID,
        filename=DATASET_FILE,
        repo_type="dataset",
        revision=meta.sha,
        local_dir=str(raw_dir),
        token=False,
    )
    path = Path(local)
    out = {
        "dataset": DATASET_ID,
        "revision": meta.sha,
        "file": str(path.relative_to(ROOT)),
        "bytes": path.stat().st_size,
        "sha256": _sha(path),
    }
    (raw_dir / "download.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out))
    return 0


def cmd_prep(args) -> int:
    raw = Path(args.raw)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dl_meta_path = raw.parent / "download.json"
    dl_meta = json.loads(dl_meta_path.read_text()) if dl_meta_path.exists() else {}
    if "sha256" not in dl_meta:
        dl_meta = {
            "dataset": DATASET_ID,
            "revision": args.revision,
            "file": str(raw),
            "bytes": raw.stat().st_size,
            "sha256": _sha(raw),
        }

    paths = {k: out / f"{k}.txt" for k in ("train", "val", "test")}
    jsonl = {k: out / f"{k}.jsonl" for k in ("val", "test")}
    fh = {k: open(p, "w", encoding="utf-8") for k, p in paths.items()}
    jh = {k: open(p, "w", encoding="utf-8") for k, p in jsonl.items()}
    counts = {"train": 0, "val": 0, "test": 0}
    total_rows = 0
    skipped_reserved = 0
    try:
        for i, raw_text in enumerate(read_parquet_text(raw, column=args.column)):
            total_rows = i + 1
            if TEST_ROWS[0] <= i < TEST_ROWS[1]:
                split = "test"
            elif RESERVED_ROWS[0] <= i < RESERVED_ROWS[1]:
                skipped_reserved += 1
                continue  # Phase 2 reserve: never materialised in Phase 1
            elif VAL_ROWS[0] <= i < VAL_ROWS[1]:
                split = "val"
            elif i >= TRAIN_START:
                split = "train"
            else:  # pragma: no cover - ranges are exhaustive
                raise AssertionError(i)
            text = " ".join(str(raw_text).split())
            if not text:
                raise ValueError(f"empty story at row {i}")
            if not text.isascii():
                raise ValueError(f"non-ASCII character in story at row {i}")
            fh[split].write(text + "\n")
            counts[split] += 1
            if split in jh:
                jh[split].write(json.dumps({"text": text}) + "\n")
    finally:
        for f in [*fh.values(), *jh.values()]:
            f.close()

    processed = {}
    for split in ("train", "val", "test"):
        p = paths[split]
        processed[split] = {
            "path": str(p),
            "rows": counts[split],
            "bytes": p.stat().st_size,
            "sha256": _sha(p),
        }
        if split in jsonl:
            pj = jsonl[split]
            processed[split]["jsonl"] = str(pj)
            processed[split]["jsonl_sha256"] = _sha(pj)
    stats = {
        "dataset": dl_meta,
        "total_rows": total_rows,
        "row_splits": {
            "test": list(TEST_ROWS),
            "reserved": list(RESERVED_ROWS),
            "val": list(VAL_ROWS),
            "train": [TRAIN_START, total_rows],
        },
        "reserved_rows_skipped": skipped_reserved,
        "processed": processed,
    }
    (out / "prep_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: counts[k] for k in counts}))
    print(f"total_rows={total_rows} reserved_skipped={skipped_reserved}")
    return 0


def cmd_tokenize(args) -> int:
    tok = Tokenizer.load(args.tok)
    name = Path(args.tok).stem  # tok512 / tok2048
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    splits = args.splits.split(",")
    stats = {"tokenizer": name, "tokenizer_path": args.tok, "splits": {}}
    for split in splits:
        txt = Path(args.processed) / f"{split}.txt"
        if not txt.exists():
            raise FileNotFoundError(txt)
        bin_path = out / f"{split}.bin"
        off_path = out / f"{split}.offsets.npy"
        offsets = [0]
        n_tokens = 0
        with open(txt, encoding="utf-8") as f, open(bin_path, "wb") as bout:
            pending: list[np.ndarray] = []
            pending_len = 0
            while True:
                batch = [f.readline() for _ in range(4096)]
                batch = [line.rstrip("\n") for line in batch if line]
                if not batch:
                    break
                for ids in tok.encode_batch(batch):
                    arr = np.asarray([BOS_ID, *ids, EOS_ID], dtype=np.uint16)
                    pending.append(arr)
                    pending_len += len(arr)
                    n_tokens += len(arr)
                    offsets.append(n_tokens)
                if pending_len >= 2_000_000:
                    bout.write(np.concatenate(pending).tobytes())
                    pending, pending_len = [], 0
            if pending:
                bout.write(np.concatenate(pending).tobytes())
        off_arr = np.asarray(offsets, dtype=np.int64)
        np.save(off_path, off_arr)
        bytes_count = txt.stat().st_size
        stats["splits"][split] = {
            "rows": len(off_arr) - 1,
            "tokens": n_tokens,
            "bytes": bytes_count,
            "tokens_per_byte": n_tokens / bytes_count,
            "bin": str(bin_path),
            "sha256": _sha(bin_path),
            "offsets": str(off_path),
            "offsets_sha256": _sha(off_path),
        }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats["splits"], indent=2))
    return 0


def cmd_manifest(args) -> int:
    data_dir = Path(args.data)
    prep = json.loads((data_dir / "processed" / "prep_stats.json").read_text())

    tokenizers = {}
    for tok_csv in args.tokenizers.split(","):
        tok_path = Path(tok_csv)
        stem = tok_path.stem
        checks_path = data_dir / f"{stem}.checks.json"
        stats_path = data_dir / "tokenized" / stem / "stats.json"
        checks = json.loads(checks_path.read_text())
        tok_stats = json.loads(stats_path.read_text())
        tokenizers[stem] = {
            "path": str(tok_path),
            "sha256": checks["sha256"],
            "vocab_size": checks["vocab_size"],
            "byte_fallback": checks["byte_fallback"],
            "byte_pieces": checks["byte_pieces"],
            "checks": checks,
            "splits": tok_stats["splits"],
        }

    scripts = {name: _sha(ROOT / name) for name in SCRIPT_NAMES}
    manifest = {
        "schema": 1,
        "dataset": prep["dataset"],
        "total_rows": prep["total_rows"],
        "row_splits": prep["row_splits"],
        "reserved_rows_skipped": prep["reserved_rows_skipped"],
        "processed": prep["processed"],
        "tokenizers": tokenizers,
        "scripts_sha256": scripts,
    }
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
    p.add_argument("--raw", default=f"data/raw/{DATASET_FILE}")
    p.add_argument("--out", default="data/processed")
    p.add_argument("--column", default="text")
    p.add_argument("--revision", default=None)
    p.set_defaults(func=cmd_prep)

    p = sub.add_parser("tokenize")
    p.add_argument("--tok", required=True)
    p.add_argument("--processed", default="data/processed")
    p.add_argument("--out", required=True)
    p.add_argument("--splits", default="train,val,test")
    p.set_defaults(func=cmd_tokenize)

    p = sub.add_parser("manifest")
    p.add_argument("--data", default="data")
    p.add_argument("--tokenizers", default="data/tok512.model,data/tok2048.model")
    p.set_defaults(func=cmd_manifest)

    p = sub.add_parser("check")
    p.add_argument("manifest", nargs="?", default="data/manifest.json")
    p.set_defaults(func=lambda a: verify_manifest(a.manifest))

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
