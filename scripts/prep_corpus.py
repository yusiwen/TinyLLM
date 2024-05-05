#!/usr/bin/env python3
"""Corpus pipeline for roneneldan/TinyStories (Era A).

Subcommands:
  download  fetch TinyStories-train.txt + TinyStories-valid.txt into data/raw/ and print sha256
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tinyllm.tokenizer import sha256_file  # noqa: E402

DATASET_ID = "roneneldan/TinyStories"
FILES = ("TinyStories-train.txt", "TinyStories-valid.txt")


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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("download")
    p.add_argument("--out", default="data/raw")
    p.set_defaults(func=cmd_download)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
