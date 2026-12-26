#!/usr/bin/env python3
"""Recipe J preference-pair builder v2 (PLAN §15.23): 50k hard-family weighted.

Builds an expanded, hard-family-enriched preference set for Recipe J without
touching the Phase-3 files or the manifest `pref` block:

  train  data/processed/pref_train_50k.jsonl  50,000 pairs
         shuffle 20,000 / swap_last_two 15,000 / wrong_story 10,000 / truncated 5,000
  dev    data/processed/pref_dev_50k.jsonl     1,000 pairs
         shuffle 400 / swap 300 / wrong 200 / truncated 100

Rows are drawn only from rows >= 20,000; the reserved held-out rows 5,000-9,999
and `data/processed/pref_heldout.jsonl` are **never rewritten** (their SHA-256 is
verified against the old `pref` manifest block). Appends manifest block `pref_50k`.

Reuses the Phase-3 split/rejection logic (`scripts/build_pref_data.py`) so the
families, length controls, template v1 and row-disjointness rules are identical.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import build_pref_data as bp  # noqa: E402

from tinyllm.sft import TEMPLATE_VERSION, template_sha256, turn_ids  # noqa: E402
from tinyllm.tokenizer import Tokenizer, sha256_file  # noqa: E402

BLOCK_SIZE = 512
DEFAULT_SEED = 1234
DEFAULT_CANDIDATES = 120_000
FAMILY_MIX_TRAIN = (
    ("shuffle_sentences", 20_000),
    ("swap_last_two", 15_000),
    ("wrong_story", 10_000),
    ("truncated", 5_000),
)
FAMILY_MIX_DEV = (
    ("shuffle_sentences", 400),
    ("swap_last_two", 300),
    ("wrong_story", 200),
    ("truncated", 100),
)
FAMILIES = tuple(name for name, _ in FAMILY_MIX_TRAIN)


def _write(path: Path, rows: list[dict]) -> None:
    bp._write_jsonl(path, rows)


def cmd_build(args) -> int:
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = (ROOT / data_dir).resolve()
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    old_pref = manifest.get("pref")
    if not old_pref:
        raise SystemExit("manifest has no old `pref` block; run Phase-3 builder first")
    tok = Tokenizer.load(data_dir / "tok2048.model")
    if len(tok) != 2048:
        raise SystemExit(f"expected tok2048, got vocab {len(tok)}")
    print("reading expanded candidate pool from parquet ...", flush=True)
    train_pool, _reserved_pool = bp._read_pools(
        data_dir, tok, args.seed, args.candidates
    )
    need_total = sum(n for _, n in FAMILY_MIX_TRAIN) + sum(n for _, n in FAMILY_MIX_DEV)
    print(f"candidate pool: {len(train_pool)} (need {need_total})", flush=True)
    if len(train_pool) < need_total:
        raise SystemExit(f"train pool {len(train_pool)} too small; raise --candidates")
    used_hashes: set[str] = set()
    used_rows: set[int] = set()
    train_rows, train_drop = bp._build_split(
        "train_50k", train_pool, tok, FAMILY_MIX_TRAIN, args.seed, used_hashes, used_rows
    )
    dev_rows, dev_drop = bp._build_split(
        "dev_50k", train_pool, tok, FAMILY_MIX_DEV, args.seed + 1, used_hashes, used_rows
    )
    total_rows = int(manifest["total_rows"])
    for name, rows in (("train", train_rows), ("dev", dev_rows)):
        for r in rows:
            if not (bp.TRAIN_START <= r["row"] < total_rows):
                raise SystemExit(f"{name}: row {r['row']} outside train range")
    out_dir = data_dir / "processed"
    train_path = out_dir / "pref_train_50k.jsonl"
    dev_path = out_dir / "pref_dev_50k.jsonl"
    _write(train_path, train_rows)
    _write(dev_path, dev_rows)

    heldout_path = ROOT / old_pref["heldout"]["file"]
    heldout_sha = sha256_file(heldout_path)
    if heldout_sha != old_pref["heldout"]["sha256"]:
        raise SystemExit("heldout file SHA differs from old pref block; refusing to continue")
    # old files must still match old manifest (untouched check)
    for part in ("train", "dev", "heldout"):
        p = ROOT / old_pref[part]["file"]
        if sha256_file(p) != old_pref[part]["sha256"]:
            raise SystemExit(f"old pref/{part} unchanged check failed")

    builder = Path(__file__).resolve()
    builder_sha = sha256_file(builder)
    block = {
        "version": 2,
        "builder": str(builder.relative_to(ROOT)),
        "builder_sha256": builder_sha,
        "seed": args.seed,
        "candidates": args.candidates,
        "block_size": BLOCK_SIZE,
        "template_version": TEMPLATE_VERSION,
        "template_sha256": template_sha256(),
        "families": list(FAMILIES),
        "family_mix_train": {f: n for f, n in FAMILY_MIX_TRAIN},
        "family_mix_dev": {f: n for f, n in FAMILY_MIX_DEV},
        "family_mix_heldout": old_pref["family_mix_heldout"],
        "length_control": old_pref["length_control"],
        "note": (
            "Recipe J expanded preference pairs (2.5x, hard families 50%); "
            "corpus-derived corruptions, no human preference labels; old pref block untouched"
        ),
        "base_pref": {
            "train": {
                "file": old_pref["train"]["file"],
                "sha256": old_pref["train"]["sha256"],
                "pairs": old_pref["train"]["pairs"],
            },
            "dev": {
                "file": old_pref["dev"]["file"],
                "sha256": old_pref["dev"]["sha256"],
                "pairs": old_pref["dev"]["pairs"],
            },
            "heldout": {
                "file": old_pref["heldout"]["file"],
                "sha256": old_pref["heldout"]["sha256"],
                "pairs": old_pref["heldout"]["pairs"],
            },
        },
        "train": {
            "file": str(train_path.relative_to(ROOT)),
            "sha256": sha256_file(train_path),
            "rows": [bp.TRAIN_START, total_rows],
            **_split_stats(train_rows),
        },
        "dev": {
            "file": str(dev_path.relative_to(ROOT)),
            "sha256": sha256_file(dev_path),
            "rows": [bp.TRAIN_START, total_rows],
            "note": "carved from expanded train rows, disjoint from pref_train_50k; tuning only",
            **_split_stats(dev_rows),
        },
        "heldout": {
            "file": old_pref["heldout"]["file"],
            "sha256": heldout_sha,
            "pairs": old_pref["heldout"]["pairs"],
            "rows": list(bp.RESERVED_ROWS),
            "note": "unchanged Phase-3 held-out file; never rewritten by Recipe J",
        },
        "dropped": {"train": train_drop, "dev": dev_drop},
    }
    manifest["pref_50k"] = block
    scripts = manifest.setdefault("scripts_sha256", {})
    scripts[str(builder.relative_to(ROOT))] = builder_sha
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "train": block["train"]["pairs"],
                "dev": block["dev"]["pairs"],
                "train_families": block["train"]["families"],
                "dev_families": block["dev"]["families"],
                "heldout_sha_unchanged": True,
                "train_sha256": block["train"]["sha256"],
                "dev_sha256": block["dev"]["sha256"],
            },
            indent=2,
        )
    )
    print(f"pref_50k data: train {len(train_rows)}, dev {len(dev_rows)}")
    return 0


def _split_stats(rows: list[dict]) -> dict:
    return bp._split_stats(rows)


def cmd_check(args) -> int:
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = (ROOT / data_dir).resolve()
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    block = manifest.get("pref_50k")
    if not block:
        print("FAIL: manifest has no `pref_50k` block", file=sys.stderr)
        return 1
    old_pref = manifest.get("pref")
    if not old_pref:
        print("FAIL: manifest has no old `pref` block", file=sys.stderr)
        return 1
    tok = Tokenizer.load(data_dir / "tok2048.model")
    bad: list[str] = []
    if block.get("template_version") != TEMPLATE_VERSION:
        bad.append("template_version mismatch")
    if block.get("template_sha256") != template_sha256():
        bad.append("template_sha256 mismatch")
    expected = {
        "train": (FAMILY_MIX_TRAIN, bp.TRAIN_START, int(manifest["total_rows"])),
        "dev": (FAMILY_MIX_DEV, bp.TRAIN_START, int(manifest["total_rows"])),
    }
    for part, (mix, lo, hi) in expected.items():
        info = block[part]
        path = ROOT / info["file"]
        if not path.exists():
            bad.append(f"{part}: {info['file']} missing")
            continue
        if sha256_file(path) != info["sha256"]:
            bad.append(f"{part}: sha mismatch")
        rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
        if len(rows) != info["pairs"]:
            bad.append(f"{part}: {len(rows)} rows != pairs {info['pairs']}")
        want = {f: n for f, n in mix}
        got = Counter(r["family"] for r in rows)
        if dict(got) != want:
            bad.append(f"{part}: families {dict(got)} != {want}")
        for r in rows:
            if not (lo <= r["row"] < hi):
                bad.append(f"{part}: row {r['row']} outside [{lo}, {hi})")
                break
            if not r.get("question") or not r.get("chosen") or not r.get("rejected"):
                bad.append(f"{part}: empty text field")
                break
            if r["chosen"] == r["rejected"]:
                bad.append(f"{part}: chosen == rejected")
                break
            p_ids, c_ids = turn_ids(tok, r["question"], r["chosen"])
            _, rj_ids = turn_ids(tok, r["question"], r["rejected"])
            if len(c_ids) != r["chosen_tokens"] or len(rj_ids) != r["rejected_tokens"]:
                bad.append(f"{part}: token length field mismatch row {r['row']}")
                break
            if len(c_ids) < 64 or len(p_ids) + len(c_ids) > BLOCK_SIZE:
                bad.append(f"{part}: chosen outside SFT window row {r['row']}")
                break
            if len(p_ids) + len(rj_ids) > BLOCK_SIZE:
                bad.append(f"{part}: rejected exceeds block row {r['row']}")
                break
            fam = r["family"]
            if fam in ("shuffle_sentences", "swap_last_two") and len(c_ids) != len(rj_ids):
                bad.append(f"{part}: {fam} not exact length row {r['row']}")
                break
            if fam == "wrong_story":
                if abs(len(rj_ids) - len(c_ids)) > 0.05 * len(c_ids) + 1e-9:
                    bad.append(f"{part}: wrong_story outside +-5% row {r['row']}")
                    break
            if fam == "truncated" and len(rj_ids) >= len(c_ids):
                bad.append(f"{part}: truncated not shorter row {r['row']}")
                break
    tr_path = ROOT / block["train"]["file"]
    dv_path = ROOT / block["dev"]["file"]
    if tr_path.exists() and dv_path.exists():
        tr = {json.loads(line)["row"] for line in open(tr_path, encoding="utf-8")}
        dv = {json.loads(line)["row"] for line in open(dv_path, encoding="utf-8")}
        if tr & dv:
            bad.append(f"train/dev share {len(tr & dv)} rows")
    # held-out file must equal the old pref block's heldout sha
    heldout_path = ROOT / old_pref["heldout"]["file"]
    if sha256_file(heldout_path) != old_pref["heldout"]["sha256"]:
        bad.append("heldout file differs from old pref block")
    if block["heldout"]["sha256"] != old_pref["heldout"]["sha256"]:
        bad.append("pref_50k heldout sha differs from old pref block")
    if bad:
        for b in bad:
            print(f"FAIL: {b}", file=sys.stderr)
        return 1
    print(
        f"pref_50k manifest OK: train {block['train']['pairs']}, dev {block['dev']['pairs']}, "
        f"heldout {block['heldout']['pairs']} unchanged (families {block['families']})"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd")
    for name in ("build", "check"):
        p = sub.add_parser(name)
        p.add_argument("--data-dir", default="data")
        if name == "build":
            p.add_argument("--seed", type=int, default=DEFAULT_SEED)
            p.add_argument("--candidates", type=int, default=DEFAULT_CANDIDATES)
            p.set_defaults(func=cmd_build)
        else:
            p.set_defaults(func=cmd_check)
    args = ap.parse_args(argv)
    if not getattr(args, "func", None):
        ap.print_help()
        return 2
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
