#!/usr/bin/env python3
"""Phase 2 SFT data builder: TinyStories stories -> template instruction pairs.

PLAN (TinyLLM-plan) section 13.2:

  template (one turn, chapter-26 E5 form):
      <s> User: {question} </s> <s> Assistant: {story} </s>
  train pairs:  derived only from train rows 20,000+ (20,000 pairs by default)
  held-out pairs: reserved rows 5,000-9,999 (Phase 2 evaluation set, never trained on)

Writes data/processed/sft_{train,heldout}.jsonl (one {row, question, story} per line)
and appends the manifest `sft` block. `--check` verifies the block and the file hashes.

    python3 scripts/build_sft_data.py                 # build (needs data/raw + tok2048)
    python3 scripts/build_sft_data.py --check         # verify manifest sft block
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tinyllm.data import read_parquet_text  # noqa: E402
from tinyllm.sft import TEMPLATE, TEMPLATE_VERSION, template_sha256, turn_ids  # noqa: E402
from tinyllm.tokenizer import Tokenizer, sha256_file  # noqa: E402

TEST_ROWS = (0, 5_000)
RESERVED_ROWS = (5_000, 10_000)
VAL_ROWS = (10_000, 20_000)
TRAIN_START = 20_000

# The rendered turn is tinyllm.sft.TEMPLATE / turn_ids: chapter-26 E5 construction
# (BOS/EOS are token ids, not text; the prompt ends after the `Assistant:` role pieces).

BLOCK_SIZE = 512
MIN_RESPONSE_TOKENS = 64
MIN_PROMPT_TOKENS = 4
DEFAULT_PAIRS = 20_000
DEFAULT_SEED = 1234
CANDIDATES = 60_000

SUBJECT_PATTERNS = (
    re.compile(
        r"^(?:Once upon a time|Once|One day),?\s+[^.]*?\bthere (?:was|lived)\s+"
        r"((?:a|an)\s+[^.,;]+?)(?:\s+named\s+([A-Z][A-Za-z]+))?"
        r"(?=[.,;]|\s+(?:who|that|and)\b|$)"
    ),
    re.compile(
        r"^(?:Once upon a time|Once|One day),?\s+((?:a|an)\s+[^.,;]+?)\s+named\s+"
        r"([A-Z][A-Za-z]+)"
    ),
)
SUBJECT_FORMS = (
    "Write a short story about {x}.",
    "Tell me a story about {x}.",
    "Write a story about {x} for a child.",
)
BEGIN_FORM = 'Tell a short story that begins with "{sentence}"'


def normalize(text: str) -> str:
    return " ".join(str(text).split())


def first_sentence(story: str) -> str:
    head = story.split(".", 1)[0].strip()
    return head


def subject_of(story: str) -> str | None:
    """Return the story's subject phrase (e.g. 'a little girl named Lily') or None."""
    for pat in SUBJECT_PATTERNS:
        m = pat.match(story)
        if m:
            subj = m.group(1).strip()
            name = m.group(2)
            return f"{subj} named {name}" if name else subj
    return None


def make_question(story: str, rng: random.Random) -> str:
    """Deterministic question for a story; falls back to the opening-line form."""
    subj = subject_of(story)
    if subj is None:
        return BEGIN_FORM.format(sentence=first_sentence(story))
    forms = (*SUBJECT_FORMS, BEGIN_FORM)
    form = forms[rng.randrange(len(forms))]
    if form == BEGIN_FORM:
        return form.format(sentence=first_sentence(story))
    return form.format(x=subj)


def build_pair(
    row: int, story: str, tok: Tokenizer, *, seed: int = DEFAULT_SEED, block_size: int = BLOCK_SIZE
) -> tuple[dict, list[int], list[int]] | tuple[None, str]:
    """Build one pair; returns (pair, prompt_ids, response_ids) or (None, drop_reason)."""
    if not story or not story.isascii():
        return None, "non_ascii"
    rng = random.Random(seed * 1_000_003 + row)
    question = make_question(story, rng)
    p_ids, r_ids = turn_ids(tok, question, story)
    if len(r_ids) < MIN_RESPONSE_TOKENS:
        return None, "too_short"
    if len(p_ids) < MIN_PROMPT_TOKENS:
        return None, "prompt_too_short"
    if len(p_ids) + len(r_ids) > block_size:
        return None, "too_long"
    if tok.count_unk(p_ids) or tok.count_unk(r_ids):
        return None, "unk"
    return {"row": row, "question": question, "story": story}, p_ids, r_ids


def _data_dir(arg: str) -> Path:
    path = Path(arg)
    return path if path.is_absolute() else (ROOT / path).resolve()


def _load_manifest(data_dir: Path) -> dict:
    return json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))


def cmd_build(args) -> int:
    data_dir = _data_dir(args.data_dir)
    out_dir = data_dir / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest(data_dir)
    total_rows = int(manifest["total_rows"])
    tok = Tokenizer.load(data_dir / "tok2048.model")
    if len(tok) != 2048:
        raise SystemExit(f"expected tok2048, got vocab {len(tok)}")

    lo, hi = RESERVED_ROWS
    if TRAIN_START >= total_rows:
        raise SystemExit("train rows empty")
    rng_sample = random.Random(args.seed)
    candidates = rng_sample.sample(range(TRAIN_START, total_rows), args.candidates)
    cand_set = set(candidates)
    reserved_set = set(range(lo, hi))

    reserved_texts: dict[int, str] = {}
    train_texts: dict[int, str] = {}
    raw_path = data_dir / "raw" / "tinystories_gpt4_clean.parquet"
    for i, raw_text in enumerate(read_parquet_text(raw_path, column="text")):
        if i in reserved_set:
            reserved_texts[i] = normalize(raw_text)
        elif i in cand_set:
            train_texts[i] = normalize(raw_text)

    dropped = {
        "non_ascii": 0,
        "too_short": 0,
        "too_long": 0,
        "prompt_too_short": 0,
        "unk": 0,
        "duplicate": 0,
    }
    seen_story_hashes: set[str] = set()
    kept: list[tuple[dict, int]] = []
    want = args.pairs + args.dev_pairs
    for row in candidates:
        text = train_texts.get(row)
        if text is None:
            dropped["non_ascii"] += 1
            continue
        res = build_pair(row, text, tok, seed=args.seed, block_size=args.block_size)
        if res[0] is None:
            dropped[res[1]] += 1
            continue
        pair, p_ids, r_ids = res
        h = hashlib.sha256(pair["story"].encode("utf-8")).hexdigest()
        if h in seen_story_hashes:
            dropped["duplicate"] += 1
            continue
        seen_story_hashes.add(h)
        kept.append((pair, len(r_ids)))
        if len(kept) >= want:
            break
    if len(kept) < want:
        raise SystemExit(f"only {len(kept)} pairs available, wanted {want}: raise --candidates")

    dev_pairs: list[tuple[dict, int]] = []
    train_kept = kept
    if args.dev_pairs > 0:
        rng_dev = random.Random(args.seed + 1)
        dev_idx = set(rng_dev.sample(range(len(kept)), args.dev_pairs))
        dev_pairs = [k for i, k in enumerate(kept) if i in dev_idx]
        train_kept = [k for i, k in enumerate(kept) if i not in dev_idx]

    train_pairs = [p for p, _ in train_kept]
    train_scored = sum(n for _, n in train_kept)
    dev_scored = sum(n for _, n in dev_pairs)

    heldout: list[tuple[dict, int]] = []
    for row in range(lo, hi):
        text = reserved_texts.get(row, "")
        res = build_pair(row, text, tok, seed=args.seed, block_size=args.block_size)
        if res[0] is None:
            dropped[res[1]] += 1
            continue
        pair, _, r_ids = res
        heldout.append((pair, len(r_ids)))
    heldout_pairs = [p for p, _ in heldout]
    heldout_scored = sum(n for _, n in heldout)

    suffix = f"_{args.tag}" if args.tag else ""
    train_path = out_dir / f"sft_train{suffix}.jsonl"
    heldout_path = out_dir / f"sft_heldout{suffix}.jsonl"
    dev_path = out_dir / f"sft_dev{suffix}.jsonl"
    outputs = [(train_path, train_pairs), (heldout_path, heldout_pairs)]
    if dev_pairs:
        outputs.append((dev_path, [p for p, _ in dev_pairs]))
    for path, rows in outputs:
        with open(path, "w", encoding="utf-8") as f:
            for pair in rows:
                f.write(json.dumps(pair, ensure_ascii=False) + "\n")

    builder = Path(__file__).resolve()
    train_entry = {
        "file": str(train_path.relative_to(ROOT)),
        "sha256": sha256_file(train_path),
        "pairs": len(train_pairs),
        "scored_tokens": train_scored,
        "rows": [TRAIN_START, total_rows],
        "candidates_read": args.candidates,
    }
    heldout_entry = {
        "file": str(heldout_path.relative_to(ROOT)),
        "sha256": sha256_file(heldout_path),
        "pairs": len(heldout_pairs),
        "scored_tokens": heldout_scored,
        "rows": [lo, hi],
    }
    dev_entry = None
    if dev_pairs:
        dev_entry = {
            "file": str(dev_path.relative_to(ROOT)),
            "sha256": sha256_file(dev_path),
            "pairs": len(dev_pairs),
            "scored_tokens": dev_scored,
            "rows": [TRAIN_START, total_rows],
            "note": "carved from the training rows (seed+1); tuning only, never trained on",
        }
    builder_sha = sha256_file(builder)
    if args.tag:
        sft = manifest.setdefault("sft", {})
        variants = sft.setdefault("variants", {})
        variants[args.tag] = {
            "tag": args.tag,
            "seed": args.seed,
            "block_size": args.block_size,
            "template_version": TEMPLATE_VERSION,
            "builder_sha256": builder_sha,
            "train": train_entry,
            "dev": dev_entry,
            "heldout": heldout_entry,
            "dropped": dropped,
        }
        entry_for_out = variants[args.tag]
    else:
        manifest["sft"] = {
            "template_version": TEMPLATE_VERSION,
            "template": TEMPLATE,
            "template_sha256": template_sha256(),
            "builder": str(builder.relative_to(ROOT)),
            "builder_sha256": builder_sha,
            "seed": args.seed,
            "block_size": args.block_size,
            "min_response_tokens": MIN_RESPONSE_TOKENS,
            "train": train_entry,
            "dev": dev_entry,
            "heldout": heldout_entry,
            "dropped": dropped,
        }
        entry_for_out = manifest["sft"]
    if manifest.get("sft", {}).get("variants") is not None:
        pass  # tag path already set above
    scripts = manifest.setdefault("scripts_sha256", {})
    scripts[str(builder.relative_to(ROOT))] = builder_sha
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if not args.quiet:
        print(json.dumps(entry_for_out, indent=2))
    print(
        f"sft data [{args.tag or 'base'}]: train {len(train_pairs)} pairs "
        f"({train_scored} scored tokens), dev {len(dev_pairs)} pairs, "
        f"heldout {len(heldout_pairs)} pairs ({heldout_scored} scored tokens), "
        f"dropped {sum(dropped.values())}"
    )
    return 0


def cmd_check(args) -> int:
    data_dir = _data_dir(args.data_dir)
    manifest = _load_manifest(data_dir)
    sft = manifest.get("sft")
    if not sft:
        print("FAIL: manifest has no `sft` block; run scripts/build_sft_data.py", file=sys.stderr)
        return 1
    bad = []
    if sft.get("template_version") != TEMPLATE_VERSION:
        bad.append(f"template_version {sft.get('template_version')} != {TEMPLATE_VERSION}")
    if sft.get("template_sha256") != template_sha256():
        bad.append("template_sha256 does not match TEMPLATE")
    for part in ("train", "heldout"):
        info = sft[part]
        path = ROOT / info["file"]
        if not path.exists():
            bad.append(f"{info['file']}: missing")
            continue
        if sha256_file(path) != info["sha256"]:
            bad.append(f"{info['file']}: sha mismatch")
        pairs = sum(1 for _ in open(path, encoding="utf-8"))
        if pairs != info["pairs"]:
            bad.append(f"{info['file']}: {pairs} lines != pairs {info['pairs']}")
        lo, hi = info["rows"]
        with open(path, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)["row"]
                if not (lo <= row < hi):
                    bad.append(f"{info['file']}: row {row} outside [{lo}, {hi})")
                    break
    if sft["train"]["rows"][0] != TRAIN_START:
        bad.append("train rows do not start at 20,000")
    if tuple(sft["heldout"]["rows"]) != RESERVED_ROWS:
        bad.append("heldout rows are not the reserved split")
    for tag, var in (sft.get("variants") or {}).items():
        if var.get("template_version") != TEMPLATE_VERSION:
            bad.append(f"variant {tag}: template_version mismatch")
        for part in ("train", "dev", "heldout"):
            info = var.get(part)
            if not info:
                continue
            path = ROOT / info["file"]
            if not path.exists():
                bad.append(f"variant {tag} {part}: {info['file']} missing")
                continue
            if sha256_file(path) != info["sha256"]:
                bad.append(f"variant {tag} {part}: sha mismatch")
            lo2, hi2 = info["rows"]
            for line in open(path, encoding="utf-8"):
                row = json.loads(line)["row"]
                if not (lo2 <= row < hi2):
                    bad.append(f"variant {tag} {part}: row {row} outside [{lo2}, {hi2})")
                    break
    if bad:
        for b in bad:
            print(f"FAIL: {b}", file=sys.stderr)
        return 1
    if not args.quiet:
        print(
            f"sft manifest OK: train {sft['train']['pairs']} pairs, "
            f"heldout {sft['heldout']['pairs']} pairs, template v{sft['template_version']}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd")
    for name in ("build", "check"):
        p = sub.add_parser(name)
        p.add_argument("--data-dir", default="data")
        p.add_argument("--quiet", action="store_true")
        if name == "build":
            p.add_argument("--pairs", type=int, default=DEFAULT_PAIRS)
            p.add_argument("--dev-pairs", type=int, default=0,
                           help="carve this many training pairs into a dev file (for tuning)")
            p.add_argument("--seed", type=int, default=DEFAULT_SEED)
            p.add_argument("--block-size", type=int, default=BLOCK_SIZE)
            p.add_argument("--candidates", type=int, default=CANDIDATES)
            p.add_argument("--tag", default="",
                           help="write tagged files (sft_train_<tag>.jsonl) and a manifest variant")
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
