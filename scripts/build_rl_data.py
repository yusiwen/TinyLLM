#!/usr/bin/env python3
"""Phase 3 verifiable constraint-task builder (PLAN section 15.3).

TinyStories has no arithmetic/factual QA, so these tasks are constraint satisfaction,
not truth. Prompts are template-v1 user turns derived from story subjects. Four
families: subject, two_subjects, target_word, three_sentences.

Sources:
  train     data/processed/sft_train_100k.jsonl   (train rows >= 20,000)
  dev       data/processed/sft_dev_100k.jsonl     (carved train rows; diagnostics)
  heldout   data/processed/sft_heldout_100k.jsonl (reserved rows 5,000-9,999)

Writes data/processed/rlvr_{train,dev,heldout}.jsonl and appends the manifest `rlvr`
block. `--check` re-hashes and re-validates every prompt.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import build_sft_data as bs  # noqa: E402

from tinyllm.sft import TEMPLATE_VERSION, template_sha256  # noqa: E402
from tinyllm.tokenizer import Tokenizer, sha256_file  # noqa: E402

RESERVED_ROWS = (5_000, 10_000)
TRAIN_START = 20_000
DEFAULT_SEED = 1234
FAMILIES = ("subject", "two_subjects", "target_word", "three_sentences")
TARGETS = {
    "train": 1_200,  # per family -> 4,800
    "dev": 100,  # per family -> 400
    "heldout": 200,  # per family -> 800
}
STOPWORDS = {
    "once",
    "upon",
    "time",
    "there",
    "was",
    "were",
    "with",
    "that",
    "this",
    "have",
    "from",
    "they",
    "them",
    "then",
    "when",
    "what",
    "said",
    "very",
    "some",
    "into",
    "over",
    "just",
    "like",
    "went",
    "named",
    "little",
    "their",
    "would",
    "could",
    "should",
    "about",
    "after",
    "before",
    "because",
    "every",
    "other",
    "also",
    "more",
    "most",
    "only",
    "will",
    "been",
    "being",
    "your",
    "you",
    "she",
    "her",
    "his",
    "him",
    "his",
    "one",
    "day",
    "who",
    "had",
    "has",
    "but",
    "for",
    "not",
    "are",
    "all",
    "out",
    "too",
    "can",
}
WORD_RE = re.compile(r"[A-Za-z]{4,}")


def normalize(text: str) -> str:
    return " ".join(str(text).split())


def _read_pairs(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def _base_prompt(story: str) -> dict | None:
    subj = bs.subject_of(story)
    if not subj:
        return None
    return {"subject": normalize(subj), "story": story}


def _target_word(story: str, rng: random.Random) -> str:
    words = sorted(set(w.lower() for w in WORD_RE.findall(story)))
    preferred = [w for w in words if w not in STOPWORDS]
    pool = preferred or words
    if not pool:
        return ""
    return pool[rng.randrange(len(pool))]


def _build_split(
    split: str,
    pairs: list[dict],
    seed: int,
    *,
    row_lo: int,
    row_hi: int,
) -> list[dict]:
    want_per_family = TARGETS[split]
    rows = list(pairs)
    rng = random.Random(seed)
    rng.shuffle(rows)
    bases = []
    for pair in rows:
        if not (row_lo <= int(pair["row"]) < row_hi):
            continue
        base = _base_prompt(pair["story"])
        if base is None:
            continue
        bases.append({"row": int(pair["row"]), "question": pair["question"], **base})
    need = want_per_family * len(FAMILIES)
    if len(bases) < need + max(10, want_per_family // 4):
        raise SystemExit(f"{split}: only {len(bases)} subject-bearing stories; need {need}+")
    # distinct base stories per family: fan out through a shuffled round-robin
    out: list[dict] = []
    cursor = 0
    per_family: list[list[dict]] = [[] for _ in FAMILIES]
    subjects = [b["subject"] for b in bases]
    for fi, fam in enumerate(FAMILIES):
        need_f = want_per_family
        while len(per_family[fi]) < need_f:
            if cursor >= len(bases):
                raise SystemExit(f"{split}: ran out of bases for {fam}")
            b = bases[cursor]
            cursor += 1
            r = random.Random(seed * 1_000_003 + b["row"] * 97 + fi)
            item = {
                "id": "",
                "split": split,
                "row": b["row"],
                "family": fam,
                "subject": b["subject"],
            }
            if fam == "subject":
                prompt = f"Tell me a story about {b['subject']}."
                item["prompt"] = prompt
                item["checks"] = {"subject": b["subject"]}
            elif fam == "two_subjects":
                other = None
                for _ in range(200):
                    cand = subjects[r.randrange(len(subjects))]
                    if cand != b["subject"]:
                        other = cand
                        break
                if other is None:
                    raise SystemExit(f"{split}: could not find a distinct second subject")
                item["prompt"] = f"Tell me a story about {b['subject']} and {other}."
                item["checks"] = {"subject": b["subject"], "subject2": other}
            elif fam == "target_word":
                word = _target_word(b["story"], r)
                if not word:
                    continue
                item["prompt"] = (
                    f'Tell me a story about {b["subject"]} that uses the word "{word}".'
                )
                item["checks"] = {"subject": b["subject"], "word": word}
            elif fam == "three_sentences":
                item["prompt"] = f"Tell me a story about {b['subject']} in exactly three sentences."
                item["checks"] = {"subject": b["subject"], "sentences": 3}
            per_family[fi].append(item)
    for fi, fam in enumerate(FAMILIES):
        for j, item in enumerate(per_family[fi]):
            item["id"] = f"{split}-{fam}-{j:04d}"
            out.append(item)
    return out


def _entries(rows: list[dict]) -> dict:
    fams = Counter(r["family"] for r in rows)
    return {
        "prompts": len(rows),
        "families": {f: fams.get(f, 0) for f in FAMILIES},
        "rows_min": min(r["row"] for r in rows),
        "rows_max": max(r["row"] for r in rows),
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def cmd_build(args) -> int:
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = (ROOT / data_dir).resolve()
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    processed = data_dir / "processed"
    sources = {
        "train": processed / "sft_train_100k.jsonl",
        "dev": processed / "sft_dev_100k.jsonl",
        "heldout": processed / "sft_heldout_100k.jsonl",
    }
    for name, path in sources.items():
        if not path.exists():
            raise SystemExit(f"{path} missing: run scripts/build_sft_data.py first")
    splits = {}
    for name, path in sources.items():
        if name == "train":
            lo, hi = TRAIN_START, int(manifest["total_rows"])
        elif name == "heldout":
            lo, hi = RESERVED_ROWS
        else:
            lo, hi = TRAIN_START, int(manifest["total_rows"])
        splits[name] = _build_split(
            name,
            _read_pairs(path),
            args.seed + {"train": 0, "dev": 1, "heldout": 2}[name],
            row_lo=lo,
            row_hi=hi,
        )
    paths = {
        "train": processed / "rlvr_train.jsonl",
        "dev": processed / "rlvr_dev.jsonl",
        "heldout": processed / "rlvr_heldout.jsonl",
    }
    for name in ("train", "dev", "heldout"):
        _write_jsonl(paths[name], splits[name])
    builder = Path(__file__).resolve()
    verifier = ROOT / "tinyllm" / "verify.py"
    builder_sha = sha256_file(builder)
    verifier_sha = sha256_file(verifier) if verifier.exists() else None
    block = {
        "version": 1,
        "builder": str(builder.relative_to(ROOT)),
        "builder_sha256": builder_sha,
        "verifier": str(verifier.relative_to(ROOT)),
        "verifier_sha256": verifier_sha,
        "seed": args.seed,
        "families": list(FAMILIES),
        "targets_per_family": TARGETS,
        "reward": "binary: all checks pass -> 1, else 0; per-check breakdown logged",
        "template_version": TEMPLATE_VERSION,
        "template_sha256": template_sha256(),
        "note": "constraint satisfaction, not truth; no factual/math ground truth in TinyStories",
        "sources": {k: str(v.relative_to(ROOT)) for k, v in sources.items()},
    }
    for name in ("train", "dev", "heldout"):
        lo, hi = RESERVED_ROWS if name == "heldout" else (TRAIN_START, int(manifest["total_rows"]))
        block[name] = {
            "file": str(paths[name].relative_to(ROOT)),
            "sha256": sha256_file(paths[name]),
            "rows": [lo, hi],
            **_entries(splits[name]),
        }
    manifest["rlvr"] = block
    scripts = manifest.setdefault("scripts_sha256", {})
    scripts[str(builder.relative_to(ROOT))] = builder_sha
    if verifier_sha:
        scripts[str(verifier.relative_to(ROOT))] = verifier_sha
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({k: block[k]["prompts"] for k in ("train", "dev", "heldout")}, indent=2))
    print(
        f"rlvr data: train {len(splits['train'])}, dev {len(splits['dev'])}, "
        f"heldout {len(splits['heldout'])}"
    )
    return 0


def cmd_check(args) -> int:
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = (ROOT / data_dir).resolve()
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    block = manifest.get("rlvr")
    if not block:
        print("FAIL: manifest has no `rlvr` block", file=sys.stderr)
        return 1
    tok = Tokenizer.load(data_dir / "tok2048.model")
    bad: list[str] = []
    if block.get("template_version") != TEMPLATE_VERSION:
        bad.append("template_version mismatch")
    if block.get("template_sha256") != template_sha256():
        bad.append("template_sha256 mismatch")
    verifier = ROOT / "tinyllm" / "verify.py"
    if not verifier.exists():
        bad.append("tinyllm/verify.py missing")
    else:
        if block.get("verifier_sha256") != sha256_file(verifier):
            bad.append("verifier sha mismatch")
    for name in ("train", "dev", "heldout"):
        info = block[name]
        path = ROOT / info["file"]
        if not path.exists():
            bad.append(f"{name}: {info['file']} missing")
            continue
        if sha256_file(path) != info["sha256"]:
            bad.append(f"{name}: sha mismatch")
        rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
        if len(rows) != info["prompts"]:
            bad.append(f"{name}: {len(rows)} lines != prompts {info['prompts']}")
        got = Counter(r["family"] for r in rows)
        want = {f: TARGETS[name] for f in FAMILIES}
        if dict(got) != want:
            bad.append(f"{name}: families {dict(got)} != {want}")
        lo, hi = info["rows"]
        ids = set()
        for r in rows:
            if not (lo <= int(r["row"]) < hi):
                bad.append(f"{name}: row {r['row']} outside [{lo}, {hi})")
                break
            if r["id"] in ids:
                bad.append(f"{name}: duplicate id {r['id']}")
                break
            ids.add(r["id"])
            if not r.get("prompt") or not isinstance(r.get("checks"), dict):
                bad.append(f"{name}: malformed prompt/checks")
                break
            if tok.count_unk(tok.encode(r["prompt"])):
                bad.append(f"{name}: unk in prompt {r['id']}")
                break
            if not r["checks"].get("subject"):
                bad.append(f"{name}: missing subject check {r['id']}")
                break
            if r["family"] == "two_subjects" and not r["checks"].get("subject2"):
                bad.append(f"{name}: missing subject2 check {r['id']}")
                break
            if r["family"] == "target_word" and not r["checks"].get("word"):
                bad.append(f"{name}: missing word check {r['id']}")
                break
            if r["family"] == "three_sentences" and r["checks"].get("sentences") != 3:
                bad.append(f"{name}: sentence check not 3 {r['id']}")
                break
    if bad:
        for b in bad:
            print(f"FAIL: {b}", file=sys.stderr)
        return 1
    print(
        f"rlvr manifest OK: train {block['train']['prompts']}, dev {block['dev']['prompts']}, "
        f"heldout {block['heldout']['prompts']}"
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
