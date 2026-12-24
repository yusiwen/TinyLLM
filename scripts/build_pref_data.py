#!/usr/bin/env python3
"""Phase 3 preference-pair builder (PLAN section 15.2).

Pairs are derived from training rows only; the reserved rows (5,000-9,999) are used
only for the held-out evaluation file and are never written to a train/dev file.
For each chosen story the question uses the Phase-2 template v1 builder
(`scripts/build_sft_data.py`), chosen = the actual story, and rejected is one of:

  shuffle_sentences  same sentences permuted; requires exact token-length equality
  swap_last_two      only the last two sentences swapped; exact token-length equality
  wrong_story        another story whose response is token-length matched within +-5 %
  truncated          sentence-boundary cut at roughly half the sentences (shorter by
                     construction; the plan amendment records that length control is
                     exact for shuffle/swap, +-5 % for wrong_story, and measured but
                     not constrained for truncated)

Writes data/processed/pref_{train,dev,heldout}.jsonl and appends the manifest `pref`
block. `--check` re-hashes and re-validates every row.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import build_sft_data as bs  # noqa: E402

from tinyllm.data import read_parquet_text  # noqa: E402
from tinyllm.sft import (  # noqa: E402
    TEMPLATE_VERSION,
    template_sha256,
    turn_ids,
)
from tinyllm.tokenizer import EOS_ID, Tokenizer, sha256_file  # noqa: E402

RESERVED_ROWS = (5_000, 10_000)
TRAIN_START = 20_000
BLOCK_SIZE = 512
DEFAULT_SEED = 1234
DEFAULT_CANDIDATES = 80_000
FAMILY_MIX_TRAIN = (
    ("shuffle_sentences", 10_000),
    ("swap_last_two", 5_000),
    ("wrong_story", 3_000),
    ("truncated", 2_000),
)
FAMILY_MIX_DEV = (
    ("shuffle_sentences", 500),
    ("swap_last_two", 250),
    ("wrong_story", 150),
    ("truncated", 100),
)
FAMILY_MIX_HELDOUT = (
    ("shuffle_sentences", 1_000),
    ("swap_last_two", 500),
    ("wrong_story", 300),
    ("truncated", 200),
)
FAMILIES = tuple(name for name, _ in FAMILY_MIX_TRAIN)
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def normalize(text: str) -> str:
    return " ".join(str(text).split())


def split_sentences(story: str) -> list[str]:
    return [s.strip() for s in SENTENCE_SPLIT.split(story.strip()) if s.strip()]


def _assistant_prefix(tok: Tokenizer) -> list[int]:
    return tok.encode("Assistant:")


def response_ids(tok: Tokenizer, response: str) -> list[int]:
    """Response token ids exactly as `tinyllm.sft.turn_ids` slices them."""
    prefix = _assistant_prefix(tok)
    full = tok.encode(f"Assistant: {response}")
    if full[: len(prefix)] != prefix:
        raise AssertionError("Assistant: prefix mismatch")
    return full[len(prefix) :] + [EOS_ID]


def _story_hash(story: str) -> str:
    return hashlib.sha256(story.encode("utf-8")).hexdigest()


class Candidate:
    __slots__ = ("row", "question", "story", "resp_len", "prompt_len", "story_hash")

    def __init__(self, row: int, question: str, story: str, prompt_len: int, resp_len: int):
        self.row = row
        self.question = question
        self.story = story
        self.prompt_len = prompt_len
        self.resp_len = resp_len
        self.story_hash = _story_hash(story)

    @property
    def total_len(self) -> int:
        return self.prompt_len + self.resp_len

    def entry(self) -> dict:
        return {
            "row": self.row,
            "question": self.question,
            "story": self.story,
            "resp_len": self.resp_len,
            "prompt_len": self.prompt_len,
        }


def _make_candidate(row: int, story: str, tok: Tokenizer, seed: int) -> Candidate | None:
    res = bs.build_pair(row, story, tok, seed=seed, block_size=BLOCK_SIZE)
    if res[0] is None:
        return None
    pair, p_ids, r_ids = res
    return Candidate(row, pair["question"], pair["story"], len(p_ids), len(r_ids))


def _read_pools(
    data_dir: Path, tok: Tokenizer, seed: int, candidates: int
) -> tuple[list[Candidate], list[Candidate]]:
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    total_rows = int(manifest["total_rows"])
    rng = random.Random(seed)
    train_rows = set(
        rng.sample(range(TRAIN_START, total_rows), min(candidates, total_rows - TRAIN_START))
    )
    reserved_rows = set(range(*RESERVED_ROWS))
    raw_path = data_dir / "raw" / "tinystories_gpt4_clean.parquet"
    train_pool: list[Candidate] = []
    reserved_pool: list[Candidate] = []
    for i, raw_text in enumerate(read_parquet_text(raw_path, column="text")):
        if i in train_rows or i in reserved_rows:
            text = normalize(raw_text)
            cand = _make_candidate(i, text, tok, seed)
            if cand is None:
                continue
            if i in reserved_rows:
                reserved_pool.append(cand)
            else:
                train_pool.append(cand)
    return train_pool, reserved_pool


def _build_rejected(
    fam: str,
    chosen: Candidate,
    pool: list[Candidate],
    by_len: dict[int, list[Candidate]],
    rng: random.Random,
    tok: Tokenizer,
) -> tuple[str, list[int]] | None:
    """Return (rejected_text, rejected_response_ids) or None if no valid negative."""
    chosen_ids = response_ids(tok, chosen.story)
    if len(chosen_ids) != chosen.resp_len:
        raise AssertionError("response ids length mismatch")
    L = len(chosen_ids)
    if fam == "shuffle_sentences":
        sents = split_sentences(chosen.story)
        if len(sents) < 3:
            return None
        order = list(range(len(sents)))
        for _ in range(64):
            rng.shuffle(order)
            if order == list(range(len(sents))):
                continue
            text = " ".join(sents[i] for i in order)
            if text == chosen.story:
                continue
            ids = response_ids(tok, text)
            if len(ids) == L and chosen.prompt_len + len(ids) <= BLOCK_SIZE:
                return text, ids
        return None
    if fam == "swap_last_two":
        sents = split_sentences(chosen.story)
        if len(sents) < 3:
            return None
        swapped = sents[:-2] + [sents[-1], sents[-2]]
        text = " ".join(swapped)
        if text == chosen.story:
            return None
        ids = response_ids(tok, text)
        if len(ids) != L or chosen.prompt_len + len(ids) > BLOCK_SIZE:
            return None
        return text, ids
    if fam == "wrong_story":
        lo = max(1, int(round(0.95 * L)))
        hi = int(round(1.05 * L))
        lengths = [n for n in range(lo, hi + 1) if n in by_len]
        if not lengths:
            return None
        rng.shuffle(lengths)
        for n in lengths:
            options = by_len[n]
            for _ in range(8):
                other = options[rng.randrange(len(options))]
                if other.row == chosen.row or other.story_hash == chosen.story_hash:
                    continue
                if other.story == chosen.story:
                    continue
                ids = response_ids(tok, other.story)
                if len(ids) != other.resp_len or len(ids) != n:
                    continue
                if abs(len(ids) - L) > 0.05 * L:
                    continue
                if chosen.prompt_len + len(ids) > BLOCK_SIZE:
                    continue
                if other.story == chosen.story:
                    continue
                return other.story, ids
        return None
    if fam == "truncated":
        sents = split_sentences(chosen.story)
        if len(sents) < 3:
            return None
        k = max(1, len(sents) // 2)
        text = " ".join(sents[:k])
        if text == chosen.story:
            return None
        ids = response_ids(tok, text)
        if len(ids) >= L or chosen.prompt_len + len(ids) > BLOCK_SIZE:
            return None
        return text, ids
    raise ValueError(f"unknown family {fam}")


def _build_split(
    split: str,
    pool: list[Candidate],
    tok: Tokenizer,
    mix: tuple[tuple[str, int], ...],
    seed: int,
    used_hashes: set[str],
    used_rows: set[int],
) -> tuple[list[dict], dict[str, int]]:
    rng = random.Random(seed)
    order = list(pool)
    rng.shuffle(order)
    by_len: dict[int, list[Candidate]] = defaultdict(list)
    for c in pool:
        by_len[c.resp_len].append(c)
    need = {fam: n for fam, n in mix}
    out: list[dict] = []
    dropped = Counter()
    idx = 0
    while any(v > 0 for v in need.values()):
        if idx >= len(order):
            remaining = {k: v for k, v in need.items() if v > 0}
            raise SystemExit(f"{split}: pool exhausted with remaining targets {remaining}")
        chosen = order[idx]
        idx += 1
        if chosen.row in used_rows:
            continue
        # pick the first family still short, in a deterministic shuffled priority order
        open_fams = [f for f in FAMILIES if need.get(f, 0) > 0]
        if not open_fams:
            break
        # deterministic choose a family with remaining need (largest remaining first)
        fam = max(open_fams, key=lambda f: (need[f], -FAMILIES.index(f)))
        if chosen.story_hash in used_hashes:
            dropped["duplicate_chosen"] += 1
            continue
        res = _build_rejected(fam, chosen, pool, by_len, rng, tok)
        if res is None:
            dropped[f"no_{fam}"] += 1
            continue
        rejected, rids = res
        if rejected == chosen.story:
            dropped["same_text"] += 1
            continue
        out.append(
            {
                "row": chosen.row,
                "question": chosen.question,
                "chosen": chosen.story,
                "rejected": rejected,
                "family": fam,
                "chosen_tokens": chosen.resp_len,
                "rejected_tokens": len(rids),
            }
        )
        used_hashes.add(chosen.story_hash)
        used_rows.add(chosen.row)
        need[fam] -= 1
    return out, dict(dropped)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _split_stats(rows: list[dict]) -> dict:
    fams = Counter(r["family"] for r in rows)
    c_tok = sum(r["chosen_tokens"] for r in rows) / len(rows)
    r_tok = sum(r["rejected_tokens"] for r in rows) / len(rows)
    ratios = [r["rejected_tokens"] / r["chosen_tokens"] for r in rows]
    return {
        "pairs": len(rows),
        "families": {f: fams.get(f, 0) for f in FAMILIES},
        "chosen_tokens_mean": round(c_tok, 3),
        "rejected_tokens_mean": round(r_tok, 3),
        "rejected_over_chosen_min": round(min(ratios), 4),
        "rejected_over_chosen_max": round(max(ratios), 4),
        "exact_length_match": sum(1 for r in rows if r["chosen_tokens"] == r["rejected_tokens"]),
        "rows_min": min(r["row"] for r in rows),
        "rows_max": max(r["row"] for r in rows),
    }


def cmd_build(args) -> int:
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = (ROOT / data_dir).resolve()
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tok = Tokenizer.load(data_dir / "tok2048.model")
    if len(tok) != 2048:
        raise SystemExit(f"expected tok2048, got vocab {len(tok)}")
    print("reading candidate and reserved pools from parquet ...", flush=True)
    train_pool, reserved_pool = _read_pools(data_dir, tok, args.seed, args.candidates)
    print(f"pools: train candidates {len(train_pool)}, reserved {len(reserved_pool)}", flush=True)
    if len(train_pool) < sum(n for _, n in FAMILY_MIX_TRAIN) + sum(n for _, n in FAMILY_MIX_DEV):
        raise SystemExit(f"train pool {len(train_pool)} too small; raise --candidates")
    used_hashes: set[str] = set()
    used_rows: set[int] = set()
    train_rows, train_drop = _build_split(
        "train", train_pool, tok, FAMILY_MIX_TRAIN, args.seed, used_hashes, used_rows
    )
    dev_rows, dev_drop = _build_split(
        "dev", train_pool, tok, FAMILY_MIX_DEV, args.seed + 1, used_hashes, used_rows
    )
    heldout_rows, heldout_drop = _build_split(
        "heldout", reserved_pool, tok, FAMILY_MIX_HELDOUT, args.seed + 2, set(), set()
    )
    # Ensure heldout really comes from reserved rows and train/dev from train rows
    for split_name, rows, lo, hi in (
        ("train", train_rows, TRAIN_START, int(manifest["total_rows"])),
        ("dev", dev_rows, TRAIN_START, int(manifest["total_rows"])),
        ("heldout", heldout_rows, *RESERVED_ROWS),
    ):
        for r in rows:
            if not (lo <= r["row"] < hi):
                raise SystemExit(f"{split_name}: row {r['row']} outside [{lo}, {hi})")
    out_dir = data_dir / "processed"
    paths = {
        "train": out_dir / "pref_train.jsonl",
        "dev": out_dir / "pref_dev.jsonl",
        "heldout": out_dir / "pref_heldout.jsonl",
    }
    for key, rows in (("train", train_rows), ("dev", dev_rows), ("heldout", heldout_rows)):
        _write_jsonl(paths[key], rows)
    builder = Path(__file__).resolve()
    builder_sha = sha256_file(builder)
    block = {
        "version": 1,
        "builder": str(builder.relative_to(ROOT)),
        "builder_sha256": builder_sha,
        "seed": args.seed,
        "block_size": BLOCK_SIZE,
        "template_version": TEMPLATE_VERSION,
        "template_sha256": template_sha256(),
        "families": list(FAMILIES),
        "family_mix_train": {f: n for f, n in FAMILY_MIX_TRAIN},
        "family_mix_dev": {f: n for f, n in FAMILY_MIX_DEV},
        "family_mix_heldout": {f: n for f, n in FAMILY_MIX_HELDOUT},
        "length_control": {
            "shuffle_sentences": "exact token-length equality",
            "swap_last_two": "exact token-length equality",
            "wrong_story": "within +-5% token length",
            "truncated": "shorter by construction; ratio recorded, not constrained "
            "(pre-registration amendment 2026-12-24 before any G3 run)",
        },
        "note": "preference pairs are corpus-derived corruptions; no human preference labels",
        "train": {
            "file": str(paths["train"].relative_to(ROOT)),
            "sha256": sha256_file(paths["train"]),
            "rows": [TRAIN_START, int(manifest["total_rows"])],
            **_split_stats(train_rows),
        },
        "dev": {
            "file": str(paths["dev"].relative_to(ROOT)),
            "sha256": sha256_file(paths["dev"]),
            "rows": [TRAIN_START, int(manifest["total_rows"])],
            "note": "carved from train rows, disjoint from pref_train; tuning/diagnostics only",
            **_split_stats(dev_rows),
        },
        "heldout": {
            "file": str(paths["heldout"].relative_to(ROOT)),
            "sha256": sha256_file(paths["heldout"]),
            "rows": list(RESERVED_ROWS),
            "note": "reserved rows 5,000-9,999; never trained on",
            **_split_stats(heldout_rows),
        },
        "dropped": {
            "train": train_drop,
            "dev": dev_drop,
            "heldout": heldout_drop,
        },
    }
    manifest["pref"] = block
    scripts = manifest.setdefault("scripts_sha256", {})
    scripts[str(builder.relative_to(ROOT))] = builder_sha
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "train": block["train"]["pairs"],
                "dev": block["dev"]["pairs"],
                "heldout": block["heldout"]["pairs"],
                "train_families": block["train"]["families"],
            },
            indent=2,
        )
    )
    print(f"pref data: train {len(train_rows)}, dev {len(dev_rows)}, heldout {len(heldout_rows)}")
    return 0


def cmd_check(args) -> int:
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = (ROOT / data_dir).resolve()
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    block = manifest.get("pref")
    if not block:
        print("FAIL: manifest has no `pref` block", file=sys.stderr)
        return 1
    tok = Tokenizer.load(data_dir / "tok2048.model")
    bad: list[str] = []
    if block.get("template_version") != TEMPLATE_VERSION:
        bad.append("template_version mismatch")
    if block.get("template_sha256") != template_sha256():
        bad.append("template_sha256 mismatch")
    expected = {
        "train": (FAMILY_MIX_TRAIN, TRAIN_START, int(manifest["total_rows"])),
        "dev": (FAMILY_MIX_DEV, TRAIN_START, int(manifest["total_rows"])),
        "heldout": (FAMILY_MIX_HELDOUT, *RESERVED_ROWS),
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
    # disjointness of chosen rows between train and dev
    if all("file" in block[p] and (ROOT / block[p]["file"]).exists() for p in ("train", "dev")):
        tr = {
            json.loads(line)["row"]
            for line in open(ROOT / block["train"]["file"], encoding="utf-8")
        }
        dv = {
            json.loads(line)["row"] for line in open(ROOT / block["dev"]["file"], encoding="utf-8")
        }
        if tr & dv:
            bad.append(f"train/dev share {len(tr & dv)} rows")
    if bad:
        for b in bad:
            print(f"FAIL: {b}", file=sys.stderr)
        return 1
    print(
        f"pref manifest OK: train {block['train']['pairs']}, dev {block['dev']['pairs']}, "
        f"heldout {block['heldout']['pairs']} (families {block['families']})"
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
