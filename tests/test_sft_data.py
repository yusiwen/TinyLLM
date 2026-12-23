"""Phase 2 SFT data: template golden, mask rule, question generator, manifest block."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import random

import pytest

from tinyllm.sft import (
    TEMPLATE,
    TEMPLATE_VERSION,
    SFTDataset,
    _resolve_entry,
    epoch_batches,
    make_example,
    template_sha256,
    turn_ids,
)
from tinyllm.tokenizer import EOS_ID, Tokenizer

STORY = (
    "Once upon a time, there was a little girl named Lily. "
    + "She liked to play in the park with her friends every day. " * 6
)


def _tok(repo_root) -> Tokenizer:
    return Tokenizer.load(repo_root / "data" / "tok2048.model")


def _load_builder(repo_root):
    spec = importlib.util.spec_from_file_location(
        "build_sft_data", repo_root / "scripts" / "build_sft_data.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_template_constants():
    assert TEMPLATE_VERSION == 1
    assert TEMPLATE == "<s> User: {question} </s> <s> Assistant: {story} </s>"
    assert template_sha256() == hashlib.sha256(TEMPLATE.encode("utf-8")).hexdigest()


def test_turn_ids_match_chapter26_e5_render(repo_root):
    """The one-turn construction must reproduce the chapter-26 E5 ids for a turn."""
    tok = _tok(repo_root)
    p, r = turn_ids(tok, "Hi!", "Hello!")
    e5_user_turn = [1, 1975, 2033, 1984, 285, 2030, 309, 1983, 2008, 2]
    e5_assistant_turn = [1, 388, 561, 651, 714, 2030, 316, 296, 1979, 2008, 2]
    assert p == e5_user_turn + e5_assistant_turn[:6]  # BOS + the five "Assistant:" pieces
    assert r == e5_assistant_turn[6:]  # story pieces + EOS
    assert p[-1] == 2030 and p[-2] == 714
    assert r[-1] == EOS_ID
    assert p + r == e5_user_turn + e5_assistant_turn


def test_make_example_masks_prompt_and_scores_response(repo_root):
    tok = _tok(repo_root)
    p, r = turn_ids(tok, "Tell me a story about a little girl named Lily.", STORY)
    x, labels = make_example(
        tok, "Tell me a story about a little girl named Lily.", STORY, block_size=256
    )
    n = len(p) + len(r)
    assert x.shape == (256,) and labels.shape == (256,)
    assert x[: len(p)].tolist() == p
    assert x[len(p):n].tolist() == r
    assert (x[n:] == 0).all()
    assert (labels[: len(p)] == -1).all()  # prompt, incl. the last prompt position
    assert labels[len(p):n].tolist() == r
    assert (labels[n:] == -1).all()
    assert n <= 256
    assert int((labels != -1).sum()) == len(r)
    assert labels[n - 1] == EOS_ID  # the closing EOS is scored


def test_make_example_rejects_overlong(repo_root):
    tok = _tok(repo_root)
    with pytest.raises(ValueError):
        make_example(tok, "Write a story.", STORY, block_size=16)


def test_subject_and_question_rules(repo_root):
    builder = _load_builder(repo_root)
    assert builder.subject_of("Once upon a time, there was a little girl named Lily. She ran.") \
        == "a little girl named Lily"
    assert builder.subject_of("One day, a famous cat named Tom went to the park.") \
        == "a famous cat named Tom"
    assert builder.subject_of("Lily loved her panda toy very much.") is None
    q1 = builder.make_question(STORY, random.Random(5))
    q2 = builder.make_question(STORY, random.Random(5))
    assert q1 == q2  # deterministic per seed
    fallback = builder.make_question("Lily loved her panda toy very much.", random.Random(5))
    assert fallback.startswith('Tell a short story that begins with "')
    assert fallback.endswith('"')


def test_build_pair_filters(repo_root):
    builder = _load_builder(repo_root)
    tok = _tok(repo_root)
    pair, p_ids, r_ids = builder.build_pair(20_000, STORY, tok, seed=1234)
    assert pair["row"] == 20_000 and pair["question"] and pair["story"] == STORY
    assert len(r_ids) >= builder.MIN_RESPONSE_TOKENS
    assert tok.count_unk(p_ids) == 0 and tok.count_unk(r_ids) == 0
    short = "Once upon a time, there was a cat. It slept."
    res = builder.build_pair(20_000, short, tok, seed=1234)
    assert res[0] is None and res[1] == "too_short"
    res = builder.build_pair(20_000, "caf\u00e9 story " + STORY, tok, seed=1234)
    assert res[0] is None and res[1] == "non_ascii"


def test_epoch_batches_deterministic_and_complete():
    seen = {}
    for epoch, _, idx in epoch_batches(10, 2, epochs=2, seed=7):
        seen.setdefault(epoch, set()).update(int(i) for i in idx)
    assert set(seen) == {0, 1}
    assert seen[0] == set(range(10)) and seen[1] == set(range(10))
    first = [tuple(int(i) for i in idx) for _, _, idx in epoch_batches(10, 2, 1, seed=7)]
    again = [tuple(int(i) for i in idx) for _, _, idx in epoch_batches(10, 2, 1, seed=7)]
    assert first == again


def test_dataset_from_jsonl(tmp_path, repo_root):
    tok = _tok(repo_root)
    path = tmp_path / "sft.jsonl"
    pairs = [
        {"row": 20_000, "question": "Write a short story about a cat.", "story": STORY},
        {"row": 20_001, "question": "Tell a story.", "story": STORY},
    ]
    path.write_text("\n".join(json.dumps(p) for p in pairs) + "\n", encoding="utf-8")
    ds = SFTDataset(path, tok, block_size=256)
    assert len(ds) == 2
    x, labels = ds.batch([0, 1])
    assert x.shape == (2, 256) and labels.shape == (2, 256)
    assert int((labels != -1).sum()) > 0


def test_sft_manifest_block(repo_root):
    manifest = json.loads((repo_root / "data" / "manifest.json").read_text(encoding="utf-8"))
    sft = manifest.get("sft")
    if not sft:
        pytest.skip("sft data not built yet (run scripts/build_sft_data.py)")
    assert sft["template_version"] == TEMPLATE_VERSION
    assert sft["template_sha256"] == template_sha256()
    assert sft["train"]["rows"][0] == 20_000
    assert tuple(sft["heldout"]["rows"]) == (5_000, 10_000)
    for part in ("train", "heldout"):
        info = sft[part]
        path = repo_root / info["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == info["sha256"]
        rows = [json.loads(line)["row"] for line in open(path, encoding="utf-8")]
        assert len(rows) == info["pairs"]
        lo, hi = info["rows"]
        assert all(lo <= r < hi for r in rows)
    for tag, var in (sft.get("variants") or {}).items():
        assert var["template_version"] == TEMPLATE_VERSION, tag
        for part in ("train", "dev", "heldout"):
            info = var.get(part)
            if not info:
                continue
            path = repo_root / info["file"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == info["sha256"]
            rows = [json.loads(line)["row"] for line in open(path, encoding="utf-8")]
            assert len(rows) == info["pairs"]
            lo, hi = info["rows"]
            assert all(lo <= r < hi for r in rows)


def test_resolve_entry_variants():
    from pathlib import Path

    manifest = {
        "sft": {
            "train": {"file": "data/processed/sft_train.jsonl"},
            "heldout": {"file": "data/processed/sft_heldout.jsonl"},
            "variants": {
                "100k": {
                    "train": {"file": "data/processed/sft_train_100k.jsonl"},
                    "dev": {"file": "data/processed/sft_dev_100k.jsonl"},
                    "heldout": {"file": "data/processed/sft_heldout_100k.jsonl"},
                }
            },
        }
    }
    for name in ("sft_train.jsonl", "sft_train_100k.jsonl", "sft_dev_100k.jsonl",
                 "sft_heldout_100k.jsonl"):
        entry = _resolve_entry(manifest, Path(f"data/processed/{name}"))
        assert entry is not None and entry["file"].endswith(name)
    assert _resolve_entry(manifest, Path("data/processed/nope.jsonl")) is None
