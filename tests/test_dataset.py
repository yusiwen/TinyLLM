from __future__ import annotations

import json
from pathlib import Path

import pytest

from tinyllm.data import verify_manifest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "manifest.json"


def test_manifest_schema_and_split_rules():
    if not MANIFEST.exists():
        pytest.skip("data/manifest.json not built yet")
    m = json.loads(MANIFEST.read_text())
    assert m["schema"] == 1
    rs = m["row_splits"]
    assert rs["test"] == [0, 5000]
    assert rs["reserved"] == [5000, 10000]
    assert rs["val"] == [10000, 20000]
    assert rs["train"][0] == 20000
    assert m["reserved_rows_skipped"] == 5000
    assert m["processed"]["test"]["rows"] == 5000
    assert m["processed"]["val"]["rows"] == 10000
    assert m["processed"]["train"]["rows"] == m["total_rows"] - 20000
    assert m["dataset"]["dataset"] == "karpathy/tinystories-gpt4-clean"
    assert len(m["dataset"]["sha256"]) == 64 and m["dataset"]["revision"]


def test_test_and_val_stories_are_disjoint():
    val = ROOT / "data" / "processed" / "val.jsonl"
    test = ROOT / "data" / "processed" / "test.jsonl"
    if not val.exists():
        pytest.skip("data not prepared yet")
    val_texts = {json.loads(x)["text"] for x in open(val, encoding="utf-8")}
    test_texts = {json.loads(x)["text"] for x in open(test, encoding="utf-8")}
    assert len(val_texts) == 10000 and len(test_texts) == 5000
    assert val_texts.isdisjoint(test_texts)


def test_split_sizes_and_token_density():
    if not MANIFEST.exists():
        pytest.skip("data/manifest.json not built yet")
    m = json.loads(MANIFEST.read_text())
    assert m["processed"]["train"]["rows"] == 2712634
    assert m["processed"]["val"]["rows"] == 10000
    assert m["processed"]["test"]["rows"] == 5000
    base = MANIFEST.parents[1]
    stats_path = base / "data" / "tokenized" / "tok512" / "stats.json"
    if not stats_path.exists():
        pytest.skip("tokenized stats not built yet")
    s = json.loads(stats_path.read_text())["splits"]
    assert s["train"]["tokens"] == 776287417
    assert s["val"]["tokens"] == 2862055
    assert s["test"]["tokens"] == 1443529
    for split in ("train", "val", "test"):
        assert abs(s[split]["tokens_per_byte"] - s[split]["tokens"] / s[split]["bytes"]) < 1e-12


def test_manifest_hashes_verify():
    if not MANIFEST.exists():
        pytest.skip("data/manifest.json not built yet")
    assert verify_manifest(MANIFEST) == 0


def test_tok2048_manifest_block():
    if not MANIFEST.exists():
        pytest.skip("data/manifest.json not built yet")
    t = json.loads(MANIFEST.read_text())["tokenizers"]["tok2048"]
    assert t["byte_fallback"] is True and t["byte_pieces"] == 256
    assert t["vocab_size"] == 2048
    assert t["checks"]["arbitrary_text"] == {"roundtrip_equal": True, "unk": 0}
    v = t["checks"]["val_1000"]
    assert v["unk"] == 0 and v["roundtrip_equal"] is True
    assert abs(t["splits"]["val"]["tokens_per_byte"] - 0.2718918351758224) < 1e-12
