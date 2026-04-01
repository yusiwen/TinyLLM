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

    # tokenizers and their split stats
    for name in ("tok512", "tok2048"):
        t = m["tokenizers"][name]
        assert t["byte_fallback"] == (name == "tok2048")
        assert t["byte_pieces"] == (256 if name == "tok2048" else 0)
        assert t["vocab_size"] == (512 if name == "tok512" else 2048)
        for split in ("train", "val", "test"):
            s = t["splits"][split]
            assert s["tokens"] > 0 and 0.05 < s["tokens_per_byte"] < 1.0
        assert t["checks"]["val_1000"]["unk"] == 0
        assert t["checks"]["val_1000"]["roundtrip_equal"] is True
        if name == "tok2048":
            assert t["checks"]["arbitrary_text"]["roundtrip_equal"] is True
            assert t["checks"]["arbitrary_text"]["unk"] == 0


def test_manifest_hashes_verify():
    if not MANIFEST.exists():
        pytest.skip("data/manifest.json not built yet")
    assert verify_manifest(MANIFEST) == 0


def test_test_and_val_stories_are_disjoint():
    val = ROOT / "data" / "processed" / "val.jsonl"
    test = ROOT / "data" / "processed" / "test.jsonl"
    if not val.exists():
        pytest.skip("data not prepared yet")
    val_texts = {json.loads(x)["text"] for x in open(val, encoding="utf-8")}
    test_texts = {json.loads(x)["text"] for x in open(test, encoding="utf-8")}
    assert len(val_texts) == 10000 and len(test_texts) == 5000
    assert val_texts.isdisjoint(test_texts)
