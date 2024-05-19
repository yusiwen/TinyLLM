from __future__ import annotations

import hashlib
import json
from pathlib import Path

from tinyllm.data import TokenizedSplit

ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _manifest() -> dict:
    return json.loads((ROOT / "data" / "manifest.json").read_text())


def test_manifest_schema_and_hashes():
    m = _manifest()
    assert m["schema"] == 0
    assert m["dataset"]["dataset"] == "roneneldan/TinyStories"
    assert set(m["processed"]) == {"train", "val"}
    for split, info in m["processed"].items():
        p = ROOT / info["path"]
        assert p.exists() and p.stat().st_size == info["bytes"], split
        assert info["stories"] > 0
        assert _sha256(p) == info["sha256"], split

    tok = m["tokenizers"]["tok512"]
    assert tok["vocab_size"] == 512
    assert tok["byte_fallback"] is False and tok["byte_pieces"] == 0
    assert _sha256(ROOT / tok["path"]) == tok["sha256"]
    for split, info in tok["splits"].items():
        sp = TokenizedSplit(ROOT / info["bin"], ROOT / info["offsets"])
        assert len(sp) == info["rows"], split
        assert sp.tokens.shape[0] == info["tokens"], split
        assert _sha256(ROOT / info["bin"]) == info["sha256"], split
        assert _sha256(ROOT / info["offsets"]) == info["offsets_sha256"], split
    for name, sha in m["scripts_sha256"].items():
        assert _sha256(ROOT / name) == sha, name


def test_no_val_story_leaks_into_train():
    val = set((ROOT / "data" / "processed" / "val.txt").read_text(encoding="utf-8").splitlines())
    assert len(val) > 0
    leaks = 0
    with open(ROOT / "data" / "processed" / "train.txt", encoding="utf-8") as f:
        for line in f:
            story = line.rstrip("\n")
            assert story.isascii()
            if story in val:
                leaks += 1
    assert leaks == 0
