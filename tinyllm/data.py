"""Data access: parquet reader, memmap token splits, document-aware sampler, manifest check."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

PAD_TOKEN_ID = 0  # see tinyllm/tokenizer.py: pad_id is -1 in sentencepiece; input pad uses 0


def read_parquet_text(path: str | Path, column: str = "text"):
    """Yield text values from a parquet file in batches (no full-file materialisation)."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    if column not in pf.schema_arrow.names:
        raise ValueError(f"column {column!r} not in {pf.schema_arrow.names}")
    for batch in pf.iter_batches(batch_size=65_536, columns=[column]):
        yield from batch.column(0).to_pylist()


class TokenizedSplit:
    """uint16 token stream + int64 document offsets (read via memmap)."""

    def __init__(self, bin_path: str | Path, offsets_path: str | Path):
        self.bin_path = Path(bin_path)
        self.offsets_path = Path(offsets_path)
        self.tokens = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
        self.offsets = np.load(self.offsets_path)

    def __len__(self) -> int:
        return int(len(self.offsets) - 1)

    def document(self, index: int) -> np.ndarray:
        start, end = int(self.offsets[index]), int(self.offsets[index + 1])
        return np.asarray(self.tokens[start:end])


class DocumentSampler:
    """Deterministic document-aware window sampler (PLAN section 5.2).

    Each epoch shuffles document order with `seed = base_seed + epoch`; every step draws
    `batch_size` documents, takes a random contiguous crop of `block_size` tokens per document
    (random start, seeded), or the whole document if shorter, tail-padded with `pad_id` and
    labels masked with -1 on padding. `tokens per step = batch_size * block_size`.
    """

    def __init__(
        self,
        split: TokenizedSplit,
        batch_size: int,
        block_size: int,
        base_seed: int = 1234,
        pad_id: int = PAD_TOKEN_ID,
    ):
        if len(split) < batch_size:
            raise ValueError("split has fewer documents than batch_size")
        self.split = split
        self.batch_size = batch_size
        self.block_size = block_size
        self.base_seed = base_seed
        self.pad_id = pad_id
        self.epoch = -1
        self.step_index = 0
        self._order: np.ndarray | None = None
        self._pos = 0
        self._rng: np.random.Generator | None = None

    def _new_epoch(self) -> None:
        self.epoch += 1
        self._rng = np.random.default_rng(self.base_seed + self.epoch)
        self._order = self._rng.permutation(len(self.split))
        self._pos = 0

    def next_batch(self) -> tuple[np.ndarray, np.ndarray]:
        if self._order is None or self._pos + self.batch_size > len(self._order):
            self._new_epoch()
        assert self._rng is not None and self._order is not None
        docs = self._order[self._pos : self._pos + self.batch_size]
        self._pos += self.batch_size
        x = np.full((self.batch_size, self.block_size), self.pad_id, dtype=np.int64)
        labels = np.full((self.batch_size, self.block_size), -1, dtype=np.int64)
        for row, di in enumerate(docs):
            doc = self.split.document(int(di))
            n = len(doc)
            if n > self.block_size:
                start = int(self._rng.integers(0, n - self.block_size + 1))
                chunk = doc[start : start + self.block_size]
                x[row] = chunk
                labels[row] = chunk
            else:
                x[row, :n] = doc
                labels[row, :n] = doc
        self.step_index += 1
        return x, labels


# --------------------------------------------------------------------------- manifest


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(manifest_path: str | Path) -> int:
    """Check every recorded sha256 of the data artifacts and print a summary."""
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    root = manifest_path.parent.parent
    checks: list[tuple[str, str]] = []

    ds = manifest["dataset"]
    if ds.get("file"):
        checks.append((ds["file"], ds["sha256"]))
    for name, info in manifest["processed"].items():
        checks.append((info["path"], info["sha256"]))
    for name, tok in manifest["tokenizers"].items():
        checks.append((tok["path"], tok["sha256"]))
        for split in tok["splits"].values():
            checks.append((split["bin"], split["sha256"]))
            checks.append((split["offsets"], split["offsets_sha256"]))
    for name, sha in manifest.get("scripts_sha256", {}).items():
        checks.append((name, sha))

    bad = []
    for rel, expected in checks:
        p = (root / rel) if not Path(rel).is_absolute() else Path(rel)
        if not p.exists():
            bad.append((rel, "missing"))
            continue
        got = _sha256(p)
        if got != expected:
            bad.append((rel, f"sha mismatch {got[:12]} != {expected[:12]}"))
    if bad:
        for rel, why in bad:
            print(f"FAIL {rel}: {why}")
        return 1
    print(f"manifest OK: {len(checks)} files verified, schema {manifest.get('schema')}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Data utilities.")
    sub = ap.add_subparsers(dest="cmd")
    chk = sub.add_parser("check", help="verify data/manifest.json hashes")
    chk.add_argument("manifest", nargs="?", default="data/manifest.json")
    args = ap.parse_args(argv)
    if args.cmd == "check":
        return verify_manifest(args.manifest)
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
