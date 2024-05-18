"""Data access: uint16 memmap splits and a document-aware window sampler (stub)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

PAD_TOKEN_ID = 0  # see tinyllm/tokenizer.py: pad_id is -1 in sentencepiece; input pad uses 0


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


def write_uint16_tokens(
    bin_path: str | Path,
    offsets_path: str | Path,
    chunks,
    flush_tokens: int = 2_000_000,
) -> tuple[int, int]:
    """Write uint16 token chunks to `bin_path` and int64 document offsets to `offsets_path`.

    `chunks` yields one uint16 array per document (BOS ... EOS). Returns (n_tokens, n_docs).
    """
    offsets = [0]
    total = 0
    pending: list[np.ndarray] = []
    pending_len = 0
    with open(bin_path, "wb") as f:
        for arr in chunks:
            arr = np.asarray(arr, dtype=np.uint16)
            pending.append(arr)
            pending_len += len(arr)
            total += len(arr)
            offsets.append(total)
            if pending_len >= flush_tokens:
                f.write(np.concatenate(pending).tobytes())
                pending, pending_len = [], 0
        if pending:
            f.write(np.concatenate(pending).tobytes())
    off_arr = np.asarray(offsets, dtype=np.int64)
    np.save(offsets_path, off_arr)
    return total, len(off_arr) - 1
