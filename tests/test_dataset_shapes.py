from __future__ import annotations

import numpy as np

from tinyllm.data import PAD_TOKEN_ID, DocumentSampler, TokenizedSplit, read_parquet_text


def _make_split(tmp_path, docs: list[list[int]]) -> TokenizedSplit:
    tokens = np.concatenate([np.asarray(d, dtype=np.uint16) for d in docs])
    offsets = np.zeros(len(docs) + 1, dtype=np.int64)
    for i, d in enumerate(docs):
        offsets[i + 1] = offsets[i] + len(d)
    bin_path = tmp_path / "x.bin"
    off_path = tmp_path / "x.offsets.npy"
    tokens.tofile(bin_path)
    np.save(off_path, offsets)
    return TokenizedSplit(bin_path, off_path)


def test_split_roundtrip(tmp_path):
    docs = [[1, 2, 3], [4, 5], [6]]
    split = _make_split(tmp_path, docs)
    assert len(split) == 3
    for i, d in enumerate(docs):
        assert list(split.document(i)) == d


def test_sampler_shapes_and_padding(tmp_path):
    docs = [[10, 11, 12, 13, 14], [20, 21], [30] * 10, [40, 41, 42, 43]]
    split = _make_split(tmp_path, docs)
    s = DocumentSampler(split, batch_size=4, block_size=6, base_seed=7)
    x, labels = s.next_batch()
    assert x.shape == (4, 6) and labels.shape == (4, 6)
    for row in range(4):
        valid = labels[row] != -1
        # labels equal inputs at real positions, -1 at padding
        assert np.array_equal(labels[row][valid], x[row][valid])
        # padding is at the tail with PAD_TOKEN_ID
        n = int(valid.sum())
        assert (x[row][n:] == PAD_TOKEN_ID).all()
        assert (labels[row][n:] == -1).all()
        # tokens come from exactly one document
        seq = list(x[row][valid])
        assert any(seq in [d[i : i + 6] for i in range(max(1, len(d) - 5))] for d in docs)
    assert s.step_index == 1


def test_sampler_deterministic_and_epoch_seed(tmp_path):
    docs = [[i] * 3 for i in range(10)]
    split = _make_split(tmp_path, docs)
    a = DocumentSampler(split, batch_size=3, block_size=4, base_seed=1234)
    b = DocumentSampler(split, batch_size=3, block_size=4, base_seed=1234)
    for _ in range(6):
        xa, la = a.next_batch()
        xb, lb = b.next_batch()
        assert np.array_equal(xa, xb) and np.array_equal(la, lb)
    # different base seed -> different stream
    c = DocumentSampler(split, batch_size=3, block_size=4, base_seed=99)
    xc, _ = c.next_batch()
    x0, _ = DocumentSampler(split, batch_size=3, block_size=4, base_seed=1234).next_batch()
    assert not np.array_equal(xc, x0)
    # epochs advance and wrap when the epoch order is exhausted
    assert a.epoch >= 1


def test_sampler_tokens_per_step_is_fixed(tmp_path):
    docs = [[1, 2, 3]] * 5
    split = _make_split(tmp_path, docs)
    s = DocumentSampler(split, batch_size=2, block_size=4, base_seed=1)
    total = 0
    for _ in range(5):
        x, _ = s.next_batch()
        total += x.size
    assert total == 5 * 2 * 4


def test_read_parquet_text(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    p = tmp_path / "t.parquet"
    pq.write_table(pa.table({"text": ["a story", "another story"]}), p)
    assert list(read_parquet_text(p)) == ["a story", "another story"]
