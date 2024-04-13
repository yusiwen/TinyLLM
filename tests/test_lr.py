from __future__ import annotations

import math

from tinyllm.lr import lr_at


def test_warmup_linear():
    lrs = [lr_at(s, 1e-3, 10, 100) for s in range(10)]
    assert math.isclose(lrs[0], 1e-3 / 10)
    assert math.isclose(lrs[-1], 1e-3)
    assert all(b > a for a, b in zip(lrs, lrs[1:]))


def test_cosine_decay():
    base = 1e-3
    assert math.isclose(lr_at(10, base, 10, 110), base)
    mid = lr_at(60, base, 10, 110)
    assert 0.5 * base < mid < base
    assert math.isclose(lr_at(110, base, 10, 110), 0.1 * base)
    assert math.isclose(lr_at(200, base, 10, 110), 0.1 * base)  # clamped past total


def test_no_warmup():
    base = 3e-4
    assert math.isclose(lr_at(0, base, 0, 10), base)
    assert math.isclose(lr_at(10, base, 0, 10), 0.1 * base)
