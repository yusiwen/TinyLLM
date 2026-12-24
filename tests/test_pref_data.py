"""Phase 3 pref-data builder helpers (pure; no parquet dependency)."""

from __future__ import annotations

from scripts.build_pref_data import (
    FAMILIES,
    FAMILY_MIX_DEV,
    FAMILY_MIX_HELDOUT,
    FAMILY_MIX_TRAIN,
    normalize,
    response_ids,
    split_sentences,
)


class FakeTok:
    def encode(self, text: str) -> list[int]:
        out = []
        for i, ch in enumerate(text):
            out.append(1 + (ord(ch) % 100))
        return out


def test_split_sentences_and_normalize():
    s = "Once upon a time, there was Lily. She ran fast! Was she happy? Yes."
    assert split_sentences(s) == [
        "Once upon a time, there was Lily.",
        "She ran fast!",
        "Was she happy?",
        "Yes.",
    ]
    assert normalize("  a   b \n c ") == "a b c"


def test_response_ids_is_assistant_suffix_plus_eos():
    tok = FakeTok()
    prefix = tok.encode("Assistant:")
    full = tok.encode("Assistant: hi there")
    ids = response_ids(tok, "hi there")
    assert ids[:-1] == full[len(prefix):]
    assert ids[-1] == 2  # EOS_ID


def test_family_mixes_are_disjoint_totals():
    assert len(FAMILIES) == 4
    assert sum(n for _, n in FAMILY_MIX_TRAIN) == 20_000
    assert sum(n for _, n in FAMILY_MIX_DEV) == 1_000
    assert sum(n for _, n in FAMILY_MIX_HELDOUT) == 2_000
    for mix in (FAMILY_MIX_TRAIN, FAMILY_MIX_DEV, FAMILY_MIX_HELDOUT):
        assert tuple(f for f, _ in mix) == FAMILIES
