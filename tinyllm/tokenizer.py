"""Thin sentencepiece wrapper: train / encode / decode / save."""

from __future__ import annotations

import hashlib
from pathlib import Path

import sentencepiece as spm

UNK_ID = 0
BOS_ID = 1
EOS_ID = 2
# sentencepiece has no pad piece (pad_id=-1); input padding uses token id 0 (<unk>).
# With byte_fallback the tokenizer never emits <unk>, so id 0 is free as a pad token.
PAD_TOKEN_ID = 0


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Tokenizer:
    def __init__(self, sp: spm.SentencePieceProcessor, path: str | Path | None = None):
        self.sp = sp
        self.path = str(path) if path is not None else None

    @classmethod
    def load(cls, path: str | Path) -> Tokenizer:
        sp = spm.SentencePieceProcessor(model_file=str(path))
        return cls(sp, path)

    @classmethod
    def train(
        cls,
        input_path: str | Path,
        out_prefix: str | Path,
        vocab_size: int,
        byte_fallback: bool = False,
        character_coverage: float = 1.0,
    ) -> Tokenizer:
        out_prefix = Path(out_prefix)
        out_prefix.parent.mkdir(parents=True, exist_ok=True)
        spm.SentencePieceTrainer.train(
            input=str(input_path),
            model_prefix=str(out_prefix),
            vocab_size=vocab_size,
            model_type="bpe",
            unk_id=UNK_ID,
            bos_id=BOS_ID,
            eos_id=EOS_ID,
            pad_id=-1,
            byte_fallback=byte_fallback,
            character_coverage=character_coverage,
            normalization_rule_name="identity",
            remove_extra_whitespaces=False,
            shuffle_input_sentence=False,
            minloglevel=2,
        )
        return cls.load(out_prefix.with_suffix(".model"))

    def encode(self, text: str) -> list[int]:
        return list(self.sp.encode(text, out_type=int))

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [list(x) for x in self.sp.encode(texts, out_type=int)]

    def encode_story(self, text: str) -> list[int]:
        """BOS + pieces + EOS (document boundaries are explicit in the token stream)."""
        return [BOS_ID, *self.encode(text), EOS_ID]

    def decode(self, ids: list[int]) -> str:
        return self.sp.decode([int(i) for i in ids])

    def __len__(self) -> int:
        return int(self.sp.get_piece_size())

    @property
    def vocab_size(self) -> int:
        return len(self)

    @property
    def byte_pieces(self) -> int:
        return sum(1 for i in range(len(self)) if self.sp.id_to_piece(i).startswith("<0x"))

    def count_unk(self, ids: list[int]) -> int:
        return sum(1 for i in ids if i == self.sp.unk_id())

    def id_to_piece(self, i: int) -> str:
        return self.sp.id_to_piece(i)
