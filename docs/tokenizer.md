# Tokenizer

`sentencepiece` BPE; special ids `unk=0`, `bos=1`, `eos=2`, `pad_id=-1` (input padding uses id 0).
Every story is encoded with explicit `BOS` / `EOS` boundaries (`encode_story`) so the token stream
keeps document boundaries.

## tok512 (2024-05-11)

- Trained on a deterministic story sample of `TinyStories-train.txt` (seed 1234): **235,229 stories**,
  **209,716,417 bytes** (~200 MiB).
- `vocab_size=512`: 3 reserved ids + 509 learned pieces; **byte pieces = 0** (`byte_fallback=False`).
  A 512-slot vocab cannot spare 256 byte pieces for byte fallback; tok512 is the config-A parity tokenizer.
- Checks on 1,000 random stories from `TinyStories-valid.txt`:
  - `unk` = **0**
  - encode→decode byte-equal: **true**
  - tokens/byte (BOS/EOS counted): **0.3694**
- Artifact: `data/tok512.model`, sha256 `d4243a19a0cf1df69ed91e487f5f2a3477f3a19ac455f57307f454eeffca23f4`.

Tokenizer training spends slots on merges rather than byte pieces at this size; the 2048-vocab
tokenizer (later) can afford `byte_fallback=True` inside its 2048 budget so arbitrary instruction text
round-trips with zero `<unk>`.
