# TinyStories data notes (Era A — roneneldan/TinyStories)

Date: 2025-09-06. Scope: the `tok512` data pipeline used by all Era A runs on host45.

## Provenance

- Dataset: `roneneldan/TinyStories`, revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`
- Raw files:
  - `TinyStories-train.txt`: 1,924,281,556 bytes, sha256 `c5cf5e22ff13614e830afbe61a99fbcbe8bcb7dd72252b989fa1117a368d401f`
  - `TinyStories-valid.txt`: 19,447,282 bytes, sha256 `94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4`
- Normalization (`scripts/prep_corpus.py`): fold Unicode punctuation to ASCII, NFKD, drop non-ASCII,
  collapse whitespace; stories end at `<|endoftext|>`; assert ASCII per story.
- **Split leakage in the raw files:** 6,601 stories in `TinyStories-valid.txt` occur verbatim in
  `TinyStories-train.txt` (~30% of the 21,990 val stories). `prep` drops those 6,601 from train
  (recorded as `split_leakage.train_stories_dropped` in `prep_stats.json`) so val is clean.

## Processed + tokenized (`data/manifest.json`, schema 0)

| split | stories | text bytes | sha256 | tok512 tokens | tokens/byte |
|---|---|---|---|---|---|
| train | 2,112,888 | 1,883,650,224 | `f7a81fc2…7171` | 698,220,094 | 0.370676 |
| val | 21,990 | 19,092,678 | `a513a5af…4f15` | 7,058,360 | 0.369689 |

- Tokenizer `tok512`: sentencepiece BPE, vocab 512 (3 reserved + 509 pieces), `byte_fallback=false`,
  `byte_pieces=0`, model sha256 `d4243a19a0cf1df69ed91e487f5f2a3477f3a19ac455f57307f454eeffca23f4`.
  Trained on a deterministic 200 MiB sample (seed 1234, 235,229 stories, 209,716,417 bytes).
- Validation checks on the tokenizer: 1,000 held-out raw stories unk=0 / byte-equal roundtrip
  (tokens/byte 0.369443); in `make_tokenizer` output the val shard shows 0.369689.
- No test split in Era A: train = all of `TinyStories-train.txt` (minus the leakage drop), val = all of
  `TinyStories-valid.txt`.

## Quality caveats

- **Overlap/duplication**: the raw train/valid overlap above is real dataset noise, not a script bug;
  the split-leakage test (`tests/test_dataset.py`) fails if the prep drop is removed.
- **Template repetition**: stories repeat names and openings ("Once upon a time", Lily, Tim, Sue...).
  The 2024-06-08 memorization probe found every one of 6 greedy samples reproduced runs of 12–35 tokens
  from train (max 35 tokens), so high val scores can partly reflect memorisation of stock phrasing.
- **Tokenizer coverage**: with 509 BPE pieces and `byte_fallback=false`, tok512 can only represent
  characters seen in training; the ASCII-normalized corpus is safe, but arbitrary Unicode text needs
  `<unk>` / a byte-fallback tokenizer. `tok512` is not a general-purpose tokenizer.
- **Comparability**: this is the raw GPT-3.5-era TinyStories release, not the later GPT-4-cleaned
  `karpathy/tinystories-gpt4-clean`; numbers from the two eras are not directly comparable as dataset
  quality differs even at the same bpb protocol.
- **License**: TinyStories is CDLA-Sharing-1.0 (attribution required); the code in this repo is MIT.
