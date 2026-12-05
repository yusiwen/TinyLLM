# Dataset migration note: TinyStories (era A) -> gpt4-clean (era B)

Date: 2026-12-05. This project trained on two datasets; reports stay on the val set of their own
era and are never mixed.

## Era A — roneneldan/TinyStories (2024-03-14 → 2025-12-13)

- Raw `TinyStories-train.txt` 1,924,281,556 B + `TinyStories-valid.txt` 19,447,282 B; val = all 21,990
  valid stories (after dropping 6,601 stories that also occurred verbatim in train from the train side).
- Tokenizer: `tok512` trained on the era A sample (vocab 512, no byte fallback); val =
  7,058,360 tokens / 19,092,678 bytes, tokens/byte 0.369689.
- bpb on this val set:

| run | device | val loss | val bpb |
|---|---|---|---|
| A-260K (2024-05-25) | RTX A2000 | 1.683051 | **0.897654** |
| A-260K (2024-07-20) | RTX 2080 Ti | 1.683172 | **0.897718** |
| A-260K (2025-11-08) | DGX Spark GB10 | 1.685349 | **0.898879** |

## Era B — karpathy/tinystories-gpt4-clean (2026-03-14 → )

- Parquet 672,825,299 B, 2,732,634 rows, fixed row splits: test 0–4,999 (Phase 1 one-shot),
  reserved 5,000–9,999 (untouched), val 10,000–19,999 (10,000 stories), train 20,000+.
- Tokenizers retrained on gpt4-clean: `tok512` (256 pieces + BPE, no byte fallback; 0.356228 tok/B on val)
  and `tok2048` (256 byte pieces + 1,789 merges; 0.271892 tok/B on val).
- Val bytes (same for both models): **8,034,331 B** (2,862,055 tok512 tokens / 2,184,469 tok2048 tokens).
- bpb on this val set:

| run | device | tokenizer | val loss | val bpb |
|---|---|---|---|---|
| A-260K (2026-04-18) | DGX Spark GB10 | tok512 | 1.574107 | **0.808979** |
| C-11M (2026-04-25) | DGX Spark GB10 | tok2048 | 1.112613 | **0.436430** |

## How to read across eras

- Compare only **bpb** (nats/token divided by ln2 times tokens/byte), never raw token loss: the
  tokenizers (512 vs 2048, and era A vs era B retrains) have different token densities.
- Even bpb is only directly comparable within an era's own val bytes; era A val is 19,092,678 B
  (raw TinyStories-valid), era B val is 8,034,331 B (gpt4-clean rows 10,000–19,999). The era B
  dataset is GPT-4-cleaned/deduped and ASCII-normalized, so the drop from A-260K 0.897654 (era A)
  to 0.808979 (era B) mixes cleaner data with a retrained tokenizer and is not a model-only delta.
- Within era B (same val bytes) A-260K 0.808979 vs C-11M 0.436430 is directly comparable; C-11M is the
  first config below the 0.70 gate.
