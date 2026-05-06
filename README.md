# TinyLLM

A small LLaMA-style language model trained from scratch: our own sentencepiece BPE tokenizer,
a from-scratch PyTorch implementation (RMSNorm, RoPE, GQA, SwiGLU), and bits-per-byte (bpb)
evaluation on TinyStories.

## Layout

- `tinyllm/` — package: model, training, data, evaluation
- `configs/` — YAML model/train configs
- `tests/` — correctness tests

## Results — A-260K baseline

Val protocol: non-overlapping 512-token windows per val document, padding masked with
`ignore_index=-1`; bpb = loss/ln2 × tokens/bytes on the frozen tok512 val split
(7,058,360 tokens / 19,092,678 bytes).

| run | device | dtype | steps | val loss | val bpb |
|---|---|---|---|---|---|
| 2024-05-25 baseline | RTX A2000 12GB (sm_86) | bf16 | 100k × 128 × 512 | 1.683051 | **0.897654** |
| 2024-07-20 cross-device | RTX 2080 Ti 22GB (sm_75) | fp16 + GradScaler | 100k × 128 × 512 | 1.683172 | **0.897718** |

Reports: `reports/2024-05-25-a260k-baseline.md`, `reports/2024-07-20-a260k-2080ti.md`. The fp16
Turing run reproduces the bf16 Ampere baseline within 6.5e-5 bpb. The project gate for larger
configs is val bpb <= 0.70; the 260K baseline is above it.

## Results — gpt4-clean (era B)

Same val bytes (8,034,331 B; 10,000 val stories), DGX Spark GB10, eager, bf16.

| model | params | tokenizer | tokens/byte | val loss | val bpb |
|---|---|---|---|---|---|
| A-260K | 260,032 | tok512 | 0.356228 | 1.574107 | **0.808979** |
| C-11M | 11,408,256 | tok2048 | 0.271892 | 1.112613 | **0.436430** |

C-11M clears the val bpb <= 0.70 gate; raw token loss is not comparable across the two
tokenizers. See `reports/2026-05-06-compare.md`.

## License

MIT — see `LICENSE`. Dataset: TinyStories family, CDLA-Sharing-1.0 (attribution required).


## Data note (era B)

From 2026-03-14 the corpus is `karpathy/tinystories-gpt4-clean` (parquet, fixed row splits:
rows 0-4,999 test, 5,000-9,999 reserved for Phase 2, 10,000-19,999 val, 20,000+ train).
The older `roneneldan/TinyStories` reports stay in `reports/` on their own val set and are not
comparable byte-for-byte; see `docs/data-migration.md` once both eras are measured.
