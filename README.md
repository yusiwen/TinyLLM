# TinyLLM

A small LLaMA-style language model trained from scratch: our own sentencepiece BPE tokenizer,
a from-scratch PyTorch implementation (RMSNorm, RoPE, GQA, SwiGLU), and bits-per-byte (bpb)
evaluation on TinyStories.

![TinyLLM training and evaluation pipeline](assets/pipeline.svg)

## Quickstart

```bash
uv sync                              # project-local .venv (Python 3.12; torch 2.9.1+cu130 lock)
./scripts/verify.sh                  # ruff + pytest + 20-step determinism smoke (CPU)
```

Data is not committed (except `data/manifest.json` and the two tokenizers). To rebuild era B:

```bash
python scripts/prep_corpus.py download --out data/raw
python scripts/prep_corpus.py prep --raw data/raw/tinystories_gpt4_clean.parquet
python scripts/make_tokenizer.py --name tok512  --vocab-size 512
python scripts/make_tokenizer.py --name tok2048 --vocab-size 2048 --byte-fallback
python scripts/prep_corpus.py tokenize --tok data/tok512.model  --out data/tokenized/tok512
python scripts/prep_corpus.py tokenize --tok data/tok2048.model --out data/tokenized/tok2048
python scripts/prep_corpus.py manifest
python scripts/prep_corpus.py check
```

Train / evaluate / sample (all entry points are `python -m tinyllm.<cmd>`):

```bash
python -m tinyllm.train --config configs/c11m.yaml --out_dir runs/c11m --device cuda:0 --data-dir data
python -m tinyllm.evaluate --config configs/c11m.yaml --ckpt runs/c11m/ckpt.pt --split val --data-dir data
python -m tinyllm.sample --config configs/c11m.yaml --ckpt runs/c11m/ckpt.pt --tokenizer data/tok2048.model --device cuda:0
```

`--compile` wraps the model in `torch.compile` (off by default; steady-state 1.76-2.41x faster on GB10,
but short runs pay compile warm-up). `scripts/export_bin.py` exports a fp32 llama2.c-compatible `.bin`.

## Layout

- `tinyllm/` — package: model, training, data, evaluation, sampling
- `configs/` — `a260k.yaml`, `b1m.yaml`, `c11m.yaml`, `d26m.yaml`, `exp/lr*.yaml`
- `scripts/` — data prep, tokenizer training, verify gate, llama2.c exporter
- `tests/` — correctness tests (model, attention, data, eval, sample, export, optional HF parity)
- `reports/` — real-run reports (dates are narrative; every number comes from a logged run)

## Results — era A (roneneldan/TinyStories)

Val protocol: non-overlapping 512-token windows per val document, padding masked with
`ignore_index=-1`; bpb = loss/ln2 x tokens/bytes on the frozen tok512 val split
(7,058,360 tokens / 19,092,678 bytes).

| run | device | dtype | steps | val loss | val bpb |
|---|---|---|---|---|---|
| A-260K 2024-05-25 | RTX A2000 12GB | bf16 | 100k x 128 x 512 | 1.683051 | **0.897654** |
| A-260K 2024-07-20 | RTX 2080 Ti 22GB | fp16 + GradScaler | 100k x 128 x 512 | 1.683172 | **0.897718** |
| A-260K 2025-11-08 | DGX Spark GB10 | bf16 | 100k x 128 x 512 | 1.685349 | **0.898879** |

## Results — era B (karpathy/tinystories-gpt4-clean)

Same val bytes (8,034,331 B; 10,000 val stories), DGX Spark GB10, eager, bf16.

| model | params | tokenizer | tokens/byte | val loss | val bpb |
|---|---|---|---|---|---|
| A-260K | 260,032 | tok512 | 0.356228 | 1.574107 | **0.808979** |
| C-11M | 11,408,256 | tok2048 | 0.271892 | 1.112613 | **0.436430** |

C-11M clears the val bpb <= 0.70 gate; raw token loss is not comparable across tokenizers.
See `reports/2026-05-06-compare.md` and `docs/data-migration.md`.

![Era B validation and held-out test bpb](assets/bpb-comparison.svg)

## Limits

- Single seed, single small GPU class; no instruction tuning or chat alignment in v0.1.
- bpb is only comparable across tokenizers within the same era/val bytes; never compare raw token loss.
- TinyStories is highly templated: memorization probes match 22-35 token spans (expected for this scale).
- gpt4-clean test rows 0-4,999 are a one-shot final check; rows 5,000-9,999 are reserved and untouched.

## Roadmap

- Phase 2 (future work, out of scope for v0.1): SFT on C-11M using template instruction pairs derived
  from the corpus; the `runs/archive/c11m-v0.1.pt` checkpoint is the intended starting point.
- Optional demo: `scripts/export_bin.py` + llama2.c `run.c` greedy generation.

## License

MIT — see `LICENSE`. Dataset: TinyStories family, CDLA-Sharing-1.0 (attribution required).

## Data note (era B)

From 2026-03-14 the corpus is `karpathy/tinystories-gpt4-clean` (parquet, fixed row splits:
rows 0-4,999 test, 5,000-9,999 reserved for Phase 2, 10,000-19,999 val, 20,000+ train).
The older `roneneldan/TinyStories` reports stay in `reports/` on their own val set and are not
comparable byte-for-byte; see `docs/data-migration.md` once both eras are measured.
