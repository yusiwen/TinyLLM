# Changelog

## v0.1.0 — 2026-11-07

### Features

- LLaMA-style decoder from scratch (`tinyllm/model.py`): RMSNorm, half-split RoPE, GQA via SDPA
  `enable_gqa=`, SwiGLU; exact closed-form parameter count.
- Own sentencepiece BPE tokenizers trained on the corpus: `tok512` (no byte fallback) and
  `tok2048` (byte fallback, 256 byte pieces), with roundtrip/unk/tokens-per-byte checks recorded
  in `data/manifest.json` (schema 1) and `scripts/make_tokenizer.py`.
- Data pipeline: `karpathy/tinystories-gpt4-clean` parquet download/prep with fixed row splits
  (test 0–4,999; reserved 5,000–9,999; val 10,000–19,999; train 20,000+), JSONL val/test, document
  offsets, deterministic document-aware sampler, manifest hash verification (`scripts/prep_corpus.py`).
- Training (`python -m tinyllm.train`): bf16 autocast (fp16+GradScaler fallback on Turing), AdamW,
  warmup+cosine, grad clip, gradient accumulation, eval cadence, resumable self-describing
  checkpoints (`--init-from`), throughput logging (tok/s, TFLOPs, peak memory), optional
  `--compile`, sm_121 mem-efficient SDPA fallback.
- Evaluation (`python -m tinyllm.evaluate`): masked CE fp32, fixed non-overlapping 512-token document
  windows, val loss/ppl/bpb, per-position bins (1–64 / 65–256 / 257–512), bpb from manifest bytes.
- Sampling (`python -m tinyllm.sample`): greedy and T=1.0/top_p=0.9 decoders, 6 fixed prompts,
  memorization probe against the train stream.
- Export (`scripts/export_bin.py`): fp32 llama2.c `.bin` with RoPE layout conversion; verified
  against companion `run.c` greedy output (`tests/test_export.py`).
- Gate: `./scripts/verify.sh` (ruff, pytest, 20-step CPU determinism smoke); clean clone verified.

### Configs & trained models (gpt4-clean unless noted)

| config | params | tokens | device | val bpb | test bpb |
|---|---|---|---|---|---|
| A-260K | 260,032 | 6.55B | A2000 / 2080 Ti / GB10 (era A), GB10 (era B) | 0.808979 (era B) | 0.815216 |
| B-1.4M | 1,394,304 | benchmark only (337k tok/s eager) | GB10 | n/a | n/a |
| C-11M | 11,408,256 | 1.0B | GB10 | **0.436430** | **0.440552** |
| D-26M | 25,960,960 | 0.5B (`--compile`) | GB10 | 0.439991 | n/a |

- Era A (TinyStories valid) A-260K val bpb: 0.897654 (A2000), 0.897718 (2080 Ti), 0.898879 (GB10).
- Gate val bpb <= 0.70: passed by C-11M (0.436430) and optional D-26M (0.439991); A-260K is a
  capacity-limited reference baseline above the gate.

### Release artifacts

- `runs/archive/c11m-v0.1.pt` — C-11M checkpoint, sha256
  `7bfa2a69157d5c32e665c25d48df6e19c1063135464bcd334969a62d1fdc7987`
- `reports/gate-v0.1.md`, `reports/2026-11-07-test-once.md`

### Known limits

- Single seed; no instruction tuning / chat alignment (Phase 2 SFT is future work, out of scope
  for v0.1); bpb comparable only within an era/val bytes; TinyStories is template-heavy (memorization
  probe matches 22–34 token spans); test rows 5,000–9,999 reserved for Phase 2.
