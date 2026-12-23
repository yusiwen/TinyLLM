# Changelog

## v0.3.0 — 2026-12-24

### Features

- Phase 2.1 (pre-registered as PLAN §14): finished the D-26M pretraining schedule and repeated
  the fixed Phase-2 SFT recipe after each step.
  - `configs/d26m-2b.yaml` (61,000 steps = 2B tokens, same D-26M schedule, 153k tok/s compiled).
  - `configs/sft-d26m-1b-100k.yaml`, `configs/sft-d26m-2b-100k.yaml` (same 100k pairs, lr 1e-4,
    2 epochs = 3,124 steps, seed 1234).
- Reports added (earlier reports untouched):
  `reports/2026-12-24-d26m-1b.md`, `reports/2026-12-24-d26m-1b-base-eval.json`,
  `reports/2026-12-24-sft-d26m-1b-100k.md`, `reports/2026-12-24-d26m-2b.md`,
  `reports/2026-12-24-d26m-2b-base-eval.json`, `reports/2026-12-24-sft-d26m-2b-100k.md`.

### Results (GB10, bf16 autocast, fp32 loss, seed 1234)

| run | val loss / bpb | base held-out | after SFT | vs C base 1.246891 | dev | val bpb after SFT (Δ own base) | checklist |
|---|---|---|---|---|---|---|---|
| D-26M 1B + SFT | 1.043035 / 0.409138 | 1.160908 | 0.998195 | −19.9 % | 0.968036 | 0.418362 (+0.009224) | 12/12 |
| D-26M 2B + SFT | 0.984023 / 0.385990 | 1.118457 | **0.947252** | **−24.0 %** | 0.912017 | 0.397011 (+0.011021) | 12/12 |

- The §13.5 held-out bar (≤ 0.997513, i.e. ≥ 20 % below the C-11M base) is met at D-26M 2B:
  0.947252 (ppl 2.5786), −15.3 % against its own base 1.118457. Format/instruction checklist
  12/12, Δ_forget +0.011021 ≤ +0.02. Pretrain walls 6,586.5 s (1B) and ~13,039 s (2B);
  SFT walls 1,700.7 s and 1,700.0 s (`--compile`).
- Reading: pretraining moves the floor (base held-out 1.246891 → 1.160908 → 1.118457); the SFT
  recipe's own relative gain stays 14–15.6 % of each base. Still no preference learning / RL.

## v0.2.0 — 2026-12-23

### Features

- Phase 2 SFT (`tinyllm/sft.py`, `scripts/build_sft_data.py`, `configs/sft-c11m.yaml`,
  `configs/sft-checklist.yaml`): template instruction pairs derived from the training rows
  (20,000 pairs, 4,078,192 scored tokens), reserved rows 5,000–9,999 rendered into 4,812
  held-out pairs (never trained on), manifest `sft` block (template v1 + sha256, builder sha256,
  counts, row ranges; schema stays 1). `python -m tinyllm.sft --init-from
  runs/archive/c11m-v0.1.pt` trains from the C-11M weights with a fresh optimizer
  (`cross_entropy(..., ignore_index=-1)`; prompt masked through the `Assistant:` role pieces,
  last prompt label −1, story tokens plus closing EOS scored).
- Two runs on the Spark (GB10), same data/seed, `lambda_mix=0` headline and `lambda_mix=0.1`
  comparison (every tenth step a pretraining batch; `0.9 L_sft + 0.1 L_pre`).
- Evaluation pieces: held-out pair loss on reserved rows, 12-prompt format checklist
  (`configs/sft-checklist.yaml`; rule-based, no LLM judge), story-val bpb against the base
  model, samples.md (6 base prompts + one User/Assistant prompt × greedy / T=1.0 top-p 0.9).
- Gate: `tests/test_sft_data.py`, `tests/test_sft_mask.py` (E5 golden ids, mask boundary,
  lambda mixing, one-step CPU smoke with fresh-optimizer `--init-from`, manifest block).

### Results (GB10, bf16 autocast, fp32 loss, seed 1234, 2 epochs = 624 steps)

| run | config | held-out pair loss | vs base 1.246891 | val bpb | Δ_forget | checklist |
|---|---|---|---|---|---|---|
| base (C-11M v0.1) | — | 1.246891 | — | 0.436430 | — | — |
| λ=0 | `configs/sft-c11m.yaml` | 1.063760 | −14.7 % | 0.442175 | +0.005745 | 12/12 |
| λ=0.1 | + `--lambda 0.1` | 1.063516 | −14.7 % | 0.441115 | +0.004685 | 12/12 |

Reports: `reports/2026-12-23-sft-c11m.md`, `reports/2026-12-23-sft-c11m-lambda01.md`;
samples in `runs/2026-12-23-sft-c11m-l0/` and `runs/2026-12-23-sft-c11m-l01/` (untracked).
SFT train wall time 307 s (624 steps); end-to-end run 5m38s incl. evals/checklist/samples.

### Known limits

- The held-out pair loss reduction (−14.7 %) is below the ≥20 % acceptance bar proposed in
  PLAN §13.5; the other three bars (checklist format 4/4 and instruction ≥3/4, Δ_forget
  ≤ +0.02 bpb, EOS-terminated outputs) are met.
- One seed, one small model; no preference learning / reward model / RL (no plan yet);
  prompt tokens and the `Assistant:` role pieces are masked; one instruction turn per story.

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
