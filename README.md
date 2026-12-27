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

- Single seed, single small GPU class; v0.1 was pretraining only. v0.2 adds SFT on C-11M
  (held-out pair loss 1.0638 vs 1.2469 base, −14.7 %); v0.3 completes D-26M's pretraining
  (2B tokens) and repeats the same SFT recipe, reaching held-out pair loss 0.947252 — 24.0 %
  below the C-11M base (the pre-registered bar) — story val bpb 0.397011 (+0.011021 vs its own
  base), format checklist 12/12. v0.4 adds Phase 3 preference/RL arms; v0.5 adds Recipe B
  retention repair (DPO passes; GRPO misses val bpb; frozen-head RM negative); v0.6 adds
  Recipe C (GRPO closes val bpb; richer frozen RM head still misses baseline margin); v0.7
  adds Recipe D (unfreeze + SFT anchor RM reaches 0.9665 held-out, narrowly misses bar and
  checklist 11/12). One seed.
- bpb is only comparable across tokenizers within the same era/val bytes; never compare raw token loss.
- TinyStories is highly templated: memorization probes match 22-35 token spans (expected for this scale).
- gpt4-clean test rows 0-4,999 are a one-shot final check; rows 5,000-9,999 are reserved and untouched.

## Phase 2 (v0.2.0) — SFT on C-11M

- Data: `scripts/build_sft_data.py` renders train rows 20,000+ into the one-turn template
  (`<s> User: {question} </s> <s> Assistant: {story} </s>`) — 20,000 pairs / 4,078,192 scored
  tokens — and reserved rows 5,000–9,999 into 4,812 held-out pairs; `data/manifest.json` carries
  the `sft` block (template v1, hashes, counts).
- Training: `python -m tinyllm.sft --config configs/sft-c11m.yaml --init-from
  runs/archive/c11m-v0.1.pt --checklist configs/sft-checklist.yaml` (lr 1e-4, 2 epochs = 624
  steps, prompt masked, story + EOS scored).
- Runs & reports: `reports/2026-12-23-sft-c11m.md` (λ=0) and
  `reports/2026-12-23-sft-c11m-lambda01.md` (λ=0.1): held-out pair loss 1.0638 / 1.0635 vs
  1.2469 base; val bpb 0.442175 / 0.441115; checklist 12/12.
- Phase 2 scope was SFT only; preference learning / RL is Phase 3 (v0.4.0, below).
- Optional demo: `scripts/export_bin.py` + llama2.c `run.c` greedy generation.

## Phase 2.1 (v0.3.0) — D-26M 2B + the same SFT recipe (bar met)

- Pre-registered in the plan repo (PLAN §14). Pretraining finished with the existing D-26M
  schedule: 1B tokens (`configs/d26m.yaml`, val bpb 0.409138) then 2B tokens
  (`configs/d26m-2b.yaml`, val bpb 0.385990), `--compile`, seed 1234.
- Base held-out pair loss falls 1.246891 (C-11M) → 1.160908 (D-26M 1B) → 1.118457 (D-26M 2B).
  SFT after each (same 100k pairs, lr 1e-4, 2 epochs, 3,124 steps):
  0.998195 at 1B (−19.9 %), **0.947252 at 2B (−24.0 %)** — the §13.5 bar ≤ 0.997513 is met.
- Reports: `reports/2026-12-24-d26m-1b.md`, `reports/2026-12-24-sft-d26m-1b-100k.md`,
  `reports/2026-12-24-d26m-2b.md`, `reports/2026-12-24-sft-d26m-2b-100k.md`.

## Phase 3 (v0.4.0) — preference & RL (executed; retention bars miss)

Pre-registered in PLAN §15 (v1.16), initialised from S2; tokenizer/template frozen and
reserved rows still evaluation-only. Implemented in `tinyllm/{verify,reward,dpo,grpo,ppo}.py`,
`scripts/build_{pref,rl_data}.py`; manifest gained `pref` and `rlvr` blocks.

- Data: `pref_{train,dev,heldout}.jsonl` = 20,000 / 1,000 / 2,000 pairs over four
  deterministic corruption families (shuffle sentences, swap last two, wrong story ±5 %
  length, truncated); `rlvr_{train,dev,heldout}.jsonl` = 4,800 / 400 / 800 prompts over
  four constraint families (subject, two_subjects, target_word, three_sentences), binary
  verifier. Both store text only; tokenization stays in the loaders.
- Baselines (S2, held-out): length 0.5503, subject-overlap 0.5870, S2 mean NLL 0.9235;
  dev sampled G=8 has three non-flat families (`three_sentences` is dead at 0).

| arm | objective metric | retention (S2 ruler) | pre-registered bar |
|---|---|---|---|
| P3.1 reward model | held-out pairwise accuracy **0.9845** (families 0.95–1.00; margin +25.40) | backbone fails as a generator: held-out pair loss 1.3350, val bpb 0.587743, checklist 4/12, length 2.38× | accuracy bar **met**; retention axes not met (reported separately) |
| P3.2 DPO | held-out implicit accuracy **0.9875** (policy-likelihood 0.8850) | pair loss 1.0875, val bpb 0.431322 (+0.045332 base), checklist 12/12, length 0.994×/1.023× | **not met** (held-out pair loss and val bpb exceed limits) |
| P3.3 GRPO + verifier | held-out greedy: subject 0.685→**0.995**, two_subjects 0.305→**0.980**, target_word 0.205→**0.845**, three_sentences 0→0; mean reward 0.6416, flat groups 0.785 | pair loss 1.0822, val bpb 0.442885 (+0.056895), checklist 12/12, length 0.659×/0.666× | **not met** (retention fails; 3 families improved ≥ +0.10) |
| P3.4 PPO (gated in) | hard stop at step 149: RM score 5.03→3.91, true verifier 0.355→0, tokens 146.8→16.6, KL 0.16→8.68 | SFT held-out 8.4312 (> 1.041977 hard stop); val bpb 1.562029; checklist 8/12 | **hard stop triggered**; collapse recorded, not tuned |

- Reports: `reports/2026-12-25-reward-d26m-pref.md`, `reports/2026-12-25-dpo-d26m-pref.md`,
  `reports/2026-12-25-grpo-d26m-rlvr.md`, `reports/2026-12-25-ppo-d26m-pref.md`.
- Reading: the synthetic preference/verifier signals are learnable at 26M — DPO and GRPO
  move their target metrics sharply — but the fixed pre-registered recipes forgot the SFT
  turn contract: DPO and GRPO hold-out pair losses and story val bpb both exceed the
  retention limits; the RM backbone loses its generative contract; PPO collapses into
  short outputs and is stopped by the guard. No post-hoc tuning was applied; a follow-up
  needs a new pre-registration. No human preference, refusal or sycophancy data was used.

## Phase 3.1 (v0.5.0) — Recipe B retention repair (partial: DPO passes, GRPO misses val bpb, RM negative)

Pre-registered in PLAN §15.15; dev-only candidate grids; selected arms read the held-out ruler once.
New additive code: `tinyllm/anchor.py` (SFT replay anchor), `reward.freeze_backbone`,
`--dev-only` modes, `scripts/diagnose_phase3.py`, `scripts/select_recipeb.py`, `configs/recipeB-*.yaml`.

- P3.0 diagnostic on `sft_dev_100k.jsonl` (S2 dev pair loss 0.912017): Phase 3 DPO rose +0.134
  at every response position and its closing-EOS loss went 0.438 → 1.799; GRPO rose +0.139
  mostly in mid/late positions while early positions and EOS improved (`reports/2026-12-25-recipeB-diagnostic.md`).
- P3.1 RM, frozen backbone + head only (512 trainable params): R1 lr=1e-3 dev 0.8675,
  R2 lr=1e-4 dev 0.8495; both missed the `wrong_story` dev family floor (0.5133 / 0.5300 < 0.60).
  Arm recorded **negative**; held-out not read.
- P3.2 DPO grid (dev implicit / SFT dev loss ratio): D1 lr1e-5 β0.1 λ0 → 0.978 / 1.0703;
  D2 lr5e-5 β0.1 λ0.25 → 0.979 / 1.0560; **D3 lr1e-5 β0.3 λ0.25 → 0.983 / 1.0200 (selected)**;
  D4 lr5e-6 β0.1 λ0.25 → 0.973 / 1.0313. Selected D3 held-out: implicit accuracy
  **0.9850**, pair loss **0.968362** (≤0.994615), val bpb **0.405064** (≤0.405990),
  checklist 12/12, length 1.007×/0.961× → **bar met**.
- P3.3 GRPO grid (dev mean active pass / dev pair-loss ratio): G1 0.8933 / 1.0433;
  **G2 lr2.5e-5 kl0.1 λ0.02 → 0.9533 / 1.0405 (selected)**; G3 0.9033 / 1.0243;
  G4 lr5e-5 kl0.2 λ0 (KL-only) 0.9400 / 1.0618 (fails retention — anchor is the lever).
  Selected G2 held-out greedy: subject **0.995** (+0.310), two_subjects **0.980** (+0.675),
  target_word **0.740** (+0.535), three_sentences 0.000 (dead); pair loss **0.983348** pass,
  val bpb **0.409588** > 0.405990 (fail by +0.003598), checklist 12/12, length 0.711×/0.831×
  → **bar not met** (only val bpb fails; no post-hoc tuning).
- P3.4 PPO **not run**: the §15.15 gate requires the frozen-head RM bar plus both selected
  DPO/GRPO conjunction bars; RM and GRPO fail, so the gate is closed.

Reports: `reports/2026-12-25-recipeB-diagnostic.md`, `reports/2026-12-25-recipeB-grid.md`,
`reports/2026-12-25-recipeB-dpo.md`, `reports/2026-12-25-recipeB-grpo.md`.

## Phase 3.2 (v0.6.0) — Recipe C: GRPO bar met, RM richer frozen head still misses baseline margin

Pre-registered in PLAN §15.16; dev-only grids, selected arm reads the held-out ruler once;
old §15.4 bars and §15.14/§15.15 reports untouched. DPO is the unchanged Recipe B D3
result (bar met) and was not re-run.

- P3.C RM (frozen backbone, richer frozen-feature heads: mean / last+mean pooling, MLP):
  H1 mean-MLP dev 0.9140; **H2 last+mean-MLP dev 0.9225 (selected)**; H3 lr 3e-4 dev
  0.9210. Selected H2 held-out overall **0.9080** (shuffle 0.9980, swap 0.8540,
  truncated 0.9900, wrong_story 0.6433); all families ≥ 0.60 and retention equals S2
  (pair loss 0.947252, bpb 0.397011, checklist 12/12), but **0.9080 < best baseline
  0.9235**, and the bar needs ≥ baseline + 0.05 = 0.9735 → **RM bar not met** (the rich
  frozen head did fix wrong_story separability).
- P3.C GRPO (dev retention gate pre-declared **≤ 1.03**): CG1 ratio 1.0324 (not
  eligible, mean 0.9333); **CG2 (lr 1.5e-5, kl 0.1, λ 0.03, 300 steps): ratio 1.0268,
  mean 0.9333 (selected)**; CG3 (lr 1e-5, λ 0.02) ratio 1.0208, mean 0.9100 (eligible);
  CG4 (250 steps, λ 0.03) ratio 1.0339 (not eligible, mean 0.9100). Selected CG2
  held-out greedy: subject **0.9900** (+0.3050), two_subjects **0.9550** (+0.6500),
  target_word **0.7600** (+0.5550), three_sentences 0.0000 (dead); holding pair loss
  **0.970654** (≤0.994615), val bpb **0.405310** (≤0.405990, margin +0.000680),
  checklist 12/12, length 0.695×/0.752× → **GRPO bar met** (all three active families up
  ≥ +0.30). The val-bpb margin is small and should be read as such; no post-hoc tuning.
- P3.C PPO **not run**: gate requires selected RM bar **and** selected GRPO bar (DPO
  still met); RM fails, so the gate stays closed.
- Small fix during the grid: CG3's config wrote `1e-05` (PyYAML parsed as string); changed
  to `1.0e-05`, float-lr test added, CG3 rerun. No threshold/protocol change.

Reports: `reports/2026-12-25-recipeC-grid.md`, `reports/2026-12-25-recipeC-rm.md`,
`reports/2026-12-25-recipeC-grpo.md`.

## Phase 3.3 (v0.7.0) — Recipe D: RM backbone unfreeze + SFT anchor (narrow miss)

Pre-registered in PLAN §15.17 after a dev-only probe closed the frozen route
(`reports/2026-12-25-frozen-rm-probe.md`: H2 0.9220, S2 mean NLL 0.9190, 5-fold CV
combination 0.9320 vs required 0.9735). DPO D3 and GRPO CG2 remain met and were not
re-run; §15.4 bars and §15.14–§15.16 reports untouched.

- RM grid (frozen backbone except last n blocks, SFT anchor from `sft_train_100k`,
  1250 steps, 2 epochs, batch 32; dev gate accuracy ≥0.95, families ≥0.70, dev SFT
  ratio ≤1.03):
  D1 last-1-block λ0.25 → dev 0.9105 (wrong_story 0.5867, not eligible);
  D2 last-2-block λ0.25 → 0.9185 (wrong_story 0.6367, not eligible);
  D3 all-8-block λ0.25 → **0.9600**, ratio 1.0098 (eligible);
  **D4 all-8-block λ0.50 → 0.9600, ratio 1.0078 (selected by tie rule)**.
- Selected D4 held-out (single read): pairwise accuracy **0.9665** (families shuffle
  0.9970 / swap 0.9260 / truncated 1.0000 / wrong_story 0.9100); required ≥0.9735
  (best baseline 0.9235 + 0.05) → **fail by 0.0070**; retention: SFT pair loss
  **0.954929** pass, val bpb **0.402107** pass, length 1.072×/0.977× pass, checklist
  **11/12 fail** → **RM bar not met**; no post-hoc retuning.
- PPO **not run**: gate requires selected RM bar (DPO D3 and GRPO CG2 already met); RM
  D4 fails, so the gate stays closed.

New additive code: `reward.anchor_*` SFT replay anchor, `reward.unfreeze_last_n`,
`configure_trainable`, dev SFT ratio and configurable dev gates, `scripts/probe_frozen_rm.py`,
`scripts/select_reciped.py`, `configs/recipeD-*.yaml`, `tests/test_reciped.py`.

Reports: `reports/2026-12-25-frozen-rm-probe.md`, `reports/2026-12-25-recipeD-grid.md`,
`reports/2026-12-25-recipeD-rm.md`.

## Phase 3.4 (v0.8.0) — Recipe E: RM accuracy push (0.9685, checklist fixed; 0.0050 short)

Pre-registered PLAN §15.18; RM only, full 8-block unfreeze + linear head + SFT anchor,
lr 1e-5, 3–4 epochs; dev gate acc ≥0.95 / families ≥0.70 / dev SFT ratio ≤1.03.

- Grid: E1 λ0.25 3ep dev 0.9670 ratio 1.0090; E2 λ0.50 3ep 0.9665 / 1.0076;
  **E3 λ0.25 4ep dev 0.9670, ratio 1.0081 (selected by tie rule)**; E4 λ0.75 3ep
  0.9660 / 1.0072. All eligible. E3 held-out: **0.9685** (shuffle .997 / swap .928 /
  truncated 1.000 / wrong_story .920); required ≥0.9735 → fail by 0.0050. Retention:
  pair loss .955602, bpb .402468, **checklist 12/12**, length .994×/.977× all pass →
  retention met; **RM bar not met** on accuracy only. PPO remains gated off.
- New configs `configs/recipeE-rm-e{1..4}.yaml`, `configs/recipeE-ppo.yaml` (unused),
  `scripts/select_recipeE.py`, `tests/test_recipeE.py`.

Reports: `reports/2026-12-25-recipeE-grid.md`, `reports/2026-12-25-recipeE-rm.md`.

## Phase 3.5 (v0.9.0) — Recipe F: lower anchor / higher lr (RM 0.97225, 0.00125 short)

Pre-registered PLAN §15.19; full 8-block unfreeze + linear head + SFT anchor, 3 epochs,
lr 1e-5 or 1.5e-5, λ 0.10–0.20; dev gate acc ≥0.95 / families ≥0.70 / ratio ≤1.03.

- Grid: F1 λ0.10 lr1e-5 dev 0.9635; F2 λ0.15 lr1e-5 0.9650; F3 λ0.10 lr1.5e-5
  0.9655; **F4 λ0.20 lr1.5e-5 dev 0.9680, ratio 1.0114 (selected)**; all eligible.
- F4 held-out: **0.97225** (shuffle .997 / swap .929 / truncated 1.000 / wrong_story
  .9433); required ≥0.9735 → fail by **0.00125**. Retention: pair loss .958391,
  bpb .405161 (pass, close to 0.405990), checklist **11/12 fail**, length 1.091×/.978×
  pass → retention_met false; **RM bar not met** (accuracy and checklist). PPO stays
  gated off.
- New configs `configs/recipeF-rm-f{1..4}.yaml`, `configs/recipeF-ppo.yaml` (unused),
  `scripts/select_recipeF.py`, `tests/test_recipeF.py`.

Reports: `reports/2026-12-25-recipeF-grid.md`, `reports/2026-12-25-recipeF-rm.md`.

## Phase 3.6–3.7 (v0.10.0–v0.11.0) — Recipes G/H: RM closeout attempts (still short)

- **Recipe G (v0.10.0, PLAN §15.20):** checkpoint soups E3/F4/D4 evaluated dev-only
  (0.9645–0.9655); retrains G1 λ0.25 3ep dev 0.9685 selected, G2 0.9620, G3 0.9650.
  G1 held-out **0.9715** (families .997/.928/1.000/.940); retention pair .957832,
  bpb .404476, **checklist 12/12**, length 1.045×/.995× all pass → retention met;
  accuracy 0.0020 short of 0.9735 → RM bar not met.
- **Recipe H (v0.11.0, PLAN §15.21):** weight soups G1/Phase3 and G1/F4 dev-only;
  H5 (G1 .50 + F4 .50) dev 0.9700 selected; held-out **0.97125** (families
  .997/.928/1.000/.938); retention pair .958080, bpb .404796, checklist 12/12,
  length .998×/.991× all pass; accuracy 0.00225 short → **RM bar not met**. Phase 3
  mixed soups h1–h4 dev 0.9640–0.9660 (not selected). No post-hoc tuning; PPO gate
  stays closed (`configs/recipeG-ppo.yaml`, `configs/recipeH-ppo.yaml` unused).
- Code: `scripts/soup_recipeG.py`, `scripts/soup_recipeH.py`,
  `scripts/select_recipe{G,H}.py`, `configs/recipeG-*.yaml`, `configs/recipeH-ppo.yaml`,
  `tests/test_recipe{G,H}.py`. Reports: `reports/2026-12-25-recipeG-{grid,rm}.md`,
  `reports/2026-12-25-recipeH-{grid,rm}.md`.

## Phase 3.8 (v0.12.0) — Recipe I stronger reward structure (negative at strict dev gate)

Pre-registered PLAN §15.22 with strict dev gate acc ≥0.971 / families ≥0.70 / dev
SFT ratio ≤1.03; no candidate eligible → **held-out not read**, `selected: null`,
RM remains not met, PPO gate closed.

- I1 last_mean_prompt + MLP head (head_lr 5e-4): dev **0.9705** (swap .914, wrong
  .9467), ratio 1.0075; I2 same features linear head: 0.9700 (swap .908, wrong
  .9533), ratio 1.0089; I3 shared-backbone multi-head (linear last + MLP last_mean):
  0.9660; I5 family-weighted BT loss: 0.9610 (swap .892).
- New additive code: `pool=last_mean_prompt` (response last + response mean + prompt
  last), `head_type=multi`, `head_lr` param-group scale, `family_weights` weighted
  BT loss; `scripts/select_recipeI.py`, `configs/recipeI-rm-i{1,2,3,5}.yaml`,
  `configs/recipeI-ppo.yaml` (unused), `tests/test_recipeI.py`.
- Reports: `reports/2026-12-25-recipeI-grid.md`, `reports/2026-12-25-recipeI-rm.md`.

## Phase 3.9 (v0.13.0) — Recipe J expanded RM data (accuracy cleared, retention still fails)

Pre-registered PLAN §15.23: build 50k hard-family-weighted preference pairs
(shuffle 20k / swap 15k / wrong_story 10k / truncated 5k; hard families 50% vs 40%),
new dev 1k, held-out 2,000 unchanged, old 20k files/manifest block untouched.
J1 linear/last dev 0.9830; J2 linear/last_mean_prompt dev 0.9850 selected.

- J2 held-out **0.9855** (families 1.000/.960/1.000/.970): accuracy bar met
  (≥0.9735 by +0.0120; all families ≥0.60).
- Retention: pair loss 0.957447, val bpb 0.402392 pass; **checklist 11/12 fail**
  (`o4` off-distribution Python prompt degenerated into repeated story with no EOS)
  and checklist length ratio 1.1798× > 1.10× fail → **RM bar not met**; PPO gate stays
  closed (`configs/recipeJ-ppo.yaml` unused).
- Data: `reports/2026-12-25-pref-50k-data.md`; outcome:
  `reports/2026-12-25-recipeJ-grid.md`, `reports/2026-12-25-recipeJ-rm.md`.

## Phase 3.10 (v0.14.0) — Recipe K retention repair: RM bar MET

Pre-registered PLAN §15.24 on the 50k data; dev gate acc ≥0.975, families ≥0.70,
ratio ≤1.03, checklist 12/12, checklist mean tokens ≤1.10× S2 baseline (checklist-only
probe, held-out never read in grid).

- K1 2ep/λ.25 dev 0.9815 (checklist 11/12, 1.1034× ineligible); K2 2ep/λ.40 0.9815
  (12/12, 0.9839× eligible); K3 3ep/λ.40 0.9830 (11/12, 1.2125× ineligible);
  **K4 3ep/λ.55 0.9830 (12/12, 1.0417× eligible) selected**.
- K4 single eval-only pass (no retrain): held-out **0.9840** (1967 wins / 2 ties /
  2000; families 1.000/.960/1.000/.960), accuracy bar met (+0.0105 over 0.9735);
  retention pair loss **0.956691**, val bpb **0.402258**, checklist **12/12**,
  checklist length **1.0417×**, heldout16 **0.9718×** → **retention bar met; RM bar
  met: True**.
- Reports: `reports/2026-12-25-recipeK-grid.md`,
  `reports/2026-12-25-recipeK-rm.md`. PPO gate opened under §15.8
  (`configs/recipeK-ppo.yaml`; see Phase 3.11).

## Phase 3.11 (v0.15.0) — PPO gate opens and hard-stops at step 149

- PPO ran `configs/recipeK-ppo.yaml` (policy S2, frozen reference S2, K4 reward
  checkpoint, RLVR prompts, 16/step, 4 epochs, lr 1e-5), 300-step prereg recipe.
- **Hard stop at step 149** (wall 889.7 s): SFT held-out pair loss 8.1299
  (limit 1.041977); val bpb 1.003877; checklist 0/12; mean output tokens 737.8/
  416.8; true verifier pass 0.3312 → 0.0000; RM score +3.9323 → -0.0600;
  completion tokens 163.0 → 192.0; KL mean +0.3496 → +3.6971. Greedy RLVR
  held-out pass rate 0 for all families. Protocol not completed.
- Report: `reports/2026-12-25-recipeK-ppo.md`.

## Phase 3.12 (v0.16.0) — Recipe L stabilized PPO completes the post-training protocol

Pre-registered PLAN §15.25–15.26. L0 dev-only diagnostic (rlvr_dev, no held-out):
true pass .2266; RM pass mean 16.84 vs fail 2.07; Spearman(RM, pass) +.519,
Spearman(RM, length) −.604 → RM-on-RLVR provisionally aligned.

- L1 50-step health probes (32 prompts/step, 2 PPO epochs, lr 3e-6, KL 0.15,
  advantage normalization, KL guard 0.50 every 10 steps): L1a RM reward last-10
  true pass .1719, KL −.0004, 181.6 tokens; L1b verifier reward .1406, KL −.00006,
  183.7 tokens; both healthy, **L1a selected**.
- L2 300 steps (L1a settings): **hard-stop guard not triggered** (SFT loss .9601);
  retention pair loss .9601, val bpb .400589, checklist **12/12**, length
  .861×/.852× → retention all pass. Held-out RLVR greedy overall **.3138** vs S2
  .2988 (+.015), but families are mixed: subject .900 vs .685 (+.215), two_subjects
  .130 vs .305 (−.175), target_word .225 vs .205 (+.020), three_sentences 0 vs 0.
- Honest result: PPO protocol completed and retention passed, fixing the earlier
  hard-stop collapse, but policy change is modest and not a broad improvement.
- Reports: `reports/2026-12-25-recipeL-l0.md`,
  `reports/2026-12-26-recipeL-l1.md`, `reports/2026-12-26-recipeL-l2.md`.

## Phase 4 (v0.17.0) — LoRA rank-8 attention on C-11M (bar met)

Pre-registered PLAN §16.1. `tinyllm/lora.py` wraps the four attention projections
(`wq`/`wk`/`wv`/`wo`) in every block with rank-8 adapters (alpha 16, B zero-init);
the base weights stay frozen (147,456 trainable, 1.29 % of C-11M) and the adapter
checkpoint is saved adapter-only. Config: `configs/sft-c11m-100k-lora.yaml`.

- 3124 steps (2 epochs on the frozen 100k SFT set), lr 1e-3, wall **1519.7 s**;
  adapter file **605,523 bytes** (~0.58 MB vs the 43.5 MB base checkpoint).
- Held-out pair loss **1.0561** vs base 1.2469 (Δ 15.3 %), recovering 98.0 % of
  the full-fine-tune 100k reduction (1.0523, Δ 15.6 %); pre-registered bar
  ≤ 1.1496 **met**. Checklist **12/12**; story val bpb **0.438254**
  (Δ_forget +0.001824, bar ≤ 0.440544) **met**.
- Report: `reports/2026-12-27-sft-c11m-100k-lora.md`. Book chapter 30 is now a
  measured comparison; see E10.

## Phase 4.1 (v0.18.0) — Recipe M RM + verifier mix: protocol completed, strict quality bar missed

Pre-registered PLAN §16.2. One change from Recipe L2: terminal reward
`0.1 * (1.0 * RM + 5.0 * verifier)` (`reward_source: mix`); every stabilizing
setting is unchanged (`configs/recipeM-ppo.yaml`).

- 300 steps, wall **4021.9 s**, guard not triggered; retention SFT pair loss
  **.9692**, val bpb **.402803**, checklist **12/12**, length ratios **.7932×/.8691×**
  → protocol completed.
- Held-out RLVR greedy overall **.3225** vs S2 .2988 (**+.0238**; L2 was .3138,
  so +.0088 over L2), but the pre-registered quality bar missed on all three
  checks: overall delta +.0237 < +.0500; worst family delta −.1450 < −.0500;
  only one family improved by ≥+.0500 (subject +.195; two_subjects −.145,
  target_word +.045, three_sentences 0).
- Training curves: RM score +4.9743 → +4.1717, true verifier pass .2362 → .2300,
  completion tokens 179.1 → 172.2, KL mean −.0001 → +.0302.
- **Honest result: negative.** The pre-registered bar was not changed; the PPO
  quality line is closed and L2 remains the completed protocol. Because the
  `quality_bar` block was misplaced at the config top level, the bar was applied
  to the frozen metrics by `scripts/evaluate_recipeM_bar.py` (recorded in
  `runs/2026-12-27-recipeM-ppo/metrics.json` and the report); the config is
  corrected for future runs. Report: `reports/2026-12-27-recipeM-ppo.md`.

## License

MIT — see `LICENSE`. Dataset: TinyStories family, CDLA-Sharing-1.0 (attribution required).

## Data note (era B)

From 2026-03-14 the corpus is `karpathy/tinystories-gpt4-clean` (parquet, fixed row splits:
rows 0-4,999 test, 5,000-9,999 reserved for Phase 2, 10,000-19,999 val, 20,000+ train).
The older `roneneldan/TinyStories` reports stay in `reports/` on their own val set and are not
comparable byte-for-byte; see `docs/data-migration.md` once both eras are measured.
