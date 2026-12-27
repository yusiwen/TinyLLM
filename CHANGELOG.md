# Changelog

## v0.18.0 — 2026-12-27

### Features

- Recipe M reward mix (PLAN §16.2): `tinyllm/ppo.py` accepts `reward_source: mix`
  with `reward_rm_weight` / `reward_verifier_weight`, plus an optional `quality_bar`
  block and `_evaluate_quality_bar` helper; config `configs/recipeM-ppo.yaml`;
  `scripts/evaluate_recipeM_bar.py`; `tests/test_recipeM.py`.

### Results (GB10, bf16 autocast, fp32 loss, seed 1234)

- 300 steps (wall 4021.9 s), guard not triggered; retention SFT pair loss .9692,
  val bpb .402803, checklist 12/12, length .7932×/.8691× → protocol completed.
- Held-out RLVR greedy overall **.3225** vs S2 .2988 (+.0238; L2 .3138); families
  subject .88 (+.195), two_subjects .16 (−.145), target_word .25 (+.045),
  three_sentences 0. **Pre-registered quality bar missed** (overall +.0237 <.05,
  worst family −.145 < −.05, one family improved ≥.05 < 2) → negative result;
  PPO quality line closed. Bar applied from frozen metrics by
  `scripts/evaluate_recipeM_bar.py` (config block placement bug; corrected).
- Report: `reports/2026-12-27-recipeM-ppo.md`.

## v0.17.0 — 2026-12-27

### Features

- LoRA arm (PLAN §16.1): `tinyllm/lora.py` (`LoRALinear`, `apply_lora`,
  `save_adapter`, `load_adapter`, merged-weight helper); `tinyllm/sft.py` gains a
  `lora:` config block, `--adapter` loading for eval, adapter-only checkpoints and
  lora fields in the SFT report; config `configs/sft-c11m-100k-lora.yaml`;
  `tests/test_lora.py`.

### Results (GB10, bf16 autocast, fp32 loss, seed 1234)

- Rank-8 attention LoRA on C-11M, 100k SFT pairs, 2 epochs (3124 steps):
  147,456 trainable params (1.29 %), adapter file 605,523 bytes, wall 1519.7 s.
- Held-out pair loss **1.0561** vs base 1.2469 (15.3 % reduction; 98.0 % of the
  full-fine-tune reduction); pre-registered bar ≤ 1.1496 **met**; checklist
  **12/12**; val bpb **0.438254** (bar ≤ 0.440544) **met**.
- Report: `reports/2026-12-27-sft-c11m-100k-lora.md`.

## v0.16.0 — 2026-12-26

### Features

- Recipe L PPO stabilization and reward-alignment diagnostics (PLAN §15.25–15.26):
  `scripts/diagnose_ppo_reward.py` (dev-only L0 reward/verifier/length diagnostic),
  `scripts/select_recipeL.py`; `tinyllm/ppo.py` gains `normalize_advantages`,
  `reward_source` (`rm`/`verifier`), `reward_scale`, `reward_clip`, `guard_interval`,
  `kl_mean_guard`, and `--dev-only` (skips final RLVR held-out/retention); configs
  `recipeL-ppo-l1a.yaml`, `recipeL-ppo-l1b.yaml`, `recipeL-ppo-l2.yaml`; `tests/test_recipeL.py`.

### Results (GB10, bf16 autocast, fp32 loss, seed 1234)

- L0 (rlvr_dev only, heldout_read false): pass .2266; RM pass 16.84 vs fail 2.07;
  Spearman(RM,pass) +.519, Spearman(RM,length) −.604; pre-registered mismatch rule
  false → RM-on-RLVR provisionally aligned.
- L1 50-step health probes: L1a stabilized RM reward last-10 true pass .1719, KL
  −.0004, 181.6 tokens; L1b verifier reward .1406, KL −.00006, 183.7 tokens; both
  healthy, **L1a selected** (KL ≈0 caveat: stability, not meaningful learning yet).
- L2 (L1a 300 steps, 1h10m): **protocol completed**, guard not triggered; retention
  SFT loss .9601, bpb .400589, checklist 12/12, length .861×/.852×; held-out RLVR
  greedy overall .3138 vs S2 .2988 (+.015), families subject +.215 / two_subjects
  −.175 / target_word +.020 / three_sentences 0; mixed quality, no superiority claim.
- Reports: `reports/2026-12-25-recipeL-l0.md`, `reports/2026-12-26-recipeL-l1.md`,
  `reports/2026-12-26-recipeL-l2.md`.

## v0.15.0 — 2026-12-25

### Results (GB10, bf16 autocast, fp32 loss, seed 1234)

- PPO gate opened after Recipe K RM bar met and ran `configs/recipeK-ppo.yaml`
  under §15.8 (300-step pre-registered run, policy = S2, frozen S2 reference,
  K4 reward checkpoint, RLVR prompts, 16 prompts/step, 4 PPO epochs, lr 1e-5).
- **Hard stop at step 149** (wall 889.7 s): SFT held-out pair loss **8.1299** >
  hard-stop limit 1.041977; val bpb **1.003877**, checklist **0/12**, mean output
  tokens 737.83 / 416.75; true verifier pass 0.3312 → 0.0000, RM score +3.9323 →
  -0.0600, completion tokens 163.0 → 192.0, KL mean +0.3496 → +3.6971. Greedy
  held-out RLVR pass rates go to 0 across all families. Protocol not completed;
  no superiority bar exists for PPO.
- Report: `reports/2026-12-25-recipeK-ppo.md` (run `runs/2026-12-25-recipeK-ppo`).
- Same qualitative failure as Phase 3 PPO: the K4 RM signal does not protect the
  policy from collapse under the §15.8 recipe; hard stop worked as pre-registered.

## v0.14.0 — 2026-12-25

### Features

- Recipe K RM retention repair on the 50k data (PLAN §15.24):
  `save_dev_ckpt` dev-checkpoint hook in `reward.py`, checklist-only dev probe
  `scripts/probe_checklist.py` (no held-out pref read), `scripts/select_recipeK.py`,
  `configs/recipeK-rm-k{1..4}.yaml`, `configs/recipeK-rm-selected.yaml`,
  `configs/recipeK-ppo.yaml`, `tests/test_recipeK.py`.

### Results (GB10, bf16 autocast, fp32 loss, seed 1234)

- Grid (50k data, J2 architecture; dev gate acc ≥0.975, families ≥0.70, ratio ≤1.03,
  checklist 12/12, checklist tokens ≤1.10×): K1 2ep/λ.25 dev 0.9815 checklist 11/12 +
  1.1034× ineligible; K2 2ep/λ.40 dev 0.9815 checklist 12/12 + 0.9839× eligible;
  K3 3ep/λ.40 dev 0.9830 checklist 11/12 + 1.2125× ineligible; **K4 3ep/λ.55 dev
  0.9830 checklist 12/12 + 1.0417× eligible, selected**.
- Selected K4 single eval-only pass (no retrain): held-out **0.9840** (1967 wins,
  2 ties / 2000; families 1.000/.960/1.000/.960); accuracy bar met (+0.0105 over
  0.9735); retention pair loss **0.956691**, val bpb **0.402258**, checklist
  **12/12**, checklist length 1.0417×, heldout16 0.9718× → **retention bar met;
  RM bar met: True** (first full pass). PPO gate opened; PPO runs under §15.8 with
  `configs/recipeK-ppo.yaml`.
- Reports: `reports/2026-12-25-recipeK-grid.md`,
  `reports/2026-12-25-recipeK-rm.md`.

## v0.13.0 — 2026-12-25

### Features

- Recipe J RM data expansion (PLAN §15.23): `scripts/build_pref_data_v2.py` builds
  `pref_train_50k.jsonl` (50,000 pairs; shuffle 20k / swap 15k / wrong_story 10k /
  truncated 5k) and `pref_dev_50k.jsonl` (1,000; 400/300/200/100) with manifest block
  `pref_50k`; old pref files/block and reserved held-out 2,000 pairs untouched (SHA
  checked). `reward.py` manifest lookup now accepts any block. Configs
  `recipeJ-rm-j{1,2}.yaml`, `recipeJ-ppo.yaml` (unused), `select_recipeJ.py`,
  `tests/test_recipeJ.py`.

### Results (GB10, bf16 autocast, fp32 loss, seed 1234)

- Dev gate acc ≥0.970: J1 0.9830 (swap .9667, wrong .9650, ratio 1.0127), J2 0.9850
  (swap .9600, wrong .9850, ratio 1.0096); J2 selected.
- J2 selected held-out **0.9855** (families 1.000/.960/1.000/.970) — accuracy bar met
  (+0.0120 over 0.9735). Retention: pair loss 0.957447, bpb 0.402392 pass; **checklist
  11/12 fail** (o4 off-distribution prompt repetitive story, no EOS) and checklist
  length 1.1798× > 1.10× fail → **RM bar not met**, PPO gate closed.
- Reports: `reports/2026-12-25-pref-50k-data.md`, `reports/2026-12-25-recipeJ-grid.md`,
  `reports/2026-12-25-recipeJ-rm.md`.

## v0.12.0 — 2026-12-25

### Features

- Recipe I stronger reward structure (PLAN §15.22): `RewardModel` gains
  `pool=last_mean_prompt`, `head_type=multi` (shared backbone linear-last + MLP
  last_mean score average), separate `head_lr` param-group scale, and
  `family_weights` weighted BT loss; `scripts/select_recipeI.py`,
  `configs/recipeI-rm-i{1,2,3,5}.yaml`, `configs/recipeI-ppo.yaml` (unused),
  `tests/test_recipeI.py`.

### Results (GB10, bf16 autocast, fp32 loss, seed 1234)

- Strict dev gate acc ≥0.971 / families ≥0.70 / dev SFT ratio ≤1.03: I1 0.9705
  (swap .914, wrong .9467), I2 0.9700 (wrong .9533), I3 0.9660, I5 0.9610; **no
  candidate eligible → held-out not read, selected null**; RM remains not met; PPO
  gated off. Reports: `reports/2026-12-25-recipeI-grid.md`,
  `reports/2026-12-25-recipeI-rm.md`.

## v0.11.0 — 2026-12-25

### Features

- Recipe G/H RM closeout: `scripts/soup_recipeG.py` (E3/F4/D4 soups),
  `scripts/soup_recipeH.py` (G1×Phase3/F4 soups), `scripts/select_recipe{G,H}.py`,
  `configs/recipeG-rm-g{1..3}.yaml`, `configs/recipe{G,H}-ppo.yaml` (unused),
  `tests/test_recipe{G,H}.py`.

### Results (GB10, bf16 autocast, fp32 loss, seed 1234)

- Recipe G: soups dev 0.9645–0.9655; G1 λ0.25 3ep dev 0.9685 selected → held-out
  **0.9715** (families .997/.928/1.000/.940), retention pair .957832, bpb .404476,
  checklist **12/12**, length 1.045×/.995× all pass (retention met); accuracy 0.0020
  short of 0.9735 → RM bar not met.
- Recipe H: H5 (G1 .50 + F4 .50) dev 0.9700 selected → held-out **0.97125** (families
  .997/.928/1.000/.938), retention pair .958080, bpb .404796, checklist **12/12**,
  length .998×/.991× all pass; accuracy 0.00225 short → RM bar not met. PPO gated off.
- Reports: `reports/2026-12-25-recipeG-{grid,rm}.md`,
  `reports/2026-12-25-recipeH-{grid,rm}.md`.

## v0.9.0 — 2026-12-25

### Features

- Recipe F lower-anchor/higher-lr RM push (PLAN §15.19): configs
  `configs/recipeF-rm-f{1..4}.yaml`, `scripts/select_recipeF.py`,
  `tests/test_recipeF.py`, `configs/recipeF-ppo.yaml` (unused, gate closed).

### Results (GB10, bf16 autocast, fp32 loss, seed 1234)

- F1 λ0.10 lr1e-5 dev 0.9635; F2 λ0.15 lr1e-5 0.9650; F3 λ0.10 lr1.5e-5 0.9655;
  **F4 λ0.20 lr1.5e-5 0.9680 / ratio 1.0114 selected**; all eligible.
- F4 held-out **0.97225** (shuffle .997 / swap .929 / truncated 1.000 / wrong_story
  .9433); required ≥0.9735 → 0.00125 short. Retention: pair loss .958391, bpb .405161,
  checklist **11/12**, length 1.091×/.978× → retention not met; RM bar not met; PPO
  gated off.
- Reports: `reports/2026-12-25-recipeF-grid.md`, `reports/2026-12-25-recipeF-rm.md`.

## v0.8.0 — 2026-12-25

### Features

- Recipe E RM accuracy/checklist closeout (PLAN §15.18): 3–4 epoch λ grid configs,
  `scripts/select_recipeE.py`, `tests/test_recipeE.py`, `configs/recipeE-ppo.yaml`
  (unused, gate closed).

### Results (GB10, bf16 autocast, fp32 loss, seed 1234)

- E1 λ0.25 3ep dev 0.9670 / ratio 1.0090; E2 λ0.50 3ep 0.9665 / 1.0076; **E3 λ0.25
  4ep 0.9670 / 1.0081 selected**; E4 λ0.75 3ep 0.9660 / 1.0072; all eligible.
- E3 held-out **0.9685** (shuffle .997 / swap .928 / truncated 1.000 / wrong_story
  .920); retention: pair loss .955602, bpb .402468, checklist **12/12**, length
  .994×/.977× all pass. RM bar not met: accuracy 0.0050 below 0.9735, retention now
  passes; PPO gated off.
- Reports: `reports/2026-12-25-recipeE-grid.md`, `reports/2026-12-25-recipeE-rm.md`.

## v0.7.0 — 2026-12-25

### Features

- Recipe D RM backbone-unfreeze + SFT-anchor campaign (PLAN §15.17), additive:
  - `tinyllm/reward.py`: `reward.unfreeze_last_n` with `configure_trainable` (freeze
    backbone, then unfreeze top n blocks), `reward.anchor_file` / `anchor_weight` /
    `anchor_batch` / `anchor_seed` using `SFTAnchor`; dev-only now reports
    `dev_sft_loss` / `dev_sft_loss_ratio` and supports `dev_accuracy_min`,
    `dev_family_min`, `dev_ratio_limit`.
  - `scripts/probe_frozen_rm.py` (dev-only frozen H2 + S2 NLL combination probe),
    `scripts/select_reciped.py`, `configs/recipeD-rm-d{1..4}.yaml`,
    `configs/recipeD-ppo.yaml` (unused, gate closed), `tests/test_reciped.py`.

### Results (GB10, bf16 autocast, fp32 loss, seed 1234)

- Frozen probe: H2 dev 0.9220, S2 mean NLL 0.9190, 5-fold CV combination **0.9320**
  (full-dev optimistic 0.9430) vs required 0.9735 → frozen route closed.
- RM D4 (unfreeze all 8 blocks, lr 1e-5, anchor λ 0.50): dev 0.9600, ratio 1.0078,
  held-out **0.9665** (shuffle .997 / swap .926 / truncated 1.000 / wrong_story .910);
  pair loss 0.954929, val bpb 0.402107, length 1.072×/0.977×, checklist **11/12**.
  **RM bar not met** (accuracy 0.0070 below 0.9735; checklist one item short); PPO
  gated off. D1/D2 (unfreeze 1/2 blocks) not eligible on wrong_story <0.70.

Reports: `reports/2026-12-25-frozen-rm-probe.md`, `reports/2026-12-25-recipeD-grid.md`,
`reports/2026-12-25-recipeD-rm.md`.

## v0.6.0 — 2026-12-25

### Features

- Recipe C gap-closing campaign (PLAN §15.16), additive:
  - `tinyllm/reward.py`: optional `reward.head_type` (`linear|mlp`), `reward.pool`
    (`last|mean|last_mean`) and `reward.head_hidden`; default path is legacy
    `head.weight` (old checkpoints load as linear/last). Checkpoint metadata `reward_head`
    reconstructs the head in `load_reward_model`.
  - `tinyllm/grpo.py`: `grpo.dev_ratio_limit` config (default 1.05) for `--dev-only`
    retention eligibility; reported in metrics.
  - `scripts/select_recipec.py`, `configs/recipeC-reward-h{1,2,3}.yaml`,
    `configs/recipeC-grpo-cg{1,2,3,4}.yaml`, `configs/recipeC-ppo.yaml` (unused,
    gate closed), `tests/test_recipec.py`.
  - Fix: CG3 config `lr` written `1.0e-05` (was `1e-05`, YAML parsed as string) plus
    float-lr test.

### Results (GB10, bf16 autocast, fp32 loss, seed 1234)

| arm | dev selection | full held-out / final | bar |
|---|---|---|---|
| RM (frozen backbone, rich frozen head) | H1 0.9140 / **H2 0.9225** / H3 0.9210; all families ≥0.60 | held-out 0.9080 (families .998/.854/.990/.6433); retention = S2 (pair loss .947252, bpb .397011, checklist 12/12) | **not met** (0.9080 < 0.9235 baseline; needs ≥0.9735) |
| GRPO CG2 | lr 1.5e-5, kl 0.1, λ 0.03, 300 steps; dev ratio 1.0268, mean 0.9333 | greedy .990/.955/.760/0; pair loss 0.970654; bpb 0.405310; checklist 12/12; length 0.695×/0.752× | **met** (val bpb margin +0.000680) |
| PPO | gate requires RM + GRPO + DPO | not run | gated off |

- CG1 ratio 1.0324 (not eligible), CG3 ratio 1.0208/mean 0.9100 (eligible), CG4 ratio
  1.0339 (not eligible); selection picked CG2 by highest eligible mean active pass.
- DPO D3 remains the Recipe B result (bar met); old §15.14/§15.15 reports untouched.
- Reports: `reports/2026-12-25-recipeC-grid.md`, `reports/2026-12-25-recipeC-rm.md`,
  `reports/2026-12-25-recipeC-grpo.md`.

## v0.5.0 — 2026-12-25

### Features

- Recipe B retention-repair campaign (PLAN §15.15), additive to Phase 3:
  - `tinyllm/anchor.py`: deterministic SFT replay anchor (`SFTAnchor`, masked response-token
    CE via `sft.make_example`) and SFT dev/manifest helpers.
  - `tinyllm/reward.py`: optional `reward.freeze_backbone: true` (head-only RM, 512 trainable
    params) and `--dev-only` tuning mode.
  - `tinyllm/dpo.py` / `tinyllm/grpo.py`: optional `anchor_file` / `anchor_weight` /
    `anchor_batch` / `anchor_seed` and `--dev-only` selection mode; selected full runs still
    use the unchanged §15.4 held-out ruler once.
  - `scripts/diagnose_phase3.py` (P3.0 per-position diagnostic + S2 dev baseline),
    `scripts/select_recipeb.py` (dev-grid selection), `configs/recipeB-*.yaml`,
    `tests/test_recipeb.py`.

### Results (GB10, bf16 autocast, fp32 loss, seed 1234)

| arm | dev selection | full held-out / final | bar |
|---|---|---|---|
| RM (frozen backbone, head only) | R1 0.8675 / R2 0.8495; both `wrong_story` 0.513–0.530 < 0.60 | not run (negative on dev rule; held-out unread) | **not met** |
| DPO | D3 (lr 1e-5, β 0.3, λ 0.25): dev implicit 0.9830, dev pair-loss ratio 1.0200 | implicit 0.9850; pair loss 0.968362; val bpb 0.405064; checklist 12/12; length 1.007×/0.961× | **met** |
| GRPO + verifier | G2 (lr 2.5e-5, kl 0.1, λ 0.02): mean active dev pass 0.9533, dev ratio 1.0405 | held-out greedy 0.995 / 0.980 / 0.740 / 0.000; pair loss 0.983348 pass; val bpb 0.409588 fail | **not met** (only val bpb) |
| PPO | gate requires RM + selected DPO + GRPO bars | not run | gated off |

- P3.0 diagnostic (`sft_dev_100k`, S2 loss 0.912017): DPO +0.134 at all response positions,
  EOS loss 0.438 → 1.799; GRPO +0.139 mostly mid/late positions, early/EOS improved.
- Reported in `reports/2026-12-25-recipeB-diagnostic.md`, `2026-12-25-recipeB-grid.md`,
  `2026-12-25-recipeB-dpo.md`, `2026-12-25-recipeB-grpo.md`.
- Reading: DPO's retention miss is repairable at fixed thresholds (smaller lr + stronger β +
  SFT anchor); GRPO repairs pair loss, checklist and length and hugely improves all three
  active families, but val bpb remains 0.003598 over the pre-registered limit. Head-only
  frozen RM loses `wrong_story` accuracy; PPO stays gated off. No post-hoc tuning; original
  §15.14 reports and bars untouched.

## v0.4.0 — 2026-12-25

### Features

- Phase 3 (PLAN §15): preference and RL layer on top of S2, additive.
  - `scripts/build_pref_data.py`: 20,000 train / 1,000 dev / 2,000 held-out preference
    pairs from four corruption families; length control exact for shuffle/swap, ±5 % for
    wrong-story, truncated shorter by construction; manifest `pref` block.
  - `scripts/build_rl_data.py` + `tinyllm/verify.py`: 4,800 / 400 / 800 constraint prompts
    over subject, two_subjects, target_word, three_sentences; deterministic binary verifier;
    manifest `rlvr` block.
  - `tinyllm/reward.py` (BT head on final hidden state, baselines, retention ruler,
    eval-only), `tinyllm/dpo.py` (β=0.1, frozen S2 reference, response-token log-probs),
    `tinyllm/grpo.py` (G=8, group-normalised advantage, flat groups zero, KL to S2),
    `tinyllm/ppo.py` (gated, RM + value head + GAE + clip, hard-stop guard).
  - `tinyllm/model.py`: optional `return_hidden=False` hook (default outputs unchanged).
  - Configs: `configs/{reward,dpo,grpo,ppo}-d26m-*.yaml`; tests: `test_phase3.py`,
    `test_pref_data.py`, `test_verifier.py`.
- Reports added: `reports/2026-12-25-reward-d26m-pref.md`,
  `reports/2026-12-25-dpo-d26m-pref.md`, `reports/2026-12-25-grpo-d26m-rlvr.md`,
  `reports/2026-12-25-ppo-d26m-pref.md`.

### Results (GB10, bf16 autocast, fp32 loss, seed 1234)

| arm | target metric | SFT held-out pair loss | val bpb | checklist | bar |
|---|---|---|---|---|---|
| reward model | held-out pair accuracy 0.9845 | 1.3350 | 0.587743 | 4/12 | accuracy bar met; backbone retention fails |
| DPO | held-out implicit accuracy 0.9875 | 1.0875 | 0.431322 | 12/12 | not met |
| GRPO + verifier | held-out greedy subject 0.685→0.995, two_subjects 0.305→0.980, target_word 0.205→0.845 | 1.0822 | 0.442885 | 12/12 | not met |
| PPO (gated in) | hard stop at step 149; SFT held-out 8.4312 > 1.041977; true verifier 0.355→0 | 8.4312 | 1.562029 | 8/12 | hard stop triggered |

Baselines on held-out preference pairs: random 0.5000, length 0.5503, subject-overlap
0.5870, S2 mean NLL 0.9235. GRPO baseline calibration: `three_sentences` is flat at zero;
the other three families have non-zero group variance. DPO and GRPO improved their target
objective while exceeding the pre-registered retention limits; the RM backbone lost its
generative contract; PPO collapsed and hit its hard stop. No post-hoc tuning or threshold
change was applied. Refusal and sycophancy remain unmeasured (no data).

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
