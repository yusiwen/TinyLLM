# GRPO + verifier report

- name: recipeC-grpo-cg2
- device: NVIDIA GB10
- dtype: bf16 autocast, fp32 loss
- torch: 2.15.0+cu132
- config_hash: ee4fc3130a07c4caea53da0530b12a720f9e6c78e5e852664f45ff56c4e29eab
- config_file_sha256: bd1d03b156f8f673f21cc562a7e08978bae55cda2c7877dc41f3926d870859b5
- manifest_sha256: bbacce588fc02aa2a84f7cfe0335a6b20537535e0a292cddcbb57eb37992091a
- tokenizer_sha256: 4ad6d9b8840976e9fcb9a5a0087c4a5ef47ee0cdb475d0cc7944f51753289c7c
- init_from: runs/2026-12-24-sft-d26m-2b-100k/ckpt.pt
- init_ckpt_sha256: f42030725f2bdf953365026a1f30d0f93cd3acc696d2b48b0e2a442b15ff03c5
- template_version: 1
- template_sha256: 82d82d55ca28651409a480ce5275ea16ec596fb1dc01a9a7fd06585a2b159ae9
- seed: 1234
- reference_from: runs/2026-12-24-sft-d26m-2b-100k/ckpt.pt
- reference_ckpt_sha256: f42030725f2bdf953365026a1f30d0f93cd3acc696d2b48b0e2a442b15ff03c5
- train_file: data/processed/rlvr_train.jsonl
- train_file_sha256: 1ba6e5b9acf63f04070e2635efee7e0494bf8295392475223d1a0e8fccb1645f
- prompts: 4800
- dev_file: data/processed/rlvr_dev.jsonl
- heldout_file: data/processed/rlvr_heldout.jsonl
- heldout_file_sha256: 4a0f282ccf4b96da841f049febc6cd716f0c64860c48464e5c17fc13b6299648
- verifier_sha256: cb5822f68dbb2a99ac0817292424ff7f60c4e5d091a908de85728e1d715a4b7d
- group_size: 8
- prompts_per_step: 8
- temperature: 0.9
- top_p: 0.95
- max_new_tokens: 192
- kl_coef: 0.1
- clip_eps: 0.2
- anchor_weight: 0.03
- anchor_file: data/processed/sft_train_100k.jsonl
- anchor_file_sha256: c1edaee545459b850e9b7af73202e8311e8e44c0c6d9300746fcb74c8f0b13cb
- anchor_batch: 8
- dev_sft_loss: 0.936645
- dev_sft_loss_ratio: 1.027004
- lr: 1.5e-05
- warmup_iters: 20
- train_wall_s: 1090.1
- note: constraint satisfaction, not truth; flat groups give zero advantage

## Training

| steps | steps_with_gradient | mean_reward | flat_group_fraction | final_loss | wall_s |
|---|---|---|---|---|---|
| 300 | 283 | 0.6011 | 0.6767 | 0.0687 | 1090.1 |

## S2 baseline calibration

Dev greedy and dev sampled (G=8) calibrate group variance before any gradient step; held-out greedy is the baseline for the post-training bar. Calibration gate (PLAN 15.7): at least two families must have non-zero within-group variance under G=8.

| split | family | greedy | sample_pass | flat_frac | mean_group_variance | any_pass | all_pass |
|---|---|---|---|---|---|---|---|
| dev | subject | 0.7300 | 0.6587 | 0.030 | 0.1883 | 1.0000 | 0.0300 |
| dev | two_subjects | 0.3200 | 0.1837 | 0.360 | 0.1130 | 0.6400 | 0.0000 |
| dev | target_word | 0.2600 | 0.1388 | 0.420 | 0.0964 | 0.5800 | 0.0000 |
| dev | three_sentences | 0.0000 | 0.0000 | 1.000 | 0.0000 | 0.0000 | 0.0000 |
| held-out | subject | 0.6850 | — | — | — | — | — |
| held-out | two_subjects | 0.3050 | — | — | — | — | — |
| held-out | target_word | 0.2050 | — | — | — | — | — |
| held-out | three_sentences | 0.0000 | — | — | — | — | — |

## Post-training held-out (reserved rows 5,000–9,999)

| family | base_greedy | policy_greedy | delta | sample_pass | flat_frac_eval |
|---|---|---|---|---|---|
| subject | 0.6850 | 0.9900 | +0.3050 | 0.9794 | 0.865 |
| two_subjects | 0.3050 | 0.9550 | +0.6500 | 0.9137 | 0.720 |
| target_word | 0.2050 | 0.7600 | +0.5550 | 0.6731 | 0.335 |
| three_sentences | 0.0000 | 0.0000 | +0.0000 | 0.0000 | 1.000 |

## Retention (S2 ruler)

| metric | value |
|---|---|
| SFT held-out pair loss | 0.9707 (limit <= 0.994615) |
| story val bpb | 0.405310 (limit <= 0.405990) |
| Δ_forget vs D-26M 2B base | +0.019320 |
| checklist | 12/12 |
| mean output tokens (12 checklist) | 122.08 |
| mean output tokens (16 held-out prompts) | 135.06 |

## Pre-registered bar (PLAN 15.4)

| check | value |
|---|---|
| at least 2 families +0.10 | 3 families |
| no family > 0.05 below baseline | True |
| sft_heldout_loss_le_0.994615 | True |
| val_bpb_le_0.405990 | True |
| checklist_12_of_12 | True |
| length_guard_le_1.10x | True |
| retention_met | True |
| BAR MET | True |
