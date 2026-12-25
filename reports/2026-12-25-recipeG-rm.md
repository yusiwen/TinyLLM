# Reward-model report

- name: recipeG-rm-g1
- device: NVIDIA GB10
- dtype: bf16 autocast, fp32 loss
- torch: 2.15.0+cu132
- config_hash: 7b5c79cc857b8be6181cd2a8301e8d3d66d7216062dc655ab5fd7476a83af62c
- config_file_sha256: e1d5312aa8a34717498a617621c75ae6c531916994190decf5e7afa5945ad49c
- manifest_sha256: bbacce588fc02aa2a84f7cfe0335a6b20537535e0a292cddcbb57eb37992091a
- tokenizer_sha256: 4ad6d9b8840976e9fcb9a5a0087c4a5ef47ee0cdb475d0cc7944f51753289c7c
- init_from: runs/2026-12-24-sft-d26m-2b-100k/ckpt.pt
- init_ckpt_sha256: f42030725f2bdf953365026a1f30d0f93cd3acc696d2b48b0e2a442b15ff03c5
- template_version: 1
- template_sha256: 82d82d55ca28651409a480ce5275ea16ec596fb1dc01a9a7fd06585a2b159ae9
- seed: 1234
- train_file: data/processed/pref_train.jsonl
- train_file_sha256: 08eaeb5cd6ba16a587adb7a88f575029dbe040c1dc94294c7aa0e07b6ce7a856
- pairs: 20000
- dev_file: data/processed/pref_dev.jsonl
- heldout_file: data/processed/pref_heldout.jsonl
- heldout_file_sha256: 6eb4616ce7340370b498ca4b124cd11ef1a40606844caed4cb3ee30ecdb805a3
- epochs: 3
- lr: 1.5e-05
- warmup_iters: 50
- train_wall_s: 973.8
- freeze_backbone: True
- unfreeze_last_n: 8
- anchor_weight: 0.25
- anchor_file: data/processed/sft_train_100k.jsonl
- anchor_batch: 8
- loss: Bradley-Terry -log sigmoid(r_chosen - r_rejected) + anchor_weight * SFT CE
- reward_head: linear pool=last head_hidden=256

## Training

| steps | first_loss | final_loss | mean_loss | wall_s |
|---|---|---|---|---|
| 1875 | 1.0850 | 0.1936 | 0.2819 | 973.8 |

## Dev pairwise accuracy

| accuracy | pairs | margin |
|---|---|---|
| 0.9675 | 1000 | +16.7533 |

## Held-out pairwise accuracy (reserved rows 5,000–9,999)

| metric | value |
|---|---|
| overall accuracy | 0.9715 |
| overall margin | +16.7913 (std 7.5780) |
| pairs | 2000 |
| wins / ties | 1943 / 0 |
| length–reward Spearman | +0.1109 |

## Held-out per corruption family

| family | pairs | accuracy | margin | length_base | overlap_base | nll_base |
|---|---|---|---|---|---|---|
| shuffle_sentences | 1000 | 0.9970 | +20.3195 | 0.5000 | 0.5000 | 1.0000 |
| swap_last_two | 500 | 0.9280 | +10.6667 | 0.5000 | 0.5000 | 0.9860 |
| truncated | 200 | 1.0000 | +18.5235 | 1.0000 | 0.6775 | 0.7000 |
| wrong_story | 300 | 0.9400 | +14.0836 | 0.5017 | 0.9617 | 0.7133 |

## Non-learned baselines (held-out)

| baseline | overall | notes |
|---|---|---|
| random | 0.5000 | constant guess |
| length | 0.5503 | higher token count wins; exact ties = 0.5 |
| subject_overlap | 0.5870 | shared alphabetic words with question; ties = 0.5 |
| S2 mean NLL | 0.9235 | higher score = lower response NLL; ties = 0.5 |
| reward model | 0.9715 | trained head; ties = 0.5 |

## Pre-registered bar (PLAN 15.4)

| check | value |
|---|---|
| overall >= 0.70 | True |
| every family >= 0.60 | True |
| >= best baseline + 0.05 | False |
| best baseline | 0.9235 |
| BAR MET | False |
## Retention (Recipe G RM full bar, PLAN §15.20)

| axis | value | limit / check | pass |
|---|---|---|---|
| SFT held-out pair loss | 0.957832 | ≤ 0.994615 | True |
| val bpb | 0.404476 | ≤ 0.405990 | True |
| checklist | 12/12 | 12/12 | True |
| length (checklist / heldout16) | 1.045× / 0.995× | ≤ 1.10× each | True |
| retention met | — | — | True |

## Recipe G RM final verdict

- selected: G1 (lr 1.5e-5, λ 0.25, 3 epochs / 1,875 steps, all 8 blocks unfrozen + linear head)
- dev pref accuracy 0.9685 (families shuffle_sentences 0.9990, swap_last_two 0.9160, truncated 1.0000, wrong_story 0.9267); dev SFT ratio 1.0108
- held-out pairwise accuracy **0.9715** (families shuffle_sentences 0.9970, swap_last_two 0.9280, truncated 1.0000, wrong_story 0.9400); required ≥ 0.9735 → **False** (gap 0.0020)
- retention: pair loss 0.957832 pass, val bpb 0.404476 pass, checklist **12/12 pass**, length 1.045×/0.995× pass → retention_met True
- **RM bar met: False** (accuracy 0.0020 short; retention conjunction passes; PPO gate stays closed; no post-hoc tuning)
