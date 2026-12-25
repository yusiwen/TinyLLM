# Reward-model report

- name: recipeF-rm-f4
- device: NVIDIA GB10
- dtype: bf16 autocast, fp32 loss
- torch: 2.15.0+cu132
- config_hash: deeba97ceece4aa7258cead301144a99935948a0f2250c145efe1ee0173aab9b
- config_file_sha256: dd2f089423afb2bafffb0d338792f9d789773a59d3255aa37d537f0ad9dcf251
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
- train_wall_s: 974.1
- freeze_backbone: True
- unfreeze_last_n: 8
- anchor_weight: 0.2
- anchor_file: data/processed/sft_train_100k.jsonl
- anchor_batch: 8
- loss: Bradley-Terry -log sigmoid(r_chosen - r_rejected) + anchor_weight * SFT CE
- reward_head: linear pool=last head_hidden=256

## Training

| steps | first_loss | final_loss | mean_loss | wall_s |
|---|---|---|---|---|
| 1875 | 1.0460 | 0.1547 | 0.2411 | 974.1 |

## Dev pairwise accuracy

| accuracy | pairs | margin |
|---|---|---|
| 0.9675 | 1000 | +16.9812 |

## Held-out pairwise accuracy (reserved rows 5,000–9,999)

| metric | value |
|---|---|
| overall accuracy | 0.9722 |
| overall margin | +17.0073 (std 7.6196) |
| pairs | 2000 |
| wins / ties | 1944 / 1 |
| length–reward Spearman | +0.1134 |

## Held-out per corruption family

| family | pairs | accuracy | margin | length_base | overlap_base | nll_base |
|---|---|---|---|---|---|---|
| shuffle_sentences | 1000 | 0.9970 | +20.5616 | 0.5000 | 0.5000 | 1.0000 |
| swap_last_two | 500 | 0.9290 | +10.7573 | 0.5000 | 0.5000 | 0.9860 |
| truncated | 200 | 1.0000 | +18.7374 | 1.0000 | 0.6775 | 0.7000 |
| wrong_story | 300 | 0.9433 | +14.4228 | 0.5017 | 0.9617 | 0.7133 |

## Non-learned baselines (held-out)

| baseline | overall | notes |
|---|---|---|
| random | 0.5000 | constant guess |
| length | 0.5503 | higher token count wins; exact ties = 0.5 |
| subject_overlap | 0.5870 | shared alphabetic words with question; ties = 0.5 |
| S2 mean NLL | 0.9235 | higher score = lower response NLL; ties = 0.5 |
| reward model | 0.9722 | trained head; ties = 0.5 |

## Pre-registered bar (PLAN 15.4)

| check | value |
|---|---|
| overall >= 0.70 | True |
| every family >= 0.60 | True |
| >= best baseline + 0.05 | False |
| best baseline | 0.9235 |
| BAR MET | False |
## Retention (Recipe F RM full bar, PLAN §15.19)

| axis | value | limit / check | pass |
|---|---|---|---|
| SFT held-out pair loss | 0.958391 | ≤ 0.994615 | True |
| val bpb | 0.405161 | ≤ 0.405990 | True |
| checklist | 11/12 | 12/12 | False |
| length (checklist / heldout16) | 1.091× / 0.978× | ≤ 1.10× each | True |
| retention met | — | — | False |

## Recipe F RM final verdict

- selected: F4 (lr 1.5e-5, λ 0.20, 3 epochs / 1,875 steps, all 8 blocks unfrozen + linear head)
- dev pref accuracy 0.9680 (families shuffle_sentences 1.0000, swap_last_two 0.9200, truncated 0.9950, wrong_story 0.9200); dev SFT ratio 1.0114
- held-out pairwise accuracy **0.9722** (families shuffle_sentences 0.9970, swap_last_two 0.9290, truncated 1.0000, wrong_story 0.9433); required ≥ 0.9735 → **False** (gap 0.00125)
- retention: pair loss 0.958391 pass, val bpb 0.405161 pass, checklist **11/12 fail**, length 1.091×/0.978× pass → retention_met False
- **RM bar met: False** (accuracy 0.00125 short and checklist 11/12; PPO gate stays closed; no post-hoc tuning)
