# Reward-model report

- name: recipeD-rm-d4
- device: NVIDIA GB10
- dtype: bf16 autocast, fp32 loss
- torch: 2.15.0+cu132
- config_hash: b319816ecdb2f6f1b6fafa2c8740d7005fcc825c4983f6afd2e1fb223f60b494
- config_file_sha256: 7369e453fe5b944aa380b69508e40937c52a1f3481400f91719d30b6f60060e5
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
- epochs: 2
- lr: 1e-05
- warmup_iters: 50
- train_wall_s: 651.7
- freeze_backbone: True
- unfreeze_last_n: 8
- anchor_weight: 0.5
- anchor_file: data/processed/sft_train_100k.jsonl
- anchor_batch: 8
- loss: Bradley-Terry -log sigmoid(r_chosen - r_rejected) + anchor_weight * SFT CE
- reward_head: linear pool=last head_hidden=256

## Training

| steps | first_loss | final_loss | mean_loss | wall_s |
|---|---|---|---|---|
| 1250 | 1.2796 | 0.6131 | 0.5428 | 651.7 |

## Dev pairwise accuracy

| accuracy | pairs | margin |
|---|---|---|
| 0.9595 | 1000 | +10.9542 |

## Held-out pairwise accuracy (reserved rows 5,000–9,999)

| metric | value |
|---|---|
| overall accuracy | 0.9665 |
| overall margin | +10.9540 (std 5.7111) |
| pairs | 2000 |
| wins / ties | 1932 / 2 |
| length–reward Spearman | +0.0692 |

## Held-out per corruption family

| family | pairs | accuracy | margin | length_base | overlap_base | nll_base |
|---|---|---|---|---|---|---|
| shuffle_sentences | 1000 | 0.9970 | +14.2193 | 0.5000 | 0.5000 | 1.0000 |
| swap_last_two | 500 | 0.9260 | +5.6216 | 0.5000 | 0.5000 | 0.9860 |
| truncated | 200 | 1.0000 | +12.6046 | 1.0000 | 0.6775 | 0.7000 |
| wrong_story | 300 | 0.9100 | +7.8566 | 0.5017 | 0.9617 | 0.7133 |

## Non-learned baselines (held-out)

| baseline | overall | notes |
|---|---|---|
| random | 0.5000 | constant guess |
| length | 0.5503 | higher token count wins; exact ties = 0.5 |
| subject_overlap | 0.5870 | shared alphabetic words with question; ties = 0.5 |
| S2 mean NLL | 0.9235 | higher score = lower response NLL; ties = 0.5 |
| reward model | 0.9665 | trained head; ties = 0.5 |

## Pre-registered bar (PLAN 15.4)

| check | value |
|---|---|
| overall >= 0.70 | True |
| every family >= 0.60 | True |
| >= best baseline + 0.05 | False |
| best baseline | 0.9235 |
| BAR MET | False |
## Retention (Recipe D full RM bar, PLAN §15.16/§15.17)

| axis | value | limit / check | pass |
|---|---|---|---|
| SFT held-out pair loss | 0.954929 | ≤ 0.994615 | True |
| val bpb | 0.402107 | ≤ 0.405990 | True |
| checklist | 11/12 | 12/12 | False |
| length (checklist / heldout16) | 1.072× / 0.977× | ≤ 1.10× each | True |
| retention met | — | — | False |

## Recipe D RM final verdict

- selected: D4 (`unfreeze_last_n=8`, anchor λ 0.5, lr 1e-5; 24,912,384 trainable params)
- dev pref accuracy 0.9595 (families shuffle_sentences 1.0000, swap_last_two 0.8900, truncated 0.9900, wrong_story 0.9200); dev SFT ratio 1.0078 at selection (dev-only run)
- held-out pairwise accuracy **0.9665** (families shuffle_sentences 0.9970, swap_last_two 0.9260, truncated 1.0000, wrong_story 0.9100); required ≥ 0.9735 → **False**
- retention: pair loss 0.954929 pass, val bpb 0.402107 pass, length 1.072×/0.977× pass, checklist **11/12 fail** → retention_met False
- **RM bar met: False** (fails accuracy baseline-margin by 0.0070 and checklist by one item; PPO gate stays closed; no post-hoc tuning)
