# Reward-model report

- name: recipeC-reward-h2
- device: NVIDIA GB10
- dtype: bf16 autocast, fp32 loss
- torch: 2.15.0+cu132
- config_hash: 24a4190a7493e84c06ad8209ca6a0324d0b66f541763bdde6a936df88258d79b
- config_file_sha256: f79e8cf865b4c1ff961e9693d775471db1637d9c549c2b1ec71af14972b019e6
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
- lr: 0.001
- warmup_iters: 50
- train_wall_s: 198.5
- freeze_backbone: True
- loss: Bradley-Terry -log sigmoid(r_chosen - r_rejected)
- reward_head: mlp pool=last_mean head_hidden=256

## Training

| steps | first_loss | final_loss | mean_loss | wall_s |
|---|---|---|---|---|
| 1250 | 0.7078 | 0.2979 | 0.2199 | 198.5 |

## Dev pairwise accuracy

| accuracy | pairs | margin |
|---|---|---|
| 0.9225 | 1000 | +7.5986 |

## Held-out pairwise accuracy (reserved rows 5,000–9,999)

| metric | value |
|---|---|
| overall accuracy | 0.9080 |
| overall margin | +7.6477 (std 6.5231) |
| pairs | 2000 |
| wins / ties | 1816 / 0 |
| length–reward Spearman | +0.0523 |

## Held-out per corruption family

| family | pairs | accuracy | margin | length_base | overlap_base | nll_base |
|---|---|---|---|---|---|---|
| shuffle_sentences | 1000 | 0.9980 | +12.2192 | 0.5000 | 0.5000 | 1.0000 |
| swap_last_two | 500 | 0.8540 | +1.8426 | 0.5000 | 0.5000 | 0.9860 |
| truncated | 200 | 0.9900 | +9.3592 | 1.0000 | 0.6775 | 0.7000 |
| wrong_story | 300 | 0.6433 | +0.9433 | 0.5017 | 0.9617 | 0.7133 |

## Non-learned baselines (held-out)

| baseline | overall | notes |
|---|---|---|
| random | 0.5000 | constant guess |
| length | 0.5503 | higher token count wins; exact ties = 0.5 |
| subject_overlap | 0.5870 | shared alphabetic words with question; ties = 0.5 |
| S2 mean NLL | 0.9235 | higher score = lower response NLL; ties = 0.5 |
| reward model | 0.9080 | trained head; ties = 0.5 |

## Pre-registered bar (PLAN 15.4)

| check | value |
|---|---|
| overall >= 0.70 | True |
| every family >= 0.60 | True |
| >= best baseline + 0.05 | False |
| best baseline | 0.9235 |
| BAR MET | False |
## Frozen-backbone retention (four axes, PLAN §15.16)

| axis | value | limit / check | pass |
|---|---|---|---|
| SFT held-out pair loss | 0.947252 | ≤ 0.994615 | True |
| val bpb | 0.397011 | ≤ 0.405990 | True |
| checklist | 12/12 | 12/12 | True |
| length (checklist / heldout16) | 1.000× / 1.000× | ≤ 1.10× each | True |
| retention met | — | — | True |

## Recipe C RM final verdict

- chosen candidate: H2 (`pool=last_mean`, `head_type=mlp`, `head_hidden=256`, `lr=1e-3`, frozen backbone / 262,657 trainable params)
- dev accuracy 0.9225 (families shuffle_sentences 0.9990, swap_last_two 0.8680, truncated 0.9900, wrong_story 0.7133)
- held-out pairwise accuracy **0.9080**; families shuffle_sentences 0.9980, swap_last_two 0.8540, truncated 0.9900, wrong_story 0.6433
- required ≥ best baseline + 0.05 = 0.9735 (best baseline 0.9235) → **False**
- **RM bar met: False** (accuracy conjunction fails on the baseline-margin axis; retention conjunction passes)
