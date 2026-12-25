# DPO report

- name: recipeB-dpo-d3
- device: NVIDIA GB10
- dtype: bf16 autocast, fp32 loss
- torch: 2.15.0+cu132
- config_hash: c5a7b06a376a74654d9dc94520f6ed01157a62332fc6d4653a0e2f837551004d
- config_file_sha256: e57fe81ce51cee1f1c7deecdf9571b808484e487c448de91d7a03c066d0cebf1
- manifest_sha256: bbacce588fc02aa2a84f7cfe0335a6b20537535e0a292cddcbb57eb37992091a
- tokenizer_sha256: 4ad6d9b8840976e9fcb9a5a0087c4a5ef47ee0cdb475d0cc7944f51753289c7c
- init_from: runs/2026-12-24-sft-d26m-2b-100k/ckpt.pt
- init_ckpt_sha256: f42030725f2bdf953365026a1f30d0f93cd3acc696d2b48b0e2a442b15ff03c5
- template_version: 1
- template_sha256: 82d82d55ca28651409a480ce5275ea16ec596fb1dc01a9a7fd06585a2b159ae9
- seed: 1234
- reference_from: runs/2026-12-24-sft-d26m-2b-100k/ckpt.pt
- reference_ckpt_sha256: f42030725f2bdf953365026a1f30d0f93cd3acc696d2b48b0e2a442b15ff03c5
- train_file: data/processed/pref_train.jsonl
- train_file_sha256: 08eaeb5cd6ba16a587adb7a88f575029dbe040c1dc94294c7aa0e07b6ce7a856
- pairs: 20000
- dev_file: data/processed/pref_dev.jsonl
- heldout_file: data/processed/pref_heldout.jsonl
- heldout_file_sha256: 6eb4616ce7340370b498ca4b124cd11ef1a40606844caed4cb3ee30ecdb805a3
- epochs: 1
- lr: 1e-05
- warmup_iters: 50
- beta: 0.3
- anchor_weight: 0.25
- anchor_file: data/processed/sft_train_100k.jsonl
- anchor_file_sha256: c1edaee545459b850e9b7af73202e8311e8e44c0c6d9300746fcb74c8f0b13cb
- anchor_batch: 8
- dev_sft_loss: 0.930237
- dev_sft_loss_ratio: 1.019978
- reference_logp_precompute: yes (frozen reference, response-token sums, incl. EOS)
- ref_precompute_wall_s: 201.5
- train_wall_s: 362.1

## Training

| steps | first_loss | final_loss | mean_loss | wall_s |
|---|---|---|---|---|
| 625 | 0.8766 | 0.1966 | 0.2995 | 362.1 |

## Held-out preference (reserved rows 5,000–9,999)

| metric | value |
|---|---|
| implicit reward accuracy | 0.9850 |
| implicit reward margin | +32.4492 |
| policy likelihood accuracy | 0.8690 |
| policy likelihood margin | +152.0417 |
| pairs | 2000 |

## Held-out per corruption family

| family | pairs | implicit_accuracy | implicit_margin | policy_acc |
|---|---|---|---|---|
| shuffle_sentences | 1000 | 1.0000 | +50.3922 | 1.0000 |
| swap_last_two | 500 | 0.9740 | +11.2432 | 0.9880 |
| truncated | 200 | 0.9550 | +7.3941 | 0.0000 |
| wrong_story | 300 | 0.9733 | +24.6860 | 0.8133 |

## Retention (S2 ruler)

| metric | value |
|---|---|
| SFT held-out pair loss | 0.9684 (limit <= 0.994615) |
| story val bpb | 0.405064 (limit <= 0.405990) |
| Δ_forget vs D-26M 2B base | +0.019074 |
| checklist | 12/12 |
| mean output tokens (12 checklist) | 176.83 (1.007x S2) |
| mean output tokens (16 held-out prompts) | 172.62 (0.961x S2) |

## Pre-registered bar (PLAN 15.4)

| check | value |
|---|---|
| held-out implicit accuracy >= 0.65 | True |
| sft_heldout_loss_le_0.994615 | True |
| val_bpb_le_0.405990 | True |
| checklist_12_of_12 | True |
| length_guard_le_1.10x | True |
| retention_met | True |
| BAR MET | True |
