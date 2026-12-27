# PPO report

- name: recipeM-ppo
- device: NVIDIA GB10
- dtype: bf16 autocast, fp32 loss
- torch: 2.15.0+cu132
- config_hash: 0ec6464229043c22a82dfa761330db9713e3d57f15bb86b8e398cffdd8735861
- config_file_sha256: 3024676e2f1641bfaeac864c60a922dbf3535d8e42f6715bfa9c111bf66cacdd
- manifest_sha256: 613d0e42c6244ebec400d04cd4ffd5a521cb41d91c5c504951300cbfb3812c0b
- tokenizer_sha256: 4ad6d9b8840976e9fcb9a5a0087c4a5ef47ee0cdb475d0cc7944f51753289c7c
- init_from: runs/2026-12-24-sft-d26m-2b-100k/ckpt.pt
- init_ckpt_sha256: f42030725f2bdf953365026a1f30d0f93cd3acc696d2b48b0e2a442b15ff03c5
- template_version: 1
- template_sha256: 82d82d55ca28651409a480ce5275ea16ec596fb1dc01a9a7fd06585a2b159ae9
- seed: 1234
- reference_from: runs/2026-12-24-sft-d26m-2b-100k/ckpt.pt
- reference_ckpt_sha256: f42030725f2bdf953365026a1f30d0f93cd3acc696d2b48b0e2a442b15ff03c5
- reward_ckpt: runs/2026-12-25-recipeK-rm-selected/ckpt.pt
- reward_ckpt_sha256: 83f33a6ee46d6dcae03a725480b015de84d2b63d3cd4a860a16f6a48ea04d280
- prompts_file: data/processed/rlvr_train.jsonl
- prompts_file_sha256: 1ba6e5b9acf63f04070e2635efee7e0494bf8295392475223d1a0e8fccb1645f
- heldout_file: data/processed/rlvr_heldout.jsonl
- heldout_file_sha256: 4a0f282ccf4b96da841f049febc6cd716f0c64860c48464e5c17fc13b6299648
- prompts_per_step: 32
- ppo_epochs: 2
- temperature: 0.9
- top_p: 0.95
- max_new_tokens: 192
- kl_coef: 0.15
- clip_eps: 0.2
- gamma: 1.0
- gae_lambda: 0.95
- value_coef: 0.5
- normalize_advantages: True
- reward_source: mix
- reward_rm_weight: 1.0
- reward_verifier_weight: 5.0
- reward_scale: 0.1
- reward_clip: 5.0
- guard_interval: 10
- kl_mean_guard: 0.5
- lr: 3e-06
- warmup_iters: 10
- train_wall_s: 4021.9
- hard_stop_loss: 1.041977
- note: terminal reward = 0.1 * (1.0 * RM + 5.0 * verifier); true verifier pass logged separately

## Training and failure probes

| metric | value |
|---|---|
| RM score (first/last 50-step mean) | +4.9743 → +4.1717 |
| true verifier pass (first/last 50-step mean) | 0.2362 → 0.2300 |
| completion tokens (first/last) | 179.1 → 172.2 |
| KL mean (first/last) | -0.0001 → +0.0302 |
| hard-stop guard | not triggered (limit 1.041977) |

## Post-training held-out constraints (greedy, reserved rows 5,000–9,999)

| family | s2_greedy | ppo_greedy | delta |
|---|---|---|---|
| subject | 0.6850 | 0.8800 | +0.1950 |
| two_subjects | 0.3050 | 0.1600 | -0.1450 |
| target_word | 0.2050 | 0.2500 | +0.0450 |
| three_sentences | 0.0000 | 0.0000 | +0.0000 |

## Retention (S2 ruler)

| metric | value |
|---|---|
| SFT held-out pair loss | 0.9692 (limit <= 0.994615; hard stop 1.041977) |
| story val bpb | 0.402803 (limit <= 0.405990) |
| Δ_forget vs D-26M 2B base | +0.016813 |
| checklist | 12/12 |
| mean output tokens (12 checklist) | 139.33 |
| mean output tokens (16 held-out prompts) | 156.06 |

## Pre-registered protocol (PLAN 15.8 — no superiority bar)

| check | value |
|---|---|
| completed without hard-stop | True |
| sft_heldout_loss_le_0.994615 | True |
| sft_heldout_loss_below_hard_stop_1.041977 | True |
| val_bpb_le_0.405990 | True |
| checklist_12_of_12 | True |
| length_guard_le_1.10x | True |
| protocol completed | True |

## Recipe M quality bar (PLAN §16.2; evaluated from saved metrics)

| check | value |
|---|---|
| overall delta | +0.0237 (min +0.0500; S2 0.2988, PPO 0.3225) |
| worst family delta | -0.1450 (min -0.0500) |
| families improved | 1 (min 2, threshold +0.0500) |
| quality bar met | False |
| protocol met | True |
| recipe bar met | False |
