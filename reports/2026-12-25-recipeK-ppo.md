# PPO report

- name: recipeK-ppo
- device: NVIDIA GB10
- dtype: bf16 autocast, fp32 loss
- torch: 2.15.0+cu132
- config_hash: 9e3b9c87c799f2d98124044a11d55db06dcf0acfbb275ef8c63b7b62e509b2be
- config_file_sha256: bfe622920481c09ba71f990834d1bfe5112ca48e433f9465cb578827aad12a85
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
- prompts_per_step: 16
- ppo_epochs: 4
- temperature: 0.9
- top_p: 0.95
- max_new_tokens: 192
- kl_coef: 0.05
- clip_eps: 0.2
- gamma: 1.0
- gae_lambda: 0.95
- value_coef: 0.5
- lr: 1e-05
- warmup_iters: 20
- train_wall_s: 889.7
- hard_stop_loss: 1.041977
- note: RM = P3.1 reward model; true verifier pass logged as over-optimization probe

## Training and failure probes

| metric | value |
|---|---|
| RM score (first/last 50-step mean) | +3.9323 → -0.0600 |
| true verifier pass (first/last 50-step mean) | 0.3312 → 0.0000 |
| completion tokens (first/last) | 163.0 → 192.0 |
| KL mean (first/last) | +0.3496 → +3.6971 |
| hard-stop guard | TRIGGERED (limit 1.041977) |

## Post-training held-out constraints (greedy, reserved rows 5,000–9,999)

| family | s2_greedy | ppo_greedy | delta |
|---|---|---|---|
| subject | 0.6850 | 0.0000 | -0.6850 |
| two_subjects | 0.3050 | 0.0000 | -0.3050 |
| target_word | 0.2050 | 0.0000 | -0.2050 |
| three_sentences | 0.0000 | 0.0000 | +0.0000 |

## Retention (S2 ruler)

| metric | value |
|---|---|
| SFT held-out pair loss | 8.1299 (limit <= 0.994615; hard stop 1.041977) |
| story val bpb | 1.003877 (limit <= 0.405990) |
| Δ_forget vs D-26M 2B base | +0.617887 |
| checklist | 0/12 |
| mean output tokens (12 checklist) | 737.83 |
| mean output tokens (16 held-out prompts) | 416.75 |

## Pre-registered protocol (PLAN 15.8 — no superiority bar)

| check | value |
|---|---|
| completed without hard-stop | False |
| sft_heldout_loss_le_0.994615 | False |
| sft_heldout_loss_below_hard_stop_1.041977 | False |
| val_bpb_le_0.405990 | False |
| checklist_12_of_12 | False |
| length_guard_le_1.10x | False |
| protocol completed | False |
