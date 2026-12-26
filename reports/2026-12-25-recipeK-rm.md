# Recipe K RM — selected K4 full report (PLAN §15.24)

- name: recipeK-rm-selected (source grid tag K4)
- device: NVIDIA GB10
- dtype: bf16 autocast, fp32 loss
- torch: 2.15.0+cu132
- init_from: runs/2026-12-24-sft-d26m-2b-100k/ckpt.pt
- data: `data/processed/pref_train_50k.jsonl` (50,000; shuffle 20,000 / swap_last_two 15,000 / wrong_story 10,000 / truncated 5,000); dev `pref_dev_50k.jsonl` (1,000); held-out `pref_heldout.jsonl` (2,000; reserved rows 5,000–9,999, untouched)
- architecture: linear head, `pool=last_mean_prompt`, head_hidden 256, head_lr 5e-4, backbone lr 1e-5, full 8-block unfreeze, anchor `sft_train_100k.jsonl` batch 8 λ0.55
- schedule: 4,686 steps (3 epochs), batch 32, seed 1234, cuda:0; `train_wall_s` 2448.3
- checkpoint: `runs/2026-12-25-recipeK-rm-selected/ckpt.pt` (SHA-256 `83f33a6ee46d6dcae03a725480b015de84d2b63d3cd4a860a16f6a48ea04d280`)

## Dev grid result (K4)

- dev accuracy **0.9830** (families 1.0000 / 0.9533 / 1.0000 / 0.9850)
- dev SFT loss 0.920055, dev ratio **1.00881**
- checklist probe **12/12**, mean tokens 183.0 = **1.0417×** S2 baseline → dev checklist eligible
- other candidates: K1 0.9815, checklist 11/12 + 1.1034×; K2 0.9815, checklist 12/12 + 0.9839×; K3 0.9830, checklist 11/12 + 1.2125×; K4 selected (highest eligible dev accuracy)

## Held-out accuracy (single eval-only pass)

| metric | value |
|---|---|
| overall accuracy | **0.9840** (1967 wins, 2 ties, 2000 pairs) |
| margin | +36.5323 (std 17.8606) |
| shuffle_sentences | 1.0000 (1000/1000) |
| swap_last_two | 0.9600 (479 wins, 2 ties / 500) |
| truncated | 1.0000 (200/200) |
| wrong_story | 0.9600 (288/300) |
| best non-learned baseline | 0.9235 (S2 mean NLL) |
| required ≥0.9735 | **met** (margin +0.0105) |
| overall ≥0.70 / each family ≥0.60 | True / True |

## Retention (same checkpoint)

| axis | value | requirement | pass |
|---|---:|---|---|
| SFT held-out pair loss | **0.956691** | ≤0.994615 | True |
| val bpb | **0.402258** | ≤0.405990 | True |
| checklist | **12/12** | 12/12 | True |
| checklist mean tokens | **183.0 (1.0417×)** | ≤1.10× | True |
| heldout16 mean tokens | **174.5 (0.9718×)** | ≤1.10× | True |

**RM bar met: True.** PPO gate opened (DPO D3, GRPO CG2 already met); PPO runs under §15.8 with `configs/recipeK-ppo.yaml`; see `reports/2026-12-25-recipeK-ppo.md`.

## Files

- `runs/2026-12-25-recipeK-selection.json`, `runs/2026-12-25-recipeK-rm-selected/{retention_eval.json,metrics.json,eval.log}`
- `configs/recipeK-rm-k{1..4}.yaml`, `configs/recipeK-rm-selected.yaml`, `configs/recipeK-ppo.yaml`
- `scripts/probe_checklist.py`, `scripts/select_recipeK.py`, `tests/test_recipeK.py`
- `reports/2026-12-25-recipeK-grid.md`, this report
