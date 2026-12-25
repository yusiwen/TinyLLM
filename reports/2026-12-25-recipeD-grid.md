# Recipe D dev-grid selection and final outcome (PLAN §15.17)

Frozen-only probe first: dev only, held-out never read; `reports/2026-12-25-frozen-rm-probe.md`. H2 dev 0.9220, S2 mean NLL 0.9190, 5-fold CV combination **0.9320** (full-dev optimistic 0.9430) vs required 0.9735 → frozen route closed, backbone unfreeze tested.

| candidate | unfreeze last n | anchor λ | lr | dev acc | shuffle / swap / trunc / wrong_story | dev SFT ratio | eligible | wall s |
|---|---|---|---|---|---|---|---|---|
| D1 | 1 | 0.25 | 2e-05 | 0.9105 | 0.9980 / 0.8940 / 1.0000 / 0.5867 | 1.0011 | False | 270.6 |
| D2 | 2 | 0.25 | 2e-05 | 0.9185 | 1.0000 / 0.8920 / 1.0000 / 0.6367 | 1.0018 | False | 327.6 |
| D3 | 8 | 0.25 | 1e-05 | 0.9600 | 1.0000 / 0.8880 / 0.9900 / 0.9267 | 1.0098 | True | 650.8 |
| D4 | 8 | 0.5 | 1e-05 | 0.9600 | 1.0000 / 0.8920 / 0.9900 / 0.9200 | 1.0078 | True | 650.9 |

Selected: **D4** (highest eligible dev accuracy 0.9600 tied with D3; tie broken by lower dev SFT ratio 1.0078 < 1.0098). D1/D2 failed wrong_story ≥0.70 and dev accuracy <0.95; all four kept dev SFT ratio ≤1.03.

## D4 selected held-out (single read)

- held-out pairwise accuracy **0.9665** (eval-only re-check 0.96675 with 1 tie; 0.00025 tie-batching difference, both below bar); families shuffle_sentences 0.9970, swap_last_two 0.9260, truncated 1.0000, wrong_story 0.9100
- best baseline 0.9235; required ≥ 0.9735 → **False** (gap 0.0070); all families ≥0.60 True
- retention: pair loss 0.954929 (≤0.994615, pass), val bpb 0.402107 (≤0.405990, pass), checklist 11/12 (**fail**), length 1.072×/0.977× (pass)
- **RM bar met: False** (accuracy misses baseline+0.05 by 0.0070; retention misses checklist by one item)

## PPO

**Not run.** Gate requires the selected RM bar with DPO D3 and GRPO CG2 (both met); RM D4 fails, so the gate stays closed. `configs/recipeD-ppo.yaml` unused; no PPO report.

## Reading

- Unfreezing all 8 blocks with λ=0.25/0.5 SFT anchor restored dev accuracy to 0.96 (vs frozen H2 0.9225) and held-out accuracy from 0.9080 to 0.9665, while pair loss (0.954929) and val bpb (0.402107) stayed inside retention limits. That is a large move in the right direction from the backbone-unfreeze route.
- The bar is still missed narrowly on two separate axes: held-out accuracy is 0.0070 below 0.9735 (swap 0.926 and wrong_story 0.91 carry the gap), and checklist is 11/12 instead of 12/12. Per §15.17 no post-hoc retuning was done; the arm is recorded **not met** and PPO remains gated off.
