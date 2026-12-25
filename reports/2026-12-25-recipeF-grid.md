# Recipe F RM grid and final outcome (PLAN §15.19)

All candidates: full 8-block unfreeze + linear last head, 3 epochs / 1,875 steps, SFT anchor batch 8, pref_train; dev gate acc ≥0.95, families ≥0.70, dev SFT ratio ≤1.03.

| candidate | lr | λ | dev acc | shuffle / swap / trunc / wrong_story | dev SFT ratio | eligible | wall s |
|---|---|---|---|---|---|---|---|
| F1 | 1.0e-05 | 0.1 | 0.9635 | 1.0000 / 0.9060 / 0.9900 / 0.9200 | 1.0131 | True | 978.7 |
| F2 | 1.0e-05 | 0.15 | 0.9650 | 1.0000 / 0.9080 / 0.9900 / 0.9267 | 1.0110 | True | 972.8 |
| F3 | 1.5e-05 | 0.1 | 0.9655 | 1.0000 / 0.9140 / 0.9900 / 0.9200 | 1.0147 | True | 974.5 |
| F4 | 1.5e-05 | 0.2 | 0.9680 | 1.0000 / 0.9240 / 0.9900 / 0.9200 | 1.0114 | True | 974.5 |

All four eligible; **F4** selected on highest dev accuracy 0.9680.

## F4 selected held-out (single read)

- held-out pairwise accuracy **0.9722** (eval-only re-check 0.97175 with one tie; families shuffle_sentences 0.9970, swap_last_two 0.9290, truncated 1.0000, wrong_story 0.9433)
- best baseline 0.9235; required ≥ 0.9735 → **False** (gap 0.00125); all families ≥0.60 True
- retention: pair loss 0.958391 pass, val bpb 0.405161 pass, checklist **11/12 fail**, length 1.091×/0.978× pass → retention_met False
- **RM bar met: False** (accuracy 0.00125 below 0.9735; retention misses checklist 11/12)

**PPO not run:** gate requires selected RM bar (DPO D3 and GRPO CG2 met); RM F4 fails accuracy and checklist, gate closed; `configs/recipeF-ppo.yaml` unused.
