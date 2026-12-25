# Recipe E RM grid and final outcome (PLAN §15.18)

All candidates: full 8-block unfreeze + linear last head, lr 1e-5, SFT anchor batch 8, pref_train; dev gate acc ≥0.95, families ≥0.70, dev SFT ratio ≤1.03.

| candidate | λ | epochs | steps | dev acc | shuffle / swap / trunc / wrong_story | dev SFT ratio | eligible | wall s |
|---|---|---|---|---|---|---|---|---|
| E1 | 0.25 | 3 | 1875 | 0.9670 | 1.0000 / 0.9160 / 0.9900 / 0.9267 | 1.0090 | True | 977.8 |
| E2 | 0.5 | 3 | 1875 | 0.9665 | 1.0000 / 0.9060 / 0.9900 / 0.9400 | 1.0076 | True | 975.3 |
| E3 | 0.25 | 4 | 2500 | 0.9670 | 0.9980 / 0.9160 / 0.9900 / 0.9333 | 1.0081 | True | 1299.0 |
| E4 | 0.75 | 3 | 1875 | 0.9660 | 1.0000 / 0.9080 / 0.9900 / 0.9333 | 1.0072 | True | 974.3 |

All four eligible; E1/E3 tie on highest dev accuracy 0.9670, tie broken by lower dev SFT ratio → **E3** selected (0.9670, ratio 1.0081).

## E3 selected held-out (single read)

- held-out pairwise accuracy **0.9685** (eval-only re-check 0.96800 with tie; families shuffle_sentences 0.9970, swap_last_two 0.9280, truncated 1.0000, wrong_story 0.9200)
- best baseline 0.9235; required ≥ 0.9735 → **False** (gap 0.0050); all families ≥0.60 True
- retention: pair loss 0.955602 pass, val bpb 0.402468 pass, checklist 12/12 pass, length 0.994×/0.977× pass → retention_met True
- **RM bar met: False** (accuracy misses baseline+0.05 by 0.0050; retention conjunction passes)

**PPO not run:** gate requires selected RM bar (DPO D3 and GRPO CG2 met); RM E3 fails accuracy, gate closed; `configs/recipeE-ppo.yaml` unused.
