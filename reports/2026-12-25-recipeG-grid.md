# Recipe G RM soups + stronger-anchor grid and final outcome (PLAN §15.20)

Soups evaluated dev only (no held-out): E3/F4/D4 weight averages; trainings full 8-block unfreeze + linear head, SFT anchor batch 8, lr 1.5e-5.

| candidate | kind | mix / λ | dev acc | shuffle / swap / trunc / wrong_story | dev SFT ratio | eligible |
|---|---|---|---|---|---|---|
| S1 | soup | — | 0.9650 | 1.0000 / 0.9040 / 0.9900 / 0.9333 | 1.0091 | True |
| S2 | soup | — | 0.9645 | 1.0000 / 0.9060 / 0.9900 / 0.9267 | 1.0101 | True |
| S3 | soup | — | 0.9655 | 0.9980 / 0.9120 / 0.9900 / 0.9300 | 1.0085 | True |
| S4 | soup | — | 0.9645 | 1.0000 / 0.9060 / 1.0000 / 0.9200 | 1.0080 | True |
| G1 | retrain | 0.25 | 0.9685 | 1.0000 / 0.9200 / 0.9950 / 0.9267 | 1.0108 | True |
| G2 | retrain | 0.25 | 0.9620 | 0.9980 / 0.8960 / 0.9900 / 0.9333 | 1.0097 | True |
| G3 | retrain | 0.3 | 0.9650 | 0.9980 / 0.9080 / 1.0000 / 0.9267 | 1.0105 | True |

G1 selected (highest dev 0.9685; soups max 0.9655; G2 0.9620; G3 0.9650).

## G1 selected held-out (single read)

- held-out pairwise accuracy **0.9715** (families shuffle_sentences 0.9970, swap_last_two 0.9280, truncated 1.0000, wrong_story 0.9400)
- required ≥ 0.9735 → **False** (gap 0.0020); all families ≥0.60 True
- retention: pair loss 0.957832, bpb 0.404476, checklist 12/12, length 1.045×/0.995× → **all pass**, retention_met true
- **RM bar met: False** (accuracy only; checklist fixed)

**PPO not run:** gate requires selected RM bar; RM G1 still 0.0020 short on accuracy → closed gate; `configs/recipeG-ppo.yaml` unused.
