# Recipe I stronger reward structure — dev grid (PLAN §15.22)

Pre-registered PLAN `1aafe68` (v1.29); TinyLLM implementation `072c98c`.
All candidates: S2 init, full 8-block unfreeze + SFT anchor λ0.25 batch 8, pref_train
3 epochs / 1,875 steps, batch 32, seed 1234; strict dev gate **acc ≥ 0.971**, each
family ≥0.70, dev SFT ratio ≤1.03. Held-out pairs were never loaded.

| candidate | head / pool | dev acc | shuffle / swap / trunc / wrong_story | dev SFT ratio | target gate | eligible | wall s |
|---|---|---|---|---|---|---|---|
| I1 | mlp / last_mean_prompt | 0.9705 | 1.0000 / 0.9140 / 1.0000 / 0.9467 | 1.0075 | False | False | 984.0 |
| I2 | linear / last_mean_prompt | 0.9700 | 1.0000 / 0.9080 / 1.0000 / 0.9533 | 1.0089 | False | False | 985.9 |
| I3 | multi / last_mean | 0.9660 | 1.0000 / 0.9000 / 1.0000 / 0.9400 | 1.0075 | False | False | 977.7 |
| I5 | linear / last | 0.9610 | 0.9980 / 0.8920 / 0.9900 / 0.9333 | 1.0111 | False | False | 975.1 |

## Outcome

**No candidate is eligible**: best I1 is dev **0.9705** (0.0005 below the
pre-registered 0.971 dev gate; I2 0.9700, I3 0.9660, I5 0.9610). Per §15.22 the
campaign is recorded **RM negative and held-out is NOT read**; `selection.json`
records `"selected": null`. No post-hoc threshold change, no selected checkpoint, no
PPO (`configs/recipeI-ppo.yaml` unused; DPO D3 / GRPO CG2 remain met).

## Reading

- I1/I2 (three-view last+mean+prompt features) moved dev accuracy slightly above
  G1's 0.9685/0.9700: I1 0.9705 (swap .914, wrong .9467), I2 0.9700 (swap .908,
  wrong .9533). Promising directionally (wrong_story 0.9533 is the best seen), but
  still short of the strict dev gate and therefore did not earn a held-out read.
- I3 (shared-backbone multi-head) 0.9660 and I5 (family-weighted BT) 0.9610 did not
  help; family weighting lowered swap .892 vs G1 .920, so family reweighting is
  rejected as a lever.
- The held-out RM bar remains not met; no new held-out accuracy exists for Recipe I.
