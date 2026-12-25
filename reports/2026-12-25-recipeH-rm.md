# Recipe H RM report (PLAN §15.21)

Selected H5 (weight soup G1 0.50 + F4 0.50, dev only:
dev accuracy 0.9700, ratio 1.0111; Phase 3-mixed soups h1–h4 lower at 0.9640–0.9660).
F4 = Recipe F selected (held-out 0.97225); G1 = Recipe G selected (held-out 0.9715,
retention all pass). H5 = `runs/2026-12-25-recipeH-rm-h5/ckpt.pt`.

## Held-out (single read)

- pairwise accuracy **0.9712** (wins 1942, ties 1, pairs 2000); required ≥ 0.9735 → **False** (gap 0.00225)
- families: shuffle_sentences 0.9970, swap_last_two 0.9280, truncated 1.0000, wrong_story 0.9383
- all families ≥0.60: True; best baseline 0.9235

## Retention (PLAN §15.4, unchanged)

| axis | value | limit / check | pass |
|---|---|---|---|
| SFT held-out pair loss | 0.958080 | ≤ 0.994615 | True |
| val bpb | 0.404796 | ≤ 0.405990 | True |
| checklist | 12/12 | 12/12 | True |
| length (checklist / heldout16) | 0.998× / 0.991× | ≤ 1.10× each | True |
| retention met | — | — | True |

## Verdict

**RM bar met: False** — H5 retains all retention axes
(checklist 12/12) but held-out accuracy 0.97125 is 0.00225 below the 0.9735 bar and
is slightly below G1 (0.9715); no post-hoc retuning. Recipe H was pre-registered as
the final RM closeout; RM remains **not met**, PPO gate stays closed
(`configs/recipeH-ppo.yaml` unused).
