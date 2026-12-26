# Recipe I RM report (PLAN §15.22)

**No held-out read.** The pre-registered dev gate required accuracy ≥0.971; the
best candidate I1 reached 0.9705 (I2 0.9700, I3 0.9660, I5 0.9610), so per §15.22
no arm was selected and held-out was not loaded.

- dev-grid details: `reports/2026-12-25-recipeI-grid.md`
- selected: null (`runs/2026-12-25-recipeI-selection.json`)
- RM bar: **not met** (campaign negative at dev gate; prior held-out result remains
  F4 0.97225, gap 0.00125)
- PPO: not run; gate closed (`configs/recipeI-ppo.yaml` unused)
