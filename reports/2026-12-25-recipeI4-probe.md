# Dev-only probe: Recipe I4 G1 RM + frozen S2 mean-NLL combination

- dev file: `data/processed/pref_dev.jsonl` (1000 pairs, sha256 `1aeecc60e022d4c4003e203b9a5ccf6ddb38f56fba0f1b6b0763ae90ecea3c2f`)
- RM checkpoint: `runs/2026-12-25-recipeG-rm-selected/ckpt.pt` (G1 linear last, sha256 `11cf57c248520ffcf503f29af3f97d8560a021c43c30ac584816f2a854c0657c`)
- S2 NLL checkpoint: `runs/2026-12-24-sft-d26m-2b-100k/ckpt.pt` (frozen S2, sha256 `f42030725f2bdf953365026a1f30d0f93cd3acc696d2b48b0e2a442b15ff03c5`)
- held-out read: **no** (dev only); this is a diagnostic, not a new pre-registered arm
- bar reference: held-out RM bar needs ≥ best baseline 0.9235 + 0.05 = **0.9735**

| score | dev accuracy | families |
|---|---|---|
| G1 RM | 0.9675 | shuffle_sentences 0.9990, swap_last_two 0.9160, truncated 1.0000, wrong_story 0.9267 |
| S2 mean NLL | 0.9190 | shuffle_sentences 1.0000, swap_last_two 0.9720, truncated 0.7500, wrong_story 0.6733 |
| G1 + w·NLL (5-fold CV) | **0.9620** | shuffle_sentences 1.0000, swap_last_two 0.9240, truncated 1.0000, wrong_story 0.8733 |
| G1 + w·NLL (full-dev fit, optimistic) | 0.9700 | shuffle_sentences 1.0000, swap_last_two 0.9280, truncated 1.0000, wrong_story 0.9200 |

CV fold weights: [0.8, 0.2, 2.3, 0.8, 0.1]; full-dev best w = 0.8 (margins standardized by their dev std).

## Reading

- G1 dev (from the selected full checkpoint) is 0.9675; S2 mean NLL dev is 0.9190
  (swap .9720, weak on truncated .7500 and wrong_story .6733).
- The 5-fold CV combination is **0.9620**, *below* G1 alone (0.9675); the full-dev
  optimistic fit reaches only 0.9700. NLL fixes a little swap (.916 → .924 CV) but
  hurts wrong_story (.9267 → .8733 CV), and fold weights are unstable
  (0.1–2.3).
- I4 is closed: a score-level G1 + S2 mean-NLL combination does not approach the
  strict 0.971 dev gate or the 0.9735 held-out bar; no pre-registration and no
  held-out read follow from this probe.

