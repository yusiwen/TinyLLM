# Dev-only probe: frozen H2 reward + S2 mean-NLL combination

- dev file: `data/processed/pref_dev.jsonl` (1000 pairs, sha256 `1aeecc60e022d4c4003e203b9a5ccf6ddb38f56fba0f1b6b0763ae90ecea3c2f`)
- checkpoint: `runs/2026-12-25-recipeC-rm-selected/ckpt.pt` (H2 frozen last+mean MLP, sha256 `aec25a40d83b01aaabdd9955ef1bcb0b3931648320d0666aaba71f5f1878ded3`)
- held-out read: **no** (dev only); this is a diagnostic, not a new pre-registered arm
- bar reference: held-out RM bar needs ≥ best baseline 0.9235 + 0.05 = **0.9735**

| score | dev accuracy | families |
|---|---|---|
| H2 frozen head | 0.9220 | shuffle_sentences 1.0000, swap_last_two 0.8640, truncated 0.9900, wrong_story 0.7133 |
| S2 mean NLL | 0.9190 | shuffle_sentences 1.0000, swap_last_two 0.9720, truncated 0.7500, wrong_story 0.6733 |
| H2 + w·NLL (5-fold CV) | **0.9320** | shuffle_sentences 1.0000, swap_last_two 0.9240, truncated 0.9700, wrong_story 0.6933 |
| H2 + w·NLL (full-dev fit, optimistic) | 0.9430 | shuffle_sentences 1.0000, swap_last_two 0.9560, truncated 0.9700, wrong_story 0.7133 |

CV fold weights: [2.6, 2.0, 1.7, 0.4, 0.5]; full-dev best w = 2.0 (margins standardized by their dev std).

Reading: if the CV combination stays well below 0.9735 (and cannot fix `swap_last_two`/`wrong_story` together), a frozen-only RM is not a credible route and Recipe D must unfreeze part of the backbone with an SFT anchor.
