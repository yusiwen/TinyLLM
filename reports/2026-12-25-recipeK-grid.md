# Recipe K RM retention-repair grid and outcome (PLAN §15.24)

Data: `pref_train_50k.jsonl` (50,000; shuffle 20k / swap 15k / wrong_story 10k / truncated 5k), dev `pref_dev_50k.jsonl` (1,000), held-out `pref_heldout.jsonl` (2,000, untouched).
All candidates: J2 architecture (last_mean_prompt linear head, head_lr 5e-4, backbone lr 1e-5, batch 32, seed 1234, full 8-block unfreeze, SFT anchor λ as listed, 50k data), dev-only with checkpoint saved. Each candidate ran a checklist-only dev probe (12 checklist prompts; **held-out pref never read**).

Pre-registered dev eligibility: dev acc ≥0.975, every family ≥0.70, dev SFT ratio ≤1.03, checklist 12/12, checklist mean tokens ≤1.10× S2 baseline (≤193.2334).

| candidate | epochs / steps | anchor λ | dev acc | shuffle / swap / trunc / wrong_story | dev SFT ratio | checklist | checklist tokens (ratio) | eligible |
|---|---:|---:|---:|---|---:|---|---|---|
| K1 | 3124 / 3124 | 0.25 | 0.9815 | 1.0000 / 0.9450 / 1.0000 / 0.9900 | 1.01100 | 11/12 (o4 failed) | 193.83 (1.1034×) | False |
| K2 | 3124 / 3124 | 0.40 | 0.9815 | 1.0000 / 0.9467 / 1.0000 / 0.9875 | 1.00974 | 12/12 (none failed) | 172.83 (0.9839×) | True |
| K3 | 4686 / 4686 | 0.40 | 0.9830 | 1.0000 / 0.9533 / 1.0000 / 0.9850 | 1.00903 | 11/12 (o4 failed) | 213.00 (1.2125×) | False |
| K4 | 4686 / 4686 | 0.55 | 0.9830 | 1.0000 / 0.9533 / 1.0000 / 0.9850 | 1.00881 | 12/12 (none failed) | 183.00 (1.0417×) | True |

K4 selected (highest dev accuracy among eligible: K4 0.9830; K2 0.9815; K1 and K3 ineligible by checklist). K1: checklist 11/12 (`o4`) and 1.1034× length; K3: checklist 11/12 (`o4`) and 1.2125×.

## Selected K4 held-out and retention (single eval-only pass on the selected checkpoint, no retrain)

- checkpoint: `runs/2026-12-25-recipeK-rm-selected/ckpt.pt` (SHA-256 `83f33a6ee46d6dcae03a725480b015de84d2b63d3cd4a860a16f6a48ea04d280`)
- held-out **0.9840** (1967 wins / 2 ties / 2000 pairs; families shuffle 1.0000, swap_last_two 0.9600, truncated 1.0000, wrong_story 0.9600)
- accuracy bar **met**: ≥0.70, every family ≥0.60, ≥0.9235 + 0.05 = 0.9735 (margin +0.0105)
- retention: SFT held-out loss **0.956691** ≤0.994615; val bpb **0.402258** ≤0.405990; checklist **12/12**; checklist mean tokens **183.0 = 1.0417×** ≤1.10×; heldout16 mean tokens **174.5 = 0.9718×** → **retention bar met**
- **RM bar met: True** (first full pass after D/E/F/G/H/I/J).

## PPO gate

RM bar met and DPO D3 / GRPO CG2 already met → PPO gate opened; `configs/recipeK-ppo.yaml` is running under the unchanged §15.8 recipe/hard-stop; report `reports/2026-12-25-recipeK-ppo.md`.

## Notes

- Dev-side checklist gate was pre-registered in §15.24; checklist prompts are not the reserved held-out pref rows.
- No threshold changes, no post-hoc tuning; old reports untouched.
- Reports: this grid/outcome and `reports/2026-12-25-recipeK-rm.md`.
