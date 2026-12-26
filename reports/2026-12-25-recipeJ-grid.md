# Recipe J RM expanded-data grid and outcome (PLAN §15.23)

Data expansion: `data/processed/pref_train_50k.jsonl` 50,000 pairs (shuffle 20,000 /
swap_last_two 15,000 / wrong_story 10,000 / truncated 5,000 — hard families 50%),
dev `pref_dev_50k.jsonl` 1,000 pairs, **held-out unchanged** (2,000 pairs, reserved
rows 5,000–9,999). Old `pref_*` files and manifest `pref` block untouched; see
`reports/2026-12-25-pref-50k-data.md`.

Both candidates: S2 init, full 8-block unfreeze, SFT anchor λ0.25 batch 8, 3 epochs /
4,686 steps, batch 32, seed 1234, cuda:0. Dev gate pre-registered: acc ≥0.970,
each family ≥0.70, dev SFT ratio ≤1.03.

| candidate | head / pool | lr | dev acc | shuffle / swap / trunc / wrong_story | dev SFT ratio | eligible |
|---|---|---|---|---|---|---|
| J1 | linear / last | 1.5e-5 | 0.9830 | 1.0000 / 0.9667 / 1.0000 / 0.9650 | 1.0127 | True |
| J2 | linear / last_mean_prompt | 1e-5 (head_lr 5e-4) | **0.9850** | 1.0000 / 0.9600 / 1.0000 / 0.9850 | 1.0096 | True |

J2 selected (highest dev accuracy). Selected arm retrained the identical J2 config and
evaluated held-out once under the unchanged §15.4 bar; retention was evaluated on the
same checkpoint.

## J2 selected held-out and retention

- held-out pairwise accuracy **0.9855** (1971/2000; families shuffle 1.0000, swap
  0.9600, truncated 1.0000, wrong_story 0.9700); accuracy bar **met**
  (≥0.70, every family ≥0.60, ≥0.9235 + 0.05 = 0.9735).
- retention: SFT held-out pair loss **0.957447** ≤0.994615 pass; val bpb **0.402392**
  ≤0.405990 pass; **checklist 11/12 fail** (o4 off-distribution Python prompt collapses
  into repeated story and no EOS); checklist length ratio **1.1798× > 1.10× fail**
  (mean 207.25 vs 175.6667), heldout16 0.9927× pass → retention bar **false**.
- **RM bar met: False** (retention only; accuracy passed with margin +0.0120 over bar).

**PPO not run:** gate requires the selected RM's full bar (accuracy + retention);
retention checklist and length guard failed → closed gate; `configs/recipeJ-ppo.yaml`
unused. No post-hoc tuning and no threshold move; held-out and old reports untouched.

## Notes

- Selected-arm retrain dev accuracy was 0.9840 (swap 0.9567, wrong 0.9850), one dev
  pair below the dev-only grid run (0.9850) — same configuration, no reselection.
- The expansion removed the accuracy bottleneck (0.9715–0.97225 → 0.9855) but pushed
  the backbone toward longer, repetitive generations: checklist mean tokens 207.25
  (+18%) and the off-distribution prompt failed; this is the new limiting axis.
- Reports: this grid/outcome, `reports/2026-12-25-recipeJ-rm.md` (trainer report with
  held-out tables), `reports/2026-12-25-pref-50k-data.md` (data manifest).
