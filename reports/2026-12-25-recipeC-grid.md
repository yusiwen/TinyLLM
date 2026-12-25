# Recipe C dev-grid selection and final outcomes (PLAN §15.16)

Dev baseline: S2 `sft_dev_100k` pair loss **0.912017**; GRPO dev S2 greedy subject 0.73 / two_subjects 0.32 / target_word 0.26 / three_sentences 0.00. GRPO dev retention eligibility was pre-declared stricter at ratio ≤ **1.03** (vs 1.05 in Recipe B); RM dev eligibility unchanged (≥0.70 overall, every family ≥0.60). Candidates were selected on dev only; each selected arm read the reserved held-out ruler once. DPO is the unchanged Recipe B D3 result.

## RM — frozen backbone, richer frozen-feature heads

| candidate | head | pool | lr | dev acc | shuffle / swap / trunc / wrong_story | eligible | wall s |
|---|---|---|---|---|---|---|---|
| H1 | mlp | mean | 0.001 | 0.9140 | 1.0000 / 0.8480 / 0.9700 / 0.7000 | True | 197.7 |
| H2 | mlp | last_mean | 0.001 | 0.9225 | 0.9990 / 0.8680 / 0.9900 / 0.7133 | True | 197.4 |
| H3 | mlp | last_mean | 0.0003 | 0.9210 | 1.0000 / 0.8680 / 0.9900 / 0.7000 | True | 197.6 |

Selected: **H2** (`pool=last_mean`, `head_type=mlp`, `head_hidden=256`, lr 1e-3; 262,657 trainable params, backbone frozen).

### RM selected held-out (single read)

- held-out pairwise accuracy **0.9080**; families shuffle_sentences 0.9980, swap_last_two 0.8540, truncated 0.9900, wrong_story 0.6433
- best baseline 0.9235; required ≥ baseline + 0.05 = 0.9735 → **False**; overall≥0.70 True, every family≥0.60 True
- retention: pair loss 0.947252 (≤0.994615), val bpb 0.397011 (≤0.405990), checklist 12/12, length 1.000×/1.000×; retention met True
- **RM bar met: False** (accuracy conjunction fails the ≥ baseline+0.05 axis; the frozen rich head did pass the family floor including wrong_story 0.6433)

## GRPO — stricter dev retention gate (ratio ≤ 1.03)

| candidate | lr | kl | anchor λ | steps | dev greedy subject / two / target | mean active | dev ratio | eligible | wall s |
|---|---|---|---|---|---|---|---|---|---|
| CG1 | 2.5e-05 | 0.1 | 0.05 | 300 | 1.00 / 0.97 / 0.83 | 0.9333 | 1.0324 | False | 1083.5 |
| CG2 | 1.5e-05 | 0.1 | 0.03 | 300 | 0.98 / 0.96 / 0.86 | 0.9333 | 1.0268 | True | 1085.2 |
| CG3 | 1e-05 | 0.1 | 0.02 | 300 | 0.98 / 0.96 / 0.79 | 0.9100 | 1.0208 | True | 1097.7 |
| CG4 | 2.5e-05 | 0.1 | 0.03 | 250 | 1.00 / 0.97 / 0.76 | 0.9100 | 1.0339 | False | 912.0 |

Note: CG3 first exited 1 before training because its config wrote `1e-05` (PyYAML parsed it as a string); fixed to `1.0e-05`, a float-lr test was added, and CG3 was rerun. No threshold or protocol changed. Selected: **CG2** (highest mean active pass among eligible; CG1/CG4 missed the 1.03 dev ratio gate by 0.0024/0.0039; CG3 eligible at 0.91 mean / ratio 1.0208).

### GRPO selected held-out (single read)

- held-out greedy: subject **0.9900** (+0.3050), two_subjects **0.9550** (+0.6500), target_word **0.7600** (+0.5550), three_sentences 0.0000 (dead)
- held-out sampled: subject 0.9794, two_subjects 0.9137, target_word 0.6731, three_sentences 0.0000
- retention: SFT pair loss **0.970654** (≤0.994615), val bpb **0.405310** (≤0.405990, margin +0.000680), checklist 12/12, length 0.695×/0.752×
- families_up_ge_0.10 = 3; none_below_minus_0.05 = True; retention_met = True; **GRPO bar met = True**
- mean reward 0.6011, flat-group fraction 0.677, gradient steps 283/300, train wall 1090.1s, anchor λ 0.03 batch 8

## PPO

**Not run.** The §15.16 gate requires the selected RM bar **and** the selected GRPO bar (DPO D3 remains met). RM H2 fails the baseline-margin axis (0.9080 < 0.9735), while GRPO CG2 meets its conjunction. The gate stays closed; `configs/recipeC-ppo.yaml` is unused and no PPO report exists.

## Reading

- The pre-declared stricter GRPO dev gate (≤1.03) plus lower lr/stronger anchor (CG2: lr 1.5e-5, kl 0.1, λ 0.03, 300 steps) closed the Recipe B val-bpb gap: held-out val bpb 0.405310 ≤ 0.405990 (margin 0.000680), pair loss 0.970654 ≤ 0.994615, checklist 12/12, length 0.695×/0.752×; all three active families improve ≥ +0.30. The margin on val bpb is small and should be read as such.
- The frozen rich feature head fixes wrong_story separability (0.6433 held-out; dev 0.7133) and keeps retention exactly at S2, but held-out overall 0.9080 does not beat the S2 mean-NLL baseline (0.9235) by the required +0.05. RM remains negative; PPO remains gated off.
- DPO D3 (Recipe B) remains the only fully met arm alongside GRPO CG2; Recipe C adds no DPO run and changes no §15.4 threshold or old report.
