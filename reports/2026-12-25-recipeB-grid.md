# Recipe B dev-grid selection and final outcomes (PLAN §15.15)

S2 dev SFT pair loss **0.912017** on `sft_dev_100k.jsonl` (1000 pairs; sha256 `2fdca169e0838456c327a046b1078aa1fcab0591bbba806f236e67262b4a3ce5`). Dev retention eligibility: dev pair-loss ratio ≤ 1.05. Candidate selection was on dev only; each selected arm read the reserved held-out ruler once. Full held-out bars are the §15.4 thresholds unchanged.

## P3.1 RM — frozen backbone, head only

| candidate | lr | dev acc | shuffle | swap | truncated | wrong_story | eligible | wall s |
|---|---|---|---|---|---|---|---|---|
| R1 | 0.001 | 0.8675 | 0.9870 | 0.7960 | 0.9800 | 0.5133 | False | 196.6 |
| R2 | 0.0001 | 0.8495 | 0.9760 | 0.7360 | 0.9800 | 0.5300 | False | 197.5 |

Both candidates miss the dev family floor on `wrong_story` (0.5133 / 0.5300 < 0.60); per §15.15 the RM arm stops negative and the held-out ruler is not read. PPO is gated off.

## P3.2 DPO grid

| candidate | lr | beta | anchor λ | dev implicit acc | dev SFT loss | ratio | eligible | wall s |
|---|---|---|---|---|---|---|---|---|
| D1 | 1e-05 | 0.1 | 0.0 | 0.9780 | 0.976101 | 1.0703 | False | 331.1 |
| D2 | 5e-05 | 0.1 | 0.25 | 0.9790 | 0.963097 | 1.0560 | False | 362.0 |
| D3 | 1e-05 | 0.3 | 0.25 | 0.9830 | 0.930251 | 1.0200 | True | 362.1 |
| D4 | 5e-06 | 0.1 | 0.25 | 0.9730 | 0.940521 | 1.0313 | True | 362.0 |

Selected: **D3** (highest dev implicit accuracy among eligible; tie lower ratio).

### DPO selected held-out (single read)

- held-out implicit reward accuracy **0.9850** (policy-likelihood 0.8690, margin +32.45)
- per family implicit: shuffle 1.0000, swap 0.9740, truncated 0.9550, wrong_story 0.9733
- retention: pair loss **0.968362** (≤0.994615), val bpb **0.405064** (≤0.405990), checklist 12/12, length ratios 1.007×/0.961×
- bar met: **True**; train wall 362.1s + ref precompute 201.5s

## P3.3 GRPO grid

| candidate | lr | kl | anchor λ | dev greedy subject / two / target | mean active | dev SFT ratio | eligible | wall s |
|---|---|---|---|---|---|---|---|---|
| G1 | 5e-05 | 0.2 | 0.05 | 0.98 / 0.95 / 0.75 | 0.8933 | 1.0433 | True | 1109.1 |
| G2 | 2.5e-05 | 0.1 | 0.02 | 1.00 / 0.98 / 0.88 | 0.9533 | 1.0405 | True | 1105.3 |
| G3 | 1e-05 | 0.1 | 0.01 | 0.98 / 0.95 / 0.78 | 0.9033 | 1.0243 | True | 1104.5 |
| G4 | 5e-05 | 0.2 | 0.0 | 0.99 / 1.00 / 0.83 | 0.9400 | 1.0618 | False | 1086.8 |

Selected: **G2** (highest mean dev greedy pass over subject / two_subjects / target_word among eligible). G4 (KL-only control, λ=0) fails retention at 1.0618, identifying the SFT anchor as the necessary retention lever.

### GRPO selected held-out (single read)

- held-out greedy pass: subject 0.9950 (+0.3100), two_subjects 0.9800 (+0.6750), target_word 0.7400 (+0.5350), three_sentences 0.0000 (dead)
- held-out sampled pass: subject 0.9869, two_subjects 0.9500, target_word 0.7081, three_sentences 0.0000
- retention: pair loss **0.983348** (≤0.994615, pass), val bpb **0.409588** (≤0.405990, **fail** by +0.003598), checklist 12/12, length ratios 0.711×/0.831×
- families_up_ge_0.10 = 3; none_below_minus_0.05 = True; retention_met = False; bar met = **False**
- mean reward 0.6149, flat-group fraction 0.698, gradient steps 276/300, train wall 1095.7s

## P3.4 PPO

Not run: the §15.15 gate requires the frozen-backbone RM bar and the selected DPO and GRPO conjunction bars. DPO passes, but RM fails its dev family floor and GRPO fails val bpb, so PPO was skipped (no held-out run, no report).

## Reading

- The DPO retention failure is repaired at fixed thresholds: lowering lr to 1e-5, raising β to 0.3 and adding a λ=0.25 SFT replay anchor brings held-out pair loss from 1.0875 → 0.9684, val bpb from 0.4313 → 0.405064 and keeps held-out implicit accuracy at 0.9850 with checklist 12/12.
- GRPO improves three families strongly and repairs pair loss and checklist/length, but val bpb is 0.409588, 0.003598 over the 0.405990 limit; the pre-registered bar is a conjunction, so the arm is recorded **not met** with no post-hoc tuning.
- Freezing the RM backbone protects generation by construction, but the 512-parameter linear head cannot meet the `wrong_story` dev floor (0.51–0.53); the head-only RM arm is recorded negative and PPO stays gated off. A future RM attempt needs a richer frozen feature/head or an LM-anchored joint objective, under a new pre-registration.
- The diagnostic on dev located the Phase 3 damage: DPO raised loss at every response position and blew up closing-EOS loss (0.438 → 1.799), while GRPO raised mid/late-position loss and actually lowered early-position/EOS loss.
