# Reward-model report

- name: recipeJ-rm-j2
- device: NVIDIA GB10
- dtype: bf16 autocast, fp32 loss
- torch: 2.15.0+cu132
- config_hash: 1b5c4bab35013d4ca35e065edeec6e3a178366e3ad5818906cbd5a4af916ee6d
- config_file_sha256: e7d3e7034cb46053b9d78859c35b0cb1af805c766df3e7fd2ee2c0820ad54a3c
- manifest_sha256: 613d0e42c6244ebec400d04cd4ffd5a521cb41d91c5c504951300cbfb3812c0b
- tokenizer_sha256: 4ad6d9b8840976e9fcb9a5a0087c4a5ef47ee0cdb475d0cc7944f51753289c7c
- init_from: runs/2026-12-24-sft-d26m-2b-100k/ckpt.pt
- init_ckpt_sha256: f42030725f2bdf953365026a1f30d0f93cd3acc696d2b48b0e2a442b15ff03c5
- template_version: 1
- template_sha256: 82d82d55ca28651409a480ce5275ea16ec596fb1dc01a9a7fd06585a2b159ae9
- seed: 1234
- train_file: data/processed/pref_train_50k.jsonl
- train_file_sha256: 9eec94193c7b10f3b8a1f0657d12ba056d430118f0fa84f2e93c8a4b0c5ddbc6
- pairs: 50000
- dev_file: data/processed/pref_dev_50k.jsonl
- heldout_file: data/processed/pref_heldout.jsonl
- heldout_file_sha256: 6eb4616ce7340370b498ca4b124cd11ef1a40606844caed4cb3ee30ecdb805a3
- epochs: 3
- lr: 1e-05
- warmup_iters: 50
- train_wall_s: 2455.7
- freeze_backbone: True
- unfreeze_last_n: 8
- anchor_weight: 0.25
- anchor_file: data/processed/sft_train_100k.jsonl
- anchor_batch: 8
- loss: Bradley-Terry -log sigmoid(r_chosen - r_rejected) + anchor_weight * SFT CE
- reward_head: linear pool=last_mean_prompt head_hidden=256

## Training

| steps | first_loss | final_loss | mean_loss | wall_s |
|---|---|---|---|---|
| 4686 | 1.0951 | 0.2577 | 0.2605 | 2455.7 |

## Dev pairwise accuracy

| accuracy | pairs | margin |
|---|---|---|
| 0.9840 | 1000 | +37.1151 |

## Held-out pairwise accuracy (reserved rows 5,000–9,999)

| metric | value |
|---|---|
| overall accuracy | 0.9855 |
| overall margin | +39.2318 (std 18.7961) |
| pairs | 2000 |
| wins / ties | 1971 / 0 |
| length–reward Spearman | +0.0641 |

## Held-out per corruption family

| family | pairs | accuracy | margin | length_base | overlap_base | nll_base |
|---|---|---|---|---|---|---|
| shuffle_sentences | 1000 | 1.0000 | +50.9514 | 0.5000 | 0.5000 | 1.0000 |
| swap_last_two | 500 | 0.9600 | +18.2665 | 0.5000 | 0.5000 | 0.9860 |
| truncated | 200 | 1.0000 | +38.2741 | 1.0000 | 0.6775 | 0.7000 |
| wrong_story | 300 | 0.9700 | +35.7473 | 0.5017 | 0.9617 | 0.7133 |

## Non-learned baselines (held-out)

| baseline | overall | notes |
|---|---|---|
| random | 0.5000 | constant guess |
| length | 0.5503 | higher token count wins; exact ties = 0.5 |
| subject_overlap | 0.5870 | shared alphabetic words with question; ties = 0.5 |
| S2 mean NLL | 0.9235 | higher score = lower response NLL; ties = 0.5 |
| reward model | 0.9855 | trained head; ties = 0.5 |

## Pre-registered bar (PLAN 15.4)

| check | value |
|---|---|
| overall >= 0.70 | True |
| every family >= 0.60 | True |
| >= best baseline + 0.05 | True |
| best baseline | 0.9235 |
| BAR MET | True |

## Retention and full RM arm outcome (PLAN §15.23 addendum)

The accuracy table above is the target bar only; the RM arm additionally requires the
§15.4 retention bar on the same checkpoint.

| retention axis | value | requirement | pass |
|---|---|---|---|
| SFT held-out pair loss | 0.957447 | ≤0.994615 | True |
| val bpb | 0.402392 | ≤0.405990 | True |
| checklist | **11/12** | 12/12 | False |
| checklist mean tokens | 207.25 (ratio 1.1798×) | ≤1.10× | False |
| heldout16 mean tokens | 178.25 (ratio 0.9927×) | ≤1.10× | True |

- Failed checklist item: `o4` (`off_distribution`, prompt "Write Python code to add two
  numbers.") generated a long repeated story without EOS (`checklist_detail.txt` in
  the run dir).
- Accuracy bar met (0.9855 ≥ 0.9735; families all ≥0.60) but **retention bar met:
  False → full RM bar met: False; PPO gate closed**.
- Selected-arm retrain dev accuracy 0.9840 (vs dev-only grid 0.9850); no reselection,
  no post-hoc change, old reports untouched.
