# Reward-model report

- name: reward-d26m-pref
- device: NVIDIA GB10
- dtype: bf16 autocast, fp32 loss
- torch: 2.15.0+cu132
- config_hash: 6d8bcc1938a15ba82d4ddda6e9baae39ecea4a1e6377ef521954818dbfc107a7
- config_file_sha256: eab31f5d7966246d90a5148c3977b40b12a8c34562bce7deb20afd77a9f9b179
- manifest_sha256: bbacce588fc02aa2a84f7cfe0335a6b20537535e0a292cddcbb57eb37992091a
- tokenizer_sha256: 4ad6d9b8840976e9fcb9a5a0087c4a5ef47ee0cdb475d0cc7944f51753289c7c
- init_from: runs/2026-12-24-sft-d26m-2b-100k/ckpt.pt
- init_ckpt_sha256: f42030725f2bdf953365026a1f30d0f93cd3acc696d2b48b0e2a442b15ff03c5
- template_version: 1
- template_sha256: 82d82d55ca28651409a480ce5275ea16ec596fb1dc01a9a7fd06585a2b159ae9
- seed: 1234
- train_file: data/processed/pref_train.jsonl
- train_file_sha256: 08eaeb5cd6ba16a587adb7a88f575029dbe040c1dc94294c7aa0e07b6ce7a856
- pairs: 20000
- dev_file: data/processed/pref_dev.jsonl
- heldout_file: data/processed/pref_heldout.jsonl
- heldout_file_sha256: 6eb4616ce7340370b498ca4b124cd11ef1a40606844caed4cb3ee30ecdb805a3
- epochs: 2
- lr: 5e-05
- warmup_iters: 50
- train_wall_s: 598.7
- loss: Bradley-Terry -log sigmoid(r_chosen - r_rejected)
- reward_head: final hidden state at response EOS -> Linear(d_model,1,bias=False)

## Training

| steps | first_loss | final_loss | mean_loss | wall_s |
|---|---|---|---|---|
| 1250 | 0.8903 | 0.0005 | 0.0690 | 598.7 |

## Dev pairwise accuracy

| accuracy | pairs | margin |
|---|---|---|
| 0.9725 | 1000 | +25.6113 |

## Held-out pairwise accuracy (reserved rows 5,000–9,999)

| metric | value |
|---|---|
| overall accuracy | 0.9845 |
| overall margin | +25.3984 (std 10.6812) |
| pairs | 2000 |
| wins / ties | 1969 / 0 |
| length–reward Spearman | +0.0459 |

## Held-out per corruption family

| family | pairs | accuracy | margin | length_base | overlap_base | nll_base |
|---|---|---|---|---|---|---|
| shuffle_sentences | 1000 | 1.0000 | +31.3108 | 0.5000 | 0.5000 | 1.0000 |
| swap_last_two | 500 | 0.9500 | +12.7994 | 0.5000 | 0.5000 | 0.9860 |
| truncated | 200 | 1.0000 | +26.5773 | 1.0000 | 0.6775 | 0.7000 |
| wrong_story | 300 | 0.9800 | +25.9025 | 0.5017 | 0.9617 | 0.7133 |

## Non-learned baselines (held-out)

| baseline | overall | notes |
|---|---|---|
| random | 0.5000 | constant guess |
| length | 0.5503 | higher token count wins; exact ties = 0.5 |
| subject_overlap | 0.5870 | shared alphabetic words with question; ties = 0.5 |
| S2 mean NLL | 0.9235 | higher score = lower response NLL; ties = 0.5 |
| reward model | 0.9845 | trained head; ties = 0.5 |

## Pre-registered bar (PLAN 15.4)

| check | value |
|---|---|
| overall >= 0.70 | True |
| every family >= 0.60 | True |
| >= best baseline + 0.05 | True |
| best baseline | 0.9235 |
| BAR MET | True |

## Retention (S2 ruler; evaluated on the RM backbone as a generator)

The reward model's Llama backbone was fully fine-tuned for the BT objective; this is
the retention reading for PLAN 15.4 axis 2–4 (the RM acceptance bar itself is pairwise
accuracy only, and that bar is met). The backbone no longer generates the SFT turn:
its checklist format collapses and its held-out losses rise.

| metric | value |
|---|---|
| SFT held-out pair loss | 1.3350 (S2 0.947252; limit <= 0.994615) |
| story val bpb | 0.587743 (S2 0.397011; limit <= 0.405990) |
| Δ_forget vs D-26M 2B base | +0.201753 |
| checklist | 4/12 (S2 12/12) |
| mean output tokens (12 checklist) | 417.42 (2.376x S2) |
| mean output tokens (16 held-out prompts) | 182.06 (1.014x S2) |
| retention axes met | False (SFT loss: False, val bpb: False, checklist: False, length: False) |

Reading: the RM is an accurate pairwise scorer (0.9845 held-out accuracy, all four
families >= 0.60), but full-parameter BT training is not free for the backbone —
its generative SFT contract is lost (checklist 4/12, held-out pair loss 1.3350,
val bpb 0.587743, checklist outputs become much longer). The reward head should be
treated as a scorer, not as a new generative policy; this is the P3.1 finding for
the ch37 failure-mode probes.
