# Per-position loss bins on gpt4-clean

- Date: 2026-06-06
- Device: NVIDIA GB10 (DGX Spark, sm_121), bf16 autocast; Torch: 2.10.0+cu130 (CUDA 13.0)
- Val split: `karpathy/tinystories-gpt4-clean` rows 10,000–19,999, **8,034,331 bytes**
- Protocol: non-overlapping 512-token document windows; targets padded with `ignore_index=-1`;
  loss in fp32; bins index the predicted token position `j = 1..512` inside each window.

| model | tokenizer | bin 1–64 loss / targets | bin 65–256 loss / targets | bin 257–512 loss / targets | all targets | val loss | val bpb |
|---|---|---|---|---|---|---|---|
| A-260K | tok512 | 1.417893 / 673,772 | 1.588661 / 1,742,103 | 1.757544 / 435,570 | 2,851,445 | 1.574107 | 0.808979 |
| C-11M | tok2048 | 1.077903 / 653,279 | 1.122389 / 1,344,477 | 1.166630 / 176,451 | 2,174,207 | 1.112613 | 0.436430 |

Both models show the same shape: earliest positions are easiest, losses rise toward the end of the
512-token window. Data from the real runs in `reports/2026-04-18-a260k-gpt4clean.md` and
`reports/2026-04-25-c11m.md`; `evaluate_tokens()` now returns `ppl` directly with the bins.
