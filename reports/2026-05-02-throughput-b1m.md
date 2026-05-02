# Throughput bench for B-1.4M on DGX Spark (GB10)

- Date: 2026-05-02
- Device: NVIDIA GB10 (DGX Spark, sm_121, 128 GB unified), single GPU `cuda:0`
- Dtype: bf16 autocast, fp32 loss; SDPA `mem_efficient` fallback on sm_121
- Torch: 2.10.0+cu130 (CUDA 13.0)
- Config: `configs/b1m.yaml` (1,394,304 tied params; batch 64 x block 512 = 32,768 tokens/iter)
- Command: `python -m tinyllm.train --config configs/b1m.yaml --synthetic --device cuda:0 --out_dir runs/2026-05-02-throughput-b1m --steps 500`
- Config hash (with `--steps 500` override): `9105955ba13a83f0756f07e6597e9b2df35a6a6a0e9a6aa0c0a5ee2193006468`

| metric | measured |
|---|---|
| steps | 500 (synthetic tokens) |
| in-loop elapsed | 48.572 s |
| ms/iter | **97.14** |
| tok/s | **337,311** |
| effective TFLOPs (6ND/t) | **2.8219** |
| peak GPU memory | **2.231 GB** |
| final train loss (synthetic) | 7.627328 |
| extrapolated 30,500 iters (999,424,000 tokens) | 0.823 h (49m 23s) |

Throughput numbers are GB10-only. For comparison, the same eager loop on A-260K measured
~93.7 ms/iter (699.5k tok/s) and C-11M ~280.0 ms/iter (117.0k tok/s) on this card.
