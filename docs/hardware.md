# Hardware notes — RTX A2000 12GB + RTX 2080 Ti 22GB

Date: 2025-10-18. Active harness: DGX Spark (GB10), torch 2.9.0+cu130, CUDA 13.0.
The host45 A2000 / 2080 Ti notes below are kept as the previous-machine reference.

## Active machine — DGX Spark (GB10), from 2025-10-18

| item | value |
|---|---|
| GPU | NVIDIA GB10 (Blackwell), compute capability sm_121 |
| Memory | 128 GB unified (GPU + CPU shared) |
| Precision | **bf16** autocast, fp32 loss, no GradScaler |
| PyTorch stack | torch 2.9.0+cu130 (CUDA 13.0); pin lives in `pyproject.toml` + `uv.lock` |
| Device | single GPU, `cuda:0`; `nvidia-smi` and torch agree on one device |

Everything from this date runs on Spark. Reports keep device-specific throughput: Spark reports hold
GB10 numbers, the earlier A2000 / 2080 Ti reports keep their original numbers and are never edited.

## Previous machine — host45 (RTX A2000 12GB + RTX 2080 Ti 22GB), 2024-03 → 2025-09

## Cards

| card | arch | compute capability | memory | precision policy |
|---|---|---|---|---|
| NVIDIA RTX A2000 12GB | Ampere | sm_86 | 12 GB | **bf16** autocast, fp32 loss, no scaler |
| NVIDIA GeForce RTX 2080 Ti 22GB | Turing | sm_75 | 22 GB | **fp16 + GradScaler** (no bf16 on sm_75) |

`train.autocast_for_capability(major, minor)` picks `("bfloat16", False)` for `major >= 8` and
`("float16", True)` for `major < 8`; never use bf16 on the 2080 Ti (it is emulated and several times slower).

## Device order pitfall

`nvidia-smi` lists GPU 0 = A2000 and GPU 1 = 2080 Ti, but **torch sees the reverse**:
`cuda:0` = RTX 2080 Ti (sm_75) and `cuda:1` = RTX A2000 (sm_86).

Select a card by remapping visibility rather than relying on indices:

```bash
# A2000 as cuda:0 (bf16)
CUDA_VISIBLE_DEVICES=1 python -m tinyllm.train --config configs/a260k.yaml --device cuda:0
# 2080 Ti as cuda:0 (fp16 + GradScaler)
CUDA_VISIBLE_DEVICES=0 python -m tinyllm.train --config configs/a260k.yaml --device cuda:0
```

## Verified in practice

- 2024-04-13: 20-step smoke on A2000 (bf16) and 2080 Ti (fp16 + scaler) both ran with the same code path;
  `train.autocast_policy` picks the dtype/scaler from the card capability.
- SDPA backends on torch 2.3.0: A2000 exposes flash / efficient / math; the 2080 Ti has only
  efficient + math (flash raises `No available kernel`), which is fine for the manual-GQA attention path.
- A-260K baseline (100k iters, 128 x 512) was trained on the A2000 in bf16; the cross-device check on
  the 2080 Ti runs the same config in fp16 + GradScaler.
