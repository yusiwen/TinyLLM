# Recipe B P3.0 diagnostic — where the SFT dev loss moved

SFT dev split: `data/processed/sft_dev_100k.jsonl` (1000 pairs, sha256 `2fdca169e0838456c327a046b1078aa1fcab0591bbba806f236e67262b4a3ce5`; S2 loss **0.912017**). No training; descriptive only (PLAN §15.15). Response-position bins count response targets from the first response token; EOS is the closing response token.

| model | overall loss | Δ vs S2 | EOS loss | mean response tokens |
|---|---|---|---|---|
| S2 | 0.912017 | +0.000000 | 0.438027 | 204.7 |
| DPO | 1.046009 | +0.133991 | 1.798526 | 204.7 |
| GRPO | 1.050851 | +0.138834 | 0.058365 | 204.7 |

## Response-position bins

### S2

| response position | tokens | loss |
|---|---|---|
| 0–31 | 32000 | 0.660388 |
| 32–63 | 32000 | 0.946420 |
| 64–127 | 63749 | 0.946607 |
| 128–255 | 67407 | 0.976017 |
| 256–511 | 9547 | 0.957287 |

### DPO

| response position | tokens | loss |
|---|---|---|
| 0–31 | 32000 | 1.033754 |
| 32–63 | 32000 | 1.030862 |
| 64–127 | 63749 | 1.021594 |
| 128–255 | 67407 | 1.079738 |
| 256–511 | 9547 | 1.062737 |

### GRPO

| response position | tokens | loss |
|---|---|---|
| 0–31 | 32000 | 0.759278 |
| 32–63 | 32000 | 1.048082 |
| 64–127 | 63749 | 1.071436 |
| 128–255 | 67407 | 1.163725 |
| 256–511 | 9547 | 1.103044 |

