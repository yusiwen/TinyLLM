# Metrics — bits per byte (bpb)

Date: 2025-03-15.

## Definitions

For a validation split with `T` tokens and `B` UTF-8 bytes in its raw `val.txt`
(stories separated by `\n`):

```
val_loss = (1 / N_valid) * sum over non-pad targets of CE(logits, target)   [nats/token]
ppl      = exp(val_loss)
tokens_per_byte = T / B
bpb      = val_loss / ln(2) * (T / B)          = val_loss / ln(2) / (B / T)
```

`N_valid` counts every non-pad target position (BOS/EOS tokens are targets; padding is masked with
`ignore_index = -1`). `T` and `B` come from the frozen Era A `data/manifest.json`
(`tok512`: 7,058,360 tokens / 19,092,678 bytes on val, `tokens_per_byte = 0.369689`).

Worked example — the A-260K baseline (2024-05-25 A2000 run):
`val_loss = 1.683051`, `1.683051 / ln(2) = 2.428024`, times `0.369689` = **0.897654 bpb**.

## Why bpb, and cross-tokenizer comparability

- **bpb is tokenizer-independent when the byte source is the same.** Dividing by bytes on the frozen
  raw `val.txt` removes the token count; a tokenizer that emits fewer, longer tokens has fewer targets
  and a higher per-token loss, but the same bytes are being predicted. It is therefore the headline
  metric for comparing models with different vocabularies or tokenizers, provided both are scored on
  exactly the same `val.txt` bytes.
- **val loss and ppl are not comparable across tokenizers.** They are nats/token and depend on how the
  tokenizer chunks the same bytes; compare them only within one tokenizer (`tok512` here).
- **Do not mix protocols.** Changing window padding, counting pads as targets, or dropping BOS/EOS
  from targets changes both `val_loss` and `N_valid` and therefore bpb. Every report must state the
  protocol (non-overlapping 512-token doc windows, pad targets masked) and cite the manifest tokens/bytes.
- **bpb is bayes-ish per compressed unit only at the margin**: lower is better; 1.0 bpb means the model
  spends on average 1 bit per byte of text; `ln(2)` converts nats to bits.

## Reporting checklist

1. val loss, ppl, bpb, `tokens_in_val`, `bytes_in_val`, `tokens_per_byte`, `N_valid`, windows;
2. manifest sha256 + tokenizer sha256 + config_hash + ckpt sha256;
3. device, dtype, torch/CUDA version (reports are per machine; throughput never moves across machines);
4. eval protocol (windows/padding/batch) if not the default.
