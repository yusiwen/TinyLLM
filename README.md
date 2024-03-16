# TinyLLM

A small LLaMA-style language model trained from scratch: our own sentencepiece BPE tokenizer,
a from-scratch PyTorch implementation (RMSNorm, RoPE, GQA, SwiGLU), and bits-per-byte (bpb)
evaluation on TinyStories.

## Layout

- `tinyllm/` — package: model, training, data, evaluation
- `configs/` — YAML model/train configs
- `tests/` — correctness tests

## License

MIT — see `LICENSE`. Dataset: TinyStories family, CDLA-Sharing-1.0 (attribution required).
