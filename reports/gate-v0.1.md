# Gate report — v0.1

- Date: 2026-11-07
- Commit context: release v0.1 (`CHANGELOG.md`); repo has 81 narrative commits at this point
- Device/stack: DGX Spark GB10; Torch 2.10.0+cu130 (CUDA 13.0) for reported runs; CPU gate

## Checklist

| gate | result |
|---|---|
| val bpb <= 0.70 (main model C-11M) | **PASS** — val bpb 0.436430 (test 0.440552) |
| A-260K baseline recorded | **PASS** — val bpb 0.808979, test 0.815216 (above gate by design) |
| D-26M optional 0.5B run | **PASS** — val bpb 0.439991 (optional ceiling check) |
| clean-clone `verify.sh` | **PASS** — 62 passed, 4 skipped, smoke 4.853927/4.853927, VERIFY OK (9.34 s) |
| full local `verify.sh` | **PASS** — ruff, all tests including data manifest hashes, smoke identical |
| one-shot test protocol | **PASS** — rows 0–4,999 scored once for A-260K and C-11M; rows 5,000–9,999 untouched |
| checkpoint archived | **PASS** — `runs/archive/c11m-v0.1.pt` sha256 `7bfa2a69157d5c32e665c25d48df6e19c1063135464bcd334969a62d1fdc7987` |
| tokenizer + manifest tracked | **PASS** — tok512/tok2048 models + `data/manifest.json` (schema 1) in git |

## v0.1 artifacts

- Main checkpoint (Phase 2 init): `runs/archive/c11m-v0.1.pt` (131 MB) +
  `runs/archive/c11m-v0.1.pt.sha256`
- Eval report: `reports/2026-11-07-test-once.md`
- Dataset note: `docs/data-migration.md`; README quickstart/limits/roadmap
- Phase 2 (SFT on C-11M) is explicitly future work, out of scope for v0.1.
