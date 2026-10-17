#!/usr/bin/env bash
# Gate: ruff + pytest + a 20-step CPU determinism smoke.
set -euo pipefail
cd "$(dirname "$0")/.."
unset PYTHONPATH || true

PY="${PYTHON:-.venv/bin/python}"
[ -x "$PY" ] || PY="python3"
RUFF="${RUFF:-.venv/bin/ruff}"
[ -x "$RUFF" ] || RUFF="ruff"

echo "== 1. ruff =="
"$RUFF" check tinyllm tests

echo "== 2. pytest =="
if [ -f data/processed/train.txt ]; then
  "$PY" -m pytest -q tests
else
  echo "(data split not downloaded; skipping data-artifact hash test)"
  "$PY" -m pytest -q tests -k "not test_manifest_hashes_verify"
fi

echo "== 3. determinism smoke (CPU, 20 steps, seed 0, twice) =="
SMOKE=runs/_smoke
rm -rf "$SMOKE"
mkdir -p "$SMOKE"
cat > "$SMOKE/smoke.yaml" <<'YAML'
name: smoke
model:
  d_model: 64
  n_layer: 2
  n_head: 8
  n_kv_heads: 4
  vocab_size: 128
  multiple_of: 4
  tie_embedding: true
  dropout: 0.0
  max_seq_len: 64
  rope_theta: 10000.0
  rmsnorm_eps: 1.0e-06
train:
  batch_size: 4
  block_size: 64
  iters: 20
  lr: 0.001
  warmup_iters: 2
  min_lr_ratio: 0.1
  beta1: 0.9
  beta2: 0.95
  weight_decay: 0.0
  grad_clip: 1.0
  eval_interval: 20
  log_interval: 20
  seed: 0
YAML
"$PY" -m tinyllm.train --config "$SMOKE/smoke.yaml" --synthetic --device cpu --out_dir "$SMOKE/run1" > "$SMOKE/run1.txt"
"$PY" -m tinyllm.train --config "$SMOKE/smoke.yaml" --synthetic --device cpu --out_dir "$SMOKE/run2" > "$SMOKE/run2.txt"
"$PY" - "$SMOKE/run1.txt" "$SMOKE/run2.txt" <<'PY'
import math
import sys


def final_loss(path: str) -> float:
    for line in open(path, encoding="utf-8"):
        if line.startswith("FINAL_LOSS"):
            return float(line.split()[1])
    raise SystemExit(f"no FINAL_LOSS line in {path}")


a, b = final_loss(sys.argv[1]), final_loss(sys.argv[2])
assert math.isfinite(a) and math.isfinite(b), (a, b)
assert abs(a - b) < 1e-6, f"non-deterministic smoke: {a} vs {b}"
print(f"smoke OK: final losses {a:.6f} / {b:.6f}")
PY

echo "VERIFY OK"
