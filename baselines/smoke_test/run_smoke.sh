#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
TF="${TF:-ESR2}"

echo "=== imports ==="
python3 - <<'PY'
import numpy, pandas, sklearn, torch
print("python/torch/sklearn imports OK")
PY

echo "=== deep baseline, 1 epoch, 200 sequences/class, CPU ==="
python3 "$HERE/deep/train.py" --targets "$TF" --methods deepbind \
  --epochs 1 --max-per-class 200 --device cpu \
  --out-dir "$HERE/results/smoke/deep"

echo "=== 5-mer baseline, 200 sequences/class ==="
python3 "$HERE/kmer/train.py" --targets "$TF" --out "$HERE/results/smoke/kmer.csv"
# The 5-mer script uses the full FASTA; this is a smoke test of the pipeline,
# not a performance measurement.

echo "smoke test finished"
