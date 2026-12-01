#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
DEVICE="${DEVICE:-cuda:0}"
JOBS="${JOBS:-8}"

echo "=== Deep baselines (DeepBind / DeepSEA / DanQ) ==="
python3 "$HERE/deep/train.py" \
  --methods deepbind,deepsea,danq \
  --epochs 30 --patience 10 --device "$DEVICE" \
  --out-dir "$HERE/results/deep"

echo "=== 5-mer logistic regression ==="
python3 "$HERE/kmer/train.py" --out "$HERE/results/kmer/nonDL_results.csv"

echo "=== ChIPMunk V8 ==="
python3 "$HERE/chipmunk/run.py" --jobs "$JOBS" --out "$HERE/results/chipmunk/chipmunk_results.csv"

echo "=== Merge and compare with expected/per_tf.csv ==="
python3 "$HERE/compare.py"
