#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
DEVICE="${DEVICE:-cuda:0}"
python3 "$HERE/deep/train.py" --methods deepbind,deepsea,danq \
  --epochs 30 --patience 10 --device "$DEVICE" \
  --out-dir "$HERE/results/deep" "$@"
