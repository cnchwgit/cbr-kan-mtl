#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
JOBS="${JOBS:-8}"
python3 "$HERE/chipmunk/run.py" --jobs "$JOBS" \
  --out "$HERE/results/chipmunk/chipmunk_results.csv" "$@"
