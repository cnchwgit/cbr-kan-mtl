#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
python3 "$HERE/kmer/train.py" --out "$HERE/results/kmer/nonDL_results.csv" "$@"
