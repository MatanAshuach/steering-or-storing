#!/bin/bash
# GPT-2 Coconut on GSM8K with k = 0..6 thoughts (reference predictions and thoughts).
# Usage: bash run.sh   (PY: Python interpreter, default python; GPU: CUDA device, default 0)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export TOKENIZERS_PARALLELISM=false
wait_all() { for p in "$@"; do wait "$p"; done; }
export CUDA_VISIBLE_DEVICES=${GPU:-0}
for s in test valid; do $PY run_reference_predictions.py --split $s; done
$PY analyze_reference_predictions.py
