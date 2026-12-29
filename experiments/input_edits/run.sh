#!/bin/bash
# First-step (E1) and later-step (E2) input edits, and GPT-2 Coconut on each question and its edits.
# Usage: bash run.sh   (PY: Python interpreter, default python; GPU: CUDA device, default 0)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export TOKENIZERS_PARALLELISM=false
wait_all() { for p in "$@"; do wait "$p"; done; }
export CUDA_VISIBLE_DEVICES=${GPU:-0}
for s in test valid; do $PY make_edits.py --split $s; done
for s in test valid; do $PY run_input_edits.py --split $s; done
$PY analyze_input_edits.py
