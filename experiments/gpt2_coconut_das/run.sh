#!/bin/bash
# DAS subspaces of GPT-2 Coconut (thought 2, rank 16 is the paper's subspace; other positions and ranks for comparison).
# Usage: bash run.sh   (PY: Python interpreter, default python; GPU: CUDA device, default 0)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export TOKENIZERS_PARALLELISM=false
wait_all() { for p in "$@"; do wait "$p"; done; }
export CUDA_VISIBLE_DEVICES=${GPU:-0}
$PY make_train_pairs.py
$PY run_train_pairs.py
for c in das_t2_r1 das_t2_r4 das_t2_r16 das_t2_r64 das_t1_r16 das_t3_r16; do
  $PY run_das.py train --config $c
done
for s in test valid; do $PY run_das.py eval --split $s; done
$PY analyze_das.py
