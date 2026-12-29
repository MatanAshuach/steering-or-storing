#!/bin/bash
# DAS subspaces of rank 1, 4, 16 and 64 at GPT-2 Coconut thought 2, each with its own matched controls.
# Usage: bash run.sh   (PY: Python interpreter, default python)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export TOKENIZERS_PARALLELISM=false
wait_all() { for p in "$@"; do wait "$p"; done; }
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
pids=(); for i in $(seq 0 9); do $PY run_rank_ladder.py --shard $i --nshards 10 & pids+=($!); done; wait_all "${pids[@]}"
$PY analyze_rank_ladder.py
