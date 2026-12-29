#!/bin/bash
# DAS route against the matched-control route at 20, 60 and 120 PGD steps per budget (CPU).
# Usage: bash run.sh   (PY: Python interpreter, default python)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export TOKENIZERS_PARALLELISM=false
wait_all() { for p in "$@"; do wait "$p"; done; }
export CUDA_VISIBLE_DEVICES=""
OUT=../../../results/search_effort
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
pids=()
for i in $(seq 0 29); do $PY run_search_effort.py --arm C21 --shard $i --nshards 30 & pids+=($!); done
for i in $(seq 0 27); do $PY run_search_effort.py --arm A2 --shard $i --nshards 28 & pids+=($!); done
wait_all "${pids[@]}"
$PY analyze_search_effort.py "$OUT"
