#!/bin/bash
# Readout-Jacobian bases (readout_jacobian), then minimal attacks restricted to one subspace per route.
# Usage: bash run.sh   (PY: Python interpreter, default python)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export TOKENIZERS_PARALLELISM=false
wait_all() { for p in "$@"; do wait "$p"; done; }
export CUDA_VISIBLE_DEVICES=""
OUT=../../../results/restricted_routes
pids=()
for arm in C21 A2; do for i in $(seq 0 7); do (cd ../readout_jacobian && OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 $PY readout_tools.py --arm $arm --shard $i --nshards 8) & pids+=($!); done; done
wait_all "${pids[@]}"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
pids=()
for arm in C21 A2; do for i in $(seq 0 11); do $PY run_restricted_routes.py --arm $arm --shard $i --nshards 12 & pids+=($!); done; done
wait_all "${pids[@]}"
pids=()
for arm in C21 A2; do for i in $(seq 0 7); do $PY run_restricted_routes.py --arm $arm --shard $i --nshards 8 --limit 40 --steps 60 --routes das,rand16 & pids+=($!); done; done
wait_all "${pids[@]}"
$PY analyze_restricted_routes.py "$OUT"
