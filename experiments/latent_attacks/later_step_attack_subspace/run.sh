#!/bin/bash
# Attack-derived subspace from later-step attacks against one from an equal number of first-step attacks (CPU).
# Usage: bash run.sh   (PY: Python interpreter, default python)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export TOKENIZERS_PARALLELISM=false
wait_all() { for p in "$@"; do wait "$p"; done; }
export CUDA_VISIBLE_DEVICES=""
OUT=../../../results/later_step_attack_subspace
export C59_OUT="$OUT" C47_DEVICE=cpu OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
$PY run_later_step_attack_subspace.py build
pids=()
for i in 0 1 2; do $PY run_later_step_attack_subspace.py iia --shard $i --nshards 3 & pids+=($!); done
for i in 0 1 2 3; do $PY run_later_step_attack_subspace.py transplant --shard $i --nshards 4 & pids+=($!); done
wait_all "${pids[@]}"
$PY analyze_later_step_attack_subspace.py "$OUT"
