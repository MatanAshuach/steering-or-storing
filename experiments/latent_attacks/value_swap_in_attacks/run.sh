#!/bin/bash
# Replace the DAS component of an attack by the model's own component for a third value.
# Usage: bash run.sh   (PY: Python interpreter, default python)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export TOKENIZERS_PARALLELISM=false
wait_all() { for p in "$@"; do wait "$p"; done; }
export CUDA_VISIBLE_DEVICES=""
OUT=../../../results/value_swap_in_attacks
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
pids=()
for arm in C21 A2; do for i in 0 1 2 3; do $PY run_value_swap_in_attacks.py --arm $arm --shard $i --nshards 4 & pids+=($!); done; done
wait_all "${pids[@]}"
$PY analyze_value_swap_in_attacks.py "$OUT"
