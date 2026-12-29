#!/bin/bash
# Cross-problem transplants through the DAS, attack-derived and random subspaces (CPU).
# Usage: bash run.sh   (PY: Python interpreter, default python)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export TOKENIZERS_PARALLELISM=false
wait_all() { for p in "$@"; do wait "$p"; done; }
export CUDA_VISIBLE_DEVICES=""
OUT=../../../results/cross_problem_transplant
export C49_OUT="$OUT" C47_DEVICE=cpu
$PY run_cross_problem_transplant.py donors
run_model() {  # run_model <model> <shards> <threads>
  local pids=(); for i in $(seq 0 $(($2 - 1))); do OMP_NUM_THREADS=$3 MKL_NUM_THREADS=$3 $PY run_cross_problem_transplant.py run --model $1 --shard $i --nshards $2 & pids+=($!); done
  wait_all "${pids[@]}"
}
run_model gpt2 6 3 & a=$!
run_model codi 6 3 & b=$!
run_model llama 20 4 & c=$!
wait $a; wait $b; wait $c
$PY analyze_cross_problem_transplant.py "$OUT"
