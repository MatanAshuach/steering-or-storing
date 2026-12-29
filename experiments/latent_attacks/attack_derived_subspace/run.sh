#!/bin/bash
# Attack-derived subspace and its interchange accuracy on the DAS development pairs (CPU).
# Usage: bash run.sh   (PY: Python interpreter, default python)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export TOKENIZERS_PARALLELISM=false
wait_all() { for p in "$@"; do wait "$p"; done; }
export CUDA_VISIBLE_DEVICES=""
OUT=../../../results/attack_derived_subspace
export C48_OUT="$OUT" C48_DEVICE=cpu C47_DEVICE=cpu
run_model() {  # run_model <model> <shards> <threads>
  OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 $PY run_attack_derived_subspace.py build --model $1
  local pids=(); for i in $(seq 0 $(($2 - 1))); do OMP_NUM_THREADS=$3 MKL_NUM_THREADS=$3 $PY run_attack_derived_subspace.py iia --model $1 --shard $i --nshards $2 & pids+=($!); done
  wait_all "${pids[@]}"
}
run_model gpt2 4 4 & a=$!
run_model codi 4 4 & b=$!
run_model llama 8 8 & c=$!
wait $a; wait $b; wait $c
$PY analyze_attack_derived_subspace.py "$OUT"
