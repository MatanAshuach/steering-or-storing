#!/bin/bash
# Principal axes and value-change axes at the DAS thought, each with its own matched controls.
# Usage: bash run.sh   (PY: Python interpreter, default python; GPU: CUDA device, default 0)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export TOKENIZERS_PARALLELISM=false
wait_all() { for p in "$@"; do wait "$p"; done; }
export CUDA_VISIBLE_DEVICES=${GPU:-0}
OUT=../../../results/variance_subspaces
OUTA=../../../results/variance_subspaces_gpt2_16_draws
run_model() {  # run_model <model> <device> <shards> <threads>
  C47_OUT="$OUT" C47_DEVICE=$2 OMP_NUM_THREADS=8 $PY run_variance_subspaces.py geometry --model $1
  local pids=(); for i in $(seq 0 $(($3 - 1))); do C47_OUT="$OUT" C47_DEVICE=$2 OMP_NUM_THREADS=$4 MKL_NUM_THREADS=$4 $PY run_variance_subspaces.py measure --model $1 --shard $i --nshards $3 & pids+=($!); done
  wait_all "${pids[@]}"
}
run_model gpt2 cpu 10 3 & a=$!
run_model codi cpu 10 3 & b=$!
run_model llama cuda 4 2 & c=$!
wait $a; wait $b; wait $c
C47_OUT="$OUT" $PY analyze_variance_subspaces.py "$OUT"
# GPT-2 Coconut with 16 candidate draws per question (the comparison reported for GPT-2 Coconut)
mkdir -p "$OUTA"
pids=(); for i in $(seq 0 13); do C47_OUT="$OUTA" C47_DEVICE=cpu C47_KGM=16 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 $PY run_variance_subspaces.py measure --model gpt2 --shard $i --nshards 14 & pids+=($!); done
wait_all "${pids[@]}"
C47_OUT="$OUTA" $PY analyze_variance_subspaces.py "$OUTA"
