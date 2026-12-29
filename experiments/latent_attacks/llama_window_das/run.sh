#!/bin/bash
# Llama-3.2-1B Coconut: DAS subspaces over consecutive thoughts and their interchange accuracy.
# Usage: bash run.sh   (PY: Python interpreter, default python; GPU: CUDA device, default 0)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export TOKENIZERS_PARALLELISM=false
wait_all() { for p in "$@"; do wait "$p"; done; }
export CUDA_VISIBLE_DEVICES=${GPU:-0}
export C27_DEVICE=cuda OMP_NUM_THREADS=3
for pair in "t1 w12" "t1_r32 w123" "w12_rand w123_rand"; do
  pids=(); for n in $pair; do $PY run_llama_window_das.py fit --name $n & pids+=($!); done; wait_all "${pids[@]}"
done
$PY analyze_llama_window_das.py
