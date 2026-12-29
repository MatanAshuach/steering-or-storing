#!/bin/bash
# Random perturbations of each thought and how they propagate to later thoughts and the answer.
# Usage: bash run.sh   (PY: Python interpreter, default python; GPU: CUDA device, default 0)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export TOKENIZERS_PARALLELISM=false
wait_all() { for p in "$@"; do wait "$p"; done; }
export CUDA_VISIBLE_DEVICES=${GPU:-0}
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
pids=()
for s in test valid; do for i in 0 1; do $PY run_random_perturbations.py --model gpt2_coconut --split $s --shard $i --nshards 2 & pids+=($!); done; done
for m in codi_gpt2 llama_coconut; do for s in test valid; do $PY run_random_perturbations.py --model $m --split $s & pids+=($!); done; done
wait_all "${pids[@]}"
$PY analyze_random_perturbations.py
