#!/bin/bash
# Llama-3.2-1B Coconut: DAS interchange accuracy on held-out test and validation edits (CPU).
# Usage: bash run.sh   (PY: Python interpreter, default python)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export TOKENIZERS_PARALLELISM=false
wait_all() { for p in "$@"; do wait "$p"; done; }
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
pids=(); for i in 0 1 2 3; do $PY run_llama_heldout_interchange.py dev --shard $i --nshards 4 & pids+=($!); done; wait_all "${pids[@]}"
pids=(); for i in 0 1 2 3; do $PY run_llama_heldout_interchange.py units --shard $i --nshards 4 & pids+=($!); done; wait_all "${pids[@]}"
$PY run_llama_heldout_interchange.py summary
