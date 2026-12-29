#!/bin/bash
# Thought changes caused by the stored GCG spans and by matched random spans.
# Usage: bash run.sh   (PY: Python interpreter, default python)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export TOKENIZERS_PARALLELISM=false
wait_all() { for p in "$@"; do wait "$p"; done; }
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
pids=(); for i in $(seq 0 5); do $PY run_prompt_attacks_in_das.py --shard $i --nshards 6 & pids+=($!); done; wait_all "${pids[@]}"
$PY analyze_prompt_attacks_in_das.py
