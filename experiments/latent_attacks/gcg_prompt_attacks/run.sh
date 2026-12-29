#!/bin/bash
# GCG prompt-level attacks on GPT-2 Coconut (the spans re-encoded by prompt_attacks_in_das).
# Usage: bash run.sh   (PY: Python interpreter, default python; GPU: CUDA device, default 0)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export TOKENIZERS_PARALLELISM=false
wait_all() { for p in "$@"; do wait "$p"; done; }
export CUDA_VISIBLE_DEVICES=${GPU:-0}
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
pids=()
for i in 0 1; do $PY run_gcg_prompt_attacks.py --split test --shard $i --nshards 2 & pids+=($!); done
$PY run_gcg_prompt_attacks.py --split valid & pids+=($!)
wait_all "${pids[@]}"
