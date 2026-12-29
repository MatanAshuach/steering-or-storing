#!/bin/bash
# Llama-3.2-1B Coconut: complement, max-gain and random routes, and the search-effort check.
# Usage: bash run.sh   (PY: Python interpreter, default python; GPU: CUDA device, default 0)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export TOKENIZERS_PARALLELISM=false
wait_all() { for p in "$@"; do wait "$p"; done; }
export CUDA_VISIBLE_DEVICES=${GPU:-0}
OUT=../../../results/llama_routes
export C27_DEVICE=cuda C53_OUT="$OUT" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
pids=()
for i in 0 1; do $PY run_llama_routes.py --part routes --shard $i --nshards 2 & pids+=($!); done
for i in $(seq 0 5); do $PY run_llama_routes.py --part effort --shard $i --nshards 6 & pids+=($!); done
wait_all "${pids[@]}"
$PY analyze_llama_routes.py "$OUT"
