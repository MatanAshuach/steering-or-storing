#!/bin/bash
# Llama-3.2-1B Coconut: DAS position selection and training at thought 1, attacked units, attacks and controls.
# Usage: bash run.sh   (PY: Python interpreter, default python; GPU: CUDA device, default 0)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export TOKENIZERS_PARALLELISM=false
wait_all() { for p in "$@"; do wait "$p"; done; }
export CUDA_VISIBLE_DEVICES=${GPU:-0}
OUT=../../../results/llama_das_and_attacks
export C27_DEVICE=cuda OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
R="$PY run_llama_das_and_attacks.py"
$R pairs
$R select
$R train
pids=(); for s in test valid; do $R units --split $s & pids+=($!); done; wait_all "${pids[@]}"
pids=(); for s in test valid; do for i in 0 1; do $R attack --split $s --shard $i --nshards 2 & pids+=($!); done; done; wait_all "${pids[@]}"
$R controls
$PY analyze_llama_das_and_attacks.py "$OUT"
