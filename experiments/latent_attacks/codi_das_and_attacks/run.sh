#!/bin/bash
# CODI-GPT-2: DAS position selection and training at thought 5, attacked units and attacks.
# Usage: bash run.sh   (PY: Python interpreter, default python)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export TOKENIZERS_PARALLELISM=false
wait_all() { for p in "$@"; do wait "$p"; done; }
export CUDA_VISIBLE_DEVICES=""
OUT=../../../results/codi_das_and_attacks
R="$PY run_codi_das_and_attacks.py"
pids=()
for i in 0 1 2 3 4 5; do OMP_NUM_THREADS=4 $R pairs --shard $i --nshards 6 & pids+=($!); done
for s in test valid; do OMP_NUM_THREADS=4 $R units --split $s & pids+=($!); done
wait_all "${pids[@]}"
pids=(); for t in 1 2 3 4 5 6; do OMP_NUM_THREADS=4 $R select --t $t & pids+=($!); done; wait_all "${pids[@]}"
OMP_NUM_THREADS=16 $R train
pids=()
for s in test valid; do for i in 0 1 2 3 4 5; do OMP_NUM_THREADS=3 $R attack --split $s --shard $i --nshards 6 & pids+=($!); done; done
wait_all "${pids[@]}"
$PY analyze_codi_das_and_attacks.py "$OUT"
