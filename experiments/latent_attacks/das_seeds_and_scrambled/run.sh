#!/bin/bash
# Extra-seed and fully scrambled-target DAS subspaces of GPT-2 Coconut, and the attacks' energy shares in them.
# Usage: bash run.sh   (PY: Python interpreter, default python; GPU: CUDA device, default 0)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export TOKENIZERS_PARALLELISM=false
wait_all() { for p in "$@"; do wait "$p"; done; }
export CUDA_VISIBLE_DEVICES=${GPU:-0}
OUT=../../../results/das_seeds_and_scrambled
for n in seed23 seed24 scram scram2; do C40_DEVICE=cuda $PY run_das_seeds_and_scrambled.py train --name $n; done
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
pids=(); for i in $(seq 0 13); do $PY run_das_seeds_and_scrambled.py measure --shard $i --nshards 14 & pids+=($!); done; wait_all "${pids[@]}"
$PY analyze_das_seeds_and_scrambled.py "$OUT"
