#!/bin/bash
# Scrambled-target DAS subspaces: GPT-2 Coconut (stage A), then CODI-GPT-2 and Llama-3.2-1B Coconut (stage B).
# Usage: bash run.sh   (PY: Python interpreter, default python; GPU: CUDA device, default 0)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export TOKENIZERS_PARALLELISM=false
wait_all() { for p in "$@"; do wait "$p"; done; }
export CUDA_VISIBLE_DEVICES=${GPU:-0}
OUT=../../../results/scrambled_target_das
OUTB=../../../results/scrambled_target_das_codi_llama
# stage A: partially scrambled subspaces (the endpoints p = 0 and p = 1 are das_seeds_and_scrambled' seed and scrambled subspaces)
pids=(); for n in a25 a50 a75 b25 b50 b75; do C40_DEVICE=cuda OMP_NUM_THREADS=2 $PY run_scrambled_target_das.py train --name $n & pids+=($!); done; wait_all "${pids[@]}"
pids=(); for i in $(seq 0 13); do CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 $PY run_scrambled_target_das.py measure --shard $i --nshards 14 & pids+=($!); done; wait_all "${pids[@]}"
$PY analyze_scrambled_target_das.py "$OUT"
# stage B
export C44B_DEVICE=cuda C44B_OUT="$OUTB" OMP_NUM_THREADS=2
NAMES="a0 a25 a50 a75 a100 b0 b25 b50 b75 b100"
echo $NAMES | tr ' ' '\n' | xargs -P 5 -I{} $PY run_scrambled_target_das_codi_llama.py train --model codi --name {}
echo $NAMES | tr ' ' '\n' | xargs -P 3 -I{} $PY run_scrambled_target_das_codi_llama.py train --model llama --name {}
pids=()
for i in 0 1 2; do $PY run_scrambled_target_das_codi_llama.py measure --model codi --shard $i --nshards 3 & pids+=($!); done
for i in 0 1 2 3; do $PY run_scrambled_target_das_codi_llama.py measure --model llama --shard $i --nshards 4 & pids+=($!); done
wait_all "${pids[@]}"
$PY analyze_scrambled_target_das_codi_llama.py "$OUTB"
