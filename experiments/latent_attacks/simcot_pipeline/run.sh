#!/bin/bash
# The CODI-GPT-2 pipeline on the SIM-CoT checkpoint: DAS, attacks, attack-derived subspace, interchange and transplants (CPU).
# Usage: bash run.sh   (PY: Python interpreter, default python)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export TOKENIZERS_PARALLELISM=false
wait_all() { for p in "$@"; do wait "$p"; done; }
export CUDA_VISIBLE_DEVICES=""
OUT=../../../results/simcot_pipeline
export C50_OUT="$OUT" C47_DEVICE=cpu
R="$PY run_simcot_pipeline.py"
pids=()
for i in $(seq 0 7); do OMP_NUM_THREADS=4 $R pairs --shard $i --nshards 8 & pids+=($!); done
for s in test valid; do OMP_NUM_THREADS=4 $R units --split $s & pids+=($!); done
wait_all "${pids[@]}"
pids=(); for t in 1 2 3 4 5 6; do OMP_NUM_THREADS=8 $R select --t $t & pids+=($!); done; wait_all "${pids[@]}"
OMP_NUM_THREADS=16 $R train
pids=(); for s in test valid; do for i in $(seq 0 11); do OMP_NUM_THREADS=4 $R attack --split $s --shard $i --nshards 12 & pids+=($!); done; done; wait_all "${pids[@]}"
pids=(); OMP_NUM_THREADS=16 $R build & pids+=($!); OMP_NUM_THREADS=16 $R donors & pids+=($!); wait_all "${pids[@]}"
pids=()
for i in 0 1 2 3; do OMP_NUM_THREADS=4 $R iia --shard $i --nshards 4 & pids+=($!); done
for i in $(seq 0 7); do OMP_NUM_THREADS=4 $R transplant --shard $i --nshards 8 & pids+=($!); done
wait_all "${pids[@]}"
$PY analyze_simcot_pipeline.py "$OUT"
