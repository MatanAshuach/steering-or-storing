#!/bin/bash
# Matched controls built on the gain of the number logits.
# Usage: bash run.sh   (PY: Python interpreter, default python; GPU: CUDA device, default 0)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export TOKENIZERS_PARALLELISM=false
wait_all() { for p in "$@"; do wait "$p"; done; }
export CUDA_VISIBLE_DEVICES=${GPU:-0}
OUT=../../../results/logit_lens_controls
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
pids=()
for i in 0 1 2 3; do $PY run_logit_lens_controls.py --arm L1 --shard $i --nshards 4 & pids+=($!); done
for arm in C21 A2; do for i in $(seq 0 11); do $PY run_logit_lens_controls.py --arm $arm --shard $i --nshards 12 --device cuda & pids+=($!); done; done
wait_all "${pids[@]}"
$PY analyze_logit_lens_controls.py "$OUT"
