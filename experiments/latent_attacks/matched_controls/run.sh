#!/bin/bash
# Sensitivity-matched control subspaces: pilot (GPT-2 Coconut, 40 questions) and main run (three models, held-out questions).
# Usage: bash run.sh   (PY: Python interpreter, default python; GPU: CUDA device, default 0)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export TOKENIZERS_PARALLELISM=false
wait_all() { for p in "$@"; do wait "$p"; done; }
export CUDA_VISIBLE_DEVICES=${GPU:-0}
P=../../../results/matched_controls_pilot
pids=()
for i in $(seq 0 9); do CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 $PY run_matched_controls_pilot.py gm --shard $i --nshards 10 & pids+=($!); done
for arm in C21 A2; do for i in 0 1; do CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 $PY run_matched_controls_pilot.py paths --arm $arm --shard $i --nshards 2 & pids+=($!); done; done
wait_all "${pids[@]}"
pids=(); for i in $(seq 0 7); do CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 $PY run_matched_controls_pilot.py route --shard $i --nshards 8 & pids+=($!); done; wait_all "${pids[@]}"
$PY analyze_matched_controls_pilot.py "$P"
# main run (Llama on the GPU)
pids=()
for arm in C21 A2; do for i in $(seq 0 9); do CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 $PY run_matched_controls.py --arm $arm --shard $i --nshards 10 & pids+=($!); done; done
for i in 0 1 2; do C27_DEVICE=cuda $PY run_matched_controls.py --arm L1 --shard $i --nshards 3 & pids+=($!); done
wait_all "${pids[@]}"
$PY analyze_matched_controls.py
