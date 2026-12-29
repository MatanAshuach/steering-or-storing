#!/bin/bash
# Minimal targeted attacks on every thought of GPT-2 Coconut (the stored thought-2 attacks are the GPT-2 Coconut attacks of the paper).
# Usage: bash run.sh   (PY: Python interpreter, default python; GPU: CUDA device, default 0)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export TOKENIZERS_PARALLELISM=false
wait_all() { for p in "$@"; do wait "$p"; done; }
export CUDA_VISIBLE_DEVICES=${GPU:-0}
cd ..
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
LOCS=th1,th2,th3,th4,th5,th6,th_all,in_op,in_ctx,in_start
for s in test valid; do $PY -m attack_engine.attack_runner --model gpt2_coconut --split $s --locs th1 --out gpt2_coconut_attacks/results --units_only; done
pids=()
for i in 0 1 2 3; do $PY -m attack_engine.attack_runner --model gpt2_coconut --split test  --locs $LOCS --out gpt2_coconut_attacks/results --lens --shard $i --nshards 4 & pids+=($!); done
for i in 0 1;     do $PY -m attack_engine.attack_runner --model gpt2_coconut --split valid --locs $LOCS --out gpt2_coconut_attacks/results --lens --shard $i --nshards 2 & pids+=($!); done
wait_all "${pids[@]}"
$PY gpt2_coconut_attacks/analyze_gpt2_coconut_attacks.py
