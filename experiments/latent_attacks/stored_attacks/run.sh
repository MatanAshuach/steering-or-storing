#!/bin/bash
# Stored first-step attack vectors of GPT-2 Coconut and CODI-GPT-2 (needs the records of gpt2_coconut_attacks, attack_energy_in_das and codi_das_and_attacks).
# Usage: bash run.sh   (PY: Python interpreter, default python)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export TOKENIZERS_PARALLELISM=false
wait_all() { for p in "$@"; do wait "$p"; done; }
export CUDA_VISIBLE_DEVICES=""
$PY stored_attacks.py export
pids=()
for s in test valid; do for i in 0 1 2; do OMP_NUM_THREADS=4 $PY stored_attacks.py rerun --split $s --shard $i --nshards 3 & pids+=($!); done; done
wait_all "${pids[@]}"
