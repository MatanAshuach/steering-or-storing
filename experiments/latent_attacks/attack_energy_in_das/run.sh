#!/bin/bash
# Decompose the stored GPT-2 Coconut thought-2 attacks into the DAS subspace and its complement.
# Usage: bash run.sh   (PY: Python interpreter, default python)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export TOKENIZERS_PARALLELISM=false
wait_all() { for p in "$@"; do wait "$p"; done; }
export CUDA_VISIBLE_DEVICES=""
$PY run_attack_energy_in_das.py --device cpu
$PY analyze_attack_energy_in_das.py
