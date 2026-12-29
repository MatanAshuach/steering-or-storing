#!/bin/bash
# Cross-problem transplants into GSM8K-Aug medication-dose questions (candidates.json: the screened candidate questions).
# Usage: bash run.sh   (PY: Python interpreter, default python; GPU: CUDA device, default 0)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export TOKENIZERS_PARALLELISM=false
wait_all() { for p in "$@"; do wait "$p"; done; }
export CUDA_VISIBLE_DEVICES=${GPU:-0}
export C47_DEVICE=cuda
$PY run_medication_transplant.py items
for m in gpt2 codi llama; do $PY run_medication_transplant.py pilot --model $m; done
$PY run_medication_transplant.py donors
for m in gpt2 codi llama; do $PY run_medication_transplant.py run --model $m; done
$PY run_medication_transplant.py analyze
