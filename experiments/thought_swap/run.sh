#!/bin/bash
# Thought swap: all thoughts of each question replaced by those of another question (GSM8K).
# Usage: bash run.sh   (PY: Python interpreter, default python; GPU: CUDA device, default 0)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export TOKENIZERS_PARALLELISM=false
wait_all() { for p in "$@"; do wait "$p"; done; }
export CUDA_VISIBLE_DEVICES=${GPU:-0}
SIMCOT=../checkpoints/simcot-gpt2-codi/model-00001-of-00001.safetensors
for s in test valid; do
  $PY run_thought_swap.py --model gpt2_coconut  --split $s --tag gsm_gpt2_coconut
  $PY run_thought_swap.py --model llama_coconut --split $s --tag gsm_llama_coconut
  $PY run_thought_swap.py --model codi_gpt2     --split $s --tag gsm_codi_gpt2
  $PY run_thought_swap.py --model codi_gpt2:$SIMCOT --split $s --tag gsm_simcot_gpt2
done
$PY analyze_thought_swap.py
