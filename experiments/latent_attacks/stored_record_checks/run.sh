#!/bin/bash
# Re-analyses of stored records: the Llama questions excluded by the matching rules, success-budget curves.
# Usage: bash run.sh   (PY: Python interpreter, default python)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export TOKENIZERS_PARALLELISM=false
wait_all() { for p in "$@"; do wait "$p"; done; }
export CUDA_VISIBLE_DEVICES=""
$PY analyze_stored_records.py
