#!/bin/bash
# Regenerate every figure and the appendix tables of the paper from the stored records (CPU, a few minutes).
# Needs neither the coconut submodule nor any checkpoint. Figures are written to figures/ at the repository root,
# the tables to tables/comparison_tables.tex.
# Usage: bash reproduce.sh   (PY: Python interpreter, default python)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export CUDA_VISIBLE_DEVICES="" SOURCE_DATE_EPOCH=0

cd figures
$PY figure_data.py
for f in fig[01][0-9]_*.py; do $PY "$f"; done
cd ../tables
$PY make_comparison_tables.py
cd ..
$PY section3_numbers.py
