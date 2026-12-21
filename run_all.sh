#!/usr/bin/env bash
# Runs all reported analyses on a working folder that holds data/dev_features.csv and data/val_features.csv
# (written by code/01_build_features.py). Usage: bash run_all.sh <working folder> [parallel jobs, default 3]
set -e
W="$1"; J="${2:-3}"
C="$(cd "$(dirname "$0")/code" && pwd)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$W/code" && cp "$C/30_stage10_summary.py" "$W/code/"   # 37_stage13_summary.py reuses its metric functions
for t in 3m 6; do for p in P PX; do python "$C/29_parsimonious.py" "$W" "$t" "$p" "$J"; done; done
for seed in $(seq 2025 2035); do for t in 3m 6; do for s in P PX B O; do echo "$t $s $seed"; done; done; done |
  xargs -P "$J" -L 1 bash -c 'python "'"$C"'/28_xgb_stage10.py" "'"$W"'" "$0" "$1" "$2"'
python "$C/30_stage10_summary.py" "$W"
python "$C/32_stage10_figure.py" "$W" "$W/summary"
python "$C/31_m5_subgroup.py" "$W"
for seed in $(seq 2025 2035); do for t in 3m 6; do echo "$t PS $seed"; done; done |
  xargs -P "$J" -L 1 bash -c 'python "'"$C"'/36_xgb_stage13.py" "'"$W"'" "$0" "$1" "$2"'
python "$C/37_stage13_summary.py" "$W"
