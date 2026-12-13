#!/usr/bin/env bash
# All baselines (DeepLog, LogRobust, NeuralLog, LogFormer; 5 seeds) + drift-detector baselines
# (ADWIN, Page-Hinkley) on experiments A/B/C, all 4 datasets. Run from the PROJECT folder:
#   cd /storage/home/roqaya/DDR/temporal_slm_track_s_v1 && bash baseline/run_baselines.sh
# One dataset / some methods:  DATASETS="BGL" METHODS="deeplog logrobust" bash baseline/run_baselines.sh
set -euo pipefail
PY=${PY:-/storage/home/roqaya/conda_envs/AD/bin/python}
DATASETS=${DATASETS:-"TH_1G SP_150MB_ratio HDFS BGL"}
METHODS=${METHODS:-"deeplog logrobust neurallog logformer"}
mkdir -p logs
for DS in $DATASETS; do
  $PY baseline/run_baselines.py --dataset $DS --methods $METHODS --experiments A B C 2>&1 | tee logs/baselines_${DS}.txt
done
$PY baseline/show_results.py --out results_baselines/ALL_BASELINES.csv | tee logs/ALL_BASELINES.txt
