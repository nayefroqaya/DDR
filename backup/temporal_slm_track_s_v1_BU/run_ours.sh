#!/usr/bin/env bash
# Frozen Track S setup, our method only, 5 seeds (0-4). Usage: bash run_ours.sh  (from this folder)
# BGL = development dataset (its test set was inspected while designing the method).
# TH_1G, SP_150MB_ratio, HDFS = untouched confirmation datasets: run once, do not change anything after.
set -euo pipefail
PY=${PY:-/storage/home/roqaya/conda_envs/AD/bin/python}
CFG=config/track_s.yaml
mkdir -p logs
for DS in TH_1G SP_150MB_ratio HDFS BGL; do
  $PY src/run.py --config $CFG --dataset $DS --stage check 2>&1 | tee logs/check_${DS}.txt
done
for DS in TH_1G SP_150MB_ratio HDFS BGL; do
  $PY src/run.py --config $CFG --dataset $DS --stage run --methods ours 2>&1 | tee logs/run_${DS}.txt
done
$PY src/collect.py --root results_track_s | tee logs/ALL_RESULTS.txt
