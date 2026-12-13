#!/usr/bin/env bash
# Run Track S on all four datasets. Usage: bash run_all.sh   (from this project folder)
set -euo pipefail
PY=${PY:-/storage/home/roqaya/conda_envs/AD/bin/python}
CFG=config/track_s.yaml
for DS in BGL HDFS TH_1G SP_150MB_ratio; do
  $PY src/run.py --config $CFG --dataset $DS --stage check
done
for DS in BGL HDFS TH_1G SP_150MB_ratio; do
  $PY src/run.py --config $CFG --dataset $DS --stage run 2>&1 | tee logs_${DS}.txt
done
$PY src/collect.py --root results_track_s
