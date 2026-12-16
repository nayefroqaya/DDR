#!/usr/bin/env bash
# All baselines (DeepLog, LogRobust, NeuralLog, LogFormer; 5 seeds) + drift-detector baselines
# (ADWIN, Page-Hinkley, KSWIN) on experiments A/B/C, all 4 datasets. Run from the PROJECT folder:
#   cd /storage/home/roqaya/DDR/temporal_slm_track_s_v1 && bash Drift_Baselines/run_baselines.sh
# One dataset / some methods:  DATASETS="BGL" METHODS="deeplog logrobust" bash Drift_Baselines/run_baselines.sh
# Drift detectors only:        DRIFT_ONLY=1 bash Drift_Baselines/run_baselines.sh   (-> results_driftdet/)
set -uo pipefail   # no -e: a failing dataset does not stop the others (see logs/baselines_<DS>.txt)
PY=${PY:-/storage/home/roqaya/conda_envs/AD/bin/python}
DATASETS=${DATASETS:-"TH_1G SP_150MB_ratio HDFS BGL"}
METHODS=${METHODS:-"deeplog logrobust neurallog logformer"}
mkdir -p logs
if [ -n "${DRIFT_ONLY:-}" ]; then
  for DS in $DATASETS; do
    $PY Drift_Baselines/run_baselines.py --dataset $DS --drift-only --experiments A B C --output-root results_driftdet 2>&1 | tee logs/driftdet_${DS}.txt
  done
  $PY Drift_Baselines/show_results.py --root results_driftdet --methods adwin page_hinkley kswin ours | tee logs/ALL_DRIFTDET.txt
  exit 0
fi
for DS in $DATASETS; do
  $PY Drift_Baselines/run_baselines.py --dataset $DS --methods $METHODS --experiments A B C 2>&1 | tee logs/baselines_${DS}.txt
done
$PY Drift_Baselines/show_results.py --out results_baselines/ALL_BASELINES.csv | tee logs/ALL_BASELINES.txt
