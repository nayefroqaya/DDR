#!/usr/bin/env bash
# Experiments A/B/C (V2 controlled log-format drift) for our method, 5 seeds, frozen setup.
# Writes to results_track_s_abc/ so the earlier A-only results are kept.
set -euo pipefail
PY=${PY:-/storage/home/roqaya/conda_envs/AD/bin/python}
CFG=config/track_s.yaml
mkdir -p logs
for DS in TH_1G SP_150MB_ratio HDFS BGL; do
  $PY src/run.py --config $CFG --dataset $DS --stage run --methods ours --experiments A B C \
      --output-root results_track_s_abc 2>&1 | tee logs/run_abc_${DS}.txt
done
$PY src/collect.py --root results_track_s_abc | tee logs/ALL_RESULTS_ABC.txt
# Without vs with drift adaptation (no training; reads the results above)
$PY src/adapt_compare.py --root results_track_s_abc --out results_track_s_abc/adaptation_comparison.csv | tee logs/ADAPTATION_COMPARISON.txt
