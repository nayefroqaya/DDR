#!/usr/bin/env bash
set -euo pipefail
cd /storage/home/roqaya/DDR
PY=/storage/home/roqaya/conda_envs/AD/bin/python
$PY src/temporal_slm_dual_protocol_v9.py \
  --config config/temporal_slm_dual_protocol_v9.yaml \
  --dataset "${1:-BGL}" \
  --split-mode "${2:-both}" \
  --stage "${3:-check}" \
  --experiment "${4:-all}"
