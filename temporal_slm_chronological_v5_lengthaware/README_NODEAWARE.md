# V4 node-aware BGL experiment (W120)

This is a separate copy of the V4 anomaly-only project. The neural model, six anomaly channels, 142 scoring candidates, context length 10 and NC/SC settings are unchanged. Only the BGL sequence construction and its corresponding audit change.

## Run (from DDR)

```bash
cd temporal_slm_chronological_v4_nodeaware
/storage/home/roqaya/conda_envs/AD/bin/python src/prepare_nodeaware.py --config config/sourceorder_nodeaware_W120.yaml --dataset BGL --stage all
/storage/home/roqaya/conda_envs/AD/bin/python src/main.py --config config/chronological_v4_node_W120.yaml --dataset BGL --stage check
/storage/home/roqaya/conda_envs/AD/bin/python src/main.py --config config/chronological_v4_node_W120.yaml --dataset BGL --stage run --experiment A
```

Source: `../datasets/BGL/BGL.log_structured.csv`. Uses the existing structured Drain CSV, not a new parser. `Node` is the configured original grouping column. If absent, preprocessing stops and prints available columns. For a differently named authentic node field, change `preprocessing.node_column` and BGL's `sequence_node_column` in the respective YAMLs to the same actual field (not `Node_block_id` from old generated windows).

Output data: `../datasets/BGL/BGL_Chrono_Node_W120/`. Results: `results_chronological_v4_node_W120/BGL/chronological/shared/`. Original global datasets and results are not overwritten. The copied original V4 config remains for reference; use the explicit node-aware config above.

## Protocol

Sort all source events by timestamp and original row ID, cut at global 60/10/30 event boundaries, then independently chunk each node stream within each partition, stride 120. Keep final short windows. All original events are retained once, and sequence labels are the maximum original event label (any anomaly => anomalous sequence). Original node ID, source row ID, event order and event-level labels are preserved. Missing nodes/timestamps/labels fail explicitly. No time-range overlap is allowed between partitions. Within a partition, different nodes may interleave; each node's chunks must be contiguous and disjoint in its own event stream. Audit verifies original node identity, chunk membership, event uniqueness and sequence labels. V4 still purges sequences crossing its internal train-fit/early-stop and calibration/development boundaries, so effective internal sizes may differ. Test predictions are reported in last-event order. Partial windows at partition ends use offline replay boundaries; a real streaming implementation needs a completion/timeout policy. The original Drain fit scope remains a potential upstream leakage issue.

## Tests

`python tests/test_nodeaware.py` exercises synthetic CSV preprocessing, saved-file audit, raw-event accounting, interleaved-node checks, corruption rejection, V4 preflight, mock-encoder training, and Experiment A. `python tests/test_anomaly_v4.py` retains the original mock BGL/HDFS regression. These do not establish performance on actual BGL or GPU execution.

Do not select a final benchmark by repeatedly inspecting test F1. Node-aware sequences have different labels and prevalence from global sequences; baselines must use the same node-aware PKLs. Current test comparisons are exploratory.
