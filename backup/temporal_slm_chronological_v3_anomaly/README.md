# Temporal-Semantic Chronological ADLS V3 — anomaly development (A only)

This is a separate copy of the V2 final-metrics project. The V2 model, training objective, causal next-event context, training-fit/early-stop split, chronological PKLs, and preflight checks are retained. The CLI intentionally refuses B/C/all: the selected V3 anomaly scorer has not yet been integrated into the drift detector. Do not mix V2 B/C results with V3 A as if the detector were the same.

## Run on the DDR server

Extract the ZIP into `/storage/home/roqaya/DDR`. No dataset regeneration is required. The HDFS folder in the YAML is `HDFS/4_HDFS_Chrono_Cleaned` (the cleaned, fixed-boundary dataset); other datasets use the original chronological folders.

```bash
cd /storage/home/roqaya/DDR/temporal_slm_chronological_v3_anomaly
/storage/home/roqaya/conda_envs/AD/bin/python src/main.py --config config/chronological_v3.yaml --dataset all --stage check
/storage/home/roqaya/conda_envs/AD/bin/python src/main.py --config config/chronological_v3.yaml --dataset BGL --stage run --experiment A
```

Use `HDFS`, `TH_1G`, or `SP_150MB_ratio` in place of BGL. No extra dependencies beyond V2. The first run trains the existing architecture from scratch and saves its weights. Raw validation/test event scores are persisted for later analysis; automatic checkpoint/score reuse is not implemented. Existing embedding cache logic is retained. The V3 run does not build B/C scenarios or tune drift. Original A is exactly the chronological test PKL; the output manifest and predictions identify the evaluated sequences in completion order. There is no separate duplicate A PKL.

## Selection protocol

Normal-only train/early-stop as V2. The validation partition is split chronologically into calibration and development subsets with crossing IDs purged. Both robust and empirical percentile scaling are fitted only on normal calibration events. The percentile transform uses empirical midranks and can saturate at extremes. Eight fixed weight sets and five aggregation rules yield 80 candidate scorers. All choices are locked before test scoring.

- `V2_NC`: original V2 weights (.8,.15,.05), robust scaling, top-5% mean, 95th normal calibration percentile by default. Floating-point aggregation uses float64 instead of V2's float32, so exact bitwise reproduction is not promised.
- `NC`: same normal calibration quantile, candidate selected by minimizing absolute deviation of development normal FPR from the prespecified 5% target. This does not optimize anomaly discrimination. Ties prefer earlier candidates (V2 first). The target is not a guarantee of test FPR.
- `SC`: all calibration/development normal sequences, up to 20 anomalous sequences sampled independently per subset using seed 42 (up to 40 total). Thresholds selected on calibration only; score configuration selected on development only. Objective is macro-F1 with equal class mass, to avoid the artificial sample prevalence affecting selection. Actual held-out test metrics are ordinary unweighted per-class metrics. SC skipped if either subset has fewer than 5 anomalous sequences. All sampled IDs recorded. The label budget applies to anomaly scores used in calibration/selection, not the label knowledge needed to identify normal training data or select samples. Validation ranking metrics refer only to the sampled development subset and are not directly comparable to test AUPRC.

The 80 candidates are 2 scalings × 8 weight vectors × 5 aggregations; NC and SC may each evaluate the same candidates, resulting in up to 160 rows in the search CSV. AUPRC is average precision. The target FPR, budget and seed are specified before evaluation. No test-based optimization. Because V2 test metrics were previously observed, V3 is a development iteration; an untouched temporal holdout or independent benchmark is recommended for final confirmation. Existing full-corpus Drain parsing remains an upstream leakage limitation. HDFS completion is simulated, not live.

## Outputs

`results_chronological_v3_anomaly/<dataset>/chronological/shared/`
- `anomaly_detection_results_v3.csv`: per-class P/R/F1, macro-F1, FPR, AUROC, AUPRC and prevalence for V2_NC, NC and SC (if available)
- `validation_anomaly_search.csv`: candidate selection results and SC development ranking diagnostics
- `selected_anomaly_configs.json`: frozen choices, thresholds and label sample IDs
- `anomaly_scalers.npz`: fitted scalers including empirical reference distributions
- `validation_raw_event_scores.pkl`, `test_A_raw_event_scores.pkl`: raw per-event component scores; test scores are evaluation-only
- `manifest_A.csv`, `test_A_predictions_<protocol>.csv`: chronological sequence identities, labels, scores, predictions
- `multihead_attention_gru.pt`, preflight audit and internal subset manifests (as V2)

Do not change parameters after reading test results and treat that same test as untouched. No prototype, model-context or loss-weight changes in this release. No claim of improved real performance before actual results.

## Tests

`python tests/test_anomaly_v3.py` uses a deterministic mock encoder and synthetic BGL/HDFS PKLs. It tests A-only execution (drift construction raises if invoked), both calibration modes, unavailable SC, chronological predictions, score aggregation and output generation. It does not validate real MiniLM, GPU memory, or the user's datasets. The copied V2 smoke test exercises the legacy internal V2 `run()` function, not the V3 CLI.
