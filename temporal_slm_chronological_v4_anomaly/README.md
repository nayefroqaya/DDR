# Temporal-Semantic Chronological ADLS V4 — Experiment A only

Separate V4 copy of the V3 anomaly-development release. Same chronological PKLs, normal-only Attention-GRU training, 10-event prediction context, frozen MiniLM, training-fit/early-stop split, and leakage checks. HDFS uses `HDFS/4_HDFS_Chrono_Cleaned`. No dataset regeneration. The CLI intentionally refuses B/C/all until V4 scoring is integrated with drift detection.

## Run

Extract the archive into `/storage/home/roqaya/DDR`.

```bash
cd /storage/home/roqaya/DDR/temporal_slm_chronological_v4_anomaly
/storage/home/roqaya/conda_envs/AD/bin/python src/main.py --config config/chronological_v4.yaml --dataset all --stage check
/storage/home/roqaya/conda_envs/AD/bin/python src/main.py --config config/chronological_v4.yaml --dataset BGL --stage run --experiment A
```

Substitute `HDFS`, `TH_1G`, or `SP_150MB_ratio` to evaluate each dataset. V4 retrains the same neural architecture once per run; there is no automatic checkpoint reuse. Existing embedding caching is retained. SciPy and joblib are already scikit-learn dependencies.

## Scoring and validation

- Three existing next-event prediction errors: template, semantic and temporal. Retain the 80 V3 event-only candidates (2 normalizations × 8 weight sets × 5 aggregations).
- Normal sequence prototypes: mean of frozen MiniLM event embeddings, fixed seeded 64-dimensional random projection, unit normalization; MiniBatchKMeans with K=10,20,50 (reduced to available training count when necessary), nearest Euclidean centroid distance. Fit on normal TRAIN-fit only, with at most 100,000 deterministically sampled sequence vectors for KMeans. Frequency and transition references use all normal TRAIN-fit sequences.
- Template frequency divergence: Jensen-Shannon divergence from the smoothed global normal template distribution. Unknown template IDs retained as UNK.
- Transition surprise: mean negative log smoothed first-order conditional template probability, starting each sequence at BOS, never joining different sequences.
- Sequence channels and the six contextual fusion bases have log-compressed positive robust deviations fitted only on normal CAL, using power-of-two length buckets if there are at least 40 normal calibration sequences in the bucket, otherwise global scaling. Robust scale uses MAD and an upper-quantile spread with a positive floor; transform is capped at 20. The legacy event-only candidates use their original V3 scaling.
- 142 scoring configurations when all three K candidates are available: 80 event-only, 5 single sequence channels (frequency, transition and 3 prototype counts), 57 combined (3 K × [1 sequence-only combination + 6 contextual bases × 3 fusion weights]). The three sequence channels are equally weighted within fusion. No neural retraining per candidate. Candidate count may be smaller for tiny datasets.
- `V2_NC`: original V2 event scorer (robust, .80/.15/.05, top 5% mean, normal CAL Q95). Retained as internal reference. Exact bitwise reproduction is not promised.
- `NC`: normal CAL Q95; select candidate by mean absolute FPR deviation from target .05 across up to 3 consecutive normal development blocks in completion order. If blocks are too small, reduce their number. No development anomaly scores/labels used in the NC selection objective. Normal labels are used to identify normal training and validation sequences. FPR stability does not establish anomaly discrimination.
- `SC`: up to 50 anomaly sequences from CAL and 50 from DEV, seeded sampling, all normal sequences. Require at least 5 sampled anomalies per subset. Threshold chosen on CAL with equal-class-mass macro-F1 subject to 10% FPR cap overall and each temporal block. Candidate chosen on DEV using equal-weight overall and worst eligible block balanced macro-F1, subject to the same cap; blocks with fewer than two sampled anomalies contribute no block-specific F1. Temporal blocks in each subset are formed by completion order on the eligible normal and sampled anomaly IDs, with at least 20 normals per block when possible; fewer blocks are used for small samples. If no feasible candidate or insufficient anomaly labels, SC is skipped. Actual test FPR may exceed the cap. The default budget of 50 per subset is fixed in advance. For separate prespecified sensitivity experiments, edit budget to 20 or 100 and use distinct output roots; do not select a budget using test metrics. Budget refers to anomalous examples used in calibration/selection, not to label knowledge needed to identify normal training data or select samples.
- All reference statistics, normalizers, candidate choice and thresholds saved before test scoring. Test sequence labels used only for final metrics (preflight also checks label integrity). Completion-order replay is not a live implementation of block closure. Existing Drain full-corpus parsing may still be an upstream leakage limitation. V2/V3 test results were already inspected, so this is a development iteration; an independent untouched chronological holdout is recommended for final confirmation.

## Outputs

`results_chronological_v4_anomaly/<dataset>/chronological/shared/`

- `anomaly_detection_results_v4.csv`: V2_NC, NC and SC when available; per-class P/R/F1, macro-F1, FPR, AUROC, AUPRC (average precision), prevalence.
- `validation_anomaly_search.csv`: per-candidate metrics, block FPR, feasibility and SC development ranking diagnostics. SC metrics use sampled anomaly labels and are not directly comparable to ordinary test AUPRC.
- `selected_anomaly_configs.json`: frozen configurations, thresholds, sampled anomaly IDs, actual candidate and block counts.
- `anomaly_reference_v4.joblib`: normal prototypes, transition/frequency references, normalizers, frozen configurations (load trusted files only).
- `validation_raw_event_scores.pkl`, `validation_sequence_scores.pkl`, `test_A_raw_event_scores.pkl`, `test_A_sequence_scores.pkl`.
- `manifest_A.csv`, `test_A_predictions_<protocol>.csv`: evaluated IDs, labels, chronological completion order, scores and predictions.
- `multihead_attention_gru.pt`, preflight audit and internal subset manifests.

## Tests and limitations

`python tests/test_anomaly_v4.py` uses synthetic BGL/HDFS and a mock encoder, checks the A-only path, feature boundary handling, normal-only fit IDs, 142 candidates, saved model/scorer replay, NC independence of anomaly samples, three-block validation, SC constraint and unavailable-SC behavior. `python tests/test_scenarios.py` checks inherited controlled scenario invariants, not V4 drift integration. Real GPU, real MiniLM and full real datasets have not been tested. No guarantee of improved F1. Model architecture and context hyperparameters have not been optimized. Do not mix V4 A and V2 B/C as the same detector.
