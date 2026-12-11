# Temporal-Semantic Chronological ADLS — V2 Final

V2 updates the V1 chronological-PKL project. The training architecture, normal-only training, calibration, validation-only drift tuning, and two drift variants are retained. The important change is that B/C **modify selected normal log templates in place**, rather than reordering existing sequences. All three are paired tests of the same original held-out source events.

## 1. Input and execution

Extract the project inside `/storage/home/roqaya/DDR` beside `datasets/`.

```text
DDR/
  datasets/BGL/2_BGL_Chrono_Splitted_Datasets/{train_df,val_df,test_df}.pkl
  datasets/HDFS/2_HDFS_Chrono_Splitted_Datasets/{train_df,val_df,test_df}.pkl
  datasets/TH_1G/2_TH_1G_Chrono_Splitted_Datasets/{train_df,val_df,test_df}.pkl
  datasets/SP_150MB_ratio/2_SP_150MB_ratio_Chrono_Splitted_Datasets/{train_df,val_df,test_df}.pkl
  temporal_slm_chronological_v2_final_metrics/
    config/chronological_v2.yaml
    src/main.py
    src/controlled_scenarios.py
    src/evaluate_baseline.py
    tests/smoke_test.py
    tests/test_scenarios.py
    requirements.txt
```

PKLs must be trusted local pandas DataFrames from the chronological preprocessing stage. Required fields: `Node_block_id`, `EventTemplate`, `_ParsedTimestamp`, `BinaryLabel`, `EventOrder`, `SourceRowId`. Labels are numeric 0/1 and consistent within each sequence. V2 reads, never overwrites, the input PKLs. HDFS uses native BlockIds; BGL/TH/SP use non-overlapping windows of up to 120 events. Train/validation/test are chronological and sequence-disjoint; preprocessing must already have purged cross-boundary blocks.

```bash
cd /storage/home/roqaya/DDR/temporal_slm_chronological_v2_final_metrics
/storage/home/roqaya/conda_envs/AD/bin/python -m pip install -r requirements.txt
/storage/home/roqaya/conda_envs/AD/bin/python src/main.py --config config/chronological_v2.yaml --dataset all --stage check
/storage/home/roqaya/conda_envs/AD/bin/python src/main.py --config config/chronological_v2.yaml --dataset BGL --stage run --experiment all
```

Change `BGL` to `HDFS`, `TH_1G`, `SP_150MB_ratio`, or `all`. For alternate PKL locations use `--dataset-root /absolute/path/to/datasets` or edit the YAML. `--stage check` is preflight only. GPU is auto-selected when available. Run all experiments to report the complete A/B/C comparison.

## 2. Scenario construction (fixed before test)

| Scenario | Transformation | Chronology |
|---|---|---|
| A | Exact original normalized chronological test frame | Unchanged |
| B | From 30% of completed sequences, apply a fixed textual format change to eligible normal sequences | Unchanged |
| C | Between 30% and 80% of completed sequences, raise modification probability linearly to 1; keep it at 1 thereafter | Unchanged |

The default fixed transformation is a **semi-synthetic logging-format shift**, adding the prefix `Service activity: ` to selected normal event templates (also to corresponding text fields such as Content or processed_EventTemplate when present). For example, `Read block <*>` becomes `Service activity: Read block <*>`. This intentionally preserves the event meaning; it is not evidence of genuine software evolution. The same prefix and deterministic random seed are used for development and test. No test clustering, fitted transformation, adaptive change severity, or test-derived threshold is used. Change the prefix only before running the benchmark, not after inspecting test performance. A new EventId is calculated for rewritten templates when an EventId field exists (8-hex MD5, collision-checked). Other existing derived features not explicitly handled by the transformation must be rebuilt from the exported text by baseline implementations.

Only normal sequences are eligible, using their known labels solely in the **benchmark generator**. Real anomalous sequences remain byte-value-equivalent in all columns. IDs, original labels, event counts, SourceRowId, EventOrder, timestamps, order inside sequences, and global event order are preserved. For HDFS, completion order is the replay unit; events before or at the original 30% completion boundary and source events shared by multiple blocks are excluded from modification. Concurrent HDFS blocks may therefore be partly modified or unmodified. Gradual probability is defined at completed-sequence level, not per physical timestamp. The exact modified event/sequence counts are saved. A/B/C have the same test IDs and raw-event provenance **intentionally**; they are paired scenarios, not independent samples. Never train on one scenario and evaluate on another.

For B the actual detection horizon starts at the first modified completed sequence and spans 20 sequence positions (configurable). For C the actual first modified completion is the start, and the 80% completion position is the transition end. Both scheduled and realized onset are recorded; generation fails if there is no realized transition or no changed normal sequence afterward. The manifest's explicit start/end positions define the event evaluation interval, not the first/last non-anomalous label. Drift markers in manifests are evaluation metadata only, not a third training label.

## 3. Leakage controls

- Main partitions: all pairwise intersections of BlockID, SourceRowId, and EventOrder are zero; timestamps and EventOrder are validated, train precedes validation precedes test.
- Within normal training, chronological 90% fit / 10% early stopping, purge any sequence crossing the internal boundary. Within validation, chronological 50% calibration / 50% development, purge crossing blocks. Check BlockID and SourceRowId disjointness and EventOrder separation; explicit errors rather than optimizable assertions.
- Template vocabulary and TimeScaler fitted only on normal training-fit rows. Frozen MiniLM encoder. Normal calibration sequences only for score normalization and anomaly/critical thresholds; development B/C only for drift hyperparameter selection. Test is read early for integrity audit, not model fitting; test scenarios are constructed after parameters lock.
- For every test scenario recheck disjointness from the original train and validation for ID, provenance, and EventOrder. Compare unchanged columns and unchanged rows against the source, verify no added/deleted/reordered rows or changed anomalies, and reject modifications before the causal boundary.
- Scoring uses an explicit feature allowlist (`Node_block_id`, `EventTemplate`, `_ParsedTimestamp`, `EventOrder`). Ground truth and scenario metadata are joined afterward for evaluation; causal drift decisions access only anomaly score, semantic centroid, template/time profiles and sequence order. Detector state resets for each scenario and each variant. Only past/current completed sequences inform inference; no model fitting on test.
- V2 recomputes embeddings, template IDs, and anomaly scores for the actual content of each A/B/C scenario with the same frozen model/calibration. It does NOT reuse the original anomaly scores for rewritten text.

These checks address split and scenario-construction leakage. They cannot establish that an upstream Drain parser fitted on all raw logs before splitting is leakage-free; document parser provenance or rerun Drain causally/train-only if necessary. Chronological replay is completed-sequence online inference, not event-level early detection. HDFS completion is assumed known from the offline block trace; a production online system needs an explicit causal block-completion rule. The prefix shift can produce many unseen templates and potentially trigger the critical anomaly guard. Treat this as a testable limitation, not a reason to tune using test labels. This experiment evaluates controlled input-distribution/log-format shift, not proof of a real change in the conditional anomaly-label distribution.

## 4. Saved reusable benchmark datasets

```text
results_chronological_v2_final_metrics/BGL/chronological/
  scenario_datasets/
    test_A_original.pkl
    test_B_sudden_drift.pkl
    test_C_gradual_drift.pkl
    manifest_A.csv
    manifest_B.csv
    manifest_C.csv
    scenario_export_summary.json
    README_SCENARIOS.txt
  shared/
    preflight_audit.json
    train_internal_manifest.csv
    validation_internal_manifest.csv
    validation_drift_scenario_metadata.json
    selected_drift_hyperparameters.json
    scenario_generation_metadata.json
    scenario_scoring_protocol.json
    test_sequence_scores_A.csv
    test_sequence_scores_B.csv
    test_sequence_scores_C.csv
    paper_metrics_summary_v2_final.csv
    anomaly_detection_results.csv
    drift_detection_results.csv
  A/ B/ C/  (predictions, metrics)
```

The PKLs retain the original schema, including the original evaluation labels; baseline inference must ignore them. No drift metadata or model predictions are appended to these PKLs. Use manifests only for post-inference evaluation and completed sequence ordering (for HDFS). The export is published as one bundle, with SHA-256 checksums. Identical reruns reuse the frozen bundle; an altered scenario or corrupted file is rejected. Archive the entire result directory before deliberately creating a different benchmark. All three datasets are exported even when selecting a single experiment. Export happens after validation tuning and before test scoring, so a later inference failure does not invalidate the saved benchmark.

## 5. Baselines and metrics

Train DeepLog, LogAnomaly, LogRobust, PLELog, LogFormer, NovaADLS on the same chronological train PKL. Use the same validation partition and freeze their own configuration before evaluation. Reset state per scenario. Do not fit vocabulary/normalizers on B/C, do not use labels, and do not silently remap novel EventIds or templates with test-fitted mappings. For original baselines, respect their documented architecture and normal/supervised training protocol; report any differences in supervision. For HDFS replay sequences by manifest completion position rather than start position.

Produce one prediction CSV per scenario with `Node_block_id,binary_prediction` (0 normal, 1 anomaly), one row per ID. The supplied evaluator checks artifact checksums and prediction-ID coverage, and calculates classwise precision/recall/F1 and post-transition false-anomaly rate:

```bash
python src/evaluate_baseline.py \
  --scenario-dir results_chronological_v2_final_metrics/BGL/chronological/scenario_datasets \
  --method DeepLog --pred-a predictions_A.csv --pred-b predictions_B.csv \
  --pred-c predictions_C.csv --output deeplog_metrics.csv
```

Proposed variants additionally report drift detected (Yes/No), detection delay in completed sequences, and pre-change DRIFT decisions per 1,000 sequences. The common post-change false-anomaly rate is reported once for both variants and every baseline. It is measured among ground-truth normal sequences after the specified transition ends, counting only binary anomaly decisions. Normalized detection delay for C is saved separately in `C/gradual_delay_secondary.json` (also retained internally for validation tuning). The denominator is transition length in sequence positions.

The main summary omits support (counts are in `preflight_audit.json`), missed drift (inverse of detected), raw false alarm count, F1 retention, normal rates, stabilization delay, stabilized flag, residual drift rate, and three-class/aggregate metrics. Null/empty cells denote undefined or inapplicable measurements, not zero. `drift_detected=False` with an empty delay means no alarm in the predefined detection interval. Ordinary binary baselines do not output explicit drift decisions; do not treat an anomaly alarm as drift detection. The evaluator does not implement or train third-party baseline models.

V2 Final Metrics removes stabilization reporting and separates anomaly (A/B/C) and drift (B/C) console and CSV summaries. Drift adaptation itself is unchanged. Training, thresholds, validation selection, detector logic, and scenario generator are unchanged. The separate output root prevents overwriting V2 results; to reuse already frozen V2 scenario files, archive the previous run and copy its complete `scenario_datasets/` directory into the matching V2 Final dataset/protocol directory before running. The generator verifies exact content and checksums before accepting reuse.

## 6. Tests

```bash
python tests/test_scenarios.py
python tests/smoke_test.py
```

Synthetic BGL/HDFS fixtures verify chronology, original event invariants, shared HDFS raw-event protection, frozen-export integrity, the feature/scoring pipeline, and rejection of provenance overlap. The smoke test uses a mock embedding encoder and short sequences. It is not a benchmark result and does not validate real MiniLM/dataset performance. The real server PKLs and upstream preprocessing still need runtime verification.
