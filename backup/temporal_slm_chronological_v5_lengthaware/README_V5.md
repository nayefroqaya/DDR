# V5 length-aware anomaly-only benchmark

Derived from `temporal_slm_chronological_v4_nodeaware`. Existing PKLs are read-only; BGL uses `BGL/BGL_Chrono_Node_W120`, HDFS uses `HDFS/4_HDFS_Chrono_Cleaned`. TH and SP keep their previous global sequences. No change to chronological 60/10/30 boundaries, window W120, or leakage audits. Includes the prior missing-node preprocessing fix for reproducibility; do not rerun it if the node-aware data already exist.

## Run (from this project root)

```bash
/storage/home/roqaya/conda_envs/AD/bin/python src/main.py --config config/chronological_v5_node_W120_C10.yaml --dataset BGL --stage check
/storage/home/roqaya/conda_envs/AD/bin/python src/main.py --config config/chronological_v5_node_W120_C10.yaml --dataset BGL --stage run --experiment A
```

Start with C10 to preserve the existing context size. C5 and C3 configs change only prediction context and output root. For prospective context selection, append `--validation-only` to a run (separate `validation_only/` output folder). This trains, locks and saves the scorer without scoring test data; the integrity preflight still reads all partition PKLs. Normal-only selection uses normal temporal development FPR stability; limited-label SC uses validation-only balanced macro-F1 with a 10% FPR cap on each validation time block. Compare validation objectives within the same supervision protocol, not test F1. Full runs retrain; no checkpoint reuse is implemented. Test results already observed in development remain exploratory; reserve a fresh temporal holdout for final confirmatory evaluation.

## Differences from V4

- Masked GRU and attention: remove repeated left BOS padding from recurrence and attention. Keep a single BOS when no real historical event exists. Never access a future event.
- Normal TRAIN-fit event weights: `total_events / (num_sequences * sequence_length)`. Each sequence has equal total contribution to the empirical loss; early stopping uses the corresponding sequence-balanced loss. Training and early-stop remain disjoint. No weighting by class/test labels.
- Training-only context augmentation: with probability 0.30 choose a shorter causal suffix (possibly empty) for an existing target. This changes neither the dataset nor its sequence labels. No synthetic full sequences are added to the prototype reference.
- Conditional score normalization on log2 sequence-length bins (1, 2–3, 4–7, 8–15, ...). All event aggregation candidates and sequence/fusion signals receive a normal CAL length-conditioned robust transform (signed asinh). Minimum 40 normal calibration sequences per bin; otherwise fall back to global normal CAL parameters. Final global threshold in transformed space corresponds to length-conditioned raw-score cutoffs for individual signals. It does not guarantee test FPR.
- Per-length-bin semantic prototypes on normal TRAIN-fit only, when at least max(40, 2K) fitting sequences exist. Global prototypes as fallback. No change to the original frequency/transition reference estimation; those scores are length-normalized afterwards.
- 142 scoring configurations when all 3 requested prototype counts exist. `UNCOND_NC` is the old-style unconditioned scoring reference applied to the **new** neural model, not an exact reproduction of V4 or V2. `NC` and `SC` choose length-aware configurations. SC may be skipped. No score inversion based on test AUROC.

Outputs under `results_chronological_v5_node_W120_C10/BGL/chronological/shared/`: `anomaly_detection_results_v5.csv`, `test_length_diagnostics.csv`, `validation_anomaly_search.csv`, `selected_anomaly_configs.json` (normal CAL counts and training length-bin prototype coverage), `anomaly_reference_v5.joblib`, `training_history.json`, raw/sequence score PKLs, predictions and manifest. Separate roots for C3/C5 and validation-only runs.

## Testing and limitations

Synthetic CPU mock-encoder tests are included. Real BGL/HDFS, real MiniLM and GPU execution not tested. No guarantee of improved results; large temporal distribution shifts and sparse normal training support for short lengths remain. Context truncation is not full-sequence augmentation. Drift B/C are not supported by this anomaly-only version. Prior global/node-aware benchmarks differ in sequence composition and event coverage; compare methods using identical PKLs per benchmark. No changes to the upstream Drain parser.
