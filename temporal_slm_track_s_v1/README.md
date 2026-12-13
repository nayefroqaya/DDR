# Track S v1: supervised log anomaly detection on strict chronological splits

This is a new, clean project. It is not a copy of V5. It reuses your existing chronological
60/10/30 PKLs (read-only) and keeps the same leakage guarantees. The headline setting is
supervised, the same family as LogRobust and LogFormer.

## 1. Where to put it

Put this folder next to `datasets/`, as you did with the older projects:

```text
/storage/home/roqaya/DDR/
  datasets/BGL/BGL_Chrono_Node_W120/{train_df,val_df,test_df}.pkl
  datasets/HDFS/4_HDFS_Chrono_Cleaned/...
  datasets/TH_1G/2_TH_1G_Chrono_Splitted_Datasets/...
  datasets/SP_150MB_ratio/2_SP_150MB_ratio_Chrono_Splitted_Datasets/...
  temporal_slm_track_s_v1/      <- this project
```

These are the same folders as in your V5 configs. To use global W120 for BGL instead of
node-aware, change `datasets.entries.BGL.folder` to `BGL/2_BGL_Chrono_Splitted_Datasets` in
`config/track_s.yaml`. Use one choice for every method.

## 2. Run

```bash
cd /storage/home/roqaya/DDR/temporal_slm_track_s_v1
PY=/storage/home/roqaya/conda_envs/AD/bin/python
$PY -m pip install -r requirements.txt          # same packages as V5

# 1) preflight only: leakage audit + counts, no training (fast, do this first)
$PY src/run.py --config config/track_s.yaml --dataset all --stage check

# 2) one dataset, all methods, 5 seeds
$PY src/run.py --config config/track_s.yaml --dataset BGL --stage run

# or everything, then one combined table
bash run_all.sh
```

Useful options:
- `--methods ours count_hgb` runs only some methods.
- `--seeds 0` gives a quick single-seed run.
- `--message-source content_masked` is the parse-free ablation. It uses the raw `Content` with
  numbers, IPs, hex, paths and block ids masked, and no Drain at all. This answers the
  "Drain was fitted on the full corpus" concern. Results go to `results_track_s/<DS>__content_masked/`.
- `--dataset-root /abs/path/datasets` handles a different data location.

MiniLM (`sentence-transformers/all-MiniLM-L6-v2`) is the same encoder V5 used. If compute nodes
have no internet, set `encoder.name` in the YAML to your local model folder. Embeddings are
cached in `cache_embeddings/`.

## 3. Protocol (fixed before test)

| Data | Used for |
|---|---|
| TRAIN (first 60% in time) | fitting every model, the seen-message set, count vocabulary and feature scaler |
| VAL (next 10%) | early stopping (validation AUPRC) and the decision threshold (max anomaly-class F1) |
| TEST (last 30%) | scored once per method and seed with the frozen model and threshold |

- The audit fails the run if any `Node_block_id` or `SourceRowId` is shared, or if
  `max(EventOrder)` of an earlier split is not below `min(EventOrder)` of the next split.
- The sentence encoder is frozen and pretrained, so embedding a val/test message fits nothing.
  "Unseen message" and "nearest train message" features compare only with TRAIN.
- The sequence label is the max of the event labels (same as before). Test predictions are
  written in completion order.
- Threshold (`val_f1_conservative`, used in prediction files): the highest threshold whose validation F1 is within 0.01 of the best validation F1. Plain best-F1 (`val_f1`) is also reported.
- Messages: `template_masked` (default) masks hex values and numbers that Drain left inside some
  templates, so variants of one event (e.g. `iar 0x00544ea8` vs `iar 0x0023efec`) become one message.
- Evidence-only scoring (`scoring.min_train_similarity: 0.8`, one fixed value for ALL datasets, chosen
  on BGL as the development dataset and applied unchanged to TH, SP and HDFS): an event can raise
  an alarm only if its message is the same as, or a near-paraphrase of, a TRAIN message. On BGL two
  periodic status lines (`... microseconds spent in the rbs signal handler ...`,
  `... total interrupts. ... critical input interrupts ...`) first appear in the test period, in
  nearly every normal test window. They never appear in train or val, and their wording looks like
  errors, so a supervised model guesses wrong on them. With no labelled evidence, they should not
  decide the label. Rows `ours__max_event_tau<x>` show the sensitivity to this value; `ours__max_event`
  is the same model with no abstention. On TH and SP every tau gives the same result; on HDFS
  (no per-line labels) the window head is used, so the filter has no effect there.
- Novelty is NOT used by default. On BGL, new messages in the train period are mostly the new
  error types of anomaly bursts, while in the test period they are mostly normal messages after
  system changes, so "new" flips meaning over time. `ours_nov` keeps it as an ablation, with
  time-causal novelty (`novelty.mode: causal`): windows are replayed in completion
  order (train, then val, then test). An event counts as "new" if its message never appeared in an
  earlier-completed window. Its distance is to the closest message that appeared before it. This
  needs no labels, and it means the same thing in train as in test. The old "unseen in TRAIN"
  definition was always 0 on train, so the model never learned what to do with it.
- Thresholds are never picked on test. `new_template` uses its fixed classic rule (any message
  not seen in train means anomaly).

## 4. Methods

| Name | What it is |
|---|---|
| `new_template` | classic rule: any message unseen in TRAIN means anomaly (the trivial detector from the FSE'24 critical review) |
| `count_lr` | event-count vector with logistic regression (balanced) |
| `count_rf` | event-count vector with random forest |
| `count_hgb` | top-500 template counts, unseen count and window features, with gradient boosting |
| `logrobust` | LogRobust architecture (BiLSTM + attention over semantic event vectors). MiniLM vectors replace FastText+TF-IDF. |
| `logformer` | LogFormer-style Transformer encoder over semantic event vectors, trained on the target system only (no cross-system pre-training or adapters) |
| `ours` | Transformer over compressed event runs (MiniLM vector + repeat count + time gap), CLS token fused with window features (length, diversity, time span), plus a per-event head. When the dataset has real per-event labels (BGL/TB/SP: auto-detected), the per-event head is trained on them and the window score is the max event probability. HDFS has block labels only, so the window head is used. |
| `ours_winhead` | same trained model, window-head score: reported for comparison, no extra training |
| `ours_nov` | ablation: `ours` + time-causal novelty channels ("message never seen before") |
| `*_ens5` | the mean probability of the 5 seeds, with the threshold picked again on validation |

`logrobust` and `logformer` are re-implementations on your exact PKLs, so every method sees
the same windows and labels. In the paper, call them "LogRobust-style" and "LogFormer-style"
re-implementations, and cite the published numbers separately as context.

## 5. Outputs (`results_track_s/<dataset>/`)

- `preflight_audit.json`: leakage checks, time ranges, sequences, anomalies and prevalence per
  split, and how many test windows contain unseen messages.
- `results_per_seed.csv`: one row per method and seed with P, R, F1, macro-F1, FPR, AUROC,
  AUPRC, TP/FP/FN/TN, validation F1 and the threshold.
- `results_summary.csv`: mean ± std over seeds.
- `classification_report_<method>_seed<k>.txt` and `classification_reports_test.txt`: the per-class
  TEST report (class 0 normal, class 1 anomaly: precision, recall, F1, support, macro and weighted
  averages) plus the confusion matrix. These are also printed at the end of each run.
- `test_predictions_<method>_seed<k>.csv`: id, label, score, prediction and completion time.
- `training_<method>_seed<k>.json`: per-epoch loss and validation AUPRC.
- `ALL_RESULTS.csv` (from `src/collect.py`): one table for every dataset.

## 5b. Experiments B and C (controlled log-format drift)

`--experiments A B C` (or `bash run_ours_abc.sh`) builds B and C from the TEST stream with the
unchanged V2 generator (`src/controlled_scenarios.py`): the prefix `Service activity: ` is added to
normal templates from 30% of completed test windows (B, sudden) or with probability rising from
30% to 80% (C, gradual). Anomalous windows, order, timestamps and labels are unchanged. The same
frozen model and validation threshold score A, B and C. Extra outputs: column `experiment`,
`post_change_far` (false-anomaly rate on normal windows after the transition, as in V2),
`test_predictions_<method>_seed<k>_B.csv`, `classification_report_<method>_seed<k>_C.txt`, and
`scenario_datasets/manifest_{A,B,C}.csv` + generation metadata.

Drift detection and adaptation (`src/drift.py`, B/C runs only; the A code path is unchanged):
- Detector, label-free and causal: per window, the share of events whose message was never seen
  before (train, then validation, then earlier test windows). Alarm when the mean of the last 5
  windows exceeds the mean of the 50 before by more than theta, for 2 windows in a row. theta =
  the highest value of that statistic on the clean validation stream + 0.02.
- Adaptation, after the first alarm only: a message not seen in train is read as its closest train
  message (MiniLM cosine >= map_tau). map_tau (0.7 / 0.8 / 0.9) or "no adaptation" is chosen on
  validation B/C scenarios made with the same V2 generator from the validation stream.
- Outputs: method `ours__driftadapt` (A/B/C rows, same validation threshold as `ours`),
  `drift_results_per_seed.csv` and `drift_results_summary.csv` with drift detected, detection delay
  (windows) and false drift alarms per 1,000 pre-change windows (V2 definitions).
- The B/C generator is V2's, unchanged: the benchmark itself is not tuned.

## 6. Diagnosing a run

```bash
python src/diagnose.py --dir results_track_s/BGL --method ours --seed 0
```

This prints train/val/test anomaly rates, score quantiles for normal vs anomalous windows, both
thresholds with val and test P/R/F1/FPR, and where the false alarms fall across the test period.
`--oracle` adds the best F1 a test-picked threshold could reach. That is an upper bound for
analysis only, never a result.

Message-level view of the false alarms (no training, about a minute):

```bash
python src/message_report.py --config config/track_s.yaml --dataset BGL --method ours --seed 0
```

## 7. Tests

```bash
python tests/test_synthetic.py
```

These run on CPU with synthetic chronological data and a mock encoder. They check the leakage
audit (it must reject shared IDs and broken event order), check-only mode, every method end to
end, seed ensembles, prediction files and the parse-free path. They do not test real MiniLM,
GPU or your datasets.

## 8. What to send back after the first run

Send `ALL_RESULTS.csv` and the four `preflight_audit.json` files. If a dataset has very few
validation anomalies (Thunderbird often does), the preflight warns you. That is the first thing
to look at if its F1 is unstable.

## Without vs with drift adaptation
`ours` = evidence filter tau 0.8, no drift adaptation; `ours__driftadapt` = same model and threshold plus
drift detection and message reassignment. Both come from the same run, so no retraining is needed:

    python src/adapt_compare.py --root results_track_s_abc --out results_track_s_abc/adaptation_comparison.csv
