# DRFADLS: Drift-Aware Log Anomaly Detection with Evidence-Gated Language Models

DRFADLS detects anomalies in system logs and stays reliable when the log format changes over time
(log drift). It is trained once on the past and then runs online on new logs, with no labels and
no retraining after deployment.

## 1. Idea in short

Everything in EviDrift rests on one notion: **how close a log message is to the messages seen in
training**. A frozen small language model (MiniLM, `all-MiniLM-L6-v2`) turns each message into a
vector, and the cosine similarity to the nearest training message is the message's *evidence
score*. The same score is used three times:

| Stage | What it does |
|---|---|
| 1. Windows and messages | Logs are parsed with Drain, leftover numbers and hex values are masked, and events are grouped into windows (HDFS: blocks; BGL: 120 lines per node; Thunderbird and Spirit: 120 lines). |
| 2. Message representation | Each distinct message is embedded once by frozen MiniLM. Its evidence score is its similarity to the closest TRAIN message. |
| 3. Sequence model | A Transformer reads the window (message vector, repeat count, time gap) and is trained with per-event and per-window supervision. |
| 4. Evidence-gated scoring | An event may raise an alarm only if its evidence score is at least tau = 0.8. Messages the model has never seen anything like cannot decide the label. The window score is the maximum event score. |
| 5. Label-free drift detection | Per window, the share of events whose message is new but close to a known message ("known events in a new form"). An alarm fires when the mean of the last 5 windows exceeds the mean of the 50 before by more than theta, for 2 windows in a row. theta is calibrated on the clean validation stream. |
| 6. Drift adaptation | After the first drift alarm, each new message is read as its nearest training message, so reworded normal messages are no longer false alarms. No retraining and no labels. |

All hyper-parameters are fixed before testing: tau on BGL (the development dataset) and applied
unchanged to the other datasets; thresholds and adaptation settings on the validation split only.


## 2. Installation

```bash
python -m venv .venv && source .venv/bin/activate      # or a conda env
pip install -r requirements.txt                          # numpy, pandas, scipy, PyYAML, scikit-learn, torch, sentence-transformers
pip install -r Drift_Baselines/requirements.txt          # extra packages for the baselines
```

The shell scripts call `$PY`. Point it at your interpreter before running them:

```bash
export PY=python
```

A GPU is recommended (NeuralLog and LogFormer use 768-d inputs). If the compute nodes have no
internet, download the models once (Section 5.1) and set `encoder.name` in `config/track_s.yaml`
to the local MiniLM folder.

Quick check that everything is installed (CPU, synthetic data, a few minutes):

```bash
python tests/test_synthetic.py
python Drift_Baselines/tests/test_baselines.py
```

## 3. Datasets

We use four public log datasets. All of them come from the
[Loghub](https://github.com/logpai/loghub) collection (He et al., ISSRE 2023), where the raw logs
and labels can be downloaded.

| Dataset | System | Labels | Windowing | Test anomaly share (windows) | Role |
|---|---|---|---|---|---|
| **BGL** | Blue Gene/L supercomputer, Lawrence Livermore National Labs | per line (alert tags) | 120 lines per node (node-aware) | 12.2% | development dataset (tau chosen here) |
| **HDFS** | Hadoop Distributed File System on 200+ Amazon EC2 nodes | per block only | one window per block id | 2.2% | held-out test dataset |
| **Thunderbird** (`TH_1G`) | Thunderbird supercomputer, Sandia National Labs; ~1 GB subset | per line (alert tags) | 120 consecutive lines | 93.7% | held-out test dataset |
| **Spirit** (`SP_150MB_ratio`) | Spirit supercomputer, Sandia National Labs; ~150 MB subset | per line (alert tags) | 120 consecutive lines | 77.4% | held-out test dataset |

A window is anomalous if at least one of its events is anomalous. HDFS has no per-line labels,
so the evidence gate does not apply to it and the window head is used instead.

### Split and leakage control

Every dataset is split **strictly in time**: the first 60% is TRAIN, the next 10% is VALIDATION,
the last 30% is TEST.

| Split | Used for |
|---|---|
| TRAIN | fitting every model, the set of known messages, vocabularies and scalers |
| VALIDATION | early stopping, the decision threshold, and calibrating the drift detector |
| TEST | scored once per method and seed with the frozen model and threshold |

Before training, `src/run.py --stage check` runs a leakage audit. It fails if any window id or
source row is shared between splits, or if the event order of an earlier split overlaps a later
one. It also writes the counts per split to `preflight_audit.json`.

### Expected data layout

Each dataset is a folder with three pickled pandas DataFrames, one row per log event:

```text
datasets/
  BGL/BGL_Chrono_Node_W120/{train_df,val_df,test_df}.pkl
  HDFS/4_HDFS_Chrono_Cleaned/{train_df,val_df,test_df}.pkl
  TH_1G/2_TH_1G_Chrono_Splitted_Datasets/{train_df,val_df,test_df}.pkl
  SP_150MB_ratio/2_SP_150MB_ratio_Chrono_Splitted_Datasets/{train_df,val_df,test_df}.pkl
```

Required columns (names are set in `config/track_s.yaml` under `columns`):
`Node_block_id` (window id), `EventTemplate` (Drain template), `Content` (raw message),
`_ParsedTimestamp`, `BinaryLabel` (window label), `EventBinaryLabel` (per-line label, if
available), `EventOrder` and `SourceRowId` (used by the leakage audit).

By default the code looks for `../datasets` next to the repository. Use `--dataset-root
/abs/path/to/datasets` (or edit `datasets.root` in the config) for another location.

### Drift experiments A, B and C

Drift is injected into the TEST stream only, with a fixed generator
(`src/controlled_scenarios.py`, seed 42). Anomalous windows, order, timestamps and labels are
never changed.

| Experiment | What happens to the test stream |
|---|---|
| **A** | original test stream, no drift |
| **B** (sudden drift) | from 30% of the test stream on, normal messages get the prefix `Service activity: ` |
| **C** (gradual drift) | the share of changed normal messages rises from 30% to 80% of the stream, then reaches 100% |

The same frozen model and validation threshold score A, B and C.

## 4. Baselines

All baselines use the same PKL files, the same chronological split, the same windows, the same
leakage audit, the same drift generator, the same threshold rule and the same 5 seeds as our
method. The code is in `Drift_Baselines/`, which reads the data paths and drift settings from
`config/track_s.yaml`.

### 4.1 One-time downloads

```bash
bash Drift_Baselines/download_assets.sh   # FastText crawl-300d-2M (LogRobust), bert-base-uncased (NeuralLog),
                                          # distilbert-base-nli-mean-tokens (LogFormer)
```

### 4.2 Anomaly-detection baselines

| Baseline | Type | Setting |
|---|---|---|
| **DeepLog** (CCS'17) | unsupervised next-key LSTM | 2-layer LSTM, 64 units, h = 10, g = 9, trained on normal TRAIN windows only |
| **LogRobust** (FSE'19) | supervised, semantic | FastText + TF-IDF vectors, attention Bi-LSTM, SGD lr 0.01 |
| **NeuralLog** (ASE'21) | supervised, parse-free | BERT over the raw message, 1 Transformer block, AdamW lr 3e-4 |
| **LogFormer** (AAAI'24) | pre-train then adapter tuning | DistilBERT template vectors, 1 encoder layer, adapters of size 64; pre-trained on another dataset's TRAIN split (HDFS for BGL/TH/SP, BGL for HDFS) |

Architectures and learning rules follow the papers and official code. The only changes fit them to
our protocol: windows of 120 lines, early stopping on our chronological validation split (never on
test), and the same `template_masked` messages as ours (NeuralLog reads the raw `Content`). See
`Drift_Baselines/README.md` for the full list.

`src/run.py` also includes simple reference detectors: `new_template` (any unseen message means
anomaly), `count_lr`, `count_rf`, `count_hgb` (event-count vectors), and LogRobust-style and
LogFormer-style re-implementations on MiniLM vectors.

### 4.3 Drift-detector baselines

| Detector | Setting |
|---|---|
| **ADWIN** (Bifet & Gavaldà, SDM'07) | exact cut test, window bounded at 5000; delta is the largest value with zero alarms on the clean validation stream |
| **Page-Hinkley** (Page, 1954) | two-sided, river defaults; lambda = highest PH statistic on the clean validation stream + 0.02 |
| **KSWIN** (Raab et al., Neurocomputing 2020) | window 100, statistic window 30, river defaults with a fixed seed; alpha is the largest value with zero alarms on the clean validation stream |

For a fair comparison, all three read the **same per-window drift signal** as our detector, replay
the validation stream first, and choose their signal variant on validation. They need no labels
and are deterministic, so they run once per dataset.

## 5. Running the experiments

Run every command from the repository root. Results for all research questions come from one
training run of our method (step 0), so train once and then read the tables.

| Output folder | Content |
|---|---|
| `results_track_s_abc/<dataset>/` | our method, experiments A/B/C |
| `results_baselines/<dataset>/` | anomaly-detection baselines, A/B/C |
| `results_driftdet/<dataset>/` | drift-detector baselines |

### Step 0: Leakage audit (fast, no training)

```bash
for DS in TH_1G SP_150MB_ratio HDFS BGL; do
  python src/run.py --config config/track_s.yaml --dataset $DS --stage check
done
```

### Step 1: Train and evaluate our method on A, B and C (used by RQ1, RQ2 and RQ3)

```bash
bash run_ours_abc.sh
```

This is the same as, for each dataset:

```bash
python src/run.py --config config/track_s.yaml --dataset BGL --stage run \
    --methods ours --experiments A B C --output-root results_track_s_abc
```

Seeds 0 to 4 are used by default. Add `--seeds 0` for a quick single-seed check.

---

### RQ1: How well does EviDrift detect anomalies compared with established detectors?

```bash
# 1) our method: Step 1 above (row ours__driftadapt, experiment A)

# 2) the four anomaly-detection baselines, 5 seeds, all datasets
METHODS="deeplog logrobust neurallog logformer" bash Drift_Baselines/run_baselines.sh

#    or one dataset / one method:
python Drift_Baselines/run_baselines.py --dataset BGL --methods neurallog --experiments A B C --no-drift

# 3) table: baselines next to ours (P, R, F1, AUPRC on TEST)
python Drift_Baselines/show_results.py --root results_baselines --ours-root results_track_s_abc \
    --out results_baselines/ALL_BASELINES.csv
```

Use `--rule original` with `show_results.py` to see each baseline with its own decision rule
instead of the shared validation threshold.

### RQ2: How quickly and reliably does EviDrift detect drift compared with general-purpose detectors?

```bash
# 1) our detector: Step 1 above
#    -> results_track_s_abc/<dataset>/drift_results_summary.csv (Detected, Delay, FalseDrift/1k)

# 2) ADWIN, Page-Hinkley and KSWIN on A/B/C, all datasets
DRIFT_ONLY=1 bash Drift_Baselines/run_baselines.sh

#    same as, for one dataset:
python Drift_Baselines/run_baselines.py --dataset BGL --drift-only --experiments A B C \
    --output-root results_driftdet

# 3) table: detection rate, delay and false drift alarms per 1,000 windows
python Drift_Baselines/show_results.py --root results_driftdet \
    --methods adwin page_hinkley kswin ours
```

### RQ3: Does drift adaptation protect anomaly detection after drift?

No new training: both rows come from Step 1. `ours` is the model without drift detection and
message mapping; `ours__driftadapt` is the same model and threshold with them.

```bash
python src/adapt_compare.py --root results_track_s_abc \
    --out results_track_s_abc/adaptation_comparison.csv
```

The baselines under drift (experiments B and C) come from the RQ1 run above and are printed by
`show_results.py` in the same tables.

---

### Ablations

```bash
# Drift signal: "known event in a new form" vs plain novelty
for DS in TH_1G SP_150MB_ratio HDFS BGL; do
  python src/drift_signal_ablation.py --config config/track_s.yaml --dataset $DS \
      --output-root results_ablation_novelty --original-root results_track_s_abc
done

# Detector window settings (recent, reference, persistence)
for DS in TH_1G SP_150MB_ratio HDFS BGL; do
  python src/drift_window_ablation.py --config config/track_s.yaml --dataset $DS \
      --output-root results_ablation_window --original-root results_track_s_abc
done

# Parse-free messages (raw Content with numbers/IPs/paths masked, no Drain)
python src/run.py --config config/track_s.yaml --dataset BGL --stage run \
    --methods ours --message-source content_masked
```

The evidence-gate, scoring and threshold-rule variants (`ours__max_event`, `ours__window`,
`ours__max_event_tau<x>`, `*_ens5`) are written by Step 1 into
`results_track_s_abc/<dataset>/results_summary.csv`.

## 6. Outputs

Each `results_*/<dataset>/` folder contains:

- `preflight_audit.json`: leakage checks, time ranges and counts per split
- `results_per_seed.csv`, `results_summary.csv`: P, R, F1, AUPRC, FPR, post-drift FAR per method, seed and experiment
- `drift_results_per_seed.csv`, `drift_results_summary.csv` (ours) and `drift_baselines.csv` (baselines): Detected, Delay, FalseDrift/1k
- `classification_report_<method>_seed<k>[_B|_C].txt`: per-class test report and confusion matrix
- `test_predictions_<method>_seed<k>[_B|_C].csv`: window id, label, score, prediction

### Metrics

| Metric | Meaning |
|---|---|
| P, R, F1, AUPRC | anomaly class, on TEST, mean of 5 seeds |
| Post-drift FAR | false-alarm rate on normal windows after the drift starts |
| Detected | share of runs where the drift detector fired inside the evaluation horizon |
| Delay | windows between the drift start and the first alarm |
| FalseDrift/1k | false drift alarms per 1,000 windows before the drift |

## 7. Citation

```bibtex
@article{evidrift,
  title  = {TODO},
  author = {TODO},
  year   = {2026}
}
```
