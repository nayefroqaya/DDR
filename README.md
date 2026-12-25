# DRFADLS: Drift-Aware Log Anomaly Detection with Evidence-Gated Language Models

Reviewer reproduction guide for the manuscript dated December 25, 2026. DRFADLS combines supervised log anomaly detection, label-free drift detection, and semantic adaptation without retraining.

## 1. Setup

```bash
git clone https://github.com/nayefroqaya/DDR.git
cd DDR/temporal_slm_track_s_v1
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r Drift_Baselines/requirements.txt
export PY=python
bash Drift_Baselines/download_assets.sh
```

Run the experiment commands from this directory. The paper uses Ubuntu, an AMD EPYC 7513 (32 cores), and an NVIDIA A10 GPU (24 GB). Pretrained weights must be available locally or downloaded.

Optional smoke tests:

```bash
python tests/test_synthetic.py
python Drift_Baselines/tests/test_baselines.py
```

## 2. Datasets and protocol

| Dataset | Configuration ID | Sequences | Annotation level |
|---|---|---|---|
| BGL | `BGL` | Up to 120 events per node | Event |
| HDFS | `HDFS` | Original block sessions | Block |
| Thunderbird (1 GB) | `TH_1G` | Up to 120 consecutive events | Event |
| Spirit (150 MB) | `SP_150MB_ratio` | Up to 120 consecutive events | Event |

Download from [LogHub](https://github.com/logpai/loghub) (BGL, HDFS, Thunderbird) and the [Computer Failure Data Repository](https://www.usenix.org/cfdr-data) (Spirit).

Set `datasets.root` in `config/track_s.yaml` (default: `../datasets`). Each configured folder must contain `train_df.pkl`, `val_df.pkl`, and `test_df.pkl`:

| Dataset | Folder relative to datasets.root |
|---|---|
| BGL | `BGL/BGL_Chrono_Node_W120` |
| HDFS | `HDFS/4_HDFS_Chrono_Cleaned` |
| Thunderbird | `TH_1G/2_TH_1G_Chrono_Splitted_Datasets` |
| Spirit | `SP_150MB_ratio/2_SP_150MB_ratio_Chrono_Splitted_Datasets` |

Preprocessing helpers in the accompanying DDR source tree:
- BGL (node-specific): `temporal_slm_chronological_v4_nodeaware/src/prepare_nodeaware.py`, with `config/sourceorder_nodeaware_W120.yaml` in that project.
- Global windows: `sourceorder_drain_preprocess_v1/src/prepare_sourceorder_from_drain.py`, with `config/sourceorder_from_drain.yaml` in that project.
- HDFS boundary-aware preparation: `sourceorder_drain_preprocess_v1/src/prepare_hdfs_timestamp_fixed.py`.

Exact reproduction requires the original raw subsets, preprocessing settings and final partition manifests, or the original prepared partitions. These helpers alone do not establish that the exact manuscript partitions have been reproduced.

- Target chronological training/validation/test proportions: 60%/10%/30%. Drain parsing precedes partitioning; template extraction is not strictly causal. Windows are built within each partition. HDFS blocks crossing partition boundaries are excluded.
- Fit model parameters, normalization and reference vocabulary on training data. Use validation for checkpoint selection, anomaly/drift threshold calibration, drift-signal and adaptation selection. The common evidence threshold (0.8) is a design choice informed partly by BGL test-stream inspection and kept unchanged on the other event-labeled datasets.
- MiniLM encodes messages in all partitions without labels or parameter updates. Test labels are used for dataset characterization, controlled scenario generation and evaluation, not model fitting or operational decisions.
- Five training seeds (0–4); drift seed 42. DRFADLS uses event labels where available; baselines use window labels or normal-only training.

| Experiment | Scenario |
|---|---|
| A | Original stream, without injected drift |
| B | Sudden prefix modification of eligible normal messages from 30% of the stream |
| C | Gradual prefix modification over the 30%–80% transition |

The prefix is `Service activity: ` (including its trailing space). Detection intervals begin at the first modified window: 20 windows for B; until the transition ends for C. Anomalous sequences remain unchanged. The same procedure is applied independently to validation and test streams; sequence identities, event order, timestamps and labels are preserved.

Check partitions:

```bash
python src/run.py --config config/track_s.yaml --dataset all --stage check
```

## 3. Our approach: DRFADLS

Six stages: (1) preprocessing, (2) [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) embeddings, (3) run compression and Transformer encoding, (4) evidence-gated anomaly scoring (0.8), (5) label-free novelty monitoring, and (6) alarm-triggered semantic reassignment.

MiniLM remains fixed. HDFS uses window-level scoring only. The Transformer has 3 layers, 6 heads, hidden dimension 192, dropout 0.1 and at most 128 compressed runs. AdamW uses a learning rate of 0.0005, weight decay 0.0001, batch size 256, at most 30 epochs and validation AP early stopping (patience 5).

Anomaly threshold tolerance: 0.01. Drift monitoring uses 5 recent windows, 50 reference windows and 2 consecutive threshold exceedances, with the alarm threshold calibrated on unmodified validation data (maximum statistic + 0.02). The mapping threshold (0.7, 0.8, 0.9 or no mapping) is selected on controlled validation scenarios. No model parameters are updated during deployment.

| Source file | Purpose |
|---|---|
| `src/data.py`, `src/features.py` | Data, embeddings and similarity |
| `src/models.py` | Sequence model and prediction heads |
| `src/metrics.py` | Validation thresholds and metrics |
| `src/drift.py` | Drift monitoring and adaptation |
| `src/run.py` | Training and evaluation |
| `config/track_s.yaml` | Experimental configuration |

Run all datasets, seeds and scenarios:

```bash
bash run_ours_abc.sh
```

Results: `results_track_s_abc/`. For a single dataset, use:

```bash
python src/run.py --config config/track_s.yaml --dataset HDFS \
  --stage run --methods ours --experiments A B C --output-root results_track_s_abc
```

## 4. Anomaly detection baselines

| Method | Training | Paper | Reference code |
|---|---|---|---|
| DeepLog | Normal-only | [CCS 2017](https://doi.org/10.1145/3133956.3134015) | [LogADEmpirical](https://github.com/LogIntelligence/LogADEmpirical) |
| LogRobust | Supervised | [ESEC/FSE 2019](https://doi.org/10.1145/3338906.3338931) | [LogADEmpirical](https://github.com/LogIntelligence/LogADEmpirical) |
| NeuralLog | Supervised | [ASE 2021](https://doi.org/10.1109/ASE51524.2021.9678773) | [NeuralLog](https://github.com/LogIntelligence/NeuralLog) |
| LogFormer | Supervised | [AAAI 2024](https://doi.org/10.1609/aaai.v38i1.27764) | [LogFormer](https://github.com/HC-Guo/LogFormer) |

Reimplemented for the shared protocol. All anomaly detectors use the same validation-based threshold selection rule (tolerance 0.01), including DeepLog.

**Code:** `Drift_Baselines/bl_models.py`, `Drift_Baselines/encoders.py`, `Drift_Baselines/run_baselines.py`. See `Drift_Baselines/README.md` and `Drift_Baselines/config_baselines.yaml` for details.

```bash
python Drift_Baselines/run_baselines.py --dataset all \
  --methods deeplog logrobust neurallog logformer \
  --experiments A B C --no-drift --output-root results_baselines
```

## 5. Drift detection baselines

| Detector | Original research | Reference code |
|---|---|---|
| ADWIN | [Bifet and Gavaldà, 2007](https://doi.org/10.1137/1.9781611972771.42) | [River ADWIN](https://github.com/online-ml/river/blob/main/river/drift/adwin.py) |
| Page–Hinkley | [Page, 1954](https://doi.org/10.1093/biomet/41.1-2.100), [Hinkley, 1971](https://doi.org/10.1093/biomet/58.3.509) | [River Page–Hinkley](https://github.com/online-ml/river/blob/main/river/drift/page_hinkley.py) |
| KSWIN | [Raab et al., 2020](https://doi.org/10.1016/j.neucom.2019.11.111) | [River KSWIN](https://github.com/online-ml/river/blob/main/river/drift/kswin.py) |

Recent comparisons: [Karolczak and Stefanowski (2026), Explaining Data Changes with Prototypes: A Measure-Driven Approach](https://doi.org/10.1016/j.inffus.2025.103602) (ADWIN and Page–Hinkley); [Kahraman (2026), The Effect of Concept Drift Type on the Performance of Drift Detection Algorithms](https://doi.org/10.54569/aair.2093518) (all three); [Oliveira and Silva (2026), TPDM-AR](https://doi.org/10.1016/j.mex.2026.103966).

Reproduced in Python using River as a reference (no River dependency). ADWIN uses bounded explicit cut testing instead of histogram compression. All detectors share candidate signals and validation selection; chosen signals may differ. Each detector prioritizes detection success and then mean delay on validation scenarios, using the predefined candidate order to resolve remaining ties.

**Code:** `Drift_Baselines/drift_baselines.py`, `Drift_Baselines/config_baselines.yaml`.

```bash
python Drift_Baselines/run_baselines.py --dataset all --drift-only \
  --detectors adwin page_hinkley kswin --experiments A B C \
  --output-root results_driftdet
```

## 6. Reproduce the main results

**RQ1 — Anomaly detection (Table 2; Exp. A):**

```bash
python Drift_Baselines/show_results.py --root results_baselines \
  --ours-root results_track_s_abc --rule conservative_thr \
  --out results_baselines/ALL_BASELINES.csv
```

Use the `ours__driftadapt` row for DRFADLS.

**RQ2 — Drift detection (Tables 3–4; Exp. A/B/C):**

```bash
python Drift_Baselines/show_results.py --root results_driftdet \
  --ours-root results_track_s_abc --methods adwin page_hinkley kswin ours
```

**RQ3 — Drift adaptation (Table 5):**

```bash
python src/adapt_compare.py --root results_track_s_abc \
  --out results_track_s_abc/adaptation_comparison.csv
```

Compare Non-Adaptive (`ours`) with Drift-Adaptive (`ours__driftadapt`). Both share trained parameters and anomaly decision thresholds.

## 7. Ablation studies

In the order of Section 7 of the manuscript.

### 7.1 Sensitivity to Threshold Tolerance (Figure 3)

Compare tolerances 0.00, 0.01, 0.02, 0.03 and 0.04 using saved Non-Adaptive scores (Exp. A). Thresholds are calibrated on validation only; no retraining is required. The main configuration remains 0.01. At zero tolerance, the highest threshold achieving the best validation F1 is used.

```bash
python src/threshold_tolerance_ablation.py --root results_track_s_abc --include-hdfs-sudden
```

The optional flag also evaluates sudden drift on HDFS, including post-interval FPR. The script must be included in the repository at the indicated path. Outputs: `threshold_tolerance_per_seed.csv` and `threshold_tolerance_summary.csv`. The CSV retains all evaluated tolerances, including 0.005; the figure displays the five main values. Plot mean test F1 and FPR (%).

### 7.2 Effect of Semantic Novelty Filtering (Table 6)

Compare unfiltered and semantic novelty using the same vocabulary strategy per dataset. Main configurations: BGL causal semantic (0.9); HDFS fixed unfiltered; Thunderbird and Spirit causal unfiltered. For the latter three, semantic filtering at 0.8 is an additional ablation.

For the exact manuscript comparison, copy `src/drift_signal_ablation.py` to `src/drift_signal_fixed.py` and replace its `variants` dictionary with:

```python
mode = "fixed" if ds == "HDFS" else "causal"
s_min = 0.9 if ds == "BGL" else 0.8
variants = {"ours": [(mode, s_min)], "novelty": [(mode, None)]}
```

```bash
for DS in BGL HDFS TH_1G SP_150MB_ratio; do
  python src/drift_signal_fixed.py --config config/track_s.yaml \
    --dataset "$DS" --output-root results_ablation_signal_fixed
done
```

Each signal is calibrated independently on unmodified validation data. In Table 6, bold signals denote the main validation-selected configurations, not the best test result. The unrestricted script can select different variants and does not alone reproduce the fixed comparison.

### 7.3 Sensitivity to Drift Window Settings (Table 7 and Figure 4)

Vary recent windows (3, 5, 10, 20), reference windows (25, 50, 100), and persistence (1, 2, 3) separately. Recalibrate on validation; no model retraining.

```bash
for DS in HDFS TH_1G SP_150MB_ratio; do
  python src/drift_window_ablation.py --config config/track_s.yaml --dataset "$DS"
done
```

Output: `results_ablation_window/<dataset>/drift_window_ablation.csv`.

### 7.4 Effect of the Evidence Gate and Supervision Level (Table 8 and Figure 5)

Compare `ours` (gated), `ours__max_event` (ungated), and `ours__window` (window head). Spirit has no reported ungated row. For separately trained window-only scoring, set `training.event_supervision: "off"` in a copied configuration and rerun into a separate directory.

For gate sensitivity, set `scoring.report_taus: [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]` in a copied configuration. Plot mean validation F1 (`threshold_rule=val_f1`, Exp. A), including ungated scoring. HDFS is excluded.

### 7.5 Stability Across Random Seeds (Table 9)

Reuse RQ3's `adaptation_comparison.csv`. Report mean F1 and population standard deviation (`f1_std`, ddof=0) across five seeds for Exp. A/B/C, with and without adaptation.

## 8. Outputs and metrics

- `preflight_audit.json`: partition and integrity checks.
- `results_per_seed.csv`, `results_summary.csv`: anomaly metrics.
- `drift_results_summary.csv`, `drift_baselines.csv`: detection success, delay, false alarms.
- `adaptation_comparison.csv`: adaptation comparison.
- `val_predictions_*.csv`, `test_predictions_*.csv`: labels and scores for post-training analysis.

Average anomaly metrics independently over five seeds, then over the four datasets. AP is average precision (`auprc` in CSV). Report drift detection success over eight scenarios (four datasets × two drift types), delay in windows, and FA/1000 (all of A; before onset for B/C). Count each alarm-positive window once. Alarms within the detection interval count as detections, without independently establishing causation.

For verification, Tables 2–5 report the main results: mean anomaly F1 = 0.974; drift detected in 7/8 scenarios, with delays of 2/5 on HDFS and 1/1 on both Thunderbird and Spirit (sudden/gradual). BGL sudden drift is missed and gradual drift has a delay of 30,925 windows. On HDFS, adaptation restores F1 to 0.927 under both drift scenarios.

Archive the exact source subsets, partition assignments and audit manifests, configurations, source-code revision, and per-seed result files alongside the release used for submission.

## Citation

Nayef Roqaya and Thorsten Papenbrock. *DRFADLS: Drift-Aware Log Anomaly Detection with Evidence-Gated Language Models.* Manuscript, 2026.
