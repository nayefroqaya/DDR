# DRFADLS: Drift-Aware Log Anomaly Detection with Evidence-Gated Language Models

Research code for supervised log anomaly detection, label-free drift detection, and semantic adaptation without model retraining. The repository includes DRFADLS, four anomaly detection baselines, and three drift detection baselines.

## 1. Installation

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

All commands below are run from this project directory. Pretrained encoders require downloaded weights or a local cache. Experiments use Ubuntu Linux and an NVIDIA A10 GPU (24 GB).

Verify the installation with synthetic data:

```bash
python tests/test_synthetic.py
python Drift_Baselines/tests/test_baselines.py
```

## 2. Datasets and evaluation protocol

| Dataset | Configuration ID | Sequence construction |
|---|---|---|
| BGL | `BGL` | Up to 120 events per node |
| HDFS | `HDFS` | Original block sessions |
| Thunderbird (1 GB) | `TH_1G` | Up to 120 consecutive events |
| Spirit (150 MB) | `SP_150MB_ratio` | Up to 120 consecutive events |

**Data sources:** [LogHub](https://github.com/logpai/loghub) (BGL, HDFS, Thunderbird) and [Computer Failure Data Repository](https://www.usenix.org/cfdr-data) (Spirit).

Set `datasets.root` in [config/track_s.yaml](config/track_s.yaml) (default: `../datasets`). Each configured dataset folder must contain the prepared event-level DataFrames `train_df.pkl`, `val_df.pkl`, and `test_df.pkl`. Exact reproduction requires the original prepared partitions or equivalent preprocessing and split manifests, not just the raw datasets.

- Common chronological train/validation/test partitions: 60%/10%/30% target ratio. Drain parsing precedes partitioning; template extraction is not strictly causal.
- Training uses training data; checkpoint selection and calibration use validation data. The common evidence threshold (0.8) was informed by analysis on BGL, whose test stream was inspected during design.
- Test labels are used for controlled scenario generation and evaluation, not operational decisions.
- Anomaly detection results are averaged over five seeds (0–4); controlled drift generation uses seed 42.

| Experiment | Scenario |
|---|---|
| A | Original stream without injected drift |
| B | Sudden prefix-based modification of eligible normal messages from 30% of the stream |
| C | Gradual modification over the 30%–80% transition |

The [scenario generator](src/controlled_scenarios.py) preserves sequence identities and anomaly labels. Detection intervals begin at the first modified window: 20 windows for B, and until the scheduled transition end for C.

**Leakage audit:**

```bash
python src/run.py --config config/track_s.yaml --dataset all --stage check
```

## 3. Our approach: DRFADLS

The framework has six stages:

1. Log preprocessing and sequence construction.
2. Semantic representation using frozen [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
3. Run compression and Transformer-based sequence modeling.
4. Evidence-gated anomaly scoring (cosine threshold 0.8); HDFS uses window-level scoring only.
5. Label-free drift detection using temporal novelty with optional semantic filtering (recent/reference/persistence = 5/50/2).
6. Alarm-triggered semantic reassignment without retraining or additional operational labels.

Event-level annotations are used where available for DRFADLS, while the baseline models use window-level labels or normal-only training.

### Source code

| File | Purpose |
|---|---|
| [src/data.py](src/data.py), [src/features.py](src/features.py) | Data processing, embeddings, similarity, run compression |
| [src/models.py](src/models.py) | Sequence model and prediction heads |
| [src/drift.py](src/drift.py) | Novelty monitoring and adaptation |
| [src/run.py](src/run.py) | Training, validation, inference and evaluation |
| [config/track_s.yaml](config/track_s.yaml) | All model settings, thresholds, seeds and dataset paths |

### Run the proposed method

```bash
bash run_ours_abc.sh
```

Runs all datasets, seeds and scenarios; saves results to `results_track_s_abc/`. Single-dataset example:

```bash
python src/run.py --config config/track_s.yaml --dataset HDFS \
  --stage run --methods ours --experiments A B C \
  --output-root results_track_s_abc
```

## 4. Log anomaly detection baselines

| Method | Training setting | Paper | Reference implementation |
|---|---|---|---|
| DeepLog | Normal-only; labeled validation for threshold selection | [CCS 2017](https://doi.org/10.1145/3133956.3134015) | [LogADEmpirical](https://github.com/LogIntelligence/LogADEmpirical) |
| LogRobust | Supervised | [ESEC/FSE 2019](https://doi.org/10.1145/3338906.3338931) | [LogADEmpirical](https://github.com/LogIntelligence/LogADEmpirical) |
| NeuralLog | Supervised, raw-message representations | [ASE 2021](https://doi.org/10.1109/ASE51524.2021.9678773) | [NeuralLog](https://github.com/LogIntelligence/NeuralLog) |
| LogFormer | Supervised source pretraining and target tuning | [AAAI 2024](https://doi.org/10.1609/aaai.v38i1.27764) | [LogFormer](https://github.com/HC-Guo/LogFormer) |

The baselines are reimplemented under the common evaluation protocol, rather than executed from unmodified external repositories. Model-specific settings and implementation differences are documented in [baseline configuration](Drift_Baselines/config_baselines.yaml) and [baseline README](Drift_Baselines/README.md).

**Our baseline code:** [models](Drift_Baselines/bl_models.py), [encoders](Drift_Baselines/encoders.py), [runner](Drift_Baselines/run_baselines.py).

```bash
python Drift_Baselines/run_baselines.py --dataset all \
  --methods deeplog logrobust neurallog logformer \
  --experiments A B C --no-drift --output-root results_baselines
```

Use the specified runner rather than the simplified reference models in `src/run.py`.

## 5. Drift detection baselines

| Detector | Original publication | Reference implementation |
|---|---|---|
| ADWIN | [Bifet and Gavaldà, 2007](https://doi.org/10.1137/1.9781611972771.42) | [River ADWIN](https://github.com/online-ml/river/blob/main/river/drift/adwin.py) |
| Page–Hinkley | [Page, 1954](https://doi.org/10.1093/biomet/41.1-2.100), [Hinkley, 1971](https://doi.org/10.1093/biomet/58.3.509) | [River Page–Hinkley](https://github.com/online-ml/river/blob/main/river/drift/page_hinkley.py) |
| KSWIN | [Raab et al., 2020](https://doi.org/10.1016/j.neucom.2019.11.111) | [River KSWIN](https://github.com/online-ml/river/blob/main/river/drift/kswin.py) |

All three are reproduced in Python using their published principles and River as a reference. River is not required. Our ADWIN uses bounded explicit window-cut testing rather than histogram compression. All detectors use the same candidate novelty signals, chronological replay, and validation selection protocol; selected signals may differ.

**Our drift baseline code:** [drift_baselines.py](Drift_Baselines/drift_baselines.py) and [config_baselines.yaml](Drift_Baselines/config_baselines.yaml).

```bash
python Drift_Baselines/run_baselines.py --dataset all --drift-only \
  --detectors adwin page_hinkley kswin --experiments A B C \
  --output-root results_driftdet
```

## 6. Reproducing the results

After running Sections 3–5, use these commands.

**RQ1 — Anomaly detection (Experiment A):**

```bash
python Drift_Baselines/show_results.py --root results_baselines \
  --ours-root results_track_s_abc --rule conservative_thr \
  --out results_baselines/ALL_BASELINES.csv
```

Use the `ours__driftadapt` row for DRFADLS.

**RQ2 — Drift detection (Experiments A/B/C):**

```bash
python Drift_Baselines/show_results.py --root results_driftdet \
  --ours-root results_track_s_abc --methods adwin page_hinkley kswin ours
```

**RQ3 — Drift adaptation:**

```bash
python src/adapt_compare.py --root results_track_s_abc \
  --out results_track_s_abc/adaptation_comparison.csv
```

These comparisons reuse the trained models; Non-Adaptive (`ours`) and Drift-Adaptive (`ours__driftadapt`) share model parameters and anomaly decision thresholds.

## 7. Ablation studies

The ablations assess the individual components of DRFADLS and their sensitivity to configuration settings.

| Study | Purpose | Implementation |
|---|---|---|
| Evidence gate and supervision level | Compare gated, ungated and window-only models | [run.py](src/run.py) |
| Similarity threshold sensitivity | Assess the impact of the evidence threshold | [run.py](src/run.py) |
| Scoring and threshold rule | Compare anomaly scoring and threshold selection | [run.py](src/run.py) |
| Drift window settings | Vary recent block, reference block and persistence | [drift_window_ablation.py](src/drift_window_ablation.py) |
| Semantic novelty filtering | Compare unfiltered and semantically filtered drift signals | [drift_signal_ablation.py](src/drift_signal_ablation.py) |

**Anomaly detection ablations:** use the scoring variants and `scoring.report_taus` in the main configuration. For window-only supervision, copy the configuration to `config/window_only.yaml`, set `training.event_supervision: "off"`, and run separately. For validation-only threshold sensitivity, report `val_f1` under `threshold_rule=val_f1`, not test F1.

**Drift detection ablations:** Run the drift ablation utilities independently of anomaly-model training:

```bash
for DS in BGL HDFS TH_1G SP_150MB_ratio; do
  python src/drift_window_ablation.py --config config/track_s.yaml --dataset "$DS"
  python src/drift_signal_ablation.py --config config/track_s.yaml --dataset "$DS"
done
```

For the manuscript's additional fixed-filtering comparisons, the default signal search must be restricted in a copy of the signal-ablation script. Replace its `variants` dictionary with:

```python
mode = "fixed" if ds == "HDFS" else "causal"
s_min = 0.9 if ds == "BGL" else 0.8
variants = {"ours": [(mode, s_min)], "novelty": [(mode, None)]}
```

Calibrate both signals independently on validation. The unrestricted script alone does not reproduce these fixed rows.

## 8. Result files

| Output | Contents |
|---|---|
| `preflight_audit.json` | Data integrity and partition checks |
| `results_per_seed.csv`, `results_summary.csv` | Anomaly detection metrics |
| `drift_results_summary.csv`, `drift_baselines.csv` | Drift success, delay and false alarms |
| `adaptation_comparison.csv` | Paired adaptation results |
| `test_predictions_*.csv` | Per-sequence predictions and scores |

Anomaly metrics: precision, recall, F1 and AP (CSV column `auprc`, scikit-learn average precision). Metrics are averaged independently over seeds, then across datasets.

Drift metrics: detection success, delay in windows, and false alarms per 1,000 windows (all of A; before onset for B/C). Each alarm-positive window counts once. An alarm within the prescribed detection interval counts as a detection; its cause is not independently established.

## 9. Citation

Nayef Roqaya and Thorsten Papenbrock. *DRFADLS: Drift-Aware Log Anomaly Detection with Evidence-Gated Language Models.* Manuscript, 2026.

Repository: [github.com/nayefroqaya/DDR](https://github.com/nayefroqaya/DDR)
