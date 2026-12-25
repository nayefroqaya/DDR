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

Set `datasets.root` in `config/track_s.yaml` (default: `../datasets`). Each configured dataset folder must contain the prepared event-level DataFrames `train_df.pkl`, `val_df.pkl`, and `test_df.pkl`. Exact reproduction requires the original prepared partitions or equivalent preprocessing and split manifests, not just the raw datasets.

- Common chronological train/validation/test partitions: 60%/10%/30% target ratio. Drain parsing precedes partitioning; template extraction is not strictly causal.
- Model fitting uses training data; checkpoint selection and calibration use validation data. A common evidence threshold of 0.8 applies to all datasets with event-level supervision. Threshold design was informed by analysis that included inspection of the BGL test stream.
- Test labels are used for controlled scenario generation and evaluation, not operational decisions.
- Anomaly detection results are averaged over five seeds (0–4); controlled drift generation uses seed 42.

| Experiment | Scenario |
|---|---|
| A | Original stream without injected drift |
| B | Sudden prefix-based modification of eligible normal messages from 30% of the stream |
| C | Gradual modification over the 30%–80% transition |

The scenario generator (`src/controlled_scenarios.py`) preserves sequence identities and anomaly labels. Detection intervals begin at the first modified window: 20 windows for B, and until the scheduled transition end for C.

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
5. Label-free drift detection using temporal novelty with optional semantic filtering. The default configuration uses five recent windows, 50 reference windows, and two consecutive threshold exceedances to trigger a drift alarm (see `config/track_s.yaml` and Section 7.2).
6. Alarm-triggered semantic reassignment without retraining or additional operational labels.

Event-level annotations are used where available for DRFADLS, while the baseline models use window-level labels or normal-only training.

### Source code

| File | Purpose |
|---|---|
| `src/data.py`, `src/features.py` | Data processing, embeddings, similarity, run compression |
| `src/models.py` | Sequence model and prediction heads |
| `src/drift.py` | Novelty monitoring and adaptation |
| `src/run.py` | Training, validation, inference and evaluation |
| `config/track_s.yaml` | All model settings, thresholds, seeds and dataset paths |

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

The baselines are reimplemented under the common evaluation protocol, rather than executed from unmodified external repositories. Model-specific settings and implementation differences are documented in `Drift_Baselines/config_baselines.yaml` and `Drift_Baselines/README.md`.

**Our baseline code:** `Drift_Baselines/bl_models.py`, `Drift_Baselines/encoders.py`, `Drift_Baselines/run_baselines.py`.

```bash
python Drift_Baselines/run_baselines.py --dataset all \
  --methods deeplog logrobust neurallog logformer \
  --experiments A B C --no-drift --output-root results_baselines
```

Use the specified runner rather than the simplified reference models in `src/run.py`.

## 5. Drift detection baselines

| Detector | Publications and recent use | Reference implementation |
|---|---|---|
| ADWIN | [Bifet and Gavaldà, 2007](https://doi.org/10.1137/1.9781611972771.42); also evaluated by [Karolczak and Stefanowski, 2026](https://doi.org/10.1016/j.inffus.2025.103602). | [River ADWIN](https://github.com/online-ml/river/blob/main/river/drift/adwin.py) |
| Page–Hinkley | [Page, 1954](https://doi.org/10.1093/biomet/41.1-2.100), [Hinkley, 1971](https://doi.org/10.1093/biomet/58.3.509). Used as an experimental comparison baseline in Karolczak and Stefanowski (2026), [Explaining Data Changes with Prototypes: A Measure-Driven Approach](https://doi.org/10.1016/j.inffus.2025.103602), *Information Fusion*. | [River Page–Hinkley](https://github.com/online-ml/river/blob/main/river/drift/page_hinkley.py) |
| KSWIN | [Raab et al., 2020](https://doi.org/10.1016/j.neucom.2019.11.111); also evaluated by [Kahraman, 2026](https://doi.org/10.54569/aair.2093518). | [River KSWIN](https://github.com/online-ml/river/blob/main/river/drift/kswin.py) |

**Recent comparative study:** Kahraman (2026), [The Effect of Concept Drift Type on the Performance of Drift Detection Algorithms: An Experimental Study on Synthetic Streams](https://doi.org/10.54569/aair.2093518), *Advances in Artificial Intelligence Research*, evaluates all three selected detectors using detection delay, missed drift rate, and false alarms. Oliveira and Silva (2026), [Two-Phase Drift Monitoring and Automatic Retraining (TPDM-AR) for Electric Load Forecasting](https://doi.org/10.1016/j.mex.2026.103966), *MethodsX*, also use all three for drift monitoring.

All three are reproduced in Python using their published principles and River as a reference. River is not required. Our ADWIN uses bounded explicit window-cut testing rather than histogram compression. All detectors use the same candidate novelty signals, chronological replay, and validation selection protocol; selected signals may differ.

**Our drift baseline code:** `Drift_Baselines/drift_baselines.py` and `Drift_Baselines/config_baselines.yaml`.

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

The four studies below follow Section 7 of the manuscript.

### 7.1. Effect of the Evidence Gate and Supervision Level (Table 6, Figure 3)

Compare window-only training, the window head of the jointly trained model, ungated maximum-event scoring, and evidence-gated scoring. Use BGL, Thunderbird, and Spirit under Exp. A/B/C, without adaptation; HDFS is excluded because it has block-level supervision only.

- Use the `ours`, `ours__window`, and `ours__max_event` rows from `src/run.py` for the gated, window-head, and ungated configurations reported in Table 6 (the ungated row is not reported for Spirit).
- For window-only training, copy `config/track_s.yaml` to `config/window_only.yaml`, set `training.event_supervision: "off"`, and run separately with a distinct output directory.
- For Figure 3, include `0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0` in `scoring.report_taus` in a copied configuration. Use the validation F1 (`val_f1`) under `threshold_rule=val_f1` for Exp. A, averaged over seeds 0–4; include the ungated score. Do not plot test F1.

### 7.2. Sensitivity to Drift Window Settings (Table 7, Figure 4)

Vary one parameter at a time: recent block (3, 5, 10, 20), reference block (25, 50, 100), or persistence (1, 2, 3). Select the signal and calibrate the threshold on validation for each configuration. No model retraining is required.

```bash
for DS in HDFS TH_1G SP_150MB_ratio; do
  python src/drift_window_ablation.py --config config/track_s.yaml --dataset "$DS"
done
```

Use the detection delays for Exp. B/C and false drift alarms per 1,000 windows for Exp. A. Output: `results_ablation_window/<dataset>/drift_window_ablation.csv`.

### 7.3. Stability Across Random Seeds (Table 8)

Compare anomaly-class mean F1 and standard deviation across seeds 0–4 for Exp. A/B/C, without and with adaptation, using the conservative threshold rule. Reuse the main experiment results.

```bash
python src/adapt_compare.py --root results_track_s_abc \
  --rule val_f1_conservative --out results_track_s_abc/adaptation_comparison.csv
```

Use the `f1` and `f1_std` columns for the two adaptation configurations. The script computes standard deviation across the five individual seed results (population SD, `ddof=0`).

### 7.4. Effect of Semantic Novelty Filtering (Table 9)

Compare unfiltered and semantically filtered drift signals with the same vocabulary strategy and independently calibrated alarm thresholds. The main validation-selected signals are causal semantic (0.9) on BGL, fixed unfiltered on HDFS, and causal unfiltered on Thunderbird and Spirit. The additional semantic configurations (0.8) on the latter three datasets are ablations only.

```bash
for DS in BGL HDFS TH_1G SP_150MB_ratio; do
  python src/drift_signal_ablation.py --config config/track_s.yaml --dataset "$DS"
done
```

To reproduce Table 9's fixed signal pairs, copy the signal-ablation script and replace its `variants` dictionary with:

```python
mode = "fixed" if ds == "HDFS" else "causal"
s_min = 0.9 if ds == "BGL" else 0.8
variants = {"ours": [(mode, s_min)], "novelty": [(mode, None)]}
```

Run the modified copy with the same arguments and a separate output directory. The unrestricted script alone does not reproduce these fixed rows.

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
