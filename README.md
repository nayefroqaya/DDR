# DRFADLS: Drift-Aware Log Anomaly Detection with Evidence-Gated Language Models

Supervised log anomaly detection, label-free drift monitoring, and adaptation without retraining.

## Workflow

```text
Raw .log files
    ↓ Drain parsing
Structured CSV files
    ↓ Chronological split (60/10/30) and sequence construction
train_df.pkl | val_df.pkl | test_df.pkl
    ↓ Partition audit
DRFADLS + anomaly detection baselines + drift detection baselines
    ↓
RQ1–RQ3 results + five ablation studies
```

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

**Main working directory:** `DDR/temporal_slm_track_s_v1/`. Run all experiments and ablations from this folder.

| Folder (relative to `DDR/`) | Purpose |
|---|---|
| `temporal_slm_track_s_v1/` | Main experimental project |
| `temporal_slm_track_s_v1/src/` | DRFADLS and ablation scripts |
| `temporal_slm_track_s_v1/Drift_Baselines/` | Anomaly and drift detection baselines |
| `datasets/` | Raw logs, CSVs and prepared PKLs |
| `sourceorder_drain_preprocess_v1/` | HDFS, Thunderbird and Spirit preprocessing |
| `temporal_slm_chronological_v4_nodeaware/` | BGL preprocessing |

The main project and prepared PKLs are sufficient for running the existing experiments. The two preprocessing projects are required only to regenerate the PKLs.

Environment: Ubuntu, AMD EPYC 7513 (32 cores), NVIDIA A10 (24 GB).

## 2. Dataset preparation

Sources: [LogHub](https://github.com/logpai/loghub) (BGL, HDFS, Thunderbird) and [CFDR](https://www.usenix.org/cfdr-data) (Spirit).

| Dataset / configuration ID | Sequence unit | PKL folder under `../datasets/` |
|---|---|---|
| BGL / `BGL` | Up to 120 events per node | `BGL/BGL_Chrono_Node_W120` |
| HDFS / `HDFS` | Block session | `HDFS/4_HDFS_Chrono_Cleaned` |
| Thunderbird (1 GB) / `TH_1G` | Up to 120 events | `TH_1G/2_TH_1G_Chrono_Splitted_Datasets` |
| Spirit (150 MB) / `SP_150MB_ratio` | Up to 120 events | `SP_150MB_ratio/2_SP_150MB_ratio_Chrono_Splitted_Datasets` |

### 2.1 Drain parsing

If original PKLs exist, skip to Section 2.3. If original structured CSVs exist, skip to Section 2.2.

Place the exact raw subsets at `../datasets/<ID>/<ID>.log` (e.g., `../datasets/BGL/BGL.log`). Keep the original HDFS `anomaly_label.csv` (or `HDFS_anomaly_label.csv`).

```bash
pip install logparser3 "regex==2022.3.2"
```

[Drain implementation](https://github.com/logpai/logparser/tree/main/logparser/Drain) · [Benchmark settings](https://github.com/logpai/logparser/blob/main/logparser/Drain/benchmark.py)

The example follows LogPAI settings for BGL, HDFS and Thunderbird. Verify Spirit's header before using the syslog format. The original Drain version/settings are not recorded in the DDR archive; reuse the original CSVs for exact reproduction.

```bash
python - <<'PYDRAIN'
from pathlib import Path
from logparser.Drain import LogParser

syslog_format = (
    r"<Label> <Timestamp> <Date> <User> <Month> <Day> "
    r"<Time> <Location> <Component>(\[<PID>\])?: <Content>"
)
ip = r"(\d+\.){3}\d+"
settings = {
    "BGL": (
        "<Label> <Timestamp> <Date> <Node> <Time> "
        "<NodeRepeat> <Type> <Component> <Level> <Content>",
        [r"core\.\d+"],
    ),
    "HDFS": (
        "<Date> <Time> <Pid> <Level> <Component>: <Content>",
        [r"blk_-?\d+", ip + r"(:\d+)?"],
    ),
    "TH_1G": (syslog_format, [ip]),
    "SP_150MB_ratio": (syslog_format, [ip]),  # verify Spirit header first
}

for ds, (fmt, masks) in settings.items():
    folder = Path("../datasets") / ds
    name = f"{ds}.log"
    if (folder / f"{name}_structured.csv").exists():
        print(f"Reuse existing structured CSV: {ds}")
        continue
    if not (folder / name).is_file():
        raise FileNotFoundError(folder / name)
    parser = LogParser(
        log_format=fmt, indir=str(folder), outdir=str(folder),
        depth=4, st=0.5, rex=masks,
    )
    parser.parse(name)
PYDRAIN
```

Output: `<ID>.log_structured.csv` and `<ID>.log_templates.csv`. Check parsed-record counts, message content, timestamps, labels and BGL's node field.

### 2.2 Generate the chronological PKLs

**BGL — node-specific windows**

```bash
(
  cd ../temporal_slm_chronological_v4_nodeaware
  python src/prepare_nodeaware.py \
    --config config/sourceorder_nodeaware_W120.yaml \
    --dataset BGL --stage all
)
```

**HDFS — original block sessions**

```bash
(
  cd ../sourceorder_drain_preprocess_v1
  python src/prepare_hdfs_timestamp_fixed.py \
    --config config/sourceorder_from_drain.yaml \
    --dataset HDFS --stage all \
    --output-dir ../datasets/HDFS/4_HDFS_Chrono_Cleaned
)
```

**Thunderbird and Spirit — global windows**

```bash
(
  cd ../sourceorder_drain_preprocess_v1
  for DS in TH_1G SP_150MB_ratio; do
    python src/prepare_sourceorder_from_drain.py \
      --config config/sourceorder_from_drain.yaml \
      --dataset "$DS" --stage all
  done
)
```

Target split: 60/10/30. Windows are built within each partition. HDFS's timestamp-aware helper excludes blocks with missing timestamps or crossing partition boundaries. Output: `train_df.pkl`, `val_df.pkl`, `test_df.pkl`, and audit manifests.

### 2.3 Audit and experimental protocol

Set `datasets.root` in `config/track_s.yaml` (default: `../datasets`). All methods reuse the same PKLs.

- Training: model fitting, normalization, vocabulary.
- Validation: checkpoint, thresholds, drift signal and adaptation selection.
- Test: fixed model; labels only for characterization, controlled drift generation, and evaluation.
- Seeds: 0–4; drift seed 42. Event-level supervision where available; HDFS uses block labels. Evidence threshold 0.8 is a design choice informed partly by BGL test-stream inspection.
- Drain parsing precedes partitioning; template extraction is not strictly causal.

| Experiment | Scenario |
|---|---|
| A | Original stream, without injected drift |
| B | Sudden prefix modification of eligible normal messages from 30% of the stream |
| C | Gradual prefix modification over the 30%–80% transition |

Only eligible normal sequences receive the prefix `Service activity: `. Labels, IDs, event order and timestamps remain unchanged. B uses a 20-window detection interval; C ends at the transition end. Validation and test scenarios are generated independently.

Check partitions:

```bash
python src/run.py --config config/track_s.yaml --dataset all --stage check
```

## 3. Our approach: DRFADLS

[MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (fixed) → run compression → Transformer → evidence-gated scoring. Temporal novelty monitoring triggers semantic reassignment without retraining.

Gate = 0.8 (event-labeled datasets); anomaly tolerance = 0.01; recent/reference/persistence = 5/50/2. Drift alarm threshold: validation maximum + 0.02. Mapping threshold: selected on validation.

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

Both baseline groups are stored in `temporal_slm_track_s_v1/Drift_Baselines/` and use the same runner. The folder name covers **both anomaly and drift detection baselines**.

| File / option | Purpose |
|---|---|
| `bl_models.py`, `encoders.py` | Anomaly detection models and representations |
| `drift_baselines.py` | Drift detection algorithms |
| `run_baselines.py` | Common runner |
| `--no-drift` | Run anomaly detection baselines only |
| `--drift-only` | Run drift detection baselines only |

| Method | Training | Paper | Reference code |
|---|---|---|---|
| DeepLog | Normal-only | [CCS 2017](https://doi.org/10.1145/3133956.3134015) | [LogADEmpirical](https://github.com/LogIntelligence/LogADEmpirical) |
| LogRobust | Supervised | [ESEC/FSE 2019](https://doi.org/10.1145/3338906.3338931) | [LogADEmpirical](https://github.com/LogIntelligence/LogADEmpirical) |
| NeuralLog | Supervised | [ASE 2021](https://doi.org/10.1109/ASE51524.2021.9678773) | [NeuralLog](https://github.com/LogIntelligence/NeuralLog) |
| LogFormer | Supervised | [AAAI 2024](https://doi.org/10.1609/aaai.v38i1.27764) | [LogFormer](https://github.com/HC-Guo/LogFormer) |

All methods use the same validation-based threshold rule (0.01).

**Code:** `Drift_Baselines/bl_models.py`, `Drift_Baselines/encoders.py`, `Drift_Baselines/run_baselines.py`. See `Drift_Baselines/README.md` and `Drift_Baselines/config_baselines.yaml` for details.

```bash
python Drift_Baselines/run_baselines.py --dataset all \
  --methods deeplog logrobust neurallog logformer \
  --experiments A --no-drift --output-root results_baselines
```

This runs the RQ1 comparison (Exp. A). Use `--experiments A B C` to evaluate these same anomaly detectors on all three scenarios.

## 5. Drift detection baselines

Use the same runner with `--drift-only` for RQ2.

| Detector | Original research | Reference code |
|---|---|---|
| ADWIN | [Bifet and Gavaldà, 2007](https://doi.org/10.1137/1.9781611972771.42) | [River ADWIN](https://github.com/online-ml/river/blob/main/river/drift/adwin.py) |
| Page–Hinkley | [Page, 1954](https://doi.org/10.1093/biomet/41.1-2.100), [Hinkley, 1971](https://doi.org/10.1093/biomet/58.3.509) | [River Page–Hinkley](https://github.com/online-ml/river/blob/main/river/drift/page_hinkley.py) |
| KSWIN | [Raab et al., 2020](https://doi.org/10.1016/j.neucom.2019.11.111) | [River KSWIN](https://github.com/online-ml/river/blob/main/river/drift/kswin.py) |

Recent studies: [Karolczak and Stefanowski (2026), Explaining Data Changes with Prototypes](https://doi.org/10.1016/j.inffus.2025.103602); [Kahraman (2026), The Effect of Concept Drift Type on the Performance of Drift Detection Algorithms](https://doi.org/10.54569/aair.2093518); [Oliveira and Silva (2026), TPDM-AR](https://doi.org/10.1016/j.mex.2026.103966).

Independent Python reproductions using River as reference; no River dependency. ADWIN uses bounded explicit cut testing. All detectors share candidate signals and validation selection (detection success, then mean delay; predefined tie order).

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

### 7.1 Sensitivity to Threshold Tolerance (Figure 3)

Evaluate 0.00–0.04 using saved Non-Adaptive scores; calibrate on validation, no retraining.

```bash
python src/threshold_tolerance_ablation.py --root results_track_s_abc --include-hdfs-sudden
```

Outputs: `threshold_tolerance_per_seed.csv`, `threshold_tolerance_summary.csv`. Includes HDFS sudden drift and post-interval FPR. Include the standalone script at the stated path. The CSV retains 0.005; the figure shows the five main tolerances.

### 7.2 Effect of Semantic Novelty Filtering (Table 6)

Main signals: BGL causal semantic (0.9); HDFS fixed unfiltered; Thunderbird and Spirit causal unfiltered. Additional semantic threshold: 0.8 on HDFS, Thunderbird and Spirit.

Copy `src/drift_signal_ablation.py` to `src/drift_signal_fixed.py`; replace `variants` with:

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

Calibrate each signal independently on validation. Bold signals in Table 6 are validation-selected, not test-selected.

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

For Figure 5, set `scoring.report_taus: [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]` in a copied configuration. Plot mean validation F1 (`threshold_rule=val_f1`, Exp. A), including ungated scoring. HDFS is excluded.

### 7.5 Stability Across Random Seeds (Table 9)

Reuse RQ3's `adaptation_comparison.csv`. Report mean F1 and population standard deviation (`f1_std`, ddof=0) across five seeds for Exp. A/B/C, with and without adaptation.

## 8. Outputs and metrics

- `preflight_audit.json`: partition and integrity checks.
- `results_per_seed.csv`, `results_summary.csv`: anomaly metrics.
- `drift_results_summary.csv`, `drift_baselines.csv`: detection success, delay, false alarms.
- `adaptation_comparison.csv`: adaptation comparison.
- `val_predictions_*.csv`, `test_predictions_*.csv`: labels and scores for post-training analysis.

Report anomaly metrics as seed means, then dataset means; AP = average precision (`auprc` in CSV). Drift rate uses 8 scenarios; FA/1000 counts alarm-positive windows (all A, pre-onset B/C). Alarms within the detection interval count as detections, not proof of causation.

For exact reproduction, retain source subsets, Drain settings, partition manifests, code revision, and per-seed outputs.

## Citation

Nayef Roqaya and Thorsten Papenbrock. *DRFADLS: Drift-Aware Log Anomaly Detection with Evidence-Gated Language Models.* Manuscript, 2026.
