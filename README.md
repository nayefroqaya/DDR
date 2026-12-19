# DRFADLS: Drift-Aware Log Anomaly Detection with Evidence-Gated Language Models

DRFADLS integrates supervised log anomaly detection, label-free drift monitoring, and semantic adaptation. The anomaly model is trained on historical data and remains fixed during chronological stream replay. Drift detection and adaptation require no additional operational labels or model retraining. The experiments simulate sequential monitoring in an offline environment.

## 1. Method overview

A frozen sentence encoder (MiniLM, `all-MiniLM-L6-v2`) embeds log messages. Cosine similarity to the nearest training message provides semantic evidence for anomaly scoring and message reassignment, and can optionally refine the drift signal.

| Stage | Description |
|---|---|
| 1. Log Preprocessing | Load Drain-parsed log events, mask variable fields, and group events into windows or HDFS block sessions. |
| 2. Semantic Representation | Embed distinct messages using frozen MiniLM. Compute cosine similarity to training messages. |
| 3. Sequence Modeling | Compress consecutive identical messages into runs. A Transformer processes semantic, repetition, temporal, and positional information using available event- and window-level labels. |
| 4. Anomaly Scoring | Where event-level supervision is available, retain only run predictions whose evidence score is at least 0.8 for max-event scoring. Runs below the threshold may still influence contextual representations. HDFS uses the window head directly. |
| 5. Drift Detection | Monitor unfiltered novelty or novelty filtered by minimum semantic similarity. Compare the recent 5-window mean with the preceding 50-window mean; raise an alarm after two consecutive threshold exceedances. |
| 6. Drift Adaptation | When adaptation is enabled, starting with the first drift alarm, map unfamiliar retained run identities to their nearest training messages if similarity meets or exceeds the selected mapping threshold. Retain the same model parameters, repetition counts, temporal information, and anomaly threshold. |

The evidence threshold is selected on BGL, the development dataset, and applied unchanged to Thunderbird and Spirit. Drift signal selection and adaptation configuration use controlled validation scenarios; anomaly and drift thresholds use unmodified validation data. No test labels are used for operational decisions.

The proposed model uses a three-layer Transformer with six attention heads, hidden dimension 192, dropout 0.1, and up to 128 compressed runs. Main training settings: AdamW, learning rate 5e-4, weight decay 1e-4, batch size 256, gradient clipping at 5.0, up to 30 epochs, cosine learning-rate schedule, and early stopping on validation AP with patience 5. Event and window loss weights are equal when both forms of supervision are available. See `config/track_s.yaml`.

## 2. Installation

Run commands from the project directory containing `src/`, `config/`, and `Drift_Baselines/`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r Drift_Baselines/requirements.txt
export PY=python
```

A GPU is recommended for the real-data experiments, especially NeuralLog and LogFormer. The experiments reported in the paper use Ubuntu Linux, an AMD EPYC 7513 CPU (32 cores), and an NVIDIA A10 GPU (24 GB VRAM). The baseline drift detectors are self-contained Python implementations; River is not required.

Download pretrained baseline assets once:

```bash
bash Drift_Baselines/download_assets.sh
python -c 'from sentence_transformers import SentenceTransformer; SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")'
```

On offline compute nodes, use a previously populated model cache or local model directories. Set `encoder.name` in `config/track_s.yaml` and the relevant pretrained model paths in `Drift_Baselines/config_baselines.yaml` as necessary.

Synthetic-data smoke tests (do not reproduce the real-data results):

```bash
python tests/test_synthetic.py
python Drift_Baselines/tests/test_baselines.py
```

## 3. Datasets and experimental protocol

BGL, HDFS, and Thunderbird are available from [Loghub](https://github.com/logpai/loghub) (Zhu et al., ISSRE 2023, [paper](https://doi.org/10.1109/ISSRE59848.2023.00071)). Spirit is available from the [USENIX Computer Failure Data Repository (CFDR)](https://www.usenix.org/cfdr-data) (Oliner and Stearley, DSN 2007, [paper](https://doi.org/10.1109/DSN.2007.103)).

| Paper name | Configuration name | Subset / sequence unit |
|---|---|---|
| BGL | `BGL` | 708.7 MB; up to 120 consecutive events per node |
| HDFS | `HDFS` | 1.47 GB; original block sessions |
| Thunderbird (TH_a) | `TH_1G` | 1 GB; up to 120 consecutive events |
| Spirit (SP_a) | `SP_150MB_ratio` | 150 MB; up to 120 consecutive events |

For datasets with event-level labels, a window is anomalous if at least one event is anomalous. HDFS has only block-level labels. The evidence gate is therefore not applied to HDFS.

### 3.1 Chronological partitioning and data utilization

All methods use the same prepared train/validation/test data (60%/10%/30%). Drain parsing is performed before partitioning. Thus, these experiments establish chronological model evaluation, not strictly causal template extraction.

| Partition | Purpose |
|---|---|
| Training | Fit model parameters, construct the training-message reference vocabulary, and estimate feature statistics. |
| Validation | Select checkpoints and anomaly thresholds; calibrate drift sensitivity on the unmodified stream; select drift signals and adaptation settings using controlled B/C variants. Replay the unmodified validation stream as initial context for test-time monitoring. |
| Test | Evaluate the frozen model and selected configurations. Ground-truth labels are used by the controlled drift generator and evaluation metrics, not by the detector during stream replay. |

The leakage audit checks disjoint sequence identifiers and, when available, source-row overlap and event ordering. With strict event-order auditing enabled, overlapping event-order ranges cause failure. Audit results and dataset counts are recorded in `preflight_audit.json`. These checks do not remove the limitation of parsing before partitioning.

### 3.2 Expected input layout

The runners consume prepared, trusted pandas DataFrames (one row per log event), rather than generating the chronological partitions from raw logs. Exact reconstruction of the paper requires the corresponding prepared splits (or the preprocessing script and split manifests, with the original subset selections):

```text
datasets/
  BGL/BGL_Chrono_Node_W120/{train_df,val_df,test_df}.pkl
  HDFS/4_HDFS_Chrono_Cleaned/{train_df,val_df,test_df}.pkl
  TH_1G/2_TH_1G_Chrono_Splitted_Datasets/{train_df,val_df,test_df}.pkl
  SP_150MB_ratio/2_SP_150MB_ratio_Chrono_Splitted_Datasets/{train_df,val_df,test_df}.pkl
```

Column names are configured under `columns` in `config/track_s.yaml`: `Node_block_id`, `EventTemplate`, `Content`, `_ParsedTimestamp`, `BinaryLabel`, `EventBinaryLabel` (where available), `EventOrder`, and `SourceRowId`. The latter two are needed for controlled drift generation and the corresponding provenance checks.

Use `datasets.root` in the shared configuration to set the data location for both the proposed method and baselines. Its default is `../datasets`. The proposed-method CLI also accepts `--dataset-root /abs/path/to/datasets`.

### 3.3 Controlled drift scenarios

The same generator, `src/controlled_scenarios.py`, creates validation and test variants independently with seed 42. The prefix is `Service activity: ` (including its trailing space). The original window IDs, timestamps, order, and anomaly labels are preserved. Anomalous sequences and ineligible events (including shared source rows and events before the causal boundary) remain unchanged. Available template and raw-text fields are modified consistently.

| Scenario | Definition |
|---|---|
| A (Original) | Original chronological stream, without injected drift. |
| B (Sudden) | Eligible normal messages are modified from the scheduled change point at 30% of the stream. |
| C (Gradual) | The probability of modifying an eligible normal sequence increases linearly from 30% to 80% of the stream, reaching one at the end of the transition. |

Actual onset is the first modified window in completion order. The sudden-drift detection interval consists of 20 windows beginning at actual onset; the gradual-drift interval extends from actual onset to the scheduled transition end. The same trained model and anomaly threshold are used across A/B/C.

## 4. Baseline implementations and configurations

The reported anomaly-detection baselines are **DeepLog, LogRobust, NeuralLog, and LogFormer**. The drift-detection baselines are **ADWIN, Page–Hinkley, and KSWIN**. They are reimplementations in the shared experimental framework, based on the published architectures and available reference implementations; they are not unmodified executions of every original author's repository.

### 4.1 Code and configuration locations

| File | Purpose |
|---|---|
| `config/track_s.yaml` | Shared data paths, column definitions, splits, controlled drift, and DRFADLS settings |
| `Drift_Baselines/config_baselines.yaml` | Baseline architectures, optimizers, training budgets, pretrained assets, source-system assignments, seeds, and drift-detector parameter grids |
| `Drift_Baselines/bl_models.py` | DeepLog, LogRobust, NeuralLog, and LogFormer architectures |
| `Drift_Baselines/encoders.py` | Frozen BERT, sentence encoder, and FastText/TF-IDF representations |
| `Drift_Baselines/common.py` | Shared sequence loading, leakage auditing, scenario construction, and input formatting |
| `Drift_Baselines/run_baselines.py` | Baseline training, checkpoint selection, calibration, prediction, and output writing |
| `Drift_Baselines/drift_baselines.py` | Self-contained Python drift detectors, sensitivity calibration, and signal selection |
| `Drift_Baselines/show_results.py` | Result aggregation and table generation |
| `Drift_Baselines/README.md` | Detailed reproduction notes and implementation differences |

Use the above baseline runner for the reported comparisons. The additional reference models inside `src/run.py` (e.g., count-based classifiers and MiniLM-based LogRobust/LogFormer-style variants) are not the four reported anomaly-detection baselines.

### 4.2 Common anomaly-detection protocol

- Use the same prepared chronological partitions, sequence IDs, labels, and controlled drift scenarios.
- Train each learning-based anomaly model with seeds 0–4. LogFormer's shared source pretraining uses seed 123.
- Use the same validation-based decision-threshold rule for the main comparisons, including DeepLog. This does not imply identical training supervision or model-specific checkpoint selection.
- Freeze model parameters and anomaly thresholds before testing. No checkpoint is selected using test performance.
- Preserve the original HDFS block labels and sequence IDs. Model-specific input truncation is documented below.

### 4.3 Anomaly-detection baseline configurations

| Setting | DeepLog (CCS 2017) | LogRobust (ESEC/FSE 2019) | NeuralLog (ASE 2021) | LogFormer (AAAI 2024) |
|---|---|---|---|---|
| Supervision | Normal-only next-event training; labeled validation for shared threshold | Supervised window labels | Supervised window labels | Supervised source pretraining and target adapter tuning |
| Input | Masked Drain template IDs | Masked templates, FastText + TF-IDF | Cleaned raw Content | Masked templates, sentence embeddings |
| Representation | One-hot keys | 300-dimensional Common Crawl FastText | Frozen bert-base-uncased, 768-dimensional mean-pooled last-layer embeddings | Frozen distilbert-base-nli-mean-tokens, 768 dimensions |
| Sequence model | 2-layer LSTM, 64 hidden units, history 10 | Attention Bi-LSTM, 2 layers, 128 hidden units | 1 Transformer block, 12 heads, feed-forward dimension 2048, average pooling, dense layer of 32 | 1 Transformer layer, 8 heads, feed-forward dimension 3072, adapter size 64 |
| Dropout | No configured dropout | 0.5 | 0.1 | 0.1 |
| Optimizer | Adam | SGD, momentum 0.9 | AdamW | Adam with OneCycle schedule |
| Learning rate | 1e-3 | 1e-2 | 3e-4 | 5e-5 pretraining; 1e-5 tuning |
| Weight decay | 0 | 1e-4 | 1e-2 for selected weight tensors | 0 |
| Batch size | 1024 | 128 | 256 (micro-batch 64) | 64 |
| Training budget | Up to 100 epochs | 10 epochs | Up to 10 epochs | 5 pretraining epochs; 20 tuning epochs |
| Checkpoint selection | Lowest normal-validation next-event loss; patience 10 | Final epoch | Lowest validation classification loss; patience 5 | Highest target-validation F1 during tuning |
| Additional settings | Original top-g = 9; no cap on normal training pairs by default | Training-only IDF and global vector scaling | 10% warm-up then linear decay; maximum 5 normal training windows per anomalous window when normal class dominates | Gradient clipping 0.5; cached source checkpoint; trainable adapters, layer norms, and classification head during tuning |

The YAML configuration and actual implementation determine the precise executable settings. The DeepLog optimizer budget and LogRobust hidden size/layer count/dropout are reproduction choices where the original papers do not provide all required implementation details. NeuralLog and LogFormer settings follow the reference code as ported to the common PyTorch framework.

### 4.4 Protocol and implementation differences

- **DeepLog:** next-event prediction is trained exclusively on normal training windows. The event vocabulary contains training keys; unseen next-event keys receive the maximum rank. For the shared threshold rule, the window anomaly score is the largest observed next-event rank divided by K+1, where K is the number of training keys. The original top-9 rule is available separately. Although prediction learning uses normal windows only, the main comparison uses labeled validation data for threshold selection.
- **LogRobust:** uses frozen FastText vectors with TF-IDF weighting. IDF is fitted on distinct training messages. A single global scalar, the mean nonzero training-message vector norm, rescales all embeddings. This training-only reproduction adjustment preserves vector direction and relative scale. The model uses a fixed ten-epoch budget.
- **NeuralLog:** reads cleaned raw `Content` rather than the parsed template representation. Training balancing is restricted to training data (at most five normal windows per anomalous window when normal windows dominate; otherwise the anomalous class is subsampled to the normal class size). Gradient accumulation in micro-batches provides an effective batch size of 256. Validation data are chronological rather than randomly sampled from training. Provide the raw Content field in every split: the loader warns and can fall back to templates if raw content is missing, in which case the baseline is no longer parse-free.
- **LogFormer:** pretrains its sequence encoder on **another dataset's training split only**. The source checkpoint is trained once using seed 123 and cached. Target tuning uses seeds 0–4, target training data, and target validation checkpoint selection; no source or target test labels are used during pretraining or tuning. Source classification and embedding tensors are excluded from the transferred checkpoint. During target tuning, adapters, layer normalization parameters, and the classification head are trainable; remaining encoder parameters and message embeddings are frozen.

| LogFormer target | Pretraining source |
|---|---|
| BGL | HDFS |
| TH_1G | HDFS |
| SP_150MB_ratio | HDFS |
| HDFS | BGL |

**Input length.** LogRobust, NeuralLog, and LogFormer use a maximum input length of 120 events in this protocol. For HDFS sessions exceeding that length, LogRobust and LogFormer retain the first 120 events; NeuralLog retains the last 120 and left-pads shorter inputs. DeepLog uses next-event histories of length 10 across the sequence rather than truncating the whole sequence to 120 events. This distinction matters when comparing model input representations.

**Thresholds.** The main comparison uses `conservative_thr` (older name: `val_f1_conservative`): choose the highest validation threshold whose anomaly-class F1 is within 0.01 of the best validation F1. The alternative `max_f1_thr` uses the validation-F1-maximizing threshold. The `original` rule uses each classifier's native rule (probability 0.5 or DeepLog top-g). Test metrics for each rule are calculated on the same test data, not on the validation data.

### 4.5 Drift-detection baseline configurations

The drift detectors operate independently of River, using the same novelty-signal construction, chronological processing order, candidate signal set, and validation selection criteria as DRFADLS. The selected signal and sensitivity parameter may differ between detectors and datasets.

| Detector | Implementation and fixed parameters | Calibrated parameter |
|---|---|---|
| ADWIN (SDM 2007) | Bounded exact cut test, maximum window 5,000, minimum subwindow 5; evaluate at every window. Unlike the histogram-compressed reference algorithm, this implementation explicitly scans candidate splits of the retained window. | Delta grid: 0.002, 0.001, 1e-4, 1e-5, 1e-6, 1e-8, 1e-10 |
| Page–Hinkley | Two-sided cumulative deviation test, delta 0.005, forgetting factor alpha 0.9999, minimum observations 30, reset after alarm. | Lambda = maximum statistic on unmodified validation + 0.02 |
| KSWIN (Neurocomputing 2020) | Sliding window 100, statistic window 30, uniform random sample of 30 older observations, two-sample KS test; alarm if p <= alpha and statistic D > 0.1; fixed random seed 0. | Alpha grid: 0.005, 0.001, 1e-4, 1e-5, 1e-6, 1e-8, 1e-10 |

For ADWIN and KSWIN, select the largest candidate delta or alpha yielding zero alarms on the unmodified validation signal; if none qualifies, use the smallest available candidate. The Page–Hinkley threshold is calibrated using the validation maximum and margin. These parameters are frozen before test replay.

For every detector, the signal search uses the ordered candidates:

1. Causal vocabulary: unfiltered novelty, then semantic novelty with minimum cosine similarities 0.9, 0.8, 0.7, and 0.6.
2. Fixed vocabulary: the same unfiltered and semantic novelty candidates in the same order.

Selection prioritizes the number of detected validation drift events, then the lowest mean detection delay. Remaining ties favor the earliest candidate in the above ordering. The unmodified validation stream is replayed first to initialize each test-time detector. The selected signal mode, similarity threshold, calibrated detector parameter, number of alarms, detection success, delay, and false alarm rate are recorded in `drift_baselines.csv`.

These drift baselines are run once per dataset and scenario. KSWIN uses a fixed RNG seed; the other two detectors have no stochastic training. DRFADLS drift monitoring is also independent of the anomaly model's training seed.

## 5. Running the experiments

Result directories:

| Directory | Contents |
|---|---|
| `results_track_s_abc/<dataset>/` | DRFADLS, experiments A/B/C |
| `results_baselines/<dataset>/` | Four anomaly-detection baselines |
| `results_driftdet/<dataset>/` | Three drift-detection baselines |

### 5.1 Leakage audit

```bash
for DS in TH_1G SP_150MB_ratio HDFS BGL; do
  python src/run.py --config config/track_s.yaml --dataset "$DS" --stage check
done
```

### 5.2 Train and evaluate DRFADLS

```bash
bash run_ours_abc.sh
```

For a single dataset:

```bash
python src/run.py --config config/track_s.yaml --dataset BGL --stage run \
    --methods ours --experiments A B C --output-root results_track_s_abc
```

Seeds 0–4 are the default. Use `--seeds 0` only for a quick check, not for reproduction of the full five-seed results.

### 5.3 RQ1: Anomaly detection effectiveness

Run the four reported anomaly baselines:

```bash
METHODS="deeplog logrobust neurallog logformer" bash Drift_Baselines/run_baselines.sh
```

For a single dataset and method:

```bash
python Drift_Baselines/run_baselines.py --dataset BGL \
    --methods neurallog --experiments A B C --no-drift
```

Generate test-result tables with the main validation-based threshold rule:

```bash
python Drift_Baselines/show_results.py --root results_baselines \
    --ours-root results_track_s_abc --rule conservative_thr \
    --out results_baselines/ALL_BASELINES.csv
```

Use the Drift-Adaptive DRFADLS row (`ours__driftadapt`) and Experiment A for the main RQ1 comparison. Use `--rule original` for alternative baseline-native thresholds.

### 5.4 RQ2: Label-free drift detection

```bash
DRIFT_ONLY=1 bash Drift_Baselines/run_baselines.sh
```

Or for one dataset:

```bash
python Drift_Baselines/run_baselines.py --dataset BGL --drift-only \
    --experiments A B C --output-root results_driftdet
```

Aggregate the drift detector outputs:

```bash
python Drift_Baselines/show_results.py --root results_driftdet \
    --ours-root results_track_s_abc --methods adwin page_hinkley kswin ours
```

### 5.5 RQ3: Drift adaptation

The Non-Adaptive (`ours`) and Drift-Adaptive (`ours__driftadapt`) variants share trained model weights and anomaly decision thresholds for each seed. The latter enables drift monitoring and the validation-selected mapping configuration. No additional model training is needed.

```bash
python src/adapt_compare.py --root results_track_s_abc \
    --out results_track_s_abc/adaptation_comparison.csv
```

### 5.6 Ablations

The main runner reports evidence-gating, scoring-threshold, and ensemble variants in `results_summary.csv`. The final-release experiment instructions include the following drift-signal and window-setting ablation commands. They require the corresponding scripts in the final source tree (earlier snapshots may not include them):

```bash
for DS in TH_1G SP_150MB_ratio HDFS BGL; do
  python src/drift_signal_ablation.py --config config/track_s.yaml --dataset "$DS" \
      --output-root results_ablation_novelty --original-root results_track_s_abc
  python src/drift_window_ablation.py --config config/track_s.yaml --dataset "$DS" \
      --output-root results_ablation_window --original-root results_track_s_abc
done
```

Additional parse-free comparison:

```bash
python src/run.py --config config/track_s.yaml --dataset BGL --stage run \
    --methods ours --message-source content_masked
```

This changes the input message representation and does not replace the main parsed-log results.

## 6. Outputs and metric definitions

| File | Contents |
|---|---|
| `preflight_audit.json` | Leakage checks, dataset counts, and time ranges where available |
| `scenario_generation_metadata.json` | Controlled modifications, scheduled and realized onset, detection interval, and invariant checks (baseline runner) |
| `results_per_seed.csv` | Per-seed and per-experiment test metrics with threshold rules |
| `results_summary.csv` | Aggregated test metrics and number of successful seed runs |
| `drift_results_per_seed.csv`, `drift_results_summary.csv` | DRFADLS drift metrics and selected settings |
| `drift_baselines.csv` | Baseline drift metrics, selected signal and calibrated parameter |
| `classification_report_<method>_seed<k>[_B|_C].txt` | Per-class classification report and confusion matrix |
| `test_predictions_<method>_seed<k>[_B|_C].csv` | Sequence ID, true label, anomaly score, and prediction |
| `val_predictions_<method>_seed<k>.csv` | Validation scores for baseline threshold selection |

**Main metrics:** anomaly-class precision, recall, F1, and average precision (AP). The output column `auprc` is calculated using scikit-learn's `average_precision_score` and is reported as AP in the paper. Additional outputs include FPR, AUROC, macro-F1, normal-class metrics, prevalence, thresholds, accuracy, class support, and confusion matrices where applicable.

Each anomaly metric is computed separately over the complete test stream for each seed, then averaged independently across five seeds. The cross-dataset mean assigns equal weight to all four dataset-level means; it is not obtained by pooling windows. The mean F1 is not recomputed from mean precision and recall. Check `n_seeds` and any `failed_methods.json` before using a result table.

**Drift metrics:**

- Detection (DD): at least one alarm within the prescribed detection interval; otherwise missed.
- Detection rate (DDR): number of detected cases divided by the number of evaluated drift cases. The main comparison has eight cases (four datasets × two drift types).
- Delay: the number of windows from the realized onset to the first alarm inside the detection interval. Zero means the first modified window; missed cases have undefined delay.
- FA/1000: number of drift alarms per 1,000 pre-onset windows for B/C, or per 1,000 windows over the entire original stream for A. An alarm within the evaluation interval is counted operationally as a detection; its underlying cause is not independently verified.
- Post-change FAR (output column `post_change_far`): false-positive rate over normal windows after the defined detection interval, not necessarily after successful adaptation. It is undefined on Experiment A.

## 7. Citation

Nayef Roqaya and Thorsten Papenbrock. *DRFADLS: Drift-Aware Log Anomaly Detection with Evidence-Gated Language Models.* Manuscript, 2026.

When available, cite the final published article and the tagged code release. Cite the original baseline papers and dataset sources when reusing their implementations or data.
