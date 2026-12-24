# DRFADLS: Drift-Aware Log Anomaly Detection with Evidence-Gated Language Models

**Research implementation and reproducibility guide**

DRFADLS addresses log anomaly detection under evolving message formats through supervised anomaly scoring, label-free drift monitoring, and alarm-triggered semantic adaptation. Its evidence gate controls which event predictions can directly determine the anomaly score; semantic message reassignment allows the trained model to handle sufficiently similar reformulations without retraining.

This repository contains the proposed method, four log anomaly detection baselines, three drift detection baselines, and the evaluation utilities for the paper. All experiments use chronological log-stream replay in an offline environment.

## Contents

- [1. Installation and quick start](#1-installation-and-quick-start)
- [2. Datasets and experimental protocol](#2-datasets-and-experimental-protocol)
- [3. Our approach: DRFADLS](#3-our-approach-drfadls)
- [4. Log anomaly detection baselines](#4-log-anomaly-detection-baselines)
- [5. Drift detection baselines](#5-drift-detection-baselines)
- [6. Reproducing the paper experiments](#6-reproducing-the-paper-experiments)
- [7. Outputs and metrics](#7-outputs-and-metrics)
- [8. Citation](#8-citation)

## 1. Installation and quick start

### 1.1 Get the code

Run the following commands from a terminal:

```bash
git clone https://github.com/nayefroqaya/DDR.git
cd DDR/temporal_slm_track_s_v1
```

All subsequent commands assume the working directory contains `src/`, `config/`, and `Drift_Baselines/`. If using an extracted archive, navigate directly to that project directory instead.

| Component | Entry point | Configuration |
|---|---|---|
| Our approach | [src/run.py](src/run.py) | [config/track_s.yaml](config/track_s.yaml) |
| Anomaly detection baselines | [Drift_Baselines/run_baselines.py](Drift_Baselines/run_baselines.py) | [Drift_Baselines/config_baselines.yaml](Drift_Baselines/config_baselines.yaml) |
| Drift detection baselines | [Drift_Baselines/drift_baselines.py](Drift_Baselines/drift_baselines.py) (via the baseline runner) | [Drift_Baselines/config_baselines.yaml](Drift_Baselines/config_baselines.yaml) |

### 1.2 Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r Drift_Baselines/requirements.txt
export PY=python
```

The paper experiments were conducted on Ubuntu Linux with an AMD EPYC 7513 (32 cores) and an NVIDIA A10 GPU (24 GB VRAM). A GPU is recommended for the real-data experiments, especially NeuralLog and LogFormer. River is not required: the drift baselines are implemented in Python inside this repository.

[Download the pretrained baseline assets](Drift_Baselines/download_assets.sh) and populate the MiniLM cache:

```bash
bash Drift_Baselines/download_assets.sh
python -c 'from sentence_transformers import SentenceTransformer; SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")'
```

For offline compute nodes, supply an existing model cache or local model directories. Configure `encoder.name` in the shared YAML and the corresponding asset paths in the baseline YAML if necessary.

### 1.3 Smoke tests

Check the installation without downloading the log datasets:

```bash
python tests/test_synthetic.py
python Drift_Baselines/tests/test_baselines.py
```

These synthetic tests exercise the pipeline; they do not reproduce the numerical results in the paper.

## 2. Datasets and experimental protocol

BGL, HDFS, and Thunderbird are available from [Loghub](https://github.com/logpai/loghub) (Zhu et al., ISSRE 2023, [paper](https://doi.org/10.1109/ISSRE59848.2023.00071)). Spirit is available from the [USENIX Computer Failure Data Repository (CFDR)](https://www.usenix.org/cfdr-data) (Oliner and Stearley, DSN 2007, [paper](https://doi.org/10.1109/DSN.2007.103)).

| Paper name | Configuration name | Subset / sequence unit |
|---|---|---|
| BGL | `BGL` | 708.7 MB; up to 120 consecutive events per node |
| HDFS | `HDFS` | 1.47 GB; original block sessions |
| Thunderbird (TH_a) | `TH_1G` | 1 GB; up to 120 consecutive events |
| Spirit (SP_a) | `SP_150MB_ratio` | 150 MB; up to 120 consecutive events |

For datasets with event-level labels, a window is anomalous if at least one event is anomalous. HDFS has only block-level labels. The evidence gate is therefore not applied to HDFS. HDFS blocks that cross temporal partition boundaries are excluded.

### 2.1 Chronological partitioning and data utilization

All methods use the same prepared chronological train/validation/test partitions (target ratio: 60%/10%/30%). Drain parsing is performed before partitioning. Thus, these experiments establish chronological model evaluation, not strictly causal template extraction.

| Partition | Purpose |
|---|---|
| Training | Fit model parameters, construct the training-message reference vocabulary, and estimate feature statistics. |
| Validation | Select checkpoints and anomaly thresholds; calibrate drift sensitivity on the unmodified stream; select drift signals and adaptation settings using controlled B/C variants. Replay the unmodified validation stream as initial context for test-time monitoring. |
| Test | Evaluate the frozen model and selected configurations. Ground-truth labels are used by the controlled drift generator and evaluation metrics, not by the detector during stream replay. |

The leakage audit checks disjoint sequence identifiers and, when available, source-row overlap and event ordering. With strict event-order auditing enabled, overlapping event-order ranges cause failure. Audit results and dataset counts are recorded in `preflight_audit.json`. These checks do not remove the limitation of parsing before partitioning.

### 2.2 Expected input layout

The runners consume prepared, trusted pandas DataFrames (one row per log event), rather than generating the chronological partitions from raw logs. For exact reproduction, obtain the prepared splits used in the paper (or reconstruct them using the corresponding preprocessing code, original subset selections, and split manifests). The required layout is:

```text
datasets/
  BGL/BGL_Chrono_Node_W120/{train_df,val_df,test_df}.pkl
  HDFS/4_HDFS_Chrono_Cleaned/{train_df,val_df,test_df}.pkl
  TH_1G/2_TH_1G_Chrono_Splitted_Datasets/{train_df,val_df,test_df}.pkl
  SP_150MB_ratio/2_SP_150MB_ratio_Chrono_Splitted_Datasets/{train_df,val_df,test_df}.pkl
```

Column names are configured under `columns` in [config/track_s.yaml](config/track_s.yaml): `Node_block_id`, `EventTemplate`, `Content`, `_ParsedTimestamp`, `BinaryLabel`, `EventBinaryLabel` (where available), `EventOrder`, and `SourceRowId`. The latter two are needed for controlled drift generation and the corresponding provenance checks.

Use `datasets.root` in the [shared configuration](config/track_s.yaml) to set the data location for both the proposed method and baselines. Its default is `../datasets`. The proposed-method CLI also accepts `--dataset-root /abs/path/to/datasets`.

### 2.3 Controlled drift scenarios

The same [scenario generator](src/controlled_scenarios.py) creates validation and test variants independently with seed 42. The prefix is `Service activity: ` (including its trailing space). The original window IDs, timestamps, order, and anomaly labels are preserved. Anomalous sequences and ineligible events (including shared source rows and events before the causal boundary) remain unchanged. Available template and raw-text fields are modified consistently.

| Scenario | Definition |
|---|---|
| A (Original) | Original chronological stream, without injected drift. |
| B (Sudden) | Eligible normal messages are modified from the scheduled change point at 30% of the stream. |
| C (Gradual) | The probability of modifying an eligible normal sequence increases linearly from 30% to 80% of the stream, reaching one at the end of the transition. |

Actual onset is the first modified window in completion order. The sudden-drift detection interval consists of 20 windows beginning at actual onset; the gradual-drift interval extends from actual onset to the scheduled transition end. The same trained model and anomaly threshold are used across A/B/C.

### 2.4 Reproducibility and supervision

The common evidence threshold `tau = 0.8` was informed by analysis on BGL. The BGL test stream was inspected during method design; its results should not be interpreted as a fully blind confirmation of this design choice. The gate setting is applied unchanged to Thunderbird and Spirit; HDFS uses window-level scoring. Automated model fitting, checkpoint selection, anomaly-threshold calibration, drift-signal selection, and adaptation-configuration selection respect the training and validation boundaries described above.

The frozen message encoder also embeds test messages during inference. Ground-truth test labels are used to construct the controlled scenarios and compute evaluation metrics, not to make operational anomaly or drift decisions.

Event-level annotations are available to DRFADLS on BGL, Thunderbird, and Spirit, whereas the learning-based comparison methods use window labels or normal-only training. The supervision-level ablation is therefore important when interpreting the anomaly detection comparison.

## 3. Our approach: DRFADLS

### 3.1 Method architecture

The six stages share a reference vocabulary derived from training messages. A pretrained [all-MiniLM-L6-v2 sentence encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) generates cached 384-dimensional embeddings and remains frozen throughout training and evaluation. Nearest-neighbor cosine similarity supplies the evidence score used by the gate, optional semantic filtering of novelty, and message reassignment.

| Stage | Description |
|---|---|
| 1. Log Preprocessing | Load Drain-parsed log events, mask variable fields, and group events into windows or HDFS block sessions. |
| 2. Semantic Representation | Embed distinct messages using frozen MiniLM. Compute cosine similarity to training messages. |
| 3. Sequence Modeling | Compress consecutive identical messages into runs. A Transformer processes semantic, repetition, temporal, and positional information using available event- and window-level labels. |
| 4. Anomaly Scoring | Where event-level supervision is available, retain only run predictions whose evidence score is at least 0.8 for max-event scoring. Runs below the threshold may still influence contextual representations. HDFS uses the window head directly. |
| 5. Drift Detection | Monitor unfiltered novelty or novelty filtered by minimum semantic similarity. Compare the recent 5-window mean with the preceding 50-window mean; raise an alarm after two consecutive threshold exceedances. |
| 6. Drift Adaptation | When adaptation is enabled, starting with the first drift alarm, map unfamiliar retained run identities to their nearest training messages if similarity meets or exceeds the selected mapping threshold. Retain the same model parameters, repetition counts, temporal information, and anomaly threshold. |

### 3.2 Source code

| File | Role |
|---|---|
| [src/data.py](src/data.py) | Prepared data loading, leakage auditing, message masking, sequence construction |
| [src/features.py](src/features.py) | Message embeddings, nearest-training-message similarity, feature construction and run compression |
| [src/models.py](src/models.py) | Transformer sequence model, event and window heads, training and prediction |
| [src/run.py](src/run.py) | Main experimental runner, scoring rules, validation-based selection, adaptation |
| [src/drift.py](src/drift.py) | Novelty signals, short-window statistic, alarm calibration and drift metrics |
| [src/controlled_scenarios.py](src/controlled_scenarios.py) | Reproducible sudden and gradual drift generation |
| [config/track_s.yaml](config/track_s.yaml) | All model settings, dataset paths, seeds, and experimental parameters |

### 3.3 Main configuration

| Setting | Value |
|---|---|
| Encoder | Frozen MiniLM, 384-dimensional embeddings |
| Sequence encoder | 3 Transformer layers, 6 attention heads, hidden dimension 192, dropout 0.1 |
| Maximum sequence length | 128 compressed runs; first and last 64 retained when longer |
| Training | AdamW, initial learning rate 5e-4, weight decay 1e-4, batch size 256 |
| Training schedule | Cosine learning rate, gradient clipping 5.0, up to 30 epochs |
| Checkpoint | Validation average precision (AP), patience 5 |
| Loss | Weighted BCE; square-root inverse class ratio; equal event and window loss weights where event labels are available |
| Evidence gate | Cosine similarity threshold 0.8; event-level scoring only |
| Drift detector | Recent block 5, reference block 50, persistence 2, calibration margin 0.02 |
| Mapping threshold | 0.7, 0.8, or 0.9, or adaptation disabled; selected on controlled validation streams |
| Training seeds | 0, 1, 2, 3, 4 |

For the anomaly score, the main method excludes explicit novelty features and uses the maximum eligible event prediction where fine-grained labels exist. An event below the gate cannot directly contribute to the maximum but remains in the sequence context. HDFS uses the window head directly.

**Drift signal.** Candidates consist of unfiltered novelty and semantic novelty with minimum cosine similarities 0.9, 0.8, 0.7, or 0.6. A causal vocabulary grows after each window; a fixed vocabulary stays at its reference set. The signal is measured on original events before compression or reassignment.

| Dataset | Main novelty signal | Vocabulary |
|---|---|---|
| BGL | Semantic (minimum similarity 0.9) | Causal |
| HDFS | Unfiltered | Fixed |
| Thunderbird | Unfiltered | Causal |
| Spirit | Unfiltered | Causal |

Select the signal on controlled validation B/C using detection success followed by mean detection delay. Ties favor the earliest candidate (causal unfiltered, causal semantic 0.9/0.8/0.7/0.6, then the corresponding fixed candidates). Calibrate the drift threshold on the original validation stream as its maximum short-window statistic (after warm-up where applicable) plus 0.02. Replay original validation as context before test-time drift monitoring.

**Adaptation.** Starting with the first alarm, eligible unfamiliar retained runs may be reassigned to their nearest training messages. The mapping option is selected on validation B/C, independently for each trained model, using anomaly F1; ties favor no mapping and then the stricter threshold. The same trained model and anomaly decision threshold are retained. Run counts and temporal features are not recomputed.

### 3.4 Run DRFADLS

Run the complete experiment for all four datasets, five training seeds, and scenarios A/B/C:

```bash
bash run_ours_abc.sh
```

The script also aggregates the results and generates the adaptation comparison. Results are saved in `results_track_s_abc/<dataset>/`.

Single-dataset example:

```bash
python src/run.py --config config/track_s.yaml --dataset HDFS --stage run \
  --methods ours --experiments A B C --output-root results_track_s_abc
```

For a quick real-data check, add `--seeds 0` and use a separate output directory, such as `--output-root results_quick_ours`. The paper results use all five seeds.

## 4. Log anomaly detection baselines

Four established methods are reproduced in the shared PyTorch experimental framework. The links below identify the published methods and available external reference implementations. These are **reimplementations under the common evaluation protocol**, not verbatim executions of all original repositories.

### 4.1 Methods and references

| Baseline | Learning setting | Publication | Reference code |
|---|---|---|---|
| DeepLog | Normal-only next-event training; labeled validation for the common threshold | [Du et al., CCS 2017](https://doi.org/10.1145/3133956.3134015) | [LogADEmpirical reproduction](https://github.com/LogIntelligence/LogADEmpirical); [independent DeepLog implementation](https://github.com/Thijsvanede/DeepLog) |
| LogRobust | Supervised window classification | [Zhang et al., ESEC/FSE 2019](https://doi.org/10.1145/3338906.3338931) | [LogADEmpirical reproduction](https://github.com/LogIntelligence/LogADEmpirical) |
| NeuralLog | Supervised window classification | [Le and Zhang, ASE 2021](https://doi.org/10.1109/ASE51524.2021.9678773) | [NeuralLog reference repository](https://github.com/LogIntelligence/NeuralLog) |
| LogFormer | Supervised source pretraining and target adapter tuning | [Guo et al., AAAI 2024](https://doi.org/10.1609/aaai.v38i1.27764) | [LogFormer reference repository](https://github.com/HC-Guo/LogFormer) |

### 4.2 Implementation and configurations

| File | Role |
|---|---|
| [Drift_Baselines/bl_models.py](Drift_Baselines/bl_models.py) | Four baseline architectures |
| [Drift_Baselines/encoders.py](Drift_Baselines/encoders.py) | BERT, sentence encoder, and FastText/TF-IDF representations |
| [Drift_Baselines/common.py](Drift_Baselines/common.py) | Shared data loading, scenario construction, and model input formatting |
| [Drift_Baselines/run_baselines.py](Drift_Baselines/run_baselines.py) | Training, validation, threshold calibration, and test evaluation |
| [Drift_Baselines/config_baselines.yaml](Drift_Baselines/config_baselines.yaml) | Executable hyperparameters, source assignments and seeds |
| [Drift_Baselines/README.md](Drift_Baselines/README.md) | Detailed reproduction notes |

All baselines use the same prepared chronological partitions, sequence IDs, evaluation labels and controlled scenarios. The learning-based models are evaluated over seeds 0–4; LogFormer's shared source pretraining uses seed 123. Anomaly thresholds for the main comparisons follow the same validation-based selection rule. Training supervision and model-specific checkpoint selection remain distinct.

The four reported anomaly baselines must be run through `Drift_Baselines/run_baselines.py`. The additional simplified reference models in `src/run.py` are not the baselines reported in the paper.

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

### 4.3 Protocol and implementation differences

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

### 4.4 Run the anomaly detection baselines

Run only the four anomaly detection baselines, across all datasets and scenarios:

```bash
python Drift_Baselines/run_baselines.py --dataset all \
  --methods deeplog logrobust neurallog logformer \
  --experiments A B C --no-drift --output-root results_baselines
```

For RQ1 alone, use `--experiments A`. For one method and dataset:

```bash
python Drift_Baselines/run_baselines.py --dataset HDFS \
  --methods neurallog --experiments A --no-drift \
  --output-root results_quick_baselines --seeds 0
```

The second command is a one-seed execution check, not the full paper experiment.

## 5. Drift detection baselines

### 5.1 Methods and references

We reproduce the three statistical drift detectors in Python, using their published principles and the River implementations as references. **Neither DRFADLS nor the baseline runner imports River as a drift detection dependency.** This makes it possible to use the same data preparation, per-window signal construction, and validation selection protocol for all four detectors.

| Detector | Publication | Reference implementation |
|---|---|---|
| ADWIN | [Bifet and Gavaldà, SDM 2007](https://doi.org/10.1137/1.9781611972771.42) | [River ADWIN](https://github.com/online-ml/river/blob/main/river/drift/adwin.py) |
| Page–Hinkley | [Page, 1954](https://doi.org/10.1093/biomet/41.1-2.100); [Hinkley, 1971](https://doi.org/10.1093/biomet/58.3.509) | [River Page–Hinkley](https://github.com/online-ml/river/blob/main/river/drift/page_hinkley.py) |
| KSWIN | [Raab et al., Neurocomputing 2020](https://doi.org/10.1016/j.neucom.2019.11.111) | [River KSWIN](https://github.com/online-ml/river/blob/main/river/drift/kswin.py) |

Additional references: [River drift module](https://github.com/online-ml/river/tree/main/river/drift), [River documentation](https://riverml.xyz/latest/api/overview/), and [River paper, JMLR 2021](https://jmlr.org/papers/v22/20-1380.html).

### 5.2 Implementation and configurations

- [Drift_Baselines/drift_baselines.py](Drift_Baselines/drift_baselines.py): detector implementations, sensitivity calibration, signal selection and evaluation.
- [Drift_Baselines/config_baselines.yaml](Drift_Baselines/config_baselines.yaml): detector parameters and candidate grids.
- [src/drift.py](src/drift.py): shared novelty signal construction and metric definitions.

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

### 5.3 Run the drift detection baselines

No anomaly model retraining is required.

```bash
python Drift_Baselines/run_baselines.py --dataset all --drift-only \
  --detectors adwin page_hinkley kswin --experiments A B C \
  --output-root results_driftdet
```

Equivalent shell entry point:

```bash
DRIFT_ONLY=1 bash Drift_Baselines/run_baselines.sh
```

The drift comparisons use the same candidate signal definitions and selection protocol, but individual detectors may select different candidates on validation streams. Therefore, the comparison is not necessarily a comparison of decision rules on an identical selected signal.

## 6. Reproducing the paper experiments

### 6.1 Verify the data

Run the leakage audit before training:

```bash
python src/run.py --config config/track_s.yaml --dataset all --stage check
```

Check the output for every dataset, including sequence-ID overlap, source-row overlap and event ordering where the required metadata are available.

### 6.2 RQ1 — Anomaly detection

Run Sections 3.4 and 4.4. Use Experiment A and generate the comparative results:

```bash
python Drift_Baselines/show_results.py --root results_baselines \
  --ours-root results_track_s_abc --rule conservative_thr \
  --out results_baselines/ALL_BASELINES.csv
```

Use the `ours__driftadapt` row for the main comparison and the metrics for Experiment A. Drift monitoring remains enabled on the original stream, even though no artificial drift is introduced. Use `--rule original` when evaluating baseline-native thresholds instead of the shared main rule.

### 6.3 RQ2 — Drift detection

Run Sections 3.4 and 5.3, then compare the four detectors:

```bash
python Drift_Baselines/show_results.py --root results_driftdet \
  --ours-root results_track_s_abc --methods adwin page_hinkley kswin ours
```

Experiments B/C provide detection success and delay. Experiment A and the pre-change portions of B/C provide the false drift alarm rates.

### 6.4 RQ3 — Drift adaptation

The main runner evaluates the Non-Adaptive (`ours`) and Drift-Adaptive (`ours__driftadapt`) variants with the same trained model and anomaly threshold. Extract their paired comparison without additional training:

```bash
python src/adapt_compare.py --root results_track_s_abc \
  --out results_track_s_abc/adaptation_comparison.csv
```

### 6.5 Ablation studies

Use separate output directories and retain the exact configuration for each ablation. The main runner reports several evidence-gate and scoring variants in `results_summary.csv`.

- **Evidence gate and scoring:** compare ungated max-event scoring, gated max-event scoring for the configured `scoring.report_taus`, and window-head scoring. These variants reuse jointly trained model parameters.
- **Supervision:** train a separate window-only model by copying `config/track_s.yaml` to `config/window_only.yaml` and setting `training.event_supervision: "off"`. Run the same command as in Section 3.4 with the new configuration and a distinct output root. HDFS already uses window-only supervision.
- **Validation sensitivity:** to evaluate additional gate thresholds (e.g., 0.50, 0.60, and 0.70), include them in `scoring.report_taus` in a copied configuration. For the validation sensitivity figure, use the `val_f1` column of `results_per_seed.csv` with `threshold_rule=val_f1` and Experiment A; average that validation metric over seeds 0–4. Do not plot the test `f1` column.
- **Threshold rule and ensemble:** extract the corresponding result variants from the main runner. The ensemble is distinct from independently averaging each metric across five runs.

The two drift ablation utilities can be run without additional anomaly-model training:

```bash
for DS in BGL HDFS TH_1G SP_150MB_ratio; do
  python src/drift_signal_ablation.py --config config/track_s.yaml \
    --dataset "$DS" --output-root results_ablation_novelty \
    --original-root results_track_s_abc
  python src/drift_window_ablation.py --config config/track_s.yaml \
    --dataset "$DS" --output-root results_ablation_window \
    --original-root results_track_s_abc
done
```

See [drift signal ablation](src/drift_signal_ablation.py) and [drift window ablation](src/drift_window_ablation.py).

**Reproducing the fixed semantic-filtering rows:** the supplied signal-ablation script searches the full candidate set on validation for its `ours` variant, which can select unfiltered novelty. To reproduce the additional fixed-filtering comparisons in the manuscript, retain the exact variant configurations from those runs: BGL compares causal unfiltered with causal semantic (0.9); HDFS compares fixed unfiltered with fixed semantic (0.8); Thunderbird and Spirit compare causal unfiltered with causal semantic (0.8). Use these explicit candidate pairs rather than allowing a new full-candidate search for the supplementary semantic rows. Calibrate each candidate independently on validation. To run this specific comparison using the supplied script, copy it to `src/drift_signal_ablation_fixed.py`:

```bash
cp src/drift_signal_ablation.py src/drift_signal_ablation_fixed.py
```

In that copy, replace the `variants = ...` dictionary (not the calibration or evaluation logic) with:

```python
mode = "fixed" if ds == "HDFS" else "causal"
s_min = 0.9 if ds == "BGL" else 0.8
variants = {"ours": [(mode, s_min)], "novelty": [(mode, None)]}
```

Then run:

```bash
for DS in BGL HDFS TH_1G SP_150MB_ratio; do
  python src/drift_signal_ablation_fixed.py --config config/track_s.yaml \
    --dataset "$DS" --output-root results_ablation_fixed_signal \
    --original-root results_track_s_abc
done
```

This recipe enforces the manuscript's comparison settings while retaining the existing detector and calibration code. The resulting CSV labels `ours` and `novelty` refer to the semantic and unfiltered signals respectively; they do not imply that the semantic signal was selected for the main experiments. Archive the exact script and CSV outputs used for the reported rows.

## 7. Outputs and metrics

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
- FA/1000: number of drift alarms per 1,000 pre-onset windows for B/C, or per 1,000 windows over the entire original stream for A. Each window meeting the alarm condition counts as one alarm, including consecutive alarm-positive windows. An alarm within the evaluation interval is counted operationally as a detection; its underlying cause is not independently verified.
- Post-change FAR (output column `post_change_far`): false-positive rate over normal windows after the defined detection interval, not necessarily after successful adaptation. It is undefined on Experiment A.

## 8. Citation

Nayef Roqaya and Thorsten Papenbrock. *DRFADLS: Drift-Aware Log Anomaly Detection with Evidence-Gated Language Models.* Manuscript, 2026.

Repository: [https://github.com/nayefroqaya/DDR](https://github.com/nayefroqaya/DDR)
