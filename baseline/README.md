# Baselines (original form) for Track S

Put this `baseline/` folder in the project root (next to `src/`, `config/`, `results_track_s_abc/`).
It reads the data paths and the A/B/C drift settings from `../config/track_s.yaml`, so no paths need editing.

```bash
cd /storage/home/roqaya/DDR/temporal_slm_track_s_v1
bash baseline/download_assets.sh          # once: FastText vectors (LogRobust), BERT + distilbert models
bash baseline/run_baselines.sh            # 4 baselines x 5 seeds x A/B/C x 4 datasets + ADWIN/Page-Hinkley
python baseline/show_results.py           # tables: baselines next to ours (reads results_track_s_abc/)
```

To run one dataset or some methods:

```bash
DATASETS="BGL" METHODS="deeplog logrobust" bash baseline/run_baselines.sh
python baseline/run_baselines.py --dataset BGL --methods neurallog --seeds 0   # quick check
```

## Same protocol as our method

| | |
|---|---|
| Data | the same PKL files, the same strict chronological 60/10/30 split, and the same leakage audit (`src/data.py`, unchanged) |
| Windows | the same windows (BGL node-aware W120, TH and SP W120, HDFS blocks), in the same order |
| Drift | the same V2 generator (`src/controlled_scenarios.py`), with the same prefix and settings: B is sudden, C is gradual |
| Training | TRAIN only |
| Validation | early stopping and model selection, plus the threshold |
| Test | scored once per seed |
| Thresholds | `val_f1_conservative` is the main rule (as ours). `val_f1` is also reported, and so is `original`, the baseline's own decision rule (argmax, or DeepLog's top-g). |
| Seeds | 0 to 4 |
| Metrics | P, R and F1 for the anomaly class, plus class-0 metrics, AUPRC and post-change FAR |

## The four anomaly baselines

| Baseline | Why it is included | Source of architecture and hyper-parameters |
|---|---|---|
| DeepLog (CCS'17) | The classic unsupervised next-key LSTM. Shows what happens with no labels and with unseen keys. | Paper: 2-layer LSTM, 64 units, h=10, g=9, one-hot keys. The paper gives no optimiser, so LogADEmpirical's DeepLog defaults are used: Adam, lr 1e-3, batch 1024, up to 100 epochs, early stop after 10. |
| LogRobust (FSE'19) | Supervised and semantic, built for unstable logs. The closest older relative of our idea. | Paper: FastText 300-d Common Crawl with TF-IDF (Eq. 1), attention Bi-LSTM, SGD lr 0.01, momentum 0.9, weight decay 1e-4, batch 128, 10 epochs. Hidden size and layers are not in the paper, so 128 and 2 are used, as in common reproductions. |
| NeuralLog (ASE'21) | Parse-free: BERT over the raw message. A strong supervised transformer. | Official code: bert-base-uncased (mean of the last layer) on `clean(raw message)`, 1 transformer block (768-d, 12 heads with key_dim 768, ff 2048), GAP, Dense 32, softmax. AdamW lr 3e-4 with 10% warm-up, batch 256, 10 epochs, early stop on val loss (patience 5), training set balanced to at most 5 normal windows per anomaly. |
| LogFormer (AAAI'24) | The most recent pre-train-then-adapter transformer. | Official code: distilbert-base-nli-mean-tokens template vectors, 1 encoder layer (768-d, 8 heads, ff 3072), adapters of size 64, flatten then Linear. Pre-training: classifier mode, lr 5e-5, 5 epochs, batch 64. Tuning: adapter mode, lr 1e-5, 20 epochs. Adam with OneCycle, grad clip 0.5. |

### Changes from the originals

None of these changes alter an architecture or a learning rule. Each one only fits the model to our data or protocol.

1. **Window length (DATA-FIT).** NeuralLog and LogFormer used 20-line windows in their papers (NeuralLog max_len 75). Our windows have 120 lines, so max_len and window_size are 120.
   - HDFS blocks longer than 120 events are cut the way each code does it: NeuralLog keeps the last events, LogFormer the first.
   - LogRobust uses whole sessions; its input is also capped at 120.
2. **Validation split.**
   - NeuralLog's own code splits a random 10% of train for early stopping. We use our chronological validation split.
   - LogFormer's code keeps the epoch with the best **test** F1, which is leakage. We keep the epoch with the best **validation** F1.
3. **LogFormer pre-training source.** The paper pre-trains on one system and tunes on another.
   - We pre-train on the source dataset's TRAIN split only: HDFS for BGL, TH and SP, and BGL for HDFS.
   - This is done once with seed 123, as in the official code, and cached.
   - Tuning uses seeds 0 to 4.
4. **LogRobust vector scale.** Eq. 1 gives vectors with a norm of about 0.1, and SGD at lr 0.01 does not learn from them in our check. All vectors are divided by one scalar, the mean norm of the TRAIN vectors. This keeps every direction and relative length unchanged.
5. **DeepLog score.**
   - The original rule (any next key outside the top 9, or a key unseen in TRAIN, means anomaly) is reported as `original`.
   - For the validation-chosen threshold, the window score is the worst rank divided by (K+1). Choosing that threshold on validation is the same as choosing g on validation.
   - DeepLog trains on normal TRAIN windows only, as in the paper.
6. **Message vocabulary.**
   - DeepLog, LogRobust and LogFormer read the same `template_masked` Drain templates as our method.
   - NeuralLog reads the raw `Content` column with its own `clean()`.
   - The drift generator rewrites both columns, so all methods see the drift.
7. **NeuralLog GPU memory.** Each batch of 256 is processed in micro-batches (`micro_batch`, default 64). This is gradient accumulation, so each update is the same.

## Drift-detector baselines (label-free)

| Detector | Setting |
|---|---|
| ADWIN (Bifet & Gavalda, SDM'07) | The exact cut test on a window bounded at 5000. delta is the largest value in {0.002 (default), ..., 1e-10} that gives **zero alarms on the clean validation stream**. |
| Page-Hinkley (Page 1954; river defaults) | Two-sided, delta 0.005, alpha 0.9999, at least 30 instances. lambda is the highest PH statistic on the clean validation stream plus 0.02. |

Both detectors work like ours in four ways:
- They read the **same per-window novelty signal** as our detector (`src/drift.py`), in the same window order.
- The validation stream is replayed first as context.
- They choose their signal variant (causal or fixed, s_min) on the validation B/C scenarios.
- They are reported with the same metrics: Detected, Delay, and FalseDrift/1k.

They need no labels or seeds, so they run once per dataset.

## Outputs

`results_baselines/<dataset>/` contains:
- `results_per_seed.csv` and `results_summary.csv`
- `classification_report_<method>_seed<k>[_B|_C].txt`
- `test_predictions_*.csv`
- `drift_baselines.csv`
- `preflight_audit.json`

`show_results.py` prints the tables in the FINAL_RESULTS format. Use `--rule original` to show the baselines with their own decision rule.

## Runtime notes

- The BERT and FastText encodings are computed once per unique message and cached in `cache_baselines/`.
- NeuralLog and LogFormer use 768-d inputs, so a GPU is strongly recommended.
- On HDFS, DeepLog trains on millions of (history, key) pairs. Set `deeplog.max_train_samples` to cap them if needed, and report that you did.

## Test

`python baseline/tests/test_baselines.py` runs a CPU test on synthetic data with tiny hashed encoders. It checks that all methods, both drift detectors, A/B/C and the results tables work. It does not test the real encoders or data.
