# Source-Order Drain Preprocessing v1

This project creates leakage-safe chronological PKL datasets directly from Drain output:

```text
../datasets/{dataset}/{dataset}.log_structured.csv
```

## Protocol

### HDFS
- Preserve the natural BlockId sequence.
- Prefer an existing `Node_block_id`/`BlockId`; otherwise extract `blk_*` from `Content`.
- Determine 60/10/30 chronological boundaries from source order.
- Purge any BlockId whose events cross train/validation or validation/test boundaries.
- If one raw event belongs to multiple BlockIds and would appear in multiple splits, purge all implicated BlockIds.

### BGL / Thunderbird / Spirit
- Sort the raw Drain events chronologically.
- Split the **raw event stream first** into 60/10/30 train/validation/test periods.
- Only then build causal non-overlapping windows independently inside each split.
- Default window = 120 events, stride = 120.
- A window is anomalous if any event inside it is anomalous.

This ordering prevents windows from crossing temporal split boundaries.

## Integrity checks
The script stops unless all are satisfied:

1. `Node_block_id` overlap is zero across train/val/test.
2. `SourceRowId` overlap is zero across train/val/test.
3. Strict order separation: `max(train) < min(val) < min(test)` using `EventOrder`.
4. Validation calibration/development split is by whole `Node_block_id` and has zero overlap.

## Output
For BGL:

```text
../datasets/BGL/2_BGL_Chrono_Splitted_Datasets/
├── train_df.pkl
├── val_df.pkl
├── test_df.pkl
├── train.pkl
├── val.pkl
├── test.pkl
├── chronological_sequence_manifest.csv
├── purged_boundary_sequences.csv
└── chronological_split_audit.json
```

## Run

```bash
python src/prepare_sourceorder_from_drain.py \
  --config config/sourceorder_from_drain.yaml \
  --dataset BGL \
  --stage all
```

Replace `BGL` with `HDFS`, `TH_1G`, or `SP_150MB_ratio`.

Audit only:

```bash
python src/prepare_sourceorder_from_drain.py \
  --config config/sourceorder_from_drain.yaml \
  --dataset BGL \
  --stage audit
```

## Paper wording

> We reconstruct the chronological benchmark directly from the Drain-parsed structured logs. Events are ordered causally using timestamps, with source-line order as an explicitly recorded fallback. For HDFS, the native BlockId is retained as the sequence unit and blocks spanning temporal partition boundaries are purged. For BGL, Thunderbird, and Spirit, the raw chronological event stream is partitioned into training, validation, and test periods before constructing non-overlapping 120-event windows independently within each partition. This prevents windows or raw source events from crossing temporal boundaries. Sequence identifiers and raw-event provenance are additionally verified to be disjoint across all partitions.

## HDFS internal validation audit fix

The validation audit now mirrors V2's `strict_internal_split` (minimum four sequences per subset). The target calibration fraction is 50%; whole blocks spanning the internal cut are excluded from both effective subsets, so retained counts need not be exactly equal. The full outer validation PKL is preserved: V2 performs the same purge during preflight and training. The audit checks BlockID, SourceRowId and EventOrder overlap, strict event-order separation and complete sequence accounting. Main train/validation/test assignment and window construction are unchanged.
