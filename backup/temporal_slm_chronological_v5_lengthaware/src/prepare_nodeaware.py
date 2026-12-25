#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml
from node_window_audit import audit_node_windows

NORMAL_STRINGS = {"", "-", "0", "normal", "false", "benign", "none", "ok", "success"}
ANOM_STRINGS = {"1", "anomaly", "anomalous", "true", "abnormal", "failure", "error"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--stage", choices=["prepare", "audit", "all"], default="all")
    p.add_argument("--source-csv", default=None)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--exclude-missing-nodes", action="store_true", help="Exclude unidentified BGL events within original chronological partitions")
    return p.parse_args()


def load_cfg(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def dataset_family(name: str) -> str:
    n = name.strip().upper()
    if "HDFS" in n:
        return "HDFS"
    if "BGL" in n:
        return "BGL"
    if n.startswith("TH") or "THUNDERBIRD" in n:
        return "TH"
    if n.startswith("SP") or "SPIRIT" in n:
        return "SP"
    raise ValueError(f"Unsupported dataset family for {name}")


def resolve_template(s: str, dataset: str) -> Path:
    return Path(s.format(dataset=dataset)).expanduser()


def normalize_binary_label(v) -> Optional[int]:
    if pd.isna(v):
        return None
    if isinstance(v, (bool, np.bool_)):
        return int(v)
    if isinstance(v, (int, np.integer)):
        return int(v != 0)
    if isinstance(v, (float, np.floating)) and not math.isnan(float(v)):
        return int(float(v) != 0.0)

    s = str(v).strip().lower()
    if s in NORMAL_STRINGS:
        return 0
    if s in ANOM_STRINGS:
        return 1
    try:
        return int(float(s) != 0.0)
    except Exception:
        return 1


def find_label_column(df: pd.DataFrame, preferred: Sequence[str]) -> Optional[str]:
    for c in preferred:
        if c in df.columns:
            return c
    lower = {str(c).lower(): c for c in df.columns}
    for k in ["label", "binarylabel", "is_anomaly", "anomaly"]:
        if k in lower:
            return lower[k]
    return None


def parse_datetime_candidate(s: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(s, errors="coerce")
    if numeric.notna().mean() >= 0.95:
        good = numeric.dropna().abs()
        if not good.empty:
            med = float(good.median())
            if med >= 1e14:
                return pd.to_datetime(numeric, unit="us", errors="coerce", utc=True)
            if med >= 1e11:
                return pd.to_datetime(numeric, unit="ms", errors="coerce", utc=True)
            if med >= 1e8:
                return pd.to_datetime(numeric, unit="s", errors="coerce", utc=True)
    return pd.to_datetime(s.astype(str).str.strip(), errors="coerce", utc=True)


def build_order_columns(df: pd.DataFrame, cfg: dict) -> Tuple[pd.DataFrame, dict]:
    out = df.copy()
    if "SourceRowId" in out.columns:
        raise ValueError("Input already has SourceRowId")
    out["SourceRowId"] = np.arange(len(out), dtype=np.int64)

    tc = cfg.get("timestamp", {}) or {}
    chosen = None
    dt = None

    explicit = tc.get("column")
    candidates = tc.get("candidates", [])
    if explicit and explicit in out.columns:
        chosen = explicit
        dt = parse_datetime_candidate(out[explicit])
    else:
        for c in candidates:
            if c in out.columns:
                trial = parse_datetime_candidate(out[c])
                if trial.notna().mean() >= float(tc.get("min_parse_ratio", 0.95)):
                    chosen = c
                    dt = trial
                    break

    if dt is None or dt.notna().mean() < float(tc.get("min_parse_ratio", 0.95)):
        for pair in tc.get("date_time_pairs", [["Date", "Time"]]):
            if pair[0] in out.columns and pair[1] in out.columns:
                joined = out[pair[0]].astype(str).str.strip() + " " + out[pair[1]].astype(str).str.strip()
                candidates_dt = []
                for fmt in ["%y%m%d %H%M%S", "%Y-%m-%d %H:%M:%S", "%Y.%m.%d %H:%M:%S"]:
                    candidates_dt.append(pd.to_datetime(joined, format=fmt, errors="coerce", utc=True))
                trial = max(candidates_dt, key=lambda x: x.notna().mean())
                if trial.notna().mean() >= float(tc.get("min_parse_ratio", 0.95)):
                    chosen = "+".join(pair)
                    dt = trial
                    break

    fallback = False
    if dt is None or dt.notna().mean() < float(tc.get("min_parse_ratio", 0.95)):
        fallback = True
        fallback_col = next((c for c in tc.get("fallback_order_columns", ["LineId"]) if c in out.columns), None)
        if fallback_col:
            primary = pd.to_numeric(out[fallback_col], errors="coerce")
            if primary.isna().any():
                primary = out["SourceRowId"]
                chosen = "SourceRowId"
            else:
                chosen = fallback_col
        else:
            if not bool(tc.get("allow_source_row_fallback", True)):
                raise ValueError("No timestamp available and source-row fallback disabled")
            primary = out["SourceRowId"]
            chosen = "SourceRowId"
        out["_ParsedTimestamp"] = pd.NaT
        out["_OrderPrimary"] = primary.astype(np.int64)
    else:
        out["_ParsedTimestamp"] = dt
        out["_OrderPrimary"] = dt.astype("int64")

    out = out.sort_values(["_OrderPrimary", "SourceRowId"], kind="mergesort").reset_index(drop=True)
    out["EventOrder"] = np.arange(len(out), dtype=np.int64)
    return out, {
        "order_source": chosen,
        "timestamp_fallback_used": fallback,
        "timestamp_parse_ratio": None if fallback else float(out["_ParsedTimestamp"].notna().mean()),
        "events": int(len(out)),
    }


def attach_event_labels(df: pd.DataFrame, cfg: dict) -> Tuple[pd.DataFrame, dict]:
    out = df.copy()
    lc = cfg.get("labels", {}) or {}
    col = find_label_column(out, lc.get("event_label_candidates", ["Label", "label"]))
    if col is None:
        out["_EventBinaryLabel"] = np.nan
        return out, {"event_label_column": None, "event_labels_available": False}
    out["_EventBinaryLabel"] = out[col].map(normalize_binary_label)
    return out, {"event_label_column": col, "event_labels_available": bool(out["_EventBinaryLabel"].notna().any())}


def extract_hdfs_block_ids(df: pd.DataFrame, cfg: dict) -> Tuple[pd.DataFrame, dict]:
    hc = cfg.get("hdfs", {}) or {}
    for c in hc.get("id_candidates", ["Node_block_id", "BlockId"]):
        if c in df.columns:
            out = df.copy()
            out["Node_block_id"] = out[c].astype(str)
            return out, {"block_id_source": c, "events_exploded": False}

    content_col = hc.get("content_column", "Content")
    if content_col not in df.columns:
        raise ValueError("HDFS requires BlockId or Content")
    pattern = re.compile(hc.get("block_regex", r"(blk_-?\d+)"))

    rows = []
    missing = 0
    multi = 0
    for _, row in df.iterrows():
        bids = list(dict.fromkeys(pattern.findall(str(row[content_col]))))
        if not bids:
            missing += 1
            continue
        if len(bids) > 1:
            multi += 1
        for bid in bids:
            r = row.copy()
            r["Node_block_id"] = bid
            rows.append(r)
    out = pd.DataFrame(rows)
    if out.empty:
        raise ValueError("No HDFS block IDs extracted")
    return out.reset_index(drop=True), {
        "block_id_source": f"regex:{content_col}",
        "events_without_block_id_dropped": int(missing),
        "events_with_multiple_block_ids": int(multi),
        "events_exploded": True,
    }


def attach_hdfs_sequence_labels(df: pd.DataFrame, dataset_dir: Path, cfg: dict) -> Tuple[pd.DataFrame, dict]:
    out = df.copy()
    hc = cfg.get("hdfs", {}) or {}
    lc = cfg.get("labels", {}) or {}
    label_file = next((dataset_dir / f for f in hc.get("label_files", []) if (dataset_dir / f).exists()), None)

    if label_file:
        labels = pd.read_csv(label_file)
        id_col = next((c for c in ["BlockId", "Node_block_id", "block_id"] if c in labels.columns), None)
        lab_col = find_label_column(labels, lc.get("sequence_label_candidates", ["Label", "label"]))
        if id_col is None or lab_col is None:
            raise ValueError(f"Cannot identify HDFS label columns in {label_file}")
        mapping = {str(k): normalize_binary_label(v) for k, v in zip(labels[id_col], labels[lab_col])}
        out["_SequenceBinaryLabel"] = out["Node_block_id"].map(mapping)
        source = str(label_file)
    elif out["_EventBinaryLabel"].notna().any():
        mapping = out.groupby("Node_block_id")["_EventBinaryLabel"].max().to_dict()
        out["_SequenceBinaryLabel"] = out["Node_block_id"].map(mapping)
        source = "max(event labels)"
    else:
        out["_SequenceBinaryLabel"] = np.nan
        source = None
    return out, {
        "hdfs_sequence_label_source": source,
        "hdfs_sequence_labels_available": bool(out["_SequenceBinaryLabel"].notna().any()),
    }


def exclude_hdfs_missing_timestamp_blocks(work: pd.DataFrame, ordered: pd.DataFrame):
    """Exclude entire blocks with any unparsed timestamp before partitioning.

    SourceRowId and EventOrder are preserved (gaps are intentional). Counts
    distinguish raw source events from block-event memberships after extraction.
    Labels are used only for the descriptive audit, never the exclusion rule.
    """
    if work.empty or ordered["_ParsedTimestamp"].notna().sum() == 0:
        raise ValueError("HDFS has no usable parsed timestamps; refusing source-order fallback")
    ids = work["Node_block_id"]
    if ids.isna().any():
        raise ValueError("HDFS has null block IDs")
    bad = work["_ParsedTimestamp"].isna()
    bad_ids = set(ids[bad].unique())
    removed_mask = ids.isin(bad_ids)
    removed = work.loc[removed_mask]
    if removed.empty:
        manifest = pd.DataFrame(columns=["Node_block_id", "n_events", "n_missing_timestamps", "BinaryLabel", "reason"])
    else:
        manifest = (removed.assign(_MissingTimestamp=removed["_ParsedTimestamp"].isna())
                    .groupby("Node_block_id", sort=False)
                    .agg(n_events=("SourceRowId", "size"),
                         n_missing_timestamps=("_MissingTimestamp", "sum"),
                         BinaryLabel=("_SequenceBinaryLabel", "first"))
                    .reset_index())
        manifest["reason"] = "missing_or_unparsed_timestamp"
    retained = work.loc[~removed_mask].copy() if bad_ids else work
    if retained.empty or retained["_ParsedTimestamp"].isna().any():
        raise ValueError("HDFS timestamp exclusion left no usable events or unresolved timestamps")
    if retained["Node_block_id"].isin(bad_ids).any():
        raise RuntimeError("An excluded HDFS block survived timestamp filtering")
    raw_bad = ordered.loc[ordered["_ParsedTimestamp"].isna(), "SourceRowId"].nunique()
    raw_bad_with_block = work.loc[bad, "SourceRowId"].nunique()
    labels = manifest["BinaryLabel"]
    before_ids = int(ids.nunique())
    retained_ids = int(retained["Node_block_id"].nunique())
    stats = {
        "policy": "exclude_whole_blocks_with_missing_or_unparsed_timestamps_before_split",
        "raw_source_events_before_extraction": int(len(ordered)),
        "raw_source_events_missing_or_unparsed_timestamp": int(raw_bad),
        "missing_timestamp_source_events_with_block_id": int(raw_bad_with_block),
        "missing_timestamp_source_events_without_block_id": int(raw_bad - raw_bad_with_block),
        "block_event_rows_before_filter": int(len(work)),
        "unique_source_events_before_filter": int(work["SourceRowId"].nunique()),
        "sequences_before_filter": before_ids,
        "excluded_sequences": int(len(bad_ids)),
        "excluded_normal_sequences": int(labels.eq(0).sum()),
        "excluded_anomaly_sequences": int(labels.eq(1).sum()),
        "excluded_unknown_label_sequences": int((~labels.isin([0, 1])).sum()),
        "excluded_block_event_rows": int(len(removed)),
        "unique_source_events_in_excluded_blocks": int(removed["SourceRowId"].nunique()),
        "retained_block_event_rows": int(len(retained)),
        "retained_unique_source_events": int(retained["SourceRowId"].nunique()),
        "retained_sequences_before_boundary_purge": retained_ids,
        "excluded_sequence_fraction": float(len(bad_ids) / before_ids),
        "retained_missing_timestamps": int(retained["_ParsedTimestamp"].isna().sum()),
        "all_sequences_accounted_for": bool(before_ids == len(bad_ids) + retained_ids),
        "all_block_event_rows_accounted_for": bool(len(work) == len(removed) + len(retained)),
    }
    if not stats["all_sequences_accounted_for"] or not stats["all_block_event_rows_accounted_for"]:
        raise RuntimeError("HDFS timestamp exclusion accounting failed")
    return retained, manifest, stats


def required_fields_audit(parts: Dict[str, pd.DataFrame]) -> dict:
    required = ["Node_block_id", "EventTemplate", "_ParsedTimestamp", "BinaryLabel", "SourceRowId", "EventOrder"]
    result = {}
    for name, df in parts.items():
        missing = [c for c in required if c not in df.columns]
        nulls = {c: int(df[c].isna().sum()) for c in required if c in df.columns}
        result[name] = {"rows": int(len(df)), "missing_columns": missing, "null_counts": nulls,
                        "passed": bool(not df.empty and not missing and not any(nulls.values()))}
    return {"splits": result, "passed": all(v["passed"] for v in result.values())}


def source_boundaries(n: int, ratios: Sequence[float]) -> Tuple[int, int]:
    if len(ratios) != 3 or not np.isclose(sum(ratios), 1.0):
        raise ValueError("split_ratios must sum to 1")
    if n < 3:
        raise ValueError("Need at least 3 events")
    train_end = max(0, min(n - 3, int(math.floor(n * ratios[0])) - 1))
    val_end = max(train_end + 1, min(n - 2, int(math.floor(n * (ratios[0] + ratios[1]))) - 1))
    return train_end, val_end


def split_fixed_window_family(ordered: pd.DataFrame, dataset: str, cfg: dict):
    pc = cfg.get("preprocessing", {}) or {}
    ratios = pc.get("split_ratios", [0.60, 0.10, 0.30])
    window_size = int(pc.get("window_size", 120))
    stride = int(pc.get("stride", window_size))
    if window_size <= 0 or stride != window_size:
        raise ValueError("This leakage-safe version requires stride == window_size")

    train_end, val_end = source_boundaries(len(ordered), ratios)
    raw_parts = {
        "train": ordered[ordered["EventOrder"] <= train_end].copy(),
        "val": ordered[(ordered["EventOrder"] > train_end) & (ordered["EventOrder"] <= val_end)].copy(),
        "test": ordered[ordered["EventOrder"] > val_end].copy(),
    }

    if dataset_family(dataset) != "BGL":
        raise ValueError("Node-aware release supports BGL only")
    node_col = pc.get("node_column", "Node")
    if node_col not in ordered.columns:
        raise ValueError(f"Missing configured node column {node_col!r}; available: {list(ordered.columns)}")
    missing_node = ordered[node_col].isna() | ordered[node_col].astype(str).str.strip().eq("")
    if missing_node.any() and not pc.get("exclude_missing_nodes", False):
        raise ValueError("Missing node identifier; inspect source and explicitly use --exclude-missing-nodes if exclusion is appropriate")
    if ordered["_ParsedTimestamp"].isna().any() or ordered["_EventBinaryLabel"].isna().any():
        raise ValueError("Node-aware BGL requires complete timestamps and event labels")
    result, manifest_rows = {}, []
    exclusions = {}
    for split_name, part in raw_parts.items():
        bad = part[node_col].isna() | part[node_col].astype(str).str.strip().eq("")
        removed = part.loc[bad]
        exclusions[split_name] = {
            "original_events": int(len(part)),
            "excluded_events": int(bad.sum()),
            "excluded_normal_events": int(removed["_EventBinaryLabel"].eq(0).sum()),
            "excluded_anomalous_events": int(removed["_EventBinaryLabel"].eq(1).sum()),
            "remaining_events": int((~bad).sum()),
        }
        part = part.loc[~bad].copy()
        if part.empty:
            raise ValueError(f"No identified-node events in {split_name}")
        part = part.sort_values("EventOrder", kind="mergesort").reset_index(drop=True)
        part["SequenceNode"] = part[node_col].astype(str)
        part["EventBinaryLabel"] = part["_EventBinaryLabel"].astype(int)
        part["_WindowLocalId"] = part.groupby("SequenceNode", sort=False).cumcount() // window_size
        seq_num = part.groupby(["SequenceNode", "_WindowLocalId"], sort=False).ngroup()
        part["Node_block_id"] = seq_num.map(lambda w: f"{dataset}_{split_name.upper()}_NW{int(w):08d}")
        if part["_EventBinaryLabel"].notna().any():
            seq_labels = part.groupby("Node_block_id")["_EventBinaryLabel"].max().to_dict()
            part["BinaryLabel"] = part["Node_block_id"].map(seq_labels)
        else:
            part["BinaryLabel"] = np.nan

        for seq_id, g in part.groupby("Node_block_id", sort=False):
            manifest_rows.append({
                "Node_block_id": seq_id,
                "split": split_name,
                "node": g["SequenceNode"].iloc[0],
                "start_order": int(g["EventOrder"].min()),
                "end_order": int(g["EventOrder"].max()),
                "n_events": int(len(g)),
                "BinaryLabel": None if g["BinaryLabel"].isna().all() else int(g["BinaryLabel"].iloc[0]),
                "crosses_boundary": False,
                "reason": "",
            })
        result[split_name] = part.drop(columns=["_WindowLocalId"])

    retained = sum(map(len, result.values()))
    excluded = int(missing_node.sum())
    if retained + excluded != len(ordered) or sum(v["excluded_events"] for v in exclusions.values()) != excluded:
        raise RuntimeError("Node grouping event accounting failed")
    print("[BGL MISSING NODE EXCLUSION]")
    print(json.dumps({"original_events": int(len(ordered)), "excluded_events": excluded, "retained_events": retained, "by_split": exclusions}, indent=2))
    return result, pd.DataFrame(manifest_rows), {
        "sequence_strategy": "node_aware_non_overlapping_fixed_windows",
        "node_column": node_col,
        "missing_node_exclusion": {"enabled": bool(pc.get("exclude_missing_nodes", False)), "excluded_events": excluded, "retained_events": retained, "by_split": exclusions},
        "window_size": window_size,
        "stride": stride,
        "train_boundary_event_order": int(train_end),
        "val_boundary_event_order": int(val_end),
        "boundary_crossing_sequences_purged": 0,
    }


def split_hdfs(exploded: pd.DataFrame, cfg: dict):
    pc = cfg.get("preprocessing", {}) or {}
    ratios = pc.get("split_ratios", [0.60, 0.10, 0.30])

    provenance = exploded[["SourceRowId", "EventOrder"]].drop_duplicates("SourceRowId").sort_values("EventOrder").reset_index(drop=True)
    ti, vi = source_boundaries(len(provenance), ratios)
    train_cut = int(provenance.loc[ti, "EventOrder"])
    val_cut = int(provenance.loc[vi, "EventOrder"])

    assignment = {}
    manifest_rows = []
    for seq_id, g in exploded.groupby("Node_block_id", sort=False):
        start, end = int(g["EventOrder"].min()), int(g["EventOrder"].max())
        if end <= train_cut:
            split, reason = "train", ""
        elif start > train_cut and end <= val_cut:
            split, reason = "val", ""
        elif start > val_cut:
            split, reason = "test", ""
        else:
            split = "purged"
            if start <= train_cut < end and start <= val_cut < end:
                reason = "crosses_both"
            elif start <= train_cut < end:
                reason = "crosses_train_val"
            else:
                reason = "crosses_val_test"
        assignment[str(seq_id)] = split
        label = None if g["_SequenceBinaryLabel"].isna().all() else int(g["_SequenceBinaryLabel"].iloc[0])
        manifest_rows.append({
            "Node_block_id": str(seq_id), "split": split,
            "start_order": start, "end_order": end,
            "n_events": int(len(g)), "BinaryLabel": label,
            "crosses_boundary": split == "purged", "reason": reason,
        })

    work = exploded.copy()
    work["_AssignedSplit"] = work["Node_block_id"].astype(str).map(assignment)

    # Strong provenance guard: a raw event may contain multiple HDFS BlockIds.
    retained = work[work["_AssignedSplit"].isin(["train", "val", "test"])]
    counts = retained.groupby("SourceRowId")["_AssignedSplit"].nunique()
    bad_source_ids = set(counts[counts > 1].index.tolist())
    purge_blocks = set()
    if bad_source_ids:
        purge_blocks = set(retained.loc[retained["SourceRowId"].isin(bad_source_ids), "Node_block_id"].astype(str))
        work.loc[work["Node_block_id"].astype(str).isin(purge_blocks), "_AssignedSplit"] = "purged"
        for row in manifest_rows:
            if row["Node_block_id"] in purge_blocks:
                row["split"] = "purged"
                row["crosses_boundary"] = True
                row["reason"] = (row["reason"] + "+" if row["reason"] else "") + "shared_raw_event_cross_split"

    result = {}
    for split_name in ["train", "val", "test"]:
        part = work[work["_AssignedSplit"] == split_name].copy()
        part = part.sort_values(["EventOrder", "SourceRowId"], kind="mergesort").reset_index(drop=True)
        part["BinaryLabel"] = part["_SequenceBinaryLabel"]
        result[split_name] = part.drop(columns=["_AssignedSplit"])

    manifest = pd.DataFrame(manifest_rows)
    return result, manifest, {
        "sequence_strategy": "natural_HDFS_BlockId",
        "window_size": None,
        "stride": None,
        "train_boundary_event_order": train_cut,
        "val_boundary_event_order": val_cut,
        "boundary_crossing_sequences_purged": int((manifest["split"] == "purged").sum()),
        "provenance_cross_split_source_rows": int(len(bad_source_ids)),
        "provenance_related_blocks_purged": int(len(purge_blocks)),
    }


def clean_for_output(df: pd.DataFrame) -> pd.DataFrame:
    drop = [c for c in ["_OrderPrimary", "_EventBinaryLabel", "_SequenceBinaryLabel"] if c in df.columns]
    return df.drop(columns=drop).copy()


def split_overlap_audit(parts: Dict[str, pd.DataFrame]) -> dict:
    def ids(df): return set(df["Node_block_id"].astype(str).unique())
    def src(df): return set(pd.to_numeric(df["SourceRowId"], errors="coerce").dropna().astype(int))
    t, v, s = parts["train"], parts["val"], parts["test"]
    id_counts = {"train_val": len(ids(t) & ids(v)), "train_test": len(ids(t) & ids(s)), "val_test": len(ids(v) & ids(s))}
    src_counts = {"train_val": len(src(t) & src(v)), "train_test": len(src(t) & src(s)), "val_test": len(src(v) & src(s))}
    return {"node_block_id_overlap": id_counts, "source_row_overlap": src_counts, "passed": all(x == 0 for x in [*id_counts.values(), *src_counts.values()])}


def temporal_audit(parts: Dict[str, pd.DataFrame]) -> dict:
    def bounds(df):
        return (int(df["EventOrder"].min()), int(df["EventOrder"].max())) if not df.empty else (None, None)
    tr, va, te = bounds(parts["train"]), bounds(parts["val"]), bounds(parts["test"])
    passed = None not in [tr[1], va[0], va[1], te[0]] and tr[1] < va[0] and va[1] < te[0]
    return {"train_order_range": tr, "val_order_range": va, "test_order_range": te, "strict_train_before_val_before_test": bool(passed)}


def validation_calibration_audit(val_df: pd.DataFrame, fraction: float) -> dict:
    """Mirror V2 strict_internal_split for validation (minimum=4).

    This is an audit of the effective internal subsets: keep the complete
    outer val.pkl. V2 excludes crossing blocks when it creates those subsets.
    Never split a block or move an event across the internal time boundary.
    """
    minimum = 4
    if not 0.2 <= fraction <= 0.8:
        raise ValueError("validation.calibration_fraction must be between 0.2 and 0.8")
    if val_df[["Node_block_id", "SourceRowId", "EventOrder"]].isna().any().any():
        raise ValueError("Null sequence ID or provenance in validation")
    ids = val_df["Node_block_id"].astype(str)
    if ids.nunique() != val_df["Node_block_id"].nunique():
        raise ValueError("Ambiguous string-normalized validation sequence IDs")
    bounds = (val_df.groupby("Node_block_id", sort=False)["EventOrder"]
              .agg(["min", "max"]).sort_values("min", kind="mergesort"))
    if len(bounds) < 2 * minimum:
        return {"total_validation_sequences": int(len(bounds)),
                "passed": False, "reason": "too few validation sequences"}
    cut = max(minimum, min(len(bounds)-minimum, int(round(len(bounds)*fraction))))
    boundary = int(bounds.iloc[cut]["min"])
    cal_ids = set(bounds.index[bounds["max"] < boundary].astype(str))
    dev_ids = set(bounds.index[bounds["min"] >= boundary].astype(str))
    purged_ids = set(bounds.index.astype(str)) - cal_ids - dev_ids
    cal = val_df[ids.isin(cal_ids)]
    dev = val_df[ids.isin(dev_ids)]
    id_overlap = len(cal_ids & dev_ids)
    src_overlap = len(set(cal.SourceRowId.unique()) & set(dev.SourceRowId.unique()))
    order_overlap = len(set(cal.EventOrder.unique()) & set(dev.EventOrder.unique()))
    ordered = bool(not cal.empty and not dev.empty and cal.EventOrder.max() < dev.EventOrder.min())
    accounted = len(cal_ids) + len(dev_ids) + len(purged_ids) == len(bounds)
    passed = (len(cal_ids) >= minimum and len(dev_ids) >= minimum and
              id_overlap == src_overlap == order_overlap == 0 and ordered and accounted)
    return {
        "total_validation_sequences": int(len(bounds)),
        "calibration_sequences": len(cal_ids),
        "development_sequences": len(dev_ids),
        "purged_boundary_sequences": len(purged_ids),
        "boundary_event_order": boundary,
        "block_id_overlap": id_overlap,
        "source_row_overlap": src_overlap,
        "event_order_overlap": order_overlap,
        "calibration_before_development": ordered,
        "all_sequences_accounted_for": bool(accounted),
        "outer_validation_preserved": True,
        "passed": bool(passed),
    }


def sequence_stats(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"events": 0, "sequences": 0}
    sizes = df.groupby("Node_block_id").size()
    out = {"events": int(len(df)), "sequences": int(df["Node_block_id"].nunique()), "mean_events_per_sequence": float(sizes.mean()), "min_events_per_sequence": int(sizes.min()), "max_events_per_sequence": int(sizes.max())}
    if "BinaryLabel" in df.columns and df["BinaryLabel"].notna().any():
        labels = df.groupby("Node_block_id")["BinaryLabel"].first().dropna().astype(int)
        out.update({"normal_sequences": int((labels == 0).sum()), "anomaly_sequences": int((labels == 1).sum()), "anomaly_ratio": float((labels == 1).mean())})
    return out


def prepare(dataset: str, cfg: dict, source_override: Optional[str], output_override: Optional[str]) -> Path:
    family = dataset_family(dataset)
    if family != "BGL":
        raise ValueError("This separate preprocessing release is BGL-only")
    pc = cfg.get("paths", {}) or {}
    source_csv = Path(source_override) if source_override else resolve_template(pc.get("source_csv"), dataset)
    output_dir = Path(output_override) if output_override else resolve_template(pc.get("output_dir"), dataset)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not source_csv.exists():
        raise FileNotFoundError(source_csv)

    print(f"[LOAD] {source_csv}")
    raw = pd.read_csv(source_csv, low_memory=False)
    print(f"[LOAD] rows={len(raw):,} columns={len(raw.columns)}")

    ordered, order_meta = build_order_columns(raw, cfg)
    ordered, label_meta = attach_event_labels(ordered, cfg)
    extra = {}
    timestamp_exclusion_manifest = None

    if family == "HDFS":
        work, block_meta = extract_hdfs_block_ids(ordered, cfg)
        work, hdfs_label_meta = attach_hdfs_sequence_labels(work, source_csv.parent, cfg)
        work, timestamp_exclusion_manifest, timestamp_exclusion = exclude_hdfs_missing_timestamp_blocks(work, ordered)
        extra["hdfs_timestamp_exclusion"] = timestamp_exclusion
        print("[HDFS TIMESTAMP EXCLUSION]")
        print(json.dumps(timestamp_exclusion, indent=2))
        parts, manifest, split_meta = split_hdfs(work, cfg)
        extra.update(block_meta)
        extra.update(hdfs_label_meta)
    else:
        parts, manifest, split_meta = split_fixed_window_family(ordered, dataset, cfg)

    parts = {k: clean_for_output(v) for k, v in parts.items()}
    required_audit = required_fields_audit(parts)
    if not required_audit["passed"]:
        raise RuntimeError(f"REQUIRED FIELDS FAILED: {required_audit}")
    node_audit = {k: audit_node_windows(v, window_size=int(cfg["preprocessing"]["window_size"]), node_col=cfg["preprocessing"].get("node_column", "Node")) for k,v in parts.items()}
    overlap = split_overlap_audit(parts)
    temporal = temporal_audit(parts)
    caldev = validation_calibration_audit(parts["val"], float((cfg.get("validation", {}) or {}).get("calibration_fraction", 0.50)))

    if not overlap["passed"]:
        raise RuntimeError(f"LEAKAGE DETECTED: {overlap}")
    if not temporal["strict_train_before_val_before_test"]:
        raise RuntimeError(f"TEMPORAL SEPARATION FAILED: {temporal}")
    if not caldev["passed"]:
        raise RuntimeError(f"VALIDATION CALIBRATION/DEVELOPMENT FAILED: {caldev}")

    for split_name, df in parts.items():
        df.to_pickle(output_dir / f"{split_name}_df.pkl")
        df.to_pickle(output_dir / f"{split_name}.pkl")

    if timestamp_exclusion_manifest is not None:
        timestamp_exclusion_manifest.to_csv(output_dir / "excluded_missing_timestamp_blocks.csv", index=False)
    if family == "BGL":
        node_col = cfg["preprocessing"].get("node_column", "Node")
        bad = ordered[node_col].isna() | ordered[node_col].astype(str).str.strip().eq("")
        excluded_rows = ordered.loc[bad, ["SourceRowId", "EventOrder", "_EventBinaryLabel"]].copy()
        excluded_rows["split"] = np.where(excluded_rows.EventOrder <= split_meta["train_boundary_event_order"], "train", np.where(excluded_rows.EventOrder <= split_meta["val_boundary_event_order"], "val", "test"))
        excluded_rows.to_csv(output_dir / "excluded_missing_node_events.csv", index=False)
    manifest.to_csv(output_dir / "chronological_sequence_manifest.csv", index=False)
    manifest[manifest["split"] == "purged"].to_csv(output_dir / "purged_boundary_sequences.csv", index=False)

    audit = {
        "dataset": dataset,
        "family": family,
        "source_csv": str(source_csv),
        "output_dir": str(output_dir),
        "source": {**order_meta, **label_meta, **extra},
        "split": split_meta,
        "integrity": {"node_windows": node_audit, "required_fields": required_audit, "overlap": overlap, "temporal": temporal, "validation_calibration_development": caldev},
        "stats": {k: sequence_stats(v) for k, v in parts.items()},
    }
    (output_dir / "chronological_split_audit.json").write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")

    print("\n[PREPARE PASSED]")
    print(json.dumps(audit["integrity"], indent=2))
    print("\n[STATS]")
    print(json.dumps(audit["stats"], indent=2))
    print(f"\nSaved to: {output_dir}")
    return output_dir


def audit_only(dataset: str, cfg: dict, output_override: Optional[str]) -> Path:
    pc = cfg.get("paths", {}) or {}
    output_dir = Path(output_override) if output_override else resolve_template(pc.get("output_dir"), dataset)
    parts = {}
    for split in ["train", "val", "test"]:
        path = next((p for p in [output_dir / f"{split}_df.pkl", output_dir / f"{split}.pkl"] if p.exists()), None)
        if path is None:
            raise FileNotFoundError(f"Missing {split} PKL in {output_dir}")
        parts[split] = pd.read_pickle(path)

    result = {
        "node_windows": {k: audit_node_windows(v, window_size=int(cfg["preprocessing"]["window_size"]), node_col=cfg["preprocessing"].get("node_column", "Node")) for k,v in parts.items()},
        "required_fields": required_fields_audit(parts),
        "overlap": split_overlap_audit(parts),
        "temporal": temporal_audit(parts),
        "validation_calibration_development": validation_calibration_audit(parts["val"], float((cfg.get("validation", {}) or {}).get("calibration_fraction", 0.50))),
        "stats": {k: sequence_stats(v) for k, v in parts.items()},
    }
    print(json.dumps(result, indent=2))
    if not result["required_fields"]["passed"]:
        raise RuntimeError("Required fields audit failed")
    if not result["overlap"]["passed"]:
        raise RuntimeError("Overlap detected")
    if not result["temporal"]["strict_train_before_val_before_test"]:
        raise RuntimeError("Temporal separation failed")
    if not result["validation_calibration_development"]["passed"]:
        raise RuntimeError("Validation calibration/development separation failed")
    print("\n[AUDIT PASSED]")
    return output_dir


def main():
    args = parse_args()
    cfg = load_cfg(args.config)
    if args.exclude_missing_nodes:
        cfg.setdefault("preprocessing", {})["exclude_missing_nodes"] = True
    if args.stage in {"prepare", "all"}:
        prepare(args.dataset, cfg, args.source_csv, args.output_dir)
    if args.stage in {"audit", "all"}:
        audit_only(args.dataset, cfg, args.output_dir)


if __name__ == "__main__":
    main()
