#!/usr/bin/env python3
"""
Final Temporal-Semantic ADLS: one model, three experiments
===========================================================

A = ORIGINAL BENCHMARK / NO INJECTED DRIFT
    Uses test.pkl in its original chronological Node_block_id order.

B = SYNTHETIC SUDDEN DRIFT
    Uses the SAME test.pkl. No log text, Node_block_id, event label, or
    within-sequence timestamp is changed. Normal sequences are separated into
    two semantic regimes using frozen SLM sequence centroids; the regime closest
    to TRAIN is placed first and the second regime is placed after a change
    point. Existing anomalous sequences are preserved and interleaved.

C = SYNTHETIC GRADUAL DRIFT
    Uses the SAME test.pkl. No log text, Node_block_id, event label, or
    within-sequence timestamp is changed. Normal sequences are ordered by their
    semantic progress from the TRAIN-like regime toward the second regime.
    Existing anomalous sequences are preserved and interleaved.

DATA SAFETY
-----------
- train.pkl, val.pkl, and test.pkl are READ ONLY.
- The script never writes to these files and never calls DataFrame.to_pickle().
- All generated artifacts go to OUTPUT_ROOT.

LEAKAGE POLICY
--------------
- Train/Val/Test Node_block_id overlap is forbidden and checked.
- TRAIN is split chronologically by Node_block_id into model-fit and internal
  early-stopping subsets.
- VAL is used only for anomaly/drift threshold calibration.
- TEST is used only after the model and thresholds are locked.
- Event/sequence labels are NEVER used for model fitting or threshold tuning.
- For B/C only, TEST labels are used by the BENCHMARK CONSTRUCTOR to keep known
  anomalies out of the legitimate drift regimes and to create transparent
  synthetic drift ground truth. These labels are never passed to the detector.
- Drift-Adaptive reference updates are strictly causal and label-free.

MODEL
-----
Raw log -> frozen small sentence-language-model embedding
Timestamp -> log-scaled inter-event time -> Time2Vec
Embedding + time -> GRU -> next-embedding prediction
Prediction surprise -> sequence anomaly score
Rolling sequence-centroid shift + persistence -> drift score

Usage
-----
1) Put this script next to:
       train.pkl
       val.pkl
       test.pkl

2) Usually you only need:
       python temporal_slm_drift.py --config temporal_slm_config.yaml

3) Or one scenario:
       python temporal_slm_drift.py --config temporal_slm_config.yaml --experiment A
       python temporal_slm_drift.py --config temporal_slm_config.yaml --experiment B
       python temporal_slm_drift.py --config temporal_slm_config.yaml --experiment C

4) If column auto-detection is wrong:
       python temporal_slm_drift.py --config temporal_slm_config.yaml \
           --id-col Node_block_id \
           --message-col Content \
           --timestamp-col Timestamp \
           --label-col Label
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import random
from dataclasses import dataclass, asdict
from types import SimpleNamespace
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, Dataset


# ============================================================================
# 1) RUNTIME CONFIGURATION
# ============================================================================
#
# All experiment settings are loaded from a YAML file.
# The default file distributed with this script is:
#     temporal_slm_config.yaml
#
# These globals are initialized from YAML in main().
# ============================================================================

DATA = {}
SCENARIOS = {}
DEFAULT_ID_COL = "Node_block_id"

MESSAGE_CANDIDATES = [
    "message", "Message", "log", "Log", "Content", "content",
    "LogMessage", "log_message", "EventTemplate", "event_template",
]

TIME_CANDIDATES = [
    "timestamp", "Timestamp", "time", "Time", "DateTime", "datetime",
    "Date", "date",
]

LABEL_CANDIDATES = [
    "label", "Label", "anomaly", "Anomaly", "target", "Target",
]

NORMAL_LABEL_STRINGS = {
    "-", "normal", "0", "0.0", "false", "benign", "non-anomaly",
    "non_anomaly", "nonanomaly",
}

# ============================================================================
# 2) GENERAL UTILITIES
# ============================================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_pickle_read_only(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset not found: {p.resolve()}")
    obj = pd.read_pickle(p)
    if not isinstance(obj, pd.DataFrame):
        raise TypeError(f"{path} must contain a pandas DataFrame.")
    # All downstream modifications happen on copies only.
    return obj.copy(deep=True)


def resolve_column(
    df: pd.DataFrame,
    explicit: Optional[str],
    candidates: Sequence[str],
    required: bool = True,
) -> Optional[str]:
    if explicit:
        if explicit not in df.columns:
            raise KeyError(
                f"Column '{explicit}' not found. Available: {list(df.columns)}"
            )
        return explicit

    for c in candidates:
        if c in df.columns:
            return c

    if required:
        raise KeyError(
            f"Could not infer a required column. Tried {list(candidates)}. "
            f"Available: {list(df.columns)}"
        )
    return None


def normalize_timestamps(df: pd.DataFrame, time_col: str) -> pd.DataFrame:
    out = df.copy()

    # Already datetime
    if pd.api.types.is_datetime64_any_dtype(out[time_col]):
        return out

    parsed = pd.to_datetime(out[time_col], errors="coerce")
    bad = int(parsed.isna().sum())
    if bad:
        examples = out.loc[parsed.isna(), time_col].head(5).tolist()
        raise ValueError(
            f"Could not parse {bad} timestamps from '{time_col}'. "
            f"Examples: {examples}. Use --timestamp-col if the wrong column was selected."
        )
    out[time_col] = parsed
    return out


def chronological_sort(df: pd.DataFrame, id_col: str, time_col: str) -> pd.DataFrame:
    # Stable sort ensures deterministic ties.
    return (
        df.sort_values([time_col, id_col], kind="mergesort")
        .reset_index(drop=True)
    )


def check_split_id_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    id_col: str,
) -> None:
    tr = set(train_df[id_col].astype(str).unique())
    va = set(val_df[id_col].astype(str).unique())
    te = set(test_df[id_col].astype(str).unique())

    overlaps = {
        "train ∩ val": tr & va,
        "train ∩ test": tr & te,
        "val ∩ test": va & te,
    }
    bad = {k: sorted(v) for k, v in overlaps.items() if v}
    if bad:
        lines = ["DATA LEAKAGE DETECTED: Node_block_id occurs in multiple splits."]
        for name, values in bad.items():
            sample = values[:20]
            lines.append(f"  {name}: {sample}" + (" ..." if len(values) > 20 else ""))
        raise RuntimeError("\n".join(lines))


def sequence_ids_in_time_order(df: pd.DataFrame, id_col: str, time_col: str) -> List[str]:
    first = (
        df.assign(_id_str=df[id_col].astype(str))
        .groupby("_id_str", sort=False)[time_col]
        .min()
        .sort_values(kind="mergesort")
    )
    return first.index.tolist()


def split_train_by_sequence_time(
    train_df: pd.DataFrame,
    id_col: str,
    time_col: str,
    ratio: float,
) -> Tuple[set, set]:
    ids = sequence_ids_in_time_order(train_df, id_col, time_col)
    if len(ids) < 4:
        raise ValueError("Need at least 4 training sequences for an internal train/stop split.")

    cut = int(round(len(ids) * ratio))
    cut = max(1, min(len(ids) - 1, cut))
    fit_ids = set(ids[:cut])
    stop_ids = set(ids[cut:])

    if fit_ids & stop_ids:
        raise RuntimeError("Internal train split leakage detected.")
    return fit_ids, stop_ids


def is_normal_label(value) -> bool:
    if pd.isna(value):
        return False
    return str(value).strip().lower() in NORMAL_LABEL_STRINGS


def sequence_binary_label(group: pd.DataFrame, label_col: Optional[str]) -> Optional[int]:
    if not label_col or label_col not in group.columns:
        return None
    # Sequence anomalous if ANY event is anomalous.
    return int(any(not is_normal_label(v) for v in group[label_col].tolist()))


# ============================================================================
# 3) EMBEDDINGS: CHUNKED + DISK CACHED TO REDUCE RAM PRESSURE
# ============================================================================

def dataset_fingerprint(
    path: str,
    df: pd.DataFrame,
    message_col: str,
    model_name: str,
) -> str:
    p = Path(path)
    h = hashlib.sha256()
    h.update(str(p.resolve()).encode())
    h.update(str(p.stat().st_size).encode())
    h.update(str(p.stat().st_mtime_ns).encode())
    h.update(model_name.encode())
    h.update(message_col.encode())
    h.update(str(len(df)).encode())

    s = df[message_col].astype(str)
    if len(s) > 100:
        s = pd.concat([s.head(50), s.tail(50)])
    h.update("\n".join(s.tolist()).encode("utf-8", errors="ignore"))
    return h.hexdigest()[:20]


def encode_to_memmap(
    df: pd.DataFrame,
    dataset_path: str,
    message_col: str,
    slm: SentenceTransformer,
    model_name: str,
    cache_dir: Path,
    batch_size: int,
) -> np.ndarray:
    cache_dir.mkdir(parents=True, exist_ok=True)
    fp = dataset_fingerprint(dataset_path, df, message_col, model_name)
    out_file = cache_dir / f"embeddings_{fp}.npy"

    if out_file.exists():
        arr = np.load(out_file, mmap_mode="r")
        if arr.shape[0] == len(df):
            print(f"[cache] {out_file.name}  shape={arr.shape}")
            return arr

    if len(df) == 0:
        raise ValueError("Cannot embed an empty dataframe.")

    probe = slm.encode(
        [str(df.iloc[0][message_col])],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype(np.float32)
    dim = int(probe.shape[1])

    mmap = np.lib.format.open_memmap(
        out_file,
        mode="w+",
        dtype=np.float32,
        shape=(len(df), dim),
    )

    texts = df[message_col].astype(str)
    total_chunks = math.ceil(len(df) / batch_size)
    print(f"[embedding] {Path(dataset_path).name}: {len(df):,} logs, {total_chunks} chunks")

    for chunk_no, start in enumerate(range(0, len(df), batch_size), start=1):
        end = min(len(df), start + batch_size)
        emb = slm.encode(
            texts.iloc[start:end].tolist(),
            batch_size=min(batch_size, 512),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)
        mmap[start:end] = emb
        if chunk_no == 1 or chunk_no == total_chunks or chunk_no % 20 == 0:
            pct = 100.0 * end / len(df)
            print(f"  embedding {pct:6.2f}% ({end:,}/{len(df):,})")

    mmap.flush()
    del mmap
    return np.load(out_file, mmap_mode="r")


# ============================================================================
# 4) TIME REPRESENTATION
# ============================================================================

class TimeScaler:
    def __init__(self):
        self.mean_ = 0.0
        self.std_ = 1.0

    def fit(
        self,
        df: pd.DataFrame,
        id_col: str,
        time_col: str,
        selected_ids: Optional[set] = None,
    ) -> None:
        vals: List[float] = []
        for block_id, g in df.groupby(id_col, sort=False):
            if selected_ids is not None and str(block_id) not in selected_ids:
                continue
            g = g.sort_values(time_col)
            t = g[time_col].astype("int64").to_numpy(dtype=np.int64) / 1e9
            if len(t) == 0:
                continue
            dt = np.diff(t, prepend=t[0])
            dt = np.log1p(np.maximum(dt, 0.0))
            vals.extend(dt.tolist())

        arr = np.asarray(vals, dtype=np.float32)
        if len(arr):
            self.mean_ = float(arr.mean())
            self.std_ = float(arr.std() + 1e-8)

    def transform_times(self, times: pd.Series) -> np.ndarray:
        t = times.astype("int64").to_numpy(dtype=np.int64) / 1e9
        dt = np.diff(t, prepend=t[0])
        dt = np.log1p(np.maximum(dt, 0.0))
        return ((dt - self.mean_) / self.std_).astype(np.float32)


class Time2Vec(nn.Module):
    def __init__(self, out_dim: int):
        super().__init__()
        if out_dim < 2:
            raise ValueError("Time2Vec dimension must be at least 2.")
        self.linear = nn.Linear(1, 1)
        self.periodic = nn.Linear(1, out_dim - 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, window, 1]
        return torch.cat([self.linear(x), torch.sin(self.periodic(x))], dim=-1)


# ============================================================================
# 5) LAZY WINDOW DATASET: NEVER CROSSES Node_block_id
# ============================================================================

class SequenceWindowDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        embeddings: np.ndarray,
        id_col: str,
        time_col: str,
        time_scaler: TimeScaler,
        window_size: int,
        selected_ids: Optional[set] = None,
        return_meta: bool = False,
    ):
        self.embeddings = embeddings
        self.window_size = int(window_size)
        self.return_meta = return_meta

        self.group_rows: List[np.ndarray] = []
        self.group_dt: List[np.ndarray] = []
        self.group_ids: List[str] = []
        self.window_counts: List[int] = []

        # df index MUST equal embedding row index.
        for block_id, g in df.groupby(id_col, sort=False):
            bid = str(block_id)
            if selected_ids is not None and bid not in selected_ids:
                continue

            g = g.sort_values(time_col)
            rows = g.index.to_numpy(dtype=np.int64)
            if len(rows) <= self.window_size:
                continue

            dt = time_scaler.transform_times(g[time_col])
            self.group_rows.append(rows)
            self.group_dt.append(dt)
            self.group_ids.append(bid)
            self.window_counts.append(len(rows) - self.window_size)

        self.cumulative = np.cumsum(self.window_counts, dtype=np.int64)
        self.total = int(self.cumulative[-1]) if len(self.cumulative) else 0

        if self.total == 0:
            raise ValueError(
                f"No windows created with window_size={self.window_size}. "
                "Reduce --window-size or check sequence lengths."
            )

    def __len__(self) -> int:
        return self.total

    def __getitem__(self, idx: int):
        if idx < 0:
            idx += self.total
        if idx < 0 or idx >= self.total:
            raise IndexError(idx)

        gi = int(np.searchsorted(self.cumulative, idx, side="right"))
        prev = int(self.cumulative[gi - 1]) if gi > 0 else 0
        local = int(idx - prev)

        rows = self.group_rows[gi]
        dt = self.group_dt[gi]
        w = self.window_size

        x_rows = rows[local: local + w]
        target_row = int(rows[local + w])

        x = np.asarray(self.embeddings[x_rows], dtype=np.float32)
        t = np.asarray(dt[local: local + w], dtype=np.float32)
        y = np.asarray(self.embeddings[target_row], dtype=np.float32)

        if self.return_meta:
            return x, t, y, target_row, gi
        return x, t, y


# ============================================================================
# 6) SELF-SUPERVISED TEMPORAL MODEL
# ============================================================================

class TemporalPredictor(nn.Module):
    def __init__(
        self,
        emb_dim: int,
        time_dim: int,
        hidden_dim: int,
        layers: int,
        dropout: float,
    ):
        super().__init__()
        self.time2vec = Time2Vec(time_dim)
        self.gru = nn.GRU(
            input_size=emb_dim + time_dim,
            hidden_size=hidden_dim,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_dim, emb_dim)

    def forward(self, emb_seq: torch.Tensor, dt_seq: torch.Tensor) -> torch.Tensor:
        tv = self.time2vec(dt_seq.unsqueeze(-1))
        x = torch.cat([emb_seq, tv], dim=-1)
        out, _ = self.gru(x)
        pred = self.head(out[:, -1, :])
        return nn.functional.normalize(pred, dim=-1)


def cosine_prediction_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    target = nn.functional.normalize(target, dim=-1)
    return (1.0 - nn.functional.cosine_similarity(pred, target, dim=-1)).mean()


def train_temporal_model(
    model: nn.Module,
    train_loader: DataLoader,
    stop_loader: DataLoader,
    device: torch.device,
    epochs: int,
    patience: int,
    lr: float,
) -> dict:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_state = None
    best_stop = float("inf")
    wait = 0
    history = {"train_loss": [], "early_stop_loss": []}

    for epoch in range(1, epochs + 1):
        model.train()
        tr_losses = []

        for x, t, y in train_loader:
            x = x.to(device)
            t = t.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)
            pred = model(x, t)
            loss = cosine_prediction_loss(pred, y)
            loss.backward()
            optimizer.step()
            tr_losses.append(float(loss.item()))

        model.eval()
        st_losses = []
        with torch.no_grad():
            for x, t, y in stop_loader:
                x = x.to(device)
                t = t.to(device)
                y = y.to(device)
                pred = model(x, t)
                st_losses.append(float(cosine_prediction_loss(pred, y).item()))

        tr = float(np.mean(tr_losses))
        st = float(np.mean(st_losses))
        history["train_loss"].append(tr)
        history["early_stop_loss"].append(st)
        print(f"Epoch {epoch:02d} | train={tr:.6f} | internal-stop={st:.6f}")

        if st < best_stop - 1e-6:
            best_stop = st
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return history


# ============================================================================
# 7) EVENT + SEQUENCE SCORING
# ============================================================================

def score_events(
    model: nn.Module,
    dataset: SequenceWindowDataset,
    df: pd.DataFrame,
    id_col: str,
    time_col: str,
    device: torch.device,
    batch_size: int,
) -> pd.DataFrame:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    model.eval()

    target_rows: List[int] = []
    scores: List[float] = []

    with torch.no_grad():
        for x, t, y, target_row, _gi in loader:
            x = x.to(device)
            t = t.to(device)
            y = y.to(device)

            pred = model(x, t)
            y = nn.functional.normalize(y, dim=-1)
            sc = 1.0 - nn.functional.cosine_similarity(pred, y, dim=-1)

            target_rows.extend(target_row.cpu().numpy().astype(int).tolist())
            scores.extend(sc.cpu().numpy().astype(float).tolist())

    meta = df.loc[target_rows, [id_col, time_col]].copy()
    meta = meta.reset_index().rename(columns={"index": "row_index", id_col: "Node_block_id"})
    meta["event_score"] = scores
    return meta


def unit_vector(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-12)


def sequence_centroid(emb: np.ndarray) -> np.ndarray:
    return unit_vector(np.asarray(emb, dtype=np.float32).mean(axis=0))


def topk_mean(values: np.ndarray, fraction: float) -> float:
    if len(values) == 0:
        return 0.0
    k = max(1, int(math.ceil(len(values) * fraction)))
    return float(np.mean(np.sort(values)[-k:]))


def build_sequence_table(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    event_scores: pd.DataFrame,
    id_col: str,
    time_col: str,
    label_col: Optional[str],
    topk_fraction: float,
) -> pd.DataFrame:
    score_map: Dict[str, List[float]] = {}
    if len(event_scores):
        tmp_scores = event_scores.copy()
        tmp_scores["Node_block_id"] = tmp_scores["Node_block_id"].astype(str)
        score_map = tmp_scores.groupby("Node_block_id")["event_score"].apply(list).to_dict()

    rows = []
    for block_id, g in df.groupby(id_col, sort=False):
        g = g.sort_values(time_col)
        bid = str(block_id)
        idx = g.index.to_numpy(dtype=np.int64)
        c = sequence_centroid(np.asarray(embeddings[idx]))
        s = np.asarray(score_map.get(bid, []), dtype=np.float32)

        row = {
            "Node_block_id": bid,
            "start_time": g[time_col].min(),
            "end_time": g[time_col].max(),
            "n_events": int(len(g)),
            "anomaly_score": topk_mean(s, topk_fraction),
            "centroid": c,
        }
        binary = sequence_binary_label(g, label_col)
        if binary is not None:
            row["binary_label"] = int(binary)
        rows.append(row)

    out = pd.DataFrame(rows).sort_values("start_time", kind="mergesort").reset_index(drop=True)
    out["original_position"] = np.arange(len(out), dtype=int)
    return out


def mean_sequence_centroid(seq_df: pd.DataFrame) -> np.ndarray:
    return sequence_centroid(np.stack(seq_df["centroid"].to_numpy()))


# ============================================================================
# 8) VALIDATION-ONLY THRESHOLD CALIBRATION
# ============================================================================

def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(1.0 - np.dot(unit_vector(a), unit_vector(b)))


def recent_coherence(centroids: np.ndarray) -> float:
    if len(centroids) <= 1:
        return 1.0
    c = sequence_centroid(centroids)
    sims = np.asarray(centroids) @ c
    return float(np.clip(np.mean(sims), -1.0, 1.0))


def choose_effective_drift_windows(
    n_val_sequences: int,
    requested_reference: int,
    requested_recent: int,
) -> Tuple[int, int]:
    if n_val_sequences < 8:
        raise ValueError(
            "Validation split has too few sequences for drift calibration; need at least 8."
        )

    recent = min(requested_recent, max(2, n_val_sequences // 5))
    reference = min(requested_reference, max(3, n_val_sequences - recent - 1))

    while reference + recent >= n_val_sequences and reference > 3:
        reference -= 1
    while reference + recent >= n_val_sequences and recent > 2:
        recent -= 1

    if reference + recent >= n_val_sequences:
        raise ValueError("Could not select valid drift windows from validation split.")
    return int(reference), int(recent)


def rolling_drift_scores(
    seq_df: pd.DataFrame,
    reference_window: int,
    recent_window: int,
) -> np.ndarray:
    cents = np.stack(seq_df["centroid"].to_numpy())
    scores = []
    for i in range(reference_window + recent_window, len(cents) + 1):
        ref = cents[i - reference_window - recent_window: i - recent_window]
        rec = cents[i - recent_window: i]
        scores.append(cosine_distance(sequence_centroid(ref), sequence_centroid(rec)))
    return np.asarray(scores, dtype=np.float32)


# ============================================================================
# 9) CONTROLLED DRIFT SCENARIO CONSTRUCTION FROM SAME test.pkl
# ============================================================================

def _merge_anomalies_by_original_percentile(
    ordered_normals: pd.DataFrame,
    anomalies: pd.DataFrame,
    total_original: int,
) -> pd.DataFrame:
    """Interleave anomalies without changing their content or relative order."""
    normals = ordered_normals.copy().reset_index(drop=True)
    anomalies = anomalies.sort_values("original_position", kind="mergesort").copy()

    n_norm = len(normals)
    normal_items = []
    for i, (_, row) in enumerate(normals.iterrows()):
        # Evenly spread scenario-normal order over [0,1].
        key = (i + 0.5) / max(n_norm, 1)
        normal_items.append((key, 0, row.to_dict()))

    anomaly_items = []
    denom = max(total_original, 1)
    for _, row in anomalies.iterrows():
        key = (float(row["original_position"]) + 0.5) / denom
        anomaly_items.append((key, 1, row.to_dict()))

    merged = normal_items + anomaly_items
    # tie-break puts normal before anomaly, then stable Python sort preserves input order.
    merged.sort(key=lambda x: (x[0], x[1]))
    out = pd.DataFrame([item[2] for item in merged]).reset_index(drop=True)
    out["scenario_position"] = np.arange(len(out), dtype=int)
    return out


def build_scenarios(
    test_seq: pd.DataFrame,
    train_reference: np.ndarray,
    seed: int,
    sudden_drift_label_window: int,
    gradual_low: float,
    gradual_high: float,
    min_normal_sequences: int,
) -> Tuple[Dict[str, pd.DataFrame], dict]:
    if "binary_label" not in test_seq.columns:
        raise ValueError(
            "Experiments B/C require a label column to keep known anomalies separate "
            "from controlled legitimate drift. The detector itself never uses these labels."
        )

    base = test_seq.copy().reset_index(drop=True)
    normals = base[base["binary_label"] == 0].copy()
    anomalies = base[base["binary_label"] == 1].copy()

    if len(normals) < min_normal_sequences:
        raise ValueError(
            f"Need at least {min_normal_sequences} normal test sequences to construct "
            f"B/C; found {len(normals)}."
        )

    X = np.stack(normals["centroid"].to_numpy())
    unique_count = len(np.unique(np.round(X, 6), axis=0))
    if unique_count < 2:
        raise ValueError("Normal test sequence centroids do not contain two distinct semantic regimes.")

    km = KMeans(n_clusters=2, random_state=seed, n_init=20)
    cluster = km.fit_predict(X)
    normals["semantic_cluster"] = cluster.astype(int)

    centers = np.stack([unit_vector(c) for c in km.cluster_centers_])
    d_to_train = [cosine_distance(c, train_reference) for c in centers]
    old_cluster = int(np.argmin(d_to_train))
    new_cluster = 1 - old_cluster
    regime_distance = cosine_distance(centers[old_cluster], centers[new_cluster])

    normals["regime"] = np.where(
        normals["semantic_cluster"] == old_cluster,
        "OLD",
        "NEW",
    )

    # ------------------------------------------------------------------
    # A: original benchmark / no injected drift
    # ------------------------------------------------------------------
    A = base.sort_values("original_position", kind="mergesort").reset_index(drop=True)
    A["scenario_position"] = np.arange(len(A), dtype=int)
    A["scenario"] = "A"
    A["regime"] = "ORIGINAL"
    A["semantic_cluster"] = -1
    A["semantic_progress"] = np.nan
    A["scenario_label"] = np.where(A["binary_label"] == 1, "ANOMALY", "NORMAL")

    # ------------------------------------------------------------------
    # B: sudden drift: OLD normals -> NEW normals
    # ------------------------------------------------------------------
    old_n = normals[normals["regime"] == "OLD"].sort_values(
        "original_position", kind="mergesort"
    )
    new_n = normals[normals["regime"] == "NEW"].sort_values(
        "original_position", kind="mergesort"
    )

    if len(old_n) < 3 or len(new_n) < 3:
        raise ValueError(
            f"Semantic clustering is too imbalanced for a sudden-drift benchmark: "
            f"OLD={len(old_n)}, NEW={len(new_n)}."
        )

    sudden_normals = pd.concat([old_n, new_n], ignore_index=True)
    sudden_normals["semantic_progress"] = np.where(
        sudden_normals["regime"] == "OLD", 0.0, 1.0
    )

    B = _merge_anomalies_by_original_percentile(sudden_normals, anomalies, len(base))
    B["scenario"] = "B"

    # Anomalies keep anomaly ground truth. For legitimate NEW normal behavior,
    # only the transition window is labeled DRIFT; later NEW behavior is NEW NORMAL.
    B["scenario_label"] = "NORMAL"
    B.loc[B["binary_label"] == 1, "scenario_label"] = "ANOMALY"

    new_normal_positions = B.index[(B["binary_label"] == 0) & (B["regime"] == "NEW")].tolist()
    drift_window = min(sudden_drift_label_window, len(new_normal_positions))
    for idx in new_normal_positions[:drift_window]:
        B.loc[idx, "scenario_label"] = "DRIFT"

    sudden_start = int(new_normal_positions[0]) if new_normal_positions else None
    sudden_end = int(new_normal_positions[drift_window - 1]) if drift_window else None

    # ------------------------------------------------------------------
    # C: gradual drift by a changing MIXTURE of OLD and NEW normal regimes.
    # We do not alter any log content. OLD examples are concentrated early,
    # NEW examples late, with a broad overlap in the middle. This creates a
    # gradual distributional shift even when the two semantic clusters are
    # individually well separated.
    # ------------------------------------------------------------------
    old_g = old_n.copy().reset_index(drop=True)
    new_g = new_n.copy().reset_index(drop=True)

    # Deterministic scheduling keys in [0,1]. Power curves create overlap:
    # OLD -> early-heavy; NEW -> late-heavy.
    old_q = (np.arange(len(old_g), dtype=float) + 0.5) / max(len(old_g), 1)
    new_q = (np.arange(len(new_g), dtype=float) + 0.5) / max(len(new_g), 1)
    old_g["_mix_key"] = old_q ** 1.8
    new_g["_mix_key"] = 1.0 - (1.0 - new_q) ** 1.8

    gradual_normals = pd.concat([old_g, new_g], ignore_index=True)
    gradual_normals = gradual_normals.sort_values(
        ["_mix_key", "original_position"], kind="mergesort"
    ).reset_index(drop=True)

    # Progress is the controlled operating-regime transition position.
    if len(gradual_normals) > 1:
        gradual_normals["semantic_progress"] = np.arange(len(gradual_normals), dtype=float) / (len(gradual_normals) - 1)
    else:
        gradual_normals["semantic_progress"] = 0.0

    # Diagnostic: rolling fraction of NEW-regime normal sequences.
    mix_window = max(3, min(20, len(gradual_normals) // 5))
    is_new = (gradual_normals["regime"] == "NEW").astype(float)
    gradual_normals["rolling_new_regime_fraction"] = (
        is_new.rolling(window=mix_window, min_periods=1).mean().to_numpy()
    )
    gradual_normals = gradual_normals.drop(columns=["_mix_key"])

    C = _merge_anomalies_by_original_percentile(gradual_normals, anomalies, len(base))
    C["scenario"] = "C"
    C["scenario_label"] = "NORMAL"
    C.loc[C["binary_label"] == 1, "scenario_label"] = "ANOMALY"

    is_gradual_drift = (
        (C["binary_label"] == 0)
        & (C["semantic_progress"] >= gradual_low)
        & (C["semantic_progress"] <= gradual_high)
    )
    C.loc[is_gradual_drift, "scenario_label"] = "DRIFT"

    grad_positions = C.index[C["scenario_label"] == "DRIFT"].tolist()
    gradual_start = int(grad_positions[0]) if grad_positions else None
    gradual_end = int(grad_positions[-1]) if grad_positions else None

    meta = {
        "old_cluster": old_cluster,
        "new_cluster": new_cluster,
        "old_cluster_normal_sequences": int((normals["regime"] == "OLD").sum()),
        "new_cluster_normal_sequences": int((normals["regime"] == "NEW").sum()),
        "anomalous_sequences_preserved": int(len(anomalies)),
        "semantic_regime_cosine_distance": float(regime_distance),
        "distance_old_regime_to_train": float(d_to_train[old_cluster]),
        "distance_new_regime_to_train": float(d_to_train[new_cluster]),
        "B_sudden_drift_start_position": sudden_start,
        "B_sudden_drift_end_position": sudden_end,
        "B_drift_label_window": int(drift_window),
        "C_gradual_drift_start_position": gradual_start,
        "C_gradual_drift_end_position": gradual_end,
        "C_gradual_low": float(gradual_low),
        "C_gradual_high": float(gradual_high),
        "note": (
            "B/C are deterministic controlled-drift benchmark streams created from the same test.pkl. "
            "Messages, Node_block_id values, labels, and within-sequence timestamps are unchanged. "
            "Only sequence stream order and controlled drift ground-truth metadata are created."
        ),
    }
    return {"A": A, "B": B, "C": C}, meta



# ============================================================================
# 9B) MATERIALIZE CONTROLLED SCENARIOS FOR BASELINE REUSE
# ============================================================================

def materialize_scenario_event_dataset(
    original_test_df: pd.DataFrame,
    scenario_seq_df: pd.DataFrame,
    id_col: str,
    time_col: str,
    scenario_key: str,
    scenario_name: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Convert a sequence-level scenario into an event-level dataset.

    Returns
    -------
    baseline_ready:
        Contains ONLY the original test.pkl columns. Rows are ordered according
        to the controlled scenario. This is the file to use with baseline code.

    with_metadata:
        Contains the same rows plus scenario metadata such as scenario_position,
        scenario_label, regime, and original_position.

    Guarantees
    ----------
    - Raw log content is unchanged.
    - Original event labels are unchanged.
    - Node_block_id values are unchanged.
    - Timestamps are unchanged.
    - No event is added or removed.
    - For B/C, only the order of complete Node_block_id sequences changes.
    """
    required = {"Node_block_id", "scenario_position", "scenario_label"}
    missing = required - set(scenario_seq_df.columns)
    if missing:
        raise KeyError(
            f"Scenario {scenario_key} is missing required metadata columns: "
            f"{sorted(missing)}"
        )

    raw = original_test_df.copy()
    original_columns = list(raw.columns)

    raw["__original_test_row__"] = np.arange(len(raw), dtype=np.int64)
    raw["__scenario_id_key__"] = raw[id_col].astype(str)

    meta_cols = [
        "Node_block_id",
        "scenario_position",
        "scenario_label",
        "scenario",
        "regime",
        "semantic_cluster",
        "semantic_progress",
        "original_position",
    ]
    if "rolling_new_regime_fraction" in scenario_seq_df.columns:
        meta_cols.append("rolling_new_regime_fraction")

    meta_cols = [c for c in meta_cols if c in scenario_seq_df.columns]
    meta = scenario_seq_df[meta_cols].copy()
    meta["Node_block_id"] = meta["Node_block_id"].astype(str)

    if meta["Node_block_id"].duplicated().any():
        dup = meta.loc[
            meta["Node_block_id"].duplicated(), "Node_block_id"
        ].head(10).tolist()
        raise RuntimeError(
            f"Scenario {scenario_key} has duplicate Node_block_id entries: {dup}"
        )

    meta = meta.rename(columns={"Node_block_id": "__scenario_id_key__"})

    merged = raw.merge(
        meta,
        on="__scenario_id_key__",
        how="left",
        validate="many_to_one",
        sort=False,
    )

    if merged["scenario_position"].isna().any():
        missing_ids = (
            merged.loc[
                merged["scenario_position"].isna(), "__scenario_id_key__"
            ]
            .drop_duplicates()
            .head(20)
            .tolist()
        )
        raise RuntimeError(
            f"Scenario {scenario_key} could not map these Node_block_id values: "
            f"{missing_ids}"
        )

    # Global stream order follows scenario_position.
    # Event order inside each sequence remains timestamp/order based.
    merged = merged.sort_values(
        ["scenario_position", time_col, "__original_test_row__"],
        kind="mergesort",
    ).reset_index(drop=True)

    merged["scenario_event_position"] = np.arange(len(merged), dtype=np.int64)
    merged["event_position_in_sequence"] = (
        merged.groupby("__scenario_id_key__", sort=False).cumcount().astype(np.int64)
    )
    merged["scenario_name"] = scenario_name

    # Every original event must occur exactly once.
    if len(merged) != len(original_test_df):
        raise RuntimeError(
            f"Scenario {scenario_key} changed event count: "
            f"original={len(original_test_df)} scenario={len(merged)}"
        )

    observed_original_rows = set(
        merged["__original_test_row__"].astype(int).tolist()
    )
    expected_original_rows = set(range(len(original_test_df)))
    if observed_original_rows != expected_original_rows:
        raise RuntimeError(
            f"Scenario {scenario_key} lost or duplicated original test rows."
        )

    # This file should be drop-in compatible with baseline loaders.
    baseline_ready = merged[original_columns].copy()

    metadata_cols = [
        c for c in merged.columns
        if c not in {"__scenario_id_key__", "__original_test_row__"}
    ]
    with_metadata = merged[metadata_cols].copy()

    return baseline_ready, with_metadata


def save_scenario_datasets(
    original_test_df: pd.DataFrame,
    scenarios: Dict[str, pd.DataFrame],
    id_col: str,
    time_col: str,
    scenario_names: Dict[str, str],
    output_dir: Path,
) -> Dict[str, dict]:
    """
    Freeze A/B/C once so every baseline uses the exact same controlled streams.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    baseline_names = {
        "A": "test_A_original.pkl",
        "B": "test_B_sudden_drift.pkl",
        "C": "test_C_gradual_drift.pkl",
    }
    metadata_names = {
        "A": "test_A_original_with_metadata.pkl",
        "B": "test_B_sudden_drift_with_metadata.pkl",
        "C": "test_C_gradual_drift_with_metadata.pkl",
    }

    export_summary = {}

    for key in ["A", "B", "C"]:
        scenario_seq = scenarios[key]

        baseline_ready, with_metadata = materialize_scenario_event_dataset(
            original_test_df=original_test_df,
            scenario_seq_df=scenario_seq,
            id_col=id_col,
            time_col=time_col,
            scenario_key=key,
            scenario_name=scenario_names.get(key, key),
        )

        baseline_path = output_dir / baseline_names[key]
        metadata_path = output_dir / metadata_names[key]
        manifest_path = output_dir / f"manifest_{key}.csv"

        # New artifacts only. Never overwrite the original test.pkl.
        baseline_ready.to_pickle(baseline_path)
        with_metadata.to_pickle(metadata_path)
        dataframe_for_csv(scenario_seq).to_csv(manifest_path, index=False)

        export_summary[key] = {
            "scenario_name": scenario_names.get(key, key),
            "baseline_ready_dataset": str(baseline_path),
            "metadata_dataset": str(metadata_path),
            "sequence_manifest": str(manifest_path),
            "events": int(len(baseline_ready)),
            "sequences": int(scenario_seq["Node_block_id"].nunique()),
            "original_columns_preserved": list(baseline_ready.columns),
        }

    save_json(output_dir / "scenario_export_summary.json", export_summary)

    usage = """Controlled Drift Benchmark Files

Use these baseline-ready files with every baseline:
  A: test_A_original.pkl
  B: test_B_sudden_drift.pkl
  C: test_C_gradual_drift.pkl

Important:
- Original train.pkl, val.pkl, and test.pkl are never overwritten.
- Raw log messages, original labels, Node_block_id values, and timestamps are unchanged.
- For B/C, only the order of complete Node_block_id sequences is controlled.
- Do NOT globally re-sort B/C by the original timestamp across Node_block_id values,
  because that would undo the controlled drift stream.
- Within each Node_block_id, keep the original event/timestamp order.
- For drift-aware evaluation, use manifest_B.csv / manifest_C.csv or the
  *_with_metadata.pkl files.
"""
    (output_dir / "README_SCENARIOS.txt").write_text(
        usage, encoding="utf-8"
    )

    return export_summary


# ============================================================================
# 10) CAUSAL DRIFT / ANOMALY CLASSIFICATION
# ============================================================================

def classify_scenario(
    scenario_df: pd.DataFrame,
    anomaly_threshold: float,
    drift_threshold: float,
    reference_window: int,
    recent_window: int,
    persistence: int,
    min_coherence: float,
    online_adapt: bool,
    adapt_alpha: float,
) -> pd.DataFrame:
    """
    Strictly causal. Prediction at scenario position i uses only centroids with
    scenario_position <= i. No future evidence and no labels are used.
    """
    out = scenario_df.sort_values("scenario_position", kind="mergesort").reset_index(drop=True).copy()
    cents = np.stack(out["centroid"].to_numpy())

    preds: List[str] = []
    drift_scores: List[float] = []
    coherences: List[float] = []
    votes_list: List[int] = []

    drift_votes = 0
    adaptive_reference: Optional[np.ndarray] = None

    for i in range(len(out)):
        a_score = float(out.loc[i, "anomaly_score"])

        min_history_index = reference_window + recent_window - 1
        if i < min_history_index:
            d_score = 0.0
            coh = 1.0
            drift_votes = 0
            pred = "ANOMALY" if a_score > anomaly_threshold else "NORMAL"
        else:
            # Recent window includes the current sequence i. The reference window
            # ends immediately before it; there is no skipped sequence and no future data.
            rec_end = i + 1
            rec_start = rec_end - recent_window
            ref_end = rec_start
            ref_start = ref_end - reference_window

            ref = cents[ref_start:ref_end]
            rec = cents[rec_start:rec_end]

            if adaptive_reference is None:
                ref_c = sequence_centroid(ref)
            else:
                ref_c = adaptive_reference
            rec_c = sequence_centroid(rec)

            d_score = cosine_distance(ref_c, rec_c)
            coh = recent_coherence(rec)
            vote = (d_score > drift_threshold) and (coh >= min_coherence)
            drift_votes = drift_votes + 1 if vote else 0
            confirmed = drift_votes >= persistence

            if confirmed:
                pred = "DRIFT"
                if online_adapt:
                    if adaptive_reference is None:
                        adaptive_reference = ref_c.copy()
                    adaptive_reference = unit_vector(
                        (1.0 - adapt_alpha) * adaptive_reference + adapt_alpha * rec_c
                    )
            elif a_score > anomaly_threshold:
                pred = "ANOMALY"
            else:
                pred = "NORMAL"

        preds.append(pred)
        drift_scores.append(float(d_score))
        coherences.append(float(coh))
        votes_list.append(int(drift_votes))

    out["drift_score"] = drift_scores
    out["coherence"] = coherences
    out["drift_persistence_votes"] = votes_list
    out["prediction"] = preds
    out["binary_prediction"] = (out["prediction"] == "ANOMALY").astype(int)
    return out


# ============================================================================
# 11) METRICS
# ============================================================================

def standard_binary_metrics(df: pd.DataFrame) -> Optional[dict]:
    """
    Binary evaluation used for comparison with conventional baselines.

    Class 0 = legitimate non-anomalous behavior (NORMAL + DRIFT)
    Class 1 = ANOMALY

    Returns the full sklearn classification report so the behavior of
    BOTH class 0 and class 1 is visible.
    """
    if "binary_label" not in df.columns:
        return None

    y_true = df["binary_label"].astype(int).to_numpy()
    y_pred = df["binary_prediction"].astype(int).to_numpy()

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Class 0 (Normal/Drift)", "Class 1 (Anomaly)"],
        output_dict=True,
        zero_division=0,
    )

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    return {
        "classification_report": report,
        "confusion_matrix_class0_class1": cm.tolist(),
    }


def printable_binary_report(df: pd.DataFrame) -> Optional[str]:
    if "binary_label" not in df.columns:
        return None
    return classification_report(
        df["binary_label"].astype(int).to_numpy(),
        df["binary_prediction"].astype(int).to_numpy(),
        labels=[0, 1],
        target_names=["Class 0", "Class 1"],
        zero_division=0,
        digits=4,
    )


def printable_three_class_report(df: pd.DataFrame) -> Optional[str]:
    if "scenario_label" not in df.columns:
        return None

    y_true = df["scenario_label"].astype(str).str.upper()
    if "DRIFT" not in set(y_true):
        return None

    return classification_report(
        y_true,
        df["prediction"].astype(str).str.upper(),
        labels=["NORMAL", "ANOMALY", "DRIFT"],
        zero_division=0,
        digits=4,
    )


def scenario_three_class_metrics(df: pd.DataFrame) -> Optional[dict]:
    if "scenario_label" not in df.columns:
        return None
    y = df["scenario_label"].astype(str).str.upper()
    p = df["prediction"].astype(str).str.upper()
    labels = ["NORMAL", "ANOMALY", "DRIFT"]

    # For A, DRIFT is intentionally absent, so 3-class metrics are not claimed.
    if "DRIFT" not in set(y):
        return None

    return {
        "macro_f1": float(f1_score(y, p, labels=labels, average="macro", zero_division=0)),
        "confusion_matrix_normal_anomaly_drift": confusion_matrix(y, p, labels=labels).tolist(),
        "classification_report": classification_report(
            y, p, labels=labels, output_dict=True, zero_division=0
        ),
    }


def drift_specific_metrics(df: pd.DataFrame) -> Optional[dict]:
    """
    Timing-oriented drift metrics for controlled drift experiments B/C.

    Precision/Recall/F1 for DRIFT are already contained in the three-class
    classification report, so this function focuses only on detection timing.
    """
    if "scenario_label" not in df.columns or "DRIFT" not in set(df["scenario_label"]):
        return None

    gt_drift = df["scenario_label"] == "DRIFT"
    drift_positions = df.loc[gt_drift, "scenario_position"].astype(int).tolist()
    if not drift_positions:
        return None

    start, end = min(drift_positions), max(drift_positions)

    pred_positions = df.loc[
        (df["prediction"] == "DRIFT")
        & (df["scenario_position"] >= start)
        & (df["scenario_position"] <= end),
        "scenario_position",
    ].astype(int).tolist()

    delay = int(min(pred_positions) - start) if pred_positions else None

    return {
        "ground_truth_drift_start": int(start),
        "ground_truth_drift_end": int(end),
        "drift_detection_delay_sequences": delay,
        "missed_drift": bool(delay is None),
    }


# ============================================================================
# 12) SAVE HELPERS
# ============================================================================

def dataframe_for_csv(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "centroid" in out.columns:
        out = out.drop(columns=["centroid"])
    return out


def save_json(path: Path, obj: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


# ============================================================================
# 13) END-TO-END RUN
# ============================================================================


def load_yaml_config(path: str) -> dict:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"YAML config not found: {config_path.resolve()}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError("The YAML root must be a mapping/dictionary.")

    return cfg


def require_cfg(cfg: dict, *keys):
    cur = cfg
    traversed = []
    for key in keys:
        traversed.append(key)
        if not isinstance(cur, dict) or key not in cur:
            raise KeyError(
                "Missing YAML configuration key: " + ".".join(traversed)
            )
        cur = cur[key]
    return cur


def resolve_project_root(cfg: dict, config_path: str) -> Path:
    config_dir = Path(config_path).resolve().parent
    root_value = str(cfg.get("project", {}).get("root", ".."))
    root = Path(root_value)
    if not root.is_absolute():
        root = (config_dir / root).resolve()
    return root


def available_datasets(cfg: dict) -> List[str]:
    entries = require_cfg(cfg, "datasets", "entries")
    return [
        str(name)
        for name, spec in entries.items()
        if isinstance(spec, dict) and bool(spec.get("enabled", True))
    ]


def config_to_args(
    cfg: dict,
    dataset_name: str,
    config_path: str,
    cli_experiment: Optional[str] = None,
) -> SimpleNamespace:
    project_root = resolve_project_root(cfg, config_path)

    datasets_cfg = require_cfg(cfg, "datasets")
    entries = require_cfg(datasets_cfg, "entries")
    if dataset_name not in entries:
        raise KeyError(
            f"Unknown dataset '{dataset_name}'. Available: {list(entries.keys())}"
        )

    ds = entries[dataset_name]
    if not bool(ds.get("enabled", True)):
        raise ValueError(f"Dataset '{dataset_name}' is disabled.")

    dataset_root = Path(str(datasets_cfg.get("root", "datasets")))
    if not dataset_root.is_absolute():
        dataset_root = project_root / dataset_root

    # The YAML folder may contain nested split folders, for example:
    # BGL/1_BGL_Splitted_Datasets
    dataset_dir = (dataset_root / str(ds.get("folder", dataset_name))).resolve()
    files_cfg = require_cfg(datasets_cfg, "files")

    train_path = dataset_dir / str(ds.get("train", files_cfg.get("train", "train.pkl")))
    val_path = dataset_dir / str(ds.get("val", files_cfg.get("val", "val.pkl")))
    test_path = dataset_dir / str(ds.get("test", files_cfg.get("test", "test.pkl")))

    common_columns = dict(require_cfg(cfg, "columns"))
    dataset_columns = ds.get("columns", {}) or {}
    columns = {**common_columns, **dataset_columns}

    model = require_cfg(cfg, "model")
    training = require_cfg(cfg, "training")
    anomaly = require_cfg(cfg, "anomaly")
    drift = require_cfg(cfg, "drift")
    controlled = require_cfg(cfg, "controlled_drift")
    runtime = require_cfg(cfg, "runtime")
    output = require_cfg(cfg, "output")
    experiments = require_cfg(cfg, "experiments")

    enabled_experiments = [
        str(k) for k, v in experiments.items()
        if isinstance(v, dict) and bool(v.get("enabled", True))
    ]
    requested_experiment = cli_experiment or str(runtime.get("experiment", "all"))

    if requested_experiment != "all" and requested_experiment not in enabled_experiments:
        raise ValueError(
            f"Experiment '{requested_experiment}' is not enabled. "
            f"Enabled: {enabled_experiments}"
        )

    output_base = Path(str(output.get("root", "results_temporal_slm_paper5")))
    if not output_base.is_absolute():
        output_base = project_root / output_base

    output_root = output_base / dataset_name

    return SimpleNamespace(
        dataset_name=dataset_name,
        dataset_dir=str(dataset_dir),
        project_root=str(project_root),
        experiment=requested_experiment,

        train=str(train_path),
        val=str(val_path),
        test=str(test_path),

        id_col=str(columns.get("id", "Node_block_id")),
        message_col=columns.get("message"),
        timestamp_col=columns.get("timestamp"),
        label_col=columns.get("label"),

        slm_name=str(model["slm_name"]),
        seed=int(runtime.get("seed", 42)),
        cpu=bool(runtime.get("cpu_only", False)),

        train_internal_ratio=float(training["train_internal_ratio"]),
        window_size=int(training["window_size"]),
        batch_size=int(training["batch_size"]),
        embed_batch_size=int(training["embed_batch_size"]),
        epochs=int(training["epochs"]),
        patience=int(training["patience"]),
        lr=float(training["learning_rate"]),

        time_embed_dim=int(model["time_embed_dim"]),
        hidden_dim=int(model["gru_hidden"]),
        gru_layers=int(model["gru_layers"]),
        dropout=float(model["dropout"]),

        topk_fraction=float(anomaly["topk_fraction"]),
        anomaly_quantile=float(anomaly["threshold_quantile"]),
        drift_quantile=float(drift["threshold_quantile"]),

        reference_window=int(drift["reference_window"]),
        recent_window=int(drift["recent_window"]),
        persistence=int(drift["persistence"]),
        min_coherence=float(drift["min_coherence"]),
        adapt_alpha=float(drift["adapt_alpha"]),

        sudden_drift_label_window=int(controlled["sudden_drift_label_window"]),
        gradual_low=float(controlled["gradual_low"]),
        gradual_high=float(controlled["gradual_high"]),
        min_normal_sequences=int(controlled["min_normal_sequences"]),

        output_root=str(output_root),
        scenario_dataset_dir=str(
            output.get("scenario_dataset_dir", "benchmark_scenarios")
        ),
    )


def apply_yaml_globals(cfg: dict) -> None:
    global DATA, SCENARIOS, NORMAL_LABEL_STRINGS

    DATA = {}

    experiments = require_cfg(cfg, "experiments")
    SCENARIOS = {
        str(k): str(v.get("name", k))
        for k, v in experiments.items()
        if isinstance(v, dict)
    }

    normal_values = require_cfg(cfg, "labels", "normal_values")
    NORMAL_LABEL_STRINGS = {
        str(v).strip().lower() for v in normal_values
    }



def preflight_node_id_leakage_check(args) -> dict:
    """
    Run BEFORE any SLM/model/embedding work.

    Leakage definition:
        train Node_block_id ∩ val Node_block_id  must be empty
        train Node_block_id ∩ test Node_block_id must be empty
        val Node_block_id   ∩ test Node_block_id must be empty

    Repeated Node_block_id rows INSIDE one split are expected because one
    sequence contains multiple log events; they are not treated as leakage.
    """
    print("\n" + "=" * 78)
    print(f"[PREFLIGHT] Node_block_id leakage check | Dataset={args.dataset_name}")
    print("=" * 78)

    paths = {
        "train": Path(args.train),
        "val": Path(args.val),
        "test": Path(args.test),
    }

    for split_name, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(
                f"[PREFLIGHT] Missing {split_name} file: {path.resolve()}"
            )

    # Read the pickle files before any expensive SLM/model work.
    frames = {
        name: pd.read_pickle(path)
        for name, path in paths.items()
    }

    id_col = args.id_col

    for split_name, df in frames.items():
        if not isinstance(df, pd.DataFrame):
            raise TypeError(
                f"[PREFLIGHT] {split_name}.pkl must contain a pandas DataFrame."
            )

        if id_col not in df.columns:
            raise KeyError(
                f"[PREFLIGHT] '{id_col}' not found in {split_name}.pkl. "
                f"Available columns: {list(df.columns)}"
            )

        null_count = int(df[id_col].isna().sum())
        if null_count > 0:
            raise RuntimeError(
                f"[PREFLIGHT] {split_name}.pkl contains {null_count} rows "
                f"with null {id_col}. Fix them before training."
            )

    id_sets = {
        name: set(df[id_col].astype(str).unique())
        for name, df in frames.items()
    }

    overlaps = {
        "train∩val": id_sets["train"] & id_sets["val"],
        "train∩test": id_sets["train"] & id_sets["test"],
        "val∩test": id_sets["val"] & id_sets["test"],
    }

    print(
        f"train: rows={len(frames['train']):,} | "
        f"unique {id_col}={len(id_sets['train']):,}"
    )
    print(
        f"val  : rows={len(frames['val']):,} | "
        f"unique {id_col}={len(id_sets['val']):,}"
    )
    print(
        f"test : rows={len(frames['test']):,} | "
        f"unique {id_col}={len(id_sets['test']):,}"
    )

    leakage_found = False

    for name, overlap in overlaps.items():
        count = len(overlap)
        print(f"{name}: overlap={count:,}")

        if count > 0:
            leakage_found = True
            sample = sorted(overlap)[:20]
            print(f"  sample overlapping IDs: {sample}")

    if leakage_found:
        raise RuntimeError(
            f"[PREFLIGHT FAILED] Data leakage detected in dataset "
            f"'{args.dataset_name}' based on {id_col}. "
            "No embedding, training, threshold calibration, or scenario "
            "construction has been started."
        )

    print(
        f"[PREFLIGHT PASSED] No {id_col} overlap across train/val/test "
        f"for {args.dataset_name}."
    )

    return {
        "dataset": args.dataset_name,
        "id_column": id_col,
        "train_rows": int(len(frames["train"])),
        "val_rows": int(len(frames["val"])),
        "test_rows": int(len(frames["test"])),
        "train_unique_ids": int(len(id_sets["train"])),
        "val_unique_ids": int(len(id_sets["val"])),
        "test_unique_ids": int(len(id_sets["test"])),
        "train_val_overlap": 0,
        "train_test_overlap": 0,
        "val_test_overlap": 0,
        "status": "PASSED",
    }


@dataclass
class RunInfo:
    dataset_name: str
    train_file: str
    val_file: str
    test_file: str
    id_col: str
    message_col: str
    timestamp_col: str
    label_col: Optional[str]
    slm_name: str
    device: str
    seed: int
    train_internal_ratio: float
    window_size: int


def run(args) -> None:
    set_seed(args.seed)

    train_path = args.train or DATA["train"]
    val_path = args.val or DATA["val"]
    test_path = args.test or DATA["test"]

    print("=" * 78)
    print(
        f"Temporal-Semantic ADLS | Dataset={args.dataset_name} | A/B/C experiments"
    )
    print("=" * 78)
    print(f"DATASET DIR: {args.dataset_dir}")
    print(f"TRAIN: {train_path}")
    print(f"VAL  : {val_path}")
    print(f"TEST : {test_path}")

    train_df = load_pickle_read_only(train_path)
    val_df = load_pickle_read_only(val_path)
    test_df = load_pickle_read_only(test_path)

    id_col = args.id_col
    if id_col not in train_df.columns:
        raise KeyError(f"ID column '{id_col}' not in train columns: {list(train_df.columns)}")

    message_col = resolve_column(train_df, args.message_col, MESSAGE_CANDIDATES, True)
    time_col = resolve_column(train_df, args.timestamp_col, TIME_CANDIDATES, True)
    label_col = resolve_column(train_df, args.label_col, LABEL_CANDIDATES, False)

    for split_name, df in [("val", val_df), ("test", test_df)]:
        for col in [id_col, message_col, time_col]:
            if col not in df.columns:
                raise KeyError(f"{split_name} is missing required column '{col}'.")

    if label_col and (label_col not in val_df.columns or label_col not in test_df.columns):
        print(f"[warning] '{label_col}' is not available in every split; label metrics disabled.")
        label_col = None

    train_df = chronological_sort(normalize_timestamps(train_df, time_col), id_col, time_col)
    val_df = chronological_sort(normalize_timestamps(val_df, time_col), id_col, time_col)
    test_df = chronological_sort(normalize_timestamps(test_df, time_col), id_col, time_col)

    # Index is now the embedding row index for each split.
    train_df.index = np.arange(len(train_df))
    val_df.index = np.arange(len(val_df))
    test_df.index = np.arange(len(test_df))

    check_split_id_leakage(train_df, val_df, test_df, id_col)
    print("[OK] No Node_block_id overlap across train / val / test.")

    fit_ids, stop_ids = split_train_by_sequence_time(
        train_df, id_col, time_col, args.train_internal_ratio
    )
    print(
        f"[TRAIN internal split] fit={len(fit_ids)} sequences | "
        f"early-stop={len(stop_ids)} sequences"
    )

    out_root = Path(args.output_root)
    shared_dir = out_root / "shared"
    cache_dir = shared_dir / "embedding_cache"
    shared_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"[device] {device}")

    slm = SentenceTransformer(args.slm_name, device=str(device))

    train_emb = encode_to_memmap(
        train_df, train_path, message_col, slm, args.slm_name,
        cache_dir / "train", args.embed_batch_size
    )
    val_emb = encode_to_memmap(
        val_df, val_path, message_col, slm, args.slm_name,
        cache_dir / "val", args.embed_batch_size
    )
    test_emb = encode_to_memmap(
        test_df, test_path, message_col, slm, args.slm_name,
        cache_dir / "test", args.embed_batch_size
    )

    if train_emb.shape[1] != val_emb.shape[1] or train_emb.shape[1] != test_emb.shape[1]:
        raise RuntimeError("Embedding dimensions differ across splits.")

    # Time normalization is fitted on TRAIN-FIT only.
    time_scaler = TimeScaler()
    time_scaler.fit(train_df, id_col, time_col, fit_ids)

    train_ds = SequenceWindowDataset(
        train_df, train_emb, id_col, time_col, time_scaler,
        args.window_size, selected_ids=fit_ids, return_meta=False
    )
    stop_ds = SequenceWindowDataset(
        train_df, train_emb, id_col, time_col, time_scaler,
        args.window_size, selected_ids=stop_ids, return_meta=False
    )

    print(f"[windows] train={len(train_ds):,} | internal-stop={len(stop_ds):,}")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        drop_last=False, num_workers=0
    )
    stop_loader = DataLoader(
        stop_ds, batch_size=args.batch_size, shuffle=False,
        drop_last=False, num_workers=0
    )

    model = TemporalPredictor(
        emb_dim=int(train_emb.shape[1]),
        time_dim=args.time_embed_dim,
        hidden_dim=args.hidden_dim,
        layers=args.gru_layers,
        dropout=args.dropout,
    ).to(device)

    history = train_temporal_model(
        model, train_loader, stop_loader, device,
        args.epochs, args.patience, args.lr
    )
    torch.save(model.state_dict(), shared_dir / "temporal_model.pt")

    # ------------------------------------------------------------------------
    # VAL only -> thresholds
    # ------------------------------------------------------------------------
    val_score_ds = SequenceWindowDataset(
        val_df, val_emb, id_col, time_col, time_scaler,
        args.window_size, selected_ids=None, return_meta=True
    )
    val_events = score_events(
        model, val_score_ds, val_df, id_col, time_col, device, args.batch_size
    )
    val_seq = build_sequence_table(
        val_df, val_emb, val_events, id_col, time_col, label_col, args.topk_fraction
    )

    anomaly_threshold = float(
        np.quantile(val_seq["anomaly_score"].to_numpy(), args.anomaly_quantile)
    )

    effective_ref, effective_recent = choose_effective_drift_windows(
        len(val_seq), args.reference_window, args.recent_window
    )
    val_d_scores = rolling_drift_scores(val_seq, effective_ref, effective_recent)
    drift_threshold = float(np.quantile(val_d_scores, args.drift_quantile))

    print(f"[thresholds from VAL only] anomaly={anomaly_threshold:.6f}")
    print(
        f"[thresholds from VAL only] drift={drift_threshold:.6f} | "
        f"reference_window={effective_ref} recent_window={effective_recent}"
    )

    # ------------------------------------------------------------------------
    # TEST event anomaly scores are computed once. Scenario order is applied
    # only afterward at sequence level.
    # ------------------------------------------------------------------------
    test_score_ds = SequenceWindowDataset(
        test_df, test_emb, id_col, time_col, time_scaler,
        args.window_size, selected_ids=None, return_meta=True
    )
    test_events = score_events(
        model, test_score_ds, test_df, id_col, time_col, device, args.batch_size
    )
    test_events.to_csv(shared_dir / "test_event_scores.csv", index=False)

    test_seq = build_sequence_table(
        test_df, test_emb, test_events, id_col, time_col, label_col, args.topk_fraction
    )

    # Train reference only orients OLD vs NEW semantic regimes in B/C.
    train_centroid_rows = []
    for _, g in train_df.groupby(id_col, sort=False):
        idx = g.index.to_numpy(dtype=np.int64)
        train_centroid_rows.append(sequence_centroid(np.asarray(train_emb[idx])))
    train_reference = sequence_centroid(np.stack(train_centroid_rows))

    scenarios, scenario_meta = build_scenarios(
        test_seq,
        train_reference,
        seed=args.seed,
        sudden_drift_label_window=args.sudden_drift_label_window,
        gradual_low=args.gradual_low,
        gradual_high=args.gradual_high,
        min_normal_sequences=args.min_normal_sequences,
    )
    save_json(shared_dir / "scenario_generation_metadata.json", scenario_meta)

    # ------------------------------------------------------------------------
    # Freeze A/B/C ONCE inside datasets/<dataset>/scenarios for baseline reuse.
    # Original train.pkl, val.pkl and test.pkl remain unchanged.
    # ------------------------------------------------------------------------
    scenario_dataset_dir = Path(args.dataset_dir) / args.scenario_dataset_dir
    export_summary = save_scenario_datasets(
        original_test_df=test_df,
        scenarios=scenarios,
        id_col=id_col,
        time_col=time_col,
        scenario_names=SCENARIOS,
        output_dir=scenario_dataset_dir,
    )
    print(
        f"[scenario export] Reusable A/B/C datasets: "
        f"{scenario_dataset_dir.resolve()}"
    )
    for scenario_key in ["A", "B", "C"]:
        print(
            f"  {scenario_key}: "
            f"{Path(export_summary[scenario_key]['baseline_ready_dataset']).name}"
        )

    selected = ["A", "B", "C"] if args.experiment == "all" else [args.experiment]
    summary = {}

    for key in selected:
        scenario_df = scenarios[key]
        scenario_dir = out_root / key
        scenario_dir.mkdir(parents=True, exist_ok=True)

        # Save transparent benchmark manifest BEFORE predictions.
        dataframe_for_csv(scenario_df).to_csv(
            scenario_dir / "scenario_manifest.csv", index=False
        )

        non_adaptive_df = classify_scenario(
            scenario_df,
            anomaly_threshold,
            drift_threshold,
            effective_ref,
            effective_recent,
            args.persistence,
            args.min_coherence,
            online_adapt=False,
            adapt_alpha=args.adapt_alpha,
        )
        drift_adaptive_df = classify_scenario(
            scenario_df,
            anomaly_threshold,
            drift_threshold,
            effective_ref,
            effective_recent,
            args.persistence,
            args.min_coherence,
            online_adapt=True,
            adapt_alpha=args.adapt_alpha,
        )

        dataframe_for_csv(non_adaptive_df).to_csv(
            scenario_dir / "test_predictions_NON_ADAPTIVE.csv", index=False
        )
        dataframe_for_csv(drift_adaptive_df).to_csv(
            scenario_dir / "test_predictions_DRIFT_ADAPTIVE.csv", index=False
        )

        metrics = {
            "scenario": key,
            "scenario_name": SCENARIOS[key],
            "non_adaptive": {
                "standard_binary": standard_binary_metrics(non_adaptive_df),
                "three_class": scenario_three_class_metrics(non_adaptive_df),
                "drift_specific": drift_specific_metrics(non_adaptive_df),
            },
            "drift_adaptive": {
                "standard_binary": standard_binary_metrics(drift_adaptive_df),
                "three_class": scenario_three_class_metrics(drift_adaptive_df),
                "drift_specific": drift_specific_metrics(drift_adaptive_df),
            },
        }
        save_json(scenario_dir / "metrics.json", metrics)

        # Save classification reports as easy-to-read CSV tables as well.
        for mode_key, mode_label in [
            ("non_adaptive", "NON_ADAPTIVE"),
            ("drift_adaptive", "DRIFT_ADAPTIVE"),
        ]:
            binary_metrics = metrics[mode_key]["standard_binary"]
            if binary_metrics and binary_metrics.get("classification_report"):
                pd.DataFrame(
                    binary_metrics["classification_report"]
                ).T.to_csv(
                    scenario_dir / f"classification_report_BINARY_{mode_label}.csv"
                )

            three_metrics = metrics[mode_key]["three_class"]
            if three_metrics and three_metrics.get("classification_report"):
                pd.DataFrame(
                    three_metrics["classification_report"]
                ).T.to_csv(
                    scenario_dir / f"classification_report_3CLASS_{mode_label}.csv"
                )

        summary[key] = metrics

        print("\n" + "-" * 78)
        print(f"Experiment {key}: {SCENARIOS[key]}")
        print("-" * 78)

        for display_name, mode_key, result_df in [
            ("NON-ADAPTIVE", "non_adaptive", non_adaptive_df),
            ("DRIFT-ADAPTIVE", "drift_adaptive", drift_adaptive_df),
        ]:
            print(f"\n[{display_name}] Binary classification report")
            binary_text = printable_binary_report(result_df)
            print(binary_text if binary_text else "Binary labels unavailable.")

            three_text = printable_three_class_report(result_df)
            if three_text:
                print(f"[{display_name}] Three-class classification report")
                print(three_text)

            d = metrics[mode_key]["drift_specific"]
            if d:
                print(
                    f"[{display_name}] Drift detection delay (sequences): "
                    f"{d['drift_detection_delay_sequences']} | "
                    f"missed_drift={d['missed_drift']}"
                )

    run_info = RunInfo(
        dataset_name=args.dataset_name,
        train_file=train_path,
        val_file=val_path,
        test_file=test_path,
        id_col=id_col,
        message_col=message_col,
        timestamp_col=time_col,
        label_col=label_col,
        slm_name=args.slm_name,
        device=str(device),
        seed=args.seed,
        train_internal_ratio=args.train_internal_ratio,
        window_size=args.window_size,
    )

    save_json(shared_dir / "run_info.json", asdict(run_info))
    save_json(shared_dir / "training_history.json", history)
    save_json(shared_dir / "all_selected_metrics.json", summary)

    print("\n" + "=" * 78)
    print(f"DONE. Results: {out_root.resolve()}")
    print("Original train.pkl / val.pkl / test.pkl were never modified.")
    print("=" * 78)


# ============================================================================
# 14) CLI
# ============================================================================

def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument(
        "--config",
        default="config/temporal_slm_config.yaml",
        help="YAML configuration file",
    )
    p.add_argument(
        "--dataset",
        default=None,
        help=(
            "BGL, HDFS, TH_1G, SP_150MB_ratio, or all. "
            "BGL is configured at datasets/BGL/1_BGL_Splitted_Datasets/. "
            "If omitted, runtime.dataset from YAML is used."
        ),
    )
    p.add_argument(
        "--experiment",
        choices=["A", "B", "C", "all"],
        default=None,
        help="Override runtime.experiment from YAML",
    )
    p.add_argument(
        "--check-leakage-only",
        action="store_true",
        help=(
            "Check Node_block_id overlap for all selected datasets and exit "
            "before embeddings/training."
        ),
    )
    return p


def validate_args(args) -> None:
    if not (0.5 < args.train_internal_ratio < 1.0):
        raise ValueError("training.train_internal_ratio must be between 0.5 and 1.0")
    if args.window_size < 1:
        raise ValueError("training.window_size must be >= 1")
    if not (0.0 < args.topk_fraction <= 1.0):
        raise ValueError("anomaly.topk_fraction must be in (0,1]")
    if not (0.5 < args.anomaly_quantile < 1.0):
        raise ValueError("anomaly.threshold_quantile must be in (0.5,1)")
    if not (0.5 < args.drift_quantile < 1.0):
        raise ValueError("drift.threshold_quantile must be in (0.5,1)")
    if not (0.0 <= args.gradual_low < args.gradual_high <= 1.0):
        raise ValueError(
            "Require 0 <= controlled_drift.gradual_low "
            "< controlled_drift.gradual_high <= 1"
        )
    if args.persistence < 1:
        raise ValueError("drift.persistence must be >= 1")


def main() -> None:
    cli = parser().parse_args()
    cfg = load_yaml_config(cli.config)
    apply_yaml_globals(cfg)

    enabled = available_datasets(cfg)
    runtime = require_cfg(cfg, "runtime")
    requested_dataset = cli.dataset or str(runtime.get("dataset", "BGL"))

    if requested_dataset == "all":
        selected = enabled
    else:
        if requested_dataset not in enabled:
            raise ValueError(
                f"Dataset '{requested_dataset}' is not enabled. "
                f"Enabled: {enabled}"
            )
        selected = [requested_dataset]

    print(f"[datasets] Selected: {', '.join(selected)}")

    # --------------------------------------------------------------
    # PHASE 0: PRECHECK EVERY SELECTED DATASET FIRST.
    # Nothing expensive begins unless ALL selected datasets pass.
    # --------------------------------------------------------------
    prepared_args = []
    preflight_reports = []

    for dataset_name in selected:
        args = config_to_args(
            cfg=cfg,
            dataset_name=dataset_name,
            config_path=cli.config,
            cli_experiment=cli.experiment,
        )
        validate_args(args)

        report = preflight_node_id_leakage_check(args)
        prepared_args.append(args)
        preflight_reports.append(report)

    print("\n" + "=" * 78)
    print("[PREFLIGHT SUMMARY] ALL SELECTED DATASETS PASSED")
    print("=" * 78)
    for report in preflight_reports:
        print(
            f"{report['dataset']}: "
            f"train={report['train_unique_ids']:,} IDs | "
            f"val={report['val_unique_ids']:,} IDs | "
            f"test={report['test_unique_ids']:,} IDs | "
            "overlap=0"
        )

    if cli.check_leakage_only:
        print("\nLeakage-only mode complete. No model work was started.")
        return

    # --------------------------------------------------------------
    # PHASE 1+: embeddings / training / calibration / A-B-C scenarios
    # --------------------------------------------------------------
    for args in prepared_args:
        run(args)


if __name__ == "__main__":
    main()
