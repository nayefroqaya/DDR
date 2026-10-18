#!/usr/bin/env python3
"""
Final Temporal-Semantic ADLS: one model, three experiments
===========================================================

A = ORIGINAL BENCHMARK
    Uses test.pkl in its original chronological Node_block_id order.

B = CONTROLLED SUDDEN DRIFT
    Uses the SAME test.pkl. No log text, Node_block_id, event label, or
    within-sequence timestamp is changed. Normal sequences are separated into
    two semantic regimes using frozen SLM sequence centroids; the regime closest
    to TRAIN is placed first and the second regime is placed after a change
    point. Existing anomalous sequences are preserved and interleaved.

C = CONTROLLED GRADUAL DRIFT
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
- VAL is split chronologically into calibration and drift-development portions; all drift hyperparameters are selected only from validation.
- TEST is used only after the model and thresholds are locked.
- TRAIN labels are used only to select normal Node_block_id sequences for one-class model fitting.
- VAL labels are used only to identify normal validation sequences for one-class score calibration and threshold selection.
- TEST labels are never used for model fitting, score calibration, or threshold selection.
- For B/C only, TEST labels are used by the BENCHMARK CONSTRUCTOR to keep known
  anomalies out of the legitimate drift regimes and to create transparent
  controlled drift ground truth. These labels are never passed to the detector.
- Drift-Adaptive reference updates are strictly causal and label-free.

MODEL
-----
processed_EventTemplate -> Template-ID embedding
processed_EventTemplate -> frozen MiniLM semantic embedding
Timestamp -> log-scaled inter-event time -> Time2Vec

[Template embedding + MiniLM embedding + Time2Vec]
        -> Attention-GRU
        -> next-template classification head
        -> next-semantic-embedding prediction head
        -> next-time-gap prediction head

The three surprise components are robustly normalized using VAL only and combined:
    anomaly_event_score =
        alpha * template_surprise
      + beta  * semantic_surprise
      + gamma * time_surprise

Sequence anomaly score = mean of the top-k event anomaly scores.
Validation-tuned semantic + template-distribution + temporal shift + agreement + persistence -> drift decision.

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
import itertools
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
    "processed_EventTemplate",
    "Processed_EventTemplate",
    "processed_event_template",
    "EventTemplate",
    "event_template",
    "message",
    "Message",
    "LogMessage",
    "log_message",
    "Content",
    "content",
    "log",
    "Log",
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


def partition_sequence_ids_by_label(
    df: pd.DataFrame,
    id_col: str,
    label_col: str,
) -> Tuple[set, set]:
    """
    Semi-supervised one-class partition of TRAIN sequence IDs.

    A sequence is NORMAL only if every event in that Node_block_id has a
    recognized normal label. If any event is anomalous/non-normal, the whole
    sequence is assigned to the anomalous set.

    These labels are used only for TRAIN selection, never as targets for the
    Attention-GRU.
    """
    if not label_col or label_col not in df.columns:
        raise ValueError(
            "Normal-only semi-supervised training requires a TRAIN label column."
        )

    normal_ids: set = set()
    anomalous_ids: set = set()

    for block_id, group in df.groupby(id_col, sort=False):
        y = sequence_binary_label(group, label_col)
        bid = str(block_id)

        if y == 0:
            normal_ids.add(bid)
        else:
            anomalous_ids.add(bid)

    if normal_ids & anomalous_ids:
        raise RuntimeError(
            "Internal error: a Node_block_id was assigned to both normal and anomalous sets."
        )

    return normal_ids, anomalous_ids




def split_validation_ids_chronologically(
    df: pd.DataFrame,
    id_col: str,
    time_col: str,
    calibration_fraction: float,
) -> Tuple[set, set]:
    """
    Split validation Node_block_id values chronologically into:
      - calibration IDs
      - drift-development IDs

    The split is sequence-level; a Node_block_id can never appear in both.
    """
    summary = (
        df.groupby(id_col, sort=False)[time_col]
        .min()
        .reset_index()
        .sort_values(time_col, kind="mergesort")
        .reset_index(drop=True)
    )

    ids = summary[id_col].astype(str).tolist()

    if len(ids) < 8:
        raise ValueError(
            "Validation split needs at least 8 sequences for calibration/development."
        )

    cut = int(round(len(ids) * calibration_fraction))
    cut = max(4, min(cut, len(ids) - 4))

    calibration_ids = set(ids[:cut])
    development_ids = set(ids[cut:])

    if calibration_ids & development_ids:
        raise RuntimeError(
            "Validation calibration/development sequence overlap detected."
        )

    return calibration_ids, development_ids


def filter_sequence_table_by_ids(
    seq_df: pd.DataFrame,
    ids: set,
) -> pd.DataFrame:
    return (
        seq_df[
            seq_df["Node_block_id"].astype(str).isin(ids)
        ]
        .sort_values("original_position", kind="mergesort")
        .reset_index(drop=True)
        .copy()
    )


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
# 5) TEMPLATE VOCABULARY + LAZY WINDOW DATASET
# ============================================================================

class TemplateVocabulary:
    """
    Vocabulary derived from processed_EventTemplate text.

    ID 0 is reserved for templates not seen in TRAIN.
    In semi-supervised one-class mode, TRAIN labels are used only before this
    class to select normal training sequences. The vocabulary itself is fitted
    only on the normal TRAIN-fit subset.
    """
    UNK_TOKEN = "<UNK>"
    UNK_ID = 0

    def __init__(self):
        self.template_to_id: Dict[str, int] = {self.UNK_TOKEN: self.UNK_ID}
        self.id_to_template: List[str] = [self.UNK_TOKEN]

    def fit(self, values: Sequence[str]) -> None:
        counts = pd.Series([str(v) for v in values]).value_counts()
        # Frequency order gives stable/common templates smaller IDs.
        for template in counts.index.tolist():
            if template not in self.template_to_id:
                self.template_to_id[template] = len(self.id_to_template)
                self.id_to_template.append(template)

    def encode(self, values: Sequence[str]) -> np.ndarray:
        return np.asarray(
            [self.template_to_id.get(str(v), self.UNK_ID) for v in values],
            dtype=np.int64,
        )

    def __len__(self) -> int:
        return len(self.id_to_template)

    def to_dict(self) -> dict:
        return {
            "unknown_id": self.UNK_ID,
            "vocab_size": len(self),
            "templates": self.id_to_template,
        }


class SequenceWindowDataset(Dataset):
    """
    Each sample stays strictly inside one Node_block_id.

    Input:
        previous WINDOW_SIZE template IDs
        previous WINDOW_SIZE MiniLM embeddings
        previous WINDOW_SIZE normalized time gaps

    Targets:
        next template ID
        next MiniLM embedding
        next normalized time gap
    """
    def __init__(
        self,
        df: pd.DataFrame,
        semantic_embeddings: np.ndarray,
        template_ids: np.ndarray,
        id_col: str,
        time_col: str,
        time_scaler: TimeScaler,
        window_size: int,
        selected_ids: Optional[set] = None,
        return_meta: bool = False,
    ):
        self.semantic_embeddings = semantic_embeddings
        self.template_ids = np.asarray(template_ids, dtype=np.int64)
        self.window_size = int(window_size)
        self.return_meta = return_meta

        self.group_rows: List[np.ndarray] = []
        self.group_dt: List[np.ndarray] = []
        self.group_ids: List[str] = []
        self.window_counts: List[int] = []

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
                "Reduce training.window_size or check sequence lengths."
            )

    def __len__(self) -> int:
        return self.total

    def __getitem__(self, idx: int):
        if idx < 0:
            idx += self.total
        if idx < 0 or idx >= self.total:
            raise IndexError(idx)

        gi = int(np.searchsorted(self.cumulative, idx, side="right"))
        previous = int(self.cumulative[gi - 1]) if gi > 0 else 0
        local = int(idx - previous)

        rows = self.group_rows[gi]
        dt = self.group_dt[gi]
        w = self.window_size

        input_rows = rows[local: local + w]
        target_row = int(rows[local + w])

        template_seq = self.template_ids[input_rows]
        semantic_seq = np.asarray(
            self.semantic_embeddings[input_rows], dtype=np.float32
        )
        time_seq = np.asarray(dt[local: local + w], dtype=np.float32)

        target_template = np.int64(self.template_ids[target_row])
        target_semantic = np.asarray(
            self.semantic_embeddings[target_row], dtype=np.float32
        )
        target_time = np.float32(dt[local + w])

        sample = (
            template_seq,
            semantic_seq,
            time_seq,
            target_template,
            target_semantic,
            target_time,
        )

        if self.return_meta:
            return (*sample, target_row, gi)
        return sample


# ============================================================================
# 6) MULTI-HEAD ATTENTION-GRU
# ============================================================================

class AttentionPooling(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, sequence_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # sequence_states: [B,T,H]
        logits = self.score(sequence_states).squeeze(-1)  # [B,T]
        weights = torch.softmax(logits, dim=1)
        context = torch.sum(sequence_states * weights.unsqueeze(-1), dim=1)
        return context, weights


class MultiHeadAttentionGRU(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        semantic_dim: int,
        template_embed_dim: int,
        time_dim: int,
        hidden_dim: int,
        layers: int,
        dropout: float,
    ):
        super().__init__()

        self.template_embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=template_embed_dim,
        )
        self.time2vec = Time2Vec(time_dim)

        input_dim = template_embed_dim + semantic_dim + time_dim

        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )

        self.attention = AttentionPooling(hidden_dim)

        # Combine attention context and final causal hidden state.
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Head 1: next template
        self.template_head = nn.Linear(hidden_dim, vocab_size)

        # Head 2: next semantic MiniLM embedding
        self.semantic_head = nn.Linear(hidden_dim, semantic_dim)

        # Head 3: next normalized time gap
        self.time_head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        template_seq: torch.Tensor,
        semantic_seq: torch.Tensor,
        time_seq: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:

        template_vec = self.template_embedding(template_seq.long())
        time_vec = self.time2vec(time_seq.unsqueeze(-1))

        x = torch.cat([template_vec, semantic_seq, time_vec], dim=-1)

        states, _ = self.gru(x)
        context, attention_weights = self.attention(states)

        final_state = states[:, -1, :]
        h = self.fusion(torch.cat([context, final_state], dim=-1))

        template_logits = self.template_head(h)

        semantic_pred = self.semantic_head(h)
        semantic_pred = nn.functional.normalize(semantic_pred, dim=-1)

        time_pred = self.time_head(h).squeeze(-1)

        return template_logits, semantic_pred, time_pred, attention_weights


def multi_head_loss(
    outputs,
    target_template: torch.Tensor,
    target_semantic: torch.Tensor,
    target_time: torch.Tensor,
    template_weight: float,
    semantic_weight: float,
    time_weight: float,
    label_smoothing: float,
) -> Tuple[torch.Tensor, dict]:

    template_logits, semantic_pred, time_pred, _ = outputs

    template_loss = nn.functional.cross_entropy(
        template_logits,
        target_template.long(),
        label_smoothing=label_smoothing,
    )

    target_semantic = nn.functional.normalize(target_semantic, dim=-1)
    semantic_loss = (
        1.0
        - nn.functional.cosine_similarity(
            semantic_pred, target_semantic, dim=-1
        )
    ).mean()

    time_loss = nn.functional.smooth_l1_loss(
        time_pred,
        target_time.float(),
    )

    total = (
        template_weight * template_loss
        + semantic_weight * semantic_loss
        + time_weight * time_loss
    )

    return total, {
        "template": float(template_loss.detach().item()),
        "semantic": float(semantic_loss.detach().item()),
        "time": float(time_loss.detach().item()),
        "total": float(total.detach().item()),
    }


def train_temporal_model(
    model: nn.Module,
    train_loader: DataLoader,
    stop_loader: DataLoader,
    device: torch.device,
    epochs: int,
    patience: int,
    lr: float,
    template_weight: float,
    semantic_weight: float,
    time_weight: float,
    label_smoothing: float,
    weight_decay: float,
    grad_clip: float,
) -> dict:

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    best_state = None
    best_stop = float("inf")
    wait = 0

    history = {
        "train_total": [],
        "train_template": [],
        "train_semantic": [],
        "train_time": [],
        "early_stop_total": [],
        "early_stop_template": [],
        "early_stop_semantic": [],
        "early_stop_time": [],
    }

    for epoch in range(1, epochs + 1):
        model.train()
        train_parts = {
            "total": [],
            "template": [],
            "semantic": [],
            "time": [],
        }

        for (
            template_seq,
            semantic_seq,
            time_seq,
            target_template,
            target_semantic,
            target_time,
        ) in train_loader:

            template_seq = template_seq.to(device)
            semantic_seq = semantic_seq.to(device)
            time_seq = time_seq.to(device)
            target_template = target_template.to(device)
            target_semantic = target_semantic.to(device)
            target_time = target_time.to(device)

            optimizer.zero_grad(set_to_none=True)

            outputs = model(template_seq, semantic_seq, time_seq)
            loss, parts = multi_head_loss(
                outputs,
                target_template,
                target_semantic,
                target_time,
                template_weight,
                semantic_weight,
                time_weight,
                label_smoothing,
            )

            loss.backward()

            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            optimizer.step()

            for key in train_parts:
                train_parts[key].append(parts[key])

        model.eval()
        stop_parts = {
            "total": [],
            "template": [],
            "semantic": [],
            "time": [],
        }

        with torch.no_grad():
            for (
                template_seq,
                semantic_seq,
                time_seq,
                target_template,
                target_semantic,
                target_time,
            ) in stop_loader:

                template_seq = template_seq.to(device)
                semantic_seq = semantic_seq.to(device)
                time_seq = time_seq.to(device)
                target_template = target_template.to(device)
                target_semantic = target_semantic.to(device)
                target_time = target_time.to(device)

                outputs = model(template_seq, semantic_seq, time_seq)

                _, parts = multi_head_loss(
                    outputs,
                    target_template,
                    target_semantic,
                    target_time,
                    template_weight,
                    semantic_weight,
                    time_weight,
                    label_smoothing,
                )

                for key in stop_parts:
                    stop_parts[key].append(parts[key])

        epoch_train = {
            key: float(np.mean(values))
            for key, values in train_parts.items()
        }
        epoch_stop = {
            key: float(np.mean(values))
            for key, values in stop_parts.items()
        }

        for key in ["total", "template", "semantic", "time"]:
            history[f"train_{key}"].append(epoch_train[key])
            history[f"early_stop_{key}"].append(epoch_stop[key])

        print(
            f"Epoch {epoch:02d} | "
            f"train={epoch_train['total']:.5f} "
            f"(T={epoch_train['template']:.4f}, "
            f"S={epoch_train['semantic']:.4f}, "
            f"Time={epoch_train['time']:.4f}) | "
            f"stop={epoch_stop['total']:.5f}"
        )

        stop_total = epoch_stop["total"]

        if stop_total < best_stop - 1e-6:
            best_stop = stop_total
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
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
# 7) MULTI-COMPONENT EVENT + SEQUENCE ANOMALY SCORING
# ============================================================================

class RobustComponentCalibrator:
    """
    Robustly scales each anomaly component using validation data only.

    z_robust = max(0, (x - median) / robust_scale)

    This is important because template NLL, cosine distance and time error have
    different numerical ranges.
    """
    def __init__(self):
        self.stats: Dict[str, dict] = {}

    @staticmethod
    def _fit_one(values: np.ndarray) -> dict:
        values = np.asarray(values, dtype=np.float64)
        med = float(np.median(values))
        mad = float(np.median(np.abs(values - med)))
        scale = 1.4826 * mad

        if scale < 1e-8:
            scale = float(np.std(values))
        if scale < 1e-8:
            scale = 1.0

        return {
            "median": med,
            "mad": mad,
            "scale": scale,
        }

    def fit(self, event_df: pd.DataFrame) -> None:
        for col in [
            "template_surprise_raw",
            "semantic_surprise_raw",
            "time_surprise_raw",
        ]:
            self.stats[col] = self._fit_one(event_df[col].to_numpy())

    def transform(self, event_df: pd.DataFrame) -> pd.DataFrame:
        out = event_df.copy()

        mapping = {
            "template_surprise_raw": "template_surprise",
            "semantic_surprise_raw": "semantic_surprise",
            "time_surprise_raw": "time_surprise",
        }

        for raw_col, scaled_col in mapping.items():
            stat = self.stats[raw_col]
            z = (
                out[raw_col].astype(float).to_numpy()
                - stat["median"]
            ) / (stat["scale"] + 1e-12)

            # Negative surprise relative to calibration center contributes 0.
            out[scaled_col] = np.maximum(z, 0.0)

        return out

    def to_dict(self) -> dict:
        return self.stats


def score_events_raw(
    model: nn.Module,
    dataset: SequenceWindowDataset,
    df: pd.DataFrame,
    id_col: str,
    time_col: str,
    device: torch.device,
    batch_size: int,
) -> pd.DataFrame:

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )

    model.eval()

    target_rows: List[int] = []
    template_scores: List[float] = []
    semantic_scores: List[float] = []
    time_scores: List[float] = []

    with torch.no_grad():
        for (
            template_seq,
            semantic_seq,
            time_seq,
            target_template,
            target_semantic,
            target_time,
            target_row,
            _group_index,
        ) in loader:

            template_seq = template_seq.to(device)
            semantic_seq = semantic_seq.to(device)
            time_seq = time_seq.to(device)
            target_template = target_template.to(device)
            target_semantic = target_semantic.to(device)
            target_time = target_time.to(device)

            (
                template_logits,
                semantic_pred,
                time_pred,
                _attention,
            ) = model(template_seq, semantic_seq, time_seq)

            template_nll = nn.functional.cross_entropy(
                template_logits,
                target_template.long(),
                reduction="none",
            )

            target_semantic_norm = nn.functional.normalize(
                target_semantic, dim=-1
            )
            semantic_distance = (
                1.0
                - nn.functional.cosine_similarity(
                    semantic_pred,
                    target_semantic_norm,
                    dim=-1,
                )
            )

            # Absolute error is easier to interpret as an anomaly signal than
            # the scalar Huber training loss.
            time_error = torch.abs(
                time_pred - target_time.float()
            )

            target_rows.extend(
                target_row.cpu().numpy().astype(int).tolist()
            )
            template_scores.extend(
                template_nll.cpu().numpy().astype(float).tolist()
            )
            semantic_scores.extend(
                semantic_distance.cpu().numpy().astype(float).tolist()
            )
            time_scores.extend(
                time_error.cpu().numpy().astype(float).tolist()
            )

    meta = df.loc[target_rows, [id_col, time_col]].copy()
    meta = (
        meta.reset_index()
        .rename(columns={
            "index": "row_index",
            id_col: "Node_block_id",
        })
    )

    meta["template_surprise_raw"] = template_scores
    meta["semantic_surprise_raw"] = semantic_scores
    meta["time_surprise_raw"] = time_scores

    return meta


def combine_event_scores(
    raw_event_scores: pd.DataFrame,
    calibrator: RobustComponentCalibrator,
    template_weight: float,
    semantic_weight: float,
    time_weight: float,
) -> pd.DataFrame:

    out = calibrator.transform(raw_event_scores)

    weight_sum = template_weight + semantic_weight + time_weight
    if weight_sum <= 0:
        raise ValueError("Anomaly score weights must sum to > 0.")

    wt = template_weight / weight_sum
    ws = semantic_weight / weight_sum
    wtime = time_weight / weight_sum

    out["event_score"] = (
        wt * out["template_surprise"]
        + ws * out["semantic_surprise"]
        + wtime * out["time_surprise"]
    )

    return out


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
    message_col: str,
    time_col: str,
    label_col: Optional[str],
    topk_fraction: float,
) -> pd.DataFrame:

    event_maps: Dict[str, Dict[str, List[float]]] = {}

    score_cols = [
        "event_score",
        "template_surprise",
        "semantic_surprise",
        "time_surprise",
    ]

    if len(event_scores):
        tmp = event_scores.copy()
        tmp["Node_block_id"] = tmp["Node_block_id"].astype(str)

        for score_col in score_cols:
            if score_col in tmp.columns:
                event_maps[score_col] = (
                    tmp.groupby("Node_block_id")[score_col]
                    .apply(list)
                    .to_dict()
                )

    rows = []

    for block_id, g in df.groupby(id_col, sort=False):
        g = g.sort_values(time_col)
        bid = str(block_id)
        idx = g.index.to_numpy(dtype=np.int64)

        centroid = sequence_centroid(
            np.asarray(embeddings[idx])
        )

        combined_scores = np.asarray(
            event_maps.get("event_score", {}).get(bid, []),
            dtype=np.float32,
        )

        # Per-sequence template distribution.
        template_counts = (
            g[message_col]
            .astype(str)
            .value_counts(normalize=True)
            .to_dict()
        )

        # Per-sequence temporal distribution summary using log(1 + delta_t).
        ts_seconds = (
            pd.to_datetime(g[time_col], errors="coerce")
            .astype("int64")
            .to_numpy(dtype=np.float64)
            / 1e9
        )
        if len(ts_seconds) > 1:
            dt = np.diff(ts_seconds)
            dt = np.maximum(dt, 0.0)
            dt_log = np.log1p(dt)
            time_profile = np.quantile(
                dt_log,
                [0.10, 0.25, 0.50, 0.75, 0.90],
            ).astype(np.float32)
        else:
            time_profile = np.zeros(5, dtype=np.float32)

        row = {
            "Node_block_id": bid,
            "start_time": g[time_col].min(),
            "end_time": g[time_col].max(),
            "n_events": int(len(g)),
            "anomaly_score": topk_mean(
                combined_scores, topk_fraction
            ),
            "centroid": centroid,
            "template_profile": template_counts,
            "time_profile": time_profile,
        }

        for score_col, output_col in [
            ("template_surprise", "template_score"),
            ("semantic_surprise", "semantic_score"),
            ("time_surprise", "time_score"),
        ]:
            vals = np.asarray(
                event_maps.get(score_col, {}).get(bid, []),
                dtype=np.float32,
            )
            row[output_col] = topk_mean(vals, topk_fraction)

        binary = sequence_binary_label(g, label_col)
        if binary is not None:
            row["binary_label"] = int(binary)

        rows.append(row)

    out = (
        pd.DataFrame(rows)
        .sort_values("start_time", kind="mergesort")
        .reset_index(drop=True)
    )
    out["original_position"] = np.arange(len(out), dtype=int)

    return out


def calibrate_anomaly_threshold(
    sequence_scores: np.ndarray,
    method: str,
    quantile: float,
    mad_k: float,
) -> Tuple[float, dict]:

    scores = np.asarray(sequence_scores, dtype=np.float64)
    method = str(method).strip().lower()

    med = float(np.median(scores))
    mad = float(np.median(np.abs(scores - med)))
    robust_scale = 1.4826 * mad

    if robust_scale < 1e-8:
        robust_scale = float(np.std(scores))
    if robust_scale < 1e-8:
        robust_scale = 1.0

    if method == "mad":
        threshold = med + mad_k * robust_scale
    elif method == "quantile":
        threshold = float(np.quantile(scores, quantile))
    else:
        raise ValueError(
            "anomaly.threshold_method must be 'mad' or 'quantile'."
        )

    return float(threshold), {
        "method": method,
        "median": med,
        "mad": mad,
        "robust_scale": robust_scale,
        "mad_k": float(mad_k),
        "quantile": float(quantile),
        "threshold": float(threshold),
    }


def label_diagnostic_summary(
    seq_df: pd.DataFrame,
    threshold: float,
) -> Optional[dict]:
    """
    LABELS ARE USED HERE ONLY FOR DIAGNOSTIC REPORTING.
    They do not influence training, component scaling or threshold calibration.
    """
    if "binary_label" not in seq_df.columns:
        return None

    result = {}

    for label_value, label_name in [
        (0, "class_0"),
        (1, "class_1"),
    ]:
        values = seq_df.loc[
            seq_df["binary_label"] == label_value,
            "anomaly_score",
        ].to_numpy(dtype=float)

        if len(values) == 0:
            continue

        result[label_name] = {
            "count": int(len(values)),
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "p75": float(np.quantile(values, 0.75)),
            "p90": float(np.quantile(values, 0.90)),
            "p95": float(np.quantile(values, 0.95)),
            "p99": float(np.quantile(values, 0.99)),
            "fraction_above_threshold": float(
                np.mean(values > threshold)
            ),
        }

    result["threshold"] = float(threshold)
    return result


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
        raise ValueError(
            "Could not select valid drift windows from validation split."
        )
    return int(reference), int(recent)


def aggregate_template_profiles(
    profiles: Sequence[dict],
) -> Dict[str, float]:
    """
    Equal-sequence-weight average of per-sequence template distributions.
    This prevents one very long Node_block_id from dominating the window.
    """
    if len(profiles) == 0:
        return {}

    accum: Dict[str, float] = {}
    for profile in profiles:
        if not isinstance(profile, dict):
            continue
        for key, value in profile.items():
            accum[str(key)] = accum.get(str(key), 0.0) + float(value)

    denom = float(max(len(profiles), 1))
    out = {k: v / denom for k, v in accum.items()}

    total = sum(out.values())
    if total > 0:
        out = {k: v / total for k, v in out.items()}
    return out


def blend_template_profiles(
    reference: Dict[str, float],
    recent: Dict[str, float],
    alpha: float,
) -> Dict[str, float]:
    keys = set(reference) | set(recent)
    blended = {
        k: (1.0 - alpha) * float(reference.get(k, 0.0))
        + alpha * float(recent.get(k, 0.0))
        for k in keys
    }
    total = sum(blended.values())
    if total > 0:
        blended = {k: v / total for k, v in blended.items()}
    return blended


def jensen_shannon_template_distance(
    p: Dict[str, float],
    q: Dict[str, float],
) -> float:
    """
    Jensen-Shannon divergence with log base 2.
    For probability distributions this lies in [0, 1].
    """
    keys = sorted(set(p) | set(q))
    if not keys:
        return 0.0

    pv = np.asarray([float(p.get(k, 0.0)) for k in keys], dtype=np.float64)
    qv = np.asarray([float(q.get(k, 0.0)) for k in keys], dtype=np.float64)

    pv = pv / max(pv.sum(), 1e-12)
    qv = qv / max(qv.sum(), 1e-12)
    m = 0.5 * (pv + qv)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float(
            np.sum(a[mask] * np.log2(a[mask] / np.maximum(b[mask], 1e-12)))
        )

    js = 0.5 * _kl(pv, m) + 0.5 * _kl(qv, m)
    return float(np.clip(js, 0.0, 1.0))


def aggregate_time_profiles(
    profiles: Sequence[np.ndarray],
) -> np.ndarray:
    if len(profiles) == 0:
        return np.zeros(5, dtype=np.float32)

    arr = np.stack(
        [np.asarray(p, dtype=np.float32) for p in profiles]
    )
    return np.mean(arr, axis=0).astype(np.float32)


def temporal_profile_distance(
    reference: np.ndarray,
    recent: np.ndarray,
) -> float:
    """
    Symmetric normalized L1 distance between temporal quantile profiles.
    Each component is in [0,1], so the mean is also in [0,1].
    """
    a = np.asarray(reference, dtype=np.float64)
    b = np.asarray(recent, dtype=np.float64)
    denom = np.abs(a) + np.abs(b) + 1e-8
    d = np.abs(a - b) / denom
    return float(np.clip(np.mean(d), 0.0, 1.0))


def multi_signal_drift_components(
    reference_centroids: np.ndarray,
    recent_centroids: np.ndarray,
    reference_template: Dict[str, float],
    recent_template: Dict[str, float],
    reference_time: np.ndarray,
    recent_time: np.ndarray,
    semantic_weight: float,
    template_weight: float,
    time_weight: float,
) -> Tuple[float, float, float, float]:
    """
    Composite drift score:
        semantic centroid shift
      + template-distribution JS divergence
      + temporal quantile-distribution shift

    All components are normalized to approximately [0,1].
    """
    # cosine distance is [0,2]; divide by 2 for a [0,1] component.
    semantic = float(
        np.clip(
            cosine_distance(
                sequence_centroid(reference_centroids),
                sequence_centroid(recent_centroids),
            ) / 2.0,
            0.0,
            1.0,
        )
    )

    template = jensen_shannon_template_distance(
        reference_template,
        recent_template,
    )

    time = temporal_profile_distance(
        reference_time,
        recent_time,
    )

    weight_sum = semantic_weight + template_weight + time_weight
    if weight_sum <= 0:
        raise ValueError("Drift score weights must sum to > 0.")

    ws = semantic_weight / weight_sum
    wt = template_weight / weight_sum
    wtime = time_weight / weight_sum

    composite = (
        ws * semantic
        + wt * template
        + wtime * time
    )

    return (
        float(composite),
        float(semantic),
        float(template),
        float(time),
    )


def rolling_drift_scores(
    seq_df: pd.DataFrame,
    reference_window: int,
    recent_window: int,
    semantic_weight: float,
    template_weight: float,
    time_weight: float,
) -> np.ndarray:
    cents = np.stack(seq_df["centroid"].to_numpy())
    templates = seq_df["template_profile"].tolist()
    times = seq_df["time_profile"].tolist()

    scores = []

    for i in range(reference_window + recent_window, len(seq_df) + 1):
        ref_start = i - reference_window - recent_window
        ref_end = i - recent_window
        rec_start = ref_end
        rec_end = i

        ref_c = cents[ref_start:ref_end]
        rec_c = cents[rec_start:rec_end]

        ref_template = aggregate_template_profiles(
            templates[ref_start:ref_end]
        )
        rec_template = aggregate_template_profiles(
            templates[rec_start:rec_end]
        )

        ref_time = aggregate_time_profiles(
            times[ref_start:ref_end]
        )
        rec_time = aggregate_time_profiles(
            times[rec_start:rec_end]
        )

        score, _, _, _ = multi_signal_drift_components(
            ref_c,
            rec_c,
            ref_template,
            rec_template,
            ref_time,
            rec_time,
            semantic_weight,
            template_weight,
            time_weight,
        )
        scores.append(score)

    return np.asarray(scores, dtype=np.float32)


def rolling_drift_component_scores(
    seq_df: pd.DataFrame,
    reference_window: int,
    recent_window: int,
    semantic_weight: float,
    template_weight: float,
    time_weight: float,
) -> pd.DataFrame:
    """
    Return composite + per-component drift scores for calibration.
    Used only on NORMAL validation sequences.
    """
    cents = np.stack(seq_df["centroid"].to_numpy())
    templates = seq_df["template_profile"].tolist()
    times = seq_df["time_profile"].tolist()

    rows = []

    for i in range(reference_window + recent_window, len(seq_df) + 1):
        ref_start = i - reference_window - recent_window
        ref_end = i - recent_window
        rec_start = ref_end
        rec_end = i

        ref_c = cents[ref_start:ref_end]
        rec_c = cents[rec_start:rec_end]

        ref_template = aggregate_template_profiles(
            templates[ref_start:ref_end]
        )
        rec_template = aggregate_template_profiles(
            templates[rec_start:rec_end]
        )

        ref_time = aggregate_time_profiles(
            times[ref_start:ref_end]
        )
        rec_time = aggregate_time_profiles(
            times[rec_start:rec_end]
        )

        composite, semantic, template, time_shift = (
            multi_signal_drift_components(
                ref_c,
                rec_c,
                ref_template,
                rec_template,
                ref_time,
                rec_time,
                semantic_weight,
                template_weight,
                time_weight,
            )
        )

        rows.append(
            {
                "composite": composite,
                "semantic": semantic,
                "template": template,
                "time": time_shift,
            }
        )

    return pd.DataFrame(rows)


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
    # A: original benchmark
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
    critical_anomaly_threshold: float,
    drift_threshold: float,
    semantic_drift_threshold: float,
    template_drift_threshold: float,
    time_drift_threshold: float,
    min_component_agreement: int,
    reference_window: int,
    recent_window: int,
    persistence: int,
    min_coherence: float,
    semantic_weight: float,
    template_weight: float,
    time_weight: float,
    online_adapt: bool,
    adapt_alpha: float,
    enable_drift: bool = True,
) -> pd.DataFrame:
    """
    Stable causal decision logic.

    Experiment A:
        enable_drift=False
        anomaly_score > anomaly_threshold -> ANOMALY
        otherwise -> NORMAL

    Experiments B/C:
        anomaly_score > critical_anomaly_threshold -> ANOMALY
            (drift is not allowed to override extreme anomalies)

        Otherwise, persistent/coherent multi-signal drift can produce DRIFT.

        If there is no confirmed drift:
            anomaly_score > anomaly_threshold -> ANOMALY
            else -> NORMAL

    This preserves the same frozen anomaly score for A/B/C while allowing
    drift reasoning only where concept drift is actually evaluated.
    """
    out = (
        scenario_df
        .sort_values("scenario_position", kind="mergesort")
        .reset_index(drop=True)
        .copy()
    )

    cents = np.stack(out["centroid"].to_numpy())
    template_profiles = out["template_profile"].tolist()
    time_profiles = out["time_profile"].tolist()

    preds: List[str] = []
    drift_scores: List[float] = []
    semantic_scores: List[float] = []
    template_scores: List[float] = []
    time_scores: List[float] = []
    coherences: List[float] = []
    votes_list: List[int] = []
    component_agreement_list: List[int] = []

    drift_votes = 0

    adaptive_semantic_reference: Optional[np.ndarray] = None
    adaptive_template_reference: Optional[Dict[str, float]] = None
    adaptive_time_reference: Optional[np.ndarray] = None

    for i in range(len(out)):
        a_score = float(out.loc[i, "anomaly_score"])

        # --------------------------------------------------------------
        # Experiment A: pure binary anomaly benchmark.
        # --------------------------------------------------------------
        if not enable_drift:
            pred = (
                "ANOMALY"
                if a_score > anomaly_threshold
                else "NORMAL"
            )
            preds.append(pred)
            drift_scores.append(0.0)
            semantic_scores.append(0.0)
            template_scores.append(0.0)
            time_scores.append(0.0)
            coherences.append(1.0)
            votes_list.append(0)
            component_agreement_list.append(0)
            continue

        # --------------------------------------------------------------
        # B/C: critical anomalies are protected from drift override.
        # --------------------------------------------------------------
        if a_score > critical_anomaly_threshold:
            pred = "ANOMALY"
            drift_votes = 0

            preds.append(pred)
            drift_scores.append(0.0)
            semantic_scores.append(0.0)
            template_scores.append(0.0)
            time_scores.append(0.0)
            coherences.append(1.0)
            votes_list.append(0)
            component_agreement_list.append(0)
            continue

        min_history_index = reference_window + recent_window - 1

        if i < min_history_index:
            composite = 0.0
            semantic = 0.0
            template = 0.0
            time_shift = 0.0
            coh = 1.0
            drift_votes = 0
            component_votes = 0

            pred = (
                "ANOMALY"
                if a_score > anomaly_threshold
                else "NORMAL"
            )
        else:
            rec_end = i + 1
            rec_start = rec_end - recent_window
            ref_end = rec_start
            ref_start = ref_end - reference_window

            ref_cents = cents[ref_start:ref_end]
            rec_cents = cents[rec_start:rec_end]

            recent_semantic = sequence_centroid(rec_cents)
            recent_template = aggregate_template_profiles(
                template_profiles[rec_start:rec_end]
            )
            recent_time = aggregate_time_profiles(
                time_profiles[rec_start:rec_end]
            )

            if adaptive_semantic_reference is None:
                reference_semantic = sequence_centroid(ref_cents)
                reference_template = aggregate_template_profiles(
                    template_profiles[ref_start:ref_end]
                )
                reference_time = aggregate_time_profiles(
                    time_profiles[ref_start:ref_end]
                )
            else:
                reference_semantic = adaptive_semantic_reference
                reference_template = adaptive_template_reference or {}
                reference_time = (
                    adaptive_time_reference
                    if adaptive_time_reference is not None
                    else np.zeros(5, dtype=np.float32)
                )

            (
                composite,
                semantic,
                template,
                time_shift,
            ) = multi_signal_drift_components(
                np.expand_dims(reference_semantic, axis=0),
                np.expand_dims(recent_semantic, axis=0),
                reference_template,
                recent_template,
                reference_time,
                recent_time,
                semantic_weight,
                template_weight,
                time_weight,
            )

            coh = recent_coherence(rec_cents)

            component_votes = int(
                semantic > semantic_drift_threshold
            ) + int(
                template > template_drift_threshold
            ) + int(
                time_shift > time_drift_threshold
            )

            vote = (
                composite > drift_threshold
                and component_votes >= min_component_agreement
                and coh >= min_coherence
            )

            drift_votes = (
                drift_votes + 1
                if vote
                else 0
            )

            confirmed = drift_votes >= persistence

            if confirmed:
                pred = "DRIFT"

                if online_adapt:
                    if adaptive_semantic_reference is None:
                        adaptive_semantic_reference = reference_semantic.copy()
                        adaptive_template_reference = dict(reference_template)
                        adaptive_time_reference = np.asarray(
                            reference_time,
                            dtype=np.float32,
                        ).copy()

                    adaptive_semantic_reference = unit_vector(
                        (1.0 - adapt_alpha)
                        * adaptive_semantic_reference
                        + adapt_alpha
                        * recent_semantic
                    )

                    adaptive_template_reference = blend_template_profiles(
                        adaptive_template_reference or {},
                        recent_template,
                        adapt_alpha,
                    )

                    adaptive_time_reference = (
                        (1.0 - adapt_alpha)
                        * np.asarray(
                            adaptive_time_reference,
                            dtype=np.float32,
                        )
                        + adapt_alpha
                        * np.asarray(
                            recent_time,
                            dtype=np.float32,
                        )
                    )

            elif a_score > anomaly_threshold:
                pred = "ANOMALY"
            else:
                pred = "NORMAL"

        preds.append(pred)
        drift_scores.append(float(composite))
        semantic_scores.append(float(semantic))
        template_scores.append(float(template))
        time_scores.append(float(time_shift))
        coherences.append(float(coh))
        votes_list.append(int(drift_votes))
        component_agreement_list.append(int(component_votes))

    out["drift_score"] = drift_scores
    out["drift_semantic_score"] = semantic_scores
    out["drift_template_score"] = template_scores
    out["drift_time_score"] = time_scores
    out["coherence"] = coherences
    out["drift_persistence_votes"] = votes_list
    out["drift_component_agreement"] = component_agreement_list
    out["prediction"] = preds

    # Baseline-compatible binary mapping:
    # NORMAL + DRIFT -> 0, ANOMALY -> 1.
    out["binary_prediction"] = (
        out["prediction"] == "ANOMALY"
    ).astype(int)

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




def drift_event_metrics(
    df: pd.DataFrame,
) -> Optional[dict]:
    """
    PRIMARY drift evaluation for controlled B/C scenarios.

    Concept drift is evaluated as a CHANGE EVENT, not as an ordinary
    per-sequence classification class.

    A detection is successful only if at least one DRIFT prediction occurs
    inside the controlled ground-truth drift interval.

    DRIFT predictions before the true drift start are false alarms.
    Predictions after the controlled drift interval are reported separately
    rather than automatically treated as false positives, because a
    Non-Adaptive detector may continue to recognize the changed regime.
    """
    if (
        "scenario_label" not in df.columns
        or "scenario_position" not in df.columns
    ):
        return None

    labels = df["scenario_label"].astype(str).str.upper()
    if "DRIFT" not in set(labels):
        return None

    gt_positions = (
        df.loc[labels == "DRIFT", "scenario_position"]
        .astype(int)
        .tolist()
    )
    if not gt_positions:
        return None

    drift_start = int(min(gt_positions))
    drift_end = int(max(gt_positions))

    pred_drift_positions = (
        df.loc[
            df["prediction"].astype(str).str.upper().eq("DRIFT"),
            "scenario_position",
        ]
        .astype(int)
        .tolist()
    )

    detection_positions = [
        p for p in pred_drift_positions
        if drift_start <= p <= drift_end
    ]

    detected = len(detection_positions) > 0
    first_detection = (
        int(min(detection_positions))
        if detected
        else None
    )
    delay = (
        int(first_detection - drift_start)
        if first_detection is not None
        else None
    )

    pre_change = df[
        df["scenario_position"].astype(int) < drift_start
    ]
    false_before_change = int(
        pre_change["prediction"]
        .astype(str)
        .str.upper()
        .eq("DRIFT")
        .sum()
    )
    n_pre_change = int(len(pre_change))
    false_alarm_rate_per_1000 = (
        1000.0 * false_before_change / n_pre_change
        if n_pre_change > 0
        else 0.0
    )

    post_transition = df[
        df["scenario_position"].astype(int) > drift_end
    ]
    post_transition_drift_predictions = int(
        post_transition["prediction"]
        .astype(str)
        .str.upper()
        .eq("DRIFT")
        .sum()
    )

    within_interval_drift_predictions = int(
        df.loc[
            (df["scenario_position"].astype(int) >= drift_start)
            & (df["scenario_position"].astype(int) <= drift_end),
            "prediction",
        ]
        .astype(str)
        .str.upper()
        .eq("DRIFT")
        .sum()
    )

    return {
        "drift_event_detected": bool(detected),
        "missed_drift": bool(not detected),
        "ground_truth_drift_start": drift_start,
        "ground_truth_drift_end": drift_end,
        "ground_truth_drift_interval_length": int(
            drift_end - drift_start + 1
        ),
        "first_detection_position": first_detection,
        "detection_delay_sequences": delay,
        "false_drift_alarms_before_change": false_before_change,
        "pre_change_sequences": n_pre_change,
        "false_drift_alarm_rate_per_1000_pre_change_sequences": float(
            false_alarm_rate_per_1000
        ),
        "drift_predictions_inside_transition": (
            within_interval_drift_predictions
        ),
        "post_transition_drift_predictions": (
            post_transition_drift_predictions
        ),
        "total_drift_predictions": int(
            len(pred_drift_positions)
        ),
    }


def adaptive_stabilization_metrics(
    df: pd.DataFrame,
    stabilization_window: int = 5,
) -> Optional[dict]:
    """
    PRIMARY adaptation evaluation for Drift-Adaptive B/C.

    Stabilization is measured AFTER the controlled drift interval.

    Legitimate post-change sequences are rows with binary_label == 0.
    True anomalies are ignored when deciding whether the new regime has
    stabilized, because they should still be predicted as ANOMALY.

    The detector is considered stabilized when `stabilization_window`
    consecutive legitimate post-change sequences are all predicted NORMAL.
    """
    if stabilization_window < 1:
        raise ValueError(
            "stabilization_window must be >= 1"
        )

    event = drift_event_metrics(df)
    if not event:
        return None

    drift_end = int(event["ground_truth_drift_end"])
    detection_position = event["first_detection_position"]

    post = df[
        df["scenario_position"].astype(int) > drift_end
    ].copy()

    if "binary_label" in post.columns:
        legitimate_post = post[
            post["binary_label"].astype(int) == 0
        ].copy()
    else:
        legitimate_post = post[
            post["scenario_label"]
            .astype(str)
            .str.upper()
            .eq("NORMAL")
        ].copy()

    legitimate_post = legitimate_post.sort_values(
        "scenario_position",
        kind="mergesort",
    ).reset_index(drop=True)

    n_legitimate = int(len(legitimate_post))

    if n_legitimate == 0:
        return {
            "stabilization_window": int(stabilization_window),
            "stabilized": False,
            "stabilization_position": None,
            "stabilization_delay_from_detection_sequences": None,
            "stabilization_delay_after_transition_sequences": None,
            "legitimate_post_change_sequences": 0,
            "post_change_false_anomaly_rate": None,
            "post_change_residual_drift_rate": None,
        }

    pred_upper = (
        legitimate_post["prediction"]
        .astype(str)
        .str.upper()
    )

    false_anomaly_rate = float(
        pred_upper.eq("ANOMALY").mean()
    )
    residual_drift_rate = float(
        pred_upper.eq("DRIFT").mean()
    )
    normal_rate = float(
        pred_upper.eq("NORMAL").mean()
    )

    stabilization_position = None
    legitimate_sequences_before_stability = None

    if n_legitimate >= stabilization_window:
        normal_flags = pred_upper.eq("NORMAL").to_numpy()

        for i in range(
            0,
            n_legitimate - stabilization_window + 1,
        ):
            if bool(
                np.all(
                    normal_flags[
                        i : i + stabilization_window
                    ]
                )
            ):
                stabilization_position = int(
                    legitimate_post.loc[
                        i,
                        "scenario_position",
                    ]
                )
                legitimate_sequences_before_stability = int(i)
                break

    stabilized = stabilization_position is not None

    delay_from_detection = (
        int(stabilization_position - detection_position)
        if stabilized and detection_position is not None
        else None
    )
    delay_after_transition = (
        int(stabilization_position - (drift_end + 1))
        if stabilized
        else None
    )

    return {
        "stabilization_window": int(stabilization_window),
        "stabilized": bool(stabilized),
        "stabilization_position": stabilization_position,
        "stabilization_delay_from_detection_sequences": (
            delay_from_detection
        ),
        "stabilization_delay_after_transition_sequences": (
            delay_after_transition
        ),
        "legitimate_sequences_before_stability": (
            legitimate_sequences_before_stability
        ),
        "legitimate_post_change_sequences": n_legitimate,
        "post_change_normal_rate": normal_rate,
        "post_change_false_anomaly_rate": false_anomaly_rate,
        "post_change_residual_drift_rate": residual_drift_rate,
    }


def drift_class_metrics_for_tuning(
    df: pd.DataFrame,
) -> dict:
    """
    Validation-only tuning metrics.
    DRIFT is treated as the positive class.
    """
    if "scenario_label" not in df.columns:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "delay": 10**9,
            "false_drift_predictions": 10**9,
        }

    truth = (
        df["scenario_label"]
        .astype(str)
        .str.upper()
        .eq("DRIFT")
        .astype(int)
        .to_numpy()
    )
    pred = (
        df["prediction"]
        .astype(str)
        .str.upper()
        .eq("DRIFT")
        .astype(int)
        .to_numpy()
    )

    report = classification_report(
        truth,
        pred,
        labels=[0, 1],
        target_names=["NON_DRIFT", "DRIFT"],
        output_dict=True,
        zero_division=0,
    )

    timing = drift_specific_metrics(df)
    delay = (
        timing["drift_detection_delay_sequences"]
        if timing
        and timing["drift_detection_delay_sequences"] is not None
        else 10**9
    )

    false_drift = int(
        np.sum((pred == 1) & (truth == 0))
    )

    return {
        "precision": float(report["DRIFT"]["precision"]),
        "recall": float(report["DRIFT"]["recall"]),
        "f1": float(report["DRIFT"]["f1-score"]),
        "delay": int(delay),
        "false_drift_predictions": false_drift,
    }


def tune_drift_hyperparameters(
    calibration_components: pd.DataFrame,
    dev_scenarios: Dict[str, pd.DataFrame],
    anomaly_threshold: float,
    critical_anomaly_threshold: float,
    reference_window: int,
    recent_window: int,
    semantic_weight: float,
    template_weight: float,
    time_weight: float,
    combined_quantiles: Sequence[float],
    component_quantiles: Sequence[float],
    component_agreements: Sequence[int],
    coherences: Sequence[float],
    persistences: Sequence[int],
) -> Tuple[dict, pd.DataFrame]:
    """
    Tune drift hyperparameters ONLY on validation drift-development scenarios.

    Selection target:
      1) highest mean DRIFT F1 across validation B/C;
      2) lower mean detection delay as tie-breaker;
      3) fewer false DRIFT predictions as final tie-breaker.

    Tuning uses NON-ADAPTIVE mode because its DRIFT precision/recall/F1 is
    directly interpretable. The locked result is later reused by both
    Non-Adaptive and Drift-Adaptive test evaluation.
    """
    rows = []

    for (
        combined_q,
        component_q,
        agreement,
        coherence,
        persistence,
    ) in itertools.product(
        combined_quantiles,
        component_quantiles,
        component_agreements,
        coherences,
        persistences,
    ):
        drift_threshold = float(
            np.quantile(
                calibration_components["composite"].to_numpy(),
                combined_q,
            )
        )
        semantic_threshold = float(
            np.quantile(
                calibration_components["semantic"].to_numpy(),
                component_q,
            )
        )
        template_threshold = float(
            np.quantile(
                calibration_components["template"].to_numpy(),
                component_q,
            )
        )
        time_threshold = float(
            np.quantile(
                calibration_components["time"].to_numpy(),
                component_q,
            )
        )

        scenario_metrics = {}

        for scenario_key in ["B", "C"]:
            pred_df = classify_scenario(
                dev_scenarios[scenario_key],
                anomaly_threshold,
                critical_anomaly_threshold,
                drift_threshold,
                semantic_threshold,
                template_threshold,
                time_threshold,
                agreement,
                reference_window,
                recent_window,
                persistence,
                coherence,
                semantic_weight,
                template_weight,
                time_weight,
                online_adapt=False,
                adapt_alpha=0.0,
                enable_drift=True,
            )
            scenario_metrics[scenario_key] = (
                drift_class_metrics_for_tuning(pred_df)
            )

        f1_values = [
            scenario_metrics["B"]["f1"],
            scenario_metrics["C"]["f1"],
        ]
        delays = [
            scenario_metrics["B"]["delay"],
            scenario_metrics["C"]["delay"],
        ]

        finite_delays = [
            d for d in delays if d < 10**9
        ]
        mean_delay = (
            float(np.mean(finite_delays))
            if len(finite_delays) == len(delays)
            else 10**9
        )

        row = {
            "combined_quantile": float(combined_q),
            "component_quantile": float(component_q),
            "min_component_agreement": int(agreement),
            "min_coherence": float(coherence),
            "persistence": int(persistence),
            "mean_drift_f1": float(np.mean(f1_values)),
            "mean_detection_delay": mean_delay,
            "total_false_drift_predictions": int(
                scenario_metrics["B"]["false_drift_predictions"]
                + scenario_metrics["C"]["false_drift_predictions"]
            ),
            "B_drift_precision": scenario_metrics["B"]["precision"],
            "B_drift_recall": scenario_metrics["B"]["recall"],
            "B_drift_f1": scenario_metrics["B"]["f1"],
            "B_delay": scenario_metrics["B"]["delay"],
            "C_drift_precision": scenario_metrics["C"]["precision"],
            "C_drift_recall": scenario_metrics["C"]["recall"],
            "C_drift_f1": scenario_metrics["C"]["f1"],
            "C_delay": scenario_metrics["C"]["delay"],
            "drift_threshold": drift_threshold,
            "semantic_threshold": semantic_threshold,
            "template_threshold": template_threshold,
            "time_threshold": time_threshold,
        }
        rows.append(row)

    table = pd.DataFrame(rows)

    if len(table) == 0:
        raise ValueError("Drift tuning grid produced no candidates.")

    # F1 is the primary selection metric. Delay and false alarms are tie-breakers.
    ranked = table.sort_values(
        by=[
            "mean_drift_f1",
            "mean_detection_delay",
            "total_false_drift_predictions",
            "combined_quantile",
            "component_quantile",
        ],
        ascending=[False, True, True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)

    best = ranked.iloc[0].to_dict()
    return best, ranked


# ============================================================================
# 12) SAVE HELPERS
# ============================================================================

def dataframe_for_csv(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    internal_cols = [
        "centroid",
        "template_profile",
        "time_profile",
    ]
    drop_cols = [c for c in internal_cols if c in out.columns]
    if drop_cols:
        out = out.drop(columns=drop_cols)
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

    dataset_dir = (
        dataset_root / str(ds.get("folder", dataset_name))
    ).resolve()

    files_cfg = require_cfg(datasets_cfg, "files")

    train_path = dataset_dir / str(
        ds.get("train", files_cfg.get("train", "train.pkl"))
    )
    val_path = dataset_dir / str(
        ds.get("val", files_cfg.get("val", "val.pkl"))
    )
    test_path = dataset_dir / str(
        ds.get("test", files_cfg.get("test", "test.pkl"))
    )

    common_columns = dict(require_cfg(cfg, "columns"))
    dataset_columns = ds.get("columns", {}) or {}
    columns = {**common_columns, **dataset_columns}

    model = require_cfg(cfg, "model")
    training = require_cfg(cfg, "training")
    loss = require_cfg(cfg, "loss")
    anomaly = require_cfg(cfg, "anomaly")
    drift = require_cfg(cfg, "drift")
    controlled = require_cfg(cfg, "controlled_drift")
    runtime = require_cfg(cfg, "runtime")
    output = require_cfg(cfg, "output")
    experiments = require_cfg(cfg, "experiments")
    validation_cfg = cfg.get("validation", {}) or {}
    tuning_cfg = validation_cfg.get("drift_tuning", {}) or {}
    evaluation_cfg = cfg.get("evaluation", {}) or {}

    enabled_experiments = [
        str(k)
        for k, v in experiments.items()
        if isinstance(v, dict) and bool(v.get("enabled", True))
    ]

    requested_experiment = (
        cli_experiment or str(runtime.get("experiment", "all"))
    )

    if (
        requested_experiment != "all"
        and requested_experiment not in enabled_experiments
    ):
        raise ValueError(
            f"Experiment '{requested_experiment}' is not enabled. "
            f"Enabled: {enabled_experiments}"
        )

    output_base = Path(
        str(output.get("root", "results_temporal_slm_paper5"))
    )
    if not output_base.is_absolute():
        output_base = project_root / output_base

    output_root = output_base / dataset_name

    weights = require_cfg(anomaly, "score_weights")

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
        template_embed_dim=int(model["template_embed_dim"]),
        time_embed_dim=int(model["time_embed_dim"]),
        hidden_dim=int(model["gru_hidden"]),
        gru_layers=int(model["gru_layers"]),
        dropout=float(model["dropout"]),

        seed=int(runtime.get("seed", 42)),
        cpu=bool(runtime.get("cpu_only", False)),

        train_internal_ratio=float(
            training["train_internal_ratio"]
        ),
        normal_only_training=bool(
            training.get("normal_only", True)
        ),
        window_size=int(training["window_size"]),
        batch_size=int(training["batch_size"]),
        embed_batch_size=int(training["embed_batch_size"]),
        epochs=int(training["epochs"]),
        patience=int(training["patience"]),
        lr=float(training["learning_rate"]),
        weight_decay=float(training.get("weight_decay", 1e-5)),
        grad_clip=float(training.get("grad_clip", 5.0)),

        template_loss_weight=float(loss["template"]),
        semantic_loss_weight=float(loss["semantic"]),
        time_loss_weight=float(loss["time"]),
        label_smoothing=float(loss.get("label_smoothing", 0.0)),

        anomaly_template_weight=float(weights["template"]),
        anomaly_semantic_weight=float(weights["semantic"]),
        anomaly_time_weight=float(weights["time"]),
        topk_fraction=float(anomaly["topk_fraction"]),
        anomaly_threshold_method=str(
            anomaly.get("threshold_method", "quantile")
        ),
        anomaly_mad_k=float(anomaly.get("mad_k", 2.0)),
        anomaly_quantile=float(
            anomaly.get("threshold_quantile", 0.95)
        ),
        critical_anomaly_quantile=float(
            anomaly.get("critical_threshold_quantile", 0.995)
        ),

        validation_calibration_fraction=float(
            validation_cfg.get("calibration_fraction", 0.50)
        ),
        tune_combined_quantiles=[
            float(x) for x in tuning_cfg.get(
                "combined_quantiles", [0.95, 0.97, 0.99]
            )
        ],
        tune_component_quantiles=[
            float(x) for x in tuning_cfg.get(
                "component_quantiles", [0.95, 0.97, 0.99]
            )
        ],
        tune_component_agreements=[
            int(x) for x in tuning_cfg.get(
                "min_component_agreement", [1, 2]
            )
        ],
        tune_coherences=[
            float(x) for x in tuning_cfg.get(
                "min_coherence", [0.70, 0.75, 0.80]
            )
        ],
        tune_persistences=[
            int(x) for x in tuning_cfg.get(
                "persistence", [2, 3]
            )
        ],
        stabilization_window=int(
            evaluation_cfg.get("stabilization_window", 5)
        ),

        drift_quantile=float(drift["threshold_quantile"]),
        drift_component_quantile=float(
            drift.get("component_threshold_quantile", 0.99)
        ),
        drift_min_component_agreement=int(
            drift.get("min_component_agreement", 2)
        ),
        reference_window=int(drift["reference_window"]),
        recent_window=int(drift["recent_window"]),
        persistence=int(drift["persistence"]),
        min_coherence=float(drift["min_coherence"]),
        adapt_alpha=float(drift["adapt_alpha"]),
        drift_semantic_weight=float(
            drift.get("score_weights", {}).get("semantic", 0.50)
        ),
        drift_template_weight=float(
            drift.get("score_weights", {}).get("template", 0.35)
        ),
        drift_time_weight=float(
            drift.get("score_weights", {}).get("time", 0.15)
        ),

        sudden_drift_label_window=int(
            controlled["sudden_drift_label_window"]
        ),
        gradual_low=float(controlled["gradual_low"]),
        gradual_high=float(controlled["gradual_high"]),
        min_normal_sequences=int(
            controlled["min_normal_sequences"]
        ),

        output_root=str(output_root),
        scenario_dataset_dir=str(
            output.get("scenario_dataset_dir", "scenarios")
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

    train_path = args.train
    val_path = args.val
    test_path = args.test

    print("=" * 78)
    print(
        f"Temporal-Semantic Multi-Head ADLS | "
        f"Dataset={args.dataset_name} | A/B/C experiments"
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
        raise KeyError(
            f"ID column '{id_col}' not found in TRAIN. "
            f"Available: {list(train_df.columns)}"
        )

    message_col = resolve_column(
        train_df,
        args.message_col,
        MESSAGE_CANDIDATES,
        True,
    )
    time_col = resolve_column(
        train_df,
        args.timestamp_col,
        TIME_CANDIDATES,
        True,
    )
    label_col = resolve_column(
        train_df,
        args.label_col,
        LABEL_CANDIDATES,
        False,
    )

    print(f"[input] semantic/template column: {message_col}")
    print(f"[input] timestamp column: {time_col}")
    print(f"[input] label column: {label_col}")

    for split_name, df in [
        ("val", val_df),
        ("test", test_df),
    ]:
        for col in [id_col, message_col, time_col]:
            if col not in df.columns:
                raise KeyError(
                    f"{split_name} is missing required column '{col}'."
                )

    if args.normal_only_training:
        if not label_col or label_col not in train_df.columns:
            raise ValueError(
                "training.normal_only=true requires a label column in train.pkl."
            )
        if label_col not in val_df.columns:
            raise ValueError(
                "training.normal_only=true also requires the same label column in "
                "val.pkl because anomaly-score calibration and threshold selection "
                "must use NORMAL validation sequences only."
            )

    if label_col and label_col not in test_df.columns:
        print(
            f"[warning] '{label_col}' is not available in test.pkl. "
            "Inference will run, but final classification metrics will be unavailable."
        )

    train_df = chronological_sort(
        normalize_timestamps(train_df, time_col),
        id_col,
        time_col,
    )
    val_df = chronological_sort(
        normalize_timestamps(val_df, time_col),
        id_col,
        time_col,
    )
    test_df = chronological_sort(
        normalize_timestamps(test_df, time_col),
        id_col,
        time_col,
    )

    train_df.index = np.arange(len(train_df))
    val_df.index = np.arange(len(val_df))
    test_df.index = np.arange(len(test_df))

    check_split_id_leakage(
        train_df,
        val_df,
        test_df,
        id_col,
    )
    print("[OK] No Node_block_id overlap across train / val / test.")

    # ------------------------------------------------------------------
    # SEMI-SUPERVISED ONE-CLASS TRAIN SELECTION
    # ------------------------------------------------------------------
    if args.normal_only_training:
        if not label_col or label_col not in train_df.columns:
            raise ValueError(
                "training.normal_only=true requires a label column in train.pkl. "
                "Set columns.label explicitly if auto-detection cannot find it."
            )

        normal_train_ids, anomalous_train_ids = partition_sequence_ids_by_label(
            train_df,
            id_col,
            label_col,
        )

        total_train_sequences = len(normal_train_ids) + len(anomalous_train_ids)

        if len(normal_train_ids) < 4:
            raise ValueError(
                "Need at least 4 normal TRAIN sequences for normal-only fitting "
                "and internal early stopping."
            )

        print(
            f"[SEMI-SUPERVISED TRAIN] total={total_train_sequences:,} sequences | "
            f"normal={len(normal_train_ids):,} | "
            f"excluded anomalous={len(anomalous_train_ids):,} | "
            f"normal_fraction={len(normal_train_ids) / max(total_train_sequences, 1):.4f}"
        )

        normal_train_df = train_df[
            train_df[id_col].astype(str).isin(normal_train_ids)
        ].copy()

        fit_ids, stop_ids = split_train_by_sequence_time(
            normal_train_df,
            id_col,
            time_col,
            args.train_internal_ratio,
        )
    else:
        normal_train_ids = set(
            train_df[id_col].astype(str).unique().tolist()
        )
        anomalous_train_ids = set()

        fit_ids, stop_ids = split_train_by_sequence_time(
            train_df,
            id_col,
            time_col,
            args.train_internal_ratio,
        )

    print(
        f"[TRAIN internal split] fit={len(fit_ids)} NORMAL sequences | "
        f"early-stop={len(stop_ids)} NORMAL sequences"
        if args.normal_only_training
        else
        f"[TRAIN internal split] fit={len(fit_ids)} sequences | "
        f"early-stop={len(stop_ids)} sequences"
    )

    out_root = Path(args.output_root)
    shared_dir = out_root / "shared"
    cache_dir = shared_dir / "embedding_cache"
    shared_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available() and not args.cpu
        else "cpu"
    )
    print(f"[device] {device}")

    # ------------------------------------------------------------------
    # TEMPLATE VOCABULARY
    # ------------------------------------------------------------------
    vocabulary = TemplateVocabulary()

    vocab_fit_mask = train_df[id_col].astype(str).isin(fit_ids)
    vocabulary.fit(
        train_df.loc[vocab_fit_mask, message_col].astype(str).tolist()
    )

    print(
        f"[template vocab] fitted on "
        f"{len(fit_ids):,} "
        f"{'normal ' if args.normal_only_training else ''}TRAIN-fit sequences only"
    )

    train_template_ids = vocabulary.encode(
        train_df[message_col].astype(str).tolist()
    )
    val_template_ids = vocabulary.encode(
        val_df[message_col].astype(str).tolist()
    )
    test_template_ids = vocabulary.encode(
        test_df[message_col].astype(str).tolist()
    )

    val_unk_rate = float(
        np.mean(val_template_ids == TemplateVocabulary.UNK_ID)
    )
    test_unk_rate = float(
        np.mean(test_template_ids == TemplateVocabulary.UNK_ID)
    )

    print(
        f"[template vocab] size={len(vocabulary):,} | "
        f"VAL UNK={val_unk_rate:.4%} | "
        f"TEST UNK={test_unk_rate:.4%}"
    )

    save_json(
        shared_dir / "template_vocabulary.json",
        vocabulary.to_dict(),
    )

    # ------------------------------------------------------------------
    # FROZEN MiniLM SEMANTIC EMBEDDINGS
    # ------------------------------------------------------------------
    slm = SentenceTransformer(
        args.slm_name,
        device=str(device),
    )

    train_emb = encode_to_memmap(
        train_df,
        train_path,
        message_col,
        slm,
        args.slm_name,
        cache_dir / "train",
        args.embed_batch_size,
    )
    val_emb = encode_to_memmap(
        val_df,
        val_path,
        message_col,
        slm,
        args.slm_name,
        cache_dir / "val",
        args.embed_batch_size,
    )
    test_emb = encode_to_memmap(
        test_df,
        test_path,
        message_col,
        slm,
        args.slm_name,
        cache_dir / "test",
        args.embed_batch_size,
    )

    semantic_dim = int(train_emb.shape[1])

    if (
        semantic_dim != int(val_emb.shape[1])
        or semantic_dim != int(test_emb.shape[1])
    ):
        raise RuntimeError(
            "MiniLM embedding dimensions differ across splits."
        )

    # ------------------------------------------------------------------
    # TIME NORMALIZATION: TRAIN-FIT ONLY
    # ------------------------------------------------------------------
    time_scaler = TimeScaler()
    time_scaler.fit(
        train_df,
        id_col,
        time_col,
        fit_ids,
    )

    # ------------------------------------------------------------------
    # SELF-SUPERVISED MULTI-HEAD TRAINING
    # ------------------------------------------------------------------
    train_ds = SequenceWindowDataset(
        train_df,
        train_emb,
        train_template_ids,
        id_col,
        time_col,
        time_scaler,
        args.window_size,
        selected_ids=fit_ids,
        return_meta=False,
    )

    stop_ds = SequenceWindowDataset(
        train_df,
        train_emb,
        train_template_ids,
        id_col,
        time_col,
        time_scaler,
        args.window_size,
        selected_ids=stop_ids,
        return_meta=False,
    )

    print(
        f"[windows] train={len(train_ds):,} | "
        f"internal-stop={len(stop_ds):,}"
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=0,
    )

    stop_loader = DataLoader(
        stop_ds,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )

    model = MultiHeadAttentionGRU(
        vocab_size=len(vocabulary),
        semantic_dim=semantic_dim,
        template_embed_dim=args.template_embed_dim,
        time_dim=args.time_embed_dim,
        hidden_dim=args.hidden_dim,
        layers=args.gru_layers,
        dropout=args.dropout,
    ).to(device)

    history = train_temporal_model(
        model=model,
        train_loader=train_loader,
        stop_loader=stop_loader,
        device=device,
        epochs=args.epochs,
        patience=args.patience,
        lr=args.lr,
        template_weight=args.template_loss_weight,
        semantic_weight=args.semantic_loss_weight,
        time_weight=args.time_loss_weight,
        label_smoothing=args.label_smoothing,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
    )

    torch.save(
        model.state_dict(),
        shared_dir / "multihead_attention_gru.pt",
    )

    # ------------------------------------------------------------------
    # VALIDATION PROTOCOL (v6)
    #
    # val.pkl is split chronologically at Node_block_id level into:
    #   1) CALIBRATION portion
    #      - normal-only component scaling
    #      - anomaly threshold
    #      - critical anomaly threshold
    #      - normal drift-score distributions
    #
    #   2) DRIFT-DEVELOPMENT portion
    #      - controlled sudden/gradual drift scenarios
    #      - drift hyperparameter selection
    #
    # TEST is not touched until all settings are locked.
    # ------------------------------------------------------------------
    val_calibration_ids, val_development_ids = (
        split_validation_ids_chronologically(
            val_df,
            id_col,
            time_col,
            args.validation_calibration_fraction,
        )
    )

    val_calibration_df = val_df[
        val_df[id_col].astype(str).isin(val_calibration_ids)
    ].copy()
    val_development_df = val_df[
        val_df[id_col].astype(str).isin(val_development_ids)
    ].copy()

    (
        val_calibration_normal_ids,
        val_calibration_anomalous_ids,
    ) = partition_sequence_ids_by_label(
        val_calibration_df,
        id_col,
        label_col,
    )

    (
        val_development_normal_ids,
        val_development_anomalous_ids,
    ) = partition_sequence_ids_by_label(
        val_development_df,
        id_col,
        label_col,
    )

    if len(val_calibration_normal_ids) == 0:
        raise ValueError(
            "Validation calibration portion contains no normal sequences."
        )
    if len(val_development_normal_ids) < args.min_normal_sequences:
        raise ValueError(
            f"Validation drift-development portion needs at least "
            f"{args.min_normal_sequences} normal sequences; "
            f"found {len(val_development_normal_ids)}."
        )

    print(
        f"[VAL split] calibration={len(val_calibration_ids):,} sequences | "
        f"drift-development={len(val_development_ids):,} sequences"
    )
    print(
        f"[VAL calibration] normal={len(val_calibration_normal_ids):,} | "
        f"anomalous excluded={len(val_calibration_anomalous_ids):,}"
    )
    print(
        f"[VAL drift-development] normal={len(val_development_normal_ids):,} | "
        f"anomalous preserved for controlled scenarios="
        f"{len(val_development_anomalous_ids):,}"
    )

    # Score all validation events once.
    val_score_ds = SequenceWindowDataset(
        val_df,
        val_emb,
        val_template_ids,
        id_col,
        time_col,
        time_scaler,
        args.window_size,
        selected_ids=None,
        return_meta=True,
    )

    val_raw_events = score_events_raw(
        model,
        val_score_ds,
        val_df,
        id_col,
        time_col,
        device,
        args.batch_size,
    )

    # Fit component normalization only on NORMAL calibration events.
    val_calibration_normal_events_raw = val_raw_events[
        val_raw_events["Node_block_id"]
        .astype(str)
        .isin(val_calibration_normal_ids)
    ].copy()

    if len(val_calibration_normal_events_raw) == 0:
        raise ValueError(
            "Normal validation calibration sequences produced no scoreable events."
        )

    component_calibrator = RobustComponentCalibrator()
    component_calibrator.fit(
        val_calibration_normal_events_raw
    )

    val_events = combine_event_scores(
        val_raw_events,
        component_calibrator,
        args.anomaly_template_weight,
        args.anomaly_semantic_weight,
        args.anomaly_time_weight,
    )

    val_seq = build_sequence_table(
        val_df,
        val_emb,
        val_events,
        id_col,
        message_col,
        time_col,
        label_col,
        args.topk_fraction,
    )

    val_calibration_seq = filter_sequence_table_by_ids(
        val_seq,
        val_calibration_ids,
    )
    val_development_seq = filter_sequence_table_by_ids(
        val_seq,
        val_development_ids,
    )

    calibration_normal_seq_scores = (
        val_calibration_seq.loc[
            val_calibration_seq["Node_block_id"]
            .astype(str)
            .isin(val_calibration_normal_ids),
            "anomaly_score",
        ]
        .to_numpy(dtype=float)
    )

    if len(calibration_normal_seq_scores) == 0:
        raise ValueError(
            "No normal validation calibration sequence scores are available."
        )

    (
        anomaly_threshold,
        anomaly_threshold_info,
    ) = calibrate_anomaly_threshold(
        calibration_normal_seq_scores,
        method=args.anomaly_threshold_method,
        quantile=args.anomaly_quantile,
        mad_k=args.anomaly_mad_k,
    )

    critical_anomaly_threshold = float(
        np.quantile(
            calibration_normal_seq_scores,
            args.critical_anomaly_quantile,
        )
    )

    anomaly_threshold_info.update(
        {
            "calibration_protocol": (
                "chronological_validation_calibration_portion_normal_only"
            ),
            "validation_calibration_fraction": float(
                args.validation_calibration_fraction
            ),
            "normal_calibration_sequences": int(
                len(val_calibration_normal_ids)
            ),
            "excluded_anomalous_calibration_sequences": int(
                len(val_calibration_anomalous_ids)
            ),
        }
    )

    save_json(
        shared_dir / "component_calibration.json",
        {
            "calibration_protocol": (
                "normal_events_from_validation_calibration_portion_only"
            ),
            "normal_calibration_sequences": int(
                len(val_calibration_normal_ids)
            ),
            "component_stats": component_calibrator.to_dict(),
        },
    )
    save_json(
        shared_dir / "anomaly_threshold_calibration.json",
        anomaly_threshold_info,
    )
    save_json(
        shared_dir / "critical_anomaly_threshold.json",
        {
            "protocol": (
                "normal_sequences_from_validation_calibration_portion_only"
            ),
            "quantile": float(args.critical_anomaly_quantile),
            "threshold": float(critical_anomaly_threshold),
        },
    )

    print(
        f"[anomaly threshold: VAL calibration NORMAL only] "
        f"threshold={anomaly_threshold:.6f}"
    )
    print(
        f"[critical anomaly threshold] "
        f"q={args.critical_anomaly_quantile:.4f} | "
        f"threshold={critical_anomaly_threshold:.6f}"
    )

    # ------------------------------------------------------------------
    # Build TRAIN normal semantic reference BEFORE drift-development tuning.
    # ------------------------------------------------------------------
    train_centroid_rows_for_reference = []

    train_reference_ids = (
        normal_train_ids
        if args.normal_only_training
        else set(
            train_df[id_col].astype(str).unique().tolist()
        )
    )

    for block_id, g in train_df.groupby(id_col, sort=False):
        if str(block_id) not in train_reference_ids:
            continue
        idx = g.index.to_numpy(dtype=np.int64)
        train_centroid_rows_for_reference.append(
            sequence_centroid(
                np.asarray(train_emb[idx])
            )
        )

    if not train_centroid_rows_for_reference:
        raise ValueError(
            "Could not build normal TRAIN semantic reference."
        )

    train_reference = sequence_centroid(
        np.stack(train_centroid_rows_for_reference)
    )

    # ------------------------------------------------------------------
    # NORMAL calibration sequences define drift-score distributions.
    # Windows are fixed (reference/recent); quantiles are tuned later.
    # ------------------------------------------------------------------
    normal_val_calibration_for_drift = (
        val_calibration_seq[
            val_calibration_seq["Node_block_id"]
            .astype(str)
            .isin(val_calibration_normal_ids)
        ]
        .sort_values("original_position", kind="mergesort")
        .reset_index(drop=True)
    )

    effective_ref, effective_recent = choose_effective_drift_windows(
        len(normal_val_calibration_for_drift),
        args.reference_window,
        args.recent_window,
    )

    calibration_drift_components = rolling_drift_component_scores(
        normal_val_calibration_for_drift,
        effective_ref,
        effective_recent,
        args.drift_semantic_weight,
        args.drift_template_weight,
        args.drift_time_weight,
    )

    if len(calibration_drift_components) == 0:
        raise ValueError(
            "Validation calibration portion produced no drift-score windows."
        )

    # ------------------------------------------------------------------
    # Construct CONTROLLED validation B/C scenarios from the development
    # portion only. These are used exclusively for hyperparameter selection.
    # ------------------------------------------------------------------
    validation_scenarios, validation_scenario_meta = build_scenarios(
        val_development_seq,
        train_reference,
        seed=args.seed,
        sudden_drift_label_window=args.sudden_drift_label_window,
        gradual_low=args.gradual_low,
        gradual_high=args.gradual_high,
        min_normal_sequences=args.min_normal_sequences,
    )

    validation_scenario_meta["source"] = (
        "validation_drift_development_portion"
    )
    validation_scenario_meta["note_v6"] = (
        "Used only for drift hyperparameter selection. "
        "No test sequence or test label is used."
    )

    save_json(
        shared_dir / "validation_drift_scenario_metadata.json",
        validation_scenario_meta,
    )

    # ------------------------------------------------------------------
    # Tune drift hyperparameters on VALIDATION B/C only.
    # ------------------------------------------------------------------
    best_drift_cfg, tuning_table = tune_drift_hyperparameters(
        calibration_components=calibration_drift_components,
        dev_scenarios=validation_scenarios,
        anomaly_threshold=anomaly_threshold,
        critical_anomaly_threshold=critical_anomaly_threshold,
        reference_window=effective_ref,
        recent_window=effective_recent,
        semantic_weight=args.drift_semantic_weight,
        template_weight=args.drift_template_weight,
        time_weight=args.drift_time_weight,
        combined_quantiles=args.tune_combined_quantiles,
        component_quantiles=args.tune_component_quantiles,
        component_agreements=args.tune_component_agreements,
        coherences=args.tune_coherences,
        persistences=args.tune_persistences,
    )

    tuning_table.to_csv(
        shared_dir / "validation_drift_hyperparameter_search.csv",
        index=False,
    )
    save_json(
        shared_dir / "selected_drift_hyperparameters.json",
        best_drift_cfg,
    )

    drift_threshold = float(
        best_drift_cfg["drift_threshold"]
    )
    semantic_drift_threshold = float(
        best_drift_cfg["semantic_threshold"]
    )
    template_drift_threshold = float(
        best_drift_cfg["template_threshold"]
    )
    time_drift_threshold = float(
        best_drift_cfg["time_threshold"]
    )
    selected_component_agreement = int(
        best_drift_cfg["min_component_agreement"]
    )
    selected_min_coherence = float(
        best_drift_cfg["min_coherence"]
    )
    selected_persistence = int(
        best_drift_cfg["persistence"]
    )
    selected_drift_quantile = float(
        best_drift_cfg["combined_quantile"]
    )
    selected_component_quantile = float(
        best_drift_cfg["component_quantile"]
    )

    print(
        "[VAL drift tuning] selected: "
        f"combined_q={selected_drift_quantile:.2f}, "
        f"component_q={selected_component_quantile:.2f}, "
        f"agreement={selected_component_agreement}/3, "
        f"coherence={selected_min_coherence:.2f}, "
        f"persistence={selected_persistence}"
    )
    print(
        "[VAL drift tuning] "
        f"mean F1={best_drift_cfg['mean_drift_f1']:.4f} | "
        f"mean delay={best_drift_cfg['mean_detection_delay']}"
    )

    save_json(
        shared_dir / "validation_protocol_v6.json",
        {
            "calibration_fraction": float(
                args.validation_calibration_fraction
            ),
            "calibration_sequence_count": int(
                len(val_calibration_ids)
            ),
            "development_sequence_count": int(
                len(val_development_ids)
            ),
            "selection_metric_primary": "mean_drift_f1_across_validation_B_C",
            "selection_tiebreak_1": "lower_mean_detection_delay",
            "selection_tiebreak_2": "fewer_false_drift_predictions",
            "test_used_for_tuning": False,
        },
    )

    # ------------------------------------------------------------------
    # TEST: MULTI-COMPONENT SCORES WITH LOCKED MODEL + LOCKED CALIBRATION
    # ------------------------------------------------------------------
    test_score_ds = SequenceWindowDataset(
        test_df,
        test_emb,
        test_template_ids,
        id_col,
        time_col,
        time_scaler,
        args.window_size,
        selected_ids=None,
        return_meta=True,
    )

    test_raw_events = score_events_raw(
        model,
        test_score_ds,
        test_df,
        id_col,
        time_col,
        device,
        args.batch_size,
    )

    test_events = combine_event_scores(
        test_raw_events,
        component_calibrator,
        args.anomaly_template_weight,
        args.anomaly_semantic_weight,
        args.anomaly_time_weight,
    )

    test_events.to_csv(
        shared_dir / "test_event_scores.csv",
        index=False,
    )

    test_seq = build_sequence_table(
        test_df,
        test_emb,
        test_events,
        id_col,
        message_col,
        time_col,
        label_col,
        args.topk_fraction,
    )

    # Freeze the anomaly detector output ONCE.
    # A/B/C will reuse these exact per-Node_block_id anomaly scores.
    frozen_score_cols = [
        "Node_block_id",
        "original_position",
        "start_time",
        "end_time",
        "n_events",
        "anomaly_score",
        "template_score",
        "semantic_score",
        "time_score",
    ]
    if "binary_label" in test_seq.columns:
        frozen_score_cols.append("binary_label")

    test_seq[frozen_score_cols].to_csv(
        shared_dir / "test_sequence_anomaly_scores_FROZEN.csv",
        index=False,
    )

    save_json(
        shared_dir / "frozen_anomaly_score_protocol.json",
        {
            "description": (
                "Test anomaly scores are computed once from the original test "
                "sequences and reused unchanged in Experiments A, B, and C."
            ),
            "anomaly_threshold": float(anomaly_threshold),
            "critical_anomaly_threshold": float(
                critical_anomaly_threshold
            ),
            "critical_anomaly_quantile": float(
                args.critical_anomaly_quantile
            ),
        },
    )

    scenarios, scenario_meta = build_scenarios(
        test_seq,
        train_reference,
        seed=args.seed,
        sudden_drift_label_window=args.sudden_drift_label_window,
        gradual_low=args.gradual_low,
        gradual_high=args.gradual_high,
        min_normal_sequences=args.min_normal_sequences,
    )

    save_json(
        shared_dir / "scenario_generation_metadata.json",
        scenario_meta,
    )

    # ------------------------------------------------------------------
    # SAVE A/B/C ONCE FOR ALL BASELINES
    # ------------------------------------------------------------------
    scenario_dataset_dir = (
        Path(args.dataset_dir)
        / args.scenario_dataset_dir
    )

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

    selected = (
        ["A", "B", "C"]
        if args.experiment == "all"
        else [args.experiment]
    )

    summary = {}

    for key in selected:
        scenario_df = scenarios[key]
        scenario_dir = out_root / key
        scenario_dir.mkdir(parents=True, exist_ok=True)

        dataframe_for_csv(scenario_df).to_csv(
            scenario_dir / "scenario_manifest.csv",
            index=False,
        )

        enable_drift = (key != "A")

        non_adaptive_df = classify_scenario(
            scenario_df,
            anomaly_threshold,
            critical_anomaly_threshold,
            drift_threshold,
            semantic_drift_threshold,
            template_drift_threshold,
            time_drift_threshold,
            selected_component_agreement,
            effective_ref,
            effective_recent,
            selected_persistence,
            selected_min_coherence,
            args.drift_semantic_weight,
            args.drift_template_weight,
            args.drift_time_weight,
            online_adapt=False,
            adapt_alpha=args.adapt_alpha,
            enable_drift=enable_drift,
        )

        drift_adaptive_df = classify_scenario(
            scenario_df,
            anomaly_threshold,
            critical_anomaly_threshold,
            drift_threshold,
            semantic_drift_threshold,
            template_drift_threshold,
            time_drift_threshold,
            selected_component_agreement,
            effective_ref,
            effective_recent,
            selected_persistence,
            selected_min_coherence,
            args.drift_semantic_weight,
            args.drift_template_weight,
            args.drift_time_weight,
            online_adapt=True,
            adapt_alpha=args.adapt_alpha,
            enable_drift=enable_drift,
        )

        dataframe_for_csv(
            non_adaptive_df
        ).to_csv(
            scenario_dir
            / "test_predictions_NON_ADAPTIVE.csv",
            index=False,
        )

        dataframe_for_csv(
            drift_adaptive_df
        ).to_csv(
            scenario_dir
            / "test_predictions_DRIFT_ADAPTIVE.csv",
            index=False,
        )

        metrics = {
            "scenario": key,
            "scenario_name": SCENARIOS[key],
            "evaluation_mode": (
                "binary_anomaly_only"
                if key == "A"
                else "event_based_concept_drift"
            ),
            "non_adaptive": {
                "standard_binary": standard_binary_metrics(
                    non_adaptive_df
                ),
                # Secondary diagnostic only:
                "three_class_diagnostic": (
                    None
                    if key == "A"
                    else scenario_three_class_metrics(
                        non_adaptive_df
                    )
                ),
                # Primary concept-drift evaluation:
                "drift_event": (
                    None
                    if key == "A"
                    else drift_event_metrics(
                        non_adaptive_df
                    )
                ),
                "adaptation": None,
            },
            "drift_adaptive": {
                "standard_binary": standard_binary_metrics(
                    drift_adaptive_df
                ),
                # Secondary diagnostic only:
                "three_class_diagnostic": (
                    None
                    if key == "A"
                    else scenario_three_class_metrics(
                        drift_adaptive_df
                    )
                ),
                # Primary concept-drift evaluation:
                "drift_event": (
                    None
                    if key == "A"
                    else drift_event_metrics(
                        drift_adaptive_df
                    )
                ),
                # Primary adaptation evaluation:
                "adaptation": (
                    None
                    if key == "A"
                    else adaptive_stabilization_metrics(
                        drift_adaptive_df,
                        stabilization_window=args.stabilization_window,
                    )
                ),
            },
        }

        save_json(
            scenario_dir / "metrics.json",
            metrics,
        )

        for mode_key, mode_label in [
            ("non_adaptive", "NON_ADAPTIVE"),
            ("drift_adaptive", "DRIFT_ADAPTIVE"),
        ]:
            binary_metrics = metrics[mode_key]["standard_binary"]

            if (
                binary_metrics
                and binary_metrics.get("classification_report")
            ):
                pd.DataFrame(
                    binary_metrics["classification_report"]
                ).T.to_csv(
                    scenario_dir
                    / f"classification_report_BINARY_{mode_label}.csv"
                )

            three_metrics = metrics[mode_key][
                "three_class_diagnostic"
            ]

            if (
                three_metrics
                and three_metrics.get("classification_report")
            ):
                pd.DataFrame(
                    three_metrics["classification_report"]
                ).T.to_csv(
                    scenario_dir
                    / f"classification_report_3CLASS_DIAGNOSTIC_{mode_label}.csv"
                )

            if key != "A":
                event_metrics = metrics[mode_key]["drift_event"]
                if event_metrics:
                    save_json(
                        scenario_dir
                        / f"drift_event_metrics_{mode_label}.json",
                        event_metrics,
                    )

                adaptation_metrics = metrics[mode_key]["adaptation"]
                if adaptation_metrics:
                    save_json(
                        scenario_dir
                        / f"adaptation_metrics_{mode_label}.json",
                        adaptation_metrics,
                    )

        summary[key] = metrics

        print("\n" + "-" * 78)
        print(f"Experiment {key}: {SCENARIOS[key]}")
        if key == "A":
            print(
                "Evaluation mode: PURE BINARY ANOMALY BENCHMARK "
                "(drift decisions disabled)"
            )
        else:
            print(
                "Evaluation mode: ANOMALY + CONCEPT DRIFT "
                "(two-level anomaly protection enabled)"
            )
        print("-" * 78)

        for display_name, mode_key, result_df in [
            (
                "NON-ADAPTIVE",
                "non_adaptive",
                non_adaptive_df,
            ),
            (
                "DRIFT-ADAPTIVE",
                "drift_adaptive",
                drift_adaptive_df,
            ),
        ]:
            print(
                f"\n[{display_name}] "
                "Binary classification report"
            )

            binary_text = printable_binary_report(
                result_df
            )

            print(
                binary_text
                if binary_text
                else "Binary labels unavailable."
            )

            if key != "A":
                event = metrics[mode_key]["drift_event"]

                if event:
                    print(
                        f"[{display_name}] "
                        "PRIMARY drift-event metrics"
                    )
                    print(
                        f"  detected="
                        f"{event['drift_event_detected']} | "
                        f"missed={event['missed_drift']} | "
                        f"delay="
                        f"{event['detection_delay_sequences']} sequences"
                    )
                    print(
                        f"  false alarms before change="
                        f"{event['false_drift_alarms_before_change']} | "
                        f"false alarms / 1000 pre-change="
                        f"{event['false_drift_alarm_rate_per_1000_pre_change_sequences']:.4f}"
                    )
                    print(
                        f"  DRIFT predictions in transition="
                        f"{event['drift_predictions_inside_transition']} | "
                        f"post-transition DRIFT predictions="
                        f"{event['post_transition_drift_predictions']}"
                    )

                adaptation = metrics[mode_key]["adaptation"]

                if adaptation:
                    print(
                        f"[{display_name}] "
                        "PRIMARY adaptation metrics"
                    )
                    print(
                        f"  stabilized="
                        f"{adaptation['stabilized']} | "
                        f"stabilization delay after transition="
                        f"{adaptation['stabilization_delay_after_transition_sequences']}"
                    )
                    print(
                        f"  post-change normal rate="
                        f"{adaptation['post_change_normal_rate']:.4f} | "
                        f"false anomaly rate="
                        f"{adaptation['post_change_false_anomaly_rate']:.4f} | "
                        f"residual drift rate="
                        f"{adaptation['post_change_residual_drift_rate']:.4f}"
                    )

                three_text = printable_three_class_report(
                    result_df
                )

                if three_text:
                    print(
                        f"[{display_name}] "
                        "Three-class report "
                        "(SECONDARY DIAGNOSTIC ONLY)"
                    )
                    print(three_text)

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

    save_json(
        shared_dir / "run_info.json",
        asdict(run_info),
    )

    save_json(
        shared_dir / "training_history.json",
        history,
    )

    save_json(
        shared_dir / "all_selected_metrics.json",
        summary,
    )

    # Compact paper-oriented metric table.
    paper_rows = []
    for scenario_key, scenario_metrics in summary.items():
        for mode_key in ["non_adaptive", "drift_adaptive"]:
            mode_metrics = scenario_metrics[mode_key]
            row = {
                "scenario": scenario_key,
                "scenario_name": scenario_metrics["scenario_name"],
                "mode": mode_key,
            }

            binary = mode_metrics.get("standard_binary")
            if binary:
                report = binary.get("classification_report", {})
                class1 = report.get("Class 1", {})
                row.update(
                    {
                        "anomaly_precision": class1.get("precision"),
                        "anomaly_recall": class1.get("recall"),
                        "anomaly_f1": class1.get("f1-score"),
                        "accuracy": binary.get("accuracy"),
                    }
                )

            event = mode_metrics.get("drift_event")
            if event:
                row.update(
                    {
                        "drift_detected": event.get(
                            "drift_event_detected"
                        ),
                        "drift_delay": event.get(
                            "detection_delay_sequences"
                        ),
                        "false_drift_alarms_before_change": event.get(
                            "false_drift_alarms_before_change"
                        ),
                        "false_drift_alarms_per_1000": event.get(
                            "false_drift_alarm_rate_per_1000_pre_change_sequences"
                        ),
                    }
                )

            adaptation = mode_metrics.get("adaptation")
            if adaptation:
                row.update(
                    {
                        "stabilized": adaptation.get("stabilized"),
                        "stabilization_delay": adaptation.get(
                            "stabilization_delay_after_transition_sequences"
                        ),
                        "post_change_false_anomaly_rate": adaptation.get(
                            "post_change_false_anomaly_rate"
                        ),
                        "post_change_residual_drift_rate": adaptation.get(
                            "post_change_residual_drift_rate"
                        ),
                    }
                )

            paper_rows.append(row)

    pd.DataFrame(paper_rows).to_csv(
        shared_dir / "paper_metrics_summary_v7.csv",
        index=False,
    )

    save_json(
        shared_dir / "model_configuration.json",
        {
            "learning_paradigm": (
                "semi-supervised one-class training with self-supervised "
                "multi-head temporal prediction"
                if args.normal_only_training
                else
                "self-supervised multi-head temporal prediction"
            ),
            "normal_only_training": bool(args.normal_only_training),
            "train_normal_sequence_count": int(len(normal_train_ids)),
            "train_excluded_anomalous_sequence_count": int(len(anomalous_train_ids)),
            "architecture": (
                "Template-ID embedding + frozen MiniLM + Time2Vec "
                "-> Attention-GRU -> template/semantic/time heads"
            ),
            "template_vocab_size": len(vocabulary),
            "template_embedding_dim": args.template_embed_dim,
            "semantic_embedding_dim": semantic_dim,
            "time_embedding_dim": args.time_embed_dim,
            "gru_hidden": args.hidden_dim,
            "gru_layers": args.gru_layers,
            "loss_weights": {
                "template": args.template_loss_weight,
                "semantic": args.semantic_loss_weight,
                "time": args.time_loss_weight,
            },
            "anomaly_score_weights": {
                "template": args.anomaly_template_weight,
                "semantic": args.anomaly_semantic_weight,
                "time": args.anomaly_time_weight,
            },
            "anomaly_threshold": anomaly_threshold_info,
            "critical_anomaly_threshold": {
                "quantile": args.critical_anomaly_quantile,
                "threshold": critical_anomaly_threshold,
                "purpose": (
                    "Protect extreme anomalies from drift override in B/C"
                ),
            },
            "evaluation_v7": {
                "primary_drift_view": "change_event_detection",
                "three_class_metrics": "secondary_diagnostic_only",
                "stabilization_window": int(
                    args.stabilization_window
                ),
                "primary_metrics": [
                    "drift_event_detected",
                    "detection_delay_sequences",
                    "false_drift_alarms_before_change",
                    "false_drift_alarm_rate_per_1000_pre_change_sequences",
                    "stabilization_delay_after_transition_sequences",
                    "post_change_false_anomaly_rate",
                    "post_change_residual_drift_rate",
                ],
            },
            "drift_detector": {
                "type": "multi_signal_semantic_template_time",
                "score_weights": {
                    "semantic": args.drift_semantic_weight,
                    "template": args.drift_template_weight,
                    "time": args.drift_time_weight,
                },
                "thresholds": {
                    "composite": drift_threshold,
                    "semantic": semantic_drift_threshold,
                    "template": template_drift_threshold,
                    "time": time_drift_threshold,
                },
                "threshold_quantile": selected_drift_quantile,
                "component_threshold_quantile": selected_component_quantile,
                "min_component_agreement": selected_component_agreement,
                "reference_window": effective_ref,
                "recent_window": effective_recent,
                "persistence": selected_persistence,
                "min_coherence": selected_min_coherence,
                "selection_source": "validation_drift_development_only",
                "adapt_alpha": args.adapt_alpha,
            },
            "val_unknown_template_rate": val_unk_rate,
            "test_unknown_template_rate": test_unk_rate,
        },
    )

    print("\n" + "=" * 78)
    print(f"DONE. Results: {out_root.resolve()}")
    print(
        "Original train.pkl / val.pkl / test.pkl were never modified."
    )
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
        raise ValueError(
            "training.train_internal_ratio must be between 0.5 and 1.0"
        )

    if args.window_size < 1:
        raise ValueError(
            "training.window_size must be >= 1"
        )

    if not isinstance(args.normal_only_training, bool):
        raise ValueError(
            "training.normal_only must be true or false"
        )

    if not (0.0 < args.topk_fraction <= 1.0):
        raise ValueError(
            "anomaly.topk_fraction must be in (0,1]"
        )

    if args.anomaly_threshold_method not in {
        "mad",
        "quantile",
    }:
        raise ValueError(
            "anomaly.threshold_method must be mad or quantile"
        )

    if (
        args.anomaly_threshold_method == "quantile"
        and not (0.5 < args.anomaly_quantile < 1.0)
    ):
        raise ValueError(
            "anomaly.threshold_quantile must be in (0.5,1)"
        )

    if args.anomaly_mad_k <= 0:
        raise ValueError(
            "anomaly.mad_k must be > 0"
        )

    if not (0.5 < args.critical_anomaly_quantile < 1.0):
        raise ValueError(
            "anomaly.critical_threshold_quantile must be in (0.5,1)"
        )

    if (
        args.anomaly_threshold_method == "quantile"
        and args.critical_anomaly_quantile <= args.anomaly_quantile
    ):
        raise ValueError(
            "critical_threshold_quantile must be greater than threshold_quantile"
        )

    for name, value in [
        ("loss.template", args.template_loss_weight),
        ("loss.semantic", args.semantic_loss_weight),
        ("loss.time", args.time_loss_weight),
        (
            "anomaly.score_weights.template",
            args.anomaly_template_weight,
        ),
        (
            "anomaly.score_weights.semantic",
            args.anomaly_semantic_weight,
        ),
        (
            "anomaly.score_weights.time",
            args.anomaly_time_weight,
        ),
    ]:
        if value < 0:
            raise ValueError(
                f"{name} must be >= 0"
            )

    if not (
        0.5
        < args.drift_quantile
        < 1.0
    ):
        raise ValueError(
            "drift.threshold_quantile must be in (0.5,1)"
        )

    if not (
        0.0
        <= args.gradual_low
        < args.gradual_high
        <= 1.0
    ):
        raise ValueError(
            "Require 0 <= controlled_drift.gradual_low "
            "< controlled_drift.gradual_high <= 1"
        )

    if args.persistence < 1:
        raise ValueError(
            "drift.persistence must be >= 1"
        )

    for name, value in [
        ("drift.score_weights.semantic", args.drift_semantic_weight),
        ("drift.score_weights.template", args.drift_template_weight),
        ("drift.score_weights.time", args.drift_time_weight),
    ]:
        if value < 0:
            raise ValueError(f"{name} must be >= 0")

    if (
        args.drift_semantic_weight
        + args.drift_template_weight
        + args.drift_time_weight
        <= 0
    ):
        raise ValueError(
            "drift.score_weights must sum to > 0"
        )

    if not (0.5 < args.drift_component_quantile < 1.0):
        raise ValueError(
            "drift.component_threshold_quantile must be in (0.5,1)"
        )

    if args.drift_min_component_agreement not in {1, 2, 3}:
        raise ValueError(
            "drift.min_component_agreement must be 1, 2, or 3"
        )

    if not (0.2 <= args.validation_calibration_fraction <= 0.8):
        raise ValueError(
            "validation.calibration_fraction must be between 0.2 and 0.8"
        )

    for q in (
        list(args.tune_combined_quantiles)
        + list(args.tune_component_quantiles)
    ):
        if not (0.5 < q < 1.0):
            raise ValueError(
                "All validation drift tuning quantiles must be in (0.5,1)"
            )

    if not args.tune_component_agreements:
        raise ValueError(
            "validation.drift_tuning.min_component_agreement cannot be empty"
        )
    if any(x not in {1, 2, 3} for x in args.tune_component_agreements):
        raise ValueError(
            "Validation component agreement values must be 1, 2, or 3"
        )
    if any(x < 1 for x in args.tune_persistences):
        raise ValueError(
            "Validation persistence values must be >= 1"
        )

    if args.stabilization_window < 1:
        raise ValueError(
            "evaluation.stabilization_window must be >= 1"
        )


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
