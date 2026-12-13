"""Loading, leakage audit and sequence building for Track S.

Input PKLs are the existing chronological 60/10/30 splits (read only, never written).
One sequence = one Node_block_id (HDFS block or W120 window). Sequence label = max event label.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

SPLITS = ("train", "val", "test")


# ----------------------------------------------------------------------------- loading
def load_split(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing PKL: {path}")
    df = pd.read_pickle(path)  # trusted local file produced by the user's preprocessing
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{path} does not contain a pandas DataFrame")
    return df


def binary_labels(values: pd.Series, normal_values: List[str]) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(values):
        v = values.fillna(0).to_numpy()
        return (v > 0).astype(np.int8)
    normal = {str(x).strip().lower() for x in normal_values}
    s = values.astype(str).str.strip().str.lower()
    return (~s.isin(normal)).to_numpy().astype(np.int8)


_MASKS = [
    (re.compile(r"blk_-?\d+"), "<BLK>"),
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b"), "<IP>"),
    (re.compile(r"\b0x[0-9a-fA-F]+\b"), "<HEX>"),
    (re.compile(r"\b[0-9a-fA-F]{8,}\b"), "<HEX>"),
    (re.compile(r"(?:/[\w.\-]+){2,}"), "<PATH>"),
    (re.compile(r"\b\d+(?:\.\d+)?\b"), "<NUM>"),
]


def mask_content(text: str) -> str:
    """Parse-free normalisation (NeuralLog-style): mask variable fields, no fitted parser."""
    t = str(text).replace("<*>", "<V>")
    for rx, tok in _MASKS:
        t = rx.sub(tok, t)
    t = re.sub(r"<(?:V|NUM|HEX|IP|PATH|BLK)>(?:[\s,]*<(?:V|NUM|HEX|IP|PATH|BLK)>)+", "<V>", t)  # merge runs
    return re.sub(r"\s+", " ", t).strip()


# ----------------------------------------------------------------------------- audit
def leakage_audit(frames: Dict[str, pd.DataFrame], cols: dict, strict_order: bool) -> dict:
    """Same guarantees as the earlier projects: disjoint IDs / source rows, train < val < test."""
    report: dict = {"checks": {}}
    idc = cols["id"]
    ids = {k: set(frames[k][idc].astype(str).unique()) for k in SPLITS}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        n = len(ids[a] & ids[b])
        report["checks"][f"id_overlap_{a}_{b}"] = n
        if n:
            raise ValueError(f"LEAKAGE: {n} Node_block_id values shared by {a} and {b}")
    src = cols.get("source_row")
    if src and all(src in frames[k].columns for k in SPLITS):
        rows = {k: set(frames[k][src].unique()) for k in SPLITS}
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            n = len(rows[a] & rows[b])
            report["checks"][f"source_row_overlap_{a}_{b}"] = n
            if n:
                raise ValueError(f"LEAKAGE: {n} {src} values shared by {a} and {b}")
    else:
        report["checks"]["source_row_overlap"] = "column missing, skipped"
    eo = cols.get("event_order")
    if eo and all(eo in frames[k].columns for k in SPLITS):
        mx = {k: frames[k][eo].max() for k in SPLITS}
        mn = {k: frames[k][eo].min() for k in SPLITS}
        ok = bool(mx["train"] < mn["val"] and mx["val"] < mn["test"])
        report["checks"]["event_order_train_lt_val_lt_test"] = ok
        if strict_order and not ok:
            raise ValueError(f"LEAKAGE: event order not separated: max={mx} min={mn}")
    tc = cols["timestamp"]
    if all(tc in frames[k].columns for k in SPLITS):
        t = {k: pd.to_datetime(frames[k][tc], errors="coerce") for k in SPLITS}
        report["time_ranges"] = {k: [str(t[k].min()), str(t[k].max())] for k in SPLITS}
        report["checks"]["time_train_max_le_val_min"] = bool(t["train"].max() <= t["val"].min())
        report["checks"]["time_val_max_le_test_min"] = bool(t["val"].max() <= t["test"].min())
    return report


# ----------------------------------------------------------------------------- sequences
@dataclass
class SeqSet:  # noqa: D101
    ids: List[str]
    labels: np.ndarray                 # (n,) int8
    codes: List[np.ndarray]            # message code per event (index into Vocab.messages)
    dts: List[np.ndarray]              # seconds since previous event in the sequence (float32)
    last_time: np.ndarray              # completion time (for ordering outputs)
    ev_labels: List[np.ndarray] = field(default_factory=list)  # per-event 0/1 (TRAIN supervision only)


@dataclass
class Vocab:
    messages: List[str]
    seen_in_train: np.ndarray          # (V,) bool, fitted on TRAIN only
    train_counts: np.ndarray           # (V,) event counts in TRAIN
    meta: dict = field(default_factory=dict)


def _message_series(df: pd.DataFrame, cols: dict, source: str) -> pd.Series:
    if source == "content_masked":
        c = cols.get("content")
        if not c or c not in df.columns:
            raise ValueError(f"message.source=content_masked but column {c!r} is missing")
        return df[c].astype(str).map(mask_content)
    c = cols["template"]
    if c not in df.columns:
        raise ValueError(f"Template column {c!r} missing. Available: {list(df.columns)[:30]}")
    if source == "template_masked":  # Drain leaves hex/numbers in some templates: mask them
        t = df[c].astype(str)
        u = pd.Series(pd.unique(t))
        return t.map(dict(zip(u, u.map(mask_content))))
    return df[c].astype(str)


def build_sequences(frames: Dict[str, pd.DataFrame], cols: dict, normal_values: List[str],
                    source: str) -> tuple[Dict[str, SeqSet], Vocab]:
    idc, tc, lc = cols["id"], cols["timestamp"], cols["label"]
    eo = cols.get("event_order")
    keys = list(frames)  # train/val/test (+ optional test scenarios such as test_B, test_C)
    msgs = {k: _message_series(frames[k], cols, source) for k in keys}
    # one shared string table; codes are identities only (no fitted statistics leak from val/test)
    uniq = pd.Index(pd.unique(pd.concat([msgs[k] for k in keys], ignore_index=True)))
    out: Dict[str, SeqSet] = {}
    # Per-line labels: the earlier preprocessing copies the WINDOW label into BinaryLabel and keeps the
    # original per-line label in EventBinaryLabel (node-aware) and/or the raw Drain "Label" column.
    cands = [c for c in (cols.get("event_label"), "EventBinaryLabel", "Label") if c]
    evc = next((c for c in cands if all(c in frames[k].columns for k in keys)), None)
    event_label_source = evc or f"{lc} (no per-line label column found)"
    for k in keys:
        df = frames[k]
        work = pd.DataFrame({
            "id": df[idc].astype(str).to_numpy(),
            "code": uniq.get_indexer(msgs[k]),
            "t": pd.to_datetime(df[tc], errors="coerce").to_numpy(),
            "y": binary_labels(df[lc], normal_values),
            "ye": binary_labels(df[evc], normal_values) if evc else binary_labels(df[lc], normal_values),
            "o": df[eo].to_numpy() if eo and eo in df.columns else np.arange(len(df)),
        })
        work = work.sort_values(["id", "o"], kind="mergesort")
        tsec = work["t"].astype("int64").to_numpy() / 1e9
        tsec = np.where(work["t"].isna().to_numpy(), np.nan, tsec)
        id_arr = work["id"].to_numpy()
        if len(id_arr) == 0:
            raise ValueError(f"{k} split is empty")
        bounds = np.flatnonzero(id_arr[1:] != id_arr[:-1]) + 1
        starts = np.r_[0, bounds]
        dt_all = np.diff(tsec, prepend=tsec[0])
        dt_all[starts] = 0.0                      # never look across sequences
        dt_all = np.nan_to_num(np.clip(dt_all, 0, None), nan=0.0).astype(np.float32)
        ids = id_arr[starts].tolist()
        labels = np.maximum.reduceat(work["y"].to_numpy(np.int8), starts)
        codes = np.split(work["code"].to_numpy(np.int64), bounds)
        dts = np.split(dt_all, bounds)
        evl = np.split(work["ye"].to_numpy(np.int8), bounds)
        ts_f = np.where(np.isnan(tsec), -np.inf, tsec)
        last = np.maximum.reduceat(ts_f, starts)
        last = np.where(np.isinf(last), np.nan, last)
        order = np.argsort(np.asarray(last, dtype=float), kind="mergesort")  # completion order
        out[k] = SeqSet([ids[i] for i in order], np.asarray(labels, np.int8)[order],
                        [codes[i] for i in order], [dts[i] for i in order],
                        np.asarray(last, dtype=float)[order], [evl[i] for i in order])
    train_counts = np.bincount(np.concatenate(out["train"].codes), minlength=len(uniq))
    vocab = Vocab(uniq.tolist(), train_counts > 0, train_counts,
                  meta={"n_messages_total": len(uniq), "n_messages_train": int((train_counts > 0).sum()),
                        "message_source": source, "event_label_column": event_label_source})
    return out, vocab


def describe(seqs: Dict[str, SeqSet], vocab: Vocab) -> dict:
    d = {}
    for k, s in seqs.items():
        unseen = [float(np.mean(~vocab.seen_in_train[c])) for c in s.codes]
        d[k] = {"sequences": len(s.ids), "anomalies": int(s.labels.sum()),
                "prevalence": float(s.labels.mean()) if len(s.ids) else 0.0,
                "events": int(sum(len(c) for c in s.codes)),
                "mean_len": float(np.mean([len(c) for c in s.codes])) if s.codes else 0.0,
                "seqs_with_unseen_message": int(sum(u > 0 for u in unseen))}
    d["vocab"] = vocab.meta
    return d


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))
