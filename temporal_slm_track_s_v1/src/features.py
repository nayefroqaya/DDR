"""Frozen semantic embeddings, novelty features and padded tensors.

Nothing here is fitted on validation or test: the encoder is frozen and pretrained, and every
statistic (seen-message set, nearest-train-message similarity, count vocabulary) uses TRAIN only.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import sparse

from data import SeqSet, Vocab


# ----------------------------------------------------------------------------- embeddings
def _mock_encode(texts: List[str], dim: int = 32) -> np.ndarray:
    """Deterministic CPU stand-in for tests: bag of hashed tokens -> unit vector."""
    out = np.zeros((len(texts), dim), np.float32)
    for i, t in enumerate(texts):
        for tok in str(t).lower().split():
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            out[i, h % dim] += 1.0 if (h >> 8) % 2 else -1.0
    n = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.maximum(n, 1e-6)


def encode_messages(messages: List[str], name: str, batch_size: int, cache_dir: Path,
                    device: str) -> np.ndarray:
    if name == "mock":
        return _mock_encode(messages)
    key = hashlib.sha256(("\n".join(messages) + "|" + name).encode()).hexdigest()[:16]
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"emb_{key}.npy"
    if path.exists():
        arr = np.load(path)
        if arr.shape[0] == len(messages):
            return arr
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(name, device=device)
    arr = model.encode(messages, batch_size=batch_size, convert_to_numpy=True,
                       normalize_embeddings=True, show_progress_bar=True).astype(np.float32)
    np.save(path, arr)
    return arr


def nearest_train_similarity(emb: np.ndarray, seen: np.ndarray, chunk: int = 4096) -> np.ndarray:
    """Cosine similarity of every message to its closest TRAIN message (1.0 for train messages)."""
    ref = emb[seen]
    sim = np.ones(len(emb), np.float32)
    idx = np.flatnonzero(~seen)
    if len(ref) == 0:
        sim[idx] = 0.0
        return sim
    for s in range(0, len(idx), chunk):
        part = idx[s:s + chunk]
        sim[part] = (emb[part] @ ref.T).max(axis=1)
    return sim


def nearest_train_index(emb: np.ndarray, seen: np.ndarray, chunk: int = 4096) -> Tuple[np.ndarray, np.ndarray]:
    """Index and cosine similarity of each message's closest TRAIN message (itself if in TRAIN)."""
    idx = np.arange(len(emb))
    sim = np.ones(len(emb), np.float32)
    ref_ids = np.flatnonzero(seen)
    todo = np.flatnonzero(~seen)
    if len(ref_ids) == 0:
        sim[todo] = 0.0
        return idx, sim
    ref = emb[ref_ids]
    for s in range(0, len(todo), chunk):
        part = todo[s:s + chunk]
        m = emb[part] @ ref.T
        j = m.argmax(1)
        idx[part] = ref_ids[j]
        sim[part] = m[np.arange(len(part)), j]
    return idx, sim


# ----------------------------------------------------------------------------- novelty
def causal_novelty(seqs: Dict[str, SeqSet], emb: np.ndarray, device: str = "cpu", chunk: int = 2048):
    """Time-causal, label-free novelty, defined the same way in TRAIN, VAL and TEST.

    Windows are replayed in completion order (train, then val, then test). An event is "new" if
    its message never occurred in any earlier-completed window. A message's novelty distance is
    1 - cosine similarity to the closest message that appeared before it. Unlike "unseen in
    TRAIN" (always 0 on train, so the model never learns what it means), this feature has the
    same meaning in every period, so the classifier learns how to use it.
    """
    import torch
    V = emb.shape[0]
    first = np.full(V, np.iinfo(np.int64).max, np.int64)
    g = 0
    for k in ("train", "val", "test"):
        for c in seqs[k].codes:
            u = np.unique(c)
            new = u[first[u] == np.iinfo(np.int64).max]
            first[new] = g
            g += 1
    flags, g = {}, 0
    for k in ("train", "val", "test"):
        fl = []
        for c in seqs[k].codes:
            fl.append(first[c] == g)
            g += 1
        flags[k] = fl
    dist = np.ones(V, np.float32)
    dev = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    E = torch.as_tensor(emb, device=dev)
    F_ = torch.as_tensor(first, device=dev)
    for s0 in range(0, V, chunk):
        rows = slice(s0, min(V, s0 + chunk))
        sim = E[rows] @ E.T
        earlier = F_[None, :] < F_[rows][:, None]
        sim = sim.masked_fill(~earlier, -2.0)
        best = sim.max(1).values.clamp(min=-1.0)
        d = (1.0 - best).clamp(0, 2).cpu().numpy()
        d[~earlier.any(1).cpu().numpy()] = 1.0
        dist[rows] = d
    return flags, dist


def train_set_novelty(seqs: Dict[str, SeqSet], vocab: Vocab, near_sim: np.ndarray):
    """Old definition (V1): unseen in TRAIN. Kept only for comparison."""
    flags = {k: [~vocab.seen_in_train[c] for c in seqs[k].codes] for k in seqs}
    return flags, (1.0 - near_sim).astype(np.float32)


# ----------------------------------------------------------------------------- tensors
def compress(codes: np.ndarray, dts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge consecutive duplicate messages: (codes, repeat counts, summed gap)."""
    if len(codes) == 0:
        return codes, np.zeros(0, np.float32), dts
    change = np.r_[True, codes[1:] != codes[:-1]]
    starts = np.flatnonzero(change)
    counts = np.diff(np.r_[starts, len(codes)]).astype(np.float32)
    gaps = np.add.reduceat(dts, starts).astype(np.float32)
    return codes[starts], counts, gaps


def _fit_len(arr: np.ndarray, max_len: int) -> np.ndarray:
    if len(arr) <= max_len:
        return arr
    h = max_len // 2  # keep the beginning and the end of very long sequences
    return np.r_[arr[:h], arr[-(max_len - h):]]


def pad_sequences(s: SeqSet, flags: List[np.ndarray], ndist: np.ndarray, max_len: int,
                  compressed: bool) -> Dict[str, np.ndarray]:
    n = len(s.ids)
    codes = np.zeros((n, max_len), np.int64)          # 0 = padding; message i -> i + 1
    num = np.zeros((n, max_len, 4), np.float32)       # log count, log gap, new flag, novelty distance
    mask = np.zeros((n, max_len), bool)
    elab = np.zeros((n, max_len), np.float32)        # event (run) labels, used only as TRAIN targets
    evs = s.ev_labels if s.ev_labels else [np.zeros(len(c), np.int8) for c in s.codes]
    for i, (c, d, f, e) in enumerate(zip(s.codes, s.dts, flags, evs)):
        if compressed:
            starts = np.flatnonzero(np.r_[True, c[1:] != c[:-1]]) if len(c) else np.zeros(0, int)
            c, cnt, gap = compress(c, d)
            if len(starts):
                f = np.maximum.reduceat(f.astype(np.int8), starts).astype(bool)
                e = np.maximum.reduceat(e.astype(np.int8), starts)
        else:
            cnt, gap = np.ones(len(c), np.float32), d
        c, cnt, gap, f, e = (_fit_len(a, max_len) for a in (c, cnt, gap, f, e))
        L = len(c)
        codes[i, :L] = c + 1
        num[i, :L, 0] = np.log1p(cnt)
        num[i, :L, 1] = np.log1p(gap)
        num[i, :L, 2] = f
        num[i, :L, 3] = f * ndist[c]
        elab[i, :L] = e
        mask[i, :L] = True
    return {"codes": codes, "num": num, "mask": mask, "elab": elab}


def window_features(s: SeqSet, flags: List[np.ndarray], ndist: np.ndarray) -> np.ndarray:
    """Per-sequence summary: length, diversity, novelty. Used by ours and count_hgb."""
    rows = []
    for c, d, unseen in zip(s.codes, s.dts, flags):
        dist = unseen * ndist[c]
        rows.append([np.log1p(len(c)), len(np.unique(c)) / max(len(c), 1), unseen.mean(),
                     np.log1p(unseen.sum()), float(dist.max()) if len(c) else 0.0,
                     float(dist.mean()) if len(c) else 0.0,
                     np.log1p(float(d.sum())), np.log1p(float(d.max()) if len(d) else 0.0)])
    return np.asarray(rows, np.float32)


WINDOW_FEATURE_NAMES = ["log_len", "distinct_ratio", "new_frac", "log_new_n",
                        "max_novel_dist", "mean_novel_dist", "log_span_s", "log_max_gap_s"]
NOVELTY_WINDOW_COLS = [2, 3, 4, 5]


def count_matrix(s: SeqSet, vocab: Vocab) -> sparse.csr_matrix:
    """Event-count vector over TRAIN messages; column 0 collects all unseen messages."""
    train_ids = np.flatnonzero(vocab.seen_in_train)
    col = np.zeros(len(vocab.messages), np.int64)
    col[train_ids] = np.arange(1, len(train_ids) + 1)
    indptr, indices, data = [0], [], []
    for c in s.codes:
        u, k = np.unique(col[c], return_counts=True)
        indices.extend(u.tolist())
        data.extend(k.tolist())
        indptr.append(len(indices))
    return sparse.csr_matrix((np.asarray(data, np.float32), indices, indptr),
                             shape=(len(s.codes), len(train_ids) + 1))
