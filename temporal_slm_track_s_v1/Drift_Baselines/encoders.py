"""Message encoders used by the original baselines (all frozen, computed once per unique message, cached).

  * NeuralLog : bert-base-uncased, mean of the last hidden layer over all tokens (data_loader.bert_encoder)
  * LogFormer : SentenceTransformer distilbert-base-nli-mean-tokens on the template (preprocess_*.py)
  * LogRobust : FastText 300-d Common Crawl word vectors, TF-IDF weighted average (paper, Eq. 1)
  * 'mock'    : deterministic hashed bag of words, only for CPU tests
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from pathlib import Path
from typing import List

import numpy as np

STOP = set("a an the of to in on at for from by with and or is are was were be been it this that as".split())


def _key(messages, name):
    return hashlib.sha256(("\n".join(messages) + "|" + name).encode()).hexdigest()[:16]


def mock(messages: List[str], dim: int) -> np.ndarray:
    out = np.zeros((len(messages), dim), np.float32)
    for i, t in enumerate(messages):
        for tok in str(t).lower().split():
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            out[i, h % dim] += 1.0 if (h >> 8) % 2 else -1.0
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-6)


def _cached(messages, name, cache_dir: Path, fn):
    cache_dir.mkdir(parents=True, exist_ok=True)
    p = cache_dir / f"bl_{name.replace('/', '_')}_{_key(messages, name)}.npy"
    if p.exists():
        a = np.load(p)
        if a.shape[0] == len(messages):
            return a
    a = fn().astype(np.float32)
    np.save(p, a)
    return a


def bert_mean(messages, name, batch_size, cache_dir, device, mock_dim=None):
    if mock_dim:
        return mock(messages, mock_dim)

    def run():
        import torch
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModel.from_pretrained(name).to(device).eval()
        out = []
        order = np.argsort([len(m) for m in messages])  # length-sorted batches (faster, same result)
        with torch.no_grad():
            for s in range(0, len(messages), batch_size):
                idx = order[s:s + batch_size]
                enc = tok([messages[i] for i in idx], return_tensors="pt", padding=True, truncation=True,
                          max_length=512).to(device)
                h = model(**enc).last_hidden_state
                m = enc["attention_mask"].unsqueeze(-1).float()
                out.append(((h * m).sum(1) / m.sum(1)).float().cpu().numpy())  # = reduce_mean on the unpadded input
        arr = np.zeros((len(messages), out[0].shape[1]), np.float32)
        arr[order] = np.concatenate(out)
        return arr
    return _cached(messages, name, cache_dir, run)


def sentence(messages, name, batch_size, cache_dir, device, mock_dim=None):
    if mock_dim:
        return mock(messages, mock_dim)

    def run():
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer(name, device=device)
        return m.encode(messages, batch_size=batch_size, convert_to_numpy=True, show_progress_bar=True)
    return _cached(messages, name, cache_dir, run)


def logrobust_words(msg: str) -> List[str]:
    """LogRobust preprocessing: drop non-character tokens and delimiters, split camel case, drop stop words."""
    s = re.sub(r"<\*>|<V>", " ", msg)
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s)
    words = re.findall(r"[A-Za-z]+", s)
    return [w.lower() for w in words if w.lower() not in STOP]


def fasttext_tfidf(messages, seen_in_train, vec_path: Path, cache_dir, mock_dim=None):
    """V = (1/N) sum_i tf_i * idf_i * v_i  (LogRobust Eq. 1). IDF fitted on TRAIN log events only."""
    words = [logrobust_words(m) for m in messages]
    train_docs = [w for w, s in zip(words, seen_in_train) if s]
    n_docs = max(len(train_docs), 1)
    df = Counter(w for d in train_docs for w in set(d))
    vocab = sorted({w for d in words for w in d})
    if mock_dim:
        vecs = dict(zip(vocab, mock(vocab, mock_dim)))
        dim = mock_dim
    else:
        def load():
            need, found = set(vocab), {}
            with open(vec_path, encoding="utf-8", errors="ignore") as f:
                first = f.readline().split()
                dim_ = int(first[1]) if len(first) == 2 else len(first) - 1
                for line in f:
                    w, rest = line.split(" ", 1)
                    if w in need:
                        found[w] = np.asarray(rest.split(), np.float32)
                    elif w.lower() in need and w.lower() not in found:
                        found[w.lower()] = np.asarray(rest.split(), np.float32)
            M = np.zeros((len(vocab), dim_), np.float32)
            for i, w in enumerate(vocab):
                if w in found:
                    M[i] = found[w]
            print(f"[LogRobust] FastText vectors found for {len(found)}/{len(vocab)} words")
            return M
        if not Path(vec_path).exists():
            raise SystemExit(f"LogRobust needs FastText vectors at {vec_path} (run Drift_Baselines/download_assets.sh)")
        M = _cached(vocab, f"fasttext_{Path(vec_path).name}", cache_dir, load)
        vecs = dict(zip(vocab, M))
        dim = M.shape[1]
    out = np.zeros((len(messages), dim), np.float32)
    for i, ws in enumerate(words):
        if not ws:
            continue
        tf = Counter(ws)
        n = len(ws)
        acc = np.zeros(dim, np.float32)
        for w, c in tf.items():
            idf = math.log(n_docs / max(df.get(w, 0), 1))
            acc += (c / n) * idf * vecs[w]
        out[i] = acc / n
    # One global scale factor (fitted on TRAIN messages) so the mean TRAIN vector norm is 1. Eq. 1 gives
    # norms of ~0.1, which stalls SGD at the paper's lr 0.01 (checked on synthetic data). A single scalar
    # keeps every direction and relative length, so the representation itself is unchanged.
    tr = np.linalg.norm(out[np.asarray(seen_in_train, bool)], axis=1)
    scale = float(tr[tr > 0].mean()) if (tr > 0).any() else 1.0
    return out / scale
