"""Threshold selection on validation and test metrics (anomaly = positive class)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve


def best_f1_threshold(y: np.ndarray, score: np.ndarray, fallback: float) -> tuple[float, float]:
    """Threshold that maximises anomaly-class F1 on VALIDATION. Returns (threshold, val_f1)."""
    if y.sum() == 0 or y.sum() == len(y):
        return fallback, float("nan")
    p, r, t = precision_recall_curve(y, score)
    f = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    i = int(np.nanargmax(f))
    return float(t[i]), float(f[i])


def prior_f1_threshold(y: np.ndarray, score: np.ndarray, prior: float, fallback: float) -> tuple[float, float]:
    """Prevalence-robust threshold from VALIDATION.

    Uses only validation TPR(t) and FPR(t) (which do not depend on the anomaly rate) and
    maximises the F1 expected at prevalence `prior` (the TRAIN anomaly rate, known before test):
        F1(t) = 2*pi*TPR / (pi*TPR + (1-pi)*FPR + pi)
    Plain val-F1 tuning puts the threshold too low when validation is more anomaly-dense than
    test, which gives high recall but many false alarms.
    """
    if y.sum() == 0 or y.sum() == len(y) or not (0 < prior < 1):
        return fallback, float("nan")
    fpr, tpr, thr = roc_curve(y, score)
    fpr, tpr, thr = fpr[1:], tpr[1:], thr[1:]  # drop the +inf point
    f = 2 * prior * tpr / np.clip(prior * tpr + (1 - prior) * fpr + prior, 1e-12, None)
    i = int(np.nanargmax(f))  # roc thresholds are decreasing: first max = highest threshold
    return float(thr[i]), float(f[i])


def binary_metrics(y: np.ndarray, score: np.ndarray, thr: float) -> dict:
    pred = (score >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    pn = tn / (tn + fn) if tn + fn else 0.0
    rn = tn / (tn + fp) if tn + fp else 0.0
    f1n = 2 * pn * rn / (pn + rn) if pn + rn else 0.0
    both = 0 < y.sum() < len(y)
    return {"precision": p, "recall": r, "f1": f1, "macro_f1": (f1 + f1n) / 2,
            "fpr": fp / (fp + tn) if fp + tn else 0.0,
            "auroc": float(roc_auc_score(y, score)) if both else float("nan"),
            "auprc": float(average_precision_score(y, score)) if both else float("nan"),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "prevalence": float(y.mean()) if len(y) else 0.0,
            "threshold": thr}
