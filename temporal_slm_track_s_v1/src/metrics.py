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


def conservative_threshold(y: np.ndarray, score: np.ndarray, fallback: float, tol: float = 0.01) -> tuple[float, float]:
    """Best-F1 on VALIDATION with ties broken towards fewer alarms.

    Takes the HIGHEST threshold whose validation F1 is within `tol` of the best validation F1.
    Rationale (fixed before use on unseen datasets): in chronological splits the scores of normal
    windows drift upwards over time, so among thresholds that validation cannot tell apart,
    the one with the most margin above the normal scores is the safest.
    """
    if y.sum() == 0 or y.sum() == len(y):
        return fallback, float("nan")
    p, r, t = precision_recall_curve(y, score)
    f = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    best = float(np.nanmax(f))
    return float(t[f >= best - tol].max()), best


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
            "precision_0": pn, "recall_0": rn, "f1_0": f1n,
            "fpr": fp / (fp + tn) if fp + tn else 0.0,
            "auroc": float(roc_auc_score(y, score)) if both else float("nan"),
            "auprc": float(average_precision_score(y, score)) if both else float("nan"),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "prevalence": float(y.mean()) if len(y) else 0.0,
            "threshold": thr}


def report_text(y: np.ndarray, score: np.ndarray, thr: float, title: str) -> str:
    """sklearn-style per-class report (0 = normal, 1 = anomaly) + confusion matrix."""
    from sklearn.metrics import classification_report, confusion_matrix
    pred = (score >= thr).astype(int)
    rep = classification_report(y, pred, labels=[0, 1], target_names=["0 (normal)", "1 (anomaly)"],
                                digits=4, zero_division=0)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    return (f"{title}\nthreshold={thr:.6g}\n{rep}\nconfusion matrix (rows = true, cols = predicted)\n"
            f"              pred 0    pred 1\ntrue 0  {cm[0, 0]:>10,} {cm[0, 1]:>9,}\n"
            f"true 1  {cm[1, 0]:>10,} {cm[1, 1]:>9,}\n")
