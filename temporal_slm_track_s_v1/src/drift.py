"""Label-free drift detection + adaptation for experiments B and C.

Detector (causal, no labels; signal variant chosen on VALIDATION B/C scenarios):
  * Windows are replayed in completion order. For each window, novelty = share of its events
    whose message was never seen before (TRAIN, then VALIDATION, then earlier test windows).
  * Jump statistic = mean novelty of the last `recent` windows minus the mean of the
    `reference` windows before them.
  * DRIFT alarm when the statistic exceeds theta for `persistence` consecutive windows.
    theta = highest statistic on the clean validation stream + margin (validation gives zero
    alarms by construction; no test data or labels are used).

Adaptation (after the first alarm only, causal):
  * a message not seen in TRAIN is mapped to its closest TRAIN message (MiniLM cosine) when the
    similarity is >= map_tau, so a reformatted message is read as the message it came from.
  * map_tau (or "no adaptation") is chosen on VALIDATION B/C scenarios built with the same V2
    generator from the validation stream.
"""
from __future__ import annotations

import numpy as np


def novelty_signal(code_lists, known: np.ndarray, near_sim: np.ndarray = None, s_min=None,
                   update: bool = True) -> np.ndarray:
    """known: bool per message, UPDATED in place as the stream is replayed.

    s_min=None : share of events whose message was never seen before.
    update=False ("fixed" mode): the known set is NOT extended while replaying, so the signal is the
                 persistent share of messages outside the reference vocabulary (a level shift that
                 stays after a format change), instead of a one-off burst of first occurrences.
    s_min=x    : share of events whose message was never seen before AND is a close variant
                 (cosine >= x) of a TRAIN message, i.e. a known event written in a new format.
                 Genuinely new content (no close train message) does not count, so the natural
                 arrival of new message types (e.g. BGL) does not drown the format-drift signal.
    """
    out = np.zeros(len(code_lists), np.float64)
    close = None if s_min is None else (near_sim >= s_min)
    for i, c in enumerate(code_lists):
        if len(c):
            new = ~known[c]
            if close is not None:
                new &= close[c]
            out[i] = float(new.mean())
            if update:
                known[c] = True
    return out


def jump_stat(sig: np.ndarray, recent: int, reference: int) -> np.ndarray:
    cs = np.r_[0.0, np.cumsum(sig)]
    t = np.arange(len(sig))
    lo = np.maximum(t + 1 - recent, 0)
    rec = (cs[t + 1] - cs[lo]) / np.maximum(t + 1 - lo, 1)
    ref_lo = np.maximum(lo - reference, 0)
    has_ref = lo > ref_lo
    ref = np.where(has_ref, (cs[lo] - cs[ref_lo]) / np.maximum(lo - ref_lo, 1), rec)
    return rec - ref


def alarms(stat: np.ndarray, theta: float, persistence: int) -> np.ndarray:
    out = np.zeros(len(stat), bool)
    run = 0
    for i, v in enumerate(stat):
        run = run + 1 if v > theta else 0
        out[i] = run >= persistence
    return out


def calibrate_theta(val_codes, seen_train: np.ndarray, cfg: dict, near_sim=None, s_min=None,
                    mode: str = "causal") -> tuple[float, np.ndarray]:
    known = seen_train.copy()
    sig = novelty_signal(val_codes, known, near_sim, s_min, update=(mode == "causal"))
    st = jump_stat(sig, cfg["recent"], cfg["reference"])
    warm = cfg["recent"] + cfg["reference"]
    body = st[warm:] if len(st) > warm + 10 else st
    theta = float(np.quantile(body, cfg.get("quantile", 1.0))) + float(cfg.get("margin", 0.02))
    return theta, known  # `known` = state after the validation stream


def stream_alarms(prefix_codes, codes, start_known: np.ndarray, theta: float, cfg: dict,
                  near_sim=None, s_min=None, mode: str = "causal") -> np.ndarray:
    """Alarms for `codes`, with `prefix_codes` (e.g. the validation stream) replayed first as context.
    mode "fixed": the context stream extends the reference vocabulary, the scored stream does not."""
    known = start_known.copy()
    s1 = novelty_signal(prefix_codes, known, near_sim, s_min, update=True) if prefix_codes else np.zeros(0)
    s2 = novelty_signal(codes, known, near_sim, s_min, update=(mode == "causal"))
    st = jump_stat(np.r_[s1, s2], cfg["recent"], cfg["reference"])
    return alarms(st, theta, cfg["persistence"])[len(s1):]


def remap_tensor(t: dict, alarm: np.ndarray, nn_idx: np.ndarray, nn_sim: np.ndarray,
                 seen_train: np.ndarray, map_tau) -> dict:
    """Copy of a padded tensor dict where, from the first alarm on, unseen messages with a close
    TRAIN neighbour are replaced by that neighbour (codes are message index + 1; 0 = padding)."""
    if map_tau is None or not alarm.any():
        return t
    first = int(np.argmax(alarm))
    remap = np.arange(len(nn_idx))
    ok = (~seen_train) & (nn_sim >= map_tau)
    remap[ok] = nn_idx[ok]
    codes = t["codes"].copy()
    sub = codes[first:]
    m = sub > 0
    sub[m] = remap[sub[m] - 1] + 1
    codes[first:] = sub
    out = dict(t)
    out["codes"] = codes
    if "nsim" in t:
        ns = t["nsim"].copy()
        ns[first:] = np.where(sub > 0, nn_sim[np.maximum(sub - 1, 0)], 1.0)
        out["nsim"] = ns
    return out


def drift_metrics(alarm: np.ndarray, positions: np.ndarray, start, end) -> dict:
    """V2-style: detected inside [start, end], delay from start, pre-change alarms per 1,000 windows."""
    order = np.argsort(positions, kind="mergesort")
    a, p = alarm[order], positions[order]
    if start is None or (isinstance(start, float) and np.isnan(start)):
        return {"drift_detected": None, "detection_delay": None,
                "false_drift_alarms_per_1000": float(a.mean() * 1000) if len(a) else 0.0,
                "first_alarm_position": int(p[a][0]) if a.any() else None}
    start, end = int(start), int(end)
    inside = a & (p >= start) & (p <= end)
    after = a & (p >= start)
    pre = p < start
    return {"drift_detected": bool(inside.any()),
            "detection_delay": int(p[after][0] - start) if inside.any() else None,
            "false_drift_alarms_per_1000": float(a[pre].mean() * 1000) if pre.any() else 0.0,
            "first_alarm_position": int(p[a][0]) if a.any() else None}
