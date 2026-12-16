"""Label-free drift-detector baselines: ADWIN (Bifet & Gavalda, SDM 2007), Page-Hinkley (Page, 1954) and
KSWIN (Raab, Heusinger & Schleif, Neurocomputing 2020).

They read the SAME per-window novelty signal as our detector (src/drift.py: share of a window's events
whose message was never seen before; same signal variants), replayed in the same completion order with
the validation stream first as context. Each detector's sensitivity is calibrated on the CLEAN
validation stream (most sensitive setting with zero validation alarms, like our theta), and the signal
variant is chosen on the validation B/C scenarios with the same rule as ours. No labels, no test data.
"""
from __future__ import annotations

import collections
import itertools
import math
import random

import numpy as np

import common as C
import drift as DR  # ../src/drift.py (unchanged)


class ADWIN:
    """Exact ADWIN on a bounded window: drop the older sub-window while some split has
    |mu0 - mu1| >= eps_cut, eps_cut = sqrt(2/m * var * ln(2/d')) + 2/(3m) * ln(2/d'), d' = delta / n."""

    def __init__(self, delta=0.002, max_window=5000, min_sub_window=5):
        self.delta, self.maxw, self.minw = delta, max_window, min_sub_window
        self.w = []

    def update(self, x: float) -> bool:
        self.w.append(float(x))
        if len(self.w) > self.maxw:
            self.w.pop(0)
        change = False
        while len(self.w) >= 2 * self.minw:
            a = np.asarray(self.w)
            n = len(a)
            cs = np.cumsum(a)
            i = np.arange(self.minw, n - self.minw + 1)
            mu0 = cs[i - 1] / i
            mu1 = (cs[-1] - cs[i - 1]) / (n - i)
            m = 1.0 / (1.0 / i + 1.0 / (n - i))
            var = float(a.var())
            ln = math.log(2.0 * n / self.delta)
            eps = np.sqrt(2.0 / m * var * ln) + 2.0 / (3.0 * m) * ln
            cut = np.flatnonzero(np.abs(mu0 - mu1) >= eps)
            if not len(cut):
                break
            change = True
            del self.w[: int(i[cut[-1]])]  # keep only the part after the change
        return change


class PageHinkley:
    """Two-sided Page-Hinkley test (as in river): alarm when the cumulative deviation from the running
    mean exceeds lambda; the test restarts after an alarm."""

    def __init__(self, lam, delta=0.005, alpha=0.9999, min_instances=30):
        self.lam, self.delta, self.alpha, self.mi = lam, delta, alpha, min_instances
        self.reset()

    def reset(self):
        self.n, self.mean, self.up, self.min_up, self.down, self.max_down = 0, 0.0, 0.0, 0.0, 0.0, 0.0

    def stat(self, x: float) -> float:
        self.n += 1
        self.mean += (x - self.mean) / self.n
        self.up = self.alpha * self.up + (x - self.mean - self.delta)
        self.down = self.alpha * self.down + (x - self.mean + self.delta)
        self.min_up, self.max_down = min(self.min_up, self.up), max(self.max_down, self.down)
        return max(self.up - self.min_up, self.max_down - self.down) if self.n >= self.mi else 0.0

    def update(self, x: float) -> bool:
        if self.stat(x) > self.lam:
            self.reset()
            return True
        return False


def ks_2samp_equal(a, b):
    """Two-sided two-sample Kolmogorov-Smirnov test for len(a) == len(b), exact p-value.
    Same result as scipy.stats.ks_2samp(a, b, method="auto"/"exact") for equal sizes (ties included):
    D on the pooled values, h = round(D * n), p = P(sup |F_n - G_n| >= h / n) (Hodges 1957 recursion,
    scipy's _compute_prob_outside_square)."""
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    n = len(a)
    allv = np.concatenate([a, b])
    d = float(np.max(np.abs(np.searchsorted(a, allv, "right") - np.searchsorted(b, allv, "right")))) / n
    h = int(round(d * n))
    if h == 0:
        return d, 1.0
    P, k = 0.0, n // h
    while k >= 0:
        p1 = 1.0
        for j in range(h):
            p1 = (n - k * h - j) * p1 / (n + k * h + j + 1)
        P = p1 * (1.0 - P)
        k -= 1
    return h / n, float(min(max(2.0 * P, 0.0), 1.0))


class KSWIN:
    """KSWIN exactly as river.drift.KSWIN (defaults alpha 0.005, window_size 100, stat_size 30), self-contained
    (no river dependency). Sliding window of the last n values; the last r are compared with r values drawn
    uniformly (random.Random(seed).sample) from the first n - r by a two-sample KS test; drift if
    p <= alpha and D > 0.1. As in river, the detector is fully reset (empty window, RNG re-seeded) at the
    update after an alarm."""

    def __init__(self, alpha=0.005, window_size=100, stat_size=30, seed=None):
        if not 0 <= alpha <= 1 or window_size < stat_size:
            raise ValueError("bad KSWIN parameters")
        self.alpha, self.n_win, self.r, self.seed = alpha, window_size, stat_size, seed
        self.drift = False
        self._reset()

    def _reset(self):
        self.window = collections.deque(maxlen=self.n_win)
        self.rng = random.Random(self.seed)
        self.p_value = 0.0

    def update(self, x: float) -> bool:
        if self.drift:
            self._reset()
        self.window.append(float(x))
        self.drift = False
        if len(self.window) >= self.n_win:
            old = [self.window[i] for i in self.rng.sample(range(self.n_win - self.r), self.r)]
            recent = list(itertools.islice(self.window, self.n_win - self.r, self.n_win))
            st, self.p_value = ks_2samp_equal(old, recent)
            if self.p_value <= self.alpha and st > 0.1:
                self.drift = True
                self.window = collections.deque(recent, maxlen=self.n_win)
        return self.drift


def _signal(prefix_codes, codes, seen_train, near_sim, s_min, mode):
    known = seen_train.copy()
    s1 = DR.novelty_signal(prefix_codes, known, near_sim, s_min, update=True) if prefix_codes else np.zeros(0)
    s2 = DR.novelty_signal(codes, known, near_sim, s_min, update=(mode == "causal"))
    return s1, s2


def _run(det_factory, s1, s2):
    det = det_factory()
    out = np.zeros(len(s2), bool)
    for x in s1:
        det.update(x)
    for i, x in enumerate(s2):
        out[i] = det.update(x)
    return out


def calibrate(name, bcfg, val_sig):
    """Most sensitive setting with zero alarms on the clean validation stream."""
    if name == "adwin":
        c = bcfg["adwin"]
        for d in sorted(c["deltas"], reverse=True):
            fac = lambda d=d: ADWIN(d, c["max_window"], c["min_sub_window"])  # noqa: E731
            if not _run(fac, np.zeros(0), val_sig).any():
                return d, fac
        d = min(c["deltas"])
        return d, (lambda: ADWIN(d, c["max_window"], c["min_sub_window"]))
    if name == "kswin":
        c = bcfg["kswin"]
        mk = lambda a: (lambda: KSWIN(a, c["window_size"], c["stat_size"], c["seed"]))  # noqa: E731
        for a in sorted(c["alphas"], reverse=True):
            if not _run(mk(a), np.zeros(0), val_sig).any():
                return a, mk(a)
        a = min(c["alphas"])
        return a, mk(a)
    if name != "page_hinkley":
        raise ValueError(f"unknown drift detector {name}")
    c = bcfg["page_hinkley"]
    ph = PageHinkley(float("inf"), c["delta"], c["alpha"], c["min_instances"])
    lam = max([ph.stat(x) for x in val_sig] + [0.0]) + c["margin"]
    return lam, (lambda: PageHinkley(lam, c["delta"], c["alpha"], c["min_instances"]))


def run(prep, near_sim, bcfg, ds):
    seqs, vocab, test_keys = prep["seqs"], prep["vocab"], prep["test_keys"]
    pos = C.scenario_positions(seqs, prep["manifests"])
    vkeys = [k for k in ("val_B", "val_C") if k in seqs]
    exp_of = {"test": "A", "test_B": "B", "test_C": "C"}
    s_list = sorted(bcfg["signal_s_min"], reverse=True)
    opts = [(md, sm) for md in ("causal", "fixed") for sm in [None] + s_list]
    rows = []
    for name in bcfg.get("detectors", ["adwin", "page_hinkley", "kswin"]):
        evals = {}
        for md, sm in opts:
            _, vs = _signal(None, seqs["val"].codes, vocab.seen_in_train, near_sim, sm, md)
            par, fac = calibrate(name, bcfg, vs)
            det, delays = 0, []
            for k in vkeys:
                _, s2 = _signal(None, seqs[k].codes, vocab.seen_in_train, near_sim, sm, md)
                al = _run(fac, np.zeros(0), s2)
                p, a, b = pos[k]
                dm = DR.drift_metrics(al, p, a, b)
                det += int(bool(dm["drift_detected"]))
                delays.append(dm["detection_delay"] if dm["detection_delay"] is not None else 10 ** 9)
            evals[(md, sm)] = (det, -float(np.mean(delays)) if delays else 0.0, par, fac)
        best = max(opts, key=lambda o: (evals[o][0], evals[o][1], -opts.index(o)))
        det, _, par, fac = evals[best]
        C.log(f"  drift baseline {name}: validation B/C detections per signal "
              f"{ {f'{o[0]}:{o[1]}': evals[o][0] for o in opts} } -> {best[0]}:{best[1]} (param {par:.3g})")
        for k in test_keys:
            s1, s2 = _signal(seqs["val"].codes, seqs[k].codes, vocab.seen_in_train, near_sim, best[1], best[0])
            al = _run(fac, s1, s2)
            if k in pos:
                p, a, b = pos[k]
                dm = DR.drift_metrics(al, p, a, b)
            else:
                dm = DR.drift_metrics(al, np.arange(len(al)), None, None)
            rows.append({"dataset": ds, "experiment": exp_of[k], "detector": name, "signal_mode": best[0],
                         "signal_s_min": best[1], "param": par, "alarms": int(al.sum()), **dm})
            C.log(f"  drift baseline {name} [{exp_of[k]}]: {dm}")
    return rows
