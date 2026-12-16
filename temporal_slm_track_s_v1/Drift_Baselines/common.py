"""Shared data preparation for the baselines: the SAME loading, leakage audit, chronological splits,
windows, message vocabulary and A/B/C drift scenarios as the main runner (../src/run.py).
Nothing in ../src is modified; this file only calls it.
"""
from __future__ import annotations

import re
import string
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
import data as D  # noqa: E402
from metrics import best_f1_threshold, binary_metrics, conservative_threshold, report_text  # noqa: E402,F401


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def neurallog_clean(s: str) -> str:
    """NeuralLog's `clean` (neurallog/data_loader.py), unchanged."""
    s = re.sub(r'\]|\[|\)|\(|\=|\,|\;', ' ', s)
    s = " ".join([word.lower() if word.isupper() else word for word in s.strip().split()])
    s = re.sub('([A-Z][a-z]+)', r' \1', re.sub('([A-Z]+)', r' \1', s))
    s = " ".join([word for word in s.split() if not bool(re.search(r'\d', word))])
    trantab = str.maketrans(dict.fromkeys(list(string.punctuation)))
    content = s.translate(trantab)
    s = " ".join([word.lower().strip() for word in content.strip().split()])
    return s


def _scenarios(frames, cols, cfg, split):
    from controlled_scenarios import build_event_scenarios
    cd = cfg["controlled_drift"]
    eo = cols.get("event_order", "EventOrder")
    base = frames[split].sort_values([eo], kind="mergesort").reset_index(drop=True)
    base[cols["label"]] = D.binary_labels(base[cols["label"]], cfg["labels"]["normal_values"]).astype(int)
    return build_event_scenarios(
        base, cols["id"], cols["template"], cols["timestamp"], cols["label"], seed=int(cd.get("seed", 42)),
        sudden_drift_label_window=int(cd["sudden_drift_label_window"]), gradual_low=float(cd["gradual_low"]),
        gradual_high=float(cd["gradual_high"]), min_normal_sequences=int(cd["min_normal_sequences"]),
        prefix=cd["template_prefix"])


def _content_frames(frames, cols):
    """Frames whose message column is NeuralLog's cleaned RAW content (no parsing)."""
    c = cols.get("content", "Content")
    if not all(c in df.columns for df in frames.values()):
        alt = next((x for x in ("Content", "content", "Message", "LogMessage") if all(x in df.columns for df in frames.values())), None)
        log(f"WARNING: raw message column {c!r} missing; NeuralLog uses {alt or cols['template'] + ' (template, not raw)'}")
        c = alt or cols["template"]
    out = {}
    for k, df in frames.items():
        raw = df[c].astype(str)
        u = pd.Series(pd.unique(raw))
        out[k] = df.assign(**{cols["template"]: raw.map(dict(zip(u, u.map(neurallog_clean))))})
    return out


def prepare(ds: str, cfg: dict, data_root: Path, experiments, need_content: bool, out: Path | None = None,
            splits=None):
    """Returns dict with seqs (template_masked codes), vocab, optional content seqs/vocab, manifests, keys."""
    entry = cfg["datasets"]["entries"][ds]
    folder = data_root / entry["folder"]
    cols, files = cfg["columns"], cfg["datasets"]["files"]
    source = cfg["message"]["source"]
    splits = list(splits or D.SPLITS)
    log(f"=== {ds} | {folder} | splits {splits}")
    frames = {k: D.load_split(folder / files[k]) for k in splits}
    audit = D.leakage_audit(frames, cols, cfg["audit"]["strict_event_order"]) if splits == list(D.SPLITS) else None
    exps = [e.upper() for e in experiments]
    test_keys = ["test"] + [f"test_{e}" for e in exps if e in ("B", "C")] if "test" in frames else []
    manifests = {}
    if len(test_keys) > 1:
        sfr, sman, smeta = _scenarios(frames, cols, cfg, "test")
        for e in exps:
            if e in ("B", "C"):
                frames[f"test_{e}"] = sfr[e]
                manifests[f"test_{e}"] = sman[e]
                log(f"scenario {e}: modified events={smeta['scenarios'][e]['modified_events']:,} "
                    f"sequences={smeta['scenarios'][e]['modified_sequences']:,}")
        if out is not None:
            D.save_json(out / "scenario_generation_metadata.json", smeta)
        try:
            vsfr, vman, _ = _scenarios(frames, cols, cfg, "val")
            for e in ("B", "C"):
                frames[f"val_{e}"] = vsfr[e]
                manifests[f"val_{e}"] = vman[e]
        except ValueError as err:
            log(f"validation drift scenarios unavailable ({err})")
    seqs, vocab = D.build_sequences(frames, cols, cfg["labels"]["normal_values"], source)
    res = {"seqs": seqs, "vocab": vocab, "manifests": manifests, "test_keys": test_keys, "audit": audit,
           "describe": D.describe(seqs, vocab)}
    if need_content:
        cseqs, cvocab = D.build_sequences(_content_frames(frames, cols), cols, cfg["labels"]["normal_values"], "template")
        for k in seqs:
            assert cseqs[k].ids == seqs[k].ids, f"window order differs between message sources in {k}"
        res["cseqs"], res["cvocab"] = cseqs, cvocab
        log(f"NeuralLog cleaned raw messages: {len(cvocab.messages):,} unique")
    del frames
    return res


def scenario_positions(seqs, manifests):
    pos = {}
    for k, m in manifests.items():
        pm = dict(zip(m["Node_block_id"].astype(str), m["scenario_position"]))
        pos[k] = (np.array([pm.get(i, -1) for i in seqs[k].ids]),
                  int(m["drift_start_position"].iloc[0]), int(m["drift_end_position"].iloc[0]))
    return pos


def pad_codes(code_lists, max_len: int, keep: str = "first", left_pad: bool = False) -> np.ndarray:
    """codes + 1 (0 = padding), truncated to max_len keeping the first or last events."""
    out = np.zeros((len(code_lists), max_len), np.int64)
    for i, c in enumerate(code_lists):
        c = np.asarray(c)[:max_len] if keep == "first" else np.asarray(c)[-max_len:]
        if left_pad:
            out[i, max_len - len(c):] = c + 1
        else:
            out[i, :len(c)] = c + 1
    return out
