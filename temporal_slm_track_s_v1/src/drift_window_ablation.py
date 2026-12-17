"""Ablation: sensitivity of the drift detector to its window settings.

One setting is varied at a time around the default (recent=5, reference=50, persistence=2):
  recent      in {3, 5, 10, 20}
  reference   in {25, 50, 100}
  persistence in {1, 2, 3}
For every setting the detector is run exactly as in run.py (drift_block): theta is recalibrated
on the clean validation stream, and the signal variant (causal/fixed x plain novelty / s_min in
signal_s_min) is chosen on validation B/C with the same rule (most detections, then shortest
delay, then list order). Test A/B/C are then scored with validation replayed first as context.

The drift detector is label-free and does not read the anomaly model, so no training is needed
and the result is the same for every seed. Data, scenarios (seed 42), message table and
embeddings are built exactly as in run.py; the MiniLM embedding cache of the main run is reused.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
import drift as DR  # noqa: E402
import features as F  # noqa: E402
from controlled_scenarios import build_event_scenarios  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def scen(df, cols, cfg, cd):
    eo = cols.get("event_order", "EventOrder")
    base = df.sort_values([eo], kind="mergesort").reset_index(drop=True)
    base[cols["label"]] = D.binary_labels(base[cols["label"]], cfg["labels"]["normal_values"]).astype(int)
    return build_event_scenarios(
        base, cols["id"], cols["template"], cols["timestamp"], cols["label"], seed=int(cd.get("seed", 42)),
        sudden_drift_label_window=int(cd["sudden_drift_label_window"]), gradual_low=float(cd["gradual_low"]),
        gradual_high=float(cd["gradual_high"]), min_normal_sequences=int(cd["min_normal_sequences"]),
        prefix=cd["template_prefix"])


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--output-root", default="results_ablation_window")
    p.add_argument("--original-root", default="results_track_s_abc")
    p.add_argument("--dataset-root", default=None)
    p.add_argument("--device", default="cpu", help="only used if the embedding cache is missing")
    p.add_argument("--recent", type=int, nargs="+", default=[3, 5, 10, 20])
    p.add_argument("--reference", type=int, nargs="+", default=[25, 50, 100])
    p.add_argument("--persistence", type=int, nargs="+", default=[1, 2, 3])
    args = p.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    root = Path(args.config).resolve().parent.parent
    ds = args.dataset
    entry = cfg["datasets"]["entries"][ds]
    folder = Path(args.dataset_root or (root / cfg["datasets"]["root"])) / entry["folder"]
    out = root / args.output_root / ds
    out.mkdir(parents=True, exist_ok=True)
    cols, files, cd = cfg["columns"], cfg["datasets"]["files"], cfg["controlled_drift"]
    source = cfg["message"]["source"]
    dcfg = cfg.get("drift_detection", {"recent": 5, "reference": 50, "persistence": 2, "quantile": 1.0,
                                       "margin": 0.02})

    # ---- same data / scenario / message-table construction as run.py (frame order matters for the cache)
    log(f"=== {ds} | {folder} | drift window-size ablation")
    frames = {k: D.load_split(folder / files[k]) for k in D.SPLITS}
    sfr, sman, smeta = scen(frames["test"], cols, cfg, cd)
    manifests = {}
    for e in ("B", "C"):
        frames[f"test_{e}"] = sfr[e]
        manifests[f"test_{e}"] = sman[e]
    vsfr, vman, _ = scen(frames["val"], cols, cfg, cd)
    for e in ("B", "C"):
        frames[f"val_{e}"] = vsfr[e]
        manifests[f"val_{e}"] = vman[e]
    del sfr, vsfr
    seqs, vocab = D.build_sequences(frames, cols, cfg["labels"]["normal_values"], source)
    del frames
    enc = cfg["encoder"]
    emb = F.encode_messages(vocab.messages, enc["name"], enc["batch_size"], root / enc["cache_dir"], args.device)
    _, nn_sim = F.nearest_train_index(emb, vocab.seen_in_train)
    seen = vocab.seen_in_train
    val_codes = seqs["val"].codes
    vkeys = [k for k in ("val_B", "val_C") if k in seqs]

    def positions(k):
        pm = dict(zip(manifests[k]["Node_block_id"].astype(str), manifests[k]["scenario_position"]))
        return np.array([pm.get(i, -1) for i in seqs[k].ids])

    def metrics(k, al):
        if k in manifests:
            m0 = manifests[k]
            return DR.drift_metrics(al, positions(k), m0["drift_start_position"].iloc[0], m0["drift_end_position"].iloc[0])
        return DR.drift_metrics(al, np.arange(len(al)), None, None)

    s_list = sorted(dcfg.get("signal_s_min", [0.9, 0.8, 0.7, 0.6]), reverse=True)
    sig_opts = [(md, sm) for md in ("causal", "fixed") for sm in [None] + s_list]   # as in run.py
    d0 = {k: int(dcfg.get(k, v)) for k, v in (("recent", 5), ("reference", 50), ("persistence", 2))}
    grid = {"recent": args.recent, "reference": args.reference, "persistence": args.persistence}
    settings = [("default", dict(d0))]
    for par, vals in grid.items():
        for v in vals:
            if v != d0[par]:
                settings.append((f"{par}={v}", {**d0, par: v}))

    rows = []
    for name, st in settings:
        c = {**dcfg, **st}
        ev = {}
        for md, sm in sig_opts:  # validation choice, identical rule to run.py drift_block
            th, _ = DR.calibrate_theta(val_codes, seen, c, nn_sim, sm, md)
            det, delays = 0, []
            for k in vkeys:
                dm = metrics(k, DR.stream_alarms(None, seqs[k].codes, seen, th, c, nn_sim, sm, md))
                det += int(bool(dm["drift_detected"]))
                delays.append(dm["detection_delay"] if dm["detection_delay"] is not None else 10 ** 9)
            ev[(md, sm)] = (det, -float(np.mean(delays)) if delays else 0.0, th)
        md, sm = max(sig_opts, key=lambda o: (ev[o][0], ev[o][1], -sig_opts.index(o)))
        theta = ev[(md, sm)][2]
        log(f"[{name}] {st} -> signal {md}:{sm}, theta={theta:.4f}")
        for k, e in (("test", "A"), ("test_B", "B"), ("test_C", "C")):
            al = DR.stream_alarms(val_codes, seqs[k].codes, seen, theta, c, nn_sim, sm, md)
            dm = metrics(k, al)
            rows.append({"dataset": ds, "setting": name, **st, "experiment": e, "signal_mode": md,
                         "signal_s_min": sm, "theta": theta, "alarms": int(al.sum()), **dm})
            log(f"  [{name}] {e}: {dm}")
    res = pd.DataFrame(rows)
    res.to_csv(out / "drift_window_ablation.csv", index=False)

    pd.set_option("display.width", 220)
    r = res.copy()
    r["det"] = r["drift_detected"].map({True: "yes", False: "no"}).fillna("-")
    r["delay"] = r["detection_delay"].map(lambda v: "-" if pd.isna(v) else str(int(v)))
    r["fa"] = r["false_drift_alarms_per_1000"].round(2)
    tab = r.pivot_table(index=["setting"], columns="experiment", values=["det", "delay", "fa"],
                        aggfunc="first", sort=False)
    tab = tab.reindex(columns=pd.MultiIndex.from_product([["det", "delay", "fa"], ["A", "B", "C"]])).dropna(axis=1, how="all")
    sig = r.drop_duplicates("setting").set_index("setting")
    tab[("signal", "")] = [f"{a}:{'none' if pd.isna(b) else b}" for a, b in zip(sig["signal_mode"], sig["signal_s_min"])]
    tab[("theta", "")] = sig["theta"].round(4)
    tab = tab.reindex([n for n, _ in settings])
    orig = root / args.original_root / ds / "drift_results_summary.csv"
    if orig.exists():
        o = pd.read_csv(orig)
        o = o[o["method"] == "ours"].set_index("experiment")
        log(f"\nSAVED MAIN RUN ({orig}):\n" + o[[c_ for c_ in ("detected_rate", "delay_mean", "false_alarms_per_1000_mean")
                                                  if c_ in o.columns]].round(3).to_string())
    log(f"\nSUMMARY TABLE | {ds} | det = drift detected, delay = windows after drift start, "
        f"fa = false drift alarms per 1k windows before drift (A: whole test)\n" + tab.to_string())
    log(f"DONE {ds}: written {out / 'drift_window_ablation.csv'}")


if __name__ == "__main__":
    main()
