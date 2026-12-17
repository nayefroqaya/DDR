"""Ablation: drift signal = known events in a new form (ours) vs general novelty.

ours    : u_t = share of events whose message was never seen before AND has a close TRAIN
          message (cosine >= s_min). Variant (causal/fixed) and s_min chosen on validation B/C,
          exactly as in run.py (drift_block).
novelty : u_t = share of events whose message was never seen before, whatever its similarity
          (s_min removed). Same detector rule, windows, persistence, theta rule and the same
          validation choice between causal/fixed.

The drift detector is label-free and does not read the anomaly model, so no training is needed.
Place this file in src/ and run:
  python src/drift_signal_ablation.py --config config/track_s.yaml --dataset BGL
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
    p.add_argument("--output-root", default="results_ablation_novelty")
    p.add_argument("--original-root", default="results_track_s_abc")
    p.add_argument("--dataset-root", default=None)
    p.add_argument("--device", default="cpu", help="only used if the embedding cache is missing")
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

    log(f"=== {ds} | {folder} | drift-signal ablation")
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
    variants = {"ours": [(md, sm) for md in ("causal", "fixed") for sm in [None] + s_list],
                "novelty": [(md, None) for md in ("causal", "fixed")]}
    rows = []
    for name, opts in variants.items():
        ev = {}
        for md, sm in opts:
            th, _ = DR.calibrate_theta(val_codes, seen, dcfg, nn_sim, sm, md)
            det, delays = 0, []
            for k in vkeys:
                dm = metrics(k, DR.stream_alarms(None, seqs[k].codes, seen, th, dcfg, nn_sim, sm, md))
                det += int(bool(dm["drift_detected"]))
                delays.append(dm["detection_delay"] if dm["detection_delay"] is not None else 10 ** 9)
            ev[(md, sm)] = (det, -float(np.mean(delays)) if delays else 0.0, th)
        md, sm = max(opts, key=lambda o: (ev[o][0], ev[o][1], -opts.index(o)))
        theta = ev[(md, sm)][2]
        log(f"[{name}] validation B/C (detected, -delay, theta): "
            f"{ {f'{a}:{b}': (v[0], round(v[1], 1), round(v[2], 4)) for (a, b), v in ev.items()} } -> {md}:{sm}")
        for k, e in (("test", "A"), ("test_B", "B"), ("test_C", "C")):
            al = DR.stream_alarms(val_codes, seqs[k].codes, seen, theta, dcfg, nn_sim, sm, md)
            dm = metrics(k, al)
            rows.append({"dataset": ds, "experiment": e, "signal": name, "signal_mode": md, "signal_s_min": sm,
                         "theta": theta, "alarms": int(al.sum()), **dm})
            log(f"  [{name}] {e}: {dm}")
    res = pd.DataFrame(rows)
    res.to_csv(out / "drift_signal_ablation.csv", index=False)

    tab = res.pivot_table(index="experiment", columns="signal",
                          values=["drift_detected", "detection_delay", "false_drift_alarms_per_1000", "alarms"],
                          aggfunc="first", dropna=False)
    tab = tab.reindex(columns=["ours", "novelty"], level=1)
    orig = root / args.original_root / ds / "drift_results_summary.csv"
    if orig.exists():
        o = pd.read_csv(orig)
        o = o[o["method"] == "ours"].set_index("experiment")
        log(f"\nSAVED MAIN RUN ({orig}):\n" + o[["detected_rate", "delay_mean", "false_alarms_per_1000_mean"]].round(3).to_string())
    else:
        log(f"(no saved main-run summary at {orig})")
    pd.set_option("display.width", 200)
    ch = res.drop_duplicates("signal").set_index("signal")[["signal_mode", "signal_s_min", "theta"]]
    log("\nCHOSEN ON VALIDATION (if ours shows s_min=None, ours and novelty are the same signal here):\n"
        + ch.to_string())
    log(f"\nSUMMARY TABLE | {ds} | ours = known events in a new form, novelty = any unseen message\n"
        + tab.round(3).to_string())
    log(f"DONE {ds}: written {out / 'drift_signal_ablation.csv'}")


if __name__ == "__main__":
    main()
