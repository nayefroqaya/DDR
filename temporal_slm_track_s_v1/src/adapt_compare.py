"""Side-by-side: our method WITHOUT drift adaptation (`ours`, evidence filter tau 0.8 still on)
vs WITH drift adaptation (`ours__driftadapt`) on experiments A/B/C, from existing results.
No training; reads <root>/<dataset>/results_per_seed.csv.

    python src/adapt_compare.py --root results_track_s_abc
"""
import argparse
from pathlib import Path

import pandas as pd

DATASETS = ["TH_1G", "SP_150MB_ratio", "HDFS", "BGL"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results_track_s_abc")
    ap.add_argument("--rule", default="val_f1_conservative")
    ap.add_argument("--out", default=None, help="optional CSV path for the table")
    a = ap.parse_args()
    rows = []
    for ds in DATASETS:
        f = Path(a.root) / ds / "results_per_seed.csv"
        if not f.exists():
            print(f"[skip] {f} not found")
            continue
        r = pd.read_csv(f)
        r = r[(r.threshold_rule == a.rule) & r.method.isin(["ours", "ours__driftadapt"])]
        for (e, m), g in r.groupby(["experiment", "method"]):
            rows.append({"dataset": ds, "experiment": e,
                         "adaptation": "with" if m.endswith("driftadapt") else "without",
                         "n_seeds": len(g),
                         "precision": g.precision.mean(), "recall": g.recall.mean(),
                         "f1": g.f1.mean(), "f1_std": g.f1.std(ddof=0),
                         "auprc": g.auprc.mean(),
                         "post_change_far": pd.to_numeric(g.post_change_far, errors="coerce").mean()})
    t = pd.DataFrame(rows)
    if t.empty:
        print("no rows found")
        return
    pd.set_option("display.width", 200)
    for ds, g in t.groupby("dataset", sort=False):
        print(f"\n=== {ds}  (threshold rule: {a.rule}, mean over seeds)")
        print(g.drop(columns="dataset").sort_values(["experiment", "adaptation"], ascending=[True, False])
              .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        w = g.pivot(index="experiment", columns="adaptation", values="f1")
        if {"with", "without"} <= set(w.columns):
            w["gain"] = w["with"] - w["without"]
            print("F1 without -> with adaptation:")
            print(w[["without", "with", "gain"]].to_string(float_format=lambda x: f"{x:.3f}"))
    if a.out:
        t.to_csv(a.out, index=False)
        print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
