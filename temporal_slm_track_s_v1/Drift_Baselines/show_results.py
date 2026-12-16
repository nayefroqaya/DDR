"""Result tables: baselines next to our method, same format as FINAL_RESULTS.txt (TEST, mean over seeds).

  python Drift_Baselines/show_results.py                       # all datasets
  python Drift_Baselines/show_results.py --rule original       # baselines with their original decision rule
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
DATASETS = ["TH_1G", "SP_150MB_ratio", "HDFS", "BGL"]
ORDER = ["deeplog", "logrobust", "neurallog", "logformer", "ours", "ours__driftadapt"]
NAMES = {"deeplog": "DeepLog", "logrobust": "LogRobust", "neurallog": "NeuralLog", "logformer": "LogFormer",
         "ours": "Ours (no adapt.)", "ours__driftadapt": "Ours"}


# Old rule names (results written before the rename, and our method's CSVs) -> names used in the tables.
# The threshold is picked on the VALIDATION split; every metric printed is on TEST.
RULE_NAMES = {"val_f1_conservative": "conservative_thr", "val_f1": "max_f1_thr"}


def rename_rules(df):
    if "threshold_rule" in df:
        df["threshold_rule"] = df["threshold_rule"].replace(RULE_NAMES)
    return df.rename(columns={"val_f1": "f1_on_validation_split"})


def fmt(v, nd=3):
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"


def show_anomaly(r, ds, a, allrows):
    g = r.groupby(["method", "experiment"]).agg(
        n=("seed", "size"), P=("precision", "mean"), R=("recall", "mean"), F1=("f1", "mean"),
        F1_std=("f1", lambda v: float(np.std(v))), AUPRC=("auprc", "mean"),
        PostFAR=("post_change_far", lambda v: float(pd.to_numeric(v, errors="coerce").mean()))).reset_index()
    g.insert(0, "dataset", ds)
    allrows.append(g)
    print(f"\n{ds}   (TEST metrics, mean over seeds; threshold rule {a.rule}: threshold picked on the validation split)")
    print(f"{'Method':<18}{'Exp':<5}{'P':>7}{'R':>7}{'F1':>7}{'+-':>7}{'AUPRC':>7}{'PostFAR':>9}")
    for m in [m for m in ORDER if m in set(g.method)]:
        for _, x in g[g.method == m].sort_values("experiment").iterrows():
            print(f"{NAMES[m]:<18}{x.experiment:<5}{fmt(x.P):>7}{fmt(x.R):>7}{fmt(x.F1):>7}{fmt(x.F1_std):>7}"
                  f"{fmt(x.AUPRC):>7}{fmt(x.PostFAR):>9}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(PROJ / "results_baselines"))
    ap.add_argument("--ours-root", default=str(PROJ / "results_track_s_abc"))
    ap.add_argument("--rule", default="conservative_thr",
                    help="baseline threshold rule: conservative_thr | max_f1_thr | original (ours always conservative_thr)")
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--methods", nargs="+", default=None,
                    help="filter, e.g. deeplog logrobust neurallog logformer ours ours__driftadapt")
    ap.add_argument("--out", default=None, help="optional CSV with all rows")
    a = ap.parse_args(argv)
    a.rule = RULE_NAMES.get(a.rule, a.rule)
    allrows, drows = [], []
    for ds in a.datasets:
        parts = []
        fb = Path(a.root) / ds / "results_per_seed.csv"
        if fb.exists():
            b = rename_rules(pd.read_csv(fb))
            parts.append(b[b.threshold_rule == a.rule])
        fo = Path(a.ours_root) / ds / "results_per_seed.csv"
        if fo.exists():
            o = rename_rules(pd.read_csv(fo))
            parts.append(o[(o.threshold_rule == "conservative_thr") & o.method.isin(["ours", "ours__driftadapt"])])
        r = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["method"])
        if a.methods:
            r = r[r.method.isin(a.methods)]
        if not len(r):
            print(f"\n{ds}: no anomaly-detection results (drift table only, if any)")
        else:
            show_anomaly(r, ds, a, allrows)
        # drift detection
        dl = []
        fd = Path(a.ours_root) / ds / "drift_results_per_seed.csv"
        if fd.exists():
            d = pd.read_csv(fd)
            d = d[d.method == "ours"].assign(detector="ours")
            dl.append(d)
        fdb = Path(a.root) / ds / "drift_baselines.csv"
        if fdb.exists():
            dl.append(pd.read_csv(fdb))
        if a.methods:   # drift detectors: adwin, page_hinkley, kswin, ours
            dl = [x[x.detector.isin(a.methods)] for x in dl]
            dl = [x for x in dl if len(x)]
        if dl:
            d = pd.concat(dl, ignore_index=True)
            d["det"] = d.drift_detected.map(lambda v: np.nan if pd.isna(v) else float(str(v).lower() in ("true", "1", "1.0")))
            s = d.groupby(["detector", "experiment"]).agg(
                detected=("det", "mean"), delay=("detection_delay", lambda v: float(pd.to_numeric(v, errors="coerce").mean())),
                false_per_1k=("false_drift_alarms_per_1000", "mean")).reset_index()
            s.insert(0, "dataset", ds)
            drows.append(s)
            print(f"\n{ds} drift detection (label-free)")
            print(f"{'Detector':<14}{'Exp':<5}{'Detected':>9}{'Delay':>9}{'FalseDrift/1k':>15}")
            for det in [x for x in ("adwin", "page_hinkley", "kswin", "ours") if x in set(s.detector)]:
                for _, x in s[s.detector == det].sort_values("experiment").iterrows():
                    dd = "-" if np.isnan(x.detected) else f"{100 * x.detected:.0f}%"
                    print(f"{ {'adwin': 'ADWIN', 'page_hinkley': 'Page-Hinkley', 'kswin': 'KSWIN', 'ours': 'Ours'}[det]:<14}{x.experiment:<5}"
                          f"{dd:>9}{fmt(x.delay, 0):>9}{fmt(x.false_per_1k, 2):>15}")
    if a.out and allrows:
        pd.concat(allrows).to_csv(a.out, index=False)
        if drows:
            pd.concat(drows).to_csv(str(a.out).replace(".csv", "_drift.csv"), index=False)
        print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
