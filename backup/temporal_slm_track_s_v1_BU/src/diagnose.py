"""Explain one run's precision/recall: prevalence shift, threshold placement, when false alarms happen.

python src/diagnose.py --dir results_track_s/BGL --method ours --seed 0
python src/diagnose.py --dir results_track_s/BGL --method ours --seed 0 --oracle

--oracle also prints the best F1 the test scores could reach with a test-chosen threshold.
That number is an upper bound for analysis only: never report it or use it to choose anything.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import best_f1_threshold, binary_metrics, conservative_threshold  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True)
p.add_argument("--method", default="ours")
p.add_argument("--seed", default="0")
p.add_argument("--oracle", action="store_true")
a = p.parse_args()
d = Path(a.dir)
tag = f"{a.method}_seed{a.seed}"
val = pd.read_csv(d / f"val_predictions_{tag}.csv")
test = pd.read_csv(d / f"test_predictions_{tag}.csv")
pre = json.loads((d / "preflight_audit.json").read_text())["data"]
prior = pre["train"]["prevalence"]
yv, sv, yt, st = val.label.values, val.score.values, test.label.values, test.score.values

print(f"== {d.name} / {tag}")
for k in ("train", "val", "test"):
    x = pre[k]
    print(f"{k:5s}: sequences={x['sequences']:>8,} anomalies={x['anomalies']:>7,} prevalence={x['prevalence']:.4f} "
          f"with-unseen-msg={x['seqs_with_unseen_message']:,}")
q = [0.5, 0.9, 0.99]
print("score quantiles of NORMAL windows   val:", np.round(np.quantile(sv[yv == 0], q), 4),
      " test:", np.round(np.quantile(st[yt == 0], q), 4))
print("score quantiles of ANOMALY windows  val:", np.round(np.quantile(sv[yv == 1], q), 4) if yv.sum() else "-",
      " test:", np.round(np.quantile(st[yt == 1], q), 4) if yt.sum() else "-")
rules = {"val_f1": best_f1_threshold(yv, sv, 0.5)[0], "val_f1_conservative": conservative_threshold(yv, sv, 0.5)[0]}
for r, t in rules.items():
    mv, mt = binary_metrics(yv, sv, t), binary_metrics(yt, st, t)
    print(f"[{r:12s}] thr={t:.4g} | VAL P={mv['precision']:.3f} R={mv['recall']:.3f} F1={mv['f1']:.3f} "
          f"FPR={mv['fpr']:.4f} | TEST P={mt['precision']:.3f} R={mt['recall']:.3f} F1={mt['f1']:.3f} "
          f"FPR={mt['fpr']:.4f} FP={mt['fp']}")
t = rules["val_f1_conservative"]
test["fp"] = (st >= t) & (yt == 0)
test["decile"] = pd.qcut(test.reset_index().index, 10, labels=False)
by = test.groupby("decile").agg(windows=("label", "size"), anomalies=("label", "sum"), false_alarms=("fp", "sum"))
print("\nfalse alarms across the TEST period (deciles in completion order, val_f1_conservative threshold):")
print(by.to_string())
if a.oracle:
    ot, of1 = best_f1_threshold(yt, st, 0.5)
    print(f"\n[ORACLE, analysis only] best test F1={of1:.3f} at thr={ot:.4g}. Not a valid result.")
