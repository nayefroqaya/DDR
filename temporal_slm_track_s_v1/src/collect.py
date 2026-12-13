"""Collect results_summary.csv of every dataset into one paper-style table.

python src/collect.py --root results_track_s
"""
import argparse
from pathlib import Path

import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--root", default="results_track_s")
a = p.parse_args()
parts = []
for f in sorted(Path(a.root).glob("*/results_summary.csv")):
    d = pd.read_csv(f)
    d.insert(0, "dataset", f.parent.name)
    parts.append(d)
if not parts:
    raise SystemExit(f"No results_summary.csv under {a.root}")
t = pd.concat(parts)
fmt = lambda m, s: f"{m:.3f}" + ("" if pd.isna(s) else f" ± {s:.3f}")  # noqa: E731
out = pd.DataFrame({
    "dataset": t["dataset"], "experiment": t["experiment"] if "experiment" in t else "A", "method": t["method"], "threshold": t.get("threshold_rule", ""), "seeds": t["n_seeds"],
    "P": [fmt(m, s) for m, s in zip(t.precision_mean, t.precision_std)],
    "R": [fmt(m, s) for m, s in zip(t.recall_mean, t.recall_std)],
    "F1": [fmt(m, s) for m, s in zip(t.f1_mean, t.f1_std)],
    "AUPRC": [fmt(m, s) for m, s in zip(t.auprc_mean, t.auprc_std)],
})
out.to_csv(Path(a.root) / "ALL_RESULTS.csv", index=False)
print(out.to_string(index=False))
