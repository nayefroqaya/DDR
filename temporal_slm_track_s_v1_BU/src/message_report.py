"""Which messages drive the false alarms? (no training, reads PKLs + a saved test prediction file)

python src/message_report.py --config config/track_s.yaml --dataset BGL --method ours --seed 0

For each message it reports how often it appears in false-alarm windows vs correctly-normal
windows on TEST, and how it behaved in TRAIN: in how many train windows, what share of those
windows were anomalous, and what share of its own events were labelled anomalous.
A message with a high anomalous-window share but a ~0 own-event anomaly rate is a normal message
that co-occurred with anomaly bursts in train (a spurious shortcut).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--config", required=True)
p.add_argument("--dataset", required=True)
p.add_argument("--method", default="ours")
p.add_argument("--seed", default="0")
p.add_argument("--message-source", default=None)
p.add_argument("--top", type=int, default=25)
a = p.parse_args()
cfg = yaml.safe_load(Path(a.config).read_text())
root = Path(a.config).resolve().parent.parent
source = a.message_source or cfg["message"]["source"]
folder = root / cfg["datasets"]["root"] / cfg["datasets"]["entries"][a.dataset]["folder"]
res = root / cfg["output"]["root"] / (a.dataset if source == "template_masked" else f"{a.dataset}__{source}")
frames = {k: D.load_split(folder / cfg["datasets"]["files"][k]) for k in D.SPLITS}
seqs, vocab = D.build_sequences(frames, cfg["columns"], cfg["labels"]["normal_values"], source)
del frames
pred = pd.read_csv(res / f"test_predictions_{a.method}_seed{a.seed}.csv", dtype={"Node_block_id": str})
pmap = dict(zip(pred.Node_block_id, pred.prediction))
V = len(vocab.messages)

tr = seqs["train"]
tr_win = np.zeros(V); tr_anom_win = np.zeros(V); tr_ev = np.zeros(V); tr_ev_anom = np.zeros(V)
for c, y, e in zip(tr.codes, tr.labels, tr.ev_labels):
    u = np.unique(c); tr_win[u] += 1; tr_anom_win[u] += y
    np.add.at(tr_ev, c, 1); np.add.at(tr_ev_anom, c, e)
va_win = np.zeros(V)
for c in seqs["val"].codes:
    va_win[np.unique(c)] += 1
te = seqs["test"]
fp = np.zeros(V); tn = np.zeros(V); n_fp = n_tn = 0
for sid, c, y in zip(te.ids, te.codes, te.labels):
    if y == 1:
        continue
    u = np.unique(c)
    if pmap.get(sid, 0) == 1:
        fp[u] += 1; n_fp += 1
    else:
        tn[u] += 1; n_tn += 1
df = pd.DataFrame({
    "message": [m[:90] for m in vocab.messages],
    "test_FP_window_share": fp / max(n_fp, 1), "test_TN_window_share": tn / max(n_tn, 1),
    "train_windows": tr_win.astype(int),
    "train_anomalous_window_share": np.where(tr_win > 0, tr_anom_win / np.maximum(tr_win, 1), np.nan),
    "train_own_event_anomaly_rate": np.where(tr_ev > 0, tr_ev_anom / np.maximum(tr_ev, 1), np.nan),
    "val_windows": va_win.astype(int),
})
df["lift"] = df.test_FP_window_share - df.test_TN_window_share
df = df.sort_values("lift", ascending=False)
out = res / f"message_report_{a.method}_seed{a.seed}.csv"
df.to_csv(out, index=False)
print(f"normal TEST windows: false alarms={n_fp:,}, correct={n_tn:,}")
print(f"messages total={V:,}, in train={int((tr_win > 0).sum()):,}, in val={int((va_win > 0).sum()):,}")
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
print(df.head(a.top).round(3).to_string(index=False))
print(f"\nsaved {out}")
