"""Check that the label is not written inside the message text the model reads.

python src/label_leak_check.py --config config/track_s.yaml --dataset TH_1G

Thunderbird/Spirit/BGL raw lines start with an alert tag ("-" for normal, e.g. "VAPI", "KERNDTLB"
for alerts). If parsing kept that tag inside EventTemplate/Content, the model can read the label
directly and scores become unrealistically perfect. This script (TRAIN split only):
  1. counts anomalous / normal lines whose message text contains their own Label value as a token;
  2. prints the most frequent messages of anomalous lines and of normal lines, with their labels.
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--config", required=True)
p.add_argument("--dataset", required=True)
p.add_argument("--split", default="train")
p.add_argument("--top", type=int, default=15)
a = p.parse_args()
cfg = yaml.safe_load(Path(a.config).read_text())
root = Path(a.config).resolve().parent.parent
cols = cfg["columns"]
folder = root / cfg["datasets"]["root"] / cfg["datasets"]["entries"][a.dataset]["folder"]
df = D.load_split(folder / cfg["datasets"]["files"][a.split])
print(f"== {a.dataset} / {a.split}: {len(df):,} lines | columns: {list(df.columns)}")
lab_col = next((c for c in (cols.get("event_label"), "EventBinaryLabel", "Label") if c and c in df.columns), cols["label"])
raw_col = "Label" if "Label" in df.columns else lab_col
y = D.binary_labels(df[lab_col], cfg["labels"]["normal_values"])
msg = df[cols["template"]].astype(str)
raw = df[raw_col].astype(str)
print(f"per-line label column: {lab_col}; raw label values from: {raw_col}")
print("raw label values (top 10):", raw.value_counts().head(10).to_dict())

sample = df.index if len(df) <= 2_000_000 else df.sample(2_000_000, random_state=0).index
hits = [bool(re.search(r"(^|\W)" + re.escape(lv) + r"(\W|$)", m)) if lv not in ("-", "", "nan") else False
        for m, lv in zip(msg.loc[sample], raw.loc[sample])]
hits = pd.Series(hits, index=sample)
ys = pd.Series(y, index=df.index).loc[sample]
print(f"\nlines whose message contains their own raw label token: anomalous {hits[ys == 1].mean():.3%} "
      f"| normal {hits[ys == 0].mean():.3%}")
print("(near 0% for anomalous lines = no leak; a high share means the label is inside the text)")

pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 110)
for name, m in (("ANOMALOUS", y == 1), ("NORMAL", y == 0)):
    t = pd.DataFrame({"message": msg[m].str[:110], "label": raw[m]})
    print(f"\nmost frequent messages of {name} lines:")
    print(t.value_counts().head(a.top).to_string())
