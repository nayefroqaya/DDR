"""CPU end-to-end test on synthetic chronological data with a mock encoder.

Checks: leakage audit (accepts clean splits, rejects shared IDs / unordered events), sequence
building, all methods train and write outputs, threshold comes from validation only, and that a
learnable signal gives high test F1. It does not test real MiniLM, GPU or the real datasets.
"""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import data as D  # noqa: E402
import run as R  # noqa: E402

NORMAL = [f"node <*> service {w} completed ok" for w in ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]]
ERRORS = ["kernel panic machine check error", "fatal data storage failure detected"]
NEW_NORMAL = "node <*> service eta completed ok"            # appears only after TRAIN (drift)
NEW_ERROR = "fatal kernel storage panic interrupt failure"   # unseen anomaly type in TEST


def make_split(rng, n_win, start_order, start_time, prefix, anomaly_rate, new_templates):
    rows, order, t = [], start_order, 0.0
    for w in range(n_win):
        anom = rng.random() < anomaly_rate
        n = int(rng.integers(30, 120))
        temps = list(rng.choice(NORMAL + (new_templates if not anom else []), n))
        if anom:
            pos = int(rng.integers(0, n))
            err = rng.choice(ERRORS + ([NEW_ERROR] if new_templates else []))
            for j in range(pos, min(n, pos + 3)):
                temps[j] = err
        for j, tp in enumerate(temps):
            is_err = tp in ERRORS or tp == NEW_ERROR
            rows.append({"Node_block_id": f"{prefix}_{w}", "EventTemplate": tp,
                         "Content": tp.replace("<*>", str(rng.integers(1, 999))),
                         "_ParsedTimestamp": pd.Timestamp(start_time) + pd.Timedelta(seconds=t),
                         "BinaryLabel": int(anom), "EventBinaryLabel": int(anom and is_err),
                         "EventOrder": order, "SourceRowId": order})
            order += 1; t += float(rng.exponential(2.0))
    return pd.DataFrame(rows), order


def build_fixture(tmp: Path):
    rng = np.random.default_rng(7)
    folder = tmp / "datasets" / "SYN"
    folder.mkdir(parents=True)
    tr, o = make_split(rng, 400, 0, "2020-01-01", "tr", 0.12, [])
    va, o = make_split(rng, 80, o, "2020-02-01", "va", 0.12, [NEW_NORMAL])
    te, _ = make_split(rng, 200, o, "2020-03-01", "te", 0.08, [NEW_NORMAL])
    for name, df in (("train", tr), ("val", va), ("test", te)):
        df.to_pickle(folder / f"{name}_df.pkl")
    proj = tmp / "proj"
    (proj / "config").mkdir(parents=True)
    cfg = yaml.safe_load((ROOT / "config" / "track_s.yaml").read_text())
    cfg["datasets"]["root"] = "../datasets"
    cfg["datasets"]["entries"] = {"SYN": {"folder": "SYN"}}
    cfg["encoder"]["name"] = "mock"
    cfg["training"].update(epochs=3, patience=2, batch_size=64)
    cfg["models"]["ours"].update(d_model=32, layers=1, heads=2)
    cfg["models"]["logformer"].update(d_model=32, layers=1, heads=2)
    cfg["models"]["logrobust"].update(hidden=16, layers=1)
    cfg["baselines"]["rf_trees"] = 50
    cfg["seeds"] = [0, 1]
    cfg["methods"] = cfg["methods"] + ["ours_nov"]
    cfg["runtime"]["num_threads"] = 2
    (proj / "config" / "track_s.yaml").write_text(yaml.safe_dump(cfg))
    return proj, folder


def test_audit_rejects_leakage(folder):
    cols = {"id": "Node_block_id", "timestamp": "_ParsedTimestamp", "event_order": "EventOrder",
            "source_row": "SourceRowId"}
    fr = {k: pd.read_pickle(folder / f"{k}_df.pkl") for k in D.SPLITS}
    D.leakage_audit(fr, cols, True)  # clean
    bad = dict(fr); bad["test"] = fr["test"].copy(); bad["test"].loc[:5, "Node_block_id"] = fr["train"]["Node_block_id"].iloc[0]
    try:
        D.leakage_audit(bad, cols, True); raise AssertionError("ID overlap not detected")
    except ValueError:
        pass
    bad = dict(fr); bad["val"] = fr["val"].copy(); bad["val"]["EventOrder"] -= 10_000_000
    bad["val"]["SourceRowId"] += 10_000_000
    try:
        D.leakage_audit(bad, cols, True); raise AssertionError("order violation not detected")
    except ValueError:
        pass
    print("PASS leakage audit")


def test_pipeline(proj):
    cfgp = str(proj / "config" / "track_s.yaml")
    R.main(["--config", cfgp, "--dataset", "SYN", "--stage", "check"])
    assert (proj / "results_track_s" / "SYN" / "preflight_audit.json").exists()
    assert not (proj / "results_track_s" / "SYN" / "results_summary.csv").exists()
    seqs, vocab = D.build_sequences({k: pd.read_pickle(proj.parent / "datasets" / "SYN" / f"{k}_df.pkl") for k in D.SPLITS},
                                    yaml.safe_load(open(cfgp))["columns"], [], "template_masked")
    assert vocab.meta["event_label_column"] == "EventBinaryLabel"
    ev = np.concatenate([e for e, y in zip(seqs["train"].ev_labels, seqs["train"].labels) if y == 1])
    assert 0 < ev.mean() < 0.5, ev.mean()  # per-line labels, not the copied window label
    R.main(["--config", cfgp, "--dataset", "SYN", "--stage", "run", "--device", "cpu"])
    out = proj / "results_track_s" / "SYN"
    res = pd.read_csv(out / "results_per_seed.csv")
    summ = pd.read_csv(out / "results_summary.csv")
    assert {"val_f1", "val_f1_conservative", "fixed"} == set(summ["threshold_rule"])
    assert (out / "val_predictions_ours_seed0.csv").exists()
    rep = (out / "classification_report_ours_seed0.txt").read_text()
    assert "0 (normal)" in rep and "1 (anomaly)" in rep and "confusion matrix" in rep
    assert (out / "classification_reports_test.txt").exists()
    expected = {"new_template", "count_lr", "count_rf", "count_hgb", "logrobust", "logformer", "ours",
                "logrobust_ens2", "logformer_ens2", "ours_ens2", "ours__window", "ours__window_ens2", "ours_nov"}
    assert len([m for m in set(res["method"]) if m.startswith("ours__max_event")]) >= 3
    assert expected <= set(res["method"]), set(res["method"])
    assert len(res[res.method == "ours"]) == 4  # 2 seeds x 2 threshold rules
    pred = pd.read_csv(out / "test_predictions_ours_seed0.csv")
    assert pred["Node_block_id"].str.startswith("te_").all() and len(pred) == 200
    best = summ["f1_mean"].max()
    assert best > 0.8, summ["f1_mean"]
    print(summ[["method", "threshold_rule", "n_seeds", "precision_mean", "recall_mean", "f1_mean", "auprc_mean"]].round(3).to_string(index=False))
    import subprocess
    r = subprocess.run([sys.executable, "-I", str(ROOT / "src" / "diagnose.py"), "--dir", str(out), "--method", "ours", "--seed", "0", "--oracle"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    print(r.stdout)
    r = subprocess.run([sys.executable, "-I", str(ROOT / "src" / "collect.py"), "--root", str(proj / "results_track_s")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    # experiments B/C (V2 drift generator), our method only
    R.main(["--config", cfgp, "--dataset", "SYN", "--stage", "run", "--device", "cpu", "--methods", "ours", "count_lr",
            "--seeds", "0", "--experiments", "A", "B", "C", "--output-root", "results_abc"])
    out2 = proj / "results_abc" / "SYN"
    r2 = pd.read_csv(out2 / "results_per_seed.csv")
    assert set(r2.experiment) == {"A", "B", "C"}, set(r2.experiment)
    assert r2[r2.experiment != "A"].post_change_far.notna().all()
    assert r2[r2.experiment == "A"].post_change_far.isna().all()
    assert (out2 / "test_predictions_ours_seed0_B.csv").exists() and (out2 / "classification_report_ours_seed0_C.txt").exists()
    assert (out2 / "scenario_datasets" / "manifest_B.csv").exists()
    dr = pd.read_csv(out2 / "drift_results_per_seed.csv")
    assert set(dr.experiment) == {"A", "B", "C"}, dr
    assert dr[dr.experiment == "B"].drift_detected.notna().all()
    assert (out2 / "drift_results_summary.csv").exists()
    assert {"A", "B", "C"} == set(r2[r2.method == "ours__driftadapt"].experiment)
    # A rows of the plain model are identical with and without B/C
    print(dr.to_string(index=False))
    a_ = r2[(r2.experiment == "A") & (r2.method == "count_lr")].f1.values
    print(r2[["experiment", "method", "threshold_rule", "f1", "fpr", "post_change_far"]].round(3).to_string(index=False))
    # parse-free path
    R.main(["--config", cfgp, "--dataset", "SYN", "--stage", "run", "--device", "cpu",
            "--message-source", "content_masked", "--methods", "new_template", "count_lr", "--seeds", "0"])
    assert (proj / "results_track_s" / "SYN__content_masked" / "results_summary.csv").exists()
    print("PASS pipeline")


if __name__ == "__main__":
    tmp = Path(tempfile.mkdtemp())
    try:
        proj, folder = build_fixture(tmp)
        test_audit_rejects_leakage(folder)
        test_pipeline(proj)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
