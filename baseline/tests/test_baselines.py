"""CPU end-to-end test of the baselines on the synthetic fixture of ../../tests/test_synthetic.py,
with tiny hashed encoders (--mock) instead of BERT / FastText / distilbert. Checks that all four
baselines and both drift detectors run on A/B/C and write results, and that show_results works.
It does not test the real encoders, GPU or the real datasets.
"""
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd
import yaml

BASE = Path(__file__).resolve().parent.parent
PROJ = BASE.parent
sys.path.insert(0, str(PROJ / "tests"))
sys.path.insert(0, str(BASE))
import test_synthetic as T  # noqa: E402


def main():
    tmp = Path(tempfile.mkdtemp())
    try:
        proj, _ = T.build_fixture(tmp)
        cfg = yaml.safe_load((proj / "config" / "track_s.yaml").read_text())
        cfg["experiments"] = ["A", "B", "C"]
        (proj / "config" / "track_s.yaml").write_text(yaml.safe_dump(cfg))
        shutil.copytree(BASE, proj / "baseline", ignore=shutil.ignore_patterns("tests", "__pycache__", "results*"))
        b = yaml.safe_load((proj / "baseline" / "config_baselines.yaml").read_text())
        b["seeds"] = [0, 1]
        b["deeplog"].update(max_epochs=3, patience=2, batch_size=256)
        b["logrobust"].update(epochs=3, hidden=16, layers=1, batch_size=32)
        b["neurallog"].update(epochs=3, num_heads=2, ff_dim=32, batch_size=64, micro_batch=32)
        b["logformer"].update(nhead=2, dim_feedforward=32, batch_size=32)
        b["logformer"]["pretrain"]["epochs"] = 1
        b["logformer"]["tune"]["epochs"] = 2
        b["logformer"]["pretrain_source"] = {"SYN": "SYN"}
        (proj / "baseline" / "config_baselines.yaml").write_text(yaml.safe_dump(b))
        import run_baselines as RB
        RB.main(["--config", str(proj / "baseline" / "config_baselines.yaml"), "--dataset", "SYN", "--mock"])
        out = proj / "results_baselines" / "SYN"
        r = pd.read_csv(out / "results_per_seed.csv")
        assert set(r.method) == {"deeplog", "logrobust", "neurallog", "logformer"}, set(r.method)
        assert set(r.experiment) == {"A", "B", "C"}
        assert set(r.threshold_rule) == {"val_f1_conservative", "val_f1", "original"}
        assert len(r) == 4 * 2 * 3 * 3
        d = pd.read_csv(out / "drift_baselines.csv")
        assert set(d.detector) == {"adwin", "page_hinkley"} and set(d.experiment) == {"A", "B", "C"}
        main = r[r.threshold_rule == "val_f1_conservative"].groupby(["method", "experiment"]).f1.mean()
        print(main.round(3).to_string())
        print(d[["experiment", "detector", "signal_mode", "signal_s_min", "param", "drift_detected",
                 "detection_delay", "false_drift_alarms_per_1000"]].to_string(index=False))
        import show_results as S
        S.main(["--root", str(proj / "results_baselines"), "--ours-root", str(proj / "results_track_s_abc"),
                "--datasets", "SYN"])
        print("PASS baselines")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
