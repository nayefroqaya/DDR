"""Track S runner: supervised log anomaly detection on strict chronological 60/10/30 splits.

Protocol (fixed before looking at test):
  * fit on TRAIN only (labels allowed: supervised track, like LogRobust / LogFormer / NeuralLog);
  * early stopping and the decision threshold (max anomaly-class F1) use VALIDATION only;
  * TEST is scored once per (method, seed) with the frozen model and frozen threshold.

Usage (from the project folder):
  python src/run.py --config config/track_s.yaml --dataset BGL --stage check
  python src/run.py --config config/track_s.yaml --dataset BGL --stage run
"""
from __future__ import annotations

import argparse
import copy
import json
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
import features as F  # noqa: E402
import models as M  # noqa: E402
from metrics import best_f1_threshold, binary_metrics, conservative_threshold, report_text  # noqa: E402

NEURAL = ("logrobust", "logformer", "ours", "ours_nov")
SEEDLESS = ("new_template", "count_lr")


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------- neural training
def _batches(n, bs, shuffle, rng):
    idx = rng.permutation(n) if shuffle else np.arange(n)
    for s in range(0, n, bs):
        yield idx[s:s + bs]


def _to_device(t: dict, b: np.ndarray, win: np.ndarray, device):
    mask = torch.as_tensor(t["mask"][b])
    L = max(int(mask.any(0).nonzero().max()) + 1 if mask.any() else 1, 1)  # trim padding
    return (torch.as_tensor(t["codes"][b][:, :L], dtype=torch.long, device=device),
            torch.as_tensor(t["num"][b][:, :L], device=device),
            mask[:, :L].to(device),
            torch.as_tensor(win[b], device=device)), \
        torch.as_tensor(t["elab"][b][:, :L], device=device)


@torch.no_grad()
def predict(model, t, win, device, taus=(), bs=1024) -> dict:
    """{'window': window-head prob, 'max_event': max event prob,
        'max_event_tau<x>': max over events whose message is similar (>= x) to a TRAIN message}."""
    model.eval()
    out = {"window": []}
    for b in _batches(len(win), bs, False, None):
        x, _ = _to_device(t, b, win, device)
        out["window"].append(torch.sigmoid(model(*x)).float().cpu().numpy())
        ev = getattr(model, "last_event_logits", None)
        if ev is None or not getattr(model, "event_trained", False):
            continue  # never report scores of an event head that was not trained
        p = torch.sigmoid(ev.float()).masked_fill(~x[2], 0.0)
        out.setdefault("max_event", []).append(p.max(1).values.cpu().numpy())
        if "nsim" in t:
            ns = torch.as_tensor(t["nsim"][b][:, :p.shape[1]], device=p.device)
            for tau in taus:
                out.setdefault(f"max_event_tau{tau}", []).append(
                    p.masked_fill(ns < tau, 0.0).max(1).values.cpu().numpy())
    return {k: np.concatenate(v) if v else np.zeros(0) for k, v in out.items()}


def event_supervision_available(seqs) -> tuple[bool, float]:
    """Event labels are informative if anomalous TRAIN windows also contain normal events.
    (BGL/TB/Spirit: per-line labels. HDFS: block label copied to every event -> not informative.)"""
    ev = [e for e, y in zip(seqs["train"].ev_labels, seqs["train"].labels) if y == 1]
    if not ev:
        return False, float("nan")
    frac = float(np.concatenate(ev).mean())
    # HDFS-style labels are exactly 1.0 (block label copied to every event). Any real per-line
    # labelling (even 97% anomalous events inside bursts) is informative.
    return frac < 0.999, frac


def train_neural(name, emb, tens, wins, ys, cfg, seed, device, use_events=False):
    set_seed(seed)
    tr_cfg = cfg["training"]
    max_len = tens["train"]["codes"].shape[1]
    model = M.build(name, emb, dict(cfg["models"]["ours" if name.startswith("ours") else name]),
                    max_len, wins["train"].shape[1]).to(device)
    lr = tr_cfg["lr_transformer"] if name != "logrobust" else tr_cfg["lr"]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=tr_cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tr_cfg["epochs"])
    y = ys["train"].astype(np.float32)
    pos, neg = y.sum(), len(y) - y.sum()
    pwf = lambda p_, n_: {"none": 1.0, "sqrt": np.sqrt(n_ / max(p_, 1)), "balanced": n_ / max(p_, 1)}[tr_cfg["pos_weight"]]  # noqa: E731
    pw = pwf(pos, neg)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(pw), device=device))
    if use_events:
        el = tens["train"]["elab"][tens["train"]["mask"]]
        epw = pwf(el.sum(), len(el) - el.sum())
        ev_lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(epw), device=device), reduction="none")
    lam = float(tr_cfg.get("event_loss_weight", 1.0))
    primary = "max_event" if use_events else "window"
    model.event_trained = bool(use_events)
    rng = np.random.default_rng(seed)
    best, best_state, wait, hist = -1.0, None, 0, []
    for ep in range(1, tr_cfg["epochs"] + 1):
        model.train(); tot = 0.0
        for b in _batches(len(y), tr_cfg["batch_size"], True, rng):
            x, elab = _to_device(tens["train"], b, wins["train"], device)
            loss = lossf(model(*x), torch.as_tensor(y[b], device=device))
            if use_events:
                m = x[2].float()
                loss = loss + lam * (ev_lossf(model.last_event_logits, elab) * m).sum() / m.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), tr_cfg["grad_clip"]); opt.step()
            tot += loss.item() * len(b)
        sched.step()
        pv = predict(model, tens["val"], wins["val"], device)[primary]
        yv = ys["val"]
        score = float(average_precision_score(yv, pv)) if 0 < yv.sum() < len(yv) else -float(np.mean(pv))
        hist.append({"epoch": ep, "train_loss": tot / len(y), "val_auprc": score})
        log(f"  {name} seed={seed} ep={ep:02d} loss={tot / len(y):.4f} val_auprc({primary})={score:.4f}")
        if score > best + 1e-5:
            best, best_state, wait = score, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= tr_cfg["patience"]:
                break
    model.load_state_dict(best_state)
    taus = tuple(cfg.get("scoring", {}).get("report_taus", []))
    pv = predict(model, tens["val"], wins["val"], device, taus)
    pt = predict(model, tens["test"], wins["test"], device, taus)
    return pv, pt, {"history": hist, "best_val_auprc": best, "pos_weight": float(pw), "primary_score": primary,
                    "event_supervision": bool(use_events),
                    "params": int(sum(p.numel() for p in model.parameters() if p.requires_grad))}


# ----------------------------------------------------------------------------- classic baselines
def fit_classic(name, X, ys, cfg, seed, n_threads):
    if name == "count_lr":
        f = lambda m: m.log1p()  # noqa: E731  (sparse log1p)
        clf = LogisticRegression(class_weight="balanced", max_iter=3000)
        clf.fit(f(X["train"]), ys["train"])
        return clf.predict_proba(f(X["val"]))[:, 1], clf.predict_proba(f(X["test"]))[:, 1]
    if name == "count_rf":
        clf = RandomForestClassifier(n_estimators=cfg["baselines"]["rf_trees"], class_weight="balanced_subsample",
                                     n_jobs=n_threads, random_state=seed, min_samples_leaf=1)
        clf.fit(X["train"], ys["train"])
        return clf.predict_proba(X["val"])[:, 1], clf.predict_proba(X["test"])[:, 1]
    if name == "count_hgb":
        clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, class_weight="balanced",
                                             early_stopping=True, validation_fraction=0.1, random_state=seed)
        clf.fit(X["train"], ys["train"])
        return clf.predict_proba(X["val"])[:, 1], clf.predict_proba(X["test"])[:, 1]
    raise ValueError(name)


def hgb_matrix(counts, wfeat, train_counts_vec, k):
    """Dense log-counts for the k most frequent TRAIN messages + unseen column + window features."""
    tot = np.asarray(train_counts_vec).ravel()
    top = np.argsort(-tot[1:])[:k] + 1
    cols = np.r_[0, top]
    return {s: np.hstack([np.log1p(counts[s][:, cols].toarray()), wfeat[s]]).astype(np.float32) for s in counts}


# ----------------------------------------------------------------------------- one dataset
def run_dataset(ds: str, cfg: dict, args) -> None:
    root = Path(args.project_root)
    entry = cfg["datasets"]["entries"][ds]
    data_root = Path(args.dataset_root or (root / cfg["datasets"]["root"]))
    folder = data_root / entry["folder"]
    out = root / (args.output_root or cfg["output"]["root"]) / ds
    out.mkdir(parents=True, exist_ok=True)
    cols, files = cfg["columns"], cfg["datasets"]["files"]
    source = args.message_source or cfg["message"]["source"]
    if source != "template_masked":
        out = out.parent / f"{ds}__{source}"; out.mkdir(parents=True, exist_ok=True)

    log(f"=== {ds} | {folder} | message source = {source}")
    frames = {k: D.load_split(folder / files[k]) for k in D.SPLITS}
    audit = D.leakage_audit(frames, cols, cfg["audit"]["strict_event_order"])
    seqs, vocab = D.build_sequences(frames, cols, cfg["labels"]["normal_values"], source)
    del frames
    desc = D.describe(seqs, vocab)
    pre = {"dataset": ds, "folder": str(folder), "audit": audit, "data": desc}
    if desc["val"]["anomalies"] < cfg["audit"]["min_val_anomalies"]:
        pre["warning"] = "Few validation anomalies: thresholds unreliable (fallback 0.5 if none)."
    D.save_json(out / "preflight_audit.json", pre)
    log(json.dumps(desc, indent=1))
    if args.stage == "check":
        log("check stage only: stopping before any model fitting")
        return

    device = args.device or cfg["runtime"]["device"]
    device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    torch.set_num_threads(int(cfg["runtime"]["num_threads"]))
    enc = cfg["encoder"]
    emb = F.encode_messages(vocab.messages, args.encoder or enc["name"], enc["batch_size"],
                            root / enc["cache_dir"], device)
    near = F.nearest_train_similarity(emb, vocab.seen_in_train)
    nov_mode = cfg.get("novelty", {}).get("mode", "causal")
    if nov_mode == "causal":
        flags, ndist = F.causal_novelty(seqs, emb, device)
    else:
        flags, ndist = F.train_set_novelty(seqs, vocab, near)
    newfrac = {k: float(np.mean([f.any() for f in flags[k]])) for k in D.SPLITS}
    log(f"novelty mode={nov_mode}: share of windows with a new message {newfrac}")
    ys = {k: seqs[k].labels.astype(int) for k in D.SPLITS}
    ev_ok, ev_frac = event_supervision_available(seqs)
    log(f"event-level supervision available={ev_ok} (per-line label column: {vocab.meta['event_label_column']}; "
        f"anomalous TRAIN windows: {ev_frac:.4f} of events labelled 1)")
    wraw = {k: F.window_features(seqs[k], flags[k], ndist) for k in D.SPLITS}
    mu, sd = wraw["train"].mean(0), wraw["train"].std(0) + 1e-6          # TRAIN-only scaler
    wins = {k: (wraw[k] - mu) / sd for k in D.SPLITS}

    methods = args.methods or cfg["methods"]
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    counts = None
    tens = {}
    rows, store, reports = [], {}, []

    prior = float(ys["train"].mean())          # TRAIN anomaly rate: known before validation/test
    main_rule = "val_f1_conservative"

    def record(method, seed, pv, pt, extra=None, fixed_thr=None):
        if fixed_thr is not None:
            rules = {"fixed": fixed_thr}
        else:
            rules = {"val_f1_conservative": conservative_threshold(ys["val"], pv, 0.5)[0],
                     "val_f1": best_f1_threshold(ys["val"], pv, 0.5)[0]}
        tag = f"{method}_seed{seed}"
        for rule, thr in rules.items():
            m = binary_metrics(ys["test"], pt, thr)
            vm = binary_metrics(ys["val"], pv, thr)
            rows.append({"dataset": ds, "method": method, "threshold_rule": rule, "seed": seed, **m,
                         "val_precision": vm["precision"], "val_recall": vm["recall"], "val_f1": vm["f1"],
                         "val_fpr": vm["fpr"], "val_auprc": vm["auprc"], **(extra or {})})
            log(f"  -> {method} seed={seed} [{rule}]: P={m['precision']:.3f} R={m['recall']:.3f} "
                f"F1={m['f1']:.3f} FPR={m['fpr']:.4f} AUPRC={m['auprc']:.3f} (thr={thr:.4g})")
        thr = rules.get(main_rule, next(iter(rules.values())))
        rep = report_text(ys["test"], pt, thr, f"TEST classification report | {ds} | {method} | seed {seed}")
        (out / f"classification_report_{tag}.txt").write_text(rep)
        reports.append(rep)
        pd.DataFrame({"Node_block_id": seqs["test"].ids, "label": ys["test"], "score": pt,
                      "prediction": (pt >= thr).astype(int), "completion_time": seqs["test"].last_time}
                     ).to_csv(out / f"test_predictions_{tag}.csv", index=False)
        pd.DataFrame({"Node_block_id": seqs["val"].ids, "label": ys["val"], "score": pv,
                      "completion_time": seqs["val"].last_time}
                     ).to_csv(out / f"val_predictions_{tag}.csv", index=False)
        store.setdefault(method, []).append((pv, pt))
        pd.DataFrame(rows).to_csv(out / "results_per_seed.csv", index=False)

    for method in methods:
        log(f"--- {method}")
        run_seeds = seeds[:1] if method in SEEDLESS else seeds
        if method == "new_template":
            # Classic rule: any message never seen in TRAIN -> anomaly. No tuning.
            unseen = {k: np.array([np.mean(~vocab.seen_in_train[c]) for c in seqs[k].codes]) for k in ("val", "test")}
            record(method, run_seeds[0], unseen["val"], unseen["test"], fixed_thr=1e-9)
            continue
        if method.startswith("count_"):
            if counts is None:
                counts = {k: F.count_matrix(seqs[k], vocab) for k in D.SPLITS}
            X = counts if method != "count_hgb" else hgb_matrix(
                counts, wraw, counts["train"].sum(0), cfg["baselines"]["hgb_top_templates"])
            for s in run_seeds:
                pv, pt = fit_classic(method, X, ys, cfg, s, int(cfg["runtime"]["num_threads"]))
                record(method, s, pv, pt)
            continue
        if method in NEURAL:
            compressed = method.startswith("ours")
            key = "compressed" if compressed else "raw"
            if key not in tens:
                ml = cfg["sequence"]["max_len_compressed" if compressed else "max_len_raw"]
                tens[key] = {k: F.pad_sequences(seqs[k], flags[k], ndist, ml, compressed) for k in D.SPLITS}
                for v in tens[key].values():  # similarity of each event's message to its closest TRAIN message
                    v["nsim"] = np.where(v["codes"] > 0, near[np.maximum(v["codes"] - 1, 0)], 1.0).astype(np.float32)
            t_in, w_in = tens[key], wins
            if method == "ours":  # default: novelty channels removed (new != anomalous after drift)
                t_in = {k: {**v, "num": v["num"] * np.array([1, 1, 0, 0], np.float32)} for k, v in tens[key].items()}
                w_in = {k: v.copy() for k, v in wins.items()}
                for v in w_in.values():
                    v[:, F.NOVELTY_WINDOW_COLS] = 0.0
            use_ev = method.startswith("ours") and ev_ok and cfg["training"].get("event_supervision", "auto") != "off"
            for s in run_seeds:
                pv, pt, info = train_neural(method, emb, t_in, w_in, ys, cfg, s, device, use_ev)
                D.save_json(out / f"training_{method}_seed{s}.json", info)
                prim = info["primary_score"]
                tau = cfg.get("scoring", {}).get("min_train_similarity", "auto")
                if prim != "max_event" or tau is None:
                    main_key = prim
                elif tau == "auto":  # choose the evidence filter on VALIDATION only (best val F1)
                    cands = ["max_event"] + [f"max_event_tau{t}" for t in cfg["scoring"].get("report_taus", [])]
                    val_f1 = {k: best_f1_threshold(ys["val"], pv[k], 0.5)[1] for k in cands if k in pv}
                    order = {k: i for i, k in enumerate(val_f1)}  # ties -> the less restrictive filter
                    main_key = max(val_f1, key=lambda k: (np.nan_to_num(val_f1[k], nan=-1), -order[k]))
                    log(f"  validation F1 per scoring variant: { {k: round(v, 4) for k, v in val_f1.items()} } "
                        f"-> using {main_key}")
                else:
                    main_key = f"max_event_tau{tau}"
                record(method, s, pv[main_key], pt[main_key], {"params": info["params"], "score": main_key})
                extra = [k for k in pv if k not in (main_key,)]
                for k in extra:  # same trained model, other scores: reported for transparency
                    record(f"{method}__{k}", s, pv[k], pt[k], {"score": k})
            for m_ in [m for m in list(store) if m == method or m.startswith(method + "__")]:
                if len(run_seeds) > 1 and m_ in store:  # seed ensemble, threshold again on VALIDATION
                    pv = np.mean([a_ for a_, _ in store[m_]], 0); pt = np.mean([b_ for _, b_ in store[m_]], 0)
                    record(f"{m_}_ens{len(run_seeds)}", -1, pv, pt)
            continue
        raise ValueError(f"Unknown method {method}")

    res = pd.DataFrame(rows)
    metr = ["precision", "recall", "f1", "precision_0", "recall_0", "f1_0", "macro_f1", "fpr", "auroc", "auprc"]
    g = res.groupby(["method", "threshold_rule"], sort=False)
    summ = g[metr].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.insert(0, "n_seeds", g.size())
    summ = summ.reset_index()
    summ.to_csv(out / "results_summary.csv", index=False)
    D.save_json(out / "run_info.json", {"config": cfg, "args": vars(args), "device": device,
                                        "torch": torch.__version__, "python": platform.python_version(),
                                        "protocol": "train=fit, val=early stop + threshold, test=scored once",
                                        "main_threshold_rule": main_rule, "train_prevalence": prior,
                                        "event_supervision_available": ev_ok, "anomalous_window_event_rate": ev_frac})
    (out / "classification_reports_test.txt").write_text("\n\n".join(reports))
    log("\n\n" + "\n\n".join(reports))
    log(f"train prevalence={prior:.4f} val={ys['val'].mean():.4f} test={ys['test'].mean():.4f}")
    log("\n" + summ[["method", "threshold_rule", "n_seeds", "precision_mean", "recall_mean", "f1_mean", "f1_std", "auprc_mean"]]
        .round(4).to_string(index=False))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--dataset", required=True, help="BGL | HDFS | TH_1G | SP_150MB_ratio | all")
    p.add_argument("--stage", choices=["check", "run"], default="run")
    p.add_argument("--methods", nargs="+", default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--dataset-root", default=None)
    p.add_argument("--output-root", default=None)
    p.add_argument("--message-source", choices=["template", "template_masked", "content_masked"], default=None)
    p.add_argument("--encoder", default=None, help="override encoder name ('mock' for tests)")
    args = p.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    args.project_root = str(Path(args.config).resolve().parent.parent)
    names = list(cfg["datasets"]["entries"]) if args.dataset == "all" else [args.dataset]
    for ds in names:
        if ds not in cfg["datasets"]["entries"]:
            raise SystemExit(f"Unknown dataset {ds}; choose from {list(cfg['datasets']['entries'])}")
        run_dataset(ds, cfg, args)


if __name__ == "__main__":
    main()
