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
import drift as DR  # noqa: E402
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


def train_neural(name, emb, tens, wins, ys, cfg, seed, device, use_events=False, test_keys=("test",),
                 return_model=False):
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
    pt = {k: predict(model, tens[k], wins[k], device, taus) for k in test_keys}
    info = {"history": hist, "best_val_auprc": best, "pos_weight": float(pw), "primary_score": primary,
                    "event_supervision": bool(use_events),
                    "params": int(sum(p.numel() for p in model.parameters() if p.requires_grad))}
    if return_model:
        return pv, pt, info, model
    return pv, pt, info


# ----------------------------------------------------------------------------- classic baselines
def fit_classic(name, X, ys, cfg, seed, n_threads, test_keys):
    if name == "count_lr":
        f = lambda m: m.log1p()  # noqa: E731  (sparse log1p)
        clf = LogisticRegression(class_weight="balanced", max_iter=3000)
    elif name == "count_rf":
        f = lambda m: m  # noqa: E731
        clf = RandomForestClassifier(n_estimators=cfg["baselines"]["rf_trees"], class_weight="balanced_subsample",
                                     n_jobs=n_threads, random_state=seed, min_samples_leaf=1)
    elif name == "count_hgb":
        f = lambda m: m  # noqa: E731
        clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, class_weight="balanced",
                                             early_stopping=True, validation_fraction=0.1, random_state=seed)
    else:
        raise ValueError(name)
    clf.fit(f(X["train"]), ys["train"])
    return clf.predict_proba(f(X["val"]))[:, 1], {k: clf.predict_proba(f(X[k]))[:, 1] for k in test_keys}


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
    exps = [e.upper() for e in (args.experiments or cfg.get("experiments", ["A"]))]
    test_keys = ["test"] + [f"test_{e}" for e in exps if e in ("B", "C")]
    exp_of = {"test": "A", "test_B": "B", "test_C": "C"}
    manifests = {}
    if len(test_keys) > 1:
        # Same semi-synthetic log-format drift generator as V2 (prefix on normal templates of the
        # TEST stream only; anomalies, order, timestamps and labels unchanged). Built before any model.
        from controlled_scenarios import build_event_scenarios, export_frozen
        cd = cfg["controlled_drift"]
        eo = cols.get("event_order", "EventOrder")
        base = frames["test"].sort_values([eo], kind="mergesort").reset_index(drop=True)
        base[cols["label"]] = D.binary_labels(base[cols["label"]], cfg["labels"]["normal_values"]).astype(int)
        sfr, sman, smeta = build_event_scenarios(
            base, cols["id"], cols["template"], cols["timestamp"], cols["label"], seed=int(cd.get("seed", 42)),
            sudden_drift_label_window=int(cd["sudden_drift_label_window"]), gradual_low=float(cd["gradual_low"]),
            gradual_high=float(cd["gradual_high"]), min_normal_sequences=int(cd["min_normal_sequences"]),
            prefix=cd["template_prefix"])
        sdir = out / "scenario_datasets"
        sdir.mkdir(parents=True, exist_ok=True)
        D.save_json(sdir / "scenario_generation_metadata.json", smeta)
        for e in ("A", "B", "C"):
            sman[e].to_csv(sdir / f"manifest_{e}.csv", index=False)
        if cd.get("export_pkls", False):
            export_frozen(sfr, sman, smeta, out / "scenario_datasets_frozen")
        for e in exps:
            if e in ("B", "C"):
                frames[f"test_{e}"] = sfr[e]
                manifests[f"test_{e}"] = sman[e]
                log(f"scenario {e}: modified events={smeta['scenarios'][e]['modified_events']:,} "
                    f"sequences={smeta['scenarios'][e]['modified_sequences']:,} "
                    f"drift positions={smeta['scenarios'][e]['drift_start_position']}..{smeta['scenarios'][e]['drift_end_position']}")
        # Same generator on the VALIDATION stream: used only to choose the drift adaptation.
        vbase = frames["val"].sort_values([eo], kind="mergesort").reset_index(drop=True)
        vbase[cols["label"]] = D.binary_labels(vbase[cols["label"]], cfg["labels"]["normal_values"]).astype(int)
        try:
            vsfr, vman, _ = build_event_scenarios(
                vbase, cols["id"], cols["template"], cols["timestamp"], cols["label"], seed=int(cd.get("seed", 42)),
                sudden_drift_label_window=int(cd["sudden_drift_label_window"]), gradual_low=float(cd["gradual_low"]),
                gradual_high=float(cd["gradual_high"]), min_normal_sequences=int(cd["min_normal_sequences"]),
                prefix=cd["template_prefix"])
            for e in ("B", "C"):
                frames[f"val_{e}"] = vsfr[e]
                manifests[f"val_{e}"] = vman[e]
            del vsfr
        except ValueError as err:
            log(f"validation drift scenarios unavailable ({err}); drift adaptation disabled")
        del sfr, base, vbase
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
    for k in [k for k in seqs if k not in D.SPLITS]:  # scenario streams: only the ours_nov ablation reads these flags
        flags[k] = [~vocab.seen_in_train[c] for c in seqs[k].codes]
    newfrac = {k: float(np.mean([f.any() for f in flags[k]])) for k in D.SPLITS}
    log(f"novelty mode={nov_mode}: share of windows with a new message {newfrac}")
    ys = {k: seqs[k].labels.astype(int) for k in seqs}
    ev_ok, ev_frac = event_supervision_available(seqs)
    log(f"event-level supervision available={ev_ok} (per-line label column: {vocab.meta['event_label_column']}; "
        f"anomalous TRAIN windows: {ev_frac:.4f} of events labelled 1)")
    wraw = {k: F.window_features(seqs[k], flags[k], ndist) for k in seqs}
    mu, sd = wraw["train"].mean(0), wraw["train"].std(0) + 1e-6          # TRAIN-only scaler
    wins = {k: (wraw[k] - mu) / sd for k in seqs}

    methods = args.methods or cfg["methods"]
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    counts = None
    tens = {}
    rows, store, reports = [], {}, []

    prior = float(ys["train"].mean())          # TRAIN anomaly rate: known before validation/test
    main_rule = "val_f1_conservative"

    pos_maps = {k: dict(zip(m["Node_block_id"].astype(str), m["scenario_position"])) for k, m in manifests.items()}
    drift_end = {k: int(m["drift_end_position"].iloc[0]) for k, m in manifests.items()}

    def post_change_far(k, pred):
        """False-anomaly rate among NORMAL windows after the drift transition ends (as in V2)."""
        if k not in manifests:
            return float("nan")
        pos = np.array([pos_maps[k].get(i, -1) for i in seqs[k].ids])
        sel = (pos > drift_end[k]) & (ys[k] == 0)
        return float(pred[sel].mean()) if sel.any() else float("nan")

    def record(method, seed, pv, pts, extra=None, fixed_thr=None):
        """pv: validation scores; pts: {test_key: scores}. Thresholds come from validation only."""
        if fixed_thr is not None:
            rules = {"fixed": fixed_thr}
        else:
            rules = {"val_f1_conservative": conservative_threshold(ys["val"], pv, 0.5)[0],
                     "val_f1": best_f1_threshold(ys["val"], pv, 0.5)[0]}
        thr_main = rules.get(main_rule, next(iter(rules.values())))
        for k, pt in pts.items():
            e = exp_of[k]
            for rule, thr in rules.items():
                m = binary_metrics(ys[k], pt, thr)
                vm = binary_metrics(ys["val"], pv, thr)
                rows.append({"dataset": ds, "experiment": e, "method": method, "threshold_rule": rule, "seed": seed,
                             **m, "post_change_far": post_change_far(k, (pt >= thr).astype(int)),
                             "val_precision": vm["precision"], "val_recall": vm["recall"], "val_f1": vm["f1"],
                             "val_fpr": vm["fpr"], "val_auprc": vm["auprc"], **(extra or {})})
                log(f"  -> [{e}] {method} seed={seed} [{rule}]: P={m['precision']:.3f} R={m['recall']:.3f} "
                    f"F1={m['f1']:.3f} FPR={m['fpr']:.4f} AUPRC={m['auprc']:.3f} (thr={thr:.4g})")
            sfx = "" if e == "A" else f"_{e}"
            tag = f"{method}_seed{seed}{sfx}"
            rep = report_text(ys[k], pt, thr_main, f"TEST {e} classification report | {ds} | {method} | seed {seed}")
            (out / f"classification_report_{tag}.txt").write_text(rep)
            reports.append(rep)
            pd.DataFrame({"Node_block_id": seqs[k].ids, "label": ys[k], "score": pt,
                          "prediction": (pt >= thr_main).astype(int), "completion_time": seqs[k].last_time}
                         ).to_csv(out / f"test_predictions_{tag}.csv", index=False)
        pd.DataFrame({"Node_block_id": seqs["val"].ids, "label": ys["val"], "score": pv,
                      "completion_time": seqs["val"].last_time}
                     ).to_csv(out / f"val_predictions_{method}_seed{seed}.csv", index=False)
        store.setdefault(method, []).append((pv, pts))
        pd.DataFrame(rows).to_csv(out / "results_per_seed.csv", index=False)

    def ensemble(name, members, n):
        pv = np.mean([a_ for a_, _ in members], 0)
        pts = {k: np.mean([b_[k] for _, b_ in members], 0) for k in members[0][1]}
        record(f"{name}_ens{n}", -1, pv, pts)

    dcfg = cfg.get("drift_detection", {"recent": 5, "reference": 50, "persistence": 2, "quantile": 1.0,
                                       "margin": 0.02, "map_taus": [0.7, 0.8, 0.9]})
    drift_rows = []
    nn_idx = nn_sim = None

    def drift_block(method, seed, model, t_in, w_in, score_key, pv_main, pt_all):
        nonlocal nn_idx, nn_sim
        if nn_idx is None:
            nn_idx, nn_sim = F.nearest_train_index(emb, vocab.seen_in_train)
        val_codes = seqs["val"].codes
        vkeys = [k for k in ("val_B", "val_C") if k in seqs]
        # Detector signal chosen on VALIDATION B/C: plain "never seen before" (None) or only
        # "never seen before but a close variant of a TRAIN message" (s_min). theta always comes
        # from the clean validation stream of that signal (zero validation false alarms).
        s_list = sorted(dcfg.get("signal_s_min", [0.9, 0.8, 0.7, 0.6]), reverse=True)
        sig_opts = [(md, sm) for md in ("causal", "fixed") for sm in [None] + s_list]
        sig_eval = {}
        for md, sm in sig_opts:
            th, _ = DR.calibrate_theta(val_codes, vocab.seen_in_train, dcfg, nn_sim, sm, md)
            det, delays = 0, []
            for k in vkeys:
                al = DR.stream_alarms(None, seqs[k].codes, vocab.seen_in_train, th, dcfg, nn_sim, sm, md)
                pm = pos_maps[k]
                pos = np.array([pm.get(i, -1) for i in seqs[k].ids])
                m0 = manifests[k]
                dm = DR.drift_metrics(al, pos, m0["drift_start_position"].iloc[0], m0["drift_end_position"].iloc[0])
                det += int(bool(dm["drift_detected"]))
                delays.append(dm["detection_delay"] if dm["detection_delay"] is not None else 10 ** 9)
            sig_eval[f"{md}:{sm}"] = (det, -float(np.mean(delays)) if delays else 0.0, th)
        best_md, best_sig = max(sig_opts, key=lambda o: (sig_eval[f"{o[0]}:{o[1]}"][0], sig_eval[f"{o[0]}:{o[1]}"][1],
                                                         -sig_opts.index(o)))
        theta = sig_eval[f"{best_md}:{best_sig}"][2]
        log(f"  drift signal on validation B/C (detected, -mean delay, theta): "
            f"{ {k: (v[0], round(v[1], 1), round(v[2], 4)) for k, v in sig_eval.items()} } -> {best_md}:{best_sig}")
        thr = conservative_threshold(ys["val"], pv_main, 0.5)[0]   # same threshold as `ours`
        taus = tuple(cfg.get("scoring", {}).get("report_taus", []))

        def adapted_scores(key, alarm, map_tau):
            t2 = DR.remap_tensor(t_in[key], alarm, nn_idx, nn_sim, vocab.seen_in_train, map_tau)
            if t2 is t_in[key]:
                return pt_all[key][score_key]
            return predict(model, t2, w_in[key], device, taus)[score_key]

        # 1) choose the adaptation on VALIDATION B/C (labels of validation are allowed in Track S)
        choice, val_scores = None, {}
        if vkeys:
            v_alarm = {k: DR.stream_alarms(None, seqs[k].codes, vocab.seen_in_train, theta, dcfg, nn_sim, best_sig, best_md)
                       for k in vkeys}
            for mt in [None] + list(dcfg.get("map_taus", [])):
                f1s = [binary_metrics(ys[k], adapted_scores(k, v_alarm[k], mt), thr)["f1"] for k in vkeys]
                val_scores[str(mt)] = float(np.mean(f1s))
            best = max(val_scores.values())
            # ties -> no adaptation first, then the strictest mapping
            for mt in [None] + sorted(dcfg.get("map_taus", []), reverse=True):
                if val_scores[str(mt)] >= best - 1e-9:
                    choice = mt
                    break
        log(f"  drift: theta={theta:.4f}; validation B/C mean F1 per map_tau {val_scores} -> using {choice}")
        # 2) detect + adapt on the test streams (A, B, C), replaying validation first as context
        pts_ad = {}
        for k in test_keys:
            alarm = DR.stream_alarms(val_codes, seqs[k].codes, vocab.seen_in_train, theta, dcfg, nn_sim, best_sig, best_md)
            pts_ad[k] = adapted_scores(k, alarm, choice)
            if k in manifests:
                pm = pos_maps[k]
                pos = np.array([pm.get(i, -1) for i in seqs[k].ids])
                m0 = manifests[k]
                dm = DR.drift_metrics(alarm, pos, m0["drift_start_position"].iloc[0], m0["drift_end_position"].iloc[0])
            else:
                dm = DR.drift_metrics(alarm, np.arange(len(alarm)), None, None)
            drift_rows.append({"dataset": ds, "experiment": exp_of[k], "method": method, "seed": seed,
                               "theta": theta, "signal_mode": best_md, "signal_s_min": best_sig, "map_tau": choice, "alarms": int(alarm.sum()), **dm})
            log(f"  drift [{exp_of[k]}] seed={seed}: {dm}")
        pd.DataFrame(drift_rows).to_csv(out / "drift_results_per_seed.csv", index=False)
        record(f"{method}__driftadapt", seed, pv_main, pts_ad, {"score": score_key, "map_tau": choice})

    for method in methods:
        log(f"--- {method}")
        run_seeds = seeds[:1] if method in SEEDLESS else seeds
        if method == "new_template":
            # Classic rule: any message never seen in TRAIN -> anomaly. No tuning.
            unseen = {k: np.array([np.mean(~vocab.seen_in_train[c]) for c in seqs[k].codes]) for k in ["val"] + test_keys}
            record(method, run_seeds[0], unseen["val"], {k: unseen[k] for k in test_keys}, fixed_thr=1e-9)
            continue
        if method.startswith("count_"):
            if counts is None:
                counts = {k: F.count_matrix(seqs[k], vocab) for k in seqs}
            X = counts if method != "count_hgb" else hgb_matrix(
                counts, wraw, counts["train"].sum(0), cfg["baselines"]["hgb_top_templates"])
            for s in run_seeds:
                pv, pts = fit_classic(method, X, ys, cfg, s, int(cfg["runtime"]["num_threads"]), test_keys)
                record(method, s, pv, pts)
            continue
        if method in NEURAL:
            compressed = method.startswith("ours")
            key = "compressed" if compressed else "raw"
            if key not in tens:
                ml = cfg["sequence"]["max_len_compressed" if compressed else "max_len_raw"]
                tens[key] = {k: F.pad_sequences(seqs[k], flags[k], ndist, ml, compressed) for k in seqs}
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
                want_drift = method == "ours" and len(test_keys) > 1
                pred_keys = test_keys + ([k for k in ("val_B", "val_C") if k in seqs] if want_drift else [])
                res_ = train_neural(method, emb, t_in, w_in, ys, cfg, s, device, use_ev, pred_keys,
                                    return_model=want_drift)
                pv, pt, info = res_[:3]
                model_ = res_[3] if want_drift else None
                D.save_json(out / f"training_{method}_seed{s}.json", info)
                prim = info["primary_score"]
                tau = entry.get("min_train_similarity", cfg.get("scoring", {}).get("min_train_similarity", "auto"))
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
                record(method, s, pv[main_key], {k: pt[k][main_key] for k in test_keys},
                       {"params": info["params"], "score": main_key})
                if model_ is not None:  # experiments B/C: drift detection + adaptation (A rows above unchanged)
                    drift_block(method, s, model_, t_in, w_in, main_key, pv[main_key], pt)
                    del model_
                extra = [k for k in pv if k not in (main_key,)]
                for sk in extra:  # same trained model, other scores: reported for transparency
                    record(f"{method}__{sk}", s, pv[sk], {k: pt[k][sk] for k in test_keys}, {"score": sk})
            for m_ in [m for m in list(store) if m == method or m.startswith(method + "__")]:
                if len(run_seeds) > 1 and m_ in store:  # seed ensemble, threshold again on VALIDATION
                    ensemble(m_, store[m_], len(run_seeds))
            continue
        raise ValueError(f"Unknown method {method}")

    res = pd.DataFrame(rows)
    metr = ["precision", "recall", "f1", "precision_0", "recall_0", "f1_0", "macro_f1", "fpr", "auroc", "auprc",
            "post_change_far"]
    g = res.groupby(["experiment", "method", "threshold_rule"], sort=False)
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
    if drift_rows:
        dr = pd.DataFrame(drift_rows)
        dsum = dr.groupby(["experiment", "method"]).agg(
            n_seeds=("seed", "size"), detected_rate=("drift_detected", lambda v: float(pd.Series(v).dropna().astype(float).mean()) if pd.Series(v).notna().any() else float("nan")),
            delay_mean=("detection_delay", lambda v: float(pd.to_numeric(pd.Series(v), errors="coerce").mean())),
            false_alarms_per_1000_mean=("false_drift_alarms_per_1000", "mean")).reset_index()
        dsum.to_csv(out / "drift_results_summary.csv", index=False)
        log("\nDRIFT DETECTION\n" + dsum.round(3).to_string(index=False))
    (out / "classification_reports_test.txt").write_text("\n\n".join(reports))
    log("\n\n" + "\n\n".join(reports))
    log(f"train prevalence={prior:.4f} val={ys['val'].mean():.4f} test={ys['test'].mean():.4f}")
    log("\n" + summ[["experiment", "method", "threshold_rule", "n_seeds", "precision_mean", "recall_mean", "f1_mean", "f1_std", "auprc_mean", "post_change_far_mean"]]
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
    p.add_argument("--experiments", nargs="+", default=None, help="A (original test), B (sudden drift), C (gradual drift)")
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
