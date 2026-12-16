"""Baselines (DeepLog, LogRobust, NeuralLog, LogFormer) and drift-detector baselines (ADWIN, Page-Hinkley, KSWIN)
on exactly the data, splits, windows and A/B/C scenarios of our method. Same protocol:
TRAIN = fit, VALIDATION = early stopping / model selection + threshold, TEST = scored once.

Run from the project folder (the folder that contains src/, config/ and Drift_Baselines/):
  python Drift_Baselines/run_baselines.py --dataset BGL
  python Drift_Baselines/run_baselines.py --dataset all --methods deeplog logrobust --experiments A B C
  python Drift_Baselines/run_baselines.py --dataset all --drift-only --output-root results_driftdet   # detectors only
"""
from __future__ import annotations

import argparse
import copy
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import encoders as E  # noqa: E402
import bl_models as BM  # noqa: E402
import drift_baselines as DB  # noqa: E402
import features as F  # noqa: E402  (../src/features.py: MiniLM signal for the drift variants)

# Threshold rules for the TEST metrics. The names say how the threshold is picked, not which data are scored:
#   conservative_thr  threshold picked on the VALIDATION split by the conservative F1 rule (main rule, as ours)
#   max_f1_thr        threshold that maximises F1 on the VALIDATION split
#   original          the baseline's own decision rule (argmax p >= 0.5, or DeepLog top-g)
# All metric columns (precision, recall, f1, ...) are computed on TEST. Old names: val_f1_conservative, val_f1.
RULES = ("conservative_thr", "max_f1_thr", "original")


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def softmax_score(logits):
    return torch.softmax(logits.float(), -1)[:, 1]


@torch.no_grad()
def predict_cls(model, X, device, bs=512):
    model.eval()
    out = []
    for s in range(0, len(X), bs):
        out.append(softmax_score(model(torch.as_tensor(X[s:s + bs], device=device))).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def ce_loss_on(model, X, y, device, bs=512):
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for s in range(0, len(X), bs):
            lo = model(torch.as_tensor(X[s:s + bs], device=device))
            tot += float(nn.functional.cross_entropy(lo.float(), torch.as_tensor(y[s:s + bs], device=device),
                                                     reduction="sum"))
            n += len(lo)
    return tot / max(n, 1)


# ----------------------------------------------------------------------------- supervised trainers
def train_logrobust(emb, X, ys, c, seed, device):
    set_seed(seed)
    model = BM.LogRobust(torch.as_tensor(emb), c["hidden"], c["layers"], c["dropout"]).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=c["lr"], momentum=c["momentum"], weight_decay=c["weight_decay"])
    rng = np.random.default_rng(seed)
    y = ys["train"]
    for ep in range(c["epochs"]):           # paper: stop after 10 epochs (final model)
        model.train()
        idx = rng.permutation(len(y))
        tot = 0.0
        for s in range(0, len(idx), c["batch_size"]):
            b = idx[s:s + c["batch_size"]]
            lo = model(torch.as_tensor(X["train"][b], device=device))
            loss = nn.functional.cross_entropy(lo, torch.as_tensor(y[b], device=device))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.detach()) * len(b)
        C.log(f"    logrobust epoch {ep + 1}/{c['epochs']} train loss {tot / len(y):.4f}")
    return model, {"epochs": c["epochs"]}


def train_neurallog(emb, X, ys, c, seed, device):
    set_seed(seed)
    rng = np.random.default_rng(seed)
    y = ys["train"]
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if len(neg) > len(pos):   # mode='balance' (data_loader.balancing): <= 5 normal windows per anomalous one
        neg = rng.permutation(neg)[: len(pos) * c["balance_neg_per_pos"]]
    else:
        pos = rng.permutation(pos)[: len(neg)]
    tr = np.sort(np.r_[pos, neg])
    model = BM.NeuralLog(torch.as_tensor(emb), X["train"].shape[1], c["num_heads"], c["ff_dim"], c["dropout"]).to(device)
    decay = [p for n, p in model.named_parameters() if p.ndim > 1 and "ln" not in n]
    other = [p for n, p in model.named_parameters() if not (p.ndim > 1 and "ln" not in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": c["weight_decay"]},
                             {"params": other, "weight_decay": 0.0}], lr=c["lr"], eps=1e-6)
    steps = c["epochs"] * int(np.ceil(len(tr) / c["batch_size"]))
    warm = int(0.1 * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: (t + 1) / max(warm, 1) if t < warm else max(0.0, (steps - t) / max(steps - warm, 1)))
    micro = int(c.get("micro_batch", c["batch_size"]))
    best, best_state, bad = np.inf, None, 0
    for ep in range(c["epochs"]):
        model.train()
        idx = rng.permutation(tr)
        for s in range(0, len(idx), c["batch_size"]):
            b = idx[s:s + c["batch_size"]]
            opt.zero_grad()
            for m in range(0, len(b), micro):   # gradient accumulation only to fit GPU memory (same update)
                mb = b[m:m + micro]
                lo = model(torch.as_tensor(X["train"][mb], device=device))
                loss = nn.functional.cross_entropy(lo, torch.as_tensor(y[mb], device=device)) * len(mb) / len(b)
                loss.backward()
            opt.step(); sched.step()
        vl = ce_loss_on(model, X["val"], ys["val"], device)
        C.log(f"    neurallog epoch {ep + 1}/{c['epochs']} val loss {vl:.4f}")
        if vl < best:
            best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= c["patience"]:
                break
    model.load_state_dict(best_state)       # restore_best_weights=True
    return model, {"train_windows_after_balance": int(len(tr)), "best_loss_on_validation_split": best}


def _logformer_fit(model, X, y, lr, epochs, c, seed, device, Xv=None, yv=None):
    rng = np.random.default_rng(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr, weight_decay=0)
    spe = int(np.ceil(len(y) / c["batch_size"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=spe)
    crit = nn.BCEWithLogitsLoss()
    eye = torch.eye(2, device=device)
    best, best_state = -1.0, None
    for ep in range(epochs):
        model.train()
        idx = rng.permutation(len(y))
        for s in range(0, len(idx), c["batch_size"]):
            b = idx[s:s + c["batch_size"]]
            lo = model(torch.as_tensor(X[b], device=device))
            loss = crit(lo, eye[torch.as_tensor(y[b], device=device)])
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), c["grad_clip"])
            opt.step(); sched.step()
        if Xv is not None:   # original keeps the epoch with the best TEST F1; we use VALIDATION F1 instead
            pv = predict_cls(model, Xv, device)
            f1 = C.best_f1_threshold(yv, pv, 0.5)[1]
            f1 = -1.0 if np.isnan(f1) else f1
            C.log(f"    logformer tune epoch {ep + 1}/{epochs} val F1 {f1:.4f}")
            if f1 > best:
                best, best_state = f1, copy.deepcopy(model.state_dict())
        else:
            C.log(f"    logformer pre-train epoch {ep + 1}/{epochs} done")
    if best_state is not None:
        model.load_state_dict(best_state)
    return best


def logformer_pretrained(ds, cfg, bcfg, args, device):
    """Pre-train once on the SOURCE dataset's TRAIN split (fixed seed 123, as in the official code); cached."""
    c = bcfg["logformer"]
    src = c["pretrain_source"].get(ds)
    if not src or src == "random":
        return None, "random"
    cache = Path(args.project_root) / "cache_baselines" / f"logformer_pretrain_{src}_{c['window_size']}{'_mock' if args.mock else ''}.pt"
    if cache.exists():
        return torch.load(cache, map_location="cpu"), src
    C.log(f"  LogFormer: pre-training on {src} TRAIN split")
    prep = C.prepare(src, cfg, Path(args.data_root), ["A"], False, splits=["train"])
    emb = E.sentence(prep["vocab"].messages, c["sentence_encoder"], 256, Path(args.project_root) / "cache_baselines",
                     device, 16 if args.mock else None)
    X = C.pad_codes(prep["seqs"]["train"].codes, c["window_size"], "first")
    y = prep["seqs"]["train"].labels.astype(int)
    set_seed(123)
    model = BM.LogFormer(torch.as_tensor(emb), "classifier", c["window_size"], c["num_layers"], c["adapter_size"],
                         c["nhead"], c["dim_feedforward"], c["dropout"]).to(device)
    _logformer_fit(model, X, y, c["pretrain"]["lr"], c["pretrain"]["epochs"], c, 123, device)
    state = {k: v.cpu() for k, v in model.state_dict().items() if not k.startswith(("fc1", "emb"))}
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, cache)
    return state, src


def train_logformer(emb, X, ys, c, seed, device, pre_state):
    set_seed(seed)
    model = BM.LogFormer(torch.as_tensor(emb), "adapter", X["train"].shape[1], c["num_layers"], c["adapter_size"],
                         c["nhead"], c["dim_feedforward"], c["dropout"]).to(device)
    if pre_state is not None:
        r = model.load_state_dict(pre_state, strict=False)
        C.log(f"    loaded pre-trained encoder (missing: {len(r.missing_keys)} adapter/fc/emb tensors)")
    if c["tune"]["mode"] == "adapter":
        model.train_adapter()
    best = _logformer_fit(model, X["train"], ys["train"], c["tune"]["lr"], c["tune"]["epochs"], c, seed, device,
                          X["val"], ys["val"])
    return model, {"best_f1_on_validation_split": best}


# ----------------------------------------------------------------------------- DeepLog
def deeplog_pairs(code_lists, key_of, h, only_known=True):
    """(history, next key, window index) for every position j >= 1; keys 1..K, 0 = padding, K+1 = unseen."""
    H, T, W = [], [], []
    for w, c in enumerate(code_lists):
        k = key_of[np.asarray(c)]
        if len(k) < 2:
            continue
        p = np.r_[np.zeros(h, np.int32), k]
        hist = np.lib.stride_tricks.sliding_window_view(p, h)[1:len(k)]
        H.append(hist); T.append(k[1:]); W.append(np.full(len(k) - 1, w, np.int32))
    if not H:
        return np.zeros((0, h), np.int32), np.zeros(0, np.int32), np.zeros(0, np.int32)
    return np.concatenate(H).astype(np.int32), np.concatenate(T).astype(np.int32), np.concatenate(W)


def train_deeplog(seqs, vocab, ys, c, seed, device):
    set_seed(seed)
    K = int(vocab.seen_in_train.sum())
    key_of = np.full(len(vocab.messages), K + 1, np.int32)
    key_of[np.flatnonzero(vocab.seen_in_train)] = np.arange(1, K + 1)
    h = c["history"]
    norm_tr = [cd for cd, y in zip(seqs["train"].codes, ys["train"]) if y == 0]   # DeepLog trains on normal logs
    Htr, Ttr, _ = deeplog_pairs(norm_tr, key_of, h)
    rng = np.random.default_rng(seed)
    if c.get("max_train_samples") and len(Ttr) > c["max_train_samples"]:
        sel = rng.choice(len(Ttr), c["max_train_samples"], replace=False)
        Htr, Ttr = Htr[sel], Ttr[sel]
    norm_va = [cd for cd, y in zip(seqs["val"].codes, ys["val"]) if y == 0]
    Hva, Tva, _ = deeplog_pairs(norm_va, key_of, h)
    ok = Tva <= K
    Hva, Tva = Hva[ok], Tva[ok]
    model = BM.DeepLog(K, c["hidden"], c["layers"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=c["lr"])
    best, best_state, bad = np.inf, None, 0
    for ep in range(c["max_epochs"]):
        model.train()
        idx = rng.permutation(len(Ttr))
        for s in range(0, len(idx), c["batch_size"]):
            b = idx[s:s + c["batch_size"]]
            lo = model(torch.as_tensor(Htr[b], dtype=torch.long, device=device))
            loss = nn.functional.cross_entropy(lo, torch.as_tensor(Ttr[b] - 1, dtype=torch.long, device=device))
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        vl, n = 0.0, 0
        with torch.no_grad():
            for s in range(0, len(Tva), 4096):
                lo = model(torch.as_tensor(Hva[s:s + 4096], dtype=torch.long, device=device))
                vl += float(nn.functional.cross_entropy(lo, torch.as_tensor(Tva[s:s + 4096] - 1, dtype=torch.long,
                                                                             device=device), reduction="sum"))
                n += len(lo)
        vl = vl / max(n, 1) if n else float(loss)
        C.log(f"    deeplog epoch {ep + 1} next-key val loss {vl:.4f}")
        if vl < best - 1e-6:
            best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= c["patience"]:
                break
    model.load_state_dict(best_state)
    return model, key_of, K, {"train_pairs": int(len(Ttr)), "keys": K, "best_loss_on_validation_split": best, "epochs_run": ep + 1}


@torch.no_grad()
def deeplog_scores(model, code_lists, key_of, K, h, device):
    """Window score = largest rank of an observed next key among the model's predictions, scaled by K+1.
    Unseen key -> rank K+1. Original rule (rank > g) is score >= (g+1)/(K+1)."""
    Hs, Ts, Ws = deeplog_pairs(code_lists, key_of, h)
    rank = np.full(len(Ts), K + 1, np.float64)
    model.eval()
    for s in range(0, len(Ts), 4096):
        t = Ts[s:s + 4096]
        lo = model(torch.as_tensor(Hs[s:s + 4096], dtype=torch.long, device=device))
        known = t <= K
        if known.any():
            tt = torch.as_tensor(t[known] - 1, dtype=torch.long, device=device)
            l2 = lo[torch.as_tensor(known, device=device)]
            r = (l2 > l2.gather(1, tt[:, None])).sum(1) + 1
            rank[s:s + 4096][known] = r.cpu().numpy()
    score = np.zeros(len(code_lists), np.float64)
    np.maximum.at(score, Ws, rank / (K + 1))
    return score


# ----------------------------------------------------------------------------- per dataset
def run_dataset(ds, cfg, bcfg, args):
    root = Path(args.project_root)
    out = root / (args.output_root or bcfg["output_root"]) / ds
    out.mkdir(parents=True, exist_ok=True)
    methods = [] if args.drift_only else (args.methods or bcfg["methods"])
    seeds = args.seeds if args.seeds is not None else bcfg["seeds"]
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    exps = args.experiments or ["A", "B", "C"]
    prep = C.prepare(ds, cfg, Path(args.data_root), exps, "neurallog" in methods, out)
    seqs, vocab, test_keys = prep["seqs"], prep["vocab"], prep["test_keys"]
    C.D.save_json(out / "preflight_audit.json", {"dataset": ds, "audit": prep["audit"], "data": prep["describe"]})
    ys = {k: seqs[k].labels.astype(int) for k in seqs}
    exp_of = {"test": "A", "test_B": "B", "test_C": "C"}
    pos = C.scenario_positions(seqs, prep["manifests"])
    cache = root / "cache_baselines"
    mock = 16 if args.mock else None
    rows = []

    def post_change_far(k, pred):
        if k not in pos:
            return float("nan")
        p, _, end = pos[k]
        sel = (p > end) & (ys[k] == 0)
        return float(pred[sel].mean()) if sel.any() else float("nan")

    def record(method, seed, pv, pts, original_thr, extra):
        rules = {"conservative_thr": C.conservative_threshold(ys["val"], pv, 0.5)[0],
                 "max_f1_thr": C.best_f1_threshold(ys["val"], pv, 0.5)[0], "original": original_thr}
        for k, pt in pts.items():
            e = exp_of[k]
            for rule, thr in rules.items():
                m = C.binary_metrics(ys[k], pt, thr)
                vm = C.binary_metrics(ys["val"], pv, thr)
                rows.append({"dataset": ds, "experiment": e, "method": method, "threshold_rule": rule, "seed": seed,
                             "threshold": thr, **m, "post_change_far": post_change_far(k, (pt >= thr).astype(int)),
                             "f1_on_validation_split": vm["f1"], **extra})
                C.log(f"  -> [{e}] {method} seed={seed} [{rule}]: P={m['precision']:.3f} R={m['recall']:.3f} "
                      f"F1={m['f1']:.3f} AUPRC={m['auprc']:.3f} (thr={thr:.4g})")
            tag = f"{method}_seed{seed}" + ("" if e == "A" else f"_{e}")
            thr_main = rules["conservative_thr"]
            (out / f"classification_report_{tag}.txt").write_text(
                C.report_text(ys[k], pt, thr_main, f"TEST {e} | {ds} | {method} | seed {seed}"))
            pd.DataFrame({"Node_block_id": seqs[k].ids, "label": ys[k], "score": pt,
                          "prediction": (pt >= thr_main).astype(int)}).to_csv(out / f"test_predictions_{tag}.csv", index=False)
        pd.DataFrame({"Node_block_id": seqs["val"].ids, "label": ys["val"], "score": pv}
                     ).to_csv(out / f"val_predictions_{method}_seed{seed}.csv", index=False)
        pd.DataFrame(rows).to_csv(out / "results_per_seed.csv", index=False)

    pred_keys = ["val"] + test_keys

    def run_method(method):
        c = bcfg[method]
        if method == "deeplog":
            for s in seeds:
                model, key_of, K, info = train_deeplog(seqs, vocab, ys, c, s, device)
                sc = {k: deeplog_scores(model, seqs[k].codes, key_of, K, c["history"], device) for k in pred_keys}
                record(method, s, sc["val"], {k: sc[k] for k in test_keys}, (c["top_g"] + 1) / (K + 1) - 1e-12, info)
            return
        if method == "logrobust":
            emb = E.fasttext_tfidf(vocab.messages, vocab.seen_in_train, (HERE / c["word_vectors"]).resolve(),
                                   cache, mock)
            X = {k: C.pad_codes(seqs[k].codes, c["max_len"], "first") for k in pred_keys + ["train"]}
            trainer = lambda s: train_logrobust(emb, X, ys, c, s, device)  # noqa: E731
        elif method == "neurallog":
            cs, cv = prep["cseqs"], prep["cvocab"]
            emb = E.bert_mean(cv.messages, c["bert"], c["bert_batch_size"], cache, device, mock)
            X = {k: C.pad_codes(cs[k].codes, c["max_len"], "last", left_pad=True) for k in pred_keys + ["train"]}
            trainer = lambda s: train_neurallog(emb, X, ys, c, s, device)  # noqa: E731
        elif method == "logformer":
            emb = E.sentence(vocab.messages, c["sentence_encoder"], 256, cache, device, mock)
            pre_state, src = logformer_pretrained(ds, cfg, bcfg, args, device)
            C.log(f"  LogFormer pre-training source: {src}")
            X = {k: C.pad_codes(seqs[k].codes, c["window_size"], "first") for k in pred_keys + ["train"]}
            trainer = lambda s: train_logformer(emb, X, ys, c, s, device, pre_state)  # noqa: E731
        else:
            raise SystemExit(f"unknown baseline {method}")
        for s in seeds:
            t0 = time.time()
            model, info = trainer(s)
            info["train_seconds"] = round(time.time() - t0, 1)
            sc = {k: predict_cls(model, X[k], device) for k in pred_keys}
            record(method, s, sc["val"], {k: sc[k] for k in test_keys}, 0.5, info)   # original: argmax = p >= 0.5
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    failed = {}
    for method in methods:
        C.log(f"--- {method}")
        try:
            run_method(method)
        except Exception as err:  # keep going with the other baselines; the error is logged and saved
            import traceback
            failed[method] = traceback.format_exc()
            C.log(f"!!! {method} FAILED on {ds}:\n{failed[method]}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if failed:
        C.D.save_json(out / "failed_methods.json", failed)

    if rows:
        res = pd.DataFrame(rows)
        metr = ["precision", "recall", "f1", "precision_0", "recall_0", "f1_0", "macro_f1", "fpr", "auroc", "auprc",
                "post_change_far"]
        g = res.groupby(["experiment", "method", "threshold_rule"], sort=False)
        summ = g[metr].agg(["mean", "std"])
        summ.columns = [f"{a}_{b}" for a, b in summ.columns]
        summ.insert(0, "n_seeds", g.size())
        summ.reset_index().to_csv(out / "results_summary.csv", index=False)

    if not args.no_drift and len(test_keys) > 1:
        C.log("--- drift-detector baselines")
        enc = cfg["encoder"]
        memb = F.encode_messages(vocab.messages, "mock" if args.mock else enc["name"], enc["batch_size"],
                                 root / enc["cache_dir"], device)
        near = F.nearest_train_similarity(memb, vocab.seen_in_train)
        dcfg = dict(bcfg["drift"], detectors=args.detectors or bcfg.get("drift_detectors", ["adwin", "page_hinkley", "kswin"]))
        dr = DB.run(prep, near, dcfg, ds)
        pd.DataFrame(dr).to_csv(out / "drift_baselines.csv", index=False)
    elif args.drift_only:
        C.log(f"!!! {ds}: --drift-only needs experiments B and/or C (got {exps}); nothing run")
    C.log(f"done {ds} -> {out}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(HERE / "config_baselines.yaml"))
    p.add_argument("--dataset", required=True, help="BGL | HDFS | TH_1G | SP_150MB_ratio | all")
    p.add_argument("--methods", nargs="+", default=None, help="deeplog logrobust neurallog logformer (default: all)")
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--experiments", nargs="+", default=None, help="default: A B C")
    p.add_argument("--device", default=None)
    p.add_argument("--output-root", default=None)
    p.add_argument("--no-drift", action="store_true", help="skip the ADWIN / Page-Hinkley / KSWIN drift baselines")
    p.add_argument("--drift-only", action="store_true",
                   help="run only the label-free drift detectors (no DeepLog/LogRobust/NeuralLog/LogFormer, no seeds)")
    p.add_argument("--detectors", nargs="+", default=None, help="adwin page_hinkley kswin (default: config)")
    p.add_argument("--mock", action="store_true", help="tiny hashed encoders instead of BERT/FastText (CPU tests only)")
    args = p.parse_args(argv)
    if args.drift_only and args.no_drift:
        p.error("--drift-only and --no-drift exclude each other")
    bcfg = yaml.safe_load(Path(args.config).read_text())
    main_cfg_path = (Path(args.config).resolve().parent / bcfg["main_config"]).resolve()
    cfg = yaml.safe_load(main_cfg_path.read_text())
    args.project_root = str(main_cfg_path.parent.parent)
    args.data_root = str(Path(args.project_root) / cfg["datasets"]["root"])
    torch.set_num_threads(int(cfg["runtime"]["num_threads"]))
    names = list(cfg["datasets"]["entries"]) if args.dataset == "all" else [args.dataset]
    for ds in names:
        run_dataset(ds, cfg, bcfg, args)


if __name__ == "__main__":
    main()
