"""Run all experiments for the credit-card fraud project.

Outputs are written under results/.  The script is deterministic (random_state=42).
"""
from __future__ import annotations

import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_curve

from src.data import clean_data, load_raw, make_xy, temporal_masks
from src.focal import FocalLogisticRegression
from src.metrics import (
    binary_metrics,
    cost_at_threshold,
    ece,
    precision_at_recall,
    recall_at_fpr,
)

warnings.filterwarnings("ignore")
RESULTS = "results"
os.makedirs(RESULTS, exist_ok=True)
RNG = 42


def save_json(obj, name):
    with open(os.path.join(RESULTS, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=float)


def fit_platt(p_val, y_val):
    """Platt scaling on the logit of validation scores."""
    p = np.clip(np.asarray(p_val, dtype=float), 1e-12, 1 - 1e-12)
    z = np.log(p / (1 - p)).reshape(-1, 1)
    cal = LogisticRegression(C=1e4, solver="lbfgs", max_iter=1000)
    cal.fit(z, y_val)
    return cal


def apply_platt(cal, p):
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    z = np.log(p / (1 - p)).reshape(-1, 1)
    return cal.predict_proba(z)[:, 1]


def fit_isotonic(p_val, y_val):
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(np.asarray(p_val, dtype=float), np.asarray(y_val, dtype=float))
    return iso


def evaluate_scores(y, p, amount, threshold=0.5):
    m = binary_metrics(y, p, threshold=threshold)
    m["recall_at_1fpr"] = recall_at_fpr(y, p, 0.01)
    m["precision_at_80recall"] = precision_at_recall(y, p, 0.8)
    m["cost_at_0.5"] = cost_at_threshold(y, p, amount, 0.5)["cost_per_1000"]
    return m


def main():
    t0 = time.time()
    print("[1/9] loading data ...", flush=True)
    raw = load_raw()
    summary = {
        "raw_rows": int(len(raw)),
        "raw_frauds": int(raw["Class"].sum()),
        "raw_duplicates": int(raw.duplicated().sum()),
        "raw_duplicate_frauds": int(raw[raw["Class"] == 1].duplicated().sum()),
        "missing_values": int(raw.isna().sum().sum()),
        "time_min_seconds": float(raw["Time"].min()),
        "time_max_seconds": float(raw["Time"].max()),
        "amount_mean_legit": float(raw.loc[raw.Class == 0, "Amount"].mean()),
        "amount_mean_fraud": float(raw.loc[raw.Class == 1, "Amount"].mean()),
        "amount_median_legit": float(raw.loc[raw.Class == 0, "Amount"].median()),
        "amount_median_fraud": float(raw.loc[raw.Class == 1, "Amount"].median()),
    }

    df = clean_data(raw, drop_duplicates=True)
    summary.update({
        "clean_rows": int(len(df)),
        "clean_frauds": int(df["Class"].sum()),
        "clean_fraud_rate": float(df["Class"].mean()),
        "imbalance_ratio": float((df.Class == 0).sum() / (df.Class == 1).sum()),
    })
    df["day"] = (df["Time"] // 86400).astype(int)
    summary["day_counts"] = {
        str(k): {"rows": int(v["rows"]), "frauds": int(v["frauds"])}
        for k, v in df.groupby("day").agg(rows=("Class", "size"), frauds=("Class", "sum")).iterrows()
    }
    # hourly fraud table for EDA
    hourly = df.groupby("hour").agg(rows=("Class", "size"), frauds=("Class", "sum")).reset_index()
    hourly.to_csv(os.path.join(RESULTS, "hourly_stats.csv"), index=False)

    # ---------- random 60/20/20 split ----------
    print("[2/9] random split + validation tuning ...", flush=True)
    y_all = df["Class"].to_numpy()
    idx = np.arange(len(df))
    tr_idx, tmp_idx = train_test_split(idx, test_size=0.4, stratify=y_all, random_state=RNG)
    va_idx, te_idx = train_test_split(tmp_idx, test_size=0.5, stratify=y_all[tmp_idx], random_state=RNG)
    train_df, val_df, test_df = df.iloc[tr_idx], df.iloc[va_idx], df.iloc[te_idx]
    summary["split"] = {
        "train": {"rows": int(len(train_df)), "frauds": int(train_df.Class.sum())},
        "val": {"rows": int(len(val_df)), "frauds": int(val_df.Class.sum())},
        "test": {"rows": int(len(test_df)), "frauds": int(test_df.Class.sum())},
    }
    Xtr, ytr, feat_cols = make_xy(train_df, "full")
    Xva, yva, _ = make_xy(val_df, "full")
    Xte, yte, _ = make_xy(test_df, "full")
    amount_te = test_df["Amount"].to_numpy()

    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xva_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xva), scaler.transform(Xte)

    # positive-class weight chosen on validation AP
    weight_grid = [1, 3, 5, 10, 20, 50]
    w_rows = []
    best_w, best_ap = None, -1
    for w in weight_grid:
        h = HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
            min_samples_leaf=20, l2_regularization=1.0,
            early_stopping=False, random_state=RNG,
        )
        h.fit(Xtr, ytr, sample_weight=np.where(ytr == 1, w, 1.0))
        p = h.predict_proba(Xva)[:, 1]
        ap = average_precision_score(yva, p)
        w_rows.append({"weight": w, "val_ap": float(ap), "val_roc_auc": float(roc_auc_score(yva, p))})
        if ap > best_ap:
            best_w, best_ap = w, ap
    pd.DataFrame(w_rows).to_csv(os.path.join(RESULTS, "weight_tuning.csv"), index=False)
    summary["selected_positive_weight"] = best_w
    print("  selected weight:", best_w, "val AP", round(best_ap, 4), flush=True)

    # fit final HGB on train; use the tuned weight
    hgb = HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
        min_samples_leaf=20, l2_regularization=1.0,
        early_stopping=False, random_state=RNG,
    )
    hgb.fit(Xtr, ytr, sample_weight=np.where(ytr == 1, best_w, 1.0))
    p_hgb_va = hgb.predict_proba(Xva)[:, 1]
    p_hgb_te = hgb.predict_proba(Xte)[:, 1]

    # ---------- data-level comparison with logistic regression ----------
    print("[3/9] data-level comparison ...", flush=True)
    from imblearn.over_sampling import RandomOverSampler, SMOTE
    from imblearn.under_sampling import RandomUnderSampler

    data_rows = []

    def run_lr(method, X_fit, y_fit, class_weight=None, note=""):
        clf = LogisticRegression(max_iter=2000, class_weight=class_weight, solver="lbfgs")
        clf.fit(X_fit, y_fit)
        p = clf.predict_proba(Xte_s)[:, 1]
        m = evaluate_scores(yte, p, amount_te)
        data_rows.append({
            "method": method,
            "note": note,
            "ap": m["ap"], "roc_auc": m["roc_auc"], "brier": m["brier"],
            "ece": m["ece"], "precision": m["precision"], "recall": m["recall"],
            "f1": m["f1"], "accuracy": m["accuracy"],
            "recall_at_1fpr": m["recall_at_1fpr"],
            "precision_at_80recall": m["precision_at_80recall"],
            "alert_rate": m["alert_rate"],
            "cost_at_0.5": m["cost_at_0.5"],
        })

    run_lr("none", Xtr_s, ytr)
    for w in [5, 20]:
        run_lr(f"class_weight_{w}", Xtr_s, ytr, class_weight={0: 1, 1: w})
    run_lr("class_weight_balanced", Xtr_s, ytr, class_weight="balanced")
    rus = RandomUnderSampler(sampling_strategy=0.1, random_state=RNG)
    Xr, yr = rus.fit_resample(Xtr_s, ytr)
    run_lr("random_undersampling_1:10", Xr, yr, note=f"n={len(yr)}")
    sm = SMOTE(sampling_strategy=0.05, random_state=RNG)
    Xs, ys = sm.fit_resample(Xtr_s, ytr)
    run_lr("smote_5pct", Xs, ys, note=f"n={len(ys)}")
    ro = RandomOverSampler(sampling_strategy=0.05, random_state=RNG)
    Xo, yo = ro.fit_resample(Xtr_s, ytr)
    run_lr("random_oversampling_5pct", Xo, yo, note=f"n={len(yo)}")
    pd.DataFrame(data_rows).to_csv(os.path.join(RESULTS, "data_level_lr.csv"), index=False)

    # ---------- focal-loss logistic regression ----------
    print("[4/9] focal loss grid ...", flush=True)
    focal_rows = []
    for alpha in [0.25, 0.5, 0.75, 0.9]:
        for gamma in [1.0, 2.0, 3.0]:
            fl = FocalLogisticRegression(alpha=alpha, gamma=gamma, l2=1e-4, max_iter=250)
            fl.fit(Xtr_s.astype(np.float64), ytr)
            pv = fl.predict_proba(Xva_s)[:, 1]
            focal_rows.append({
                "alpha": alpha, "gamma": gamma,
                "val_ap": float(average_precision_score(yva, pv)),
                "val_roc_auc": float(roc_auc_score(yva, pv)),
                "val_brier": float(np.mean((pv - yva) ** 2)),
                "val_ece": ece(yva, pv),
                "converged": bool(fl.optimizer_result_.success),
                "nit": int(fl.optimizer_result_.nit),
            })
            print(f"  focal alpha={alpha} gamma={gamma} valAP={focal_rows[-1]['val_ap']:.4f} nit={focal_rows[-1]['nit']}", flush=True)
    focal_df = pd.DataFrame(focal_rows).sort_values("val_ap", ascending=False)
    focal_df.to_csv(os.path.join(RESULTS, "focal_grid.csv"), index=False)
    best_focal = focal_df.iloc[0].to_dict()
    fl = FocalLogisticRegression(alpha=float(best_focal["alpha"]), gamma=float(best_focal["gamma"]), l2=1e-4, max_iter=250)
    fl.fit(Xtr_s.astype(np.float64), ytr)
    p_fl_va = fl.predict_proba(Xva_s)[:, 1]
    p_fl_te = fl.predict_proba(Xte_s)[:, 1]
    summary["focal_best"] = {
        "alpha": float(best_focal["alpha"]), "gamma": float(best_focal["gamma"]),
        "val_ap": float(best_focal["val_ap"]),
    }
    focal_test = evaluate_scores(yte, p_fl_te, amount_te)
    focal_test["alpha"] = float(best_focal["alpha"])
    focal_test["gamma"] = float(best_focal["gamma"])
    pd.DataFrame([focal_test]).to_csv(os.path.join(RESULTS, "focal_test.csv"), index=False)

    # ---------- calibration ----------
    print("[5/9] calibration ...", flush=True)
    # weighted LR baseline for comparison
    lr = LogisticRegression(max_iter=2000, class_weight={0: 1, 1: 20}, solver="lbfgs")
    lr.fit(Xtr_s, ytr)
    p_lr_va = lr.predict_proba(Xva_s)[:, 1]
    p_lr_te = lr.predict_proba(Xte_s)[:, 1]

    cal_rows = []
    def add_cal(name, p_va, p_te, yv=yva, yt=yte):
        cal = fit_platt(p_va, yv)
        p_te_platt = apply_platt(cal, p_te)
        iso = fit_isotonic(p_va, yv)
        p_te_iso = iso.predict(p_te)
        for method, p in [("raw", p_te), ("platt", p_te_platt), ("isotonic", p_te_iso)]:
            cal_rows.append({
                "model": name, "calibrator": method,
                "ap": float(average_precision_score(yt, p)),
                "roc_auc": float(roc_auc_score(yt, p)),
                "brier": float(np.mean((p - yt) ** 2)),
                "log_loss": float(log_loss(yt, np.clip(p, 1e-15, 1 - 1e-15))),
                "ece": ece(yt, p),
            })
        return p_te_platt, p_te_iso

    p_hgb_platt, p_hgb_iso = add_cal("HistGradientBoosting", p_hgb_va, p_hgb_te)
    p_lr_platt, p_lr_iso = add_cal("LogisticRegression", p_lr_va, p_lr_te)
    p_fl_platt, p_fl_iso = add_cal("FocalLogistic", p_fl_va, p_fl_te)
    pd.DataFrame(cal_rows).to_csv(os.path.join(RESULTS, "calibration.csv"), index=False)

    # ---------- threshold strategies ----------
    print("[6/9] threshold decision analysis ...", flush=True)
    # pick best calibrated HGB version on validation Brier
    cand = []
    for name, pv in [("raw", p_hgb_va), ("platt", apply_platt(fit_platt(p_hgb_va, yva), p_hgb_va)),
                     ("isotonic", fit_isotonic(p_hgb_va, yva).predict(p_hgb_va))]:
        cand.append((name, pv))
    # use calibration fitted on validation itself for validation scores (in-sample); report notes this
    # choose isotonic because it is monotone and improves ECE; for test use p_hgb_iso
    pv = p_hgb_iso if False else p_hgb_va
    # We will calibrate the validation scores with the same calibrator (in-sample) only for
    # selecting a threshold; the test scores use the fitted calibrator.
    iso = fit_isotonic(p_hgb_va, yva)
    # out-of-fold style: 2-fold cross-fitting for validation calibrated scores
    rng = np.random.RandomState(RNG)
    perm = rng.permutation(len(yva))
    pv_cal = np.zeros_like(p_hgb_va)
    for fold in range(2):
        cal_mask = np.zeros(len(yva), dtype=bool)
        cal_mask[perm[fold::2]] = True
        fit_mask = ~cal_mask
        iso_f = fit_isotonic(p_hgb_va[fit_mask], yva[fit_mask])
        pv_cal[cal_mask] = iso_f.predict(p_hgb_va[cal_mask])
    # final calibrator for test uses all validation data
    iso_full = fit_isotonic(p_hgb_va, yva)
    pt_cal = iso_full.predict(p_hgb_te)
    pv_raw, pt_raw = p_hgb_va, p_hgb_te
    pv_platt = apply_platt(fit_platt(p_hgb_va, yva), p_hgb_va)
    pt_platt = p_hgb_platt

    def best_f1_threshold(y, p):
        precision, recall, thr = precision_recall_curve(y, p)
        f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
        j = int(np.argmax(f1[:-1]))
        return float(thr[j])

    def best_cost_threshold(y, p, amount, c_fp=1.0, c_fn=100.0):
        # scan thresholds at candidate probability quantiles plus a fine grid
        cand = np.unique(np.r_[np.linspace(0, 1, 1001), np.quantile(p, np.linspace(0, 1, 501))])
        best_t, best_c = 0.5, np.inf
        for t in cand:
            c = cost_at_threshold(y, p, amount, t, c_fp, c_fn)["total_cost"]
            if c < best_c:
                best_c, best_t = c, t
        return float(best_t), float(best_c)

    def topk_threshold(p, frac):
        return float(np.quantile(p, 1.0 - frac))

    strategies = [
        ("fixed_0.5", 0.5, 0.5, "raw"),
        ("f1_optimal", best_f1_threshold(yva, pv_raw), best_f1_threshold(yva, pv_raw), "raw"),
        ("cost_optimal_raw", best_cost_threshold(yva, pv_raw, val_df["Amount"].to_numpy())[0],
         best_cost_threshold(yva, pv_raw, val_df["Amount"].to_numpy())[0], "raw"),
        ("cost_optimal_calibrated", best_cost_threshold(yva, pv_cal, val_df["Amount"].to_numpy())[0],
         best_cost_threshold(yva, pv_cal, val_df["Amount"].to_numpy())[0], "calibrated"),
        ("theory_threshold_1/101", 1 / 101, 1 / 101, "calibrated"),
        ("top_0.5pct_review", topk_threshold(pv_cal, 0.005), topk_threshold(pv_cal, 0.005), "calibrated"),
        ("top_1pct_review", topk_threshold(pv_cal, 0.01), topk_threshold(pv_cal, 0.01), "calibrated"),
    ]
    thr_rows = []
    for name, t_raw, t_cal, use in strategies:
        if name in ("fixed_0.5", "f1_optimal", "cost_optimal_raw"):
            r = cost_at_threshold(yte, pt_raw, amount_te, t_raw)
            r["score_type"] = "raw"
        else:
            r = cost_at_threshold(yte, pt_cal, amount_te, t_cal)
            r["score_type"] = "calibrated"
        r["strategy"] = name
        r["threshold"] = t_raw if use != "calibrated" else t_cal
        thr_rows.append(r)
    # oracle threshold on test (for reference only)
    oracle_t, oracle_c = best_cost_threshold(yte, pt_raw, amount_te)
    oracle = cost_at_threshold(yte, pt_raw, amount_te, oracle_t)
    oracle["strategy"] = "oracle_test_raw"
    oracle["score_type"] = "raw"
    thr_rows.append(oracle)
    thr_df = pd.DataFrame(thr_rows)
    thr_df.to_csv(os.path.join(RESULTS, "threshold_strategies.csv"), index=False)
    summary["oracle_test_cost_threshold"] = oracle_t
    summary["oracle_test_cost_per_1000"] = oracle_c / len(yte) * 1000

    # calibration effect on threshold transfer: compare raw vs calibrated transfer gap
    t_raw_transfer = best_cost_threshold(yva, pv_raw, val_df["Amount"].to_numpy())[0]
    t_cal_transfer = best_cost_threshold(yva, pv_cal, val_df["Amount"].to_numpy())[0]
    transfer = {
        "raw_transferred_threshold": t_raw_transfer,
        "raw_test_cost_per_1000": cost_at_threshold(yte, pt_raw, amount_te, t_raw_transfer)["cost_per_1000"],
        "calibrated_transferred_threshold": t_cal_transfer,
        "calibrated_test_cost_per_1000": cost_at_threshold(yte, pt_cal, amount_te, t_cal_transfer)["cost_per_1000"],
        "oracle_test_cost_per_1000": oracle_c / len(yte) * 1000,
    }
    summary["threshold_transfer"] = transfer

    # ---------- 5-fold CV model comparison ----------
    print("[7/9] 5-fold CV model comparison (this takes a few minutes) ...", flush=True)
    X_all, y_all, _ = make_xy(df, "full")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RNG)
    cv_rows = []
    for fold, (itr, ite) in enumerate(skf.split(X_all, y_all), 1):
        Xf_tr, Xf_te = X_all[itr], X_all[ite]
        yf_tr, yf_te = y_all[itr], y_all[ite]
        sf = StandardScaler().fit(Xf_tr)
        Xf_tr_s, Xf_te_s = sf.transform(Xf_tr), sf.transform(Xf_te)
        models = {
            "LR": lambda: LogisticRegression(max_iter=2000, solver="lbfgs"),
            "LR_weighted": lambda: LogisticRegression(max_iter=2000, solver="lbfgs", class_weight={0: 1, 1: 20}),
            "RF": lambda: RandomForestClassifier(n_estimators=200, max_depth=16, min_samples_leaf=3, n_jobs=-1, random_state=RNG),
            "RF_balanced": lambda: RandomForestClassifier(n_estimators=200, max_depth=16, min_samples_leaf=3, n_jobs=-1, random_state=RNG, class_weight="balanced_subsample"),
            "HGB": lambda: HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, early_stopping=False, random_state=RNG),
            "HGB_weighted": lambda: HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, early_stopping=False, random_state=RNG),
        }
        for name, factory in models.items():
            t = time.time()
            clf = factory()
            if name.startswith("LR"):
                clf.fit(Xf_tr_s, yf_tr)
                p = clf.predict_proba(Xf_te_s)[:, 1]
            elif name == "HGB_weighted":
                # fixed w=20 for the weighted-vs-unweighted comparison in CV;
                # the validation-selected weight (best_w) is used for the main model.
                clf.fit(Xf_tr, yf_tr, sample_weight=np.where(yf_tr == 1, 20, 1.0))
                p = clf.predict_proba(Xf_te)[:, 1]
            else:
                clf.fit(Xf_tr, yf_tr)
                p = clf.predict_proba(Xf_te)[:, 1]
            cv_rows.append({
                "fold": fold, "model": name,
                "ap": float(average_precision_score(yf_te, p)),
                "roc_auc": float(roc_auc_score(yf_te, p)),
                "time": float(time.time() - t),
            })
            print(f"  fold {fold} {name} AP={cv_rows[-1]['ap']:.4f} ({cv_rows[-1]['time']:.1f}s)", flush=True)
        # unsupervised isolation forest
        t = time.time()
        iso_clf = IsolationForest(n_estimators=200, max_samples=256, n_jobs=-1, random_state=RNG)
        iso_clf.fit(Xf_tr)
        p = -iso_clf.score_samples(Xf_te)
        cv_rows.append({"fold": fold, "model": "IsolationForest", "ap": float(average_precision_score(yf_te, p)),
                        "roc_auc": float(roc_auc_score(yf_te, p)), "time": float(time.time() - t)})
        print(f"  fold {fold} IsolationForest AP={cv_rows[-1]['ap']:.4f} ({cv_rows[-1]['time']:.1f}s)", flush=True)
    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(os.path.join(RESULTS, "cv_results.csv"), index=False)

    # ---------- temporal split ----------
    print("[8/9] temporal split ...", flush=True)
    mtr, mva, mte = temporal_masks(df)
    tr_t, va_t, te_t = df[mtr], df[mva], df[mte]
    Xtr_t, ytr_t, _ = make_xy(tr_t, "full")
    Xva_t, yva_t, _ = make_xy(va_t, "full")
    Xte_t, yte_t, _ = make_xy(te_t, "full")
    sc_t = StandardScaler().fit(Xtr_t)
    Xtr_ts, Xva_ts, Xte_ts = sc_t.transform(Xtr_t), sc_t.transform(Xva_t), sc_t.transform(Xte_t)
    hgb_t = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                           min_samples_leaf=20, l2_regularization=1.0,
                                           early_stopping=False, random_state=RNG)
    hgb_t.fit(Xtr_t, ytr_t, sample_weight=np.where(ytr_t == 1, best_w, 1.0))
    pv_t = hgb_t.predict_proba(Xva_t)[:, 1]
    pt_t = hgb_t.predict_proba(Xte_t)[:, 1]
    iso_t = fit_isotonic(pv_t, yva_t)
    pt_t_cal = iso_t.predict(pt_t)
    lr_t = LogisticRegression(max_iter=2000, class_weight={0: 1, 1: 20}, solver="lbfgs")
    lr_t.fit(Xtr_ts, ytr_t)
    pv_lrt = lr_t.predict_proba(Xva_ts)[:, 1]
    pt_lrt = lr_t.predict_proba(Xte_ts)[:, 1]
    temporal_rows = []
    for name, pv_, pt_, yv_, yt_ in [
        ("HGB_raw", pv_t, pt_t, yva_t, yte_t),
        ("HGB_isotonic", pv_t, pt_t_cal, yva_t, yte_t),
        ("LR_weighted", pv_lrt, pt_lrt, yva_t, yte_t),
    ]:
        m = evaluate_scores(yt_, pt_, te_t["Amount"].to_numpy())
        m.update({"model": name, "val_ap": float(average_precision_score(yv_, pv_))})
        temporal_rows.append(m)
    pd.DataFrame(temporal_rows).to_csv(os.path.join(RESULTS, "temporal.csv"), index=False)

    # ---------- ablations ----------
    print("[9/9] ablations, SHAP, bootstrap ...", flush=True)
    abl_rows = []
    for fs in ["v", "v_amount", "full"]:
        Xa, ya, _ = make_xy(train_df, fs)
        Xva_a, _, _ = make_xy(val_df, fs)
        Xte_a, _, _ = make_xy(test_df, fs)
        h = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                           min_samples_leaf=20, l2_regularization=1.0,
                                           early_stopping=False, random_state=RNG)
        h.fit(Xa, ya, sample_weight=np.where(ya == 1, best_w, 1.0))
        pv_a, pt_a = h.predict_proba(Xva_a)[:, 1], h.predict_proba(Xte_a)[:, 1]
        abl_rows.append({
            "feature_set": fs, "n_features": Xa.shape[1],
            "val_ap": float(average_precision_score(yva, pv_a)),
            "val_roc_auc": float(roc_auc_score(yva, pv_a)),
            "test_ap": float(average_precision_score(yte, pt_a)),
            "test_roc_auc": float(roc_auc_score(yte, pt_a)),
        })
    pd.DataFrame(abl_rows).to_csv(os.path.join(RESULTS, "feature_ablation.csv"), index=False)

    # duplicate ablation: keep duplicates, same 60/20/20 protocol
    raw2 = raw.copy()
    raw2["Class"] = raw2["Class"].astype(int)
    from src.data import add_features
    raw2 = add_features(raw2).reset_index(drop=True)
    y2 = raw2["Class"].to_numpy()
    idx2 = np.arange(len(raw2))
    tr2, tmp2 = train_test_split(idx2, test_size=0.4, stratify=y2, random_state=RNG)
    va2, te2 = train_test_split(tmp2, test_size=0.5, stratify=y2[tmp2], random_state=RNG)
    dtr, dva, dte = raw2.iloc[tr2], raw2.iloc[va2], raw2.iloc[te2]
    Xdtr, ydtr, _ = make_xy(dtr, "full")
    Xdte, ydte, _ = make_xy(dte, "full")
    hd = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                        min_samples_leaf=20, l2_regularization=1.0,
                                        early_stopping=False, random_state=RNG)
    hd.fit(Xdtr, ydtr, sample_weight=np.where(ydtr == 1, best_w, 1.0))
    pd_ = hd.predict_proba(Xdte)[:, 1]
    # how many test rows have a feature-identical row in training?
    key_cols = [c for c in raw2.columns if c not in ("Class", "hour", "hour_sin", "hour_cos")]
    # use original raw feature columns (Time, V*, Amount) for duplicate overlap
    key_cols = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
    train_keys = set(map(tuple, dtr[key_cols].to_numpy()))
    overlap = sum(tuple(r) in train_keys for r in dte[key_cols].to_numpy())
    dup_abl = {
        "keep_duplicates": {
            "train_rows": int(len(dtr)), "train_frauds": int(dtr.Class.sum()),
            "test_rows": int(len(dte)), "test_frauds": int(dte.Class.sum()),
            "test_ap": float(average_precision_score(ydte, pd_)),
            "test_roc_auc": float(roc_auc_score(ydte, pd_)),
            "test_rows_feature_identical_to_train": int(overlap),
            "overlap_rate": float(overlap / len(dte)),
        },
        "drop_duplicates": summary["split"] | {"test_ap": float(average_precision_score(yte, p_hgb_te)),
                                               "test_roc_auc": float(roc_auc_score(yte, p_hgb_te))},
    }
    save_json(dup_abl, "duplicate_ablation.json")

    # save predictions for figures/error analysis
    def save_preds(path, y, p_raw, p_cal, dframe):
        out = pd.DataFrame({
            "y": y, "p_raw": p_raw, "p_cal": p_cal,
            "Amount": dframe["Amount"].to_numpy(),
            "Time": dframe["Time"].to_numpy(),
            "hour": dframe["hour"].to_numpy(),
        })
        out.to_csv(path, index=False)

    save_preds(os.path.join(RESULTS, "val_predictions.csv"), yva, pv_raw, pv_cal, val_df)
    save_preds(os.path.join(RESULTS, "test_predictions.csv"), yte, pt_raw, pt_cal, test_df)

    # SHAP on a stratified sample of the test set (all frauds + random negatives)
    import shap
    test_with_p = test_df.copy()
    test_with_p["p_raw"] = pt_raw
    fraud_idx = test_with_p.index[test_with_p.Class == 1].to_numpy()
    neg_idx = test_with_p.index[test_with_p.Class == 0].to_numpy()
    rng = np.random.RandomState(RNG)
    neg_sample = rng.choice(neg_idx, size=min(1905, len(neg_idx)), replace=False)
    sample_idx = np.concatenate([fraud_idx, neg_sample])
    X_sample = test_with_p.loc[sample_idx, feat_cols]
    explainer = shap.TreeExplainer(hgb)
    shap_values = explainer.shap_values(X_sample)
    np.save(os.path.join(RESULTS, "shap_values.npy"), shap_values)
    with open(os.path.join(RESULTS, "shap_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"n": int(len(sample_idx)), "n_frauds": int(len(fraud_idx)),
                   "features": feat_cols,
                   "sample_index": [int(i) for i in sample_idx]}, f, ensure_ascii=False, indent=2)

    # bootstrap CI for test AP/AUC
    print("  bootstrap ...", flush=True)
    rng = np.random.RandomState(RNG)
    aps, aucs = [], []
    for _ in range(300):
        ii = rng.randint(0, len(yte), len(yte))
        if yte[ii].sum() == 0:
            continue
        aps.append(average_precision_score(yte[ii], pt_raw[ii]))
        aucs.append(roc_auc_score(yte[ii], pt_raw[ii]))
    summary["test_bootstrap"] = {
        "n_resamples": len(aps),
        "ap_mean": float(np.mean(aps)), "ap_ci95": [float(np.percentile(aps, 2.5)), float(np.percentile(aps, 97.5))],
        "auc_mean": float(np.mean(aucs)), "auc_ci95": [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))],
    }

    # final test metrics
    final = evaluate_scores(yte, pt_raw, amount_te)
    final["model"] = "HGB_w1"
    pd.DataFrame([final]).to_csv(os.path.join(RESULTS, "final_test_metrics.csv"), index=False)
    summary["final_test"] = final
    summary["selected_positive_weight"] = best_w
    summary["focal_test"] = focal_test
    summary["runtime_seconds"] = float(time.time() - t0)
    save_json(summary, "summary.json")
    print("done in", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
