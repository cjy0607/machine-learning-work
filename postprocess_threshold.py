"""Recompute decision analysis with Platt calibration (main) and tail calibration diagnostics."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

RNG = 42


def fit_platt(p, y):
    eps = 1e-12
    p = np.clip(p, eps, 1 - eps)
    z = np.log(p / (1 - p)).reshape(-1, 1)
    return LogisticRegression(C=1e4, max_iter=1000).fit(z, y)


def apply_platt(cal, p):
    eps = 1e-12
    p = np.clip(p, eps, 1 - eps)
    z = np.log(p / (1 - p)).reshape(-1, 1)
    return cal.predict_proba(z)[:, 1]


def crossfit_platt(p, y, seed=RNG):
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(y))
    out = np.zeros_like(p, dtype=float)
    for fold in range(2):
        mask = np.zeros(len(y), dtype=bool)
        mask[perm[fold::2]] = True
        cal = fit_platt(p[~mask], y[~mask])
        out[mask] = apply_platt(cal, p[mask])
    return out


def crossfit_iso(p, y, seed=RNG):
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(y))
    out = np.zeros_like(p, dtype=float)
    for fold in range(2):
        mask = np.zeros(len(y), dtype=bool)
        mask[perm[fold::2]] = True
        iso = IsotonicRegression(out_of_bounds="clip").fit(p[~mask], y[~mask])
        out[mask] = iso.predict(p[mask])
    return out


def cost(y, p, amount, t, c_fp=1.0, c_fn=100.0):
    pred = p >= t
    tp = int(((pred) & (y == 1)).sum()); fp = int(((pred) & (y == 0)).sum())
    fn = int(((~pred) & (y == 1)).sum()); tn = int(((~pred) & (y == 0)).sum())
    total = c_fp * fp + c_fn * fn
    amt = amount[y == 1].sum()
    captured = amount[(pred) & (y == 1)].sum()
    return {
        "threshold": float(t), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "alert_rate": float(pred.mean()),
        "cost_per_1000": float(total / len(y) * 1000),
        "total_cost": float(total),
        "fraud_amount_captured": float(captured),
        "fraud_amount_capture_rate": float(captured / amt) if amt else 0.0,
    }


def best_f1_threshold(y, p):
    from sklearn.metrics import precision_recall_curve
    precision, recall, thr = precision_recall_curve(y, p)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thr[int(np.argmax(f1[:-1]))])


def best_cost_threshold(y, p, amount, c_fp=1.0, c_fn=100.0):
    cand = np.unique(np.r_[np.linspace(0, 1, 1001), np.quantile(p, np.linspace(0, 1, 501))])
    rows = [(t, float(cost(y, p, amount, t, c_fp, c_fn)["total_cost"])) for t in cand]
    best = min(c for _, c in rows)
    # tie-break: choose the largest threshold that attains the minimum cost
    best_t = max(t for t, c in rows if c <= best + 1e-9)
    return float(best_t), float(best)


def main():
    va = pd.read_csv("results/val_predictions.csv")
    te = pd.read_csv("results/test_predictions.csv")
    yv, pv, amv = va.y.to_numpy(), va.p_raw.to_numpy(), va.Amount.to_numpy()
    yt, pt, amt = te.y.to_numpy(), te.p_raw.to_numpy(), te.Amount.to_numpy()

    platt_v = crossfit_platt(pv, yv)
    platt_t = apply_platt(fit_platt(pv, yv), pt)
    iso_v = crossfit_iso(pv, yv)
    iso_t = IsotonicRegression(out_of_bounds="clip").fit(pv, yv).predict(pt)

    va["p_platt"], va["p_iso"], va["p_cal"] = platt_v, iso_v, platt_v
    te["p_platt"], te["p_iso"], te["p_cal"] = platt_t, iso_t, platt_t
    va.to_csv("results/val_predictions.csv", index=False)
    te.to_csv("results/test_predictions.csv", index=False)

    strategies = []
    def add(name, t, scores, score_type, y=yt, amount=amt):
        p_use = pt if scores is None else scores
        r = cost(y, p_use, amount, t)
        r["strategy"] = name; r["score_type"] = score_type
        strategies.append(r)

    add("fixed_0.5", 0.5, pt, "raw")
    add("f1_optimal", best_f1_threshold(yv, pv), pt, "raw")
    add("cost_optimal_raw", best_cost_threshold(yv, pv, amv)[0], pt, "raw")
    t_cal = best_cost_threshold(yv, platt_v, amv)[0]
    add("cost_optimal_calibrated", t_cal, platt_t, "calibrated")
    add("theory_threshold_1/101", 1 / 101, platt_t, "calibrated")
    add("top_0.5pct_review", float(np.quantile(platt_v, 0.995)), platt_t, "calibrated")
    add("top_1pct_review", float(np.quantile(platt_v, 0.99)), platt_t, "calibrated")
    oracle_t, oracle_c = best_cost_threshold(yt, pt, amt)
    r = cost(yt, pt, amt, oracle_t); r["strategy"] = "oracle_test_raw"; r["score_type"] = "raw"
    strategies.append(r)
    pd.DataFrame(strategies).to_csv("results/threshold_strategies.csv", index=False)

    with open("results/summary.json", encoding="utf-8") as f:
        summary = json.load(f)

    t_raw = best_cost_threshold(yv, pv, amv)[0]
    transfer = {
        "raw_transferred_threshold": float(t_raw),
        "raw_test_cost_per_1000": cost(yt, pt, amt, t_raw)["cost_per_1000"],
        "platt_transferred_threshold": float(t_cal),
        "platt_test_cost_per_1000": cost(yt, platt_t, amt, t_cal)["cost_per_1000"],
        "isotonic_transferred_threshold": float(best_cost_threshold(yv, iso_v, amv)[0]),
        "isotonic_test_cost_per_1000": cost(yt, iso_t, amt, best_cost_threshold(yv, iso_v, amv)[0])["cost_per_1000"],
        "oracle_test_cost_per_1000": float(oracle_c / len(yt) * 1000),
        "theory_test_cost_per_1000": cost(yt, platt_t, amt, 1 / 101)["cost_per_1000"],
    }
    summary["threshold_transfer"] = transfer
    summary["oracle_test_cost_threshold"] = float(oracle_t)
    summary["oracle_test_cost_per_1000"] = float(oracle_c / len(yt) * 1000)
    summary["main_calibrator"] = "platt"
    summary["selected_positive_weight"] = int(summary.get("selected_positive_weight", 1))
    with open("results/summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=float)

    # tail calibration: at a given review budget, compare mean predicted risk with observed fraud rate
    tails = []
    for k in [0.001, 0.002, 0.005, 0.01, 0.02, 0.05]:
        for name, pv_, pt_ in [("raw", pv, pt), ("platt", platt_v, platt_t), ("isotonic", iso_v, iso_t)]:
            t = float(np.quantile(pv_, 1 - k))
            pred = pt_ >= t
            tails.append({
                "top_fraction": k, "score": name, "threshold": t,
                "alerts": int(pred.sum()),
                "mean_predicted_risk": float(pt_[pred].mean()) if pred.sum() else 0.0,
                "observed_fraud_rate": float(yt[pred].mean()) if pred.sum() else 0.0,
                "precision": float(((pred) & (yt == 1)).sum() / max(pred.sum(), 1)),
                "recall": float(((pred) & (yt == 1)).sum() / yt.sum()),
            })
    pd.DataFrame(tails).to_csv("results/tail_calibration.csv", index=False)
    print(json.dumps(transfer, indent=2))
    print("saved")


if __name__ == "__main__":
    main()
