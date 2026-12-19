"""Evaluation metrics used throughout the experiments."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
)


def ece(y_true, y_prob, n_bins: int = 10) -> float:
    """Expected calibration error with equal-width bins."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.digitize(y_prob, bins[1:-1], right=True)
    err = 0.0
    n = len(y_true)
    for b in range(n_bins):
        mask = idx == b
        if mask.sum() == 0:
            continue
        err += mask.mean() * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(err)


def binary_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    pred = (y_prob >= threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": float(threshold),
        "ap": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "ece": ece(y_true, y_prob),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float((tp + tn) / len(y_true)),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "alert_rate": float(pred.mean()),
    }


def recall_at_fpr(y_true, y_prob, target_fpr: float = 0.01) -> float:
    y_true = np.asarray(y_true).astype(int)
    fpr, tpr, _ = _roc(y_true, y_prob)
    idx = np.searchsorted(fpr, target_fpr, side="right") - 1
    return float(tpr[max(idx, 0)])


def precision_at_recall(y_true, y_prob, target_recall: float = 0.8) -> float:
    y_true = np.asarray(y_true).astype(int)
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    # precision_recall_curve returns recall decreasing
    idx = np.where(recall >= target_recall)[0]
    if len(idx) == 0:
        return 0.0
    return float(precision[idx[-1]])


def _roc(y_true, y_prob):
    from sklearn.metrics import roc_curve
    return roc_curve(y_true, y_prob)


def cost_at_threshold(y_true, y_prob, amount, threshold: float,
                      c_fp: float = 1.0, c_fn: float = 100.0) -> dict:
    """Fixed-cost decision analysis (costs in currency units per 1000 txns)."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    amount = np.asarray(amount, dtype=float)
    pred = (y_prob >= threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    cost = c_fp * fp + c_fn * fn
    fraud_amount = float(amount[y_true == 1].sum())
    captured = float(amount[(pred == 1) & (y_true == 1)].sum())
    return {
        "threshold": float(threshold),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "alert_rate": float(pred.mean()),
        "cost_per_1000": float(cost / len(y_true) * 1000.0),
        "total_cost": float(cost),
        "fraud_amount_captured": captured,
        "fraud_amount_capture_rate": captured / fraud_amount if fraud_amount else 0.0,
    }
