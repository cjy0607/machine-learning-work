"""Fit the compared models once and save held-out test/validation scores for figures."""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.data import clean_data, load_raw, make_xy
from src.focal import FocalLogisticRegression

RNG = 42
os.makedirs("results", exist_ok=True)


def main():
    with open("results/summary.json", encoding="utf-8") as f:
        summary = json.load(f)
    w = int(summary.get("selected_positive_weight", 1))
    focal = summary.get("focal_best", {"alpha": 0.75, "gamma": 1.0})

    df = clean_data(load_raw(), drop_duplicates=True)
    y = df["Class"].to_numpy()
    idx = np.arange(len(df))
    tr, tmp = train_test_split(idx, test_size=0.4, stratify=y, random_state=RNG)
    va, te = train_test_split(tmp, test_size=0.5, stratify=y[tmp], random_state=RNG)
    train_df, val_df, test_df = df.iloc[tr], df.iloc[va], df.iloc[te]
    Xtr, ytr, _ = make_xy(train_df, "full")
    Xva, yva, _ = make_xy(val_df, "full")
    Xte, yte, _ = make_xy(test_df, "full")
    scale = StandardScaler().fit(Xtr)
    Xtr_s, Xva_s, Xte_s = scale.transform(Xtr), scale.transform(Xva), scale.transform(Xte)

    specs = {}
    specs["LR"] = LogisticRegression(max_iter=2000, solver="lbfgs")
    specs["LR_weighted"] = LogisticRegression(max_iter=2000, solver="lbfgs", class_weight={0: 1, 1: 20})
    specs["RF_balanced"] = RandomForestClassifier(
        n_estimators=200, max_depth=16, min_samples_leaf=3, n_jobs=-1,
        random_state=RNG, class_weight="balanced_subsample")
    specs["HGB"] = HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20,
        l2_regularization=1.0, early_stopping=False, random_state=RNG)

    rows_te, rows_va = [], []
    for name, clf in specs.items():
        t = time.time()
        if name.startswith("LR"):
            clf.fit(Xtr_s, ytr)
            pva = clf.predict_proba(Xva_s)[:, 1]
            pte = clf.predict_proba(Xte_s)[:, 1]
        else:
            clf.fit(Xtr, ytr)
            pva = clf.predict_proba(Xva)[:, 1]
            pte = clf.predict_proba(Xte)[:, 1]
        print(name, "done", round(time.time() - t, 1), "s", flush=True)
        rows_va.append(pd.DataFrame({"model": name, "y": yva, "score": pva,
                                     "Amount": val_df["Amount"].to_numpy(),
                                     "Time": val_df["Time"].to_numpy()}))
        rows_te.append(pd.DataFrame({"model": name, "y": yte, "score": pte,
                                     "Amount": test_df["Amount"].to_numpy(),
                                     "Time": test_df["Time"].to_numpy()}))

    # focal loss logistic
    fl = FocalLogisticRegression(alpha=float(focal["alpha"]), gamma=float(focal["gamma"]),
                                 l2=1e-4, max_iter=250)
    fl.fit(Xtr_s.astype(np.float64), ytr)
    rows_va.append(pd.DataFrame({"model": "Focal", "y": yva, "score": fl.predict_proba(Xva_s)[:, 1],
                                 "Amount": val_df["Amount"].to_numpy(), "Time": val_df["Time"].to_numpy()}))
    rows_te.append(pd.DataFrame({"model": "Focal", "y": yte, "score": fl.predict_proba(Xte_s)[:, 1],
                                 "Amount": test_df["Amount"].to_numpy(), "Time": test_df["Time"].to_numpy()}))

    # isolation forest (unsupervised; score = negative anomaly score)
    iso = IsolationForest(n_estimators=200, max_samples=256, n_jobs=-1, random_state=RNG)
    iso.fit(Xtr)
    rows_va.append(pd.DataFrame({"model": "IsolationForest", "y": yva,
                                 "score": -iso.score_samples(Xva),
                                 "Amount": val_df["Amount"].to_numpy(), "Time": val_df["Time"].to_numpy()}))
    rows_te.append(pd.DataFrame({"model": "IsolationForest", "y": yte,
                                 "score": -iso.score_samples(Xte),
                                 "Amount": test_df["Amount"].to_numpy(), "Time": test_df["Time"].to_numpy()}))

    pd.concat(rows_te, ignore_index=True).to_csv("results/model_predictions_test.csv", index=False)
    pd.concat(rows_va, ignore_index=True).to_csv("results/model_predictions_val.csv", index=False)
    print("saved", flush=True)


if __name__ == "__main__":
    main()
