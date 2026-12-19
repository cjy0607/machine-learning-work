"""Make the CV table contain HGB (w=1) and HGB (w=20).

If run_experiments.py was run with an older configuration in which the
`HGB_weighted` rows accidentally used the validation-selected weight (w=1),
replace them with the fixed w=20 CV from supplement_cv.py.  If the main
script already used w=20, keep its rows untouched.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def main():
    cv = pd.read_csv("results/cv_results.csv")
    h1 = cv[cv.model == "HGB"].sort_values("fold")["ap"].to_numpy()
    h2 = cv[cv.model == "HGB_weighted"].sort_values("fold")["ap"].to_numpy()
    duplicate = len(h1) == len(h2) and np.allclose(h1, h2, atol=1e-12)
    if duplicate:
        cv = cv[cv.model != "HGB_weighted"].copy()
        sup = pd.read_csv("results/data_level_lr_cv.csv")
        h = sup[sup.method == "HGB_weight_20"].copy()
        h["model"] = "HGB_weighted"
        h = h[["fold", "model", "ap", "roc_auc", "time"]]
        cv = pd.concat([cv, h], ignore_index=True)
        print("replaced duplicate HGB_weighted with fixed w=20 rows")
    else:
        print("HGB_weighted rows already use a different weight; kept as is")
    cv.to_csv("results/cv_results.csv", index=False)
    print(cv.groupby("model")[["ap", "roc_auc"]].agg(["mean", "std"]).round(4))


if __name__ == "__main__":
    main()
