"""5-fold CV for the validation-selected focal-loss configuration."""
from __future__ import annotations
import json, time
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score
from src.data import load_raw, clean_data, make_xy
from src.focal import FocalLogisticRegression
RNG=42
def main():
    with open("results/summary.json",encoding="utf-8") as f: s=json.load(f)
    a=float(s["focal_best"]["alpha"]); g=float(s["focal_best"]["gamma"])
    df=clean_data(load_raw(),drop_duplicates=True); X,y,_=make_xy(df,"full")
    skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=RNG); rows=[]
    for fold,(itr,ite) in enumerate(skf.split(X,y),1):
        Xtr,Xte,ytr,yte=X[itr],X[ite],y[itr],y[ite]
        sc=StandardScaler().fit(Xtr); Xtr_s,Xte_s=sc.transform(Xtr),sc.transform(Xte)
        t=time.time(); fl=FocalLogisticRegression(alpha=a,gamma=g,l2=1e-4,max_iter=250)
        fl.fit(Xtr_s.astype(np.float64),ytr); p=fl.predict_proba(Xte_s)[:,1]
        rows.append({"fold":fold,"ap":float(average_precision_score(yte,p)),"roc_auc":float(roc_auc_score(yte,p)),
                     "time":float(time.time()-t),"alpha":a,"gamma":g})
        print("fold",fold,"AP",rows[-1]["ap"],flush=True)
    pd.DataFrame(rows).to_csv("results/focal_cv.csv",index=False); print("saved",flush=True)
if __name__=="__main__": main()
