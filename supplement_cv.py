"""Supplementary 5-fold CV for data-level methods and a fixed HGB weight."""
from __future__ import annotations
import json, time
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from src.data import load_raw, clean_data, make_xy

RNG=42
def main():
    df=clean_data(load_raw(),drop_duplicates=True)
    X,y,_=make_xy(df,"full")
    skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=RNG)
    rows=[]
    for fold,(itr,ite) in enumerate(skf.split(X,y),1):
        Xtr,Xte,ytr,yte=X[itr],X[ite],y[itr],y[ite]
        sc=StandardScaler().fit(Xtr); Xtr_s,Xte_s=sc.transform(Xtr),sc.transform(Xte)
        methods={
            "none":(Xtr_s,ytr,None),
            "class_weight_5":(Xtr_s,ytr,{0:1,1:5}),
            "class_weight_20":(Xtr_s,ytr,{0:1,1:20}),
            "class_weight_balanced":(Xtr_s,ytr,"balanced"),
        }
        rus=RandomUnderSampler(sampling_strategy=0.1,random_state=RNG)
        Xr,yr=rus.fit_resample(Xtr_s,ytr); methods["random_undersampling_1:10"]=(Xr,yr,None)
        sm=SMOTE(sampling_strategy=0.05,random_state=RNG)
        Xs,ys=sm.fit_resample(Xtr_s,ytr); methods["smote_5pct"]=(Xs,ys,None)
        ro=RandomOverSampler(sampling_strategy=0.05,random_state=RNG)
        Xo,yo=ro.fit_resample(Xtr_s,ytr); methods["random_oversampling_5pct"]=(Xo,yo,None)
        for name,(Xf,yf,cw) in methods.items():
            t=time.time(); clf=LogisticRegression(max_iter=2000,class_weight=cw,solver="lbfgs")
            clf.fit(Xf,yf); p=clf.predict_proba(Xte_s)[:,1]
            rows.append({"fold":fold,"method":name,"ap":float(average_precision_score(yte,p)),
                         "roc_auc":float(roc_auc_score(yte,p)),
                         "recall_at_0.5":float(((p>=0.5)&(yte==1)).sum()/yte.sum()),
                         "precision_at_0.5":float(((p>=0.5)&(yte==1)).sum()/max((p>=0.5).sum(),1)),
                         "time":float(time.time()-t)})
        # fixed HGB weight 20, same config as main model
        t=time.time(); h=HistGradientBoostingClassifier(max_iter=400,learning_rate=0.05,max_leaf_nodes=31,
            min_samples_leaf=20,l2_regularization=1.0,early_stopping=False,random_state=RNG)
        h.fit(Xtr,ytr,sample_weight=np.where(ytr==1,20,1.0)); p=h.predict_proba(Xte)[:,1]
        rows.append({"fold":fold,"method":"HGB_weight_20","ap":float(average_precision_score(yte,p)),
                     "roc_auc":float(roc_auc_score(yte,p)),
                     "recall_at_0.5":float(((p>=0.5)&(yte==1)).sum()/yte.sum()),
                     "precision_at_0.5":float(((p>=0.5)&(yte==1)).sum()/max((p>=0.5).sum(),1)),
                     "time":float(time.time()-t)})
        print("fold",fold,"done",flush=True)
    pd.DataFrame(rows).to_csv("results/data_level_lr_cv.csv",index=False)
    print("saved",flush=True)
if __name__=="__main__": main()
