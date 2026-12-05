"""仅用源训练拟合线性探针，源验证选 C 和阈值，最后解锁留出测试。"""
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from run_frozen_probes import DATA,CITIES,PENALTIES,THRESHOLDS,TWO_READS,balanced

OUT=Path(__file__).resolve().parent


def best_threshold(labels, scores):
    binary=scores[:,None]>=THRESHOLDS[None,:]
    ba=50*(binary[labels==1].mean(0)+(~binary[labels==0]).mean(0))
    score=float(max(ba))
    tied=np.flatnonzero(np.isclose(ba,score,rtol=0,atol=1e-9))
    ix=min(tied,key=lambda i:(abs(THRESHOLDS[i]-.5),THRESHOLDS[i]))
    return score,float(THRESHOLDS[ix])


def fit():
    vectors=np.load(OUT/"frozen_vectors.npz")
    ids,y=vectors["ids"],vectors["labels"]
    assert len(set(ids))==9169
    ref=pd.read_csv(OUT/"main_source_predictions.csv",dtype={"id":str})
    rows,choices,threshold_audit=[],[],[]
    for city in CITIES:
        manifest=json.loads((DATA/"08_splits"/f"leave_one_city_out_v3_target_{city}.json").read_text())
        train,val,test=[np.isin(ids,list(map(str,part))) for part in (manifest["source_buildings"]["train"],manifest["source_buildings"]["val"],manifest["target_buildings"]["test"])]
        assert np.all(train.astype(int)+val.astype(int)+test.astype(int)==1)
        val_ref=ref[ref.fold.eq(city)]
        assert set(val_ref.id)==set(ids[val]) and len(val_ref)==3*val.sum()
        main_ba=np.mean([balanced(g.label.to_numpy(),g.score.to_numpy(),.48) for _,g in val_ref.groupby("seed")])
        for backbone in ("swin","dino"):
            data=vectors[backbone]
            for fit_idx,fit_mode in enumerate(TWO_READS):
                attempts=[]
                for C in PENALTIES:
                    model=make_pipeline(StandardScaler(),LogisticRegression(C=C,class_weight="balanced",solver="liblinear",random_state=42,max_iter=2000))
                    model.fit(data[train,fit_idx],y[train])
                    val_scores=model.predict_proba(data[val,fit_idx])[:,1]
                    ba,cut=best_threshold(y[val],val_scores)
                    attempts.append((ba,C,cut,model))
                    threshold_audit.append(dict(city=city,backbone=backbone,fit=fit_mode,C=C,cut=cut,val_ba=ba))
                ba,C,cut,model=max(attempts,key=lambda r:(r[0],-r[1]))
                choices.append(dict(city=city,backbone=backbone,fit=fit_mode,C=C,cut=cut,val_ba=ba,main_val_ba=main_ba,
                                    gap_pp=main_ba-ba,n_train=int(train.sum()),n_val=int(val.sum()),n_test=int(test.sum())))
                rows.append((city,backbone,fit_mode,model,data,test,cut))
    chosen=pd.DataFrame(choices)
    chosen.to_csv(OUT/"source_validation.csv",index=False)
    pd.DataFrame(threshold_audit).to_csv(OUT/"source_validation_grid.csv",index=False)
    criterion=chosen.query("backbone=='dino' and fit=='contour'")
    trigger=bool(criterion.gap_pp.mean()>=3 and criterion.gap_pp.ge(3).sum()>=2)
    decision=dict(trigger=trigger,mean_gap_pp=float(criterion.gap_pp.mean()),folds_gap_ge_3=int(criterion.gap_pp.ge(3).sum()))
    (OUT/"adaptation_decision.json").write_text(json.dumps(decision,indent=2))
    print("Source validation (test still locked)",decision,flush=True)
    # 留出城市仅用于最终评价。此步不影响已落盘的触发条件。
    predictions=[]
    for city,backbone,fit_mode,model,data,test,cut in rows:
        part=pd.DataFrame(dict(city=city,backbone=backbone,fit=fit_mode,id=ids[test],label=y[test],cut=cut))
        for slot,read_mode in enumerate(TWO_READS):
            part[read_mode]=model.predict_proba(data[test,slot])[:,1]
        predictions.append(part)
    all_predictions=pd.concat(predictions,ignore_index=True)
    assert len(all_predictions)==9169*4
    all_predictions.to_csv(OUT/"test_predictions.csv",index=False)


if __name__=="__main__":
    fit()
