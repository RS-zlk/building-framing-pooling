"""Table I 配对空间块 bootstrap；使用已验证的去坐标输入。"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score

D=Path(__file__).resolve().parent
a=pd.read_csv(D/'paired_inputs.csv',dtype={'id':str})
R=2000; SEED=20261204
folds=['antakya','kahramanmaras','nurdagi']

def weighted_auc(y, score, weights):
    order=np.argsort(score,kind='mergesort'); y=y[order]; score=score[order]; w=weights[:,order]
    starts=np.r_[0,np.flatnonzero(np.diff(score))+1]
    pos=np.add.reduceat(w*(y==1),starts,axis=1)
    neg=np.add.reduceat(w*(y==0),starts,axis=1)
    num=(pos*(np.cumsum(neg,axis=1)-neg/2)).sum(axis=1)
    den=pos.sum(axis=1)*neg.sum(axis=1)
    return np.divide(num,den,out=np.full(len(den),np.nan),where=den>0)

def calc(g, weights):
    y=g.label.to_numpy(); c=g.centroid.to_numpy(); p=g.contour.to_numpy(); t=g.cut.to_numpy()
    cbin=c>=t; pbin=p>=t
    den0=weights[:,y==0].sum(axis=1); den1=weights[:,y==1].sum(axis=1)
    ba=lambda z:.5*((weights[:,y==0] @ (~z[y==0]))/den0+(weights[:,y==1] @ z[y==1])/den1)
    return np.column_stack([ba(cbin),ba(pbin),weighted_auc(y,c,weights),weighted_auc(y,p,weights),weights @ (cbin!=pbin)/weights.sum(axis=1)])

rows=[]; details=[]
for domain in ['TR','VE']:
  for size in [500,1000]:
    block=f'block{size}'; rng=np.random.default_rng(SEED)
    # Venezuela uses one shared resample for all nine checkpoints and frozen probes.
    draws={}
    for fold in folds:
      ref=a[(a.domain==domain)&(a.model=='Frozen Swin')&(a.fold==fold)].sort_values('id')
      blocks=sorted(ref[block].unique()); assert blocks
      if domain=='VE' and draws:
        assert blocks==draws[folds[0]][0]
        draws[fold]=draws[folds[0]]
      else:
        draws[fold]=(blocks,rng.multinomial(len(blocks),np.ones(len(blocks))/len(blocks),size=R))
    for model in ['FI','Frozen Swin','Frozen DINOv3']:
      fboots=[]; fpoints=[]
      for fold in folds:
        seeds=sorted(a[(a.domain==domain)&(a.model==model)&(a.fold==fold)].seed.unique())
        assert len(seeds)==(3 if model=='FI' else 1)
        boots=[]; points=[]
        for seed in seeds:
          g=a[(a.domain==domain)&(a.model==model)&(a.fold==fold)&(a.seed==seed)].sort_values('id').reset_index(drop=True)
          blocks,w=draws[fold]; ix=pd.Index(blocks).get_indexer(g[block]); assert (ix>=0).all()
          weighted=w[:,ix].astype(np.float64)
          v=calc(g,weighted); pt=calc(g,np.ones((1,len(g))))[0]
          boots.append(v); points.append(pt)
          y=g.label.to_numpy(); cut=g.cut.to_numpy()
          details.append(dict(domain=domain,block_m=size,model=model,fold=fold,seed=int(seed),n=len(g),blocks=len(blocks),centroid_ba=pt[0],contour_ba=pt[1],centroid_auroc=pt[2],contour_auroc=pt[3],disagree=pt[4],centroid_ap=average_precision_score(y,g.centroid),contour_ap=average_precision_score(y,g.contour)))
        fboots.append(np.mean(boots,axis=0)); fpoints.append(np.mean(points,axis=0))
      boot=np.mean(fboots,axis=0); point=np.mean(fpoints,axis=0)
      delta_ba=boot[:,1]-boot[:,0]; delta_auc=boot[:,3]-boot[:,2]
      out=dict(domain=domain,block_m=size,model=model,replicates=R,random_seed=SEED,centroid_ba=point[0],contour_ba=point[1],centroid_auroc=point[2],contour_auroc=point[3],disagree=point[4])
      for name,draw,est in [('delta_ba',delta_ba,point[1]-point[0]),('delta_auroc',delta_auc,point[3]-point[2]),('disagree',boot[:,4],point[4])]:
        valid=draw[np.isfinite(draw)]; assert len(valid)==R
        out[name]=est
        out[name+'_90_lo'],out[name+'_90_hi']=np.percentile(valid,[5,95]); out[name+'_95_lo'],out[name+'_95_hi']=np.percentile(valid,[2.5,97.5])
        if name!='disagree':
          out[name+'_95_within_1pp']=bool(out[name+'_95_lo']>=-.01 and out[name+'_95_hi']<=.01)
          # Percentile-bootstrap confidence-distribution tails at each boundary.
          centered=valid-est
          out[name+'_tost_p']=max((1+(centered<=-.01-est).sum())/(R+1),(1+(centered>=.01-est).sum())/(R+1))
      dd=pd.DataFrame(details).query('domain==@domain and block_m==@size and model==@model')
      out['centroid_ap']=dd.groupby('fold').centroid_ap.mean().mean(); out['contour_ap']=dd.groupby('fold').contour_ap.mean().mean()
      rows.append(out); print(domain,size,model,'delta BA/AUC pp',100*out['delta_ba'],100*out['delta_auroc'],flush=True)
pd.DataFrame(rows).to_csv(D/'table1_spatial_bootstrap.csv',index=False)
pd.DataFrame(details).to_csv(D/'table1_fold_seed_metrics.csv',index=False)
