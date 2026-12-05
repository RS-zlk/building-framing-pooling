"""冻结 FI Fig.2(c)/Fig.4 配对分块重采样；点估计按折及种子等权。"""
from pathlib import Path
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent
a=pd.read_csv(D/'controls_inputs.csv',dtype={'building_id':str})
blocks=pd.read_csv(D/'paired_inputs.csv',dtype={'id':str}).query("model=='FI'")[['domain','fold','seed','id','block500','block1000']]
a=a.merge(blocks,left_on=['domain','fold','seed','building_id'],right_on=['domain','fold','seed','id'],validate='one_to_one')
assert len(a)==(9169*3+2021*9) and a.block500.notna().all()
R=2000; folds=['antakya','kahramanmaras','nurdagi']; results=[]
for domain in ['TR','VE']:
 for size in [500,1000]:
  rng=np.random.default_rng(20261204); block='block'+str(size); draws={}; fs={}
  for fold in folds:
   g=a[(a.domain==domain)&(a.fold==fold)].copy(); assert g.groupby('building_id').seed.nunique().eq(3).all()
   cols=['hard0','soft0','hard4','soft4','hard8','soft8','hard12','soft12','hard16','soft16','hard24','soft24','hard32','soft32','base','target_out','context_out','both_out','center','contour']
   for c in cols:g[c]=(g[c].ge(.48)==g.label).astype(float)
   g=g.groupby(['building_id','label','label_4class',block],as_index=False)[cols].mean()
   ids=sorted(g[block].unique())
   if domain=='VE' and draws:
    assert ids==draws[folds[0]][0];draws[fold]=draws[folds[0]]
   else: draws[fold]=(ids,rng.multinomial(len(ids),np.ones(len(ids))/len(ids),size=R))
   fs[fold]=g
  contrasts=[]
  for px in [0,4,8,12,16,24,32]:
   for method in ['hard','soft']:contrasts.append(('shift',f'{method}{px}',f'{method}{px}','hard0',None))
  for c in ['target_out','context_out','both_out']: contrasts.append(('replacement',c,c,'base',None))
  for grade in [1,2,3,4]:contrasts.append(('grade',str(grade),'contour','center',grade))
  for kind,condition,col,base,grade in contrasts:
   boot_f=[]; pt_f=[]; sample_n=0; grade_num=[]; grade_den=[]; grade_point_num=[]; grade_point_den=[]
   for fold in folds:
    g=fs[fold]; ids,w=draws[fold]; subset=g if grade is None else g[g.label_4class.eq(grade)]
    idx=pd.Index(ids).get_indexer(subset[block]); assert (idx>=0).all()
    count=np.zeros((len(ids),2)); sums=np.zeros((len(ids),2))
    y=subset.label.to_numpy();delta=(subset[col]-subset[base]).to_numpy()
    np.add.at(count,(idx,y),1);np.add.at(sums,(idx,y),delta)
    denom=w@count; numer=w@sums
    if grade is None:
      draw=np.divide(numer,denom,out=np.full_like(numer,np.nan),where=denom>0).mean(axis=1)
      p=(sums.sum(axis=0)/count.sum(axis=0)).mean()
    else:
      draw=np.divide(numer.sum(axis=1),denom.sum(axis=1),out=np.full(R,np.nan),where=denom.sum(axis=1)>0)
      p=sums.sum()/count.sum() if count.sum() else np.nan
      grade_num.append(numer.sum(axis=1)); grade_den.append(denom.sum(axis=1)); grade_point_num.append(sums.sum()); grade_point_den.append(count.sum())
    boot_f.append(draw);pt_f.append(p);sample_n+=len(subset)
   if grade is not None and domain=='TR':
    num=np.sum(grade_num,axis=0);den=np.sum(grade_den,axis=0);boot=np.divide(num,den,out=np.full(R,np.nan),where=den>0);point=sum(grade_point_num)/sum(grade_point_den)
   else: boot=np.mean(boot_f,axis=0);point=np.mean(pt_f)
   valid=boot[np.isfinite(boot)]
   results.append(dict(domain=domain,block_m=size,panel=kind,condition=condition,n_unique=sample_n if domain=='TR' else sample_n//3,delta_pp=point*100,lo95_pp=np.percentile(valid,2.5)*100,hi95_pp=np.percentile(valid,97.5)*100,valid_replicates=len(valid),replicates=R,random_seed=20261204))
pd.DataFrame(results).to_csv(D/'fig2_fig4_spatial_bootstrap.csv',index=False)
