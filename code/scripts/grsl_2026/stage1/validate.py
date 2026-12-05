"""核验样本数、预测匹配与独立指标，检查冻结结果是否重现。"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,balanced_accuracy_score
D=Path(__file__).resolve().parent
a=pd.read_csv(D/'paired_inputs.csv',dtype={'id':str});summ=pd.read_csv(D/'table1_spatial_bootstrap.csv');detail=pd.read_csv(D/'table1_fold_seed_metrics.csv')
assert len(summ)==12 and len(detail)==60
for r in detail.itertuples(index=False):
 g=a[(a.domain==r.domain)&(a.model==r.model)&(a.fold==r.fold)&(a.seed==r.seed)]
 assert len(g)==r.n and set(g.label)=={0,1} and g[['centroid','contour','cut']].notna().all().all()
 for mode in ['centroid','contour']:
  score=g[mode]; assert np.isclose(roc_auc_score(g.label,score),getattr(r,mode+'_auroc'),atol=1e-12)
  assert np.isclose(average_precision_score(g.label,score),getattr(r,mode+'_ap'),atol=1e-12)
  assert np.isclose(balanced_accuracy_score(g.label,score>=g.cut),getattr(r,mode+'_ba'),atol=1e-12)
assert (summ.replicates==2000).all()
frozen=pd.read_csv(D.parent/'unshifted_primary_summary.csv').query("metric=='BA'")
for domain,tag in [('TR','Turkey_LOCO_primary'),('VE','H3_Venezuela_historical_external')]:
 actual=summ.query('domain==@domain and model=="FI" and block_m==500').iloc[0]; old=frozen.query('domain==@tag').iloc[0]
 assert np.isclose(actual.centroid_ba*100,old.centroid,atol=1e-9) and np.isclose(actual.contour_ba*100,old.contour,atol=1e-9)
controls=pd.read_csv(D/'fig2_fig4_spatial_bootstrap.csv'); oldgrades=pd.read_csv(D.parent/'grade_intervals_0px.csv')
for r in oldgrades.itertuples(index=False):
 domain={'Turkey':'TR','Venezuela':'VE'}[r.domain]
 grade=str(r.grade)
 value=controls.query('domain==@domain and block_m==500 and panel=="grade" and condition==@grade').delta_pp
 assert len(value)==1 and np.isclose(value.iloc[0],r.delta,atol=1e-9)
new=pd.read_csv(D/'nurdagi_contour_scores.csv');assert len(new)==37692 and new.tile.nunique()==114
assert not new.duplicated(['tile','id','mode','seed']).any() and new.score.between(0,1).all()
assert (new.groupby(['tile','id']).size()==9).all()
t=pd.read_csv(D/'nurdagi_8readers_tile_ci.csv');assert len(t)==16 and t.query('subset=="all"').n_instances.eq(4188).all()
assert t.query('subset=="interior"').n_instances.eq(101).all()
audit=json.loads((D/'remote_audit.json').read_text());assert len(audit['weights'])==9 and all(x['epochs']==80 and x['size']>0 for x in audit['weights'])
assert audit['nurdagi_tiles']['files_present']==114
print('PASS: 60 seed/fold/size records, sklearn BA/AUROC/AP, frozen FI BA and 8 grade deltas, 37,692 new scores, 4,188 reference instances, 9 weight logs, 114 tiles')
