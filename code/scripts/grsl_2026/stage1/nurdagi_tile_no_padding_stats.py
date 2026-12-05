"""合并 8 条 Nurdağı 读出曲线，按 114 个瓦片配对自助抽样。"""
from pathlib import Path
from ast import literal_eval
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent
old=pd.read_parquet(D.parent/'r2_valid_percentiles_20261201/point.parquet').query("kind=='ref'")
old=old.rename(columns={'mode':'raw_mode'});old['mode']=old.raw_mode.map({'extent_center':'extent_centroid','extent_contour':'extent_contour','64':'64_centroid','96':'96_centroid','128':'128_centroid'})
new=pd.read_csv(D/'nurdagi_contour_scores.csv',dtype={'mode':str});new['raw_mode']=new['mode'];new['mode']=new['mode']+'_contour'
assert len(new)==4188*3*3 and not new.duplicated(['tile','id','mode','seed']).any()
assert len(old)==4188*5*3 and old.tile.nunique()==114
flags=new.groupby(['tile','id']).agg(zero_padding=('zero_padding','all'),valid_all=('valid_all','all'),mask_nonempty=('mask_nonempty','all'),extent_unpadded_valid=('extent_unpadded_valid','all')).reset_index()
geometry=pd.read_csv(D/'nurdagi_extent_geometry.csv');assert len(geometry)==4188 and not geometry.duplicated(['tile','id']).any()
def inside(raw):
 y0,y1,x0,x1,pads,_=literal_eval(raw)
 return y0>0 and x0>0 and y1<1024 and x1<1024 and not any(z for pair in pads for z in pair)
geometry['extent_no_padding_notouch']=geometry.raw_geom.map(inside)
flags=flags.merge(geometry[['tile','id','extent_no_padding_notouch']],on=['tile','id'],validate='one_to_one')
# Exactly the requested shared geometry restriction.  In particular, a nonempty
# footprint is already an inference invariant, not an extra sample filter;
# validity of every original pixel is deliberately not imposed here.
assert flags.mask_nonempty.all()
flags['interior']=flags.zero_padding & flags.extent_no_padding_notouch
scores=pd.concat([old[['tile','id','label','mode','seed','score']],new[['tile','id','label','mode','seed','score']]],ignore_index=True)
assert not scores.duplicated(['tile','id','mode','seed']).any()
meta=scores[['tile','id','label']].drop_duplicates();assert len(meta)==4188 and not meta.duplicated(['tile','id']).any()
meta=meta.merge(flags,on=['tile','id'],validate='one_to_one').sort_values(['tile','id']).reset_index(drop=True)
seeds=[42,43,44];modes=['extent_centroid','extent_contour','64_centroid','64_contour','96_centroid','96_contour','128_centroid','128_contour']
wide=scores.pivot(index=['tile','id'],columns=['mode','seed'],values='score').reindex(pd.MultiIndex.from_frame(meta[['tile','id']]))
assert wide.notna().all().all() and wide.shape==(4188,24)
def auc(y,score,w):
 order=np.argsort(score,kind='mergesort');yy=y[order];sc=score[order];weights=w[:,order]
 starts=np.r_[0,np.flatnonzero(np.diff(sc))+1]
 pos=np.add.reduceat(weights*(yy==1),starts,axis=1);neg=np.add.reduceat(weights*(yy==0),starts,axis=1)
 den=pos.sum(axis=1)*neg.sum(axis=1);num=(pos*(np.cumsum(neg,axis=1)-neg/2)).sum(axis=1)
 return np.divide(num,den,out=np.full(len(den),np.nan),where=den>0)
R=2000; rng=np.random.default_rng(20261204);tiles=sorted(meta.tile.unique()); sampled=rng.multinomial(len(tiles),np.ones(len(tiles))/len(tiles),size=R)
rows=[]; comparisons=[]
for subset in ['all','interior']:
 sel=np.ones(len(meta),dtype=bool) if subset=='all' else meta.interior.to_numpy()
 y=meta.label.to_numpy()[sel];tile_index=pd.Index(tiles).get_indexer(meta.tile[sel]);w=sampled[:,tile_index].astype(float);full=np.ones((1,len(y)))
 boot_by_mode={}
 for mode in modes:
  allvals=[]
  for weights in [full,w]:
   vals=[]
   for seed in seeds:
    s=wide[(mode,seed)].to_numpy()[sel]; pred=s>=.48
    tp=weights[:,(y==1)&pred].sum(1); fn=weights[:,(y==1)&~pred].sum(1); tn=weights[:,(y==0)&~pred].sum(1); fp=weights[:,(y==0)&pred].sum(1)
    ba=.5*(tp/(tp+fn)+tn/(tn+fp));aucv=auc(y,s,weights)
    vals.append(np.column_stack([ba,aucv,tp,fp,fn]))
   vals=np.mean(vals,axis=0);ba,aucv,tp,fp,fn=vals.T
   precision=np.divide(tp,tp+fp,out=np.full(len(tp),np.nan),where=(tp+fp)>0);f1=np.divide(2*tp,2*tp+fp+fn,out=np.full(len(tp),np.nan),where=(2*tp+fp+fn)>0)
   allvals.append(np.column_stack([ba,aucv,precision,f1,tp+fp]))
  point,boot=allvals;boot_by_mode[mode]=boot
  row={'subset':subset,'mode':mode,'n_instances':int(sel.sum()),'n_tiles_nonempty':int(meta.tile[sel].nunique()),'bootstrap_tiles':len(tiles),'replicates':R,'seed':20261204}
  for i,name in enumerate(['ba','auroc','precision','f1','mean_alerts']):
   b=boot[:,i]; b=b[np.isfinite(b)];row[name]=point[0,i];row[name+'_lo95'],row[name+'_hi95']=np.percentile(b,[2.5,97.5]);row[name+'_valid_replicates']=len(b)
  rows.append(row)
 for first,second in [('64_centroid','128_centroid'),('64_contour','128_contour'),('extent_centroid','64_centroid'),('extent_contour','64_contour')]:
  delta=boot_by_mode[second][:,0]-boot_by_mode[first][:,0];r1=next(r for r in rows if r['subset']==subset and r['mode']==first);r2=next(r for r in rows if r['subset']==subset and r['mode']==second)
  comparisons.append(dict(subset=subset,first=first,second=second,n_instances=int(sel.sum()),delta_ba=r2['ba']-r1['ba'],lo95=np.nanpercentile(delta,2.5),hi95=np.nanpercentile(delta,97.5),replicates=R,seed=20261204))
pd.DataFrame(rows).to_csv(D/'nurdagi_no_padding_8readers_tile_ci.csv',index=False)
pd.DataFrame(comparisons).to_csv(D/'nurdagi_no_padding_paired_tile_ci.csv',index=False)
print('instances',len(meta),'no-padding/no-touch interior',int(meta.interior.sum()),'interior labels',meta[meta.interior].label.value_counts().to_dict())
print('of these, all valid fixed/extent pixels',int((meta.interior & meta.valid_all & meta.extent_unpadded_valid).sum()))
