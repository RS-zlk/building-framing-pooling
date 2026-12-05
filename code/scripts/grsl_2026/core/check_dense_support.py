"""核查源侧训练数、折内键与推理分母，按空间块或建筑配对重采样。"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

root=Path(__file__).resolve().parent
raw=pd.concat([pd.read_parquet(path) for path in sorted(root.glob('*.parquet'))],ignore_index=True);keys=['domain','fold','step','id'];assert not raw.duplicated(keys).any() and len(raw)==2*(9169+3*2021) and raw[['poly','square']].notna().all().all();assert raw.groupby('fold').ntrain.first().to_dict()=={'antakya':5098,'kahramanmaras':5784,'nurdagi':5618}
geo=pd.read_parquet(root.parent/'geometry_assignments.parquet').query("cohort=='Turkey_LOCO_v3'")[['building_id','fold','spatial_block_500m']].rename(columns={'building_id':'id'});assert not geo.duplicated(['id','fold']).any()
summary=[];byfold=[];rng=np.random.default_rng(42)
for (domain,step),table in raw.groupby(['domain','step']):
    table=table.copy();auc=[]
    for fold,group in table.groupby('fold'):
        auc.append([roc_auc_score(group.label,group[col]) for col in ['poly','square']]);stats=group.assign(pc=group.poly.ge(.5).eq(group.label),sc=group.square.ge(.5).eq(group.label)).groupby('label')[['pc','sc']].mean().mean();byfold.append([domain,step,fold,len(group),*stats.tolist(),*(auc[-1])]);
    table['pc']=table.poly.ge(.5).eq(table.label);table['sc']=table.square.ge(.5).eq(table.label);table['delta']=table.pc.astype(float)-table.sc.astype(float);table['flip']=table.pc!=table.sc
    if domain=='Turkey':
        table=table.merge(geo,on=['id','fold'],validate='one_to_one');assert len(table)==9169;strata=table.groupby('fold')
    else:
        assert len(table)==6063 and table.groupby('id').size().eq(3).all();strata=[('all',table.groupby(['id','label'],as_index=False)[['pc','sc','delta','flip']].mean())]
    samples=[];points=[];disagreements=[]
    for _,part in strata:
        points.append(part.groupby('label')[['pc','sc']].mean().mean().to_numpy());disagreements.append(part.groupby('label').flip.mean().mean());samp=[]
        if domain=='Turkey':
            count=part.groupby(['spatial_block_500m','label']).size().unstack(fill_value=0).to_numpy();sums=part.groupby(['spatial_block_500m','label']).delta.sum().unstack(fill_value=0).to_numpy();weights=rng.multinomial(len(count),np.full(len(count),1/len(count)),size=2000);samp=(weights@sums/(weights@count)).mean(1)
        else:
            for _,group in part.groupby('label'):
                values=group.delta.to_numpy();samp.append(np.concatenate([values[rng.integers(len(values),size=(50,len(values)))].mean(1) for rep in range(40)]))
            samp=np.mean(samp,axis=0)
        samples.append(samp)
    poly,square=np.mean(points,axis=0)*100;summary.append([domain,step,table.id.nunique(),table.clamped.sum(),poly,square,poly-square,*np.percentile(np.mean(samples,axis=0)*100,[2.5,97.5]),np.mean(disagreements)*100,*np.mean(auc,axis=0)])
report=pd.DataFrame(summary,columns=['domain','stride','n','clamped_records','polygon_BA','square_BA','delta','lo','hi','balanced_disagreement','polygon_AUROC','square_AUROC']);report.to_csv(root/'summary.csv',index=False);pd.DataFrame(byfold,columns=['domain','stride','fold','n','polygon_ba_fraction','square_ba_fraction','polygon_auc','square_auc']).to_csv(root/'folds.csv',index=False);print(report.round(4).to_string(index=False))
