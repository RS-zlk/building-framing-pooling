from pathlib import Path
import numpy as np
import pandas as pd
from scripts.experiments.run_spatial_block_bootstrap_sensitivity import building_centers

root=Path(__file__).resolve().parent
centers=building_centers()
data=pd.concat([pd.read_parquet(path) for path in root.glob('Turkey*.parquet')])
assert len(data)==9169*6
data=data[data.distance.eq(32)].copy()
data['delta']=data.contour.ge(.48).eq(data.label).astype(int)-data.center.ge(.48).eq(data.label).astype(int)
data=data.groupby(['cohort','building_id','label']).delta.mean().reset_index()
coords=np.array([centers[int(identifier)] for identifier in data.building_id])
results=[]
for size in (500,1000,2000):
    rng=np.random.default_rng(20261129)
    data[['east','north']]=np.floor(coords/size).astype(int)
    samples=[]
    for _,city in data.groupby('cohort'):
        agg=city.groupby(['east','north','label']).delta.agg(['sum','count']).unstack(fill_value=0)
        weights=rng.multinomial(len(agg),np.full(len(agg),1/len(agg)),size=2000)
        counts=weights@agg['count'].to_numpy()
        numer=weights@agg['sum'].to_numpy()
        samples.append(np.divide(numer,counts,out=np.full_like(numer,np.nan),where=counts>0).mean(1))
    boot=np.mean(samples,axis=0)*100
    results.append([size,np.isfinite(boot).sum(),*np.nanpercentile(boot,[2.5,97.5])])
summary=pd.DataFrame(results,columns=['block_m','valid_replicates','lower_pp','upper_pp'])
summary.to_csv(root/'spatial_sensitivity.csv',index=False)
print(summary.round(3).to_string(index=False))
