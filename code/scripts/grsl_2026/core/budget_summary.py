from pathlib import Path
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parent
table=pd.concat([pd.read_parquet(path) for path in root.glob('*.parquet')],ignore_index=True)
keys=['cohort','fold','seed','building_id']
assert len(table)==45696 and not table.duplicated(keys).any()
prior=pd.concat([pd.read_parquet(path,filters=[('distance','=',0)],columns=keys+['contour','label']) for path in (root.parent/'r2_shape_20261129').glob('*.parquet')])
table=table.merge(prior,on=keys,validate='one_to_one',suffixes=('','_prior'))
assert len(table)==45696 and table.label.eq(table.label_prior).all()
print('baseline classification mismatch:',table.p4_12.ge(.48).ne(table.contour.ge(.48)).sum())
cols=['p4_12','p2_6','p8_8','p8_24']
table[cols]=table[cols].ge(.48).eq(table.label,axis=0).astype(float)
results=[]
for domain,group in table.groupby(table.cohort.str.split('/').str[0]):
    buildings=group.drop_duplicates(['cohort','building_id'])
    print(domain,'total/excluded/infill8/infill4',len(buildings),(~buildings.feasible).sum(),buildings.covered.lt(8).sum(),buildings.covered.lt(4).sum())
    pool=group[group.feasible].groupby(['cohort','building_id','label'])[cols].mean().reset_index()
    point=[]
    draws=[]
    rng=np.random.default_rng(20261129)
    for _,part in pool.groupby(['cohort','label']):
        values=part[cols].to_numpy()
        point.append(values.mean(axis=0))
        draws.append(np.concatenate([values[rng.integers(len(values),size=(25,len(values)))].mean(1) for repeat in range(80)]))
    avg=np.mean(point,axis=0)*100
    boot=np.mean(draws,axis=0)*100
    for index,method in enumerate(cols):
        lower,upper=np.percentile(boot[:,index]-boot[:,0],[2.5,97.5])
        results.append([domain,method,avg[index],avg[index]-avg[0],lower,upper])
result=pd.DataFrame(results,columns=['cohort','budget','BA','delta_pp','lower','upper'])
result.to_csv(root/'budget_summary.csv',index=False)
print(result.round(3).to_string(index=False))
