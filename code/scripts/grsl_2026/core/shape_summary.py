from pathlib import Path
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parent
dataset=pd.concat([pd.read_parquet(path) for path in root.glob('*.parquet')],ignore_index=True)
keys=['cohort','fold','seed','building_id']
assert len(dataset)==91392 and not dataset.duplicated(keys+['distance']).any()
previous=pd.concat([pd.read_parquet(path,columns=keys+['moving','label']) for path in (root.parent/'r2_moving32_20261129').glob('*_*.parquet')])
dataset=dataset.merge(previous,on=keys,validate='many_to_one',suffixes=('','_previous'))
assert len(dataset)==91392 and dataset.label.eq(dataset.label_previous).all()
frozen=pd.read_parquet(root.parent/'matched_support_v1/robustness_inference_v1/robustness_predictions.parquet',filters=[('model','=','M2_star'),('experiment','=','R2_candidate_localization_error'),('state','in',['center_0px','center_32px'])])
frozen['distance']=frozen.state.map({'center_0px':0,'center_32px':32})
matched=dataset.merge(frozen.rename(columns={'target_city_fold':'fold'}),on=keys+['distance'],validate='one_to_one')
assert len(matched)==91392 and matched.label.eq(matched.label_2class).all()
print('replay disagreements',matched.contour.ge(.48).ne(matched.prediction_2class).groupby(matched.distance).sum().to_dict())
methods=['moving','prior','center','contour']
dataset[methods]=dataset[methods].ge(.48).eq(dataset.label,axis=0).astype(float)
rng=np.random.default_rng(20261129)
rows=[]
for (domain,distance),group in dataset.groupby([dataset.cohort.str.split('/').str[0],'distance']):
    geom=group.drop_duplicates(['cohort','building_id'])
    print(domain,distance,'N, gap means, clamped',len(geom),geom[['interior_gap','context_gap','clamped']].mean().to_dict())
    for name,subset in [('all',group),('gap_le_one',group[group.interior_gap<=1]),('gap_zero',group[group.interior_gap==0])]:
        points=[]
        samples=[]
        buildings=subset.groupby(['cohort','building_id','label'])[methods].mean().reset_index()
        for _,stratum in buildings.groupby(['cohort','label']):
            values=stratum[methods].to_numpy()
            points.append(values.mean(0))
            samples.append(np.concatenate([values[rng.integers(len(values),size=(25,len(values)))].mean(1) for repeat in range(80)]))
        if not points: continue
        point=np.mean(points,axis=0)*100
        boot=np.mean(samples,axis=0)*100
        for high,low in ([(1,0),(2,1),(3,2),(3,0)] if distance else [(2,1),(3,2)]):
            lower,upper=np.percentile(boot[:,high]-boot[:,low],[2.5,97.5])
            rows.append([domain,distance,name,len(buildings),methods[high]+'-'+methods[low],point[high],point[low],point[high]-point[low],lower,upper])
result=pd.DataFrame(rows,columns=['domain','px','subset','n','contrast','ba_high','ba_low','delta','lo','hi'])
result.to_csv(root/'summary.csv',index=False)
print(result.round(3).to_string(index=False))
