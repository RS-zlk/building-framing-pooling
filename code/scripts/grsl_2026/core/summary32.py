from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
files = sorted(root.glob('*_*.parquet'))
assert len(files) == 18
data = pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)
assert not data.duplicated(['cohort','fold','seed','building_id']).any()
frozen = pd.read_parquet('outputs/matched_support_v1/robustness_inference_v1/robustness_predictions.parquet', filters=[('experiment','=','R2_candidate_localization_error'),('state','=','center_32px')])
keys = ['cohort','target_city_fold','seed','building_id']
frozen['building_id'] = frozen.building_id.astype(str)
data = data.rename(columns={'fold':'target_city_fold'})
for model, alias in [('M1_star','baseline'),('M2_star','contour')]:
    selected = frozen.loc[frozen.model.eq(model), keys + ['prediction_2class','label_2class']].rename(columns={'prediction_2class':alias,'label_2class':alias+'_label'})
    data = data.merge(selected,on=keys,how='outer',validate='one_to_one',indicator=True)
    assert data._merge.eq('both').all() and data.label.eq(data[alias+'_label']).all()
    data = data.drop(columns='_merge')
for method in ('fixed','moving'):
    data[method] = data[method].ge(0.48).astype(int)
print('fixed disagreement vs frozen',data.fixed.ne(data.baseline).sum(),'/',len(data))
methods = ['fixed','moving','contour']
data[methods] = data[methods].eq(data.label,axis=0).astype(float)
rng = np.random.default_rng(20261129)
results = []
for domain,group in data.groupby(data.cohort.str.split('/').str[0]):
    estimates, samples = [], []
    for city,subset in group.groupby('cohort'):
        buildings = subset.groupby(['building_id','label'])[methods].mean().reset_index()
        for label,stratum in buildings.groupby('label'):
            values = stratum[methods].to_numpy()
            estimates.append(values.mean(0))
            samples.append(np.concatenate([values[rng.integers(len(values),size=(50,len(values)))].mean(1) for repeat in range(40)]))
    point = np.mean(estimates,axis=0)*100
    boot = np.mean(samples,axis=0)*100
    for row,col in [(1,0),(2,1),(2,0)]:
        lower,upper = np.percentile(boot[:,row]-boot[:,col],[2.5,97.5])
        results.append(dict(domain=domain,contrast=methods[row]+' minus '+methods[col],delta_pp=point[row]-point[col],lower=lower,upper=upper,fixed_BA=point[0],moving_BA=point[1],contour_BA=point[2]))
summary=pd.DataFrame(results)
summary.to_csv(root/'summary.csv',index=False)
print(summary.round(4).to_string(index=False))
