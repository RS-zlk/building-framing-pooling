"""只读提取 Fig. 2(c)/4 冻结分数与等级；stdout 为 CSV。"""
from pathlib import Path
import pandas as pd
import sys
root=Path('/path/to/project/code/outputs')
geo=pd.read_parquet(root/'geometry_stratification_v1/20261010_tgrs_geometry_v1/geometry_buildings.parquet')[['cohort','building_id','label_4class']]
geo.building_id=geo.building_id.astype(str)
parts=[]
for domain,prefix,cohort in [('TR','Turkey_LOCO_primary','Turkey_LOCO_v3'),('VE','H3_Venezuela_historical_external','Venezuela_H3')]:
  for path in sorted((root/'r2_jitter_probe_1129_a').glob(prefix+'*.parquet')):
    j=pd.read_parquet(path); r=pd.read_parquet(root/'r2_region_probe_1129_a'/path.name)
    s=pd.read_parquet(root/'r2_shape_20261129'/path.name).query('distance==0')
    for x in [j,r,s]: x.building_id=x.building_id.astype(str)
    keys=['fold','seed','building_id','label']
    z=j.merge(r[keys+['base','target_out','context_out','both_out']],on=keys,validate='one_to_one')
    z=z.merge(s[keys+['center','contour']],on=keys,validate='one_to_one')
    z=z.merge(geo[geo.cohort.eq(cohort)].drop(columns='cohort'),on='building_id',validate='many_to_one')
    z['domain']=domain;parts.append(z.drop(columns='cohort'))
a=pd.concat(parts,ignore_index=True); assert not a.duplicated(['domain','fold','seed','building_id']).any()
a.to_csv(sys.stdout,index=False)
