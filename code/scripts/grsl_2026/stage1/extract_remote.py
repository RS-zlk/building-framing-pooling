"""在 research workstation R2BAD 环境内只读冻结预测；输出去坐标 CSV 到 stdout。"""
from pathlib import Path
import numpy as np
import pandas as pd
import sys
import rasterio
from pyproj import Transformer

root = Path('/path/to/project/code/outputs')
geo = pd.read_parquet(root/'geometry_stratification_v1/20261010_tgrs_geometry_v1/geometry_buildings.parquet')
geo['id'] = geo.building_id.astype(str)
geo['block500'] = geo.spatial_block_500m
geo['block1000'] = (geo.coordinate_crs + ':' + np.floor(geo.coord_x_m/1000).astype(int).astype(str) + ':' + np.floor(geo.coord_y_m/1000).astype(int).astype(str))
assert not geo.duplicated(['cohort','id']).any()
# Venezuela: use the georeferenced native rasterized footprint named by the frozen
# per-building index, rather than the potentially clipped patch bounding-box center.
data=root.parent.parent/'datasets/R2_BDA'
ven=pd.read_csv(data/'09_metadata/model_ready_patch_index_venezuela_wv.csv')
assert len(ven)==2021 and ven.building_id.is_unique
new=[]
for row in ven.itertuples(index=False):
    path=data/'06_patch_dataset/Venezuela_LaGuaira'/('damaged' if row.label_2class==1 else 'intact')/'masks_native'/f'{row.building_id}.tif'
    with rasterio.open(path) as ds:
        yy,xx=np.nonzero(ds.read(1)); assert len(xx)>0 and ds.crs is not None
        x,y=ds.transform*(float(xx.mean())+.5,float(yy.mean())+.5)
        x,y=Transformer.from_crs(ds.crs,'EPSG:32619',always_xy=True).transform(x,y)
        new.append((str(row.building_id),f'EPSG:32619:{int(np.floor(x/500))}:{int(np.floor(y/500))}',f'EPSG:32619:{int(np.floor(x/1000))}:{int(np.floor(y/1000))}'))
new=pd.DataFrame(new,columns=['id','new500','new1000'])
v=geo.cohort.eq('Venezuela_H3'); old=geo.loc[v].merge(new,on='id',validate='one_to_one')
print('Venezuela native footprint vs historical patch-center changed blocks:',int((old.block500!=old.new500).sum()),int((old.block1000!=old.new1000).sum()),file=sys.stderr)
old=old.set_index('id'); geo.loc[v,'block500']=geo.loc[v,'id'].map(old.new500); geo.loc[v,'block1000']=geo.loc[v,'id'].map(old.new1000)
parts = []
for domain, prefix, cohort in [('TR','Turkey_LOCO_primary','Turkey_LOCO_v3'),('VE','H3_Venezuela_historical_external','Venezuela_H3')]:
    g = geo[geo.cohort.eq(cohort)][['id','city','label_2class','block500','block1000']]
    for path in sorted((root/'r2_shape_20261129').glob(prefix+'*.parquet')):
        a=pd.read_parquet(path).query('distance==0').rename(columns={'building_id':'id','center':'centroid'})
        a.id=a.id.astype(str)
        a=a.merge(g,on='id',validate='many_to_one')
        assert (a.label==a.label_2class).all() and a.block500.notna().all()
        if domain=='TR': assert (a.fold==a.city).all()
        a=a.assign(domain=domain,model='FI',cut=.48)
        parts.append(a[['domain','model','fold','seed','id','label','cut','centroid','contour','block500','block1000']])
    path = root/('r2_dinov3_20261201/test_predictions.csv' if domain=='TR' else 'r2_dinov3_venezuela_20261201/venezuela_predictions.csv')
    a=pd.read_csv(path,dtype={'id':str}).query("fit=='contour'").rename(columns={'city':'fold'})
    a=a.merge(g,on='id',validate='many_to_one')
    assert (a.label==a.label_2class).all() and a.block500.notna().all()
    if domain=='TR': assert (a.fold==a.city).all()
    a=a.assign(domain=domain,model=a.backbone.map({'swin':'Frozen Swin','dino':'Frozen DINOv3'}),seed=0)
    assert a.model.notna().all()
    parts.append(a[['domain','model','fold','seed','id','label','cut','centroid','contour','block500','block1000']])
out=pd.concat(parts,ignore_index=True)
assert not out.duplicated(['domain','model','fold','seed','id']).any()
for (d,m,f,s),a in out.groupby(['domain','model','fold','seed']):
    assert len(a)==(2021 if d=='VE' else {'antakya':3503,'nurdagi':2925,'kahramanmaras':2741}[f])
out.to_csv(sys.stdout,index=False)
