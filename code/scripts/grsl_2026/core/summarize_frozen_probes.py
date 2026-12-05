"""输出逐城市与城市等权的 BA、换判及 500 m 空间块配对区间。"""
from pathlib import Path
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
geo=pd.read_parquet(OUT.parent/"geometry_buildings.parquet").query("cohort == 'Turkey_LOCO_v3'")[["building_id","city","spatial_block_500m"]]
geo=geo.rename(columns={"building_id":"id"})
file=OUT/"test_predictions.csv"
segments=[pd.read_csv(file,dtype={"id":str}).assign(phase="frozen")]
adapted=OUT/"adapted_test_predictions.csv"
if adapted.exists():
    segments.append(pd.read_csv(adapted,dtype={"id":str}).assign(phase="adapted"))
data=pd.concat(segments,ignore_index=True).merge(geo,on=["id","city"],validate="many_to_one")
assert data.spatial_block_500m.notna().all()
data["center_ok"]=data.centroid.ge(data.cut).eq(data.label)
data["shape_ok"]=data.contour.ge(data.cut).eq(data.label)
data["corrected"]=~data.center_ok & data.shape_ok
data["introduced"]=data.center_ok & ~data.shape_ok
data["n"]=1


def describe(part):
    values=part.groupby("label")[["center_ok","shape_ok"]].mean().reindex([0,1])
    damage=part[part.label.eq(1)]
    return dict(n=len(part),damaged=len(damage),centroid_ba=values.center_ok.mean()*100,contour_ba=values.shape_ok.mean()*100,
                centroid_damage=values.center_ok.loc[1]*100,contour_damage=values.shape_ok.loc[1]*100,
                corrected=int(damage.corrected.sum()),introduced=int(damage.introduced.sum()),
                damage_flip_rate=100*damage.center_ok.ne(damage.shape_ok).mean())


def draws(part):
    blocks=sorted(part.spatial_block_500m.unique())
    index=pd.MultiIndex.from_product([blocks,[0,1]],names=["spatial_block_500m","label"])
    count=(part.groupby(["spatial_block_500m","label"])[["center_ok","shape_ok","n"]].sum()
           .reindex(index,fill_value=0).to_numpy().reshape(-1,2,3))
    weights=np.random.default_rng(20261201).multinomial(len(blocks),np.ones(len(blocks))/len(blocks),size=5000)
    total=np.einsum("rb,blc->rlc",weights,count)
    delta=np.divide(total[:,:,1]-total[:,:,0],total[:,:,2],
                    out=np.full(total[:,:,2].shape,np.nan),where=total[:,:,2]>0)*100
    return delta.mean(1),delta[:,1]


def finish(row,bootstrap):
    row["ba_delta"]=row["contour_ba"]-row["centroid_ba"]
    row["damage_delta"]=row["contour_damage"]-row["centroid_damage"]
    for name,draw in zip(("ba","damage"),bootstrap):
        row[name+"_lo"],row[name+"_hi"]=np.nanpercentile(draw,[2.5,97.5])
    return row


rows=[]
for (phase,backbone,fit),group in data.groupby(["phase","backbone","fit"]):
    tag=dict(phase=phase,backbone=backbone,fit=fit)
    city_rows=[]
    boots=[]
    for city,part in group.groupby("city"):
        draw=draws(part)
        row=describe(part)
        city_rows.append(row.copy())
        boots.append(draw)
        rows.append(finish(dict(**tag,city=city,**row),draw))
    avg=pd.DataFrame(city_rows)
    counts={"n","damaged","corrected","introduced"}
    city_equal={key:(int(avg[key].sum()) if key in counts else avg[key].mean()) for key in avg}
    rows.append(finish(dict(**tag,city="equal_city",**city_equal),np.stack(boots).mean(0)))
out=pd.DataFrame(rows)
out.to_csv(OUT/"paired_results.csv",index=False)
print(out.query("city == 'equal_city'").round(3).to_string(index=False))
