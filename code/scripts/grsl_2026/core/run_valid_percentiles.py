"""以原生有效像素分位数重算 Nurdağı 固定视野与全库存。远端研究二 code/ 执行。"""
import hashlib
import json
import os
from pathlib import Path
import subprocess

import cv2
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
import torch

from run_same_crop import geometry, mapped, WEIGHTS, OLD, LOC, classify, protocol, sensor, data, read
from shape import prepare

OUT = Path(__file__).resolve().parent
MODES = ("extent_center","extent_contour","64","96","128")


def normalize(rgb, native_valid_values, output_valid):
    if not native_valid_values.size:
        return None
    low,high = np.percentile(native_valid_values,(1,99))
    if high<=low:
        high=low+1
    out = np.clip((rgb.astype(np.float32)-low)/(high-low),0,1).astype(np.float32)
    out[~output_valid]=0
    return out.transpose(2,0,1)


def fixed_crop(image, valid, point, side):
    left,top = np.floor(np.array(point)-(side-1)/2+.5).astype(int)
    height,width = image.shape[:2]
    y0,y1,x0,x1 = max(0,top),min(height,top+side),max(0,left),min(width,left+side)
    pads = (max(0,-top),max(0,top+side-height),max(0,-left),max(0,left+side-width))
    cut, mask = image[y0:y1,x0:x1],valid[y0:y1,x0:x1]
    rgb = cv2.copyMakeBorder(cut,*pads,cv2.BORDER_REFLECT_101)
    padded = cv2.copyMakeBorder(mask.astype(np.uint8),*pads,cv2.BORDER_CONSTANT,value=0)
    assert rgb.shape[:2]==(side,side)
    return normalize(cv2.resize(rgb,(224,224)),cut[mask],cv2.resize(padded,(224,224),interpolation=cv2.INTER_NEAREST)>0)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


@torch.inference_mode()
def main():
    inv = pd.read_csv(OLD/"inventory.csv")
    assert inv.usable.all() and len(inv)==7346
    smoke = bool(os.environ.get("R2_SMOKE"))
    if smoke:
        inv = inv[inv.tile.isin([inv.tile.min(),inv.tile.max()])]
    models = {s:protocol.load_model(p,sensor,torch.device("cuda")) for s,p in WEIGHTS.items()}
    central=protocol.compute_m1_support_14x14()
    scores,geometry_audit,queue=[],[],[]

    def replay():
        if not queue:
            return
        images=torch.tensor(np.stack([entry[1] for entry in queue])).cuda()
        for seed,model in models.items():
            with torch.autocast("cuda"):
                spatial=model.backbone.forward_spatial_stage3(model.adapter(images,sensor))
                for slot in (0,1):
                    indexes=[i for i,entry in enumerate(queue) if len(entry[2])>slot]
                    if not indexes:
                        continue
                    support=torch.tensor(np.stack([queue[i][2][slot][1] for i in indexes])).cuda()
                    prob=classify(model,spatial[indexes],support).float().cpu().numpy()
                    scores.extend((*queue[i][0],queue[i][2][slot][0],seed,float(value)) for i,value in zip(indexes,prob))
        queue.clear()

    for tile,items in inv.groupby("tile"):
        locator=LOC/f"{tile}_building_mask.tif"
        pred=read(locator)[0]>0
        _,components,bounds,centers=cv2.connectedComponentsWithStats(pred.astype(np.uint8),connectivity=8)
        with rasterio.open(data/"post_RGB"/f"{tile}_post_disaster.tif") as f:
            image=f.read([1,2,3]).transpose(1,2,0)
            gsd=f.res[0]
            assert abs(gsd-f.res[1])<1e-6
        # 3.5 defines its 35 m extent using the locator transform, 3.4 uses the post RGB transform.
        with rasterio.open(locator) as f:
            assert round(35/f.res[0])==round(35/gsd)
        valid=read(data/"valid_mask"/f"{tile}_valid_mask.tif")[0]==1
        zero=image.copy()
        zero[~valid]=0
        objects={o["id"]:o for o in json.loads((data/"instance_labels_json"/f"{tile}_instance_damage.json").read_text())["annotations"]}
        for item in items.itertuples():
            if item.kind=="ref":
                rings=objects[item.id]["segmentation"]
                polys=[{"type":"Polygon","coordinates":[np.asarray(r+r[:2]).reshape(-1,2).tolist()]} for r in rings if len(r)>=6]
                mask=rasterize(polys,out_shape=pred.shape).astype(np.uint8)
                point=np.argwhere(mask).mean(0)[::-1]
                box=cv2.boundingRect(mask)
            else:
                mask=(components==item.id).astype(np.uint8)
                point=centers[item.id]
                box=bounds[item.id]
            raw_geom=geometry(image,box,round(35/gsd))
            old34_geom=geometry(zero,box,round(35/gsd))
            assert raw_geom is not None and old34_geom is not None
            geometries=[("",raw_geom)]
            if old34_geom!=raw_geom:
                geometries.append(("_old34_geometry",old34_geom))
            key=(tile,item.kind,item.id,item.label)
            geometry_audit.append((*key,raw_geom!=old34_geom,str(raw_geom),str(old34_geom)))
            for suffix,geom in geometries:
                y0,y1,x0,x1,_,_=geom
                rgb=mapped(image,geom,True)
                output_valid=mapped(valid,geom)
                patch=normalize(rgb,image[y0:y1,x0:x1][valid[y0:y1,x0:x1]],output_valid)
                support,_=prepare(mapped(mask,geom),(0,0))
                assert patch is not None, (tile,item.kind,item.id,suffix)
                queue.append((key,patch,[(m+suffix,s) for m,s in zip(MODES[:2],support[1:])]))
            for width in (64,96,128):
                patch=fixed_crop(image,valid,point,round(width/gsd))
                assert patch is not None, (tile,item.kind,item.id,width)
                queue.append((key,patch,[(str(width),central)]))
            if len(queue)>=32:
                replay()
    replay()
    frame=pd.DataFrame(scores,columns=["tile","kind","id","label","mode","seed","score"])
    assert not frame.duplicated(["tile","kind","id","mode","seed"]).any()
    assert len(frame[frame["mode"].isin(MODES)])==len(inv)*5*len(models)
    tag="smoke_" if smoke else ""
    frame.to_parquet(OUT/(tag+"point.parquet"),index=False)
    pd.DataFrame(geometry_audit,columns=["tile","kind","id","label","extent_differs","raw_geom","old34_geom"]).to_csv(OUT/(tag+"geometry.csv"),index=False)
    hashes={str(p):digest(p) for p in [OLD/"inventory.csv",OLD/"matches.csv",*WEIGHTS.values(),Path(__file__)]}
    (OUT/(tag+"run_config.json")).write_text(json.dumps(dict(
        revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        threshold=.48,modes=MODES,tiles=int(inv.tile.nunique()),inventory=len(inv),hashes=hashes,
        percentiles=[1,99],valid_sample="native valid RGB within crop before padding and resize",
        output_mask="nearest-neighbor validity, constant invalid padding, zero after normalization",
        dependencies={"same_crop_module":digest(OUT.parent/"r2_same_crop_20261201/run_same_crop.py")}),indent=2))
    print(f"{len(inv)} instances, {len(frame)} scores, {sum(r[4] for r in geometry_audit)} 3.4 extent geometry exceptions",flush=True)


if __name__=="__main__":
    main()
