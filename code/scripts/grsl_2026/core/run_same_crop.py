"""冻结 FI 的同候选裁片诊断。由远端研究二 code/ 运行。"""
from pathlib import Path
import hashlib
import json
import subprocess
import os

import cv2
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
import torch

from nurdagi35 import data, crop, read, classify, protocol, sensor
from shape import nearest, prepare

OUT = Path(__file__).resolve().parent
OLD = Path("outputs/r2_scene_probe_1129_a")
LOC = Path("outputs/r2_real_nurdagi_v1/locator/binary_mask")
SEEDS = (42,43,44)
WEIGHTS = {s: protocol.DEFAULT_MODELS_DIR/"M2_star"/"nurdagi"/f"seed_{s}"/"best.pt" for s in SEEDS}
MODES = ("center","ref_center","contour","translated","ref_contour","valid_center","valid_contour","masked_legacy_center","masked_legacy_contour","zero_center","zero_contour")


def geometry(image, bounds, margin):
    x,y,w,h = map(int,bounds[:4])
    x0,x1 = max(0,x-margin),min(image.shape[1],x+w+margin)
    y0,y1 = max(0,y-margin),min(image.shape[0],y+h+margin)
    yy,xx = np.where(image[y0:y1,x0:x1].any(axis=2))
    if not len(xx):
        return None
    x0,x1 = x0+int(xx.min()),x0+int(xx.max())+1
    y0,y1 = y0+int(yy.min()),y0+int(yy.max())+1
    size = max(y1-y0,x1-x0)
    pads = [((size-n)//2,(size-n+1)//2) for n in (y1-y0,x1-x0)]
    return y0,y1,x0,x1,pads,size


def mapped(array, geom, rgb=False):
    y0,y1,x0,x1,pads,_ = geom
    cut = array[y0:y1,x0:x1]
    if rgb:
        return cv2.resize(np.pad(cut,[*pads,(0,0)],mode="reflect"),(224,224))
    return cv2.resize(np.pad(cut.astype(np.uint8),pads),(224,224),interpolation=cv2.INTER_NEAREST).astype(bool)


def template_at(point):
    rounded = np.array([nearest(v) for v in (np.asarray(point)+.5)/16-7])
    clipped = rounded.clip(-5,5)
    return np.roll(protocol.compute_m1_support_14x14(),clipped,(1,2)), rounded.tolist(),clipped.tolist()


def inputs_for_tile(tile, group):
    valid = read(data/"valid_mask"/f"{tile}_valid_mask.tif")[0] == 1
    allowed = valid & (read(data/"label"/f"{tile}_building_damage.tif")[0] != 255)
    image = read(data/"post_RGB"/f"{tile}_post_disaster.tif").transpose(1,2,0)
    zero = image.copy()
    zero[~valid] = 0
    annotations = json.loads((data/"instance_labels_json"/f"{tile}_instance_damage.json").read_text())["annotations"]
    locator = LOC/f"{tile}_building_mask.tif"
    with rasterio.open(locator) as src:
        margin = round(35/src.res[0])
    count,labels,bounds,_ = cv2.connectedComponentsWithStats((read(locator)[0]>0).astype(np.uint8),connectivity=8)
    references = {}
    for obj in annotations:
        rings = [{"type":"Polygon","coordinates":[np.asarray(r+r[:2]).reshape(-1,2).tolist()]} for r in obj["segmentation"] if len(r)>=6]
        if not rings:
            continue
        mask = rasterize(rings,out_shape=valid.shape).astype(bool)
        if obj["iscrowd"] or obj["category_id"] not in (1,2):
            allowed &= ~mask
        else:
            references[obj["id"]] = (obj["category_id"]-1,mask)
    component_area = np.bincount(labels[allowed],minlength=count)
    overlaps = {}
    for ref,(_,mask) in references.items():
        shown = mask & allowed
        if shown.any():
            hits = np.bincount(labels[shown],minlength=count)
            overlaps[ref] = (hits/shown.sum(),hits/(shown.sum()+component_area-hits))
    for pair in group.itertuples():
        ref,pred = int(pair.ref),int(pair.pred)
        label,truth = references[ref]
        candidate = labels == pred
        geom = geometry(image,bounds[pred],margin)
        legacy,old,_ = crop(image,candidate,bounds[pred],margin)
        rgb, cand_mask = mapped(image,geom,True), mapped(candidate,geom)
        assert np.array_equal(protocol._normalise_image(rgb).transpose(2,0,1),legacy)
        assert np.array_equal(prepare(cand_mask,(0,0))[0][1:],old)
        ref_mask, px_valid = mapped(truth,geom),mapped(valid,geom)
        y0,y1,x0,x1,pads,side = geom
        visible = (truth[y0:y1,x0:x1] & valid[y0:y1,x0:x1]).sum()/truth.sum()
        ref_point = (np.argwhere(truth).mean(0)-[y0,x0]+[pads[0][0],pads[1][0]]+.5)*224/side-.5
        cand_point = np.argwhere(cand_mask).mean(0)
        _,cand_want,cand_legal = template_at(cand_point)
        ref_window,ref_want,ref_legal = template_at(ref_point)
        delta = ref_point-cand_point
        shifted = protocol.shift_zero_filled(cand_mask,*(nearest(x) for x in delta))
        cover = sum(v[0][pred]>=.10 for v in overlaps.values())
        best = max(v[1][pred] for v in overlaps.values())
        tied = sum(abs(v[1][pred]-best)<1e-9 for v in overlaps.values())>1
        identity = ("suspected_merge" if cover>=2 else
                    "uncertain" if cover!=1 or tied or overlaps[ref][1][pred]<best-1e-9 else "single_candidate")
        assert abs(overlaps[ref][1][pred]-pair.iou)<1e-6
        old_low,old_high = np.percentile(rgb,(1,99))
        valid_rgb = image[y0:y1,x0:x1][valid[y0:y1,x0:x1]]
        low,high = np.percentile(valid_rgb,(1,99)) if len(valid_rgb) else (np.nan,np.nan)
        fixed = None
        if len(valid_rgb):
            fixed = np.clip((rgb.astype(np.float32)-low)/max(high-low,1),0,1).astype(np.float32)
            fixed[~px_valid] = 0
            fixed = fixed.transpose(2,0,1)
        masked_legacy = legacy.copy()
        masked_legacy[:,~px_valid] = 0
        zero_geom = geometry(zero,bounds[pred],margin)
        zero_sample = crop(zero,candidate,bounds[pred],margin) if zero_geom is not None else None
        zero_image,zero_support = (zero_sample[0],zero_sample[1]) if zero_sample is not None else (None,(None,None))
        usable = ref_mask.any() and ref_point.min()>=0 and ref_point.max()<224
        clamp = cand_want!=cand_legal or ref_want!=ref_legal
        inside = (old[0],ref_window if usable else None,old[1],
                  protocol.compute_m2_support_14x14(shifted) if shifted.any() and usable else None,
                  protocol.compute_m2_support_14x14(ref_mask) if usable else None)
        row = dict(tile=tile,ref=ref,pred=pred,label=label,iou=pair.iou,identity=identity,reference_coverage_count=cover,
                   visible=visible,reference_mapped=bool(ref_mask.any()),clamp=clamp,valid_fraction=px_valid.mean(),
                   center_error_224=np.linalg.norm(delta),cand_want=str(cand_want),cand_legal=str(cand_legal),
                   ref_want=str(ref_want),ref_legal=str(ref_legal),crop_bounds=str(geom),zero_trim_changed=geom!=zero_geom,
                   old_p01=old_low,old_p99=old_high,valid_p01=low,valid_p99=high,
                   primary=usable and not clamp and visible>=.90 and identity=="single_candidate")
        for mode,support in zip(MODES,inside):
            for region in (0,1):
                row[f"{mode}_cells_{region}"] = ",".join(map(str,np.flatnonzero(support[region]))) if support is not None else ""
        yield row, (legacy,fixed,masked_legacy,zero_image), (*inside,*old,*old,*zero_support)


@torch.inference_mode()
def main():
    pairs = pd.read_csv(OLD/"matches.csv").query("threshold == .25")
    assert len(pairs)==1344 and pairs.iou.ge(.5).sum()==858
    if os.environ.get("R2_SMOKE"):
        pairs = pd.concat([pairs.query("iou>=.5").head(12),pairs.query("iou<.5").head(12)])
    baseline = pd.read_parquet(OLD/"scores.parquet").query("kind == 'pred'").set_index(["tile","id","seed"])
    models = {s:protocol.load_model(p,sensor,torch.device("cuda")) for s,p in WEIGHTS.items()}
    meta,scores = [],[]
    for tile,group in pairs.groupby("tile"):
        jobs = list(inputs_for_tile(tile,group))
        meta.extend(job[0] for job in jobs)
        for offset in range(0,len(jobs),32):
            batch = jobs[offset:offset+32]
            for seed,model in models.items():
                records = [dict(tile=tile,ref=row["ref"],pred=row["pred"],seed=seed) for row,_,_ in batch]
                with torch.autocast("cuda"):
                    for variant,slots in enumerate(((0,1,2,3,4),(5,6),(7,8),(9,10))):
                        indexes = [i for i,job in enumerate(batch) if job[1][variant] is not None]
                        if not indexes:
                            continue
                        images = torch.tensor(np.stack([batch[i][1][variant] for i in indexes])).cuda()
                        features = model.backbone.forward_spatial_stage3(model.adapter(images,sensor))
                        for slot in slots:
                            kept = [(k,i) for k,i in enumerate(indexes) if batch[i][2][slot] is not None]
                            if not kept:
                                continue
                            support = torch.tensor(np.stack([batch[i][2][slot] for _,i in kept])).cuda()
                            prob = classify(model,features[[k for k,_ in kept]],support).float().cpu().numpy()
                            for (_,i),p in zip(kept,prob):
                                records[i][MODES[slot]] = float(p)
                for record in records:
                    prior = baseline.loc[(tile,record["pred"],seed)]
                    record.update(frozen_center=prior.center,frozen_contour=prior.contour)
                scores.extend(records)
    assert len(scores)==len(meta)*len(SEEDS)
    tag = "smoke_" if os.environ.get("R2_SMOKE") else ""
    pd.DataFrame(meta).to_csv(OUT/(tag+"geometry.csv"),index=False)
    pd.DataFrame(scores).to_csv(OUT/(tag+"scores.csv"),index=False)
    inputs = {}
    for path in [OLD/"scores.parquet",OLD/"matches.csv",*WEIGHTS.values(),Path(__file__)]:
        with path.open("rb") as stream:
            inputs[str(path)] = hashlib.file_digest(stream,"sha256").hexdigest()
    (OUT/(tag+"run_config.json")).write_text(json.dumps(dict(seeds=SEEDS, threshold=.48, visible_min=.90,
        merge_reference_coverage=.10, inputs=inputs, revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()),indent=2))
    print(f"{len(meta)} pairs, {len(scores)} seed-level results.",flush=True)


if __name__=="__main__":
    main()
