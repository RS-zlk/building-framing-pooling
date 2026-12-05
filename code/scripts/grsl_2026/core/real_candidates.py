from pathlib import Path
import json
import cv2
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from scipy.optimize import linear_sum_assignment
import torch
from moving32 import classify, protocol
from shape import prepare


root=Path(__file__).resolve().parent
data=Path.cwd().parents[1]/'统一建筑损毁数据集/Turkey_Nurdagi'
sensor='turkey_wv_visual_rgb'


def read(path):
    with rasterio.open(path) as src:
        return src.read()


def crop(image, mask, bounds, margin):
    left,top,width,height=map(int,bounds[:4])
    rows=slice(max(0,top-margin),min(image.shape[0],top+height+margin))
    cols=slice(max(0,left-margin),min(image.shape[1],left+width+margin))
    patch=image[rows,cols]
    footprint=mask[rows,cols].astype('uint8')
    ys,xs=np.where(patch.any(axis=2))
    if not len(xs):return None
    patch=patch[ys.min():ys.max()+1,xs.min():xs.max()+1]; footprint=footprint[ys.min():ys.max()+1,xs.min():xs.max()+1]
    height,width=footprint.shape; side=max(height,width)
    pads=[((side-n)//2,(side-n+1)//2) for n in (height,width)]
    patch=cv2.resize(np.pad(patch,[*pads,(0,0)],mode='reflect'),(224,224))
    footprint=cv2.resize(np.pad(footprint,pads),(224,224),interpolation=cv2.INTER_NEAREST)
    if not footprint.any():return None
    selectors,_=prepare(footprint,(0,0))
    return protocol._normalise_image(patch).transpose(2,0,1),selectors[1:],side


@torch.inference_mode()
def main():
    models={seed:protocol.load_model(protocol.DEFAULT_MODELS_DIR/'M2_star'/'nurdagi'/f'seed_{seed}'/'best.pt',sensor,torch.device('cuda')) for seed in protocol.SEEDS}
    records=[]; tiles=[]
    masks=sorted((root/'locator/binary_mask').glob('nurdagi*_building_mask.tif')); assert len(masks)==114
    for filename in masks:
        tile=filename.name.split('_building_mask')[0]
        prediction=read(filename)[0]>0
        valid=read(data/'valid_mask'/f'{tile}_valid_mask.tif')[0]==1
        semantic=read(data/'label'/f'{tile}_building_damage.tif')[0]
        image=read(data/'post_RGB'/f'{tile}_post_disaster.tif').transpose(1,2,0)
        ann=json.loads((data/'instance_labels_json'/f'{tile}_instance_damage.json').read_text())['annotations']
        with rasterio.open(filename) as src:
            margin=round(25/src.res[0]); resolution=src.res[0]
        count,labels,stats,centers=cv2.connectedComponentsWithStats(prediction.astype('uint8'),connectivity=8)
        allowed=valid&(semantic!=255)
        truth=[]
        for item in ann:
            polygons=[{'type':'Polygon','coordinates':[np.asarray(ring+ring[:2]).reshape(-1,2).tolist()]} for ring in item['segmentation'] if len(ring)>=6]
            if not polygons:continue
            geom=rasterize([(poly,1) for poly in polygons],out_shape=valid.shape).astype(bool)
            if item['iscrowd'] or item['category_id'] not in (1,2):allowed &= ~geom
            else:truth.append((item,geom))
        pred_area=np.bincount(labels[allowed],minlength=count); eligible=np.where((pred_area>0)&(np.arange(count)>0))[0]
        entries=[]; overlaps=[]
        for item,geom in truth:
            geom &= allowed
            yy,xx=np.where(geom)
            if not len(xx):continue
            hits=np.bincount(labels[geom],minlength=count)[eligible]
            overlaps.append(hits/(len(xx)+pred_area[eligible]-hits)); entries.append((item,xx.mean(),yy.mean()))
        pairs={}
        if overlaps and len(eligible):
            iou=np.stack(overlaps); good=iou>=.5
            for gt,pred in zip(*linear_sum_assignment(-good.astype(float)*(1+iou))):
                if good[gt,pred]:pairs[int(eligible[pred])]=(gt,iou[gt,pred])
        tiles.append(dict(tile=tile,pred=len(eligible),gt=len(entries),damaged=sum(item['category_id']==2 for item,_,_ in entries),matched=len(pairs),matched_damaged=sum(entries[gt][0]['category_id']==2 for gt,_ in pairs.values())))
        batch=[]
        for component,(gt,score) in pairs.items():
            sample=crop(image,labels==component,stats[component],margin)
            if sample is None:continue
            item,cx,cy=entries[gt]; distance=np.linalg.norm(centers[component]-[cx,cy])
            batch.append((*sample[:2],dict(tile=tile,component=component,gt_id=item['id'],label=item['category_id']-1,iou=score,error_m=distance*resolution,error_224=distance*224/sample[2])))
        for offset in range(0,len(batch),32):
            portion=batch[offset:offset+32]; images=torch.tensor(np.stack([x[0] for x in portion])).cuda(); region=torch.tensor(np.stack([x[1] for x in portion])).cuda()
            for seed,model in models.items():
                with torch.autocast('cuda'):
                    spatial=model.backbone.forward_spatial_stage3(model.adapter(images,sensor)); scores=[classify(model,spatial,region[:,k]).float().cpu().numpy() for k in (0,1)]
                records.extend(dict(**entry[2],seed=seed,center=center,contour=contour) for entry,center,contour in zip(portion,*scores))
    pd.DataFrame(tiles).to_csv(root/'coverage.csv',index=False); pd.DataFrame(records).to_parquet(root/'matched.parquet',index=False)
    print(pd.DataFrame(tiles).sum(numeric_only=True)); print(pd.DataFrame(records)[['error_m','error_224']].quantile([.5,.9,.95])); print(pd.DataFrame(records).assign(center_ok=lambda d:d.center.ge(.48)==d.label,contour_ok=lambda d:d.contour.ge(.48)==d.label).groupby('label')[['center_ok','contour_ok']].mean())


if __name__=='__main__': main()
