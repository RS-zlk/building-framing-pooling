"""research workstation/R2BAD 只读冻结输入，stdout 输出固定视野轮廓读出；R2_SMOKE=1 仅一瓦片。"""
from pathlib import Path
import os, sys, json, csv
root=Path(__file__).resolve().parents[3]
os.chdir(root)
sys.path.insert(0, str(root))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'core'))
import cv2
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
import torch
from run_valid_percentiles import fixed_crop
from run_same_crop import WEIGHTS, OLD, classify, protocol, sensor, data, read, geometry
from shape import prepare

@torch.inference_mode()
def main():
    inv=pd.read_csv(OLD/'inventory.csv').query("kind=='ref'")
    assert len(inv)==4188 and inv.tile.nunique()==114 and inv.usable.all()
    if os.environ.get('R2_SMOKE'): inv=inv[inv.tile==inv.tile.min()]
    models={s:protocol.load_model(p,sensor,torch.device('cuda')) for s,p in WEIGHTS.items()}
    writer=csv.writer(sys.stdout); writer.writerow(['tile','id','label','mode','seed','score','zero_padding','valid_all','mask_nonempty','extent_unpadded_valid'])
    queue=[]
    def replay():
        if not queue:return
        images=torch.tensor(np.stack([q[1] for q in queue])).cuda()
        supports=torch.tensor(np.stack([q[2] for q in queue])).cuda()
        for seed,model in models.items():
            with torch.autocast('cuda'):
                spatial=model.backbone.forward_spatial_stage3(model.adapter(images,sensor))
                probs=classify(model,spatial,supports).float().cpu().numpy()
            for q,p in zip(queue,probs): writer.writerow([*q[0][:4],seed,float(p),*q[0][4:]])
        queue.clear()
    for tile,items in inv.groupby('tile'):
        with rasterio.open(data/'post_RGB'/f'{tile}_post_disaster.tif') as ds:
            image=ds.read([1,2,3]).transpose(1,2,0); gsd=ds.res[0]; assert abs(gsd-ds.res[1])<1e-6
        valid=read(data/'valid_mask'/f'{tile}_valid_mask.tif')[0]==1
        objects={o['id']:o for o in json.loads((data/'instance_labels_json'/f'{tile}_instance_damage.json').read_text())['annotations']}
        for item in items.itertuples():
            rings=objects[item.id]['segmentation']; polygons=[{'type':'Polygon','coordinates':[np.asarray(r+r[:2]).reshape(-1,2).tolist()]} for r in rings if len(r)>=6]
            mask=rasterize(polygons,out_shape=valid.shape).astype(np.uint8); point=np.argwhere(mask).mean(0)[::-1]
            geom=geometry(image,cv2.boundingRect(mask),round(35/gsd)); assert geom is not None
            ey0,ey1,ex0,ex1,epads,_=geom
            extent_ok=bool(not any(x for p in epads for x in p) and valid[ey0:ey1,ex0:ex1].all() and ex0>0 and ey0>0 and ex1<valid.shape[1] and ey1<valid.shape[0])
            for width in (64,96,128):
                side=round(width/gsd); left,top=np.floor(np.array(point)-(side-1)/2+.5).astype(int)
                h,w=valid.shape; x0,x1=max(0,left),min(w,left+side); y0,y1=max(0,top),min(h,top+side)
                pads=(max(0,-top),max(0,top+side-h),max(0,-left),max(0,left+side-w))
                image_crop=fixed_crop(image,valid,point,side)
                m=cv2.copyMakeBorder(mask[y0:y1,x0:x1],*pads,cv2.BORDER_CONSTANT,value=0)
                m=cv2.resize(m,(224,224),interpolation=cv2.INTER_NEAREST)>0
                nonempty=bool(m.any()); assert nonempty,(tile,item.id,width)
                support=prepare(m,(0,0))[0][2]
                strictly_interior=bool(not any(pads) and left>0 and top>0 and left+side<w and top+side<h)
                queue.append(((tile,item.id,item.label,str(width),strictly_interior,bool(valid[y0:y1,x0:x1].all()),nonempty,extent_ok),image_crop,support))
                if len(queue)>=32: replay()
        replay(); print(f'{tile}: {len(items)} refs',file=sys.stderr,flush=True)
    replay()
main()
