"""在逐折任务微调的Swin前两级特征上，对比面积加权多边形与同面积质心方窗。"""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from moving32 import protocol
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

root=Path(__file__).resolve().parent

def areas(masks,step):
    count,height,width=masks.shape
    assert height==width==224
    mass=masks.sum((1,2)); assert mass.min()>0
    coords=torch.arange(width,device=masks.device,dtype=masks.dtype)+.5
    centers=torch.stack(((masks.sum(2)*coords).sum(1)/mass,(masks.sum(1)*coords).sum(1)/mass),1)
    side=mass.sqrt()[:,None];lower=centers-side/2;clipped=lower.clamp(min=0).minimum(224-side);moved=(lower-clipped).abs().amax(1)>.001
    edge=torch.arange(0,224,step,device=masks.device)[None,None,:];lo=clipped[:,:,None];hi=lo+side[:,:,None]
    cover=((edge+step).minimum(hi)-edge.maximum(lo)).clamp(min=0);square=cover[:,0,:,None]*cover[:,1,None,:]
    poly=torch.nn.functional.avg_pool2d(masks[:,None],step,stride=step)[:,0]*step**2
    assert torch.allclose(poly.sum((1,2)),square.sum((1,2)),rtol=1e-5,atol=.005)
    return torch.stack((poly,square),1)/mass[:,None,None,None],moved

@torch.inference_mode()
def extract(frame,model,sensor):
    rows=[];vectors={4:[],8:[]}
    for batch in protocol.DataLoader(protocol.BaseRobustnessDataset(frame),batch_size=32,num_workers=3):
        masks=batch['mask'].cuda().float();features=model.adapter(batch['image'].cuda(),sensor)
        for layer in range(4):
            features=model.backbone.model.features[layer](features)
            if layer not in (1,3):continue
            step=4 if layer==1 else 8;weights,moved=areas(masks,step);assert features.shape[1:]==(224//step,224//step,96 if step==4 else 192)
            vectors[step].append(torch.einsum('bmhw,bhwc->bmc',weights,features).cpu().numpy())
        rows.extend(zip(batch['building_id'],batch['label'].tolist(),moved.cpu().tolist()))
    return pd.DataFrame(rows,columns=['id','label','clamped']),{step:np.concatenate(blocks) for step,blocks in vectors.items()}

def main():
    torch.manual_seed(42);torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    frames,sensors,paths=protocol.load_cohort_frames(protocol.read_json(protocol.DEFAULT_ADDENDUM_FILE));turkey=pd.concat([frame for cohort,frame in frames.items() if cohort.startswith('Turkey')]);
    provenance={'input_sha256':{path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},'checkpoints':{}}
    for city in protocol.CITIES:
        target_key='Turkey_LOCO_primary/'+city;external_key='H3_Venezuela_historical_external/all';manifest=json.loads((protocol.DATA_ROOT/'08_splits'/f'leave_one_city_out_v3_target_{city}.json').read_text());ids=manifest['source_buildings']['train'];train=protocol.preserve_requested_order(turkey,[str(value) for value in ids]);target=frames[target_key];assert len(train)==len(ids) and not set(train.building_id)&set(target.building_id)
        checkpoint=protocol.DEFAULT_MODELS_DIR/'M2_star'/city/'seed_42'/'best.pt';provenance['checkpoints'][city]=hashlib.sha256(checkpoint.read_bytes()).hexdigest();results=[]
        model=protocol.load_model(checkpoint,sensors[target_key],torch.device('cuda'));meta,features=extract(train,model,sensors[target_key]);heads={}
        for step in (4,8):
            heads[step]=make_pipeline(StandardScaler(),LogisticRegression(C=1,class_weight='balanced',solver='liblinear',random_state=42,max_iter=2000));heads[step].fit(features[step][:,0],meta.label);assert heads[step][-1].n_iter_[0]<2000
        for domain,key,frame in [('Turkey',target_key,target),('Venezuela',external_key,frames[external_key])]:
            test_model=model if domain=='Turkey' else protocol.load_model(checkpoint,sensors[key],torch.device('cuda'));meta,features=extract(frame,test_model,sensors[key]);
            for step in (4,8):
                table=meta.assign(domain=domain,fold=city,step=step,ntrain=len(train));table['poly']=heads[step].predict_proba(features[step][:,0])[:,1];table['square']=heads[step].predict_proba(features[step][:,1])[:,1];results.append(table)
        final=pd.concat(results,ignore_index=True);final.to_parquet(root/f'{city}.parquet',index=False);print(city,len(final),flush=True)
    (root/'provenance.json').write_text(json.dumps(provenance,indent=2))

if __name__=='__main__':main()
