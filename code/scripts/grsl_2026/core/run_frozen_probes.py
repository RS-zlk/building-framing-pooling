"""原三城单时相跨骨干补验。运行：R2BAD python 脚本，cwd 为远端 code/。"""
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import torch
import timm
from dinov3.hub.backbones import dinov3_vitb16
from safetensors.torch import load_file
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision.models import swin_t, Swin_T_Weights

from moving32 import protocol, classify
from shape import prepare

HERE=Path(__file__).resolve().parent
DATA=protocol.DATA_ROOT
CITIES=protocol.CITIES
SENSOR="turkey_wv_visual_rgb"
PENALTIES=(.003,.01,.03,.1,.3,1,3)
THRESHOLDS=np.round(np.linspace(.1,.9,81),2)
TWO_READS=("centroid","contour")
WEIGHT_HASH="1f9ed8a2378d65e24bb710ba522ac9fa7be4e036d7aefb4384ce022833926332"
IMAGENET=((.485,.456,.406),(.229,.224,.225))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def load_dino():
    path=HERE/"timm_vitb16.safetensors"
    assert digest(path)==WEIGHT_HASH
    original=dinov3_vitb16(pretrained=False)
    state=original.state_dict()
    source=load_file(path)
    copied=set()
    for name,value in source.items():
        mapped=name.replace("reg_token","storage_tokens").replace(".gamma_1",".ls1.gamma").replace(".gamma_2",".ls2.gamma")
        assert state[mapped].shape==value.shape, name
        state[mapped]=value
        copied.add(mapped)
    supplemental=set(state)-copied
    assert supplemental=={"mask_token","rope_embed.periods"}|{f"blocks.{i}.attn.qkv.{name}" for i in range(12) for name in ("bias","bias_mask")}
    for key in supplemental:
        if key.endswith(".bias"):
            state[key].zero_()
    state["mask_token"].zero_()  # 无掩码输入，mask token 不参与。
    state["rope_embed.periods"]=state["rope_embed.periods"].bfloat16().float()
    original.load_state_dict(state,strict=True)
    # 按 timm 模型卡把 RoPE 周期复原为 Meta 的 bfloat16 精度，再比较转换前后的空间特征。
    peer=timm.create_model("vit_base_patch16_dinov3.lvd1689m",pretrained=False,img_size=224)
    peer.load_state_dict(source,strict=True)
    peer.rope.periods=peer.rope.periods.bfloat16().float()
    rng=torch.Generator().manual_seed(20261201)
    example=torch.randn(2,3,224,224,generator=rng)
    with torch.inference_mode():
        a=original.eval().forward_features(example)["x_norm_patchtokens"]
        b=peer.eval().forward_features(example)[:,peer.num_prefix_tokens:]
    assert a.shape==b.shape==(2,196,768)
    cosine=torch.nn.functional.cosine_similarity(a,b,dim=-1)
    audit={"min_patch_cosine":float(cosine.min()),"mean_patch_cosine":float(cosine.mean()),
           "max_abs_difference":float((a-b).abs().max())}
    print("DINO conversion parity",audit,flush=True)
    assert audit["min_patch_cosine"]>.999,audit
    return original,audit


def frames():
    index=DATA/"09_metadata"/"turkey_worldview_loco_v3_base.parquet"
    frame=protocol.read_metadata(index)
    assert len(frame)==9169 and frame.building_id.astype(str).is_unique
    for key in ("image_path","mask_path"):
        if not all((DATA/p).is_file() for p in frame[key]):
            archived=frame[key].str.replace("07_model_ready_dataset/","07_model_ready_dataset_archive/",n=1,regex=False)
            assert all((DATA/p).is_file() for p in archived)
            frame[key]=archived
    manifests={}
    for city in CITIES:
        path=DATA/"08_splits"/f"leave_one_city_out_v3_target_{city}.json"
        manifest=protocol.read_json(path)
        manifests[city]={key:set(map(str,items)) for key,items in manifest["source_buildings"].items() if key in ("train","val")}
        manifests[city]["test"]=set(map(str,manifest["target_buildings"]["test"]))
        sets=manifests[city]
        assert not (sets["train"]&sets["test"] or sets["val"]&sets["test"] or sets["train"]&sets["val"])
        assert sets["train"]|sets["val"]|sets["test"]==set(frame.building_id.astype(str))
    return frame,manifests


def loader(frame):
    return protocol.DataLoader(protocol.BaseRobustnessDataset(frame),batch_size=64,num_workers=4)


def normalize(images):
    mean,std=(images.new_tensor(v)[None,:,None,None] for v in IMAGENET)
    return (images-mean)/std


def supports(mask_batch, device):
    arrays=np.asarray([prepare(m.numpy(),(0,0))[0][1:] for m in mask_batch])
    assert arrays.shape[1:]==(2,2,14,14)
    assert np.all(arrays.sum((-1,-2))==[4,12])
    return torch.from_numpy(arrays).to(device=device,dtype=torch.float32)


def swin_grid(swin,images):
    return swin.features[:6](images).permute(0,3,1,2)


def dino_grid(dino,images):
    tokens=dino.forward_features(images)["x_norm_patchtokens"]
    assert tokens.shape[1:]==(196,768)
    return tokens.transpose(1,2).reshape(-1,768,14,14)


def balanced(y,scores,threshold):
    pred=np.asarray(scores)>=threshold
    return 50*((~pred[y==0]).mean()+pred[y==1].mean())


@torch.inference_mode()
def extract(frame,swin,dino):
    ids,labels,cache=[],[],{"swin":[],"dino":[]}
    for idx,batch in enumerate(loader(frame)):
        images=normalize(batch["image"].cuda())
        masks=supports(batch["mask"],images.device)
        ids.extend(batch["building_id"])
        labels.extend(batch["label"].numpy())
        for name,net,grid in (("swin",swin,swin_grid),("dino",dino,dino_grid)):
            with torch.autocast("cuda",dtype=torch.bfloat16):
                features=grid(net,images).float()
            pooled=torch.einsum("bmrhw,bchw->bmrc",masks,features)/masks.sum((-2,-1))[...,None]
            cache[name].append(pooled.flatten(2).cpu().numpy())
        if idx%25==0:
            print("features",idx*64,flush=True)
    np.savez(HERE/"frozen_vectors.npz",ids=ids,labels=labels,**{k:np.concatenate(v) for k,v in cache.items()})


@torch.inference_mode()
def main_validation(frame,manifest,smoke):
    rows=[]
    for city,parts in manifest.items():
        val_frame=frame[frame.building_id.astype(str).isin(parts["val"])]
        models={seed:protocol.load_model(protocol.DEFAULT_MODELS_DIR/"M2_star"/city/f"seed_{seed}"/"best.pt",SENSOR,torch.device("cuda"))
                for seed in protocol.SEEDS}
        for batch in loader(val_frame.head(24) if smoke else val_frame):
            images=batch["image"].cuda()
            footprint=supports(batch["mask"],images.device)[:,1]
            for seed,net in models.items():
                with torch.autocast("cuda"):
                    feature=net.backbone.forward_spatial_stage3(net.adapter(images,SENSOR))
                    probabilities=classify(net,feature,footprint).float().cpu().numpy()
                rows.extend(dict(fold=city,seed=seed,id=i,label=y,score=p)
                            for i,y,p in zip(batch["building_id"],batch["label"].tolist(),probabilities))
        print("main source validation",city,flush=True)
    pd.DataFrame(rows).to_csv(HERE/"main_source_predictions.csv",index=False)


def run():
    torch.manual_seed(20261201)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    frame,manifest=frames()
    dino,audit=load_dino()
    swin=swin_t(weights=Swin_T_Weights.IMAGENET1K_V1)
    dino,swin=dino.eval().requires_grad_(False).cuda(),swin.eval().requires_grad_(False).cuda()
    smoke=bool(os.environ.get("R2_SMOKE"))
    (HERE/"run_config.json").write_text(json.dumps(dict(
        dino_release="timm/vit_base_patch16_dinov3.lvd1689m",dino_weights_sha256=WEIGHT_HASH,parity=audit,
        dinov3_source=subprocess.check_output(["git","-C",str(HERE/"dinov3_source"),"rev-parse","HEAD"],text=True).strip(),
        mean_std=IMAGENET,fp="bf16 autocast, fp32 pooling",split_sizes={k:{p:len(v) for p,v in z.items()} for k,z in manifest.items()},
        trigger="mean >= 3.00 pp AND at least 2 folds >= 3.00 pp; compare DINO contour-fit/contour-read and 3-seed FI at .48 on source validation",
        script_sha256=digest(Path(__file__))),indent=2))
    extract(frame.head(24) if smoke else frame,swin,dino)
    main_validation(frame,manifest,smoke)


if __name__=="__main__":
    run()
