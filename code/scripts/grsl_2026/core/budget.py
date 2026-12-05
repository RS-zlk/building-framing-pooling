from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import distance_transform_edt
from moving32 import classify, protocol


budgets = [(2,6),(4,12),(8,8),(8,24)]


def supports(mask):
    coverage=mask.reshape(14,16,14,16).mean(axis=(1,3)).ravel()
    indices=np.arange(196)
    covered=indices[coverage>0]
    ranked=covered[np.lexsort((covered,-coverage[covered]))]
    center=np.argwhere(mask>0).mean(0)/16
    radius=((np.stack(np.unravel_index(indices,(14,14)),axis=1)+.5-center)**2).sum(1)
    fill=np.lexsort((indices,radius))
    interior_order=np.concatenate((ranked,fill[coverage[fill]==0]))
    distances=distance_transform_edt(mask==0)[8::16,8::16].ravel()
    exterior_order=np.lexsort((indices,distances))
    selections=[]
    for inside,outside in budgets:
        selection=np.zeros((2,196),dtype=np.float32)
        selection[0,interior_order[:inside]]=1
        eligible=exterior_order[(coverage[exterior_order]==0)&(selection[0,exterior_order]==0)]
        selection[1,eligible[:outside]]=1
        selections.append(selection.reshape(2,14,14))
    original=protocol.compute_m2_support_14x14(mask)
    assert np.array_equal(selections[1],original)
    return np.stack(selections),len(covered)


@torch.inference_mode()
def run():
    root=Path(__file__).resolve().parent
    frames,sensors,_=protocol.load_cohort_frames(protocol.read_json(protocol.DEFAULT_ADDENDUM_FILE))
    for cohort,frame in frames.items():
        for fold in protocol.routing_for_cohort(cohort):
            sensor=sensors[cohort]
            models={seed:protocol.load_model(protocol.DEFAULT_MODELS_DIR/'M2_star'/fold/f'seed_{seed}'/'best.pt',sensor,torch.device('cuda')) for seed in protocol.SEEDS}
            records=[]
            for batch in protocol.DataLoader(protocol.BaseRobustnessDataset(frame),batch_size=32,num_workers=3):
                geometry=[supports(mask.numpy()) for mask in batch['mask']]
                masks=torch.from_numpy(np.stack([item[0] for item in geometry])).cuda()
                feasible=(masks.sum((-1,-2)).cpu().numpy()==np.array(budgets)).all(axis=(1,2))
                images=batch['image'].cuda()
                for seed,model in models.items():
                    with torch.autocast('cuda'):
                        spatial=model.backbone.forward_spatial_stage3(model.adapter(images,sensor))
                        scores={f'p{inside}_{outside}':classify(model,spatial,masks[:,index]).float().cpu().numpy() for index,(inside,outside) in enumerate(budgets)}
                    records.append(pd.DataFrame(dict(cohort=cohort,building_id=batch['building_id'],label=batch['label'].numpy(),seed=seed,fold=fold,covered=[item[1] for item in geometry],feasible=feasible,**scores)))
            table=pd.concat(records,ignore_index=True)
            dest=root/f'{cohort.split("/")[0]}_{fold}.parquet'
            assert len(table)==3*len(frame) and not table.duplicated(['building_id','seed']).any()
            table.to_parquet(dest.with_suffix('.tmp'),index=False)
            dest.with_suffix('.tmp').rename(dest)
            print(dest.name,len(table),flush=True)


if __name__=='__main__':
    run()
