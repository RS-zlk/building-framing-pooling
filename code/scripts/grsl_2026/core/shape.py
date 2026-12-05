from pathlib import Path
import math
import numpy as np
import pandas as pd
import torch
from moving32 import classify, protocol


def nearest(value):
    return int(math.copysign(math.floor(abs(value)+0.5),value))


def prepare(mask, shift):
    moved = protocol.shift_zero_filled(mask,*shift)
    centroid = (np.array(np.nonzero(moved)).mean(axis=1)+0.5)/16-7
    rounded = np.array([nearest(value) for value in centroid])
    legal = rounded.clip(-5,5)
    template = protocol.compute_m1_support_14x14()
    center = np.roll(template,legal,(1,2))
    prior = np.roll(template,[nearest(value/16) for value in shift],(1,2))
    contour = protocol.compute_m2_support_14x14(moved)
    offsets = [np.linalg.norm(np.argwhere(center[channel]).mean(0)-np.argwhere(contour[channel]).mean(0)) for channel in (0,1)]
    return np.stack([prior,center,contour]), [*offsets,bool((legal!=rounded).any())]


@torch.inference_mode()
def run():
    root=Path(__file__).resolve().parent
    frames,sensors,_=protocol.load_cohort_frames(protocol.read_json(protocol.DEFAULT_ADDENDUM_FILE))
    for cohort,frame in frames.items():
        for fold in protocol.routing_for_cohort(cohort):
            models={seed:protocol.load_model(protocol.DEFAULT_MODELS_DIR/'M2_star'/fold/f'seed_{seed}'/'best.pt',sensors[cohort],torch.device('cuda')) for seed in protocol.SEEDS}
            collected=[]
            for batch in protocol.DataLoader(protocol.BaseRobustnessDataset(frame),batch_size=32,num_workers=3):
                ids=batch['building_id']
                for distance in (0,32):
                    shifts=[protocol.deterministic_shift(cohort,identifier,distance) for identifier in ids]
                    images=torch.stack([protocol.translate_image_reflect(image,*shift) for image,shift in zip(batch['image'],shifts)]).cuda()
                    pairs=[prepare(mask.numpy(),shift) for mask,shift in zip(batch['mask'],shifts)]
                    supports=torch.as_tensor(np.stack([pair[0] for pair in pairs])).cuda()
                    audit=np.array([pair[1] for pair in pairs])
                    for seed,model in models.items():
                        with torch.autocast('cuda'):
                            spatial=model.backbone.forward_spatial_stage3(model.adapter(images,sensors[cohort]))
                            scores=[classify(model,spatial,supports[:,channel]).float().cpu().numpy() for channel in range(3)]
                        collected.append(pd.DataFrame(dict(cohort=cohort,fold=fold,seed=seed,building_id=ids,distance=distance,label=batch['label'].numpy(),prior=scores[0],center=scores[1],contour=scores[2],interior_gap=audit[:,0],context_gap=audit[:,1],clamped=audit[:,2])))
            table=pd.concat(collected,ignore_index=True)
            assert len(table)==len(frame)*6 and not table.duplicated(['building_id','distance','seed']).any()
            dest=root/f'{cohort.split("/")[0]}_{fold}.parquet'
            table.to_parquet(dest.with_suffix('.tmp'),index=False)
            dest.with_suffix('.tmp').rename(dest)
            print(dest.name,len(table),flush=True)


if __name__=='__main__':
    run()
