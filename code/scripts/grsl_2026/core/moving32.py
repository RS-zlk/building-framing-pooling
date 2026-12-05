import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scripts.experiments import run_matched_support_robustness_inference as protocol


def classify(model, spatial, support):
    pooled = []
    for channel in (0, 1):
        region = support[:, channel:channel + 1]
        vector = (spatial * region).sum((-2, -1)) / region.sum((-2, -1))
        pooled.append(model.backbone.project_pooled_stage3(vector))
    return model.head(model.mask_fusion(torch.cat(pooled, 1)))['logits_2class'].softmax(1)[:, 1]


@torch.inference_mode()
def main():
    destination = Path(__file__).resolve().parent
    cohorts, sensors, _ = protocol.load_cohort_frames(protocol.read_json(protocol.DEFAULT_ADDENDUM_FILE))
    for cohort, frame in cohorts.items():
        for fold in protocol.routing_for_cohort(cohort):
            for seed in protocol.SEEDS:
                path = destination / f'{cohort.split("/")[0]}_{fold}_{seed}.parquet'
                if path.exists():
                    continue
                sensor = sensors[cohort]
                model = protocol.load_model(protocol.DEFAULT_MODELS_DIR / 'M1_star' / fold / f'seed_{seed}' / 'best.pt', sensor, torch.device('cuda'))
                rows = []
                template = torch.as_tensor(protocol.compute_m1_support_14x14()).cuda()
                for batch in protocol.DataLoader(protocol.BaseRobustnessDataset(frame), batch_size=32, num_workers=3):
                    identifiers = list(batch['building_id'])
                    shifts = [protocol.deterministic_shift(cohort, identifier, 32) for identifier in identifiers]
                    images = torch.stack([protocol.translate_image_reflect(image, *shift) for image, shift in zip(batch['image'], shifts)]).cuda()
                    grid = [tuple(int(math.copysign(math.floor(abs(value) / 16 + 0.5), value)) for value in shift) for shift in shifts]
                    moving = torch.stack([template.roll(shift, (-2, -1)) for shift in grid])
                    fixed = template.expand(len(images), -1, -1, -1)
                    with torch.autocast('cuda'):
                        spatial = model.backbone.forward_spatial_stage3(model.adapter(images, sensor))
                        first = classify(model, spatial, fixed)
                        second = classify(model, spatial, moving)
                        if not rows:
                            reference = model(images, sensor, mask=fixed)['logits_2class'].softmax(1)[:, 1]
                            torch.testing.assert_close(first, reference)
                    rows.append(pd.DataFrame(dict(cohort=cohort, fold=fold, seed=seed, building_id=identifiers, label=batch['label'].numpy(), fixed=first.float().cpu().numpy(), moving=second.float().cpu().numpy(), dy=np.array(shifts)[:,0], dx=np.array(shifts)[:,1], grid_y=np.array(grid)[:,0], grid_x=np.array(grid)[:,1])))
                predictions = pd.concat(rows, ignore_index=True)
                assert len(predictions) == len(frame) == predictions.building_id.nunique()
                temporary = path.with_suffix('.partial')
                predictions.to_parquet(temporary, index=False)
                temporary.rename(path)
                print(path.name, len(predictions), flush=True)


if __name__ == '__main__':
    main()
