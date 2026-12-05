from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.experiments import run_matched_support_robustness_inference as protocol


def measure(item):
    cohort, identifier, label, filename = item
    mask = np.squeeze(protocol.tifffile.imread(protocol.DATA_ROOT / filename))
    mask = (mask > 0).astype(np.float32)
    mask = protocol.A.Resize(224,224)(image=mask,mask=mask)['mask']
    before = protocol.compute_m2_support_14x14(mask).astype(bool)
    records = []
    for operation in ('erosion','dilation'):
        for steps in (3,5):
            altered,audit = protocol.perturb_footprint_mask(mask,dict(id=operation,type='binary_'+operation+'_3x3',iterations=steps),cohort,identifier)
            after = protocol.compute_m2_support_14x14(altered).astype(bool)
            changes = (before & ~after).sum(axis=(1,2))
            records.append((cohort,identifier,label,operation,steps,int(changes[0]),int(changes[1]),audit['centroid_fallback_applied']))
    return records


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    frames,_,_ = protocol.load_cohort_frames(protocol.read_json(protocol.DEFAULT_ADDENDUM_FILE))
    tasks = [(cohort,str(row.building_id),row.label_2class,row.mask_path) for cohort,frame in frames.items() for row in frame.itertuples()]
    with ProcessPoolExecutor(4) as pool:
        records = [row for batch in pool.map(measure,tasks,chunksize=32) for row in batch]
    data = pd.DataFrame(records,columns=['cohort','building_id','label','operation','steps','interior_replaced','context_replaced','fallback'])
    assert len(data)==44760 and not data.duplicated(['cohort','building_id','operation','steps']).any()
    data.to_parquet(root/'morphology.parquet',index=False)
    data['both_same'] = (data.interior_replaced+data.context_replaced)==0
    print(data.groupby([data.cohort.str.split('/').str[0],'operation','steps']).agg(unchanged=('both_same','mean'),interior=('interior_replaced','mean'),context=('context_replaced','mean'),fallback_count=('fallback','sum')).round(4))
