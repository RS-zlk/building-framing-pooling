"""从固定测试预测（未偏移 distance==0）按SHA256选取案例，保存原评估协议的图像、轮廓与索引。"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from moving32 import protocol
from shape import prepare
from scripts.experiments.run_spatial_block_bootstrap_sensitivity import building_centers

dest = Path(__file__).resolve().parent
base = Path('outputs')
files = sorted((base / 'r2_shape_20261129').glob('Turkey*.parquet'))
grades = base / 'geometry_stratification_v1/20261010_tgrs_geometry_v1/geometry_buildings.parquet'

# 1. Extract unshifted (distance==0, seed==42) cases using the exact deterministic SHA-256 protocol
raw = pd.concat([pd.read_parquet(path).query('distance==0 and seed==42') for path in files], ignore_index=True)
assert len(raw) == 9169
meta = pd.read_parquet(grades).query("cohort=='Turkey_LOCO_v3'")
rows = raw.merge(meta[['building_id', 'label_4class', 'label_2class', 'city']], on='building_id', validate='one_to_one')
assert len(rows) == 9169 and rows.label.eq(rows.label_2class).all() and rows.city.eq(rows.fold).all()

first, second = rows.center.ge(.48).eq(rows.label), rows.contour.ge(.48).eq(rows.label)
rows['outcome'] = np.select([~first & second, first & ~second, first & second], ['Corrected', 'New error', 'Both correct'], default='Both wrong')
rows['digest'] = rows.apply(lambda row: hashlib.sha256(f"v4-case-audit|{row.fold}|{row.building_id}|{row.seed}|{row.distance}".encode()).hexdigest(), axis=1)
counts = rows.groupby(['label_4class', 'outcome']).size().rename('stratum_n').reset_index()
rows = rows.sort_values('digest').drop_duplicates(['label_4class', 'outcome']).merge(counts, on=['label_4class', 'outcome']).sort_values(['label_4class', 'outcome'])
assert len(rows) == 16

frames, _, _ = protocol.load_cohort_frames(protocol.read_json(protocol.DEFAULT_ADDENDUM_FILE))
cases = []
for row in rows.itertuples():
    frame = frames[row.cohort]
    picked = frame[frame.building_id.astype(str) == str(row.building_id)]
    assert len(picked) == 1
    batch = protocol.BaseRobustnessDataset(picked)[0]
    assert batch['label'] == row.label and str(batch['building_id']) == str(row.building_id)
    shift = (0, 0)
    mask = batch['mask'].numpy()
    regions, _ = prepare(mask, shift)
    image = batch['image'].permute(1, 2, 0).numpy()
    assert 0 <= image.min() <= image.max() <= 1 and image.shape == (224, 224, 3)
    assert tuple(regions[1:].sum(axis=(2, 3)).ravel()) == (4, 12, 4, 12)
    filename = f'{row.city}_{row.building_id}.npz'
    np.savez_compressed(dest / filename, rgb=np.rint(image * 255).astype('uint8'), mask=mask.astype('uint8'), regions=regions[1:].astype('uint8'))
    cases.append([row.label_4class, row.outcome, row.stratum_n, row.city, row.building_id, row.label, row.center, row.contour, 0, 0, row.digest, filename])

pd.DataFrame(cases, columns=['grade', 'outcome', 'stratum_n', 'city', 'building_id', 'label', 'center', 'contour', 'dy', 'dx', 'digest', 'file']).to_csv(dest / 'cases.csv', index=False)
(dest / 'input_hashes.json').write_text(json.dumps({str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in [*files, grades]}, indent=2))

# 2. Compute exact spatial_sensitivity_0px.csv with building_centers() matching spatial_shape.py
centers = building_centers()
all_tk = pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)
assert len(all_tk) == 9169 * 6
d0 = all_tk[all_tk.distance.eq(0)].copy()
d0['delta'] = d0.contour.ge(.48).eq(d0.label).astype(int) - d0.center.ge(.48).eq(d0.label).astype(int)
d0 = d0.groupby(['cohort', 'building_id', 'label']).delta.mean().reset_index()
coords = np.array([centers[int(identifier)] for identifier in d0.building_id])
results = []
for size in (500, 1000, 2000):
    rng = np.random.default_rng(20261129)
    d0[['east', 'north']] = np.floor(coords / size).astype(int)
    samples = []
    for _, city in d0.groupby('cohort'):
        agg = city.groupby(['east', 'north', 'label']).delta.agg(['sum', 'count']).unstack(fill_value=0)
        weights = rng.multinomial(len(agg), np.full(len(agg), 1 / len(agg)), size=2000)
        cnts = weights @ agg['count'].to_numpy()
        numer = weights @ agg['sum'].to_numpy()
        samples.append(np.divide(numer, cnts, out=np.full_like(numer, np.nan), where=cnts > 0).mean(1))
    boot = np.mean(samples, axis=0) * 100
    results.append([size, int(np.isfinite(boot).sum()), *np.nanpercentile(boot, [2.5, 97.5])])
summary = pd.DataFrame(results, columns=['block_m', 'valid_replicates', 'lower_pp', 'upper_pp'])
summary.to_csv(dest / 'spatial_sensitivity_0px.csv', index=False)
print("=== cases.csv ===")
print(pd.read_csv(dest / 'cases.csv')[['grade', 'outcome', 'stratum_n', 'city', 'building_id', 'center', 'contour']].to_string(index=False))
print("=== spatial_sensitivity_0px.csv ===")
print(summary.round(4).to_string(index=False))
