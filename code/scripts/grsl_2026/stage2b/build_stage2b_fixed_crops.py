"""Step 1 of Stage 2B: Crop 64m, 96m, 128m fixed-center RGB patches for all 6,244 Antakya + Kahramanmaras buildings."""
import json
import time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
import tifffile

ROOT = Path("/path/to/project")
DATA = ROOT / "datasets/R2_BDA"
CODE = ROOT / "code"
OUT = CODE / "outputs/r2_grsl_rev_stage2b_20261204"
OUT.mkdir(parents=True, exist_ok=True)

WIDTHS = (64, 96, 128)


def main():
    t0 = time.time()
    meta = pd.read_parquet(DATA / "09_metadata/stage1_source_only_target_nurdagi.parquet")
    meta["building_id"] = meta["building_id"].astype(str)
    geom = pd.read_csv(
        CODE / "outputs/geometry_stratification_v1/20261010_tgrs_geometry_v1/geometry_buildings.csv",
        dtype={"building_id": str},
    )
    geom_tr = geom[geom["cohort"] == "Turkey_LOCO_v3"][["building_id", "coord_x_m", "coord_y_m"]].drop_duplicates("building_id")
    df = meta.merge(geom_tr, on="building_id", how="left")
    assert len(df) == 6244 and df["coord_x_m"].notna().all(), f"Missing coords: {df['coord_x_m'].isna().sum()}"

    # Index all 13 raw WorldView-2 scenes
    vis_dir = DATA / "01_原始数据/turkey_worldview/visual"
    scenes = []
    for p in sorted(vis_dir.rglob("*.tif")):
        with rasterio.open(p) as src:
            scenes.append(dict(path=p, bounds=src.bounds, res=src.res[0], width=src.width, height=src.height, transform=src.transform))
    assert len(scenes) == 13

    # Assign each building to the scene with the largest margin to scene edges
    scene_idx = []
    margins = []
    for x, y in zip(df["coord_x_m"].to_numpy(), df["coord_y_m"].to_numpy()):
        best_i, best_m = -1, -1e9
        for i, sc in enumerate(scenes):
            b = sc["bounds"]
            m = min(x - b.left, b.right - x, y - b.bottom, b.top - y)
            if m > best_m:
                best_m = m
                best_i = i
        assert best_m >= 0, f"Point ({x},{y}) outside all scenes!"
        scene_idx.append(best_i)
        margins.append(best_m)
    df["scene_idx"] = scene_idx
    df["edge_margin_m"] = margins
    print(f"Assigned all 6,244 buildings to scenes | min margin={min(margins):.1f}m | <32m={(np.array(margins)<32).sum()} | <48m={(np.array(margins)<48).sum()} | <64m={(np.array(margins)<64).sum()}", flush=True)

    # Create a single shared dummy 224x224 mask (M1_star uses fixed compute_m1_support_14x14() independent of mask pixels)
    dummy_mask_rel = "dummy_mask_224.tif"
    dummy_mask_path = OUT / dummy_mask_rel
    dm = np.zeros((224, 224), dtype=np.uint8)
    dm[96:128, 96:128] = 255
    tifffile.imwrite(dummy_mask_path, dm)

    # Create directories
    for w in WIDTHS:
        (OUT / f"crops_{w}m").mkdir(parents=True, exist_ok=True)

    # Crop scene-by-scene so each huge GeoTIFF is opened only ONCE
    n_written = {w: 0 for w in WIDTHS}
    n_padded = {w: 0 for w in WIDTHS}
    for si, group in df.groupby("scene_idx"):
        sc = scenes[si]
        with rasterio.open(sc["path"]) as src:
            H, W_img = src.height, src.width
            gsd = src.res[0]
            for row in group.itertuples():
                col_f, row_f = ~src.transform * (row.coord_x_m, row.coord_y_m)
                cx, cy = float(col_f), float(row_f)
                bid = row.building_id
                for w_m in WIDTHS:
                    out_p = OUT / f"crops_{w_m}m" / f"{bid}.tif"
                    if out_p.exists():
                        n_written[w_m] += 1
                        continue
                    side = int(round(w_m / gsd))
                    left = int(np.floor(cx - (side - 1) / 2.0 + 0.5))
                    top = int(np.floor(cy - (side - 1) / 2.0 + 0.5))
                    x0, x1 = max(0, left), min(W_img, left + side)
                    y0, y1 = max(0, top), min(H, top + side)
                    pads = (max(0, -top), max(0, top + side - H), max(0, -left), max(0, left + side - W_img))
                    win = Window(x0, y0, x1 - x0, y1 - y0)
                    arr = src.read([1, 2, 3], window=win).transpose(1, 2, 0)
                    if any(pads):
                        n_padded[w_m] += 1
                        arr = cv2.copyMakeBorder(arr, *pads, cv2.BORDER_REFLECT_101)
                    assert arr.shape[:2] == (side, side), f"bad shape {arr.shape} vs {side}"
                    resized = cv2.resize(arr, (224, 224), interpolation=cv2.INTER_LINEAR)
                    assert resized.any(), f"all-zero crop {bid} at {w_m}m"
                    tifffile.imwrite(out_p, resized)
                    n_written[w_m] += 1
        print(f"Scene {si+1}/13 done ({len(group)} bldgs) | elapsed={time.time()-t0:.1f}s", flush=True)

    # Write metadata parquets for 11_train_r2bda.py
    for w_m in WIDTHS:
        assert n_written[w_m] == 6244
        m_df = meta.copy()
        m_df["image_path"] = [f"crops_{w_m}m/{b}.tif" for b in m_df["building_id"]]
        m_df["mask_path"] = dummy_mask_rel
        m_df.to_parquet(OUT / f"meta_{w_m}m.parquet", index=False)
    stats = dict(n_buildings=6244, n_written=n_written, n_padded=n_padded, elapsed_s=round(time.time() - t0, 1))
    (OUT / "crop_build_stats.json").write_text(json.dumps(stats, indent=2))
    print("DONE BUILDING STAGE 2B CROPS:", json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
