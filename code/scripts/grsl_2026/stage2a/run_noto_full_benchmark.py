"""Full Noto Peninsula external benchmark across all unique deduplicated buildings (57,872):
- M2_star (9 ckpts): centroid, contour, target_out, context_out, both_out
- M1_star (9 ckpts): prior, centroid, contour
- Frozen ImageNet Swin-Tiny (3 folds x {contour, centroid} heads): centroid, contour
- Frozen LVD-1689M DINOv3 ViT-B/16 (3 folds x {contour, centroid} heads): centroid, contour
"""
import sys
import json
import time
import hashlib
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
import torch
import timm
from safetensors.torch import load_file
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision.models import swin_t, Swin_T_Weights

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))

from moving32 import classify, protocol
from shape import prepare

DATA = protocol.DATA_ROOT
NOTO_DIR = ROOT.parents[1] / "统一建筑损毁数据集/Japan_Noto"
DINO_DIR = ROOT / "outputs/r2_dinov3_20261201"
OUT = ROOT / "outputs/r2_grsl_rev_stage2a_20261204/noto_full"
OUT.mkdir(parents=True, exist_ok=True)

SENSOR = "turkey_wv_visual_rgb"
CITIES = protocol.CITIES
SEEDS = protocol.SEEDS
PENALTIES = (0.003, 0.01, 0.03, 0.1, 0.3, 1, 3)
THRESHOLDS = np.round(np.linspace(0.1, 0.9, 81), 2)
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
WEIGHT_HASH = "1f9ed8a2378d65e24bb710ba522ac9fa7be4e036d7aefb4384ce022833926332"


def digest(path: Path) -> str:
    with path.open("rb") as s:
        return hashlib.file_digest(s, "sha256").hexdigest()


def read_tif(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read()


def load_dino(device):
    path = DINO_DIR / "timm_vitb16.safetensors"
    assert digest(path) == WEIGHT_HASH
    source = load_file(path)
    peer = timm.create_model("vit_base_patch16_dinov3.lvd1689m", pretrained=False, img_size=224)
    peer.load_state_dict(source, strict=True)
    peer.rope.periods = peer.rope.periods.bfloat16().float()
    return peer.eval().to(device)


def best_threshold(labels, scores):
    binary = scores[:, None] >= THRESHOLDS[None, :]
    ba = 50.0 * (binary[labels == 1].mean(0) + (~binary[labels == 0]).mean(0))
    score = float(max(ba))
    tied = np.flatnonzero(np.isclose(ba, score, rtol=0, atol=1e-9))
    ix = min(tied, key=lambda i: (abs(THRESHOLDS[i] - 0.5), THRESHOLDS[i]))
    return score, float(THRESHOLDS[ix])


def fit_frozen_heads():
    """Re-fit the exact 12 Turkey source-domain frozen logistic heads from frozen_vectors.npz."""
    vectors = np.load(DINO_DIR / "frozen_vectors.npz")
    ids, y = vectors["ids"], vectors["labels"]
    assert len(set(ids)) == 9169
    heads = {}
    for city in CITIES:
        manifest = json.loads((DATA / "08_splits" / f"leave_one_city_out_v3_target_{city}.json").read_text())
        train = np.isin(ids, list(map(str, manifest["source_buildings"]["train"])))
        val = np.isin(ids, list(map(str, manifest["source_buildings"]["val"])))
        for backbone in ("swin", "dino"):
            data = vectors[backbone]
            for fit_idx, fit_mode in enumerate(("centroid", "contour")):
                attempts = []
                for C in PENALTIES:
                    model = make_pipeline(
                        StandardScaler(),
                        LogisticRegression(C=C, class_weight="balanced", solver="liblinear", random_state=42, max_iter=2000),
                    )
                    model.fit(data[train, fit_idx], y[train])
                    val_scores = model.predict_proba(data[val, fit_idx])[:, 1]
                    ba, cut = best_threshold(y[val], val_scores)
                    attempts.append((ba, C, cut, model))
                ba, C, cut, model = max(attempts, key=lambda r: (r[0], -r[1]))
                heads[(backbone, city, fit_mode)] = (model, cut, C)
    print(f"Fitted {len(heads)} frozen logistic heads from frozen_vectors.npz", flush=True)
    return heads


def crop_noto(image, mask, bounds, margin=70):
    left, top, width, height = map(int, bounds[:4])
    rows = slice(max(0, top - margin), min(image.shape[0], top + height + margin))
    cols = slice(max(0, left - margin), min(image.shape[1], left + width + margin))
    patch = image[rows, cols]
    footprint = mask[rows, cols].astype("uint8")
    ys, xs = np.where(patch.any(axis=2))
    if not len(xs):
        return None
    patch = patch[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    footprint = footprint[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = footprint.shape
    side = max(h, w)
    pads = [((side - n) // 2, (side - n + 1) // 2) for n in (h, w)]
    patch = cv2.resize(np.pad(patch, [*pads, (0, 0)], mode="reflect"), (224, 224))
    footprint = cv2.resize(np.pad(footprint, pads), (224, 224), interpolation=cv2.INTER_NEAREST)
    if not footprint.any():
        return None
    selectors, _ = prepare(footprint, (0, 0))  # [prior, center, contour]
    # Branch replacement supports (same logic as probe_regions.py)
    center, contour = selectors[1], selectors[2]
    active = (center.sum(0) + contour.sum(0)) > 0
    cells = np.indices(active.shape).reshape(2, -1).T
    origin = (np.argwhere(footprint).mean(0) + 0.5) / 16.0
    radius = ((cells + 0.5 - origin) ** 2).sum(1)
    free = np.where(~active.ravel() & (footprint.reshape(14, 16, 14, 16).sum((1, 3)).ravel() == 0))[0]
    order = free[np.lexsort((free, radius[free]))]
    if len(order) >= 16:
        remote = np.zeros_like(contour).reshape(2, -1)
        remote[0, order[:4]] = 1
        remote[1, order[4:16]] = 1
        remote = remote.reshape(contour.shape)
        reg_valid = True
    else:
        remote = contour.copy()
        reg_valid = False
    # Supports stack: 0=prior, 1=center, 2=contour, 3=tgt_out, 4=ctx_out, 5=both_out
    sup6 = np.stack([
        selectors[0], selectors[1], selectors[2],
        np.stack([remote[0], contour[1]]),
        np.stack([contour[0], remote[1]]),
        remote,
    ], axis=0).astype(np.float32)
    img_chw = protocol._normalise_image(patch).transpose(2, 0, 1).astype(np.float32)
    return img_chw, sup6, reg_valid


def pool_branch(grid: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
    # grid: (B, C, 14, 14), support: (B, 2, 14, 14) -> (B, 2*C)
    w0 = support[:, 0:1] / support[:, 0:1].sum(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
    w1 = support[:, 1:2] / support[:, 1:2].sum(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
    f0 = (grid * w0).sum(dim=(-2, -1))
    f1 = (grid * w1).sum(dim=(-2, -1))
    return torch.cat([f0, f1], dim=1)


@torch.inference_mode()
def main():
    t0 = time.time()
    device = torch.device("cuda")
    manifest = pd.read_csv(NOTO_DIR / "tile_manifest.csv").set_index("sample_id")
    assert len(manifest) == 1400

    inventory = []
    for tile in sorted(manifest.index):
        content = json.loads((NOTO_DIR / "instance_labels_json" / f"{tile}_instance_damage.json").read_text())
        for item in content["annotations"]:
            assert not item["iscrowd"] and item["category_id"] in (1, 2)
            inventory.append([tile, item["id"], item["source_instance_id"], item["category_id"] - 1, item["area"]])
    full = pd.DataFrame(inventory, columns=["tile", "id", "building", "label", "area"])
    assert len(full) == 60911 and full.groupby("building").label.nunique().max() == 1
    unique = full.sort_values(["building", "area", "tile"], ascending=[True, False, True]).drop_duplicates("building").reset_index(drop=True)
    assert len(unique) == 57872
    print(f"Noto unique buildings: {len(unique)} | classes: {unique.label.value_counts().to_dict()}", flush=True)

    # Load all models once onto GPU
    frozen_heads = fit_frozen_heads()
    m2_models = [(f, s, protocol.load_model(protocol.DEFAULT_MODELS_DIR / "M2_star" / f / f"seed_{s}" / "best.pt", SENSOR, device)) for f in CITIES for s in SEEDS]
    m1_models = [(f, s, protocol.load_model(protocol.DEFAULT_MODELS_DIR / "M1_star" / f / f"seed_{s}" / "best.pt", SENSOR, device)) for f in CITIES for s in SEEDS]
    frz_swin = swin_t(weights=Swin_T_Weights.IMAGENET1K_V1).eval().to(device)
    frz_dino = load_dino(device)
    im_mean = torch.tensor(IMAGENET[0], device=device, dtype=torch.float32)[None, :, None, None]
    im_std = torch.tensor(IMAGENET[1], device=device, dtype=torch.float32)[None, :, None, None]
    print(f"Loaded all 20 models onto GPU in {time.time() - t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    # Pre-allocate compact arrays for 57,872 buildings
    meta_rows = []
    m2_scores = []  # shape per batch: (B, 9, 5) -> [center, contour, tgt_out, ctx_out, both_out]
    m1_scores = []  # shape per batch: (B, 9, 3) -> [prior, center, contour]
    frz_scores = []  # shape per batch: (B, 2 backbones, 3 folds, 2 fits, 2 reads) -> (B, 24)
    exclusions = []

    queue_meta, queue_img, queue_sup = [], [], []

    def flush():
        if not queue_img:
            return
        imgs = torch.from_numpy(np.stack(queue_img)).to(device, non_blocking=True)
        sups = torch.from_numpy(np.stack(queue_sup)).to(device, non_blocking=True)  # (B, 6, 2, 14, 14)
        B = imgs.shape[0]

        # 1. M2_star (9 ckpts x 5 supports: 1..5)
        b_m2 = np.empty((B, 9, 5), dtype=np.float32)
        for mi, (_, _, model) in enumerate(m2_models):
            with torch.autocast("cuda"):
                sp = model.backbone.forward_spatial_stage3(model.adapter(imgs, SENSOR))
                for k, slot in enumerate((1, 2, 3, 4, 5)):
                    b_m2[:, mi, k] = classify(model, sp, sups[:, slot]).float().cpu().numpy()

        # 2. M1_star (9 ckpts x 3 supports: 0..2)
        b_m1 = np.empty((B, 9, 3), dtype=np.float32)
        for mi, (_, _, model) in enumerate(m1_models):
            with torch.autocast("cuda"):
                sp = model.backbone.forward_spatial_stage3(model.adapter(imgs, SENSOR))
                for k, slot in enumerate((0, 1, 2)):
                    b_m1[:, mi, k] = classify(model, sp, sups[:, slot]).float().cpu().numpy()

        # 3. Frozen Swin & Frozen DINOv3
        imgs_norm = (imgs - im_mean) / im_std
        with torch.autocast("cuda"):
            g_swin = frz_swin.features[:6](imgs_norm).permute(0, 3, 1, 2).float()
            t_dino = frz_dino.forward_features(imgs_norm)[:, frz_dino.num_prefix_tokens:].float()
            g_dino = t_dino.transpose(1, 2).reshape(B, 768, 14, 14)
        feats = {
            "swin": (pool_branch(g_swin, sups[:, 1]).cpu().numpy(), pool_branch(g_swin, sups[:, 2]).cpu().numpy()),
            "dino": (pool_branch(g_dino, sups[:, 1]).cpu().numpy(), pool_branch(g_dino, sups[:, 2]).cpu().numpy()),
        }
        b_frz = np.empty((B, 24), dtype=np.float32)
        col = 0
        for bb in ("swin", "dino"):
            fc, fk = feats[bb]
            for city in CITIES:
                for fit_mode in ("centroid", "contour"):
                    clf, _, _ = frozen_heads[(bb, city, fit_mode)]
                    b_frz[:, col] = clf.predict_proba(fc)[:, 1]
                    b_frz[:, col + 1] = clf.predict_proba(fk)[:, 1]
                    col += 2

        meta_rows.extend(queue_meta)
        m2_scores.append(b_m2)
        m1_scores.append(b_m1)
        frz_scores.append(b_frz)
        queue_meta.clear(); queue_img.clear(); queue_sup.clear()

    tiles_grouped = list(unique.groupby("tile"))
    total_tiles = len(tiles_grouped)
    for ti, (tile, group) in enumerate(tiles_grouped, 1):
        valid = read_tif(NOTO_DIR / "valid_mask" / f"{tile}_valid_mask.tif")[0] == 1
        labels = read_tif(NOTO_DIR / "label" / f"{tile}_building_damage.tif")[0]
        image = read_tif(NOTO_DIR / "post_RGB" / f"{tile}_post_disaster.tif")[:3].transpose(1, 2, 0).copy()
        image[~valid] = 0
        content = json.loads((NOTO_DIR / "instance_labels_json" / f"{tile}_instance_damage.json").read_text())
        items = {item["id"]: item for item in content["annotations"]}
        sheet = manifest.at[tile, "source_sample_id"]
        for row in group.itertuples():
            item = items[row.id]
            shapes = [({"type": "Polygon", "coordinates": [np.asarray(ring + ring[:2]).reshape(-1, 2).tolist()]}, 1)
                      for ring in item["segmentation"] if len(ring) >= 6]
            raw = rasterize(shapes, out_shape=valid.shape).astype(bool) if shapes else np.zeros_like(valid)
            mask = raw & valid & (labels == item["category_id"])
            res = crop_noto(image, mask, item["bbox"], 70) if (mask.any() and mask.sum() == item["area"]) else None
            if res is None:
                exclusions.append([tile, row.id, row.building, int(row.label), int(raw.sum()), int(mask.sum())])
                continue
            img_chw, sup6, reg_valid = res
            queue_meta.append((tile, sheet, row.building, int(row.label), int(reg_valid)))
            queue_img.append(img_chw)
            queue_sup.append(sup6)
            if len(queue_img) == 64:
                flush()
        if ti % 100 == 0 or ti == total_tiles:
            print(f"tile {ti}/{total_tiles} | scored={len(meta_rows)} | excl={len(exclusions)} | elapsed={time.time()-t0:.1f}s", flush=True)
    flush()

    meta_df = pd.DataFrame(meta_rows, columns=["tile", "sheet", "building", "label", "region_valid"])
    m2_arr = np.concatenate(m2_scores, axis=0)
    m1_arr = np.concatenate(m1_scores, axis=0)
    frz_arr = np.concatenate(frz_scores, axis=0)

    meta_df.to_parquet(OUT / "noto_meta.parquet", index=False)
    np.save(OUT / "noto_m2_scores.npy", m2_arr)
    np.save(OUT / "noto_m1_scores.npy", m1_arr)
    np.save(OUT / "noto_frz_scores.npy", frz_arr)
    pd.DataFrame(exclusions, columns=["tile", "id", "building", "label", "raw", "agree"]).to_csv(OUT / "noto_exclusions.csv", index=False)
    # Save frozen head thresholds & column schema
    frz_meta = []
    for bb in ("swin", "dino"):
        for city in CITIES:
            for fit_mode in ("centroid", "contour"):
                _, cut, C = frozen_heads[(bb, city, fit_mode)]
                frz_meta.append(dict(backbone=bb, city=city, fit=fit_mode, cut=cut, C=C))
    (OUT / "noto_schema.json").write_text(json.dumps(dict(
        n_scored=len(meta_df),
        n_excluded=len(exclusions),
        m2_models=[(f, s) for f, s, _ in m2_models],
        m2_cols=["centroid", "contour", "target_out", "context_out", "both_out"],
        m1_models=[(f, s) for f, s, _ in m1_models],
        m1_cols=["prior", "centroid", "contour"],
        frozen_heads=frz_meta,
    ), indent=2))
    print(f"DONE NOTO FULL BENCHMARK: scored={len(meta_df)}, excl={len(exclusions)}, total={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
