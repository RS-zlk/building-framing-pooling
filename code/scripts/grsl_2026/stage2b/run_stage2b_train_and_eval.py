"""Stage 2B Master Pipeline:
1. Train 9 fixed-width Swin-Tiny (M1_star) models (64m, 96m, 128m x seeds 42, 43, 44) on Antakya + Kahramanmaras
   using the exact original 11_train_r2bda.py script & R1_CE_baseline recipe.
2. Select per-width source-validation threshold tau_W (0.10..0.90, step 0.01) strictly on source val split.
3. Evaluate all 9 trained models on Nurdagi 4,188 tile instances (114 tiles, native valid-pixel 1st-99th stretch)
   across 64m / 96m / 128m x {centroid, contour}, computing 114-tile paired bootstrap CIs (2,000 replicates).
"""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from sklearn.metrics import roc_auc_score
import tifffile
import torch

ROOT = Path("/path/to/project")
DATA = ROOT / "datasets/R2_BDA"
CODE = ROOT / "code"
OUT = CODE / "outputs/r2_grsl_rev_stage2b_20261204"
PY = "/path/to/python"

sys.path.insert(0, str(CODE))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))

from moving32 import classify, protocol
from shape import prepare
from run_valid_percentiles import fixed_crop, normalize as vp_normalize, OLD as VP_OLD, data as NURDAGI_DATA, read as vp_read

WIDTHS = (64, 96, 128)
SEEDS = (42, 43, 44)
SENSOR = "turkey_wv_visual_rgb"
SPLIT_MANIFEST = DATA / "08_splits/leave_one_city_out_v3_target_nurdagi.json"
THRESHOLDS = np.round(np.linspace(0.10, 0.90, 81), 2)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_completed(run_dir: Path, expected_epochs: int = 80) -> bool:
    pt = run_dir / "best.pt"
    hist = run_dir / "history.csv"
    meta = run_dir / "run_metadata.json"
    if not (pt.exists() and hist.exists() and meta.exists()):
        return False
    try:
        df = pd.read_csv(hist)
        m = json.loads(meta.read_text())
        return len(df) >= expected_epochs and m.get("status") == "completed"
    except Exception:
        return False


def train_all():
    timings = {}
    for w in WIDTHS:
        meta_path = OUT / f"meta_{w}m.parquet"
        assert meta_path.exists(), f"Missing {meta_path}"
        for seed in SEEDS:
            run_dir = OUT / "models" / f"w{w}m" / f"seed_{seed}"
            key = f"w{w}m/seed_{seed}"
            if is_completed(run_dir):
                print(f"[SKIP] {key} already completed", flush=True)
                timings[key] = dict(status="skipped_existing", sha256=sha256(run_dir / "best.pt"))
                continue
            run_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                PY, str(CODE / "scripts/11_train_r2bda.py"),
                "--metadata", str(meta_path),
                "--data-root", str(OUT),
                "--sensor", SENSOR,
                "--split-manifest", str(SPLIT_MANIFEST),
                "--split-mode", "source",
                "--backbone", "swin_tiny",
                "--pretrained-backbone",
                "--mask-mode", "matched_support_14x14",
                "--mask-ablation", "M1_star",
                "--loss-type", "ce",
                "--damage-weight", "1.0",
                "--batch-size", "32",
                "--lr", "1e-4",
                "--weight-decay", "1e-4",
                "--epochs", "80",
                "--selection-metric", "binary_balanced_accuracy",
                "--balance-mode", "sampler",
                "--augmentation-preset", "standard",
                "--no-use-ema",
                "--amp",
                "--allow-existing-output",
                "--num-workers", "4",
                "--pin-memory",
                "--persistent-workers",
                "--prefetch-factor", "2",
                "--seed", str(seed),
                "--output-dir", str(run_dir),
            ]
            t0 = time.time()
            print(f"[TRAIN START] {key}", flush=True)
            log_file = run_dir / "train_stdout.log"
            with log_file.open("w") as lf:
                proc = subprocess.run(cmd, cwd=str(CODE), stdout=lf, stderr=subprocess.STDOUT)
            dt = time.time() - t0
            if proc.returncode != 0 or not is_completed(run_dir):
                raise RuntimeError(f"Training failed for {key} (rc={proc.returncode}); check {log_file}")
            meta = json.loads((run_dir / "run_metadata.json").read_text())
            best_val = meta.get("results", {}).get("best_validation_score")
            best_ep = meta.get("results", {}).get("best_epoch")
            h = sha256(run_dir / "best.pt")
            timings[key] = dict(status="trained", elapsed_s=round(dt, 1), best_epoch=best_ep, best_val_ba=best_val, sha256=h)
            print(f"[TRAIN DONE] {key} | {dt/60:.1f} min | best_ep={best_ep} | val_BA={best_val:.4f}", flush=True)
    (OUT / "train_summary.json").write_text(json.dumps(timings, indent=2))
    return timings


@torch.inference_mode()
def select_source_val_thresholds():
    device = torch.device("cuda")
    manifest = json.loads(SPLIT_MANIFEST.read_text())
    val_ids = set(map(str, manifest["source_buildings"]["val"]))
    central = torch.from_numpy(protocol.compute_m1_support_14x14()).to(device)
    thr_info = {}
    for w in WIDTHS:
        meta = pd.read_parquet(OUT / f"meta_{w}m.parquet")
        meta["building_id"] = meta["building_id"].astype(str)
        vdf = meta[meta["building_id"].isin(val_ids)].reset_index(drop=True)
        # Load normalized validation images identically to 10_building_dataset.py
        imgs = []
        for p in vdf["image_path"]:
            arr = tifffile.imread(OUT / p)
            imgs.append(protocol._normalise_image(arr).transpose(2, 0, 1).astype(np.float32))
        X = np.stack(imgs, axis=0)
        y = vdf["label_2class"].to_numpy().astype(np.int8)
        seed_scores = {}
        for seed in SEEDS:
            model = protocol.load_model(OUT / "models" / f"w{w}m" / f"seed_{seed}" / "best.pt", SENSOR, device)
            preds = []
            for i in range(0, len(X), 64):
                bx = torch.from_numpy(X[i:i + 64]).to(device)
                bs = central.unsqueeze(0).expand(bx.shape[0], -1, -1, -1)
                with torch.autocast("cuda"):
                    sp = model.backbone.forward_spatial_stage3(model.adapter(bx, SENSOR))
                    preds.append(classify(model, sp, bs).float().cpu().numpy())
            seed_scores[seed] = np.concatenate(preds, axis=0)
        # Mean BA across 3 seeds per candidate threshold
        pos = (y == 1); neg = (y == 0)
        curve = []
        for t in THRESHOLDS:
            bas = [50.0 * ((seed_scores[s][pos] >= t).mean() + (seed_scores[s][neg] < t).mean()) for s in SEEDS]
            curve.append((float(np.mean(bas)), float(t)))
        best_ba = max(c[0] for c in curve)
        tied = [t for ba, t in curve if abs(ba - best_ba) <= 1e-12]
        tau_w = min(tied, key=lambda t: (abs(t - 0.50), t))
        aucs = [float(roc_auc_score(y, seed_scores[s]) * 100.0) for s in SEEDS]
        thr_info[str(w)] = dict(tau=tau_w, val_ba_at_tau=best_ba, val_auc_mean=float(np.mean(aucs)), n_val=int(len(vdf)))
        print(f"[VAL THR] w={w}m | tau={tau_w:.2f} | val_BA={best_ba:.2f}% | val_AUC={np.mean(aucs):.2f}%", flush=True)
    (OUT / "source_val_thresholds.json").write_text(json.dumps(thr_info, indent=2))
    return thr_info


def fixed_contour_support(mask, point, side):
    left, top = np.floor(np.array(point) - (side - 1) / 2.0 + 0.5).astype(int)
    h, w = mask.shape[:2]
    y0, y1, x0, x1 = max(0, top), min(h, top + side), max(0, left), min(w, left + side)
    pads = (max(0, -top), max(0, top + side - h), max(0, -left), max(0, left + side - w))
    cut = mask[y0:y1, x0:x1].astype(np.uint8)
    padded = cv2.copyMakeBorder(cut, *pads, cv2.BORDER_CONSTANT, value=0)
    assert padded.shape[:2] == (side, side)
    m224 = cv2.resize(padded, (224, 224), interpolation=cv2.INTER_NEAREST) > 0
    if not m224.any():
        return protocol.compute_m1_support_14x14().astype(np.float32)
    return prepare(m224.astype(np.float32), (0, 0))[0][2].astype(np.float32)


@torch.inference_mode()
def eval_nurdagi(thr_info):
    t0 = time.time()
    device = torch.device("cuda")
    inv = pd.read_csv(VP_OLD / "inventory.csv")
    ref_inv = inv[(inv["kind"] == "ref") & inv["usable"]].copy()
    assert len(ref_inv) == 4188, f"Expected 4188 ref instances, got {len(ref_inv)}"

    # Load all 9 newly trained fixed-width models
    models = {}
    for w in WIDTHS:
        for seed in SEEDS:
            models[(w, seed)] = protocol.load_model(OUT / "models" / f"w{w}m" / f"seed_{seed}" / "best.pt", SENSOR, device)
    central_sup = protocol.compute_m1_support_14x14().astype(np.float32)

    rows = []
    queue = []  # list of (meta_tuple, img_chw, sup_cent, sup_cont)

    def flush():
        if not queue:
            return
        imgs = torch.from_numpy(np.stack([q[1] for q in queue])).to(device, non_blocking=True)
        scent = torch.from_numpy(np.stack([q[2] for q in queue])).to(device, non_blocking=True)
        scont = torch.from_numpy(np.stack([q[3] for q in queue])).to(device, non_blocking=True)
        for (w_tr, seed), model in models.items():
            with torch.autocast("cuda"):
                sp = model.backbone.forward_spatial_stage3(model.adapter(imgs, SENSOR))
                p_cent = classify(model, sp, scent).float().cpu().numpy()
                p_cont = classify(model, sp, scont).float().cpu().numpy()
            for q, pc, pk in zip(queue, p_cent, p_cont):
                tile, iid, label, w_te = q[0]
                rows.append((tile, iid, label, w_tr, w_te, seed, float(pc), float(pk)))
        queue.clear()

    for tile, group in ref_inv.groupby("tile"):
        with rasterio.open(NURDAGI_DATA / "post_RGB" / f"{tile}_post_disaster.tif") as f:
            image = f.read([1, 2, 3]).transpose(1, 2, 0)
            gsd = f.res[0]
        valid = vp_read(NURDAGI_DATA / "valid_mask" / f"{tile}_valid_mask.tif")[0] == 1
        semantic = vp_read(NURDAGI_DATA / "label" / f"{tile}_building_damage.tif")[0]
        ann = json.loads((NURDAGI_DATA / "instance_labels_json" / f"{tile}_instance_damage.json").read_text())["annotations"]
        ann_map = {a["id"]: a for a in ann}
        for row in group.itertuples():
            item = ann_map[int(row.id)]
            polys = [({"type": "Polygon", "coordinates": [np.asarray(ring + ring[:2]).reshape(-1, 2).tolist()]}, 1)
                     for ring in item["segmentation"] if len(ring) >= 6]
            mask = rasterize(polys, out_shape=valid.shape).astype(bool) & valid & (semantic == item["category_id"])
            ys, xs = np.where(mask)
            pt = (float(xs.mean()), float(ys.mean()))
            for w_te in WIDTHS:
                side = int(round(w_te / gsd))
                img_chw = fixed_crop(image, valid, pt, side)
                assert img_chw is not None
                sup_cont = fixed_contour_support(mask, pt, side)
                queue.append(((tile, int(row.id), int(row.label), w_te), img_chw, central_sup, sup_cont))
                if len(queue) == 64:
                    flush()
    flush()

    df = pd.DataFrame(rows, columns=["tile", "id", "label", "w_train", "w_test", "seed", "centroid", "contour"])
    assert len(df) == 4188 * 3 * 9, f"Expected {4188*27}, got {len(df)}"
    df.to_parquet(OUT / "nurdagi_stage2b_scores.parquet", index=False)
    print(f"[EVAL DONE] {len(df)} rows in {time.time()-t0:.1f}s", flush=True)

    # Compute 114-tile paired bootstrap summary
    rng = np.random.default_rng(20261204)
    uniq_tiles = sorted(df["tile"].unique())
    assert len(uniq_tiles) == 114
    tile_to_idx = {t: i for i, t in enumerate(uniq_tiles)}
    W_boot = rng.multinomial(114, np.full(114, 1.0 / 114.0), size=2000).astype(np.float64)

    def summarize_config(sub, thr_cal):
        # sub has 4188 * 3 seeds rows
        # Order consistently by (tile, id)
        keys = sub[sub["seed"] == 42].sort_values(["tile", "id"]).reset_index(drop=True)
        y = keys["label"].to_numpy().astype(np.int8)
        inv_t = np.array([tile_to_idx[t] for t in keys["tile"]])
        pos = (y == 1); neg = (y == 0)
        res = {}
        for reader in ("centroid", "contour"):
            mats = np.stack([
                sub[sub["seed"] == s].sort_values(["tile", "id"])[reader].to_numpy()
                for s in SEEDS
            ], axis=0)  # (3, 4188)
            aucs = [roc_auc_score(y, mats[i]) * 100.0 for i in range(3)]
            # Oracle BA (max BA over thresholds per seed, averaged)
            oracles = []
            for i in range(3):
                b = mats[i][:, None] >= THRESHOLDS[None, :]
                oracles.append(float(np.max(50.0 * (b[pos].mean(0) + (~b[neg]).mean(0)))))
            for tname, thr in [("tau_val", thr_cal), ("tau_048", 0.48)]:
                preds = mats >= thr
                tp = preds[:, pos].sum(1)
                fp = preds[:, neg].sum(1)
                tn = (~preds[:, neg]).sum(1)
                ba = float(np.mean(50.0 * (tp / pos.sum() + tn / neg.sum())))
                rec_d = float(np.mean(tp / pos.sum() * 100.0))
                rec_i = float(np.mean(tn / neg.sum() * 100.0))
                prec = float(tp.sum() / max(tp.sum() + fp.sum(), 1) * 100.0)
                f1 = float(2 * prec * rec_d / max(prec + rec_d, 1e-9))
                alerts = float((tp.sum() + fp.sum()) / 3.0)
                res[(reader, tname)] = dict(ba=ba, auroc=float(np.mean(aucs)), oracle_ba=float(np.mean(oracles)),
                                            intact_rec=rec_i, dmg_rec=rec_d, precision=prec, f1=f1, mean_alerts=alerts,
                                            mats=mats, y=y, inv_t=inv_t, thr=thr)
        return res

    summary_rows = []
    cache = {}
    for w_tr in WIDTHS:
        thr_cal = thr_info[str(w_tr)]["tau"]
        for w_te in WIDTHS:
            sub = df[(df["w_train"] == w_tr) & (df["w_test"] == w_te)]
            res = summarize_config(sub, thr_cal)
            for (reader, tname), d in res.items():
                cache[(w_tr, w_te, reader, tname)] = d
                summary_rows.append(dict(
                    w_train=w_tr, w_test=w_te, matched=(w_tr == w_te), reader=reader, thr_mode=tname, thr=d["thr"],
                    ba=d["ba"], auroc=d["auroc"], oracle_ba=d["oracle_ba"],
                    intact_rec=d["intact_rec"], dmg_rec=d["dmg_rec"],
                    precision=d["precision"], f1=d["f1"], mean_alerts=d["mean_alerts"],
                ))
    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(OUT / "nurdagi_stage2b_summary.csv", index=False)

    # Paired 114-tile bootstrap for matched-width contrasts: 128m vs 64m and 96m vs 64m
    def tile_boot_diff(d_a, d_b):
        y = d_a["y"]; inv_t = d_a["inv_t"]
        pos = (y == 1); neg = (y == 0)
        C = 114
        c_pos = np.bincount(inv_t, weights=pos, minlength=C).astype(np.float64)
        c_neg = np.bincount(inv_t, weights=neg, minlength=C).astype(np.float64)
        b_pos = W_boot @ c_pos
        b_neg = W_boot @ c_neg

        def boot_ba(d):
            preds = d["mats"] >= d["thr"]
            tp = np.stack([np.bincount(inv_t, weights=(pos & preds[s]), minlength=C) for s in range(3)], axis=1)
            tn = np.stack([np.bincount(inv_t, weights=(neg & (~preds[s])), minlength=C) for s in range(3)], axis=1)
            return 50.0 * ((W_boot @ tp) / b_pos[:, None] + (W_boot @ tn) / b_neg[:, None]).mean(axis=1)

        NBINS = 1000
        edges = np.linspace(0.0, 1.0, NBINS + 1)
        def boot_auc(d):
            out = np.empty((2000, 3), dtype=np.float64)
            for s in range(3):
                bidx = np.clip(np.searchsorted(edges, d["mats"][s], side="right") - 1, 0, NBINS - 1)
                hp = np.zeros((C, NBINS)); hn = np.zeros((C, NBINS))
                np.add.at(hp, (inv_t[pos], bidx[pos]), 1.0)
                np.add.at(hn, (inv_t[neg], bidx[neg]), 1.0)
                bhp = W_boot @ hp; bhn = W_boot @ hn
                cn = np.cumsum(bhn, axis=1) - bhn
                out[:, s] = (bhp * (cn + 0.5 * bhn)).sum(axis=1) / (b_pos * b_neg) * 100.0
            return out.mean(axis=1)

        dba = boot_ba(d_b) - boot_ba(d_a)
        dauc = boot_auc(d_b) - boot_auc(d_a)
        return dict(
            dba=d_b["ba"] - d_a["ba"], dba_lo=float(np.percentile(dba, 2.5)), dba_hi=float(np.percentile(dba, 97.5)),
            dauc=d_b["auroc"] - d_a["auroc"], dauc_lo=float(np.percentile(dauc, 2.5)), dauc_hi=float(np.percentile(dauc, 97.5)),
        )

    contrasts = []
    for reader in ("centroid", "contour"):
        for tname in ("tau_val", "tau_048"):
            for w_a, w_b in [(64, 96), (64, 128), (96, 128)]:
                c = tile_boot_diff(cache[(w_a, w_a, reader, tname)], cache[(w_b, w_b, reader, tname)])
                contrasts.append(dict(kind="matched_width", reader=reader, thr_mode=tname, w_a=w_a, w_b=w_b, **c))
        # Also contour - centroid within each matched width!
        for tname in ("tau_val", "tau_048"):
            for w in WIDTHS:
                c = tile_boot_diff(cache[(w, w, "centroid", tname)], cache[(w, w, "contour", tname)])
                contrasts.append(dict(kind="contour_minus_centroid_matched", reader="cont-cent", thr_mode=tname, w_a=w, w_b=w, **c))
    cdf = pd.DataFrame(contrasts)
    cdf.to_csv(OUT / "nurdagi_stage2b_contrasts_114tile.csv", index=False)

    print("\n=== MATCHED-WIDTH NURDAGI RESULTS (tau_val) ===", flush=True)
    for _, r in sum_df[sum_df["matched"] & (sum_df["thr_mode"] == "tau_val")].iterrows():
        print(f"w={int(r.w_train):3d}m {r.reader:8s} (tau={r.thr:.2f}) | BA={r.ba:5.2f}% | AUC={r.auroc:5.2f}% | OracleBA={r.oracle_ba:5.2f}% | Prec={r.precision:5.2f}% | F1={r.f1:5.2f}% | alerts={r.mean_alerts:6.1f}", flush=True)
    print("\n=== MATCHED-WIDTH CONTRASTS (114-tile 95% CI, tau_val) ===", flush=True)
    for _, r in cdf[cdf["thr_mode"] == "tau_val"].iterrows():
        print(f"{r.kind:30s} {r.reader:9s} {int(r.w_a):3d}->{int(r.w_b):3d}m | dBA={r.dba:+6.2f} [{r.dba_lo:+6.2f},{r.dba_hi:+6.2f}] | dAUC={r.dauc:+6.2f} [{r.dauc_lo:+6.2f},{r.dauc_hi:+6.2f}]", flush=True)


def main():
    train_all()
    thr_info = select_source_val_thresholds()
    eval_nurdagi(thr_info)
    print("ALL STAGE 2B COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
