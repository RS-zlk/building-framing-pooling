"""Compute M1_star 2x2 cross-eval & M2_star(contour) vs M1_star(centroid) standalone comparison on TR & VE (500m block bootstrap)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path("/path/to/project/code")
OUT = ROOT / "outputs/r2_grsl_rev_stage2a_20261204"

# Load M1_star predictions just computed
m1 = pd.read_parquet(OUT / "m1_star_tr_ve_0px.parquet")
m1["building_id"] = m1["building_id"].astype(str)

# Load M2_star predictions from r2_shape_20261129
shape_dir = ROOT / "outputs/r2_shape_20261129"
m2_parts = []
for p in sorted(shape_dir.glob("*.parquet")):
    df = pd.read_parquet(p)
    df = df[df["distance"] == 0].copy()
    m2_parts.append(df)
m2 = pd.concat(m2_parts, ignore_index=True)
m2["building_id"] = m2["building_id"].astype(str)

# Load spatial blocks from geometry_buildings.csv
geom = pd.read_csv(ROOT / "outputs/geometry_stratification_v1/20261010_tgrs_geometry_v1/geometry_buildings.csv", dtype={"building_id": str})
geom_tr = geom[geom["cohort"] == "Turkey_LOCO_v3"][["building_id", "city", "spatial_block_500m"]].copy()
geom_ve = geom[geom["cohort"] == "Venezuela_H3"][["building_id", "spatial_block_500m"]].copy()

# Normalize cohort names
def norm_cohort(c):
    return "TR" if "Turkey" in c else "VE"

m1["dom"] = m1["cohort"].map(norm_cohort)
m2["dom"] = m2["cohort"].map(norm_cohort)

# Merge M1 and M2 on (dom, fold, seed, building_id)
merged = m2.merge(
    m1[["dom", "fold", "seed", "building_id", "prior", "center", "contour"]],
    on=["dom", "fold", "seed", "building_id"],
    suffixes=("_m2", "_m1"),
)
assert len(merged) == len(m1) == 45696, f"merge mismatch {len(merged)} vs {len(m1)}"

# Attach spatial block
blocks = pd.concat([
    geom_tr[["building_id", "spatial_block_500m"]].assign(dom="TR"),
    geom_ve[["building_id", "spatial_block_500m"]].assign(dom="VE"),
], ignore_index=True)
merged = merged.merge(blocks, on=["dom", "building_id"], how="left")
assert merged["spatial_block_500m"].notna().all(), "missing spatial blocks"

TAU = 0.48
N_BOOT = 2000
RNG = np.random.default_rng(20261204)

def calc_metrics_from_arrays(y, p_a, p_b, thr=TAU):
    # Returns BA_a, BA_b, AUC_a, AUC_b, dmg_corr, dmg_new, dmg_dis
    ya = p_a >= thr
    yb = p_b >= thr
    pos = (y == 1)
    neg = (y == 0)
    ba_a = 50.0 * (ya[pos].mean() + (~ya[neg]).mean())
    ba_b = 50.0 * (yb[pos].mean() + (~yb[neg]).mean())
    auc_a = roc_auc_score(y, p_a) * 100.0
    auc_b = roc_auc_score(y, p_b) * 100.0
    corr = ((~ya[pos]) & yb[pos]).sum()
    new = (ya[pos] & (~yb[pos])).sum()
    dis = (ya[pos] != yb[pos]).mean() * 100.0
    return ba_a, ba_b, auc_a, auc_b, corr, new, dis

def eval_pair(df_dom, dom, col_a, col_b, label_name):
    # Pre-group by (fold, seed) and block
    folds = sorted(df_dom["fold"].unique())
    seeds = sorted(df_dom["seed"].unique())
    # Point estimates
    fold_ba_a, fold_ba_b, fold_auc_a, fold_auc_b, fold_dis = [], [], [], [], []
    tot_corr, tot_new, tot_dmg_dec = 0, 0, 0
    for f in folds:
        sb_a, sb_b, sa_a, sa_b, sd = [], [], [], [], []
        for s in seeds:
            g = df_dom[(df_dom["fold"] == f) & (df_dom["seed"] == s)]
            ba_a, ba_b, auc_a, auc_b, corr, new, dis = calc_metrics_from_arrays(
                g["label"].to_numpy(), g[col_a].to_numpy(), g[col_b].to_numpy()
            )
            sb_a.append(ba_a); sb_b.append(ba_b); sa_a.append(auc_a); sa_b.append(auc_b); sd.append(dis)
            tot_corr += int(corr); tot_new += int(new); tot_dmg_dec += int((g["label"] == 1).sum())
        fold_ba_a.append(np.mean(sb_a)); fold_ba_b.append(np.mean(sb_b))
        fold_auc_a.append(np.mean(sa_a)); fold_auc_b.append(np.mean(sa_b))
        fold_dis.append(np.mean(sd))

    pt_ba_a, pt_ba_b = float(np.mean(fold_ba_a)), float(np.mean(fold_ba_b))
    pt_auc_a, pt_auc_b = float(np.mean(fold_auc_a)), float(np.mean(fold_auc_b))
    pt_dba = pt_ba_b - pt_ba_a
    pt_dauc = pt_auc_b - pt_auc_a
    pt_dis = float(np.mean(fold_dis))

    # Block bootstrap (paired across blocks)
    rng = np.random.default_rng(20261204)
    if dom == "TR":
        # Per-city independent block resampling, equal-city average
        city_data = {}
        for f in folds:
            gf = df_dom[df_dom["fold"] == f]
            # Pivot per building so seeds are aligned
            b_ids = sorted(gf["building_id"].unique())
            b_meta = gf.drop_duplicates("building_id").set_index("building_id").loc[b_ids]
            y = b_meta["label"].to_numpy()
            blks = b_meta["spatial_block_500m"].to_numpy()
            uniq_b = np.unique(blks)
            blk_idx = [np.flatnonzero(blks == b) for b in uniq_b]
            pa = np.stack([gf[gf["seed"] == s].set_index("building_id").loc[b_ids, col_a].to_numpy() for s in seeds], axis=0)
            pb = np.stack([gf[gf["seed"] == s].set_index("building_id").loc[b_ids, col_b].to_numpy() for s in seeds], axis=0)
            city_data[f] = (y, blk_idx, pa, pb)
        boot_dba = np.empty(N_BOOT)
        boot_dauc = np.empty(N_BOOT)
        boot_dis = np.empty(N_BOOT)
        for r in range(N_BOOT):
            dbas, daucs, diss = [], [], []
            for f in folds:
                y, blk_idx, pa, pb = city_data[f]
                draw = rng.integers(0, len(blk_idx), size=len(blk_idx))
                idx = np.concatenate([blk_idx[i] for i in draw])
                yr = y[idx]
                pos = (yr == 1); neg = (yr == 0)
                if not pos.any() or not neg.any():
                    continue
                s_dba, s_dauc, s_dis = [], [], []
                for si in range(len(seeds)):
                    a = pa[si, idx]; b = pb[si, idx]
                    ya = a >= TAU; yb = b >= TAU
                    ba_a = 50.0 * (ya[pos].mean() + (~ya[neg]).mean())
                    ba_b = 50.0 * (yb[pos].mean() + (~yb[neg]).mean())
                    s_dba.append(ba_b - ba_a)
                    s_dauc.append((roc_auc_score(yr, b) - roc_auc_score(yr, a)) * 100.0)
                    s_dis.append((ya[pos] != yb[pos]).mean() * 100.0)
                dbas.append(np.mean(s_dba)); daucs.append(np.mean(s_dauc)); diss.append(np.mean(s_dis))
            boot_dba[r] = np.mean(dbas); boot_dauc[r] = np.mean(daucs); boot_dis[r] = np.mean(diss)
    else:
        # VE: shared 500m blocks across all 9 (fold, seed) checkpoints
        b_ids = sorted(df_dom["building_id"].unique())
        b_meta = df_dom.drop_duplicates("building_id").set_index("building_id").loc[b_ids]
        y = b_meta["label"].to_numpy()
        blks = b_meta["spatial_block_500m"].to_numpy()
        uniq_b = np.unique(blks)
        blk_idx = [np.flatnonzero(blks == b) for b in uniq_b]
        combos = [(f, s) for f in folds for s in seeds]
        pa = np.stack([df_dom[(df_dom["fold"] == f) & (df_dom["seed"] == s)].set_index("building_id").loc[b_ids, col_a].to_numpy() for f, s in combos], axis=0)
        pb = np.stack([df_dom[(df_dom["fold"] == f) & (df_dom["seed"] == s)].set_index("building_id").loc[b_ids, col_b].to_numpy() for f, s in combos], axis=0)
        boot_dba = np.empty(N_BOOT)
        boot_dauc = np.empty(N_BOOT)
        boot_dis = np.empty(N_BOOT)
        for r in range(N_BOOT):
            draw = rng.integers(0, len(blk_idx), size=len(blk_idx))
            idx = np.concatenate([blk_idx[i] for i in draw])
            yr = y[idx]
            pos = (yr == 1); neg = (yr == 0)
            s_dba, s_dauc, s_dis = [], [], []
            for ci in range(len(combos)):
                a = pa[ci, idx]; b = pb[ci, idx]
                ya = a >= TAU; yb = b >= TAU
                ba_a = 50.0 * (ya[pos].mean() + (~ya[neg]).mean())
                ba_b = 50.0 * (yb[pos].mean() + (~yb[neg]).mean())
                s_dba.append(ba_b - ba_a)
                s_dauc.append((roc_auc_score(yr, b) - roc_auc_score(yr, a)) * 100.0)
                s_dis.append((ya[pos] != yb[pos]).mean() * 100.0)
            boot_dba[r] = np.mean(s_dba); boot_dauc[r] = np.mean(s_dauc); boot_dis[r] = np.mean(s_dis)

    dba_lo, dba_hi = np.percentile(boot_dba, [2.5, 97.5])
    dauc_lo, dauc_hi = np.percentile(boot_dauc, [2.5, 97.5])
    dis_lo, dis_hi = np.percentile(boot_dis, [2.5, 97.5])
    eq_ba = (dba_lo >= -1.0) and (dba_hi <= 1.0)
    eq_auc = (dauc_lo >= -1.0) and (dauc_hi <= 1.0)
    tost_ba = max((np.sum(boot_dba <= -1.0) + 1) / (N_BOOT + 1), (np.sum(boot_dba >= 1.0) + 1) / (N_BOOT + 1))
    tost_auc = max((np.sum(boot_dauc <= -1.0) + 1) / (N_BOOT + 1), (np.sum(boot_dauc >= 1.0) + 1) / (N_BOOT + 1))
    return dict(
        dom=dom, comparison=label_name,
        ba_a=pt_ba_a, ba_b=pt_ba_b, dba=pt_dba, dba_lo=dba_lo, dba_hi=dba_hi, eq_ba_95=eq_ba, tost_ba_p=tost_ba,
        auc_a=pt_auc_a, auc_b=pt_auc_b, dauc=pt_dauc, dauc_lo=dauc_lo, dauc_hi=dauc_hi, eq_auc_95=eq_auc, tost_auc_p=tost_auc,
        corr=tot_corr, new=tot_new, dmg_decisions=tot_dmg_dec, dmg_dis=pt_dis, dis_lo=dis_lo, dis_hi=dis_hi
    )

results = []
for dom in ("TR", "VE"):
    d = merged[merged["dom"] == dom]
    results.append(eval_pair(d, dom, "center_m2", "contour_m2", "M2*(cont-trained): contour - centroid"))
    results.append(eval_pair(d, dom, "center_m1", "contour_m1", "M1*(cent-trained): contour - centroid (mismatch)"))
    results.append(eval_pair(d, dom, "prior_m1", "contour_m1", "M1*(cent-trained): contour - prior (mismatch)"))
    results.append(eval_pair(d, dom, "center_m1", "contour_m2", "Standalone: M2*(contour) - M1*(centroid)"))
    results.append(eval_pair(d, dom, "prior_m1", "contour_m2", "Standalone: M2*(contour) - M1*(prior)"))

res_df = pd.DataFrame(results)
res_df.to_csv(OUT / "m1_m2_2x2_tr_ve_500m.csv", index=False)
for _, r in res_df.iterrows():
    print(f"[{r.dom}] {r.comparison:48s} | BA {r.ba_a:.2f}->{r.ba_b:.2f} (dBA {r.dba:+.2f} [{r.dba_lo:+.2f},{r.dba_hi:+.2f}] eq95={r.eq_ba_95} p={r.tost_ba_p:.4f}) | AUC {r.auc_a:.2f}->{r.auc_b:.2f} (dAUC {r.dauc:+.2f} [{r.dauc_lo:+.2f},{r.dauc_hi:+.2f}] eq95={r.eq_auc_95}) | flips {r.corr}/{r.new} ({r.dmg_dis:.2f}% [{r.dis_lo:.2f},{r.dis_hi:.2f}])")
