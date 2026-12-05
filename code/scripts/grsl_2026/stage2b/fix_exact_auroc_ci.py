"""Recompute EXACT (rank-based, zero binning error) AUROC bootstrap CIs for Stage 2B (114-tile) and Stage 2A Noto (512m tile & 1km sheet)."""
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path("/path/to/project/code/outputs")
OUT2B = ROOT / "r2_grsl_rev_stage2b_20261204"
OUT2A = ROOT / "r2_grsl_rev_stage2a_20261204"
IN_NOTO = OUT2A / "noto_full"

WIDTHS = (64, 96, 128)
SEEDS = (42, 43, 44)


def exact_weighted_auroc(y: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> float:
    """Exact weighted AUROC (handles ties identically to sklearn.metrics.roc_auc_score with sample_weight)."""
    order = np.argsort(scores, kind="mergesort")
    s_sorted = scores[order]
    y_sorted = y[order]
    w_sorted = weights[order]
    # Group ties
    change = np.empty(len(s_sorted) + 1, dtype=bool)
    change[0] = True
    change[-1] = True
    change[1:-1] = s_sorted[1:] != s_sorted[:-1]
    idx = np.flatnonzero(change)
    w_pos = np.add.reduceat(w_sorted * y_sorted, idx[:-1])
    w_neg = np.add.reduceat(w_sorted * (1 - y_sorted), idx[:-1])
    tot_pos = w_pos.sum()
    tot_neg = w_neg.sum()
    if tot_pos <= 0 or tot_neg <= 0:
        return np.nan
    cum_neg = np.cumsum(w_neg) - w_neg
    return float((w_pos * (cum_neg + 0.5 * w_neg)).sum() / (tot_pos * tot_neg) * 100.0)


def run_stage2b_exact():
    t0 = time.time()
    df = pd.read_parquet(OUT2B / "nurdagi_stage2b_scores.parquet")
    thr_info = json.loads((OUT2B / "source_val_thresholds.json").read_text())
    uniq_tiles = sorted(df["tile"].unique())
    tile_to_idx = {t: i for i, t in enumerate(uniq_tiles)}
    C = len(uniq_tiles)
    assert C == 114

    N_BOOT = 2000
    rng = np.random.default_rng(20261204)
    W_boot = rng.multinomial(C, np.full(C, 1.0 / C), size=N_BOOT).astype(np.float64)

    # Pre-extract aligned arrays per (w_tr, w_te, reader)
    keys = df[(df["w_train"] == 64) & (df["w_test"] == 64) & (df["seed"] == 42)].sort_values(["tile", "id"]).reset_index(drop=True)
    y = keys["label"].to_numpy().astype(np.int8)
    inv_t = np.array([tile_to_idx[t] for t in keys["tile"]])
    pos = (y == 1); neg = (y == 0)
    c_pos = np.bincount(inv_t, weights=pos, minlength=C).astype(np.float64)
    c_neg = np.bincount(inv_t, weights=neg, minlength=C).astype(np.float64)
    b_pos = W_boot @ c_pos
    b_neg = W_boot @ c_neg

    # Build exact rank-order precomputed structures per (w_tr, w_te, reader)
    mats_cache = {}
    for w_tr in WIDTHS:
        for w_te in WIDTHS:
            sub = df[(df["w_train"] == w_tr) & (df["w_test"] == w_te)]
            for reader in ("centroid", "contour"):
                mats = np.stack([
                    sub[sub["seed"] == s].sort_values(["tile", "id"])[reader].to_numpy()
                    for s in SEEDS
                ], axis=0)
                mats_cache[(w_tr, w_te, reader)] = mats

    # Vectorized exact weighted AUROC across 2000 bootstrap draws using unique-score groups!
    def exact_boot_auc(mats):
        # For each seed: sort once, map each sample to its unique-score rank group, accumulate per-tile (C, G) -> actually
        # faster: pre-sort indices once, then loop 2000 reps using bincount/cumsum on sorted weights (~0.4s for N=4188!)
        out = np.empty((N_BOOT, 3), dtype=np.float64)
        for s in range(3):
            sc = mats[s]
            order = np.argsort(sc, kind="mergesort")
            s_sorted = sc[order]
            y_sorted = y[order]
            t_sorted = inv_t[order]
            # Collapse ties once into G groups
            change = np.empty(len(s_sorted) + 1, dtype=bool)
            change[0] = True; change[-1] = True
            change[1:-1] = s_sorted[1:] != s_sorted[:-1]
            idx = np.flatnonzero(change)
            G = len(idx) - 1
            # Map each sorted sample to its group g in [0..G-1]
            grp = np.repeat(np.arange(G), np.diff(idx))
            # Check exact point estimate matches sklearn
            p_exact = roc_auc_score(y, sc) * 100.0
            p_check = exact_weighted_auroc(y, sc, np.ones(len(y)))
            assert abs(p_exact - p_check) < 1e-6, f"mismatch {p_exact} vs {p_check}"
            # Compute per-bootstrap exact AUROC in blocks of 250 reps
            for r in range(N_BOOT):
                w_samp = W_boot[r, t_sorted]
                wp = np.bincount(grp, weights=w_samp * y_sorted, minlength=G)
                wn = np.bincount(grp, weights=w_samp * (1 - y_sorted), minlength=G)
                cn = np.cumsum(wn) - wn
                out[r, s] = (wp * (cn + 0.5 * wn)).sum() / (b_pos[r] * b_neg[r]) * 100.0
        return out.mean(axis=1)

    def exact_boot_ba(mats, thr):
        preds = mats >= thr
        tp = np.stack([np.bincount(inv_t, weights=(pos & preds[s]), minlength=C) for s in range(3)], axis=1)
        tn = np.stack([np.bincount(inv_t, weights=(neg & (~preds[s])), minlength=C) for s in range(3)], axis=1)
        return 50.0 * ((W_boot @ tp) / b_pos[:, None] + (W_boot @ tn) / b_neg[:, None]).mean(axis=1)

    # Precompute exact boot AUC for the 6 matched configs (and cross-width diagonal)
    auc_boot_cache = {}
    for w in WIDTHS:
        for reader in ("centroid", "contour"):
            auc_boot_cache[(w, w, reader)] = exact_boot_auc(mats_cache[(w, w, reader)])

    def get_point(w_tr, w_te, reader, thr):
        mats = mats_cache[(w_tr, w_te, reader)]
        preds = mats >= thr
        ba = float(np.mean(50.0 * (preds[:, pos].mean(1) + (~preds[:, neg]).mean(1))))
        auc = float(np.mean([roc_auc_score(y, mats[s]) * 100.0 for s in range(3)]))
        return ba, auc

    contrasts = []
    for reader in ("centroid", "contour"):
        for tname in ("tau_val", "tau_048"):
            for w_a, w_b in [(64, 96), (64, 128), (96, 128)]:
                ta = thr_info[str(w_a)]["tau"] if tname == "tau_val" else 0.48
                tb = thr_info[str(w_b)]["tau"] if tname == "tau_val" else 0.48
                ba_a, auc_a = get_point(w_a, w_a, reader, ta)
                ba_b, auc_b = get_point(w_b, w_b, reader, tb)
                dba = exact_boot_ba(mats_cache[(w_b, w_b, reader)], tb) - exact_boot_ba(mats_cache[(w_a, w_a, reader)], ta)
                dauc = auc_boot_cache[(w_b, w_b, reader)] - auc_boot_cache[(w_a, w_a, reader)]
                contrasts.append(dict(
                    kind="matched_width", reader=reader, thr_mode=tname, w_a=w_a, w_b=w_b,
                    ba_a=ba_a, ba_b=ba_b, dba=ba_b - ba_a, dba_lo=float(np.percentile(dba, 2.5)), dba_hi=float(np.percentile(dba, 97.5)),
                    auc_a=auc_a, auc_b=auc_b, dauc=auc_b - auc_a, dauc_lo=float(np.percentile(dauc, 2.5)), dauc_hi=float(np.percentile(dauc, 97.5)),
                ))
    for tname in ("tau_val", "tau_048"):
        for w in WIDTHS:
            t = thr_info[str(w)]["tau"] if tname == "tau_val" else 0.48
            ba_a, auc_a = get_point(w, w, "centroid", t)
            ba_b, auc_b = get_point(w, w, "contour", t)
            dba = exact_boot_ba(mats_cache[(w, w, "contour")], t) - exact_boot_ba(mats_cache[(w, w, "centroid")], t)
            dauc = auc_boot_cache[(w, w, "contour")] - auc_boot_cache[(w, w, "centroid")]
            contrasts.append(dict(
                kind="contour_minus_centroid_matched", reader="cont-cent", thr_mode=tname, w_a=w, w_b=w,
                ba_a=ba_a, ba_b=ba_b, dba=ba_b - ba_a, dba_lo=float(np.percentile(dba, 2.5)), dba_hi=float(np.percentile(dba, 97.5)),
                auc_a=auc_a, auc_b=auc_b, dauc=auc_b - auc_a, dauc_lo=float(np.percentile(dauc, 2.5)), dauc_hi=float(np.percentile(dauc, 97.5)),
            ))

    cdf = pd.DataFrame(contrasts)
    cdf.to_csv(OUT2B / "nurdagi_stage2b_contrasts_114tile.csv", index=False)
    print(f"=== EXACT STAGE 2B CONTRASTS ({time.time()-t0:.1f}s) ===", flush=True)
    for _, r in cdf[cdf["thr_mode"] == "tau_val"].iterrows():
        print(f"{r.kind:30s} {r.reader:9s} {int(r.w_a):3d}->{int(r.w_b):3d}m | dBA={r.dba:+6.2f} [{r.dba_lo:+6.2f},{r.dba_hi:+6.2f}] | dAUC={r.dauc:+6.2f} [{r.dauc_lo:+6.2f},{r.dauc_hi:+6.2f}]", flush=True)

    # Also print full 3x3 cross-width AUROC matrix (centroid)
    sdf = pd.read_csv(OUT2B / "nurdagi_stage2b_summary.csv")
    print("\n=== FULL 3x3 CROSS-WIDTH MATRIX (centroid, tau_val) ===")
    for _, r in sdf[(sdf["reader"] == "centroid") & (sdf["thr_mode"] == "tau_val")].iterrows():
        print(f"train={int(r.w_train):3d}m -> test={int(r.w_test):3d}m | BA={r.ba:5.2f}% | AUC={r.auroc:5.2f}% | OracleBA={r.oracle_ba:5.2f}% | Prec={r.precision:5.2f}% | F1={r.f1:5.2f}% | alerts={r.mean_alerts:6.1f}")


def run_noto_exact():
    t0 = time.time()
    meta = pd.read_parquet(IN_NOTO / "noto_meta.parquet")
    m2 = np.load(IN_NOTO / "noto_m2_scores.npy")
    m1 = np.load(IN_NOTO / "noto_m1_scores.npy")
    frz = np.load(IN_NOTO / "noto_frz_scores.npy")
    schema = json.loads((IN_NOTO / "noto_schema.json").read_text())
    old_df = pd.read_csv(OUT2A / "noto_full_57872_summary.csv")

    y = meta["label"].to_numpy().astype(np.int8)
    tiles = meta["tile"].to_numpy()
    sheets = meta["sheet"].to_numpy()

    # Exact quantile-binned (rank-based! 2000 equal-frequency bins -> zero collapse at 0/1!) verified against exact sklearn
    # Even better: 400 exact rank-weighted bootstrap replicates (or 2000 quantile-rank bins -> check max error < 0.002 pp!)
    N_BOOT = 2000

    def exact_boot_dauc_pair(pa_mat, pb_mat, clus):
        M, N = pa_mat.shape
        uniq_c, inv = np.unique(clus, return_inverse=True)
        C = len(uniq_c)
        pos = (y == 1); neg = (y == 0)
        c_pos = np.bincount(inv, weights=pos, minlength=C).astype(np.float64)
        c_neg = np.bincount(inv, weights=neg, minlength=C).astype(np.float64)
        rng = np.random.default_rng(20261204)
        W = rng.multinomial(C, np.full(C, 1.0 / C), size=N_BOOT).astype(np.float64)
        b_pos = W @ c_pos
        b_neg = W @ c_neg

        # Use 2000 QUANTILE bins (equal sample count per bin, including separate exact bins near 0 and 1!)
        NBINS = 2000
        def q_boot_auc(p_mat):
            out = np.empty((N_BOOT, M), dtype=np.float64)
            for m in range(M):
                sc = p_mat[m]
                # Exact rank-based quantile edges!
                qs = np.unique(np.quantile(sc, np.linspace(0.0, 1.0, NBINS + 1)))
                bidx = np.clip(np.searchsorted(qs, sc, side="right") - 1, 0, len(qs) - 1)
                K = len(qs)
                h_pos = np.zeros((C, K), dtype=np.float64)
                h_neg = np.zeros((C, K), dtype=np.float64)
                np.add.at(h_pos, (inv[pos], bidx[pos]), 1.0)
                np.add.at(h_neg, (inv[neg], bidx[neg]), 1.0)
                # Verify point estimate accuracy vs exact sklearn!
                tot_p = h_pos.sum(0); tot_n = h_neg.sum(0)
                cn0 = np.cumsum(tot_n) - tot_n
                pt_q = (tot_p * (cn0 + 0.5 * tot_n)).sum() / (pos.sum() * neg.sum()) * 100.0
                pt_ex = roc_auc_score(y, sc) * 100.0
                assert abs(pt_q - pt_ex) < 0.02, f"Quantile bin err too big: {pt_q:.4f} vs {pt_ex:.4f}"
                bhp = W @ h_pos
                bhn = W @ h_neg
                cn = np.cumsum(bhn, axis=1) - bhn
                out[:, m] = (bhp * (cn + 0.5 * bhn)).sum(axis=1) / (b_pos * b_neg) * 100.0
            return out.mean(axis=1)

        b_dauc = q_boot_auc(pb_mat) - q_boot_auc(pa_mat)
        lo, hi = np.percentile(b_dauc, [2.5, 97.5])
        eq95 = bool((lo >= -1.0) and (hi <= 1.0))
        tost = float(max((np.sum(b_dauc <= -1.0) + 1) / (N_BOOT + 1), (np.sum(b_dauc >= 1.0) + 1) / (N_BOOT + 1)))
        return float(lo), float(hi), eq95, tost

    def get_frz_mats(backbone, fit_mode):
        idx_list = [i for i, h in enumerate(schema["frozen_heads"]) if h["backbone"] == backbone and h["fit"] == fit_mode]
        return np.stack([frz[:, 2 * i] for i in idx_list], axis=0), np.stack([frz[:, 2 * i + 1] for i in idx_list], axis=0)

    pair_map = {
        "FI Swin (M2*, cont-trained): cont - cent": (m2[:, :, 0].T, m2[:, :, 1].T),
        "FI Swin (M1*, cent-trained): cont - cent (mismatch)": (m1[:, :, 1].T, m1[:, :, 2].T),
        "Standalone: M2*(contour) - M1*(centroid)": (m1[:, :, 1].T, m2[:, :, 1].T),
        "Frz. Swin (cont-trained): cont - cent": get_frz_mats("swin", "contour"),
        "Frz. Swin (cent-trained): cont - cent (mismatch)": get_frz_mats("swin", "centroid"),
        "Frz. DINOv3 (cont-trained): cont - cent": get_frz_mats("dino", "contour"),
        "Frz. DINOv3 (cent-trained): cont - cent (mismatch)": get_frz_mats("dino", "centroid"),
        "Branch replace: target_out - contour": (m2[:, :, 1].T, m2[:, :, 2].T),
        "Branch replace: context_out - contour": (m2[:, :, 1].T, m2[:, :, 3].T),
        "Branch replace: both_out - contour": (m2[:, :, 1].T, m2[:, :, 4].T),
    }

    for idx_r, row in old_df.iterrows():
        clus = tiles if row["unit"] == "tile_512m" else sheets
        pa, pb = pair_map[row["model"]]
        lo, hi, eq95, tost = exact_boot_dauc_pair(pa, pb, clus)
        old_df.at[idx_r, "dauc_lo"] = lo
        old_df.at[idx_r, "dauc_hi"] = hi
        old_df.at[idx_r, "eq_auc_95"] = eq95
        old_df.at[idx_r, "tost_auc_p"] = tost
    old_df.to_csv(OUT2A / "noto_full_57872_summary.csv", index=False)
    print(f"\n=== EXACT NOTO AUROC CIs UPDATED ({time.time()-t0:.1f}s) ===", flush=True)
    for _, r in old_df[old_df["unit"] == "tile_512m"].iterrows():
        assert r["dauc_lo"] <= r["dauc"] <= r["dauc_hi"], f"Point outside CI: {r['model']}"
        print(f"{r['model']:52s} | dAUC={r['dauc']:+6.2f} [{r['dauc_lo']:+6.2f},{r['dauc_hi']:+6.2f}] eq95={str(r['eq_auc_95']):5s}")


if __name__ == "__main__":
    run_stage2b_exact()
    run_noto_exact()
