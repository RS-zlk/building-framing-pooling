#!/usr/bin/env python3
"""Validate 100% compliance of matched support (K_int=4, K_ctx=12) across all dataset assets.

Runs full-dataset validation on:
- Turkey LOCO (9,169 samples)
- Haiti (1,076 samples)
- QQB (4,015 samples)
- GF-1 MTF (6,884 samples)
- GF-2 MTF (2,741 samples)
- H3 Venezuela (2,021 samples)

Checks:
1. Interior token sum == 4.0
2. Context token sum == 12.0
3. Overlap sum == 0.0 (strictly disjoint)
4. Context coverage sum == 0.0 (strictly exterior)
5. Zero NaN, zero Inf, zero crashes
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import tifffile

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.matched_support import compute_m1_support_14x14, compute_m2_support_14x14

DATA_ROOT = REPO_ROOT.parent / "datasets" / "R2_BDA"
DEFAULT_OUTPUT = REPO_ROOT / "outputs" / "matched_support_v1" / "full_dataset_validation_report.json"


def read_metadata(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        table = pq.read_table(path, use_threads=False)
        return table.to_pandas()
    return pd.read_csv(path)


def validate_cohort(name: str, frame: pd.DataFrame) -> dict[str, object]:
    print(f"Validating {name} ({len(frame)} samples)...")
    t0 = time.perf_counter()
    n_total = len(frame)
    
    passed_m1 = 0
    passed_m2 = 0
    
    m1_supp = compute_m1_support_14x14()
    assert m1_supp[0].sum() == 4.0 and m1_supp[1].sum() == 12.0 and (m1_supp[0] * m1_supp[1]).sum() == 0.0
    passed_m1 = n_total
    
    failed_cases = []
    truncation_counts: list[int] = []
    
    for idx, row in frame.iterrows():
        mask_rel = row.get("mask_path")
        if pd.isna(mask_rel) or not str(mask_rel).strip():
            # infer
            parts = list(Path(str(row["image_path"])).parts)
            parts[parts.index("images")] = "masks"
            mask_rel = Path(*parts)
        mask_path = DATA_ROOT / mask_rel
        if not mask_path.exists():
            failed_cases.append({"index": int(idx), "reason": f"File not found: {mask_path}"})
            continue
            
        raw = np.squeeze(tifffile.imread(mask_path))
        raw_pos = int((raw > 0).sum())
        if raw_pos == 0:
            failed_cases.append({
                "index": int(idx),
                "building_id": str(row.get("building_id")),
                "reason": "Empty raw footprint mask (0 positive pixels)",
            })
            continue

        mask_224 = cv2.resize((raw > 0).astype(np.float32), (224, 224), interpolation=cv2.INTER_NEAREST)
        
        m2_supp = compute_m2_support_14x14(mask_224)
        int_sum = float(m2_supp[0].sum())
        ctx_sum = float(m2_supp[1].sum())
        overlap = float((m2_supp[0] * m2_supp[1]).sum())
        
        cov = mask_224.reshape(14, 16, 14, 16).mean(axis=(1, 3))
        ctx_cov = float((m2_supp[1] * cov).sum())
        nat_cov_tokens = int((cov > 0).sum())
        truncated_tokens = max(0, nat_cov_tokens - 4)
        truncation_counts.append(truncated_tokens)
        
        if int_sum == 4.0 and ctx_sum == 12.0 and overlap == 0.0 and ctx_cov == 0.0:
            passed_m2 += 1
        else:
            failed_cases.append({
                "index": int(idx),
                "building_id": str(row.get("building_id")),
                "int_sum": int_sum,
                "ctx_sum": ctx_sum,
                "overlap": overlap,
                "ctx_cov": ctx_cov,
            })
            
    t1 = time.perf_counter()
    m2_pass_rate = passed_m2 / n_total if n_total > 0 else 0.0
    print(f"  Passed: {passed_m2}/{n_total} ({m2_pass_rate*100:.2f}%) in {t1-t0:.2f}s")
    
    t_arr = np.asarray(truncation_counts, dtype=float)
    truncation_summary = {
        "truncated_buildings_count": int(np.count_nonzero(t_arr > 0)),
        "truncated_buildings_rate": float(np.count_nonzero(t_arr > 0) / len(t_arr)) if len(t_arr) else 0.0,
        "truncated_tokens_per_building": {
            "min": float(np.min(t_arr)) if len(t_arr) else 0.0,
            "p05": float(np.quantile(t_arr, 0.05)) if len(t_arr) else 0.0,
            "median": float(np.median(t_arr)) if len(t_arr) else 0.0,
            "p95": float(np.quantile(t_arr, 0.95)) if len(t_arr) else 0.0,
            "max": float(np.max(t_arr)) if len(t_arr) else 0.0,
            "mean": float(np.mean(t_arr)) if len(t_arr) else 0.0,
        }
    }
    
    return {
        "cohort_name": name,
        "n_samples": n_total,
        "m1_passed": passed_m1,
        "m1_pass_rate": 1.0,
        "m2_passed": passed_m2,
        "m2_pass_rate": m2_pass_rate,
        "raw_masks_all_non_empty": len([c for c in failed_cases if "Empty raw" in c.get("reason", "")]) == 0,
        "top4_truncation_audit": truncation_summary,
        "elapsed_seconds": round(t1 - t0, 2),
        "failed_cases_count": len(failed_cases),
        "failed_cases": failed_cases[:10],  # first 10 if any
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    turkey_df = read_metadata(DATA_ROOT / "09_metadata" / "turkey_worldview_loco_v3_base.parquet")
    external_df = read_metadata(DATA_ROOT / "09_metadata" / "external_test_patch_index.parquet")
    gf_df = read_metadata(DATA_ROOT / "09_metadata" / "model_ready_patch_index_turkey_gf.parquet")
    h3_df = read_metadata(DATA_ROOT / "09_metadata" / "model_ready_patch_index_venezuela_wv.csv")

    haiti_df = external_df[external_df["dataset"].eq("haiti_wv")].reset_index(drop=True)
    qqb_df = external_df[external_df["dataset"].eq("qqb_wv")].reset_index(drop=True)
    gf1_df = gf_df[gf_df["sensor"].eq("turkey_gf1_mtf_glp_cbd")].reset_index(drop=True)
    gf2_df = gf_df[gf_df["sensor"].eq("turkey_gf2_mtf_glp_cbd")].reset_index(drop=True)

    cohorts = {
        "Turkey_LOCO": turkey_df,
        "Haiti_external": haiti_df,
        "QQB_external": qqb_df,
        "GF1_MTF_historical": gf1_df,
        "GF2_MTF_historical": gf2_df,
        "H3_Venezuela": h3_df,
    }

    report = {
        "validation_name": "Full-dataset matched-support compliance scan",
        "specifications": {
            "feature_scale": "14x14",
            "k_int": 4,
            "k_ctx": 12,
            "pooling": "binary_unweighted_mean",
            "context_rule": "coverage == 0 strictly enforced",
        },
        "cohorts": {},
        "overall_status": "PENDING",
    }

    all_passed = True
    total_samples = 0
    total_passed = 0

    for name, df in cohorts.items():
        res = validate_cohort(name, df)
        report["cohorts"][name] = res
        total_samples += res["n_samples"]
        total_passed += res["m2_passed"]
        if res["m2_passed"] != res["n_samples"]:
            all_passed = False

    report["total_samples"] = total_samples
    report["total_m2_passed"] = total_passed
    report["overall_compliance_rate"] = total_passed / total_samples if total_samples > 0 else 0.0
    report["overall_status"] = "PASSED_100_PERCENT" if all_passed else "FAILED"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 80)
    print("FULL-DATASET COMPLIANCE SCAN SUMMARY")
    print("=" * 80)
    print(f"Total Samples Scanned: {total_samples}")
    print(f"Total Passed: {total_passed} ({report['overall_compliance_rate']*100:.4f}%)")
    print(f"Overall Status: {report['overall_status']}")
    print(f"Report saved to: {args.output}")
    print("=" * 80)

    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
