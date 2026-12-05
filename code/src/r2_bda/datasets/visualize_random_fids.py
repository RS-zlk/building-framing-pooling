#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import math
import os
import random
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from osgeo import gdal


gdal.UseExceptions()


def read_rows(patches_csv):
    groups = defaultdict(list)
    with open(patches_csv, newline="", encoding="utf-8-sig") as csvfile:
        for row in csv.DictReader(csvfile):
            groups[row["building_id"]].append(row)
    return groups


def choose_buildings(groups, count, seed):
    rng = random.Random(seed)
    by_label = defaultdict(list)
    for building_id, rows in groups.items():
        if rows:
            by_label[rows[0]["label"]].append(building_id)

    selected = []
    labels = sorted(by_label)
    per_label = max(1, count // max(1, len(labels)))
    for label in labels:
        candidates = by_label[label][:]
        rng.shuffle(candidates)
        selected.extend(candidates[:per_label])

    remaining = [building_id for building_id in groups if building_id not in selected]
    rng.shuffle(remaining)
    selected.extend(remaining[: max(0, count - len(selected))])
    return selected[:count]


def stretch_to_uint8(arr):
    arr = arr.astype(np.float32)
    valid = np.isfinite(arr)
    if not valid.any():
        return np.zeros(arr.shape, dtype=np.uint8)
    lo, hi = np.percentile(arr[valid], [2, 98])
    if hi <= lo:
        hi = lo + 1.0
    arr = np.clip((arr - lo) / (hi - lo), 0, 1)
    return (arr * 255).astype(np.uint8)


def rgb_bands_for(row, band_count):
    sensor = row.get("sensor", "").lower()
    product = row.get("product", "").lower()

    if product == "ms":
        if sensor == "worldview" and band_count >= 5:
            return (5, 3, 2)
        if sensor.startswith("gf") and band_count >= 3:
            return (3, 2, 1)

    if band_count >= 3:
        return (1, 2, 3)
    return None


def read_image(row):
    path = row["image_path"]
    ds = gdal.Open(path)
    if ds is None:
        raise FileNotFoundError(path)
    band_count = ds.RasterCount
    rgb_bands = rgb_bands_for(row, band_count)
    if rgb_bands:
        arrays = [ds.GetRasterBand(i).ReadAsArray() for i in rgb_bands]
        img = np.dstack([stretch_to_uint8(arr) for arr in arrays])
    else:
        arr = ds.GetRasterBand(1).ReadAsArray()
        img = stretch_to_uint8(arr)
    ds = None
    return img


def read_mask(path):
    ds = gdal.Open(path)
    if ds is None:
        raise FileNotFoundError(path)
    arr = ds.GetRasterBand(1).ReadAsArray()
    ds = None
    return arr > 0


def title_for(row):
    parts = [row["region"], row["sensor"], row["product"]]
    if row.get("scene_id"):
        parts.append(row["scene_id"])
    return " | ".join(parts)


def make_figure(building_id, rows, output_path):
    rows = sorted(rows, key=lambda r: (r["region"], r["sensor"], r["product"], r.get("scene_id", ""), r["image_id"]))
    panel_count = len(rows) + 1
    cols = min(5, max(2, math.ceil(math.sqrt(panel_count))))
    rows_count = math.ceil(panel_count / cols)

    fig, axes = plt.subplots(rows_count, cols, figsize=(cols * 3.6, rows_count * 3.4), squeeze=False)
    axes_flat = axes.ravel()

    mask = read_mask(rows[0]["mask_path"])
    axes_flat[0].imshow(mask, cmap="gray", vmin=0, vmax=1)
    axes_flat[0].set_title("mask example", fontsize=9)
    axes_flat[0].axis("off")

    for ax, row in zip(axes_flat[1:], rows):
        img = read_image(row)
        if img.ndim == 2:
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(img)
        ax.set_title(title_for(row), fontsize=8)
        ax.axis("off")

    for ax in axes_flat[panel_count:]:
        ax.axis("off")

    label = rows[0]["label"]
    fid = rows[0]["fid"]
    fig.suptitle(f"{building_id}  label={label}  fid={fid}  patches={len(rows)}", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="随机抽取建筑 fid，可视化其全部切片和一个 mask")
    parser.add_argument("--patches-csv", default="outputs/building_dataset/metadata/patches.csv")
    parser.add_argument("--output-dir", default="outputs/visualizations/random_fid_comparison")
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260701)
    args = parser.parse_args()

    groups = read_rows(args.patches_csv)
    selected = choose_buildings(groups, args.count, args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    index_path = Path(args.output_dir) / "selected_fids.csv"
    with open(index_path, "w", newline="", encoding="utf-8-sig") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=["building_id", "label", "fid", "patch_count", "figure_path"])
        writer.writeheader()
        for building_id in selected:
            rows = groups[building_id]
            output_path = Path(args.output_dir) / f"{building_id}.png"
            make_figure(building_id, rows, output_path)
            writer.writerow(
                {
                    "building_id": building_id,
                    "label": rows[0]["label"],
                    "fid": rows[0]["fid"],
                    "patch_count": len(rows),
                    "figure_path": str(output_path),
                }
            )
            print(f"saved {output_path}")

    print(f"index: {index_path}")


if __name__ == "__main__":
    main()
