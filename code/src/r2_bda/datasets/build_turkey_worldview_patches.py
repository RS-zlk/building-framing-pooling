#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build raw Turkey WorldView building patches and native-grid masks."""

import argparse
import json
import math
import re
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.windows import Window
from shapely.geometry import box, mapping
from shapely.ops import transform as shapely_transform
from pyproj import Transformer


DATA_ROOT = Path("/path/to/project/datasets/R2_BDA")
DEFAULT_SHP = DATA_ROOT / "04_矢量标注/Turkey_裁剪用_V1/Turkey_Buildings.shp"
DEFAULT_OUTPUT = DATA_ROOT / "06_patch_dataset/turkey/worldview"
DEFAULT_METADATA_DIR = DATA_ROOT / "09_metadata"
DEFAULT_DOCS_DIR = DATA_ROOT / "00_docs"
DEFAULT_BUFFER_M = 35.0

PRODUCT_SPECS = {
    "visual_rgb": {
        "path": DATA_ROOT / "01_原始数据/turkey_worldview/visual",
        "pattern": "*.tif",
        "scene_regex": r"^(?P<scene>\d{8}-\d+)-visual$",
    },
    "ms_8band": {
        "path": DATA_ROOT / "03_配准/turkey_worldview_ms_to_visual",
        "pattern": "*.tif",
        "scene_regex": r"^(?P<scene>\d{8}-\d+)-ms_registered$",
    },
    "pan": {
        "path": DATA_ROOT / "03_配准/turkey_worldview_pan_to_visual",
        "pattern": "*.tif",
        "scene_regex": r"^(?P<scene>\d{8}-\d+)-pan_registered$",
    },
    "pansharpened_bilinear": {
        "path": DATA_ROOT / "05_pansharpened/turkey_worldview/bilinear",
        "pattern": "*.tif",
        "scene_regex": r"^(?P<scene>\d{8}-\d+)_Fused_Bilinear$",
    },
    "pansharpened_mtf_glp_cbd": {
        "path": DATA_ROOT / "05_pansharpened/turkey_worldview/mtf_glp_cbd",
        "pattern": "*.tif",
        "scene_regex": r"^(?P<scene>\d{8}-\d+)_Fused_MTF_GLP_CBD$",
    },
    "pansharpened_gs": {
        "path": DATA_ROOT / "05_pansharpened/turkey_worldview/gs",
        "pattern": "*.tif",
        "scene_regex": r"^(?P<scene>\d{8}-\d+)_Fused_GS$",
    },
}

LABEL_MAP = {
    "intact": ("1_no_damage", 1, 0),
    "damaged": ("4_destroyed", 4, 1),
}
CLASS_DIRS = ("1_no_damage", "2_minor_damage", "3_major_damage", "4_destroyed")


def slugify(value: object) -> str:
    text = str(value).strip()
    text = re.sub(r"[^0-9A-Za-z]+", "_", text).strip("_")
    return text or "unknown"


def scene_id_from_path(path: Path, scene_regex: str) -> str:
    match = re.match(scene_regex, path.stem)
    if not match:
        raise ValueError(f"无法从文件名解析 scene_id: {path.name}")
    return match.group("scene")


def discover_rasters() -> list[dict]:
    rasters = []
    for product, spec in PRODUCT_SPECS.items():
        root = spec["path"]
        paths = sorted(root.glob(spec["pattern"]))
        if not paths:
            raise FileNotFoundError(f"未找到 {product} 影像: {root}")
        for path in paths:
            scene_id = scene_id_from_path(path, spec["scene_regex"])
            with rasterio.open(path) as src:
                rasters.append(
                    {
                        "product": product,
                        "scene_id": scene_id,
                        "path": path,
                        "crs": src.crs,
                        "bounds": src.bounds,
                        "resolution_x": abs(src.transform.a),
                        "resolution_y": abs(src.transform.e),
                        "band_count": src.count,
                        "dtype": src.dtypes[0],
                        "nodata": src.nodata,
                    }
                )
    return rasters


def label_to_class(label: object) -> tuple[str, int, int]:
    key = str(label).strip().lower()
    if key not in LABEL_MAP:
        raise ValueError(f"未知 Label={label!r}，当前只支持 Intact 和 Damaged")
    return LABEL_MAP[key]


def crop_bounds_for_geometry(geom, buffer_m: float) -> tuple[float, float, float, float]:
    minx, miny, maxx, maxy = geom.bounds
    return minx - buffer_m, miny - buffer_m, maxx + buffer_m, maxy + buffer_m


def intersects(bounds_a, bounds_b) -> bool:
    return not (
        bounds_a[2] <= bounds_b.left
        or bounds_a[0] >= bounds_b.right
        or bounds_a[3] <= bounds_b.bottom
        or bounds_a[1] >= bounds_b.top
    )


def raster_bounds_polygon(bounds):
    return box(bounds.left, bounds.bottom, bounds.right, bounds.top)


def window_from_bounds(src, crop_bounds) -> Window:
    left, bottom, right, top = crop_bounds
    inv = ~src.transform
    col_min, row_max = inv * (left, bottom)
    col_max, row_min = inv * (right, top)
    col_off = math.floor(min(col_min, col_max))
    row_off = math.floor(min(row_min, row_max))
    col_stop = math.ceil(max(col_min, col_max))
    row_stop = math.ceil(max(row_min, row_max))
    width = col_stop - col_off
    height = row_stop - row_off
    if width <= 0 or height <= 0:
        raise ValueError(f"裁剪窗口无效: {crop_bounds}")
    return Window(col_off, row_off, width, height)


def read_crop(src, window: Window):
    nodata = src.nodata if src.nodata is not None else 0
    return src.read(window=window, boundless=True, fill_value=nodata)


def write_image_patch(src, out_path: Path, data, window: Window) -> tuple:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    profile = src.profile.copy()
    profile.pop("photometric", None)
    profile.pop("jpeg_quality", None)
    profile.update(
        {
            "height": int(window.height),
            "width": int(window.width),
            "transform": src.window_transform(window),
            "compress": "lzw",
            "tiled": True,
            "bigtiff": "if_safer",
        }
    )
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(data)
    return profile["transform"], int(window.width), int(window.height)


def write_mask(mask_path: Path, geom, out_shape, transform, crs) -> int:
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    mask = rasterize(
        [(mapping(geom), 255)],
        out_shape=out_shape,
        transform=transform,
        fill=0,
        dtype="uint8",
    )
    profile = {
        "driver": "GTiff",
        "height": out_shape[0],
        "width": out_shape[1],
        "count": 1,
        "dtype": "uint8",
        "crs": crs,
        "transform": transform,
        "nodata": 0,
        "compress": "lzw",
        "tiled": True,
    }
    with rasterio.open(mask_path, "w", **profile) as dst:
        dst.write(mask, 1)
    return int((mask == 255).sum())


def ensure_class_dirs(output_dir: Path) -> None:
    for product in PRODUCT_SPECS:
        for class_dir in CLASS_DIRS:
            (output_dir / product / class_dir / "images").mkdir(parents=True, exist_ok=True)
            (output_dir / product / class_dir / "masks_native").mkdir(parents=True, exist_ok=True)


def write_records(records: list[dict], output_dir: Path, metadata_dir: Path) -> None:
    local_metadata = output_dir.parent / "metadata"
    local_metadata.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(records)
    csv_targets = [
        local_metadata / "turkey_worldview_raw_patches.csv",
        metadata_dir / "raw_patch_index_turkey_worldview.csv",
    ]
    for csv_path in csv_targets:
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    try:
        df.to_parquet(metadata_dir / "raw_patch_index_turkey_worldview.parquet", index=False)
    except Exception as exc:
        print(f"[WARN] Parquet 写入失败，仅保留 CSV: {exc}")


def write_run_docs(args, rasters, records, label_counts, docs_dir: Path, metadata_dir: Path) -> None:
    docs_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).isoformat()
    rule = {
        "run_name": "turkey_worldview_raw_patch_crop_v1",
        "generated_at_utc": generated_at,
        "source_shp": str(args.shp),
        "output_dir": str(args.output_dir),
        "metadata_dir": str(metadata_dir),
        "buffer_m": args.buffer_m,
        "crop_rule": "axis-aligned minimum bounding rectangle of each building geometry in raster CRS, expanded outward by buffer_m",
        "mask_rule": "0=background, 255=building footprint, rasterized to each image patch native grid",
        "label_mapping": {
            "Intact": "1_no_damage",
            "Damaged": "4_destroyed",
        },
        "products": {product: str(spec["path"]) for product, spec in PRODUCT_SPECS.items()},
        "raster_count": len(rasters),
        "patch_count": len(records),
        "label_counts": dict(label_counts),
    }
    json_path = metadata_dir / "turkey_worldview_crop_run_v1.json"
    json_path.write_text(json.dumps(rule, ensure_ascii=False, indent=2), encoding="utf-8")

    product_counts = Counter(row["product"] for row in records)
    class_counts = Counter(row["label_dir"] for row in records)
    md_lines = [
        "# Turkey WorldView Raw Patch Crop V1",
        "",
        f"- Generated at UTC: `{generated_at}`",
        f"- Source shapefile: `{args.shp}`",
        f"- Output directory: `{args.output_dir}`",
        f"- Buffer: `{args.buffer_m} m`",
        "- Crop rule: use each building footprint's axis-aligned bounding rectangle in the target raster CRS, then expand outward by the buffer distance.",
        "- Mask rule: rasterize only the building footprint to the patch native grid; `0` is background and `255` is building.",
        "- Label mapping: `Intact -> 1_no_damage`, `Damaged -> 4_destroyed`.",
        "",
        "## Product Counts",
        "",
    ]
    for product in PRODUCT_SPECS:
        md_lines.append(f"- `{product}`: {product_counts.get(product, 0)} patches")
    md_lines.extend(["", "## Class Counts", ""])
    for class_dir in CLASS_DIRS:
        md_lines.append(f"- `{class_dir}`: {class_counts.get(class_dir, 0)} patches")
    md_lines.extend(["", f"Machine-readable run manifest: `{json_path}`", ""])
    (docs_dir / "turkey_worldview_crop_rule_v1.md").write_text("\n".join(md_lines), encoding="utf-8")


def build_dataset(args) -> None:
    if args.clear_output and args.output_dir.exists():
        shutil.rmtree(args.output_dir)

    ensure_class_dirs(args.output_dir)
    rasters = discover_rasters()
    gdf = gpd.read_file(args.shp)
    required = {"Build_ID", "Label", "geometry"}
    missing = required - set(gdf.columns)
    if missing:
        raise ValueError(f"矢量缺少必要字段: {sorted(missing)}")
    if gdf.crs is None:
        raise ValueError(f"矢量缺少 CRS: {args.shp}")

    records = []
    label_counts = Counter()
    transformer_cache = {}
    geom_cache = {}

    for idx, row in gdf.iterrows():
        if args.max_buildings and idx >= args.max_buildings:
            break
        build_id = slugify(row["Build_ID"])
        label_dir, label_4class, label_2class = label_to_class(row["Label"])
        label_counts[label_dir] += 1
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue

        product_candidates = {}
        for raster_info in rasters:
            crs_key = raster_info["crs"].to_string()
            cache_key = (idx, crs_key)
            if cache_key not in geom_cache:
                if crs_key not in transformer_cache:
                    transformer_cache[crs_key] = Transformer.from_crs(gdf.crs, raster_info["crs"], always_xy=True)
                transformer = transformer_cache[crs_key]
                geom_cache[cache_key] = shapely_transform(transformer.transform, geom)
            geom_raster = geom_cache[cache_key]
            if geom_raster.is_empty:
                continue

            crop_bounds = crop_bounds_for_geometry(geom_raster, args.buffer_m)
            if not intersects(crop_bounds, raster_info["bounds"]):
                continue

            footprint_overlap = geom_raster.intersection(raster_bounds_polygon(raster_info["bounds"])).area
            if footprint_overlap <= 0:
                continue

            existing = product_candidates.get(raster_info["product"])
            if existing is None or footprint_overlap > existing["footprint_overlap"]:
                product_candidates[raster_info["product"]] = {
                    "raster_info": raster_info,
                    "geom_raster": geom_raster,
                    "crop_bounds": crop_bounds,
                    "footprint_overlap": footprint_overlap,
                }

        for product in PRODUCT_SPECS:
            candidate = product_candidates.get(product)
            if candidate is None:
                continue
            raster_info = candidate["raster_info"]
            geom_raster = candidate["geom_raster"]
            crop_bounds = candidate["crop_bounds"]

            filename = f"build_{build_id}.tif"
            image_path = args.output_dir / raster_info["product"] / label_dir / "images" / filename
            mask_path = args.output_dir / raster_info["product"] / label_dir / "masks_native" / filename
            if image_path.exists() or mask_path.exists():
                raise FileExistsError(f"输出已存在: {image_path} 或 {mask_path}")

            with rasterio.open(raster_info["path"]) as src:
                window = window_from_bounds(src, crop_bounds)
                data = read_crop(src, window)
                patch_transform, width, height = write_image_patch(src, image_path, data, window)
                mask_pixels = write_mask(mask_path, geom_raster, (height, width), patch_transform, src.crs)

            records.append(
                {
                    "building_id": build_id,
                    "source_build_id": row["Build_ID"],
                    "source_label": row["Label"],
                    "label_dir": label_dir,
                    "label_4class": label_4class,
                    "label_2class": label_2class,
                    "sensor": "worldview",
                    "product": raster_info["product"],
                    "scene_id": raster_info["scene_id"],
                    "source_raster_path": str(raster_info["path"]),
                    "image_path": str(image_path),
                    "mask_path": str(mask_path),
                    "mask_burn_value": 255,
                    "mask_foreground_pixels": mask_pixels,
                    "buffer_m": args.buffer_m,
                    "crop_minx": crop_bounds[0],
                    "crop_miny": crop_bounds[1],
                    "crop_maxx": crop_bounds[2],
                    "crop_maxy": crop_bounds[3],
                    "footprint_overlap_area_m2": candidate["footprint_overlap"],
                    "pixel_size_x": raster_info["resolution_x"],
                    "pixel_size_y": raster_info["resolution_y"],
                    "width": width,
                    "height": height,
                    "band_count": raster_info["band_count"],
                    "dtype": raster_info["dtype"],
                }
            )

        if (idx + 1) % args.progress_every == 0:
            print(f"processed {idx + 1} / {len(gdf)} buildings, patches={len(records)}")

    if not records:
        raise RuntimeError("没有生成任何 patch，请检查矢量与影像是否重叠")

    write_records(records, args.output_dir, args.metadata_dir)
    write_run_docs(args, rasters, records, label_counts, args.docs_dir, args.metadata_dir)
    print(f"done: buildings={len(gdf)}, patches={len(records)}, output={args.output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="裁剪 Turkey WorldView 建筑级原始 patch 并生成 native mask")
    parser.add_argument("--shp", type=Path, default=DEFAULT_SHP, help="Turkey_Buildings.shp 路径")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="WorldView raw patch 输出目录")
    parser.add_argument("--metadata-dir", type=Path, default=DEFAULT_METADATA_DIR, help="09_metadata 输出目录")
    parser.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS_DIR, help="00_docs 规则记录目录")
    parser.add_argument("--buffer-m", type=float, default=DEFAULT_BUFFER_M, help="外包矩形外扩距离，单位米")
    parser.add_argument("--clear-output", action="store_true", help="先清空 WorldView patch 输出目录")
    parser.add_argument("--max-buildings", type=int, default=0, help="最多处理多少栋建筑，0 表示不限制")
    parser.add_argument("--progress-every", type=int, default=100, help="每处理多少栋建筑打印一次进度")
    return parser.parse_args()


def main() -> None:
    build_dataset(parse_args())


if __name__ == "__main__":
    main()
