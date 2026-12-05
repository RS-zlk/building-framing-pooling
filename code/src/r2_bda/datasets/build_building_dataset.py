#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from osgeo import gdal, ogr, osr


gdal.UseExceptions()
ogr.UseExceptions()


# Default label specs pointing to the R2_BDA data directory.
# Can be overridden via --damaged-shp and --intact-shp CLI arguments.
DEFAULT_DAMAGED_SHP = "/path/to/project/datasets/R2_BDA/04_矢量标注/turkey/Turkey_Damaged_buildings.shp"
DEFAULT_INTACT_SHP = "/path/to/project/datasets/R2_BDA/04_矢量标注/turkey/Turkey_Intact_buildings.shp"
DEFAULT_IMAGERY_ROOT = "/path/to/project/datasets/R2_BDA/05_pansharpened"
DEFAULT_OUTPUT_DIR = "/path/to/project/datasets/R2_BDA/06_patch_dataset/turkey_worldview"


@dataclass
class RasterSpec:
    key: str
    sensor: str
    product: str
    region: str
    path: str


@dataclass
class RasterInfo:
    spec: RasterSpec
    bounds: tuple
    x_res: float
    y_res: float
    nodata: object
    srs: object
    image_dirs: dict
    mask_dirs: dict


def set_traditional_axis_order(srs):
    if hasattr(srs, "SetAxisMappingStrategy"):
        srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    return srs


def spatial_ref_from_wkt(wkt):
    srs = osr.SpatialReference()
    srs.ImportFromWkt(wkt)
    return set_traditional_axis_order(srs)


def dataset_bounds(ds):
    gt = ds.GetGeoTransform()
    width = ds.RasterXSize
    height = ds.RasterYSize
    xs = (
        gt[0],
        gt[0] + gt[1] * width,
        gt[0] + gt[2] * height,
        gt[0] + gt[1] * width + gt[2] * height,
    )
    ys = (
        gt[3],
        gt[3] + gt[4] * width,
        gt[3] + gt[5] * height,
        gt[3] + gt[4] * width + gt[5] * height,
    )
    return min(xs), min(ys), max(xs), max(ys)


def intersect_bounds(a, b):
    min_x = max(a[0], b[0])
    min_y = max(a[1], b[1])
    max_x = min(a[2], b[2])
    max_y = min(a[3], b[3])
    if min_x >= max_x or min_y >= max_y:
        return None
    return min_x, min_y, max_x, max_y


def bounds_area(bounds):
    return max(0.0, bounds[2] - bounds[0]) * max(0.0, bounds[3] - bounds[1])


def sanitize_value(value):
    if value is None:
        return ""
    return str(value)


def slugify(value):
    value = str(value)
    value = Path(value).stem if os.sep in value else str(value)
    value = re.sub(r"[^0-9A-Za-z]+", "_", value).strip("_").lower()
    return value or "raster"


def make_building_id(label, fid, index):
    if fid is not None and fid >= 0:
        return f"{label}_fid_{fid:08d}"
    return f"{label}_idx_{index:08d}"


def make_patch_filename(fid, index):
    if fid is not None and fid >= 0:
        return f"fid_{fid:08d}.tif"
    return f"idx_{index:08d}.tif"


def parse_raster(path, imagery_root):
    rel_path = Path(path).relative_to(imagery_root)
    region = rel_path.parts[0] if len(rel_path.parts) > 1 else "unknown_region"
    stem_upper = Path(path).stem.upper()

    if "_WV_" in stem_upper:
        sensor = "worldview"
    elif "_GF1_" in stem_upper:
        sensor = "gf1"
    elif "_GF2_" in stem_upper:
        sensor = "gf2"
    else:
        sensor = "other"

    if "FUSED_BILINEAR" in stem_upper:
        product = "fused_bilinear"
    elif "FUSED_MTF_GLP_CBD" in stem_upper:
        product = "fused_mtf_glp_cbd"
    elif "FUSED_GS" in stem_upper:
        product = "fused_gs"
    elif stem_upper.endswith("_PAN"):
        product = "pan"
    elif stem_upper.endswith("_MSS") or stem_upper.endswith("_MS"):
        product = "ms"
    elif stem_upper.endswith("_VIS"):
        product = "vis"
    else:
        product = "other"

    key = slugify(Path(region).name) + "__" + sensor + "__" + product + "__" + slugify(path)
    return RasterSpec(key=key, sensor=sensor, product=product, region=region, path=str(path))


def discover_rasters(imagery_root):
    imagery_root = Path(imagery_root)
    rasters = []
    for suffix in ("*.tif", "*.tiff", "*.TIF", "*.TIFF"):
        rasters.extend(imagery_root.rglob(suffix))
    return [parse_raster(path, imagery_root) for path in sorted(set(rasters))]


def collect_attributes(feature, field_names):
    return {name: sanitize_value(feature.GetField(name)) for name in field_names}


def make_transform(source_srs, target_srs):
    return osr.CoordinateTransformation(source_srs, target_srs)


def transform_geometry(geometry, transform):
    geom = geometry.Clone()
    geom.FlattenTo2D()
    geom.Transform(transform)
    return geom


def envelope_with_padding(geometry, padding):
    min_x, max_x, min_y, max_y = geometry.GetEnvelope()
    return min_x - padding, min_y - padding, max_x + padding, max_y + padding


def crop_raster(src_path, dst_path, crop_bounds, x_res, y_res, src_nodata):
    min_x, min_y, max_x, max_y = crop_bounds
    warp_kwargs = dict(
        format="GTiff",
        outputBounds=(min_x, min_y, max_x, max_y),
        xRes=x_res,
        yRes=y_res,
        resampleAlg=gdal.GRA_NearestNeighbour,
        creationOptions=["TILED=YES", "COMPRESS=LZW", "PREDICTOR=2"],
    )
    if src_nodata is not None:
        warp_kwargs["srcNodata"] = src_nodata
        warp_kwargs["dstNodata"] = src_nodata

    out_ds = gdal.Warp(dst_path, src_path, options=gdal.WarpOptions(**warp_kwargs))
    if out_ds is None:
        raise RuntimeError(f"裁剪失败: {src_path} -> {dst_path}")
    out_ds = None


def create_mask_from_patch(patch_path, mask_path, geometry_wkt, burn_value=1):
    patch_ds = gdal.Open(patch_path)
    if patch_ds is None:
        raise FileNotFoundError(f"无法打开裁剪结果: {patch_path}")

    driver = gdal.GetDriverByName("GTiff")
    mask_ds = driver.Create(
        mask_path,
        patch_ds.RasterXSize,
        patch_ds.RasterYSize,
        1,
        gdal.GDT_Byte,
        options=["TILED=YES", "COMPRESS=LZW"],
    )
    mask_ds.SetProjection(patch_ds.GetProjection())
    mask_ds.SetGeoTransform(patch_ds.GetGeoTransform())
    band = mask_ds.GetRasterBand(1)
    band.Fill(0)
    band.SetNoDataValue(0)

    layer_srs = spatial_ref_from_wkt(patch_ds.GetProjection())
    mem_driver = ogr.GetDriverByName("Memory")
    mem_ds = mem_driver.CreateDataSource("")
    mem_layer = mem_ds.CreateLayer("mask", srs=layer_srs, geom_type=ogr.wkbUnknown)
    feature = ogr.Feature(mem_layer.GetLayerDefn())
    feature.SetGeometry(ogr.CreateGeometryFromWkt(geometry_wkt))
    mem_layer.CreateFeature(feature)

    gdal.RasterizeLayer(mask_ds, [1], mem_layer, burn_values=[burn_value])

    feature = None
    mem_layer = None
    mem_ds = None
    band = None
    mask_ds = None
    patch_ds = None


def open_raster_infos(raster_specs, output_dir, labels):
    infos = []
    for spec in raster_specs:
        ds = gdal.Open(spec.path)
        if ds is None:
            raise FileNotFoundError(f"无法打开影像: {spec.path}")
        projection = ds.GetProjection()
        if not projection:
            raise RuntimeError(f"影像缺少投影信息: {spec.path}")
        gt = ds.GetGeoTransform()
        image_dirs = {}
        mask_dirs = {}
        for label in labels:
            base_dir = Path(output_dir) / label / slugify(spec.region) / spec.sensor / spec.product
            image_dirs[label] = str(base_dir / "images")
            mask_dirs[label] = str(base_dir / "masks")

        infos.append(
            RasterInfo(
                spec=spec,
                bounds=dataset_bounds(ds),
                x_res=abs(gt[1]),
                y_res=abs(gt[5]),
                nodata=ds.GetRasterBand(1).GetNoDataValue(),
                srs=spatial_ref_from_wkt(projection),
                image_dirs=image_dirs,
                mask_dirs=mask_dirs,
            )
        )
        ds = None
    return infos


def write_raster_manifest(path, raster_infos):
    fieldnames = ["key", "sensor", "product", "region", "path", "x_res", "y_res", "bounds"]
    with open(path, "w", newline="", encoding="utf-8-sig") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for info in raster_infos:
            writer.writerow(
                {
                    "key": info.spec.key,
                    "sensor": info.spec.sensor,
                    "product": info.spec.product,
                    "region": info.spec.region,
                    "path": info.spec.path,
                    "x_res": f"{info.x_res:.12g}",
                    "y_res": f"{info.y_res:.12g}",
                    "bounds": " ".join(f"{v:.3f}" for v in info.bounds),
                }
            )


def process_label(label, shp_path, raster_infos, padding, max_buildings, metadata_writer, patch_writer, summary_rows):
    shp_ds = ogr.Open(shp_path)
    if shp_ds is None:
        raise FileNotFoundError(f"无法打开矢量文件: {shp_path}")
    layer = shp_ds.GetLayer(0)
    layer_srs = layer.GetSpatialRef()
    if layer_srs is None:
        raise RuntimeError(f"矢量图层缺少空间参考: {shp_path}")
    layer_srs = set_traditional_axis_order(layer_srs.Clone())

    layer_defn = layer.GetLayerDefn()
    field_names = [layer_defn.GetFieldDefn(i).GetNameRef() for i in range(layer_defn.GetFieldCount())]
    feature_count = layer.GetFeatureCount()
    transforms = {info.spec.key: make_transform(layer_srs, info.srs) for info in raster_infos}

    layer.ResetReading()
    for index, feature in enumerate(layer, start=1):
        if max_buildings and index > max_buildings:
            break
        geom = feature.GetGeometryRef()
        if geom is None or geom.IsEmpty():
            continue

        fid = feature.GetFID()
        building_id = make_building_id(label, fid, index)
        attrs = collect_attributes(feature, field_names)
        row = {
            "building_id": building_id,
            "label": label,
            "source_shp": shp_path,
            "fid": fid,
            "osm_id": attrs.get("osm_id", ""),
            "saved_rasters": 0,
        }
        row.update({f"attr_{name}": value for name, value in attrs.items()})

        best_candidates = {}
        for info in raster_infos:
            transformed_geom = transform_geometry(geom, transforms[info.spec.key])
            if transformed_geom is None or transformed_geom.IsEmpty():
                continue
            crop_bounds = envelope_with_padding(transformed_geom, padding)
            overlap = intersect_bounds(crop_bounds, info.bounds)
            if overlap is None:
                continue

            group_key = (slugify(info.spec.region), info.spec.sensor, info.spec.product)
            overlap_area = bounds_area(overlap)
            candidate = {
                "info": info,
                "transformed_geom": transformed_geom,
                "crop_bounds": crop_bounds,
                "overlap_area": overlap_area,
            }
            existing = best_candidates.get(group_key)
            if existing is None or overlap_area > existing["overlap_area"]:
                best_candidates[group_key] = candidate

        saved_count = 0
        for _, candidate in sorted(best_candidates.items()):
            info = candidate["info"]
            image_id = slugify(info.spec.path)
            filename = make_patch_filename(fid, index)
            output_path = os.path.join(info.image_dirs[label], filename)
            mask_path = os.path.join(info.mask_dirs[label], filename)
            os.makedirs(info.image_dirs[label], exist_ok=True)
            os.makedirs(info.mask_dirs[label], exist_ok=True)
            if os.path.exists(output_path) or os.path.exists(mask_path):
                raise FileExistsError(
                    f"输出文件已存在，纯 FID 命名发生冲突: {output_path}. "
                    "请检查该建筑是否同时命中同一区域/传感器/产品下的多幅影像。"
                )
            crop_raster(
                src_path=info.spec.path,
                dst_path=output_path,
                crop_bounds=candidate["crop_bounds"],
                x_res=info.x_res,
                y_res=info.y_res,
                src_nodata=info.nodata,
            )
            create_mask_from_patch(output_path, mask_path, candidate["transformed_geom"].ExportToWkt())
            patch_writer.writerow(
                {
                    "label": label,
                    "building_id": building_id,
                    "fid": fid,
                    "raster_key": info.spec.key,
                    "image_id": image_id,
                    "sensor": info.spec.sensor,
                    "product": info.spec.product,
                    "region": info.spec.region,
                    "image_path": output_path,
                    "mask_path": mask_path,
                }
            )
            saved_count += 1

        row["saved_rasters"] = saved_count
        metadata_writer.writerow(row)
        summary_rows.append({"label": label, "building_id": building_id, "saved_rasters": saved_count})

        if index % 50 == 0:
            print(f"{label}: 已处理 {index} / {feature_count} 个建筑")

    shp_ds = None


def main():
    parser = argparse.ArgumentParser(description="按损毁/完好建筑裁剪灾后多源影像，并生成同尺寸建筑 mask")
    parser.add_argument("--imagery-root", default=DEFAULT_IMAGERY_ROOT, help="灾后影像根目录")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="输出数据集目录")
    parser.add_argument("--damaged-shp", default=DEFAULT_DAMAGED_SHP, help="损毁建筑矢量 Shapefile 路径")
    parser.add_argument("--intact-shp", default=DEFAULT_INTACT_SHP, help="完好建筑矢量 Shapefile 路径")
    parser.add_argument("--padding", type=float, default=30.0, help="建筑外包框外扩距离，单位为目标影像坐标单位")
    parser.add_argument("--raster-key-contains", default="", help="仅处理 key 中包含该字符串的影像，用于小样本测试")
    parser.add_argument("--max-buildings-per-label", type=int, default=0, help="每类最多处理多少个建筑，0 表示不限制")
    parser.add_argument("--clear-output", action="store_true", help="若输出目录已存在，则先删除后重建")
    args = parser.parse_args()

    # Build label specs from CLI arguments
    label_specs = [
        ("damaged", args.damaged_shp),
        ("intact", args.intact_shp),
    ]

    if args.clear_output and os.path.exists(args.output_dir):
        shutil.rmtree(args.output_dir)
    os.makedirs(args.output_dir, exist_ok=True)
    metadata_dir = os.path.join(args.output_dir, "metadata")
    os.makedirs(metadata_dir, exist_ok=True)

    raster_specs = discover_rasters(args.imagery_root)
    if args.raster_key_contains:
        raster_specs = [spec for spec in raster_specs if args.raster_key_contains in spec.key]
    if not raster_specs:
        raise FileNotFoundError(f"未在影像目录中发现 tif/tiff: {args.imagery_root}")

    labels = [label for label, _ in label_specs]
    raster_infos = open_raster_infos(raster_specs, args.output_dir, labels)
    write_raster_manifest(os.path.join(metadata_dir, "rasters.csv"), raster_infos)

    all_field_names = set()
    for _, shp_path in label_specs:
        ds = ogr.Open(shp_path)
        if ds is None:
            raise FileNotFoundError(f"无法打开矢量文件: {shp_path}")
        layer_defn = ds.GetLayer(0).GetLayerDefn()
        all_field_names.update(layer_defn.GetFieldDefn(i).GetNameRef() for i in range(layer_defn.GetFieldCount()))
        ds = None

    metadata_path = os.path.join(metadata_dir, "buildings.csv")
    patches_path = os.path.join(metadata_dir, "patches.csv")
    summary_path = os.path.join(metadata_dir, "summary.csv")
    fieldnames = [
        "building_id",
        "label",
        "source_shp",
        "fid",
        "osm_id",
        "saved_rasters",
    ] + [f"attr_{name}" for name in sorted(all_field_names)]

    summary_rows = []
    patch_fieldnames = [
        "label",
        "building_id",
        "fid",
        "raster_key",
        "image_id",
        "sensor",
        "product",
        "region",
        "image_path",
        "mask_path",
    ]
    with open(metadata_path, "w", newline="", encoding="utf-8-sig") as csvfile, open(
        patches_path, "w", newline="", encoding="utf-8-sig"
    ) as patch_csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames, extrasaction="ignore")
        patch_writer = csv.DictWriter(patch_csvfile, fieldnames=patch_fieldnames)
        writer.writeheader()
        patch_writer.writeheader()
        for label, shp_path in label_specs:
            process_label(
                label,
                shp_path,
                raster_infos,
                args.padding,
                args.max_buildings_per_label,
                writer,
                patch_writer,
                summary_rows,
            )

    with open(summary_path, "w", newline="", encoding="utf-8-sig") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=["label", "building_id", "saved_rasters"])
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"数据集生成完成: {args.output_dir}")
    print(f"建筑元数据: {metadata_path}")
    print(f"样本清单: {patches_path}")
    print(f"影像清单: {os.path.join(metadata_dir, 'rasters.csv')}")


if __name__ == "__main__":
    main()

