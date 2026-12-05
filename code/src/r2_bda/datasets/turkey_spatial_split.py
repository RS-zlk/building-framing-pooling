"""Turkey 空间无泄露划分的核心算法。

输入为建筑质心、实际模型输入 footprint、四分类标签和候选空间参数；输出为
block 级 train/val/test 分配、边界排除结果及可复核统计。模块不负责读写项目
数据路径，便于入口脚本调用和单元测试。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix
from shapely.strtree import STRtree
from sklearn.cluster import KMeans
import networkx as nx


SPLITS = ("train", "val", "test")
TARGET_RATIOS = np.asarray((0.7, 0.1, 0.2), dtype=float)


@dataclass(frozen=True)
class CandidateResult:
    """一个 block、网格偏移、buffer 和边界权重组合的评估结果。"""

    assignments: pd.DataFrame
    metrics: dict[str, float | int | str]


def spatial_pairs(geometries: Iterable[object], distance_m: float) -> np.ndarray:
    """返回距离不大于 ``distance_m`` 的无序几何索引对。"""

    geometry_array = np.asarray(list(geometries), dtype=object)
    tree = STRtree(geometry_array)
    if distance_m == 0:
        pairs = tree.query(geometry_array, predicate="intersects")
    else:
        pairs = tree.query(
            geometry_array,
            predicate="dwithin",
            distance=float(distance_m),
        )
    keep = pairs[0] < pairs[1]
    return pairs[:, keep].T.astype(np.int64, copy=False)


def nearest_distances(geometries: Iterable[object]) -> np.ndarray:
    """计算每个几何到另一个最近几何的边到边距离。"""

    geometry_array = np.asarray(list(geometries), dtype=object)
    indices, distances = STRtree(geometry_array).query_nearest(
        geometry_array,
        exclusive=True,
        all_matches=True,
        return_distance=True,
    )
    result = np.full(len(geometry_array), np.inf, dtype=float)
    np.minimum.at(result, indices[0], distances)
    return result


def add_blocks(
    buildings: pd.DataFrame,
    block_size_m: int,
    offset_x_m: int,
    offset_y_m: int,
) -> pd.DataFrame:
    """按质心为建筑分配固定 EPSG:32637 网格 block。"""

    result = buildings.copy()
    block_x = np.floor(
        (result["centroid_x_m"].to_numpy() - offset_x_m) / block_size_m
    ).astype(np.int64)
    block_y = np.floor(
        (result["centroid_y_m"].to_numpy() - offset_y_m) / block_size_m
    ).astype(np.int64)
    result["block_x"] = block_x
    result["block_y"] = block_y
    result["block_id"] = [f"{x}_{y}" for x, y in zip(block_x, block_y)]
    return result


def add_blocks_kmeans(buildings: pd.DataFrame, n_clusters: int, seed: int = 42) -> pd.DataFrame:
    """按质心使用 K-Means 聚类分配 block。"""
    result = buildings.copy()
    coords = result[["centroid_x_m", "centroid_y_m"]].to_numpy()
    kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    labels = kmeans.fit_predict(coords)
    result["block_x"] = 0
    result["block_y"] = 0
    result["block_id"] = [f"kmeans_{label}" for label in labels]
    return result


def add_blocks_hybrid(buildings: pd.DataFrame, building_pairs: np.ndarray, threshold: int, n_clusters_for_giant: int, seed: int = 42) -> pd.DataFrame:
    """小分量保留，大分量使用 K-Means 切分的混合分配 block。"""
    result = buildings.copy()
    graph = nx.Graph()
    graph.add_nodes_from(range(len(result)))
    graph.add_edges_from((int(a), int(b)) for a, b in building_pairs)
    
    block_ids = np.empty(len(result), dtype=object)
    
    for component_id, members in enumerate(nx.connected_components(graph)):
        members = list(members)
        if len(members) <= threshold:
            for member in members:
                block_ids[member] = f"hybrid_comp_{component_id}"
        else:
            subset_coords = result.iloc[members][["centroid_x_m", "centroid_y_m"]].to_numpy()
            kmeans = KMeans(n_clusters=n_clusters_for_giant, random_state=seed, n_init=10)
            labels = kmeans.fit_predict(subset_coords)
            for i, member in enumerate(members):
                block_ids[member] = f"hybrid_comp_{component_id}_cut_{labels[i]}"
                
    result["block_x"] = 0
    result["block_y"] = 0
    result["block_id"] = block_ids
    return result


def _block_table(buildings: pd.DataFrame) -> pd.DataFrame:
    counts = pd.crosstab(buildings["block_id"], buildings["label_4class"])
    for label in range(1, 5):
        if label not in counts:
            counts[label] = 0
    counts = counts[[1, 2, 3, 4]].rename(
        columns={label: f"class_{label}" for label in range(1, 5)}
    )
    counts["total"] = counts.sum(axis=1)
    return counts.reset_index().sort_values("block_id").reset_index(drop=True)


def _block_conflict_weights(
    buildings: pd.DataFrame,
    building_pairs: np.ndarray,
) -> dict[tuple[str, str], int]:
    block_ids = buildings["block_id"].to_numpy()
    affected: dict[tuple[str, str], set[int]] = {}
    for left, right in building_pairs:
        left_block = block_ids[left]
        right_block = block_ids[right]
        if left_block == right_block:
            continue
        edge = tuple(sorted((left_block, right_block)))
        affected.setdefault(edge, set()).update((int(left), int(right)))
    return {edge: len(indices) for edge, indices in affected.items()}


def assign_blocks_milp(
    buildings: pd.DataFrame,
    building_pairs: np.ndarray,
    boundary_weight: float,
    fixed_block_assignments: Mapping[str, str] | None = None,
    time_limit_s: float = 2.0,
) -> dict[str, str]:
    """使用确定性 MILP 分配 block，同时优化类别比例和空间边界。

    ``fixed_block_assignments`` 用于扩展已经冻结的版本：指定 block 保持原 split，
    只有未出现于映射中的新 block 参与优化。这样可以接纳新增建筑而不改变旧实验
    cohort 的任何空间归属。
    """

    blocks = _block_table(buildings)
    block_names = blocks["block_id"].tolist()
    block_index = {name: idx for idx, name in enumerate(block_names)}
    edge_weights = _block_conflict_weights(buildings, building_pairs)
    edges = sorted(edge_weights)

    n_blocks = len(blocks)
    n_splits = len(SPLITS)
    count_columns = ["total", "class_1", "class_2", "class_3", "class_4"]
    n_deviations = n_splits * len(count_columns)
    n_edge_vars = len(edges) * n_splits
    n_x = n_blocks * n_splits
    dev_start = n_x
    edge_start = dev_start + n_deviations
    n_vars = edge_start + n_edge_vars

    objective = np.zeros(n_vars, dtype=float)
    totals = blocks[count_columns].sum(axis=0).to_numpy(dtype=float)
    for split_idx, ratio in enumerate(TARGET_RATIOS):
        for count_idx, total in enumerate(totals):
            dev_idx = dev_start + split_idx * len(count_columns) + count_idx
            # 总量权重略高；各类别按目标数量归一化，防止大类淹没少数类。
            kind_weight = 2.0 if count_idx == 0 else 1.0
            objective[dev_idx] = kind_weight / max(total * ratio, 1.0)

    total_buildings = max(len(buildings), 1)
    for edge_idx, edge in enumerate(edges):
        normalized = edge_weights[edge] / total_buildings
        for split_idx in range(n_splits):
            objective[edge_start + edge_idx * n_splits + split_idx] = (
                boundary_weight * normalized / 2.0
            )

    integrality = np.zeros(n_vars, dtype=np.int8)
    integrality[:n_x] = 1
    lower = np.zeros(n_vars, dtype=float)
    upper = np.full(n_vars, np.inf, dtype=float)
    upper[:n_x] = 1.0
    upper[edge_start:] = 1.0

    rows: list[tuple[dict[int, float], float, float]] = []

    # 每个 block 恰好进入一个 split。
    for block_idx in range(n_blocks):
        coefficients = {
            block_idx * n_splits + split_idx: 1.0
            for split_idx in range(n_splits)
        }
        rows.append((coefficients, 1.0, 1.0))

    # 扩展冻结版本时，旧 block 的归属是硬约束，不允许求解器重新分配。
    fixed_block_assignments = dict(fixed_block_assignments or {})
    unknown_blocks = sorted(set(fixed_block_assignments) - set(block_index))
    if unknown_blocks:
        raise ValueError(f"固定归属包含当前数据中不存在的 block: {unknown_blocks[:5]}")
    invalid_splits = sorted(set(fixed_block_assignments.values()) - set(SPLITS))
    if invalid_splits:
        raise ValueError(f"固定归属包含非法 split: {invalid_splits}")
    for block_name, split_name in sorted(fixed_block_assignments.items()):
        block_idx = block_index[block_name]
        split_idx = SPLITS.index(split_name)
        rows.append(({block_idx * n_splits + split_idx: 1.0}, 1.0, 1.0))

    # 每个 split 必须覆盖四个类别，除非该类别在总体中不存在。
    for split_idx in range(n_splits):
        for label_idx, column in enumerate(count_columns[1:]):
            coefficients = {
                block_idx * n_splits + split_idx: float(value)
                for block_idx, value in enumerate(blocks[column])
                if value
            }
            if len(coefficients) > 0:
                rows.append((coefficients, 1.0, np.inf))

    # 线性化各 split 总量和类别计数相对目标值的绝对偏差。
    for split_idx, ratio in enumerate(TARGET_RATIOS):
        for count_idx, column in enumerate(count_columns):
            target = totals[count_idx] * ratio
            dev_idx = dev_start + split_idx * len(count_columns) + count_idx
            positive = {dev_idx: -1.0}
            negative = {dev_idx: -1.0}
            for block_idx, value in enumerate(blocks[column]):
                if value:
                    x_idx = block_idx * n_splits + split_idx
                    positive[x_idx] = float(value)
                    negative[x_idx] = -float(value)
            rows.append((positive, -np.inf, target))
            rows.append((negative, -np.inf, -target))

    # 若相邻冲突 block 分属不同集合，edge 变量取 1 并产生边界惩罚。
    for edge_idx, (left_name, right_name) in enumerate(edges):
        left_idx = block_index[left_name]
        right_idx = block_index[right_name]
        for split_idx in range(n_splits):
            edge_var = edge_start + edge_idx * n_splits + split_idx
            left_var = left_idx * n_splits + split_idx
            right_var = right_idx * n_splits + split_idx
            rows.append(({left_var: 1.0, right_var: -1.0, edge_var: -1.0}, -np.inf, 0.0))
            rows.append(({right_var: 1.0, left_var: -1.0, edge_var: -1.0}, -np.inf, 0.0))

    matrix = lil_matrix((len(rows), n_vars), dtype=float)
    row_lower = np.empty(len(rows), dtype=float)
    row_upper = np.empty(len(rows), dtype=float)
    for row_idx, (coefficients, row_min, row_max) in enumerate(rows):
        for column_idx, value in coefficients.items():
            matrix[row_idx, column_idx] = value
        row_lower[row_idx] = row_min
        row_upper[row_idx] = row_max

    result = milp(
        c=objective,
        integrality=integrality,
        bounds=Bounds(lower, upper),
        constraints=LinearConstraint(matrix.tocsr(), row_lower, row_upper),
        options={"time_limit": float(time_limit_s), "mip_rel_gap": 0.05},
    )
    # HiGHS 到达时间限制时仍可能返回满足全部线性约束的最优可行解。候选搜索
    # 只需要可行分配；最终空间硬约束由独立的成对检查再次验证。
    if result.x is None:
        raise RuntimeError(f"block MILP 求解失败: {result.message}")

    assignment: dict[str, str] = {}
    x_values = result.x[:n_x].reshape(n_blocks, n_splits)
    for block_idx, block_name in enumerate(block_names):
        assignment[block_name] = SPLITS[int(np.argmax(x_values[block_idx]))]
    return assignment


def exclude_cross_split_conflicts(
    buildings: pd.DataFrame,
    building_pairs: np.ndarray,
) -> pd.DataFrame:
    """对跨 split 冲突的两侧建筑进行对称排除。"""

    result = buildings.copy()
    split_values = result["split"].to_numpy()
    result["assigned_split"] = split_values
    excluded = np.zeros(len(result), dtype=bool)
    conflict_count = np.zeros(len(result), dtype=np.int64)
    for left, right in building_pairs:
        if split_values[left] == split_values[right]:
            continue
        excluded[left] = True
        excluded[right] = True
        conflict_count[left] += 1
        conflict_count[right] += 1
    result["spatial_status"] = np.where(excluded, "excluded_boundary", "retained")
    result["boundary_conflict_count"] = conflict_count
    result.loc[excluded, "split"] = "excluded_boundary"
    return result


def candidate_metrics(
    assignments: pd.DataFrame,
    building_pairs: np.ndarray,
) -> dict[str, float | int]:
    """计算候选划分的保留率、比例误差、类别误差与泄露计数。"""

    retained = assignments[assignments["spatial_status"] == "retained"]
    retained_count = len(retained)
    counts = retained["split"].value_counts().reindex(SPLITS, fill_value=0)
    ratios = counts.to_numpy(dtype=float) / max(retained_count, 1)
    ratio_l1 = float(np.abs(ratios - TARGET_RATIOS).sum())

    overall_classes = retained["label_4class"].value_counts(normalize=True)
    class_l1 = 0.0
    missing_class_cells = 0
    for split_name in SPLITS:
        subset = retained[retained["split"] == split_name]
        split_classes = subset["label_4class"].value_counts(normalize=True)
        for label in range(1, 5):
            class_l1 += abs(float(split_classes.get(label, 0.0)) - float(overall_classes.get(label, 0.0)))
            if int((subset["label_4class"] == label).sum()) == 0:
                missing_class_cells += 1

    split_values = assignments["split"].to_numpy()
    statuses = assignments["spatial_status"].to_numpy()
    leaked_pairs = 0
    for left, right in building_pairs:
        if statuses[left] != "retained" or statuses[right] != "retained":
            continue
        if split_values[left] != split_values[right]:
            leaked_pairs += 1

    excluded_count = len(assignments) - retained_count
    # 选择分数只使用几何、标签和排除量，不使用模型结果。
    selection_score = (
        excluded_count / max(len(assignments), 1) * 5.0
        + ratio_l1 * 2.0
        + class_l1
        + missing_class_cells * 10.0
        + leaked_pairs * 100.0
    )
    return {
        "retained_count": retained_count,
        "excluded_count": excluded_count,
        "excluded_fraction": excluded_count / max(len(assignments), 1),
        "train_count": int(counts["train"]),
        "val_count": int(counts["val"]),
        "test_count": int(counts["test"]),
        "ratio_l1_error": ratio_l1,
        "class_l1_error": class_l1,
        "missing_class_cells": missing_class_cells,
        "cross_split_conflict_pairs_retained": leaked_pairs,
        "selection_score": selection_score,
    }


def evaluate_candidate(
    buildings: pd.DataFrame,
    building_pairs: np.ndarray,
    block_size_m: int,
    offset_x_m: int,
    offset_y_m: int,
    buffer_distance_m: int,
    boundary_weight: float,
    strategy: str = "grid",
    n_clusters: int = 150,
    hybrid_threshold: int = 300,
) -> CandidateResult:
    """分配并评估一个候选方案。"""

    if strategy == "city_aware_grid":
        blocked = add_blocks(
            buildings,
            block_size_m=block_size_m,
            offset_x_m=offset_x_m,
            offset_y_m=offset_y_m,
        )
        y_values = np.sort(blocked["centroid_y_m"].to_numpy())
        gap_indices = np.argsort(np.diff(y_values))[-2:]
        cuts = sorted(float((y_values[idx] + y_values[idx + 1]) / 2) for idx in gap_indices)
        blocked["cluster_id"] = np.digitize(blocked["centroid_y_m"].to_numpy(), cuts)
        
        final_pieces = []
        for cluster_id in range(len(cuts) + 1):
            city_blocked = blocked[blocked["cluster_id"] == cluster_id].copy()
            if len(city_blocked) == 0:
                continue
                
            original_indices = city_blocked.index.to_numpy()
            old_to_new = {old: new for new, old in enumerate(original_indices)}
            city_blocked_reset = city_blocked.reset_index(drop=True)
            
            city_pairs = []
            for l, r in building_pairs:
                if l in old_to_new and r in old_to_new:
                    city_pairs.append([old_to_new[l], old_to_new[r]])
            city_pairs = np.array(city_pairs, dtype=int) if city_pairs else np.empty((0, 2), dtype=int)
            
            block_assignment = assign_blocks_milp(city_blocked_reset, city_pairs, boundary_weight)
            city_blocked["split"] = city_blocked["block_id"].map(block_assignment)
            final_pieces.append(city_blocked)
            
        blocked = pd.concat(final_pieces).sort_index()
        blocked = blocked.loc[buildings.index].copy()
    elif strategy == "kmeans":
        blocked = add_blocks_kmeans(buildings, n_clusters=n_clusters, seed=42)
    elif strategy == "hybrid":
        blocked = add_blocks_hybrid(buildings, building_pairs, threshold=hybrid_threshold, n_clusters_for_giant=n_clusters, seed=42)
    else:
        blocked = add_blocks(
            buildings,
            block_size_m=block_size_m,
            offset_x_m=offset_x_m,
            offset_y_m=offset_y_m,
        )
    block_assignment = assign_blocks_milp(blocked, building_pairs, boundary_weight)
    blocked["split"] = blocked["block_id"].map(block_assignment)
    result = exclude_cross_split_conflicts(blocked, building_pairs)
    metrics = candidate_metrics(result, building_pairs)
    metrics.update(
        {
            "strategy": strategy,
            "block_size_m": block_size_m,
            "offset_x_m": offset_x_m,
            "offset_y_m": offset_y_m,
            "n_clusters": n_clusters,
            "hybrid_threshold": hybrid_threshold,
            "buffer_distance_m": buffer_distance_m,
            "boundary_weight": boundary_weight,
            "block_count": int(result["block_id"].nunique()),
            "milp_time_limit_s": 2.0,
            "milp_relative_gap_target": 0.05,
        }
    )
    return CandidateResult(assignments=result, metrics=metrics)
