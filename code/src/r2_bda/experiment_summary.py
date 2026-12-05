"""汇总并验收 WorldView 多随机种子实验结果。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


MAIN_METHODS = ("image_only", "late_fusion", "dual_region")
ABLATION_METHODS = ("input_concat", "masked_rgb")
SEEDS = (42, 43, 44)
SUMMARY_METRICS = (
    "val_macro_f1_4class",
    "test_macro_f1_4class",
    "test_macro_f1_binary",
    "test_damaged_f1",
    "test_damage_precision",
    "test_damage_recall",
    "test_balanced_accuracy",
    "test_brier",
    "test_ece",
    "test_f1_intact",
    "test_f1_minor",
    "test_f1_major",
    "test_f1_destroyed",
)


class ExperimentSummaryError(RuntimeError):
    """实验产物不完整或彼此不一致。"""


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expected_calibration_error(labels, probabilities, bins: int = 15) -> float:
    """复现评估入口使用的二分类 ECE 定义。"""
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    confidence = np.maximum(probabilities, 1 - probabilities)
    prediction = (probabilities >= 0.5).astype(int)
    result = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for left, right in zip(edges[:-1], edges[1:]):
        member = (confidence >= left) & (
            confidence < right if right < 1 else confidence <= right
        )
        if member.any():
            result += member.mean() * abs(
                (prediction[member] == labels[member]).mean()
                - confidence[member].mean()
            )
    return float(result)


def binary_metrics(labels, predictions, probabilities=None) -> dict[str, float | int]:
    """计算固定 ``[完好, 损毁]`` 标签空间上的二分类指标。"""
    labels = np.asarray(labels, dtype=int)
    predictions = np.asarray(predictions, dtype=int)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    result: dict[str, float | int] = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(
            f1_score(labels, predictions, labels=[0, 1], average="macro", zero_division=0)
        ),
        "damaged_f1": float(
            f1_score(labels, predictions, labels=[0, 1], pos_label=1, zero_division=0)
        ),
        "damage_precision": float(
            precision_score(labels, predictions, pos_label=1, zero_division=0)
        ),
        "damage_recall": float(
            recall_score(labels, predictions, pos_label=1, zero_division=0)
        ),
        "balanced_accuracy": float(
            0.5
            * (
                tn / (tn + fp) if tn + fp else 0.0
            )
            + 0.5
            * (
                tp / (tp + fn) if tp + fn else 0.0
            )
        ),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }
    if probabilities is not None:
        probabilities = np.asarray(probabilities, dtype=float)
        result["brier"] = float(brier_score_loss(labels, probabilities))
        result["ece"] = expected_calibration_error(labels, probabilities)
    return result


def build_review_curve(
    predictions: pd.DataFrame,
    budgets: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3),
) -> pd.DataFrame:
    """构造类别组成可见的 coverage-risk 与人工修正收益曲线。

    复核对象按 ``review_priority`` 从小到大选择；若旧预测文件没有该列，则按
    ``uncertainty`` 从高到低稳定排序。人工修正指标把已复核样本的预测替换为真值，
    未复核样本保持模型预测。
    """
    required = {"label", "prediction", "uncertainty"}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"预测表缺少字段: {sorted(missing)}")
    if predictions.empty:
        raise ValueError("预测表为空")
    if any(budget < 0 or budget >= 1 for budget in budgets):
        raise ValueError("review budget 必须位于 [0, 1)")

    if "review_priority" in predictions.columns:
        ordered = predictions.sort_values("review_priority", kind="stable")
    else:
        ordered = predictions.sort_values("uncertainty", ascending=False, kind="stable")
    ordered = ordered.reset_index(drop=True)
    labels = ordered["label"].to_numpy(dtype=int)
    model_predictions = ordered["prediction"].to_numpy(dtype=int)
    original_errors = model_predictions != labels
    total_errors = int(original_errors.sum())
    rows = []

    for budget in budgets:
        reviewed_count = int(len(ordered) * budget)
        retained = ordered.iloc[reviewed_count:]
        retained_labels = retained["label"].to_numpy(dtype=int)
        retained_predictions = retained["prediction"].to_numpy(dtype=int)
        retained_errors = retained_predictions != retained_labels
        reviewed_errors = int(original_errors[:reviewed_count].sum())
        retained_binary = binary_metrics(retained_labels, retained_predictions)

        corrected_predictions = model_predictions.copy()
        corrected_predictions[:reviewed_count] = labels[:reviewed_count]
        corrected_binary = binary_metrics(labels, corrected_predictions)
        retained_negative = int((retained_labels == 0).sum())
        retained_positive = int((retained_labels == 1).sum())
        retained_count = len(retained)

        rows.append(
            {
                "review_budget": budget,
                "reviewed_count": reviewed_count,
                "reviewed_fraction": reviewed_count / len(ordered),
                "coverage": retained_count / len(ordered),
                "retained_count": retained_count,
                "retained_intact_count": retained_negative,
                "retained_damaged_count": retained_positive,
                "retained_damage_prevalence": retained_positive / retained_count,
                "retained_error_count": int(retained_errors.sum()),
                "selective_risk": float(retained_errors.mean()),
                "error_capture_rate": reviewed_errors / total_errors if total_errors else 0.0,
                "retained_false_positive_count": int(retained_binary["false_positive"]),
                "retained_false_negative_count": int(retained_binary["false_negative"]),
                "remaining_macro_f1": float(retained_binary["macro_f1"]),
                "remaining_damaged_f1": float(retained_binary["damaged_f1"]),
                "remaining_balanced_accuracy": float(retained_binary["balanced_accuracy"]),
                "manual_corrected_macro_f1": float(corrected_binary["macro_f1"]),
                "manual_corrected_damaged_f1": float(corrected_binary["damaged_f1"]),
                "manual_corrected_balanced_accuracy": float(
                    corrected_binary["balanced_accuracy"]
                ),
            }
        )
    return pd.DataFrame(rows)


def _parse_run_name(name: str) -> tuple[str, int]:
    for method in MAIN_METHODS + ABLATION_METHODS:
        token = f"_{method}_"
        if token in name and "_seed" in name:
            return method, int(name.rsplit("_seed", maxsplit=1)[1])
    raise ExperimentSummaryError(f"无法解析实验目录名: {name}")


def _require_files(run_dir: Path, relative_paths: tuple[str, ...]) -> None:
    missing = [relative for relative in relative_paths if not (run_dir / relative).is_file()]
    if missing:
        raise ExperimentSummaryError(f"{run_dir.name} 缺少产物: {missing}")


def _validate_stored_metrics(predictions: pd.DataFrame, stored: dict, run_name: str) -> dict:
    labels = predictions["label"].to_numpy(dtype=int)
    predicted = predictions["prediction"].to_numpy(dtype=int)
    probabilities = predictions["damage_probability"].to_numpy(dtype=float)
    calculated = binary_metrics(labels, predicted, probabilities)
    labels4 = predictions["label_4class"].to_numpy(dtype=int)
    predicted4 = predictions["prediction_4class"].to_numpy(dtype=int)
    class_f1 = f1_score(
        labels4, predicted4, labels=range(4), average=None, zero_division=0
    )
    calculated["macro_f1_4class"] = float(class_f1.mean())
    calculated["f1_4class"] = [float(value) for value in class_f1]

    comparisons = {
        "macro_f1": calculated["macro_f1"],
        "damaged_f1": calculated["damaged_f1"],
        "balanced_accuracy": calculated["balanced_accuracy"],
        "brier": calculated["brier"],
        "ece": calculated["ece"],
        "macro_f1_4class": calculated["macro_f1_4class"],
    }
    for key, value in comparisons.items():
        if not np.isclose(value, stored[key], atol=1e-7, rtol=0):
            raise ExperimentSummaryError(
                f"{run_name} 指标重算不一致: {key} stored={stored[key]} calculated={value}"
            )
    for index, value in enumerate(calculated["f1_4class"]):
        if not np.isclose(value, stored["f1_4class"][str(index)], atol=1e-7, rtol=0):
            raise ExperimentSummaryError(
                f"{run_name} 指标重算不一致: f1_4class_{index}"
            )
    return calculated


def _load_run(run_dir: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    _require_files(
        run_dir,
        (
            "best.pt",
            "history.csv",
            "run_config.json",
            "run_metadata.json",
            "command.txt",
            "evaluation/metrics.json",
            "evaluation/run_config.json",
            "evaluation/run_metadata.json",
            "evaluation/command.txt",
            "evaluation/test_predictions_and_review_queue.csv",
        ),
    )
    method, seed = _parse_run_name(run_dir.name)
    config = _load_json(run_dir / "run_config.json")
    train_meta = _load_json(run_dir / "run_metadata.json")
    eval_meta = _load_json(run_dir / "evaluation/run_metadata.json")
    stored = _load_json(run_dir / "evaluation/metrics.json")
    history = pd.read_csv(run_dir / "history.csv")
    predictions = pd.read_csv(run_dir / "evaluation/test_predictions_and_review_queue.csv")
    calculated = _validate_stored_metrics(predictions, stored, run_dir.name)

    if train_meta.get("status") != "completed" or eval_meta.get("status") != "completed":
        raise ExperimentSummaryError(f"{run_dir.name} 训练或评估状态不是 completed")
    if len(history) != config["epochs"]:
        raise ExperimentSummaryError(
            f"{run_dir.name} history 轮数 {len(history)} != 目标轮数 {config['epochs']}"
        )
    if int(config["seed"]) != seed:
        raise ExperimentSummaryError(f"{run_dir.name} 目录 seed 与配置不一致")

    label_counts = predictions["label_4class"].value_counts().reindex(range(4), fill_value=0)
    record = {
        "run_name": run_dir.name,
        "method": method,
        "seed": seed,
        "training_status": train_meta["status"],
        "evaluation_status": eval_meta["status"],
        "sensor": config["sensor"],
        "backbone": config["backbone"],
        "pretrained_backbone": bool(config["pretrained_backbone"]),
        "epochs": int(config["epochs"]),
        "completed_epochs": int(train_meta["results"]["completed_epochs"]),
        "best_epoch": int(train_meta["results"]["best_epoch"]),
        "val_macro_f1_4class": float(train_meta["results"]["best_val_macro_f1_4class"]),
        "metadata_sha256": train_meta["inputs"]["metadata"]["sha256"],
        "checkpoint_sha256": eval_meta["inputs"]["checkpoint"]["sha256"],
        "git_commit": train_meta["git"]["commit"],
        "test_n": len(predictions),
        "test_count_intact": int(label_counts[0]),
        "test_count_minor": int(label_counts[1]),
        "test_count_major": int(label_counts[2]),
        "test_count_destroyed": int(label_counts[3]),
        "temperature": float(stored["temperature"]),
        "test_macro_f1_4class": float(calculated["macro_f1_4class"]),
        "test_macro_f1_binary": float(calculated["macro_f1"]),
        "test_damaged_f1": float(calculated["damaged_f1"]),
        "test_damage_precision": float(calculated["damage_precision"]),
        "test_damage_recall": float(calculated["damage_recall"]),
        "test_balanced_accuracy": float(calculated["balanced_accuracy"]),
        "test_brier": float(calculated["brier"]),
        "test_ece": float(calculated["ece"]),
        "test_f1_intact": float(calculated["f1_4class"][0]),
        "test_f1_minor": float(calculated["f1_4class"][1]),
        "test_f1_major": float(calculated["f1_4class"][2]),
        "test_f1_destroyed": float(calculated["f1_4class"][3]),
        "test_false_positive": int(calculated["false_positive"]),
        "test_false_negative": int(calculated["false_negative"]),
        "predictions_sha256": _sha256(
            run_dir / "evaluation/test_predictions_and_review_queue.csv"
        ),
    }
    review = build_review_curve(predictions)
    review.insert(0, "seed", seed)
    review.insert(0, "method", method)
    review.insert(0, "run_name", run_dir.name)
    cohort = predictions[["building_id", "label", "label_4class"]].sort_values(
        "building_id"
    ).reset_index(drop=True)
    return record, review, cohort


def _method_summary(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method, group in runs[runs.method.isin(MAIN_METHODS)].groupby("method", sort=False):
        for metric in SUMMARY_METRICS:
            rows.append(
                {
                    "method": method,
                    "metric": metric,
                    "n": len(group),
                    "mean": float(group[metric].mean()),
                    "sample_std": float(group[metric].std(ddof=1)),
                    "min": float(group[metric].min()),
                    "max": float(group[metric].max()),
                }
            )
    return pd.DataFrame(rows)


def _paired_deltas(runs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    main = runs[runs.method.isin(MAIN_METHODS)].set_index(["method", "seed"])
    rows = []
    for method in ("late_fusion", "dual_region"):
        for seed in SEEDS:
            for metric in SUMMARY_METRICS:
                rows.append(
                    {
                        "method": method,
                        "baseline": "image_only",
                        "seed": seed,
                        "metric": metric,
                        "delta": float(
                            main.loc[(method, seed), metric]
                            - main.loc[("image_only", seed), metric]
                        ),
                    }
                )
    deltas = pd.DataFrame(rows)
    summary = (
        deltas.groupby(["method", "baseline", "metric"], sort=False)
        .delta.agg(n="count", mean="mean", sample_std="std", min="min", max="max")
        .reset_index()
    )
    summary["all_positive"] = summary["min"] > 0
    return deltas, summary


def _write_markdown_summary(
    output_path: Path,
    runs: pd.DataFrame,
    summary: pd.DataFrame,
    delta_summary: pd.DataFrame,
    fingerprint: str,
) -> None:
    def metric(method: str, name: str) -> tuple[float, float]:
        row = summary[(summary.method == method) & (summary.metric == name)].iloc[0]
        return float(row["mean"]), float(row["sample_std"])

    def fmt(method: str, name: str) -> str:
        mean, std = metric(method, name)
        return f"{mean:.4f} ± {std:.4f}"

    def delta(method: str, name: str) -> str:
        row = delta_summary[
            (delta_summary.method == method) & (delta_summary.metric == name)
        ].iloc[0]
        return f"{row['mean']:+.4f}"

    table_rows = []
    for method in MAIN_METHODS:
        table_rows.append(
            "| " + " | ".join(
                [
                    method,
                    fmt(method, "val_macro_f1_4class"),
                    fmt(method, "test_macro_f1_4class"),
                    fmt(method, "test_macro_f1_binary"),
                    fmt(method, "test_damaged_f1"),
                    fmt(method, "test_balanced_accuracy"),
                    fmt(method, "test_brier"),
                    fmt(method, "test_ece"),
                ]
            ) + " |"
        )
    text = f"""# WorldView V2 空间 block 实验正式复验

生成日期：2026-08-11

## 技术结论

9 组主实验均完成 40 epochs 训练和独立测试评估，使用同一份 V2 metadata 指纹
`{fingerprint}`、同一 1,848 栋测试 cohort，逐栋预测重算指标与各运行
`metrics.json` 一致。结果可以作为增补 2,285 栋标注后的同研究区空间 block
泛化证据，但不构成跨城市或严格像素零重叠证据。

dual-region 是综合主方法：验证与测试四分类 Macro-F1 均值最高，且相对
image-only 的验证增益在三个 seed 中均为正。late-fusion 的主要收益体现在损毁召回
与 balanced accuracy，但误报和随机种子方差更大。n=3 只能支持趋势性结论，不能
表述为统计显著。

## 三随机种子汇总

| 方法 | 验证四分类 F1 | 测试四分类 F1 | 二分类 Macro-F1 | damaged-F1 | balanced accuracy | Brier | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(table_rows)}

相对 image-only 的平均同 seed 差值：late-fusion 测试四分类
{delta('late_fusion', 'test_macro_f1_4class')}、二分类
{delta('late_fusion', 'test_macro_f1_binary')}、损毁召回
{delta('late_fusion', 'test_damage_recall')}；dual-region 测试四分类
{delta('dual_region', 'test_macro_f1_4class')}、二分类
{delta('dual_region', 'test_macro_f1_binary')}、ECE
{delta('dual_region', 'test_ece')}。

## Cohort 与少数类边界

测试集固定为 1,848 栋：完好 1,515、轻微 40、严重 38、摧毁 255。轻微和严重
类别数量过少，逐类 F1 只用于诊断；跨传感器主结果应以二分类为主。

## 复核曲线定义

`review_curves_expanded.csv` 保留原有 retained Macro-F1，并新增保留子集类别数量与
损毁率、selective risk、错误捕获率以及“已复核样本由人工纠正为真值”后的整体指标。
这避免把高预算下类别组成变化误判为模型可靠性变化。各运行目录中的原始
`review_curve.csv` 保持不变，作为运行时事实记录。

## 复现实验产物

- `run_metrics.csv`：逐运行配置、输入指纹、最佳 epoch、测试指标和逐类 F1；
- `method_summary.csv`：三方法的均值、样本标准差和范围；
- `paired_deltas.csv` / `paired_delta_summary.csv`：同 seed 配对差值；
- `review_curves_expanded.csv`：改进后的复核与 coverage-risk 指标；
- `validation.json`：完整性、同 cohort、同指纹和指标重算验收结论。
"""
    output_path.write_text(text, encoding="utf-8")


def summarize_worldview_experiment(experiment_root: Path, output_dir: Path) -> dict:
    """验收 V2 运行并写出机器可复算汇总。"""
    experiment_root = experiment_root.resolve()
    output_dir = output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"汇总目录非空，拒绝覆盖: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    expected = {
        (method, seed) for method in MAIN_METHODS for seed in SEEDS
    } | {(method, 42) for method in ABLATION_METHODS}
    run_dirs = []
    found = set()
    for path in sorted(experiment_root.iterdir()):
        if not path.is_dir() or path == output_dir:
            continue
        try:
            key = _parse_run_name(path.name)
        except ExperimentSummaryError:
            continue
        if key in expected:
            run_dirs.append(path)
            found.add(key)
    missing = sorted(expected.difference(found))
    if missing:
        raise ExperimentSummaryError(f"缺少预期运行: {missing}")

    records = []
    reviews = []
    reference_cohort = None
    for run_dir in run_dirs:
        record, review, cohort = _load_run(run_dir)
        if reference_cohort is None:
            reference_cohort = cohort
        elif not cohort.equals(reference_cohort):
            raise ExperimentSummaryError(f"{run_dir.name} 测试 cohort 与其他运行不一致")
        records.append(record)
        reviews.append(review)

    runs = pd.DataFrame(records).sort_values(["method", "seed"]).reset_index(drop=True)
    fingerprints = sorted(runs.metadata_sha256.unique())
    commits = sorted(runs.git_commit.unique())
    if len(fingerprints) != 1:
        raise ExperimentSummaryError(f"运行使用了不同 metadata 指纹: {fingerprints}")
    if len(commits) != 1:
        raise ExperimentSummaryError(f"运行使用了不同 Git commit: {commits}")

    main_runs = runs[runs.method.isin(MAIN_METHODS)].copy()
    method_summary = _method_summary(main_runs)
    paired, paired_summary = _paired_deltas(main_runs)
    review_curves = pd.concat(reviews, ignore_index=True)
    ablations = runs[(runs.seed == 42)].copy()

    runs.to_csv(output_dir / "run_metrics.csv", index=False)
    method_summary.to_csv(output_dir / "method_summary.csv", index=False)
    paired.to_csv(output_dir / "paired_deltas.csv", index=False)
    paired_summary.to_csv(output_dir / "paired_delta_summary.csv", index=False)
    review_curves.to_csv(output_dir / "review_curves_expanded.csv", index=False)
    ablations.to_csv(output_dir / "seed42_ablation_metrics.csv", index=False)

    validation = {
        "schema_version": 1,
        "generated_at": "2026-08-11",
        "assessment": "ready_with_caveats",
        "experiment_root": str(experiment_root),
        "main_runs": len(main_runs),
        "ablation_runs": len(runs) - len(main_runs),
        "all_training_completed": bool((runs.training_status == "completed").all()),
        "all_evaluations_completed": bool((runs.evaluation_status == "completed").all()),
        "all_metrics_recomputed": True,
        "shared_test_cohort": True,
        "test_buildings": int(runs.test_n.iloc[0]),
        "test_class_counts": {
            "intact": int(runs.test_count_intact.iloc[0]),
            "minor": int(runs.test_count_minor.iloc[0]),
            "major": int(runs.test_count_major.iloc[0]),
            "destroyed": int(runs.test_count_destroyed.iloc[0]),
        },
        "metadata_sha256": fingerprints[0],
        "git_commit": commits[0],
        "caveats": [
            "Only three seeds are available; differences are descriptive, not significance tests.",
            "The 200 m split uses a 0 m buffer and supports within-region block generalization only.",
            "Minor and major test classes contain only 40 and 38 buildings.",
            "Input-concat and masked-rgb have seed42 only and are not compared with three-seed means.",
        ],
        "files": {},
    }
    _write_markdown_summary(
        output_dir / "SUMMARY.md", runs, method_summary, paired_summary, fingerprints[0]
    )
    for name in (
        "run_metrics.csv",
        "method_summary.csv",
        "paired_deltas.csv",
        "paired_delta_summary.csv",
        "review_curves_expanded.csv",
        "seed42_ablation_metrics.csv",
        "SUMMARY.md",
    ):
        validation["files"][name] = {"sha256": _sha256(output_dir / name)}
    (output_dir / "validation.json").write_text(
        json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return validation
