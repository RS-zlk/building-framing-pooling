"""评估单传感器 checkpoint，并导出校准与人工复核证据。

输入：训练 checkpoint、模型就绪索引和数据根目录。
输出：测试指标、温度缩放后的预测、复核曲线和复核队列。
用法：
conda activate R2BAD
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE python scripts/12_evaluate_r2bda.py \
  --checkpoint <best.pt>
"""

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import albumentations as A
from albumentations.pytorch import ToTensorV2

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader

from models.r2bda_net import R2BDANet
from src.r2_bda.experiment_summary import binary_metrics, build_review_curve
from src.r2_bda.run_provenance import RunProvenance, file_fingerprint

_default_data_root = REPO_ROOT.parent / "datasets" / "R2_BDA"
DATA_ROOT = _default_data_root if _default_data_root.exists() else Path("/path/to/project/datasets/R2_BDA")



def load_dataset_class():
    spec = importlib.util.spec_from_file_location("building_dataset", REPO_ROOT / "scripts" / "10_building_dataset.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.BuildingInstanceDataset


def collect(model, loader, sensor, device, use_mask, random_mask=False):
    model.eval(); rows = []
    with torch.no_grad():
        for batch in loader:
            if use_mask:
                mask = batch["mask"].to(device)
                if random_mask:
                    if mask.size(0) > 1:
                        mask = torch.roll(mask, shifts=1, dims=0)
                    else:
                        mask = torch.flip(mask, dims=[2, 3])
            else:
                mask = None
            outputs = model(batch["image"].to(device), sensor, mask=mask)
            logits2 = outputs["logits_2class"].cpu()
            logits4 = outputs["logits_4class"].cpu()
            for building_id, label2, label4, logit2, logit4 in zip(
                batch["building_id"],
                batch["label_2class"].tolist(),
                batch["label_4class"].tolist(),
                logits2.tolist(),
                logits4.tolist(),
            ):
                row = {
                    "building_id": building_id,
                    "label": label2,
                    "label_4class": label4,
                    "logit_0": logit2[0],
                    "logit_1": logit2[1],
                }
                row.update({f"logit_4class_{i}": value for i, value in enumerate(logit4)})
                rows.append(row)
    return pd.DataFrame(rows)


def probabilities(frame, temperature):
    logits = torch.tensor(frame[["logit_0", "logit_1"]].to_numpy(), dtype=torch.float32) / temperature
    return torch.softmax(logits, dim=1).numpy()[:, 1]


def fit_temperature(frame):
    labels = torch.tensor(frame.label.to_numpy(), dtype=torch.long)
    logits = torch.tensor(frame[["logit_0", "logit_1"]].to_numpy(), dtype=torch.float32)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)
    def closure():
        opt.zero_grad(); loss = torch.nn.functional.cross_entropy(logits / log_t.exp(), labels); loss.backward(); return loss
    opt.step(closure)
    return float(log_t.exp().detach().clamp(0.05, 20.0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, default=DATA_ROOT / "09_metadata/model_ready_patch_index.parquet")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--max-samples-per-split", type=int, default=None,
                        help="Debug-only deterministic cap; never use for reported experiments.")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--allow-existing-output", action="store_true",
                        help="显式允许写入非空输出目录；默认拒绝以防覆盖既有评估。")
    parser.add_argument("--split-manifest", type=Path, default=None)
    parser.add_argument("--split-mode", choices=("source", "target"), default="target")
    parser.add_argument("--override-sensor", type=str, default=None)
    parser.add_argument("--override-channel-indices", type=str, default=None)
    parser.add_argument("--random-mask", action="store_true",
                        help="评估时打乱/错配 mask，用于测试几何先验的安慰剂效应。")
    parser.add_argument("--mask-ablation", choices=("M1", "M3", "M4"), default=None,
                        help="Mask ablation mode for evaluation causal analysis.")
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    target_sensor = args.override_sensor or checkpoint["sensor"]
    eval_transform = A.Compose([A.Resize(224, 224), ToTensorV2()])
    model_sensor = checkpoint["sensor"]
    channels = checkpoint["channels"]
    args.normalization = checkpoint.get("normalization", "global_percentile_1_99_v1")
    if args.override_channel_indices is not None:
        channel_indices = tuple(int(x.strip()) for x in args.override_channel_indices.split(','))
        if len(channel_indices) != int(channels):
            raise ValueError(f"override_channel_indices 数量与检查点通道数不一致：{len(channel_indices)} vs {channels}")
    else:
        channel_indices = checkpoint.get("channel_indices")
        if channel_indices is not None:
            channel_indices = tuple(int(index) for index in channel_indices)
            if len(channel_indices) != int(channels):
                raise ValueError(
                    "checkpoint channel_indices 数量与训练输入通道数不一致："
                    f"{channel_indices} vs {channels}"
                )
    backbone = checkpoint.get("backbone", "conv")
    use_mask = checkpoint.get("use_mask", False)
    mask_mode = checkpoint.get("mask_mode", "input_concat" if use_mask else "none")
    args.output_dir = args.output_dir or args.checkpoint.parent / "evaluation"
    tracker = RunProvenance(
        args.output_dir,
        args,
        REPO_ROOT,
        "evaluation",
        {
            "checkpoint": file_fingerprint(args.checkpoint),
            "metadata": file_fingerprint(args.metadata),
            "data_root": args.data_root,
        },
        allow_existing=args.allow_existing_output,
    )
    detected = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(detected if args.device == "auto" else args.device)
    model = R2BDANet(
        {model_sensor: channels},
        adapter_dim=checkpoint.get("adapter_dim", 64),
        backbone_name=backbone,
        # Checkpoint weights are loaded below; avoid downloading pretrained weights again.
        pretrained_backbone=False,
        mask_mode=mask_mode,
        ring_width=checkpoint.get("ring_width", 16),
    ).to(device)
    model.load_state_dict(checkpoint["model"], strict=False)
    Dataset = load_dataset_class()
    
    if args.split_manifest:
        with open(args.split_manifest, 'r') as f:
            manifest = json.load(f)
        b_ids = manifest[f"{args.split_mode}_buildings"]
    else:
        b_ids = {"val": None, "test": None}

    frames = {}
    for split in ("val", "test"):
        if b_ids.get(split) is not None and len(b_ids[split]) == 0:
            continue
            
        dataset = Dataset(
            args.metadata,
            args.data_root,
            split,
            target_sensor,
            transform=eval_transform,
            use_mask=use_mask,
            mask_ablation=args.mask_ablation,
            channel_indices=channel_indices,
            normalization=args.normalization,
            building_ids=b_ids.get(split)
        )
        if len(dataset) == 0:
            continue
            
        if args.max_samples_per_split:
            dataset.records = dataset.records[:args.max_samples_per_split]
        frames[split] = collect(
            model,
            DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers),
            model_sensor,
            device,
            use_mask,
            random_mask=args.random_mask,
        )
    if "val" in frames and not frames["val"].empty:
        temperature = fit_temperature(frames["val"])
    else:
        temperature = 1.0

    if "test" not in frames or frames["test"].empty:
        raise RuntimeError("No test data found. Cannot compute metrics.")

    test = frames["test"].copy(); test["damage_probability"] = probabilities(test, temperature)
    test["prediction"] = (test.damage_probability >= .5).astype(int)
    test["prediction_4class"] = test[
        [f"logit_4class_{i}" for i in range(4)]
    ].to_numpy().argmax(axis=1)
    test["uncertainty"] = 1 - np.maximum(test.damage_probability, 1 - test.damage_probability)
    test["review_priority"] = test.uncertainty.rank(method="first", ascending=False).astype(int)
    labels, probs = test.label.to_numpy(), test.damage_probability.to_numpy()
    labels4 = test.label_4class.to_numpy()
    predictions4 = test.prediction_4class.to_numpy()
    per_class4 = f1_score(
        labels4, predictions4, labels=range(4), average=None, zero_division=0
    )
    binary = binary_metrics(labels, test.prediction, probs)
    metrics = {"temperature": temperature, "macro_f1": float(binary["macro_f1"]),
               "damaged_f1": float(binary["damaged_f1"]),
               "damage_precision": float(binary["damage_precision"]),
               "damage_recall": float(binary["damage_recall"]),
               "balanced_accuracy": float(binary["balanced_accuracy"]),
               "brier": float(binary["brier"]), "ece": float(binary["ece"]),
               "macro_f1_4class": float(f1_score(
                   labels4, predictions4, labels=range(4), average="macro", zero_division=0
               )),
               "f1_4class": {str(i): float(value) for i, value in enumerate(per_class4)},
               "confusion_4class": confusion_matrix(
                   labels4, predictions4, labels=range(4)
               ).tolist()}
    test.to_csv(args.output_dir / "test_predictions_and_review_queue.csv", index=False)
    build_review_curve(test).to_csv(args.output_dir / "review_curve.csv", index=False)
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    tracker.complete(metrics=metrics, checkpoint=args.checkpoint)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
