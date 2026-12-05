"""
脚本核心功能：R2-BDA 项目的基础 PyTorch Dataset (BuildingInstanceDataset)
特性：
- 能够直接读取 model_ready_patch_index.parquet 进行数据加载
- 支持传入 sensor 列表 (如 ['turkey_wv_visual_rgb', 'haiti_wv']) 从而实现跨事件联合训练
- 支持读取 .png, .jpg 以及多波段的 .tif 影像
- 可选读取同名建筑 mask，并与影像执行同步几何增强
- 动态应用数据增强 (Data Augmentation)
用法：在其他训练脚本中 from scripts.10_building_dataset import BuildingInstanceDataset, get_dataloaders
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from PIL import Image
import tifffile
import albumentations as A
from albumentations.pytorch import ToTensorV2

def _to_hwc(image):
    """Return a TIFF/array as HWC without guessing from spatial dimensions."""
    if image.ndim == 2:
        return image[..., None]
    if image.ndim != 3:
        raise ValueError(f"Expected a 2D or 3D image, got shape {image.shape}")
    # Remote-sensing band-first arrays normally have <= 16 bands.
    if image.shape[0] <= 16 and image.shape[-1] > 16:
        return np.moveaxis(image, 0, -1)
    return image


NORMALIZATION_MODES = (
    "global_percentile_1_99_v1",
    "per_channel_percentile_1_99_v1",
)


def _normalise_image(image, mode="global_percentile_1_99_v1"):
    """Robust per-patch scaling for uint8/uint16/float imagery.

    The percentile clip prevents a few saturated or NoData pixels from setting the
    scale.  It is intentionally sensor-agnostic for the first baseline; record a
    sensor-level normalisation protocol before reporting a final paper result.
    """
    if mode not in NORMALIZATION_MODES:
        raise ValueError(f"未知归一化模式：{mode}")
    image = image.astype(np.float32, copy=False)
    finite = np.isfinite(image)
    if not finite.any():
        return np.zeros_like(image, dtype=np.float32)
    if mode == "global_percentile_1_99_v1":
        low, high = np.nanpercentile(image[finite], (1, 99))
        if high <= low:
            high = low + 1.0
        return np.clip((image - low) / (high - low), 0.0, 1.0).astype(np.float32, copy=False)
    output = np.zeros_like(image, dtype=np.float32)
    for channel in range(image.shape[-1]):
        values = image[..., channel][finite[..., channel]]
        if not len(values):
            continue
        low, high = np.nanpercentile(values, (1, 99))
        output[..., channel] = np.clip(
            (image[..., channel] - low) / max(high - low, 1.0), 0.0, 1.0
        )
    return output


def _resolve_mask_path(base_dir, record):
    """优先使用索引字段，否则从 ``images`` 的同级 ``masks`` 目录推导。"""
    mask_path = record.get("mask_path")
    if pd.notna(mask_path) and str(mask_path).strip():
        path = str(mask_path)
    else:
        parts = list(Path(str(record["image_path"])).parts)
        try:
            parts[parts.index("images")] = "masks"
        except ValueError as exc:
            raise ValueError(
                f"无法从 image_path 推导 mask_path：{record['image_path']}"
            ) from exc
        path = str(Path(*parts))
    return path if os.path.isabs(path) else os.path.join(base_dir, path)


class BuildingInstanceDataset(Dataset):
    def __init__(
        self,
        metadata_path,
        base_dir,
        split,
        sensors,
        transform=None,
        use_mask=False,
        mask_ablation=None,
        channel_indices=None,
        normalization="global_percentile_1_99_v1",
        building_ids=None,
        mask_mode=None,
    ):
        """
        参数:
        - metadata_path: model_ready_patch_index.parquet 的路径
        - base_dir: 基础目录，用于补全 image_path
        - split: 'train', 'val' 或 'test'
        - sensors: sensor 名称列表，如 ['turkey_wv_visual_rgb']
        - transform: albumentations 数据增强
        - use_mask: 是否读取建筑 mask；启用后返回 ``mask`` 张量
        - mask_ablation: None(M2), "M1"(Fixed Center), "M3"(Random Shift), "M4"(Morphological Error)
        - channel_indices: 归一化前选择并重排的零基波段索引
        - building_ids: 可选 building_id 白名单，用于同建筑配对 cohort
        - mask_mode: 模型 mask 模式，如 "matched_support_14x14"
        """
        self.base_dir = base_dir
        self.transform = transform
        self.use_mask = use_mask
        self.mask_ablation = mask_ablation
        self.mask_mode = mask_mode
        self.channel_indices = (
            tuple(int(index) for index in channel_indices)
            if channel_indices is not None
            else None
        )
        if normalization not in NORMALIZATION_MODES:
            raise ValueError(f"未知归一化模式：{normalization}")
        self.normalization = normalization

        # 读取统一索引
        df = pd.read_parquet(metadata_path)

        # 过滤数据
        if building_ids is not None:
            df = df[df['building_id'].astype(str).isin(set([str(b) for b in building_ids]))]
        else:
            df = df[df['split'] == split]

        if isinstance(sensors, str):
            sensors = [sensors]
        df = df[df['sensor'].isin(sensors)]

        self.records = df.to_dict('records')

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        record = self.records[idx]

        # 构建绝对路径
        img_path = os.path.join(self.base_dir, record['image_path'])

        # 读取图像
        if img_path.endswith('.tif') or img_path.endswith('.tiff'):
            # 多波段 TIFF (如 4-band 或 8-band)
            image = _to_hwc(tifffile.imread(img_path))
        else:
            # 普通 RGB
            image = np.array(Image.open(img_path).convert('RGB'))
        if self.channel_indices is not None:
            if not self.channel_indices:
                raise ValueError("channel_indices 不能为空。")
            if min(self.channel_indices) < 0 or max(self.channel_indices) >= image.shape[-1]:
                raise ValueError(
                    f"波段索引 {self.channel_indices} 超出影像通道范围 "
                    f"[0, {image.shape[-1] - 1}]：{img_path}"
                )
            image = image[..., list(self.channel_indices)]
        image = _normalise_image(image, self.normalization)

        mask = None
        if self.use_mask:
            mask_path = _resolve_mask_path(self.base_dir, record)
            if not os.path.exists(mask_path):
                raise FileNotFoundError(
                    f"building_id={record['building_id']} 缺少建筑 mask：{mask_path}"
                )
            mask = tifffile.imread(mask_path)
            if mask.ndim == 3:
                mask = np.squeeze(mask)
            if mask.ndim != 2:
                raise ValueError(f"建筑 mask 必须是单通道，实际 shape={mask.shape}：{mask_path}")
            if mask.shape != image.shape[:2]:
                raise ValueError(
                    f"影像与 mask 尺寸不一致：image={image.shape[:2]}, mask={mask.shape}，"
                    f"building_id={record['building_id']}"
                )
            mask = (mask > 0).astype(np.float32)

            if self.mask_ablation == "M1":
                # M1: Fixed Center-Ring (approx 45x45 based on median Turkey footprint)
                h, w = mask.shape
                mask = np.zeros((h, w), dtype=np.float32)
                cy, cx = h // 2, w // 2
                mask[cy-22:cy+23, cx-22:cx+23] = 1.0
            elif self.mask_ablation == "M3":
                # M3: Random / Area-Matched (Random shift with wrap-around to preserve shape and area)
                # Aim for at least 32px shift, but adapt if image is too small
                dx_min = min(32, max(1, mask.shape[1] // 4))
                dx_max = max(dx_min + 1, mask.shape[1] - dx_min)
                dx = np.random.randint(dx_min, dx_max)
                
                dy_min = min(32, max(1, mask.shape[0] // 4))
                dy_max = max(dy_min + 1, mask.shape[0] - dy_min)
                dy = np.random.randint(dy_min, dy_max)
                
                # Randomly choose sign of shift
                dx = dx if np.random.rand() > 0.5 else -dx
                dy = dy if np.random.rand() > 0.5 else -dy
                mask = np.roll(mask, shift=(dy, dx), axis=(0, 1))
            elif self.mask_ablation == "M4":
                # M4: Morphological Error (Random erosion/dilation to simulate imprecise footprints)
                import scipy.ndimage
                op = np.random.choice(["erode", "dilate"])
                iters = np.random.randint(2, 6) # 2 to 5 iterations
                if op == "erode":
                    mask = scipy.ndimage.binary_erosion(mask, iterations=iters).astype(np.float32)
                else:
                    mask = scipy.ndimage.binary_dilation(mask, iterations=iters).astype(np.float32)

        # 应用数据增强
        if self.transform:
            augmented = self.transform(image=image, mask=mask) if mask is not None else self.transform(image=image)
            image = augmented['image']
            if mask is not None:
                mask = augmented["mask"]
                if not torch.is_tensor(mask):
                    mask = torch.from_numpy(mask)
                mask = mask.float().unsqueeze(0) if mask.ndim == 2 else mask.float()
        else:
            # 基础的 ToTensor
            image = torch.from_numpy(image.transpose(2, 0, 1)).float()
            if mask is not None:
                mask = torch.from_numpy(mask).float().unsqueeze(0)

        if mask is not None and self.mask_mode == "matched_support_14x14":
            from models.matched_support import compute_m1_support_14x14, compute_m2_support_14x14
            if self.mask_ablation in ("M1", "M1_star"):
                supp = compute_m1_support_14x14()
            else:
                m_arr = mask.squeeze().cpu().numpy() if torch.is_tensor(mask) else np.squeeze(mask)
                supp = compute_m2_support_14x14((m_arr > 0.5).astype(np.float32))
            mask = torch.from_numpy(supp).float()

        # 提取标签
        # 注意: 某些数据(如 QQB) 可能只有 label_2class，这里用 -1 作为空缺标记
        label_4class = record.get('label_4class', -1)
        label_2class = record.get('label_2class', -1)

        # 由于 4分类 的原始标签可能是 1,2,3,4，为配合 PyTorch CrossEntropyLoss
        # 我们通常需要将 1~4 映射为 0~3
        # 如果你的原始分类从 0 开始，请注释掉这里的减 1 逻辑
        if pd.notna(label_4class) and label_4class != -1:
            label_4class = int(label_4class) - 1
        else:
            label_4class = -1

        if pd.notna(label_2class) and label_2class != -1:
            label_2class = int(label_2class)
        else:
            label_2class = -1

        sample = {
            'image': image,
            'label_4class': torch.tensor(label_4class, dtype=torch.long),
            'label_2class': torch.tensor(label_2class, dtype=torch.long),
            'building_id': str(record['building_id']),
            'sensor': record['sensor']
        }
        if mask is not None:
            sample["mask"] = mask
        return sample

def get_dataloaders(metadata_path, base_dir, sensors, batch_size=32, num_workers=4, use_mask=False):
    """
    便捷函数：返回 train, val, test 的 DataLoader 字典
    """
    # 基础增强策略 (已扩展：加入像素级扰动和遮挡，缓解无废弃空间划分泄露)
    train_transform = A.Compose([
        A.RandomRotate90(p=0.5),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=15, p=0.4),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.4),
        A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=20, val_shift_limit=15, p=0.3),
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),
        A.CoarseDropout(max_holes=4, max_height=16, max_width=16, p=0.2),
        ToTensorV2()
    ])

    val_transform = A.Compose([
        ToTensorV2()
    ])

    dataloaders = {}

    for split, transform in [('train', train_transform), ('val', val_transform), ('test', val_transform)]:
        ds = BuildingInstanceDataset(
            metadata_path=metadata_path,
            base_dir=base_dir,
            split=split,
            sensors=sensors,
            transform=transform,
            use_mask=use_mask,
        )
        # 如果该划分下有数据，才创建 DataLoader
        if len(ds) > 0:
            dl = DataLoader(
                ds,
                batch_size=batch_size,
                shuffle=(split == 'train'),
                num_workers=num_workers,
                pin_memory=True
            )
            dataloaders[split] = dl
            print(f"Created DataLoader for {split} with {len(ds)} samples.")

    return dataloaders

if __name__ == "__main__":
    # 简单的验证测试
    base = "/path/to/project/datasets/R2_BDA"
    meta = os.path.join(base, "09_metadata", "model_ready_patch_index.parquet")

    if os.path.exists(meta):
        print("Testing PyTorch Dataset loading...")
        dls = get_dataloaders(meta, base, sensors=['turkey_wv_visual_rgb'], batch_size=4, num_workers=0)

        if 'train' in dls:
            batch = next(iter(dls['train']))
            print(f"\nBatch Image shape: {batch['image'].shape}")
            print(f"Batch label_4class: {batch['label_4class']}")
            print(f"Batch label_2class: {batch['label_2class']}")
            print(f"Batch sensor: {batch['sensor']}")
    else:
        print("model_ready_patch_index.parquet not found. Please run 09_generate_model_ready_index.py first.")
