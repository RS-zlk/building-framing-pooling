"""WorldView 建筑级基线的轻量实例编码主干。

输入：输入适配器输出的特征图，形状为 ``(B, C, H, W)``。
输出：每栋建筑对应的实例特征向量，形状为 ``(B, feature_dim)``。
用法：由 ``R2BDANet`` 统一调用，不直接处理原始多光谱影像。
"""

import torch.nn as nn


class ConvNormAct(nn.Sequential):
    """卷积、批归一化与 GELU 激活的基础特征提取单元。"""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )


class BuildingInstanceBackbone(nn.Module):
    """将以建筑为中心的 patch 编码为单个建筑实例特征。"""

    def __init__(self, in_channels: int = 64, feature_dim: int = 256):
        super().__init__()
        # 通过两次下采样提取建筑主体及其周边上下文的层级语义。
        self.features = nn.Sequential(
            ConvNormAct(in_channels, 64),
            ConvNormAct(64, 64),
            ConvNormAct(64, 128, stride=2),
            ConvNormAct(128, 128),
            ConvNormAct(128, feature_dim, stride=2),
            ConvNormAct(feature_dim, feature_dim),
        )
        # 自适应池化使不同输入尺寸最终都对应固定长度的实例特征。
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        """返回每个输入建筑 patch 的 ``feature_dim`` 维特征向量。"""
        return self.project_pooled(self.pool_spatial(self.forward_spatial(x)))

    def forward_spatial(self, x):
        """返回池化前的空间特征图，供 mask 引导的区域池化使用。"""
        return self.features(x)

    def pool_spatial(self, features):
        """对空间特征执行全局平均池化。"""
        return self.pool(features).flatten(1)

    def project_pooled(self, features):
        """CNN 主干的池化特征已是目标维度，无需额外投影。"""
        return features
