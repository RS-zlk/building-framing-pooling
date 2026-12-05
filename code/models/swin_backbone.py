"""R2-BDA 的 Swin-Tiny 建筑实例编码主干。

输入：输入适配器输出的 ``(B, C, H, W)`` 特征图，默认 C 为 64。
输出：每栋建筑对应的 ``feature_dim`` 维实例特征。
用法：由 ``R2BDANet(backbone_name='swin_tiny')`` 统一调用。

本实现采用标准 Swin-Tiny 的层深和注意力头数，支持从头训练或加载
ImageNet 权重。预训练模式配合 3 通道传感器适配器使用。
"""

import torch.nn as nn
from torchvision.models import Swin_T_Weights, swin_t
from torchvision.models.swin_transformer import SwinTransformer


class SwinTinyBuildingBackbone(nn.Module):
    """用窗口自注意力提取建筑主体及周边上下文的实例特征。"""

    def __init__(self, in_channels: int = 64, feature_dim: int = 256, pretrained: bool = False):
        super().__init__()
        if pretrained:
            if in_channels != 3:
                raise ValueError("预训练 Swin-Tiny 要求输入适配器输出 3 通道。")
            self.model = swin_t(weights=Swin_T_Weights.DEFAULT)
            self.model.head = nn.Linear(self.model.head.in_features, feature_dim)
        else:
            # 从头训练时采用 Swin-Tiny 配置；分类层输出作为双任务头的实例特征。
            self.model = SwinTransformer(
                patch_size=[4, 4],
                embed_dim=96,
                depths=[2, 2, 6, 2],
                num_heads=[3, 6, 12, 24],
                window_size=[7, 7],
                num_classes=feature_dim,
            )
            # torchvision 默认 patch embedding 接收 3 通道；替换为适配器的输出通道数。
            self.model.features[0][0] = nn.Conv2d(
                in_channels,
                96,
                kernel_size=(4, 4),
                stride=(4, 4),
            )

        self.project_pooled_stage3 = nn.Linear(384, feature_dim)

    def forward(self, x):
        """返回每个建筑 patch 的 ``feature_dim`` 维 Swin-Tiny 特征。"""
        return self.project_pooled(self.pool_spatial(self.forward_spatial(x)))

    def forward_spatial(self, x):
        """返回分类池化前的 BCHW 空间特征图。"""
        x = self.model.features(x)
        x = self.model.norm(x)
        return self.model.permute(x)

    def forward_spatial_stage3(self, x):
        """返回 Stage 3 (14x14) 的 BCHW 空间特征图，维度为 [B, 384, 14, 14]。"""
        for i in range(6):
            x = self.model.features[i](x)
        return self.model.permute(x)

    def pool_spatial(self, features):
        """复用 torchvision Swin 的全局平均池化。"""
        return self.model.avgpool(features).flatten(1)

    def project_pooled(self, features):
        """将 Swin 的池化特征映射为建筑实例特征。"""
        return self.model.head(features)
