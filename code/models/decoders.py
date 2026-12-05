"""WorldView-first R2-BDA 基线的建筑级多任务决策头。

输入：建筑实例编码器输出的特征向量。
输出：四级损毁和完好/损毁二分类的 logits。
用法：由 ``R2BDANet`` 调用，训练阶段分别计算两项分类损失。
"""

import torch.nn as nn


class MultiTaskDecisionHead(nn.Module):
    """同时预测细粒度四级损毁与业务二分类损毁标签。"""

    def __init__(self, feature_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        # 共享归一化和 dropout，减少小样本训练时决策头的过拟合。
        self.trunk = nn.Sequential(nn.LayerNorm(feature_dim), nn.Dropout(dropout))
        # 四级标签顺序：无损、轻微、严重、摧毁。
        self.fine_head = nn.Linear(feature_dim, 4)
        # 业务标签顺序：完好、损毁。
        self.binary_head = nn.Linear(feature_dim, 2)

    def forward(self, features):
        """返回供交叉熵损失直接使用的四分类和二分类 logits。"""
        features = self.trunk(features)
        return {
            "logits_4class": self.fine_head(features),
            "logits_2class": self.binary_head(features),
        }
