"""
轻量输入适配器 (Lightweight Input Adapter)
核心功能：应对 TGRS 计划中的跨传感器输入不一致问题 (3-band RGB, 4-band GF, 8-band WV)
策略：将所有异构光谱输入映射到一个统一维度的共享浅层特征空间 (如 D 维)，供下游的建筑级 Encoder 消费。
"""

import torch
import torch.nn as nn

class Conv1x1Adapter(nn.Module):
    """
    最基础的 1x1 卷积通道适配器
    不论输入是 3 波段还是 8 波段，直接投影到 target_channels 维度
    """
    def __init__(self, in_channels, target_channels=64):
        super().__init__()
        if in_channels == 3 and target_channels == 3:
            # Pass-through for pretrained models expecting RGB
            self.adapter = nn.Identity()
        else:
            self.adapter = nn.Sequential(
                nn.Conv2d(in_channels, target_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(target_channels),
                nn.GELU()
            )
        
    def forward(self, x):
        # x: (B, in_channels, H, W)
        return self.adapter(x)

class SensorConditionedAdapter(nn.Module):
    """
    带传感器标识条件的输入适配器 (类似 FiLM 思想)
    可根据输入的传感器名称动态调整特征缩放与平移
    """
    def __init__(self, in_channels, num_sensors, target_channels=64):
        super().__init__()
        self.base_conv = nn.Conv2d(in_channels, target_channels, kernel_size=1, bias=False)
        self.sensor_embedding = nn.Embedding(num_sensors, target_channels * 2)
        self.act = nn.GELU()
        
    def forward(self, x, sensor_id):
        # x: (B, in_channels, H, W)
        feat = self.base_conv(x)
        
        # FiLM: (B, target_channels * 2) -> gamma, beta
        cond = self.sensor_embedding(sensor_id)
        gamma, beta = cond.chunk(2, dim=-1)
        
        # 广播到 (B, target_channels, H, W)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        
        feat = feat * (1 + gamma) + beta
        return self.act(feat)

class MultiSensorAdapter(nn.Module):
    """
    统一网关模块，根据配置自动选择合适的底层适配器
    """
    def __init__(self, sensor_configs, target_channels=64):
        """
        sensor_configs: dict 映射传感器名称到波段数, e.g.,
        {
            'turkey_wv_visual_rgb': 3,
            'turkey_wv_ms': 8,
            'turkey_gf2_mss': 4
        }
        """
        super().__init__()
        self.adapters = nn.ModuleDict()
        for sensor_name, in_c in sensor_configs.items():
            self.adapters[sensor_name] = Conv1x1Adapter(in_channels=in_c, target_channels=target_channels)
            
    def forward(self, x, sensor_name):
        if sensor_name not in self.adapters:
            raise ValueError(f"Unknown sensor: {sensor_name}")
        return self.adapters[sensor_name](x)

if __name__ == "__main__":
    # 测试代码
    dummy_wv_ms = torch.randn(2, 8, 256, 256)
    dummy_gf_rgb = torch.randn(2, 3, 256, 256)
    
    configs = {
        'turkey_wv_ms': 8,
        'turkey_wv_visual_rgb': 3
    }
    
    gateway = MultiSensorAdapter(configs, target_channels=64)
    
    out_ms = gateway(dummy_wv_ms, 'turkey_wv_ms')
    out_rgb = gateway(dummy_gf_rgb, 'turkey_wv_visual_rgb')
    
    print(f"Output WV MS shape: {out_ms.shape}")
    print(f"Output GF RGB shape: {out_rgb.shape}")
    print("MultiSensor Adapter tests passed!")
