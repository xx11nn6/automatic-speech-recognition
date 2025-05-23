"""音频特征提取"""

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """带通道扩展的残差块，保持时间维度"""

    def __init__(self, in_channels, out_channels, expansion=2):
        super().__init__()
        mid_channels = in_channels * expansion

        self.conv_layers = nn.Sequential(
            nn.Conv1d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.LayerNorm(mid_channels),
            nn.ReLU(),
            nn.Conv1d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.LayerNorm(out_channels),
        )

        # 通道调整模块
        self.shortcut = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

        self.final_activation = nn.ReLU()

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.conv_layers(x)
        return self.final_activation(out + residual)


class ResNetFeatureExtractor(nn.Module):
    """ResNet特征提取器"""

    def __init__(self, in_dim=80, out_dim=256):
        super().__init__()

        # 初始通道扩展 (B, T, 80) -> (B, T, 128)
        self.init_conv = nn.Sequential(
            nn.Conv1d(in_dim, 128, kernel_size=5, padding=2),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.1),
        )

        # 残差块堆叠
        self.res_blocks = nn.Sequential(
            ResidualBlock(128, 128), ResidualBlock(128, 192), ResidualBlock(192, 256)
        )

        # 输出投影
        self.final_proj = nn.Conv1d(256, out_dim, kernel_size=1)

    def forward(self, x):
        # 输入形状: (B, T, 80)
        x = x.transpose(1, 2)  # (B, 80, T)

        x = self.init_conv(x)
        x = self.res_blocks(x)
        x = self.final_proj(x)

        return x.transpose(1, 2)  # (B, T, 256)


# 测试用例
if __name__ == "__main__":
    model = ResNetFeatureExtractor()
    dummy_input = torch.randn(32, 500, 80)  # (B, T, 80)
    output = model(dummy_input)
    print(
        f"输入形状: {dummy_input.shape} → 输出形状: {output.shape}"
    )  # 应输出 (32, 500, 256)
