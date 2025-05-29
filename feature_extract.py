"""音频特征提取"""

import torch
import torch.nn as nn
from tqdm import tqdm


class ResidualBlock(nn.Module):
    """带通道扩展的残差块，保持时间维度"""

    def __init__(self, in_channels, out_channels, expansion=2):
        super().__init__()
        mid_channels = in_channels * expansion

        self.conv1 = nn.Conv1d(in_channels, mid_channels, kernel_size=3, padding='same', bias=False)
        self.ly1 = nn.LayerNorm(mid_channels)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv1d(mid_channels, out_channels, kernel_size=3, padding='same', bias=False)
        self.ln2 = nn.LayerNorm(out_channels)

        # 通道调整模块
        self.shortcut = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

        self.final_activation = nn.ReLU()

    def forward(self, x):
        residual = self.shortcut(x.permute(0, 2, 1))
        out = x.permute(0, 2, 1)  # (B, T, in_dim) -> (B, in_dim, T)
        out = self.conv1(out)  # (B, in_dim, T) -> (B, mid_dim, T)
        out = out.permute(0, 2, 1)  # (B, mid_dim, T) -> (B, T, mid_dim)
        out = self.ly1(out)
        out = self.relu1(out)

        out = out.permute(0, 2, 1)  # (B, T, mid_dim) -> (B, mid_dim, T)
        out = self.conv2(out)  # (B, mid_dim, T) -> (B, out_dim, T)
        out = out.permute(0, 2, 1)  # (B, out_dim, T) -> (B, T, out_dim)
        out = self.ln2(out)

        out = out + residual.permute(0, 2, 1)

        return self.final_activation(out)


class ResNetFeatureExtractor(nn.Module):
    """ResNet特征提取器"""

    def __init__(self, in_dim=80, out_dim=256):
        super().__init__()

        # 初始通道扩展 (T, 80) -> (T, 128)
        dim_1 = 128  # 扩展的维度
        self.conv1 = nn.Conv1d(in_dim, dim_1, kernel_size=5, padding='same')
        self.ln1 = nn.LayerNorm(dim_1)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(0.1)

        # 残差块堆叠
        self.res_blocks = nn.Sequential(
            ResidualBlock(128, 128), ResidualBlock(128, 192), ResidualBlock(192, 256)
        )

        # 输出投影
        self.final_proj = nn.Conv1d(256, out_dim, kernel_size=1)

    def forward(self, x, x_lens):
        # 初始通道扩展 (B, T, 80) -> (B, T, dim_1)
        x = x.permute(0, 2, 1)  # (B, T, 80) -> (B, 80, T)
        x = self.conv1(x)  # (B, 80, T) -> (B, 128, T)
        x = x.permute(0, 2, 1)  # (B, 128, T) -> (B, T, 128)
        x = self.ln1(x)
        x = self.relu1(x)
        x = self.drop1(x)

        x = self.res_blocks(x)  # (B, T, 128) -> (B, T, 256)
        x = x.permute(0, 2, 1)  # (B, T, 256) -> (B, 256, T)
        x = self.final_proj(x)
        # x_lens: 批次最大序列长度，用于参数传递
        return x.permute(0, 2, 1), x_lens  # (B, T, 256)


# 测试用例
if __name__ == "__main__":
    model = ResNetFeatureExtractor()
    dummy_input = torch.randn(32, 500, 80)  # (B, T, 80)

    output, out_len = model(dummy_input)

    print(
        f"输入形状: {dummy_input.shape} → 输出形状: {output.shape}"
    )  # 应输出 (32, 500, 256)
    print(out_len)
