"""音频特征提取"""

import torch
import torch.nn as nn
from tqdm import tqdm
import torchaudio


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


class SpecAugment(nn.Module):
    """SpecAugment数据增强: 频域掩码 + 时域掩码"""

    def __init__(self, freq_mask_param=15, time_mask_param=20, num_freq_masks=1, num_time_masks=1):
        super().__init__()
        # 使用torchaudio内置的transform
        self.freq_mask = torchaudio.transforms.FrequencyMasking(freq_mask_param)
        self.time_mask = torchaudio.transforms.TimeMasking(time_mask_param)
        self.num_freq_masks = num_freq_masks
        self.num_time_masks = num_time_masks

    def forward(self, x):
        # 输入 x: (B, F, T) -> Mel Spectrogram
        if not self.training:
            return x
        
        # 克隆以避免原地修改影响梯度（视情况而定，一般Transform是安全的）
        # 这里直接操作
        for _ in range(self.num_freq_masks):
            x = self.freq_mask(x)
        for _ in range(self.num_time_masks):
            x = self.time_mask(x)
        return x


class ResNetFeatureExtractor(nn.Module):
    """ResNet特征提取器，支持直接输入原始音频并自动提取kaldi fbank特征"""

    def __init__(self, in_dim=80, out_dim=256, sample_rate=16000, use_specaug=False):
        super().__init__()
        self.sample_rate = sample_rate
        self.in_dim = in_dim
        self.use_specaug = use_specaug

        # SpecAugment 模块
        if self.use_specaug:
            self.specaug = SpecAugment(
                freq_mask_param=27, 
                time_mask_param=40, 
                num_freq_masks=2, 
                num_time_masks=2
            )

        # 初始通道扩展 (T, 80) -> (T, 128)
        # 4x Downsampling Strategy
        dim_1 = 128  # 扩展的维度
        # Downsample 1: Conv1 stride=2
        self.conv1 = nn.Conv1d(in_dim, dim_1, kernel_size=5, stride=2, padding=2) 
        self.ln1 = nn.LayerNorm(dim_1)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(0.1)

        # 残差块堆叠
        self.res_blocks = nn.Sequential(
            ResidualBlock(128, 128), ResidualBlock(128, 192), ResidualBlock(192, 256)
        )
        
        # Downsample 2: MaxPool stride=2
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)

        # 输出投影
        self.final_proj = nn.Conv1d(256, out_dim, kernel_size=1)

    def forward(self, x, x_lens):
        # 如果输入是原始音频 [B, 1, T]，先转为kaldi fbank
        if x.dim() == 3 and x.size(1) == 1:
            feats = []
            feat_lens = []
            for i in range(x.size(0)):
                wav = x[i, 0, :x_lens[i]].cpu()  # [T]
                wav = wav * (1 << 15)  # Scale [-1, 1] to [-32768, 32768]
                fbank = torchaudio.compliance.kaldi.fbank(
                    wav.unsqueeze(0),
                    num_mel_bins=self.in_dim,
                    frame_length=25.0,
                    frame_shift=10.0,
                    sample_frequency=self.sample_rate,
                    dither=0.0,
                    energy_floor=0.0
                )
                # 保护：如果fbank帧数为0，补一帧全零
                if fbank.size(0) == 0:
                    fbank = torch.zeros(1, self.in_dim)
                feats.append(fbank)
                feat_lens.append(fbank.size(0))
            max_feat_len = max(feat_lens)
            feats_padded = torch.zeros(len(feats), max_feat_len, self.in_dim, device=x.device)
            for i, fbank in enumerate(feats):
                feats_padded[i, :fbank.size(0), :] = fbank.to(x.device)
            x = feats_padded # [B, 1, T] ->[B, T, 80]
            x_lens = torch.tensor(feat_lens, device=x.device)
        
        # Adjust lengths for downsampling
        # Conv1 (stride 2)
        x_lens = (x_lens + 1) // 2
        
        x = x.permute(0, 2, 1)  # (B, T, 80) -> (B, 80, T)

        # Apply SpecAugment (Training only)
        if self.use_specaug and self.training:
            x = self.specaug(x)

        x = self.conv1(x)
        x = x.permute(0, 2, 1)
        x = self.ln1(x)
        x = self.relu1(x)
        x = self.drop1(x)
        x = self.res_blocks(x)
        
        # MaxPool (stride 2)
        x = x.permute(0, 2, 1) # (B, T, C) -> (B, C, T)
        x = self.pool(x)
        x_lens = x_lens // 2
        x = x.permute(0, 2, 1) # (B, C, T) -> (B, T, C) -> (B, C, T) needed for final_proj
        
        # Final Proj expects (B, C, T)
        x = x.permute(0, 2, 1)
        x = self.final_proj(x)
        return x.permute(0, 2, 1), x_lens  # (B, T, 256), x_lens


# 测试用例
if __name__ == "__main__":
    # Test with SpecAugment
    print("Testing ResNetFeatureExtractor with SpecAugment...")
    model = ResNetFeatureExtractor(use_specaug=True)
    model.train() # Enable training mode for SpecAugment
    
    dummy_input = torch.randn(4, 1, 16650)  # (B, 1, T)
    dummy_lens = torch.tensor([16650]*4)

    output, out_len = model(dummy_input, dummy_lens)

    print(
        f"输入形状: {dummy_input.shape} → 输出形状: {output.shape}"
    )
    print("Output lengths:", out_len)
    print("SpecAugment test passed!")
