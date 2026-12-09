"""Acoustic feature extraction, CMVN, SpecAugment, and 2D/ResNet frontends."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torchaudio


class GPUFbankExtractor(nn.Module):
    """Vectorized GPU log-Mel FBank extractor with masked utterance or global CMVN."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_mels: int = 80,
        n_fft: int = 512,
        win_length: int = 400,
        hop_length: int = 160,
        f_min: float = 20.0,
        f_max: float = 7600.0,
        preemph: float = 0.97,
        cmvn_mode: str = "utterance",
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.preemph = preemph
        self.cmvn_mode = cmvn_mode

        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            f_min=f_min,
            f_max=f_max,
            n_mels=n_mels,
            power=2.0,
            center=False,
        )
        self.register_buffer("cmvn_mean", torch.zeros(1, 1, n_mels))
        self.register_buffer("cmvn_inv_std", torch.ones(1, 1, n_mels))

    def load_cmvn(self, path: str | Path) -> None:
        """Load global CMVN stats from JSON ({mean: [...], std: [...]}) or .pt."""
        p = Path(path)
        if p.suffix == ".json":
            stats = json.loads(p.read_text(encoding="utf-8"))
            mean = torch.tensor(stats["mean"], dtype=torch.float32).view(1, 1, -1)
            std = torch.tensor(stats["std"], dtype=torch.float32).view(1, 1, -1)
        else:
            stats = torch.load(str(p), map_location="cpu", weights_only=False)
            mean = stats["mean"].float().view(1, 1, -1)
            std = stats["std"].float().view(1, 1, -1)
        self.cmvn_mean.copy_(mean)
        self.cmvn_inv_std.copy_(1.0 / std.clamp(min=1e-5))

    def forward(
        self, x: torch.Tensor, x_lens: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convert raw waveforms [B, 1, T] or [B, T] to [B, T_f, n_mels] + feat_lens."""
        if x.dim() == 3:
            wav = x.squeeze(1)
        else:
            wav = x

        device_type = wav.device.type if wav.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type, enabled=False):
            wav = wav.float()
            x_lens = x_lens.long()

            if wav.size(1) < self.n_fft:
                pad_amt = self.n_fft - wav.size(1)
                wav = torch.nn.functional.pad(wav, (0, pad_amt))
                x_lens = torch.clamp(x_lens, min=self.n_fft)

            if self.preemph > 0.0 and wav.size(1) > 1:
                wav_pe = torch.empty_like(wav)
                wav_pe[:, 0] = wav[:, 0]
                wav_pe[:, 1:] = wav[:, 1:] - self.preemph * wav[:, :-1]
            else:
                wav_pe = wav

            mel = self.mel_spec(wav_pe)  # [B, n_mels, T_f]
            feats = torch.log(mel.clamp(min=1e-6)).transpose(1, 2).contiguous()

            max_t = feats.size(1)
            feat_lens = (x_lens - self.n_fft) // self.hop_length + 1
            feat_lens = torch.clamp(feat_lens, min=1, max=max_t)

            valid_mask = (
                torch.arange(max_t, device=feats.device).unsqueeze(0)
                < feat_lens.unsqueeze(1)
            ).unsqueeze(-1)  # [B, T_f, 1]

            if self.cmvn_mode == "utterance":
                counts = feat_lens.view(-1, 1, 1).float().clamp(min=1.0)
                masked_feats = feats * valid_mask
                mean = masked_feats.sum(dim=1, keepdim=True) / counts
                diff_sq = ((feats - mean) * valid_mask) ** 2
                var = diff_sq.sum(dim=1, keepdim=True) / counts
                std = torch.sqrt(var + 1e-5)
                feats = (feats - mean) / std
            elif self.cmvn_mode == "global":
                feats = (feats - self.cmvn_mean) * self.cmvn_inv_std

            feats = feats * valid_mask

        return feats, feat_lens


class SpecAugment(nn.Module):
    """Per-utterance IID SpecAugment with proportional time masking and optional high-freq drop."""

    def __init__(
        self,
        freq_mask_param: int = 27,
        time_mask_param: int = 40,
        num_freq_masks: int = 2,
        num_time_masks: int = 2,
        max_time_mask_ratio: float = 0.08,
        high_freq_drop_prob: float = 0.0,
    ) -> None:
        super().__init__()
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.num_freq_masks = num_freq_masks
        self.num_time_masks = num_time_masks
        self.max_time_mask_ratio = max_time_mask_ratio
        self.high_freq_drop_prob = high_freq_drop_prob

    def forward(
        self, x: torch.Tensor, x_lens: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Apply SpecAugment independently per utterance on x of shape [B, F, T]."""
        if not self.training:
            return x

        B, F_dim, T_dim = x.shape
        out = x.clone()

        for i in range(B):
            valid_t = int(x_lens[i].item()) if x_lens is not None else T_dim
            valid_t = max(1, min(valid_t, T_dim))

            for _ in range(self.num_freq_masks):
                w = int(torch.randint(0, min(self.freq_mask_param, F_dim) + 1, (1,)).item())
                if w > 0 and F_dim > w:
                    f0 = int(torch.randint(0, F_dim - w + 1, (1,)).item())
                    out[i, f0 : f0 + w, :] = 0.0

            max_t_mask = min(
                self.time_mask_param,
                max(1, int(valid_t * self.max_time_mask_ratio)),
            )
            for _ in range(self.num_time_masks):
                if valid_t <= 1:
                    continue
                w = int(torch.randint(0, min(max_t_mask, valid_t) + 1, (1,)).item())
                if w > 0 and valid_t > w:
                    t0 = int(torch.randint(0, valid_t - w + 1, (1,)).item())
                    out[i, :, t0 : t0 + w] = 0.0

            if (
                self.high_freq_drop_prob > 0.0
                and F_dim >= 8
                and float(torch.rand(1).item()) < self.high_freq_drop_prob
            ):
                low_cut = max(1, int(F_dim * 0.55))
                high_cut = max(low_cut + 1, int(F_dim * 0.85))
                f_cut = int(torch.randint(low_cut, min(F_dim, high_cut) + 1, (1,)).item())
                out[i, f_cut:, :] = 0.0

        return out


class FreqSEBlock2d(nn.Module):
    """Frequency-wise Squeeze-and-Excitation gate for channel/bandwidth adaptation."""

    def __init__(self, num_freq: int, reduction: int = 2) -> None:
        super().__init__()
        hidden = max(8, num_freq // reduction)
        self.fc1 = nn.Linear(num_freq, hidden)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(hidden, num_freq)
        nn.init.zeros_(self.fc2.bias)

    def forward(
        self, x: torch.Tensor, valid_t_lens: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # x: [B, C, T, F]
        B, _, T, F_dim = x.shape
        ch_mean = x.mean(dim=1)  # [B, T, F]
        if valid_t_lens is not None:
            t_mask = (
                torch.arange(T, device=x.device).unsqueeze(0)
                < valid_t_lens.unsqueeze(1)
            ).unsqueeze(-1)
            counts = valid_t_lens.view(B, 1).float().clamp(min=1.0)
            pooled = (ch_mean * t_mask).sum(dim=1) / counts
        else:
            pooled = ch_mean.mean(dim=1)

        gate = 2.0 * torch.sigmoid(self.fc2(self.act(self.fc1(pooled))))
        return x * gate.view(B, 1, 1, F_dim)


class FreqSEConv2dFrontend(nn.Module):
    """v3 frequency-adaptive 2D Conv 4x subsampling frontend with band-drop SpecAugment."""

    def __init__(
        self,
        in_dim: int = 80,
        out_dim: int = 384,
        conv_channels: int = 256,
        sample_rate: int = 16000,
        use_specaug: bool = True,
        cmvn_mode: str = "utterance",
        dropout: float = 0.1,
        high_freq_drop_prob: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.use_specaug = use_specaug

        self.fbank = GPUFbankExtractor(
            sample_rate=sample_rate,
            n_mels=in_dim,
            cmvn_mode=cmvn_mode,
        )
        if self.use_specaug:
            self.specaug = SpecAugment(
                freq_mask_param=27,
                time_mask_param=40,
                num_freq_masks=2,
                num_time_masks=2,
                max_time_mask_ratio=0.08,
                high_freq_drop_prob=high_freq_drop_prob,
            )

        f1 = (in_dim + 1) // 2
        f2 = (f1 + 1) // 2
        self.conv1 = nn.Conv2d(1, conv_channels, kernel_size=3, stride=2, padding=1)
        self.act1 = nn.SiLU()
        self.se1 = FreqSEBlock2d(f1)

        self.conv2 = nn.Conv2d(
            conv_channels, conv_channels, kernel_size=3, stride=2, padding=1
        )
        self.act2 = nn.SiLU()
        self.se2 = FreqSEBlock2d(f2)

        self.proj = nn.Linear(conv_channels * f2, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, x_lens: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.dim() == 2 or (x.dim() == 3 and x.size(1) == 1):
            feats, x_lens = self.fbank(x, x_lens)
        else:
            feats = x
            x_lens = x_lens.long()

        if self.use_specaug and self.training:
            feats = self.specaug(feats.transpose(1, 2), x_lens).transpose(1, 2)

        out = self.act1(self.conv1(feats.unsqueeze(1)))
        x_lens = torch.clamp((x_lens + 1) // 2, min=1, max=out.size(2))
        out = self.se1(out, x_lens)

        out = self.act2(self.conv2(out))
        x_lens = torch.clamp((x_lens + 1) // 2, min=1, max=out.size(2))
        out = self.se2(out, x_lens)

        B, C, T_sub, F_sub = out.shape
        out = out.permute(0, 2, 1, 3).contiguous().view(B, T_sub, C * F_sub)
        out = self.dropout(self.norm(self.proj(out)))

        valid_mask = (
            torch.arange(T_sub, device=out.device).unsqueeze(0)
            < x_lens.unsqueeze(1)
        ).unsqueeze(-1)
        out = out * valid_mask
        return out, x_lens


class Conv2dSubsamplingFrontend(nn.Module):
    """Modern 2D Conv 4x subsampling frontend with GPU FBank, CMVN, and SpecAugment."""

    def __init__(
        self,
        in_dim: int = 80,
        out_dim: int = 384,
        conv_channels: int = 256,
        sample_rate: int = 16000,
        use_specaug: bool = True,
        cmvn_mode: str = "utterance",
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.use_specaug = use_specaug

        self.fbank = GPUFbankExtractor(
            sample_rate=sample_rate,
            n_mels=in_dim,
            cmvn_mode=cmvn_mode,
        )
        if self.use_specaug:
            self.specaug = SpecAugment(
                freq_mask_param=27,
                time_mask_param=40,
                num_freq_masks=2,
                num_time_masks=2,
                max_time_mask_ratio=0.08,
            )

        self.conv = nn.Sequential(
            nn.Conv2d(1, conv_channels, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(conv_channels, conv_channels, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
        )

        subsampled_freq = ((in_dim + 1) // 2 + 1) // 2
        self.proj = nn.Linear(conv_channels * subsampled_freq, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, x_lens: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.dim() == 2 or (x.dim() == 3 and x.size(1) == 1):
            feats, x_lens = self.fbank(x, x_lens)
        else:
            feats = x
            x_lens = x_lens.long()

        if self.use_specaug and self.training:
            feats = self.specaug(feats.transpose(1, 2), x_lens).transpose(1, 2)

        # [B, T_f, F] -> [B, 1, T_f, F]
        out = self.conv(feats.unsqueeze(1))
        B, C, T_sub, F_sub = out.shape
        out = out.permute(0, 2, 1, 3).contiguous().view(B, T_sub, C * F_sub)
        out = self.dropout(self.norm(self.proj(out)))

        x_lens = (x_lens + 1) // 2
        x_lens = (x_lens + 1) // 2
        x_lens = torch.clamp(x_lens, min=1, max=T_sub)

        valid_mask = (
            torch.arange(T_sub, device=out.device).unsqueeze(0)
            < x_lens.unsqueeze(1)
        ).unsqueeze(-1)
        out = out * valid_mask
        return out, x_lens


class ResidualBlock(nn.Module):
    """Legacy 1D residual block kept for backward compatibility with existing checkpoints."""

    def __init__(self, in_channels, out_channels, expansion=2):
        super().__init__()
        mid_channels = in_channels * expansion

        self.conv1 = nn.Conv1d(in_channels, mid_channels, kernel_size=3, padding="same", bias=False)
        self.ly1 = nn.LayerNorm(mid_channels)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv1d(mid_channels, out_channels, kernel_size=3, padding="same", bias=False)
        self.ln2 = nn.LayerNorm(out_channels)

        self.shortcut = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )
        self.final_activation = nn.ReLU()

    def forward(self, x):
        residual = self.shortcut(x.permute(0, 2, 1))
        out = x.permute(0, 2, 1)
        out = self.conv1(out)
        out = out.permute(0, 2, 1)
        out = self.ly1(out)
        out = self.relu1(out)

        out = out.permute(0, 2, 1)
        out = self.conv2(out)
        out = out.permute(0, 2, 1)
        out = self.ln2(out)

        out = out + residual.permute(0, 2, 1)
        return self.final_activation(out)


class ResNetFeatureExtractor(nn.Module):
    """Legacy ResNet frontend kept intact for loading existing ckpts/best_model.pt."""

    def __init__(self, in_dim=80, out_dim=256, sample_rate=16000, use_specaug=False):
        super().__init__()
        self.sample_rate = sample_rate
        self.in_dim = in_dim
        self.use_specaug = use_specaug

        if self.use_specaug:
            self.specaug = SpecAugment(
                freq_mask_param=27,
                time_mask_param=40,
                num_freq_masks=2,
                num_time_masks=2,
            )

        dim_1 = 128
        self.conv1 = nn.Conv1d(in_dim, dim_1, kernel_size=5, stride=2, padding=2)
        self.ln1 = nn.LayerNorm(dim_1)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(0.1)

        self.res_blocks = nn.Sequential(
            ResidualBlock(128, 128), ResidualBlock(128, 192), ResidualBlock(192, 256)
        )
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
        self.final_proj = nn.Conv1d(256, out_dim, kernel_size=1)

    def forward(self, x, x_lens):
        if x.dim() == 3 and x.size(1) == 1:
            feats = []
            feat_lens = []
            for i in range(x.size(0)):
                wav = x[i, 0, : x_lens[i]].cpu()
                wav = wav * (1 << 15)
                fbank = torchaudio.compliance.kaldi.fbank(
                    wav.unsqueeze(0),
                    num_mel_bins=self.in_dim,
                    frame_length=25.0,
                    frame_shift=10.0,
                    sample_frequency=self.sample_rate,
                    dither=0.0,
                    energy_floor=0.0,
                )
                if fbank.size(0) == 0:
                    fbank = torch.zeros(1, self.in_dim)
                feats.append(fbank)
                feat_lens.append(fbank.size(0))
            max_feat_len = max(feat_lens)
            feats_padded = torch.zeros(
                len(feats), max_feat_len, self.in_dim, device=x.device
            )
            for i, fbank in enumerate(feats):
                feats_padded[i, : fbank.size(0), :] = fbank.to(x.device)
            x = feats_padded
            x_lens = torch.tensor(feat_lens, device=x.device)

        x_lens = (x_lens + 1) // 2
        x = x.permute(0, 2, 1)

        if self.use_specaug and self.training:
            x = self.specaug(x, x_lens)

        x = self.conv1(x)
        x = x.permute(0, 2, 1)
        x = self.ln1(x)
        x = self.relu1(x)
        x = self.drop1(x)
        x = self.res_blocks(x)

        x = x.permute(0, 2, 1)
        x = self.pool(x)
        x_lens = torch.clamp(x_lens // 2, min=1)

        x = self.final_proj(x)
        return x.permute(0, 2, 1), x_lens
