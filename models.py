"""Conformer-Transformer ASR models with RoPE, SDPA FlashAttention, and InterCTC."""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def pos_sinusoid_embedding(seq_len: int, d_model: int) -> torch.Tensor:
    """Vectorized sinusoidal positional encoding table of shape [seq_len, d_model]."""
    position = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32)
        * (-math.log(10000.0) / float(d_model))
    )
    embeddings = torch.zeros(seq_len, d_model, dtype=torch.float32)
    embeddings[:, 0::2] = torch.sin(position * div_term)
    if d_model % 2 == 0:
        embeddings[:, 1::2] = torch.cos(position * div_term)
    else:
        embeddings[:, 1::2] = torch.cos(position * div_term[:-1])
    return embeddings


class RotaryPositionEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE) with dynamic sequence-length extension."""

    def __init__(self, head_dim: int, base: float = 10000.0, init_len: int = 2048) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE requires even head_dim, got {head_dim}")
        self.head_dim = head_dim
        self.base = base
        inv_freq = 1.0 / (
            base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim))
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cached_len = 0
        self.register_buffer("cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0), persistent=False)
        self._build_cache(init_len, inv_freq.device)

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat([freqs, freqs], dim=-1)  # [T, head_dim]
        self.cos_cached = emb.cos()
        self.sin_cached = emb.sin()
        self._cached_len = seq_len

    def forward(
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self._cached_len or self.cos_cached.device != device:
            new_len = max(seq_len, self._cached_len, 2048)
            self._build_cache(new_len, device)
        return (
            self.cos_cached[:seq_len].to(dtype=dtype),
            self.sin_cached[:seq_len].to(dtype=dtype),
        )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to q, k of shape [B, H, T, D] using cos/sin [T, D]."""
    cos_b = cos.unsqueeze(0).unsqueeze(0)
    sin_b = sin.unsqueeze(0).unsqueeze(0)
    q_rot = (q * cos_b) + (_rotate_half(q) * sin_b)
    k_rot = (k * cos_b) + (_rotate_half(k) * sin_b)
    return q_rot, k_rot


class PoswiseFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int, p: float = 0.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.lin1 = nn.Linear(d_model, d_ff)
        self.lin2 = nn.Linear(d_ff, d_model)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(p=p)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        out = self.dropout(self.act(self.lin1(X)))
        out = self.dropout(self.lin2(out))
        return out


class MultiHeadAttention(nn.Module):
    def __init__(self, d_k: int, d_v: int, d_model: int, num_heads: int, p: float = 0.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_k = d_k
        self.d_v = d_v
        self.num_heads = num_heads
        self.dropout_p = float(p)
        self.dropout = nn.Dropout(p)

        self.wq = nn.Linear(d_model, d_k * num_heads)
        self.wk = nn.Linear(d_model, d_k * num_heads)
        self.wv = nn.Linear(d_model, d_v * num_heads)
        self.W_out = nn.Linear(d_v * num_heads, d_model)

        for layer in (self.wq, self.wk, self.wv, self.W_out):
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        rope: Optional[RotaryPositionEmbedding] = None,
    ) -> torch.Tensor:
        N = Q.size(0)
        q_len, k_len = Q.size(1), K.size(1)
        d_k, d_v = self.d_k, self.d_v
        num_heads = self.num_heads

        Q = self.wq(Q).view(N, q_len, num_heads, d_k).transpose(1, 2)
        K = self.wk(K).view(N, k_len, num_heads, d_k).transpose(1, 2)
        V = self.wv(V).view(N, k_len, num_heads, d_v).transpose(1, 2)

        if rope is not None and q_len == k_len:
            cos, sin = rope(q_len, Q.device, Q.dtype)
            Q, K = apply_rotary_pos_emb(Q, K, cos, sin)

        sdpa_mask = None
        if attn_mask is not None:
            # attn_mask: True = masked out; SDPA bool mask: True = attend
            sdpa_mask = (~attn_mask.bool()).unsqueeze(1)

        output = F.scaled_dot_product_attention(
            Q,
            K,
            V,
            attn_mask=sdpa_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        output = output.transpose(1, 2).contiguous().reshape(N, q_len, d_v * num_heads)
        return self.W_out(output)


class Swish(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)


class ConvolutionModule(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dropout: float = 0.1,
        norm_type: str = "batch_norm",
    ) -> None:
        super().__init__()
        self.norm_type = norm_type
        self.pointwise_conv1 = nn.Conv1d(
            channels, 2 * channels, kernel_size=1, stride=1, padding=0, bias=True
        )
        self.glu = nn.GLU(dim=1)

        padding = (kernel_size - 1) // 2
        self.depthwise_conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            groups=channels,
            bias=True,
        )

        if norm_type == "layer_norm":
            self.norm = nn.LayerNorm(channels)
        else:
            self.batch_norm = nn.BatchNorm1d(channels)

        self.activation = Swish()
        self.pointwise_conv2 = nn.Conv1d(
            channels, channels, kernel_size=1, stride=1, padding=0, bias=True
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, pad_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # x: (B, T, C), pad_mask: (B, T) True where padded
        if pad_mask is not None:
            x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)

        x = x.transpose(1, 2)  # (B, C, T)
        x = self.pointwise_conv1(x)
        x = self.glu(x)

        if pad_mask is not None:
            x = x.masked_fill(pad_mask.unsqueeze(1), 0.0)

        x = self.depthwise_conv(x)
        if self.norm_type == "layer_norm":
            x = self.norm(x.transpose(1, 2)).transpose(1, 2)
        else:
            x = self.batch_norm(x)

        x = self.activation(x)
        x = self.pointwise_conv2(x)
        x = self.dropout(x)
        x = x.transpose(1, 2)  # (B, T, C)

        if pad_mask is not None:
            x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        return x


class EncoderLayer(nn.Module):
    def __init__(
        self,
        dim: int,
        n: int,
        dff: int,
        dropout_posffn: float,
        dropout_attn: float,
        cnn_module_kernel: int = 31,
        use_final_norm: bool = False,
        conv_norm: str = "batch_norm",
    ) -> None:
        assert dim % n == 0
        hdim = dim // n
        super().__init__()

        self.ffn1_norm = nn.LayerNorm(dim)
        self.ffn1 = PoswiseFFN(dim, dff, p=dropout_posffn)
        self.ffn1_scale = 0.5

        self.self_attn_norm = nn.LayerNorm(dim)
        self.multi_head_attn = MultiHeadAttention(hdim, hdim, dim, n, dropout_attn)

        self.conv_norm = nn.LayerNorm(dim)
        self.conv_module = ConvolutionModule(
            dim, cnn_module_kernel, dropout=dropout_posffn, norm_type=conv_norm
        )

        self.ffn2_norm = nn.LayerNorm(dim)
        self.ffn2 = PoswiseFFN(dim, dff, p=dropout_posffn)
        self.ffn2_scale = 0.5

        self.final_norm = nn.LayerNorm(dim) if use_final_norm else None

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        pad_mask: Optional[torch.Tensor] = None,
        rope: Optional[RotaryPositionEmbedding] = None,
    ) -> torch.Tensor:
        residual = x
        x = self.ffn1_norm(x)
        x = residual + self.ffn1_scale * self.ffn1(x)

        residual = x
        x = self.self_attn_norm(x)
        x = residual + self.multi_head_attn(x, x, x, attn_mask, rope=rope)

        residual = x
        x = self.conv_norm(x)
        x = residual + self.conv_module(x, pad_mask=pad_mask)

        residual = x
        x = self.ffn2_norm(x)
        x = residual + self.ffn2_scale * self.ffn2(x)

        if self.final_norm is not None:
            x = self.final_norm(x)
        return x


class Encoder(nn.Module):
    def __init__(
        self,
        dropout_emb: float,
        dropout_posffn: float,
        dropout_attn: float,
        num_layers: int,
        enc_dim: int,
        num_heads: int,
        dff: int,
        tgt_len: int = 3000,
        cnn_module_kernel: int = 15,
        pos_enc_type: str = "sinusoid",
        use_final_norm: bool = False,
        conv_norm: str = "batch_norm",
        inter_ctc_layers: Sequence[int] = (),
    ) -> None:
        super().__init__()
        self.tgt_len = tgt_len
        self.enc_dim = enc_dim
        self.pos_enc_type = pos_enc_type
        self.inter_ctc_layers = set(inter_ctc_layers)

        if pos_enc_type == "rope":
            self.pos_emb = None
            self.rope = RotaryPositionEmbedding(enc_dim // num_heads)
        elif pos_enc_type == "sinusoid":
            self.rope = None
            self.pos_emb = nn.Embedding.from_pretrained(
                pos_sinusoid_embedding(tgt_len, enc_dim), freeze=True
            )
        else:
            raise ValueError(f"Unsupported pos_enc_type: {pos_enc_type}")

        self.emb_dropout = nn.Dropout(dropout_emb)
        self.layers = nn.ModuleList(
            [
                EncoderLayer(
                    enc_dim,
                    num_heads,
                    dff,
                    dropout_posffn,
                    dropout_attn,
                    cnn_module_kernel,
                    use_final_norm=use_final_norm,
                    conv_norm=conv_norm,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(enc_dim)

    def forward(
        self,
        X: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        pad_mask: Optional[torch.Tensor] = None,
        return_inter: bool = False,
    ):
        batch_size, seq_len, d_model = X.shape
        if self.pos_emb is not None:
            if seq_len <= self.pos_emb.num_embeddings:
                pos = self.pos_emb(torch.arange(seq_len, device=X.device))
            else:
                pos = pos_sinusoid_embedding(seq_len, d_model).to(X.device)
            out = X + pos.to(X.dtype)
        else:
            out = X

        out = self.emb_dropout(out)
        inter_outputs: List[torch.Tensor] = []

        for idx, layer in enumerate(self.layers, start=1):
            out = layer(out, mask, pad_mask=pad_mask, rope=self.rope)
            if return_inter and idx in self.inter_ctc_layers:
                inter_outputs.append(self.norm(out))

        out = self.norm(out)
        if return_inter:
            return out, inter_outputs
        return out


class DecoderLayer(nn.Module):
    def __init__(
        self,
        dim: int,
        n: int,
        dff: int,
        dropout_posffn: float,
        dropout_attn: float,
    ) -> None:
        super().__init__()
        assert dim % n == 0
        hdim = dim // n

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)

        self.poswise_ffn = PoswiseFFN(dim, dff, p=dropout_posffn)
        self.dec_attn = MultiHeadAttention(hdim, hdim, dim, n, dropout_attn)
        self.enc_dec_attn = MultiHeadAttention(hdim, hdim, dim, n, dropout_attn)

    def forward(
        self,
        dec_in: torch.Tensor,
        enc_out: torch.Tensor,
        dec_mask: Optional[torch.Tensor],
        dec_enc_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        x = self.norm1(dec_in)
        dec_out = dec_in + self.dec_attn(x, x, x, dec_mask)

        x = self.norm2(dec_out)
        dec_out = dec_out + self.enc_dec_attn(x, enc_out, enc_out, dec_enc_mask)

        x = self.norm3(dec_out)
        dec_out = dec_out + self.poswise_ffn(x)
        return dec_out


class Decoder(nn.Module):
    def __init__(
        self,
        dropout_emb: float,
        dropout_posffn: float,
        dropout_attn: float,
        num_layers: int,
        dec_dim: int,
        num_heads: int,
        dff: int,
        tgt_len: int,
        tgt_vocab_size: int,
        scale_emb: bool = False,
    ) -> None:
        super().__init__()
        self.dec_dim = dec_dim
        self.scale_emb = scale_emb
        self.tgt_emb = nn.Embedding(tgt_vocab_size, dec_dim)
        self.dropout_emb = nn.Dropout(p=dropout_emb)
        self.pos_emb = nn.Embedding.from_pretrained(
            pos_sinusoid_embedding(tgt_len, dec_dim), freeze=True
        )
        self.layers = nn.ModuleList(
            [
                DecoderLayer(dec_dim, num_heads, dff, dropout_posffn, dropout_attn)
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(dec_dim)

    def forward(
        self,
        labels: torch.Tensor,
        enc_out: torch.Tensor,
        dec_mask: Optional[torch.Tensor],
        dec_enc_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        seq_len = labels.size(1)
        tgt_emb = self.tgt_emb(labels)
        if self.scale_emb:
            tgt_emb = tgt_emb * math.sqrt(self.dec_dim)

        if seq_len <= self.pos_emb.num_embeddings:
            pos_emb = self.pos_emb(torch.arange(seq_len, device=labels.device))
        else:
            pos_emb = pos_sinusoid_embedding(seq_len, self.dec_dim).to(labels.device)

        dec_out = self.dropout_emb(tgt_emb + pos_emb.to(tgt_emb.dtype))
        for layer in self.layers:
            dec_out = layer(dec_out, enc_out, dec_mask, dec_enc_mask)
        return self.norm(dec_out)


class BiasNorm(nn.Module):
    """Zipformer-style energy-preserving normalization computed in float32."""

    def __init__(self, num_channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.log_scale = nn.Parameter(torch.zeros(()))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        centered = x_f - self.bias
        rms_inv = (torch.mean(centered * centered, dim=-1, keepdim=True) + self.eps).rsqrt()
        scale = rms_inv * torch.exp(self.log_scale.float().clamp(-5.0, 5.0))
        return (x_f * scale).to(x.dtype)


class EBranchformerBlock(nn.Module):
    """Parallel Global (RoPE MHSA) + Local (cgMLP Masked Conv) Branchformer block."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        dff: int,
        dropout_posffn: float = 0.1,
        dropout_attn: float = 0.1,
        cnn_module_kernel: int = 15,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0
        hdim = dim // num_heads
        padding = (cnn_module_kernel - 1) // 2

        # Macaron FFN 1
        self.ffn1_norm = nn.LayerNorm(dim)
        self.ffn1 = PoswiseFFN(dim, dff, p=dropout_posffn)

        # Global branch: RoPE MHSA
        self.attn_norm = nn.LayerNorm(dim)
        self.attn = MultiHeadAttention(hdim, hdim, dim, num_heads, dropout_attn)

        # Local branch: cgMLP + Masked Depthwise Conv
        self.cg_norm = nn.LayerNorm(dim)
        self.cg_in_proj = nn.Linear(dim, 2 * dim)
        self.cg_glu = nn.GLU(dim=-1)
        self.cg_dw_conv = nn.Conv1d(
            dim,
            dim,
            kernel_size=cnn_module_kernel,
            padding=padding,
            groups=dim,
        )
        self.cg_conv_norm = nn.LayerNorm(dim)
        self.cg_act = nn.SiLU()
        self.cg_out_proj = nn.Linear(dim, dim)
        self.cg_drop = nn.Dropout(dropout_posffn)

        # Depthwise merge module
        self.merge_dw_conv = nn.Conv1d(
            2 * dim,
            2 * dim,
            kernel_size=cnn_module_kernel,
            padding=padding,
            groups=2 * dim,
        )
        self.merge_proj = nn.Linear(2 * dim, dim)
        self.merge_drop = nn.Dropout(dropout_posffn)

        # Macaron FFN 2 (Pre-Norm residual highway)
        self.ffn2_norm = nn.LayerNorm(dim)
        self.ffn2 = PoswiseFFN(dim, dff, p=dropout_posffn)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        pad_mask: Optional[torch.Tensor] = None,
        rope: Optional[RotaryPositionEmbedding] = None,
    ) -> torch.Tensor:
        # FFN 1
        x = x + 0.5 * self.ffn1(self.ffn1_norm(x))
        if pad_mask is not None:
            x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)

        # Parallel global + local branches
        x_attn = self.attn_norm(x)
        if pad_mask is not None:
            x_attn = x_attn.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        global_out = self.attn(x_attn, x_attn, x_attn, attn_mask, rope=rope)

        x_loc = self.cg_glu(self.cg_in_proj(self.cg_norm(x)))
        if pad_mask is not None:
            x_loc = x_loc.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        x_loc = self.cg_dw_conv(x_loc.transpose(1, 2)).transpose(1, 2)
        x_loc = self.cg_act(self.cg_conv_norm(x_loc))
        local_out = self.cg_drop(self.cg_out_proj(x_loc))

        # Merge
        merged = torch.cat([global_out, local_out], dim=-1)
        if pad_mask is not None:
            merged = merged.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        merged = self.merge_dw_conv(merged.transpose(1, 2)).transpose(1, 2)
        x = x + self.merge_drop(self.merge_proj(merged))
        if pad_mask is not None:
            x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)

        # FFN 2 (Pre-Norm residual highway)
        x = x + 0.5 * self.ffn2(self.ffn2_norm(x))
        if pad_mask is not None:
            x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        return x


class TemporalDownsample2x(nn.Module):
    """2x temporal downsampling via masked stride-2 Conv1d."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, kernel_size=3, stride=2, padding=1)
        self.norm = nn.LayerNorm(dim)

    def forward(
        self, x: torch.Tensor, pad_mask: torch.Tensor, lens: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        out = self.norm(self.conv(x.transpose(1, 2)).transpose(1, 2))
        max_t = out.size(1)
        new_lens = torch.clamp((lens + 1) // 2, min=1, max=max_t)
        new_pad = torch.arange(max_t, device=out.device).unsqueeze(0) >= new_lens.unsqueeze(1)
        out = out.masked_fill(new_pad.unsqueeze(-1), 0.0)
        return out, new_pad, new_lens


class TemporalUpsample2x(nn.Module):
    """2x temporal upsampling with gated U-Net skip connection."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        self.gate = nn.Parameter(torch.zeros(()))
        self.norm = nn.LayerNorm(dim)

    def forward(
        self, x_low: torch.Tensor, skip: torch.Tensor, skip_pad: torch.Tensor
    ) -> torch.Tensor:
        target_t = skip.size(1)
        x_up = x_low.repeat_interleave(2, dim=1)[:, :target_t, :]
        x_up = self.proj(x_up)
        out = skip + torch.sigmoid(self.gate) * self.norm(x_up)
        return out.masked_fill(skip_pad.unsqueeze(-1), 0.0)


class UNetBranchformerEncoder(nn.Module):
    """v3 U-Net multi-scale E-Branchformer Encoder with Self-Conditioned InterCTC."""

    def __init__(
        self,
        enc_dim: int = 384,
        num_heads: int = 6,
        dff: int = 1536,
        vocab_size: int = 5000,
        stage_layers: Sequence[int] = (3, 3, 4, 2, 2),
        cnn_module_kernel: int = 15,
        dropout_emb: float = 0.15,
        dropout_posffn: float = 0.15,
        dropout_attn: float = 0.15,
    ) -> None:
        super().__init__()
        if len(stage_layers) != 5:
            raise ValueError(f"Expected 5 U-Net stage counts, got {stage_layers}")
        self.enc_dim = enc_dim
        self.stage_layers = tuple(int(n) for n in stage_layers)
        self.emb_dropout = nn.Dropout(dropout_emb)
        self.rope = RotaryPositionEmbedding(enc_dim // num_heads)

        def _make_stage(n_layers: int) -> nn.ModuleList:
            return nn.ModuleList(
                [
                    EBranchformerBlock(
                        enc_dim,
                        num_heads,
                        dff,
                        dropout_posffn=dropout_posffn,
                        dropout_attn=dropout_attn,
                        cnn_module_kernel=cnn_module_kernel,
                    )
                    for _ in range(n_layers)
                ]
            )

        self.stage1 = _make_stage(self.stage_layers[0])  # 25 Hz
        self.down1 = TemporalDownsample2x(enc_dim)
        self.stage2 = _make_stage(self.stage_layers[1])  # 12.5 Hz
        self.down2 = TemporalDownsample2x(enc_dim)
        self.stage3 = _make_stage(self.stage_layers[2])  # 6.25 Hz
        self.up2 = TemporalUpsample2x(enc_dim)
        self.stage4 = _make_stage(self.stage_layers[3])  # 12.5 Hz
        self.up1 = TemporalUpsample2x(enc_dim)
        self.stage5 = _make_stage(self.stage_layers[4])  # 25 Hz

        self.norm = nn.LayerNorm(enc_dim)
        self.inter_norm1 = nn.LayerNorm(enc_dim)
        self.inter_norm2 = nn.LayerNorm(enc_dim)
        if vocab_size > 0:
            self.self_cond_proj: Optional[nn.Linear] = nn.Linear(vocab_size, enc_dim)
            nn.init.normal_(self.self_cond_proj.weight, std=0.01)
            nn.init.zeros_(self.self_cond_proj.bias)
        else:
            self.self_cond_proj = None

    @staticmethod
    def _attn_mask_from_pad(pad_mask: torch.Tensor) -> torch.Tensor:
        B, T = pad_mask.shape
        return pad_mask.unsqueeze(1).expand(B, T, T)

    def _apply_self_cond(
        self,
        h: torch.Tensor,
        pad_mask: torch.Tensor,
        ctc_linear: Optional[nn.Module],
        inter_norm: nn.Module,
        inter_logits: List[torch.Tensor],
        return_inter: bool,
    ) -> torch.Tensor:
        if ctc_linear is None or self.self_cond_proj is None:
            return h
        logits = ctc_linear(inter_norm(h))
        if return_inter:
            inter_logits.append(logits)
        probs = F.softmax(logits.float(), dim=-1).to(h.dtype)
        h = h + self.self_cond_proj(probs)
        return h.masked_fill(pad_mask.unsqueeze(-1), 0.0)

    def forward(
        self,
        X: torch.Tensor,
        X_lens: torch.Tensor,
        ctc_linear: Optional[nn.Module] = None,
        return_inter: bool = False,
    ):
        B, T1, _ = X.shape
        lens1 = X_lens.long().clamp(min=1, max=T1)
        pad1 = torch.arange(T1, device=X.device).unsqueeze(0) >= lens1.unsqueeze(1)
        mask1 = self._attn_mask_from_pad(pad1)

        h1 = self.emb_dropout(X).masked_fill(pad1.unsqueeze(-1), 0.0)
        inter_logits: List[torch.Tensor] = []

        for blk in self.stage1:
            h1 = blk(h1, mask1, pad_mask=pad1, rope=self.rope)
        h1 = self._apply_self_cond(
            h1, pad1, ctc_linear, self.inter_norm1, inter_logits, return_inter
        )

        h2, pad2, lens2 = self.down1(h1, pad1, lens1)
        mask2 = self._attn_mask_from_pad(pad2)
        for blk in self.stage2:
            h2 = blk(h2, mask2, pad_mask=pad2, rope=self.rope)

        h3, pad3, _ = self.down2(h2, pad2, lens2)
        mask3 = self._attn_mask_from_pad(pad3)
        for blk in self.stage3:
            h3 = blk(h3, mask3, pad_mask=pad3, rope=self.rope)

        h4 = self.up2(h3, h2, pad2)
        for blk in self.stage4:
            h4 = blk(h4, mask2, pad_mask=pad2, rope=self.rope)

        h5 = self.up1(h4, h1, pad1)
        h5 = self._apply_self_cond(
            h5, pad1, ctc_linear, self.inter_norm2, inter_logits, return_inter
        )
        for blk in self.stage5:
            h5 = blk(h5, mask1, pad_mask=pad1, rope=self.rope)

        out = self.norm(h5).masked_fill(pad1.unsqueeze(-1), 0.0)
        if return_inter:
            return out, inter_logits
        return out


class Transformer(nn.Module):
    def __init__(
        self,
        frontend: nn.Module,
        encoder: nn.Module,
        decoder: nn.Module,
        dec_out_dim: int,
        vocab: int,
        r2l_decoder: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.frontend = frontend
        self.encoder = encoder
        self.decoder = decoder
        self.linear = nn.Linear(dec_out_dim, vocab)
        self.ctc_linear = nn.Linear(dec_out_dim, vocab)
        self.r2l_decoder = r2l_decoder
        if r2l_decoder is not None:
            self.r2l_linear = nn.Linear(dec_out_dim, vocab)

    @staticmethod
    def get_len_mask(
        b: int, max_len: int, feat_lens: torch.Tensor, device: torch.device
    ) -> torch.Tensor:
        k_pad = torch.arange(max_len, device=device).unsqueeze(0) >= feat_lens.unsqueeze(1)
        return k_pad.unsqueeze(1).expand(b, max_len, max_len)

    @staticmethod
    def get_subsequent_mask(
        b: int, max_len: int, device: torch.device
    ) -> torch.Tensor:
        mask = torch.triu(torch.ones((max_len, max_len), device=device, dtype=torch.bool), diagonal=1)
        return mask.unsqueeze(0).expand(b, max_len, max_len)

    @staticmethod
    def get_enc_dec_mask(
        b: int,
        max_feat_len: int,
        feat_lens: torch.Tensor,
        max_label_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        k_pad = torch.arange(max_feat_len, device=device).unsqueeze(0) >= feat_lens.unsqueeze(1)
        return k_pad.unsqueeze(1).expand(b, max_label_len, max_feat_len)

    def get_encoder_output(
        self, X: torch.Tensor, X_lens: torch.Tensor, return_inter: bool = False
    ):
        out, X_lens = self.frontend(X, X_lens)
        if isinstance(self.encoder, UNetBranchformerEncoder):
            if return_inter:
                enc_out, inter_logits = self.encoder(
                    out, X_lens, ctc_linear=self.ctc_linear, return_inter=True
                )
                return enc_out, X_lens, inter_logits
            enc_out = self.encoder(
                out, X_lens, ctc_linear=self.ctc_linear, return_inter=False
            )
            return enc_out, X_lens

        max_t = out.size(1)
        pad_mask = torch.arange(max_t, device=out.device).unsqueeze(0) >= X_lens.unsqueeze(1)
        enc_mask = self.get_len_mask(X.size(0), max_t, X_lens, out.device)

        if return_inter:
            enc_out, inter_outs = self.encoder(
                out, enc_mask, pad_mask=pad_mask, return_inter=True
            )
            inter_logits = [self.ctc_linear(h) for h in inter_outs]
            return enc_out, X_lens, inter_logits

        enc_out = self.encoder(out, enc_mask, pad_mask=pad_mask, return_inter=False)
        return enc_out, X_lens

    def get_logits(
        self,
        enc_out: torch.Tensor,
        labels: torch.Tensor,
        dec_mask: Optional[torch.Tensor],
        dec_enc_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        dec_out = self.decoder(labels, enc_out, dec_mask, dec_enc_mask)
        return self.linear(dec_out)

    def get_r2l_logits(
        self,
        enc_out: torch.Tensor,
        enc_lens: torch.Tensor,
        r2l_labels: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        if self.r2l_decoder is None:
            return None
        b = r2l_labels.size(0)
        max_label_len = r2l_labels.size(1)
        max_feat_len = enc_out.size(1)
        dec_mask = self.get_subsequent_mask(b, max_label_len, r2l_labels.device)
        dec_enc_mask = self.get_enc_dec_mask(
            b, max_feat_len, enc_lens, max_label_len, r2l_labels.device
        )
        r2l_out = self.r2l_decoder(r2l_labels, enc_out, dec_mask, dec_enc_mask)
        return self.r2l_linear(r2l_out)

    def forward_dict(
        self,
        X: torch.Tensor,
        X_lens: torch.Tensor,
        l2r_labels: torch.Tensor,
        r2l_labels: Optional[torch.Tensor] = None,
        return_inter_ctc: bool = False,
    ) -> dict:
        b = X.size(0)
        device = X.device
        X_lens = X_lens.long()
        l2r_labels = l2r_labels.long()

        if return_inter_ctc:
            enc_out, X_lens, inter_ctc_logits = self.get_encoder_output(
                X, X_lens, return_inter=True
            )
        else:
            enc_out, X_lens = self.get_encoder_output(X, X_lens, return_inter=False)
            inter_ctc_logits = []

        ctc_logits = self.ctc_linear(enc_out)

        max_label_len = l2r_labels.size(1)
        max_feat_len = enc_out.size(1)
        dec_mask = self.get_subsequent_mask(b, max_label_len, device)
        dec_enc_mask = self.get_enc_dec_mask(
            b, max_feat_len, X_lens, max_label_len, device
        )
        att_logits = self.get_logits(enc_out, l2r_labels, dec_mask, dec_enc_mask)

        r2l_logits = None
        if r2l_labels is not None and self.r2l_decoder is not None:
            r2l_logits = self.get_r2l_logits(enc_out, X_lens, r2l_labels.long())

        return {
            "att_logits": att_logits,
            "r2l_logits": r2l_logits,
            "ctc_logits": ctc_logits,
            "inter_ctc_logits": inter_ctc_logits,
            "enc_lens": X_lens,
        }

    def forward(
        self,
        X: torch.Tensor,
        X_lens: torch.Tensor,
        labels: torch.Tensor,
        return_inter_ctc: bool = False,
        r2l_labels: Optional[torch.Tensor] = None,
        return_dict: bool = False,
    ):
        res = self.forward_dict(
            X,
            X_lens,
            labels,
            r2l_labels=r2l_labels,
            return_inter_ctc=return_inter_ctc,
        )
        if return_dict:
            return res
        if return_inter_ctc:
            return (
                res["att_logits"],
                res["ctc_logits"],
                res["enc_lens"],
                res["inter_ctc_logits"],
            )
        return res["att_logits"], res["ctc_logits"], res["enc_lens"]
