import torch
import torch.nn as nn
from tqdm import tqdm
import math
import numpy as np


# 位置编码
def pos_sinusoid_embedding(seq_len, d_model):
    embeddings = torch.zeros((seq_len, d_model))
    for i in range(d_model):
        f = torch.sin if i % 2 == 0 else torch.cos
        embeddings[:, i] = f(
            torch.arange(0, seq_len) / np.power(1e4, 2 * (i // 2) / d_model)
        )
    return embeddings.float()


# 前馈层
class PoswiseFFN(nn.Module):
    def __init__(self, d_model, d_ff, p=0.0):
        super(PoswiseFFN, self).__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.lin1 = nn.Linear(d_model, d_ff)
        self.lin2 = nn.Linear(d_ff, d_model)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=p)

    def forward(self, X):
        out = self.lin1(X)
        out = self.relu(out)
        out = self.lin2(out)
        out = self.dropout(out)
        return out


# 多头注意力机制
class MultiHeadAttention(nn.Module):
    def __init__(self, d_k, d_v, d_model, num_heads, p=0.0):
        super(MultiHeadAttention, self).__init__()
        self.d_model = d_model
        self.d_k = d_k
        self.d_v = d_v
        self.num_heads = num_heads
        self.dropout = nn.Dropout(p)

        # 定义QKV矩阵
        self.wq = nn.Linear(d_model, d_k * num_heads)
        self.wk = nn.Linear(d_model, d_k * num_heads)
        self.wv = nn.Linear(d_model, d_v * num_heads)
        self.W_out = nn.Linear(d_v * num_heads, d_model)

        # 归一化
        # References: <<Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification>>
        nn.init.normal_(self.wq.weight, mean=0, std=np.sqrt(2.0 / (d_model + d_k)))
        nn.init.normal_(self.wk.weight, mean=0, std=np.sqrt(2.0 / (d_model + d_k)))
        nn.init.normal_(self.wv.weight, mean=0, std=np.sqrt(2.0 / (d_model + d_v)))
        nn.init.normal_(self.W_out.weight, mean=0, std=np.sqrt(2.0 / (d_model + d_v)))

    def forward(self, Q, K, V, attn_mask, **kwargs):
        N = Q.size(0)
        q_len, k_len = Q.size(1), K.size(1)
        d_k, d_v = self.d_k, self.d_v
        num_heads = self.num_heads

        # 按注意力头分割
        Q = self.wq(Q).view(N, -1, num_heads, d_k).transpose(1,
                                                             2)  # (B, T, dim) -> (B, num_heads, T, d_k) //dim=d_k*num_heads
        K = self.wk(K).view(N, -1, num_heads, d_k).transpose(1, 2)
        V = self.wv(V).view(N, -1, num_heads, d_v).transpose(1, 2)

        # 若启用mask
        if attn_mask is not None:
            assert attn_mask.size() == (N, q_len, k_len)
            attn_mask = attn_mask.unsqueeze(1).repeat(1, num_heads, 1, 1)  # broadcast
            attn_mask = attn_mask.bool()

        # 计算注意力矩阵(相关矩阵)
        # (B, num_heads, T, d_k) -> (B, num_heads, T, T)
        scores = torch.matmul(Q, K.transpose(-1, -2)) / np.sqrt(d_k)
        if attn_mask is not None:
            # -1e4: for mixed precision training
            scores.masked_fill_(attn_mask, -1e4)

        attns = torch.softmax(scores, dim=-1)  # attention weights
        attns = self.dropout(attns)  # (B, num_heads, T, T)

        # calculate output
        output = torch.matmul(attns, V)  # (B, num_heads, T, d_k)

        # multi_head merge
        output = output.transpose(1, 2).contiguous().reshape(N, -1, d_v * num_heads)  # (B, T, dim)
        output = self.W_out(output)

        return output


# 单层Encoder
class EncoderLayer(nn.Module):
    def __init__(self, dim, n, dff, dropout_posffn, dropout_attn):
        """
        Args:
            dim: 输入维度
            n: 注意力头数
            dff: 前馈层维度
            dropout_posffn: 前馈层dropout
            dropout_attn: 注意力层dropout
        """
        assert dim % n == 0
        hdim = dim // n  # 每个注意力头的维度
        super(EncoderLayer, self).__init__()

        # LayerNorm
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        # 多头注意力层
        self.multi_head_attn = MultiHeadAttention(hdim, hdim, dim, n, dropout_attn)

        # 前馈网络(全连接层)
        self.poswise_ffn = PoswiseFFN(dim, dff, p=dropout_posffn)

    def forward(self, enc_in, attn_mask):
        x = self.norm1(enc_in)  # 预归一化
        out = enc_in + self.multi_head_attn(x, x, x, attn_mask)
        x = self.norm2(out)
        out = out + self.poswise_ffn(x)

        return out


# Encoder整体
class Encoder(nn.Module):
    def __init__(
            self,
            dropout_emb,
            dropout_posffn,
            dropout_attn,
            num_layers,
            enc_dim,
            num_heads,
            dff,
            tgt_len,
    ):
        """
        Args:
            dropout_emb: embedding层dropout
            dropout_posffn: 位置编码dropout
            dropout_attn: 注意力层dropout
            num_layers: 网络深度
            enc_dim: 输入维度
            num_heads: 注意力头数
            dff: 前馈层维度
            tgt_len: 输出序列最大长度
        """
        super(Encoder, self).__init__()
        self.tgt_len = tgt_len
        self.pos_emb = nn.Embedding.from_pretrained(
            pos_sinusoid_embedding(tgt_len, enc_dim), freeze=True
        )
        self.emb_dropout = nn.Dropout(dropout_emb)
        # 循环定义layer
        self.layers = nn.ModuleList(
            [
                EncoderLayer(enc_dim, num_heads, dff, dropout_posffn, dropout_attn)
                for _ in range(num_layers)
            ]
        )

    def forward(self, X, mask=None):
        # add position embedding
        batch_size, seq_len, d_model = X.shape
        out = X + self.pos_emb(
            torch.arange(seq_len, device=X.device)
        )  # (batch_size, seq_len, d_model)

        out = self.emb_dropout(out)
        # encoder layers
        for layer in self.layers:
            out = layer(out, mask)

        return out


# Decoder层
class DecoderLayer(nn.Module):
    def __init__(self, dim, n, dff, dropout_posffn, dropout_attn):
        """
        Args:
            dim: 输入维度
            n: 注意力头数
            dff: 前馈层维度
            dropout_posffn: 前馈层dropout
            dropout_attn: 注意力层dropout
        """
        super(DecoderLayer, self).__init__()
        assert dim % n == 0
        hdim = dim // n

        # LayerNorms
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)

        # 前馈层
        self.poswise_ffn = PoswiseFFN(dim, dff, p=dropout_posffn)

        # 自注意力+交叉注意力
        self.dec_attn = MultiHeadAttention(hdim, hdim, dim, n, dropout_attn)
        self.enc_dec_attn = MultiHeadAttention(hdim, hdim, dim, n, dropout_attn)

    def forward(self, dec_in, enc_out, dec_mask, dec_enc_mask):
        x = self.norm1(dec_in)  # 预归一化
        dec_out = dec_in + self.dec_attn(x, x, x, dec_mask)  # 自注意力

        # 交叉注意力
        x = self.norm2(dec_out)
        dec_out = dec_out + self.enc_dec_attn(x, enc_out, enc_out, dec_enc_mask)

        # 前馈层
        x = self.norm3(dec_out)
        dec_out = dec_out + self.poswise_ffn(x)

        return dec_out


# Decoder整体
class Decoder(nn.Module):
    def __init__(
            self, dropout_emb, dropout_posffn, dropout_attn,
            num_layers, dec_dim, num_heads, dff, tgt_len, tgt_vocab_size,
    ):
        """
        Args:
            dropout_emb: 位置编码dropout
            dropout_posffn: 前馈层dropout
            dropout_attn: 注意力层dropout
            num_layers: 网络深度
            dec_dim: embedding维度
            num_heads: 注意力头数
            dff: 前馈层维度
            tgt_len: 序列最大长度
            tgt_vocab_size: 词库总长度
        """
        super(Decoder, self).__init__()

        # output embedding
        self.tgt_emb = nn.Embedding(tgt_vocab_size, dec_dim)
        self.dropout_emb = nn.Dropout(p=dropout_emb)  # embedding dropout

        # 位置编码
        self.pos_emb = nn.Embedding.from_pretrained(pos_sinusoid_embedding(tgt_len, dec_dim), freeze=True)

        # decoder
        self.layers = nn.ModuleList(
            [
                DecoderLayer(dec_dim, num_heads, dff, dropout_posffn, dropout_attn) for _ in
                range(num_layers)
            ]
        )

    def forward(self, labels, enc_out, dec_mask, dec_enc_mask):
        # embedding+位置编码
        tgt_emb = self.tgt_emb(labels)  # (B, L) -> (B, L, dec_dim)
        pos_emb = self.pos_emb(torch.arange(labels.size(1), device=labels.device))  # (B, L) -> (B, L, dec_dim)
        dec_out = self.dropout_emb(tgt_emb + pos_emb)

        # decoder层
        for layer in self.layers:
            dec_out = layer(dec_out, enc_out, dec_mask, dec_enc_mask)

        return dec_out


# Transformer整体
class Transformer(nn.Module):
    def __init__(
            self, frontend: nn.Module, encoder: nn.Module, decoder: nn.Module,
            dec_out_dim: int, vocab: int,
    ) -> None:
        super().__init__()
        self.frontend = frontend  # 特征提取
        self.encoder = encoder
        self.decoder = decoder
        self.linear = nn.Linear(dec_out_dim, vocab)

    @staticmethod
    # Encoder掩码
    def get_len_mask(
            b: int, max_len: int, feat_lens: torch.Tensor, device: torch.device
    ) -> torch.Tensor:
        """
        Args:
            b: batch-size.
            max_len: 序列最大长度
            feat_lens: 特征维度
            device: cuda or cpu.
        """
        attn_mask = torch.ones((b, max_len, max_len), device=device)
        for i in range(b):
            attn_mask[i, :, :feat_lens[i]] = 0
        return attn_mask.bool()

    @staticmethod
    # 自注意力掩码(因果掩码)
    def get_subsequent_mask(b: int, max_len: int, device: torch.device) -> torch.Tensor:
        mask = torch.triu(torch.ones((b, max_len, max_len), device=device), diagonal=1)
        return mask.bool()

    @staticmethod
    # 交叉注意力填充掩码
    def get_enc_dec_mask(
            b: int, max_feat_len: int, feat_lens: torch.Tensor, max_label_len: int, device: torch.device
    ) -> torch.Tensor:
        attn_mask = torch.zeros((b, max_label_len, max_feat_len), device=device)  # (b, seq_q, seq_k)
        for i in range(b):
            attn_mask[i, :, feat_lens[i]:] = 1
        return attn_mask.bool()

    # 输入->encoder输出
    def get_encoder_output(self, X: torch.Tensor, X_lens: torch.Tensor):
        # 特征提取层
        out, X_lens = self.frontend(X, X_lens)
        # encoder
        enc_mask = self.get_len_mask(X.size(0), out.size(1), X_lens, X.device)
        enc_out = self.encoder(out, enc_mask)
        return enc_out, X_lens

    # decoder->全连接输出
    def get_logits(self, enc_out, labels, dec_mask, dec_enc_mask):
        # decoder
        dec_out = self.decoder(labels, enc_out, dec_mask, dec_enc_mask)
        # linear
        logits = self.linear(dec_out)
        return logits

    def forward(self, X: torch.Tensor, X_lens: torch.Tensor, labels: torch.Tensor):
        b = X.size(0)
        device = X.device
        X_lens, labels = X_lens.long(), labels.long()

        # 特征提取 & encoder
        enc_out, X_lens = self.get_encoder_output(X, X_lens)

        # decoder
        max_label_len = labels.size(1)
        max_feat_len = enc_out.size(1)
        dec_mask = self.get_subsequent_mask(b, max_label_len, device)
        dec_enc_mask = self.get_enc_dec_mask(b, max_feat_len, X_lens, max_label_len, device)
        logits = self.get_logits(enc_out, labels, dec_mask, dec_enc_mask)

        return logits


if __name__ == '__main__':
    from feature_extract import ResNetFeatureExtractor

    # 生成测试数据
    batch_size = 16  # batch size
    max_feat_len = 500  # 输入序列最大长度
    fbank_dim = 80  # 输入序列维度(原始音频经过fbank)
    enc_dim = 512  # the dimension of hidden layer
    vocab_size = 30  # 词库数量
    max_lable_len = 100  # 输出序列最大长度

    # dummy data
    fbank_feature = torch.randn(batch_size, max_feat_len, fbank_dim)  # 输入序列(B, T, 80)
    feat_lens = torch.randint(1, max_feat_len, (batch_size,))  # 随机化单个序列长度
    labels = torch.randint(0, vocab_size, (batch_size, max_lable_len))  # 标签
    label_lens = torch.randint(1, vocab_size, (batch_size,))  # 随机化标签长度

    # model
    feature_extractor = ResNetFeatureExtractor(in_dim=fbank_dim, out_dim=enc_dim)

    with torch.no_grad():
        output, feat_lens = feature_extractor(fbank_feature, feat_lens)
    print(f"fbank_feature: {fbank_feature.shape} -> {output.shape}")

    encoder = Encoder(
        dropout_emb=0.1, dropout_posffn=0.1, dropout_attn=0.,
        num_layers=6, enc_dim=enc_dim, num_heads=8, dff=2048, tgt_len=2048
    )
    decoder = Decoder(
        dropout_emb=0.1, dropout_posffn=0.1, dropout_attn=0.,
        num_layers=6, dec_dim=enc_dim, num_heads=8, dff=2048, tgt_len=2048, tgt_vocab_size=vocab_size
    )
    transformer = Transformer(feature_extractor, encoder, decoder, enc_dim, vocab_size)

    # forward check
    with torch.no_grad():
        logits = transformer(fbank_feature, feat_lens, labels)
    print(f"logits: {logits.shape}")  # (batch_size, max_label_len, vocab_size)
