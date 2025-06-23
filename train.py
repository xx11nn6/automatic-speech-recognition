import torch
import torch.nn as nn
from torch.nn.functional import dropout
from tqdm import tqdm
import math
import numpy as np
import sentencepiece as spm
from feature_extract import ResNetFeatureExtractor
from models import Encoder, Decoder, Transformer

# 初始化模型
def init_model(vocab_size, enc_dim, num_enc_layers, num_dec_layers, dropout):
    """
    初始化语音识别数据集
    参数：
        vocab_size: 词表长度
        enc_dim: 输入编码器的维度
        num_enc_layers: 编码器层数
        num_dec_layers: 解码器层数
        feature_extractor_type: 特征提取方法(linear/resnet)
    """
    fbank_dim = 80  # 梅尔频谱维度
    num_heads = enc_dim // 64  # 多头注意力头数计算（每64维分配一个头）
    max_seq_len = 2048  # 最大序列长度（用于位置编码）

    # 特征提取
    feature_extractor = ResNetFeatureExtractor(in_dim=fbank_dim, out_dim=enc_dim)

    # 编码器配置
    encoder = Encoder(
        dropout_emb=dropout,  # 嵌入层dropout
        dropout_posffn=dropout,  # 前馈层dropout
        dropout_attn=dropout,  # 注意力层dropout
        num_layers=num_enc_layers,  # 编码层数
        enc_dim=enc_dim,  # 编码维度
        num_heads=num_heads,  # 注意力头数
        dff=2048,  # 前馈层维度
        tgt_len=max_seq_len  # 最大序列长度
    )

    # 解码器配置
    decoder = Decoder(
        dropout_emb=dropout,
        dropout_posffn=dropout,
        dropout_attn=dropout,
        num_layers=num_dec_layers,  # 解码层数
        dec_dim=enc_dim,  # 解码维度与编码维度相同
        num_heads=num_heads,
        dff=2048,
        tgt_len=max_seq_len,
        tgt_vocab_size=vocab_size  # 词汇表大小
    )

    # 组合成完整Transformer模型
    model = Transformer(
        feature_extractor,  # 声学特征处理
        encoder,  # 声学特征编码
        decoder,  # 文本生成解码
        enc_dim,  # 维度一致性校验
        vocab_size  # 输出词汇量
    )
    return model

if __name__ == '__main__':
    # 加载分词器
    model_file = "./tokenizer/chinese.model"
    chinese_sp = spm.SentencePieceProcessor(model_file=model_file)

    # 初始化模型
    vocab_size = chinese_sp.vocab_size()
    enc_dim = 256  # 输入encoder维度(特征提取变换维度)
    num_enc_layers = 12 # encoder深度
    num_dec_layers = 6 # decoder深度
    dropout = 0.1
    model = init_model(vocab_size, enc_dim, num_enc_layers, num_dec_layers, dropout)

    # TODO: 数据加载、优化器、保存模型、训练