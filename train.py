import torch
import torch.nn as nn
from torch.nn.functional import dropout
from tqdm import tqdm
import math
import numpy as np
import sentencepiece as spm
from feature_extract import ResNetFeatureExtractor
from models import Encoder, Decoder, Transformer
from dataloader import Emilia, DynamicBatchSampler, collate_fn
from torch.utils.data import DataLoader
from pathlib import Path
import os
from torch.optim.adamw import AdamW
import torchaudio

os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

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
    print("vocab_size from tokenizer:", chinese_sp.vocab_size())
    enc_dim = 256  # 输入encoder维度(特征提取变换维度)
    num_enc_layers = 12 # encoder深度
    num_dec_layers = 6 # decoder深度
    dropout = 0.1
    model = init_model(vocab_size, enc_dim, num_enc_layers, num_dec_layers, dropout)

    # 数据加载
    data_dir = Path("./data/Emilia-YODAS/ZH")
    sample_rate = 16000
    batch_time = 64  # 一个batch多少秒
    # 划分数据集
    train_ratio=0.8 # 训练集比例
    val_ratio=0.1 # 验证集比例
    test_ratio=0.1 # 测试集比例
    seed=42 # 随机种子

    train_files, val_files, test_files = Emilia.split_dataset(data_dir, train_ratio=train_ratio, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed)
    train_set = Emilia(data_dir=data_dir, sample_rate=sample_rate, files=train_files)
    val_set = Emilia(data_dir=data_dir, sample_rate=sample_rate, files=val_files)
    test_set = Emilia(data_dir=data_dir, sample_rate=sample_rate, files=test_files)
    train_loader = DataLoader(
        train_set,
        batch_sampler=DynamicBatchSampler(train_set, max_frames=batch_time * sample_rate, shuffle=True),
        num_workers=4,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_set,
        batch_sampler=DynamicBatchSampler(val_set, max_frames=batch_time * sample_rate, shuffle=False),
        num_workers=2,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        test_set,
        batch_sampler=DynamicBatchSampler(test_set, max_frames=batch_time * sample_rate, shuffle=False),
        num_workers=2,
        collate_fn=collate_fn,
    )

    # 检查数据加载
    for batch in train_loader:
        print("[Train] 批次音频形状:", batch["audio"].shape)
        print("音频实际长度:", batch["lengths"][:5])
        print("前5个文本:", batch["text"][:5])
        break
    for batch in val_loader:
        print("[Val] 批次音频形状:", batch["audio"].shape)
        print("音频实际长度:", batch["lengths"][:5])
        print("前5个文本:", batch["text"][:5])
        break
    for batch in test_loader:
        print("[Test] 批次音频形状:", batch["audio"].shape)
        print("音频实际长度:", batch["lengths"][:5])
        print("前5个文本:", batch["text"][:5])
        break
    
    # TODO: 优化器、保存模型、训练