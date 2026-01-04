import torch
import sentencepiece as spm
from pathlib import Path
from dataloader import Emilia, DynamicBatchSampler, collate_fn
from torch.utils.data import DataLoader
from train import init_model
import os
import numpy as np
import argparse
from utils import cer, greedy_decode

# WER计算函数 (已在 utils.py 中更新为 cer，此处保留函数名仅为兼容，逻辑改为调用 cer)
def wer(ref, hyp):
    return cer(ref, hyp)

# 贪心解码
@torch.no_grad()
def greedy_decode(model, audio, lengths, tokenizer, max_len=100, temperature=0.0, repetition_penalty=1.2):
    device = audio.device
    model.eval()
    batch_size = audio.size(0)
    pad_id = tokenizer.pad_id()
    bos_id = tokenizer.bos_id() if hasattr(tokenizer, 'bos_id') else 2
    eos_id = tokenizer.eos_id() if hasattr(tokenizer, 'eos_id') else 3
    vocab_size = tokenizer.vocab_size()
    
    # 初始输入BOS
    ys = torch.full((batch_size, 1), bos_id, dtype=torch.long, device=device)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
    
    for step in range(max_len):
        logits = model(audio, lengths, ys)
        if isinstance(logits, tuple):
            logits = logits[0]
        
        if logits.dim() == 3:
            current_logits = logits[:, -1, :]
        else:
            current_logits = logits
        
        # Repetition Penalty
        if repetition_penalty != 1.0:
            for i in range(batch_size):
                for token_id in set(ys[i].tolist()):
                    if current_logits[i, token_id] < 0:
                        current_logits[i, token_id] *= repetition_penalty
                    else:
                        current_logits[i, token_id] /= repetition_penalty
        
        # N-gram blocking (Block 3-grams)
        ngram_size = 3
        if step >= ngram_size:
            for i in range(batch_size):
                current_seq = ys[i].tolist()
                # Check for repeated n-grams in the current sequence
                # We only need to check if the *last* (n-1) tokens + candidate form a repeated n-gram
                prefix = current_seq[-(ngram_size-1):] # Last 2 tokens
                
                # Iterate through history to find occurrences of 'prefix'
                # If found, ban the token that followed it
                for j in range(len(current_seq) - ngram_size + 1):
                    if current_seq[j : j + (ngram_size-1)] == prefix:
                        banned_token = current_seq[j + (ngram_size-1)]
                        current_logits[i, banned_token] = float('-inf')

        # 对已完成的序列，强制输出EOS (or keep it as is, effectively padding with EOS)
        current_logits[finished, :] = float('-inf')
        current_logits[finished, eos_id] = 0
        
        if temperature > 0:
            probs = torch.softmax(current_logits / temperature, dim=-1)
            next_token = torch.multinomial(probs, 1).squeeze(-1)
        else:
            next_token = current_logits.argmax(-1)
        
        ys = torch.cat([ys, next_token.unsqueeze(1)], dim=1)
        finished = finished | (next_token == eos_id)
        
        if finished.all():
            break
    
    return ys[:, 1:]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default='./ckpts/best_model.pt', help='Path to checkpoint')
    parser.add_argument('--data', type=str, default='emilia', help='Dataset name: emilia or aishell')
    args = parser.parse_args()

    # 加载分词器
    model_file = "./tokenizer/chinese.model"
    chinese_sp = spm.SentencePieceProcessor(model_file=model_file)
    vocab_size = chinese_sp.vocab_size()
    
    # Updated config matching train.py
    enc_dim = 384
    num_enc_layers = 10
    num_dec_layers = 4
    dropout = 0.2
    
    model = init_model(vocab_size, enc_dim, num_enc_layers, num_dec_layers, dropout)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # 加载最优模型权重
    ckpt_path = args.checkpoint
    if os.path.exists(ckpt_path):
        checkpoint = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded checkpoint: {ckpt_path}")
    else:
        print(f"Checkpoint not found: {ckpt_path}")
        exit(1)

    # 加载测试集
    sample_rate = 16000
    batch_time = 24
    
    if args.data == 'aishell':
        from dataloader import AishellDataset
        test_json = Path("./data/data_aishell/test.json")
        if not test_json.exists():
            print(f"Error: {test_json} not found. Run pre_processing.py -data=aishell first.")
            exit(1)
        test_set = AishellDataset(test_json, sample_rate=sample_rate)
    else:
        data_dir = Path("./data/Emilia-YODAS/ZH")
        train_files, val_files, test_files = Emilia.split_dataset(data_dir, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42)
        test_set = Emilia(data_dir=data_dir, sample_rate=sample_rate, files=test_files)

    test_loader = DataLoader(
        test_set,
        batch_sampler=DynamicBatchSampler(test_set, max_frames=batch_time * sample_rate, shuffle=False),
        num_workers=2,
        collate_fn=collate_fn,
    )

    # 推理与评测
    model.eval()
    total_cer = 0
    count = 0
    for batch in test_loader:
        audio = batch["audio"].to(device)
        lengths = batch["lengths"].to(device)
        texts = batch["text"]
        # 解码
        pred_ids = greedy_decode(model, audio, lengths, chinese_sp, max_len=100, temperature=0.0, repetition_penalty=1.2)
        for i in range(audio.size(0)):
            # 原文
            ref = texts[i]
            # 预测
            pred = pred_ids[i].cpu().numpy().tolist()
            # 截断到eos
            if chinese_sp.eos_id() in pred:
                pred = pred[:pred.index(chinese_sp.eos_id())]
            
            # 过滤掉特殊token
            filtered_pred = [x for x in pred if x != chinese_sp.pad_id() and x != chinese_sp.bos_id()]
            
            # 解码
            hyp = chinese_sp.decode_ids(filtered_pred)
            
            # 后处理：移除重复的标点符号和空格
            hyp = hyp.strip()
            
            # 计算CER
            cer_score = cer(ref, hyp)
            total_cer += cer_score
            count += 1
            print(f"原文: {ref}")
            print(f"预测: {hyp}")
            print(f"CER: {cer_score:.3f}\n")
    
    avg_cer = total_cer / count
    avg_acc = max(0.0, 1.0 - avg_cer) * 100
    print(f"平均CER: {avg_cer:.3f}")
    print(f"平均准确率 (Accuracy): {avg_acc:.2f}%")
