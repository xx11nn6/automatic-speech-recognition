import torch
import numpy as np

import re

def cer(ref, hyp):
    """
    计算字符错误率 (Character Error Rate)
    针对中文识别，自动去除空格、标点符号并计算编辑距离。
    """
    # 移除标点符号、空格以及特殊字符
    # 匹配中英文标点、空格、换行等
    def clean_text(text):
        text = text.strip()
        # 移除空格
        text = text.replace(" ", "")
        # 移除常见标点符号
        text = re.sub(r"[\s+\.\!\/_,$%^*(+\"\']+|[+——！，。？、~@#￥%……&*（）]+", "", text)
        return list(text)

    ref = clean_text(ref)
    hyp = clean_text(hyp)
    
    d = np.zeros((len(ref)+1, len(hyp)+1), dtype=np.int32)
    for i in range(len(ref)+1):
        d[i][0] = i
    for j in range(len(hyp)+1):
        d[0][j] = j
    for i in range(1, len(ref)+1):
        for j in range(1, len(hyp)+1):
            if ref[i-1] == hyp[j-1]:
                d[i][j] = d[i-1][j-1]
            else:
                d[i][j] = min(d[i-1][j], d[i][j-1], d[i-1][j-1]) + 1
    
    # 返回编辑距离除以参考长度
    return d[len(ref)][len(hyp)] / max(1, len(ref))

@torch.no_grad()
def greedy_decode(model, audio, lengths, tokenizer, max_len=100, temperature=0.0, repetition_penalty=1.2):
    """
    贪心解码策略
    """
    # 如果是多卡并行模型，提取内部的 module
    if hasattr(model, "module"):
        model = model.module

    device = audio.device
    model.eval()
    batch_size = audio.size(0)
    
    # 获取特殊token ID
    # SentencePiece通常: 0=unk, 1=bos, 2=eos (需根据具体模型确认，这里假设 standard)
    # 也可以通过 tokenizer.bos_id() 获取
    bos_id = tokenizer.bos_id()
    eos_id = tokenizer.eos_id()
    
    # 初始输入 [B, 1] filled with BOS
    ys = torch.full((batch_size, 1), bos_id, dtype=torch.long, device=device)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
    
    # Encoder 输出只需计算一次 (如果模型支持分离编码和解码)
    # 为了通用性，这里假设 model.forward 会重新计算 encoder
    # 优化点：如果 Transformer 类支持 cached encoder output 会更快
    # 目前 Transformer.forward 是端到端的，我们通常需要一个 inference 接口
    # 但为了不修改太多 model 代码，我们这里先用简单的逐步调用
    # 注意：这在 train loop 中可能会比较慢，因为每一轮解码都要跑 N 次 Transformer
    
    # 更好的方式是利用 model.get_encoder_output (已在 models.py 中存在)
    encoder_out, encoder_lens = model.get_encoder_output(audio, lengths)
    
    for step in range(max_len):
        # Decoder forward
        # 需要构造 mask
        max_label_len = ys.size(1)
        dec_mask = model.get_subsequent_mask(batch_size, max_label_len, device)
        dec_enc_mask = model.get_enc_dec_mask(batch_size, encoder_out.size(1), encoder_lens, max_label_len, device)
        
        logits = model.get_logits(encoder_out, ys, dec_mask, dec_enc_mask)
        
        # 取最后一个时间步的 logit
        current_logits = logits[:, -1, :]
        
        # Repetition Penalty
        if repetition_penalty != 1.0:
            for i in range(batch_size):
                for token_id in set(ys[i].tolist()):
                    if current_logits[i, token_id] < 0:
                        current_logits[i, token_id] *= repetition_penalty
                    else:
                        current_logits[i, token_id] /= repetition_penalty
        
        # Mask finished sentences
        current_logits[finished, :] = float('-inf')
        current_logits[finished, eos_id] = 0
        
        # Select next token
        next_token = current_logits.argmax(-1)
        
        ys = torch.cat([ys, next_token.unsqueeze(1)], dim=1)
        
        # Update finished status
        finished = finished | (next_token == eos_id)
        
        if finished.all():
            break
    
    return ys[:, 1:]
