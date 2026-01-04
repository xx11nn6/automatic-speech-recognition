import torch
import torch.nn as nn
from torch.nn.functional import dropout
from tqdm import tqdm
import math
import numpy as np
import sentencepiece as spm
from feature_extract import ResNetFeatureExtractor
from models import Encoder, Decoder, Transformer
from dataloader import Emilia, AishellDataset, DynamicBatchSampler, collate_fn
from torch.utils.data import DataLoader
from torch_optimizer import Lamb
from pathlib import Path
import os
from torch.optim.adamw import AdamW
import torchaudio
import torch.nn.functional as F
import argparse
import json
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from utils import cer, greedy_decode

os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

def setup_distributed():
    # DDP初始化
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        gpu = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(gpu)
        dist.init_process_group(backend="nccl", init_method="env://", world_size=world_size, rank=rank)
        return gpu, True
    return 0, False # 非DDP环境

def cleanup_distributed():
    dist.destroy_process_group()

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
    max_seq_len = 30  # 最大输入长度（秒）
    max_seq_len=max_seq_len*100 # 转换为fbank特征后长度
    dff = enc_dim * 4 # FFN dimension usually 4x hidden dim

    # 特征提取
    feature_extractor = ResNetFeatureExtractor(in_dim=fbank_dim, out_dim=enc_dim, use_specaug=True)

    # 编码器配置
    encoder = Encoder(
        dropout_emb=dropout,  # 嵌入层dropout
        dropout_posffn=dropout,  # 前馈层dropout
        dropout_attn=dropout,  # 注意力层dropout
        num_layers=num_enc_layers,  # 编码层数
        enc_dim=enc_dim,  # 编码维度
        num_heads=num_heads,  # 注意力头数
        dff=dff,  # 前馈层维度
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
        dff=dff,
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

def save_checkpoint(model, optimizer, scheduler, epoch, loss, path):
    # 如果是多卡并行模型，提取内部的 module 保存
    if isinstance(model, torch.nn.DataParallel):
        model_state = model.module.state_dict()
    else:
        model_state = model.state_dict()

    torch.save({
        'epoch': epoch,
        'model_state_dict': model_state,
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'loss': loss,
    }, path)

def load_checkpoint(model, optimizer, scheduler, checkpoint_path):
    """
    从检查点恢复训练状态
    """
    if not os.path.exists(checkpoint_path):
        print(f"检查点文件不存在: {checkpoint_path}")
        return 0, float('inf')
    
    print(f"从检查点恢复训练: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    if 'scheduler_state_dict' in checkpoint and scheduler is not None:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    start_epoch = checkpoint['epoch'] + 1
    best_val_loss = checkpoint.get('loss', float('inf'))
    
    print(f"恢复训练状态: epoch={checkpoint['epoch']}, loss={checkpoint['loss']:.4f}")
    return start_epoch, best_val_loss


if __name__ == "__main__":
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='语音识别模型训练')
    parser.add_argument('--resume', type=str, default='', help='检查点路径，用于恢复训练')
    parser.add_argument('--data', type=str, default='emilia', help='Dataset name: emilia or aishell')
    # 添加 local_rank 参数 (torchrun 会自动传递)
    parser.add_argument('--local-rank', type=int, default=-1, help='Local rank for DDP')
    args = parser.parse_args()
    
    # DDP 初始化
    local_rank, use_ddp = setup_distributed()
    
    # 加载分词器
    model_file = "./tokenizer/chinese.model"
    chinese_sp = spm.SentencePieceProcessor(model_file=model_file)

    # 初始化模型
    vocab_size = chinese_sp.vocab_size()
    if local_rank == 0:
        print("vocab_size from tokenizer:", chinese_sp.vocab_size())
    
    # 优化模型参数以加快训练
    enc_dim = 384     # 原 512
    num_enc_layers = 10 # 原 12
    num_dec_layers = 4  # 原 6
    dropout = 0.2
    
    if local_rank == 0:
        print(f"Model Config: enc_dim={enc_dim}, dff={enc_dim*4}, batch_size={32 if not use_ddp else 16}")
    
    # 数据加载
    sample_rate = 16000
    batch_time = 100 
    
    if args.data == 'aishell':
        data_dir = Path("./data/data_aishell")
        train_json = data_dir / "train.json"
        val_json = data_dir / "dev.json"
        test_json = data_dir / "test.json"
        
        if not train_json.exists():
            if local_rank == 0:
                print(f"Error: {train_json} not found. Run pre_processing.py --data=aishell first.")
            exit(1)

        if local_rank == 0:
            print(f"Loading AISHELL dataset from {data_dir}")
        train_set = AishellDataset(train_json, sample_rate=sample_rate)
        val_set = AishellDataset(val_json, sample_rate=sample_rate)
        test_set = AishellDataset(test_json, sample_rate=sample_rate)
    else:
        # Emilia
        data_dir = Path("./data/Emilia-YODAS/ZH")
        if local_rank == 0:
            print(f"Loading Emilia dataset from {data_dir}")
            
        train_ratio=0.8
        val_ratio=0.1
        test_ratio=0.1
        seed=42

        train_files, val_files, test_files = Emilia.split_dataset(data_dir, train_ratio=train_ratio, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed)
        
        if len(train_files) == 0:
            if local_rank == 0:
                print(f"错误: 在目录 {data_dir} 下未找到任何训练数据！")
            exit(1)
            
        train_set = Emilia(data_dir=data_dir, sample_rate=sample_rate, files=train_files)
        val_set = Emilia(data_dir=data_dir, sample_rate=sample_rate, files=val_files)
        test_set = Emilia(data_dir=data_dir, sample_rate=sample_rate, files=test_files)
    
    # Sampler配置
    if use_ddp:
        train_sampler = DistributedSampler(train_set, shuffle=True)
        val_sampler = DistributedSampler(val_set, shuffle=False)
        test_sampler = DistributedSampler(test_set, shuffle=False)
        # DDP下无法简单使用 DynamicBatchSampler，暂时使用普通 BatchSampler
        # 为了避免 OOM，我们需要估算一个安全的 batch_size
        # 假设平均时长 5秒，batch_time=100 -> batch_size ≈ 20
        # enc_dim=512 increases memory usage significantly, reducing batch_size
        batch_size = 16 # 增加batch_size (AMP enabled)
    else:
        train_sampler = None # DynamicBatchSampler handled later
        val_sampler = None
        test_sampler = None

    # DataLoader
    # 增加 num_workers 和 pin_memory
    num_workers = 8
    if use_ddp:
        train_loader = DataLoader(train_set, batch_size=batch_size, sampler=train_sampler, num_workers=num_workers, collate_fn=collate_fn, pin_memory=True)
        val_loader = DataLoader(val_set, batch_size=batch_size, sampler=val_sampler, num_workers=num_workers, collate_fn=collate_fn, pin_memory=True)
        test_loader = DataLoader(test_set, batch_size=batch_size, sampler=test_sampler, num_workers=num_workers, collate_fn=collate_fn, pin_memory=True)
    else:
        # 单卡模式保留 DynamicBatchSampler
        train_loader = DataLoader(train_set, batch_sampler=DynamicBatchSampler(train_set, max_frames=batch_time * sample_rate * 1.5, shuffle=True), num_workers=num_workers, collate_fn=collate_fn, pin_memory=True) # 增加 max_frames
        val_loader = DataLoader(val_set, batch_sampler=DynamicBatchSampler(val_set, max_frames=batch_time * sample_rate * 1.5, shuffle=False), num_workers=num_workers, collate_fn=collate_fn, pin_memory=True)
        test_loader = DataLoader(test_set, batch_sampler=DynamicBatchSampler(test_set, max_frames=batch_time * sample_rate * 1.5, shuffle=False), num_workers=num_workers, collate_fn=collate_fn, pin_memory=True)

    device = torch.device(f"cuda:{local_rank}" if use_ddp else ("cuda" if torch.cuda.is_available() else "cpu"))
    
    # 启用 cudnn benchmark
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    # 初始化模型
    model = init_model(vocab_size, enc_dim, num_enc_layers, num_dec_layers, dropout)
    model = model.to(device)
    
    # 针对 torch.compile 的优化设置
    # 由于在您的环境中出现了递归错误，我们暂时彻底禁用编译优化，确保模型能稳定运行
    if False and hasattr(torch, 'compile'):
        try:
            import torch._dynamo
            torch._dynamo.config.suppress_errors = True
            model = torch.compile(model)
            print("Using torch.compile...")
        except Exception as e:
            print(f"torch.compile setup failed: {e}")
    else:
        print("Skipping torch.compile (Disabled for stability).")

    # DDP 模型包装
    if use_ddp:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
    elif torch.cuda.device_count() > 1:
        # 仍然兼容旧的 DataParallel，但建议用 DDP
        print("警告: 检测到多卡但未使用 DDP 启动，回退到 DataParallel (可能不稳定)")
        model = nn.DataParallel(model)

    # 损失函数配置
    # Attention Loss
    criterion = nn.CrossEntropyLoss(
        ignore_index=0,  # pad_id=0
        label_smoothing=0.1  # 标签平滑
    )
    # CTC Loss
    ctc_criterion = nn.CTCLoss(blank=0, reduction='mean', zero_infinity=True)
    ctc_weight = 0.5  # CTC loss weight

    # 优化器配置
    # 修改4: max_lr 降低到 0.001
    max_lr = 0.001 
    num_epochs = 50  # 增加训练轮数
    num_warmup = 5000 # 稍微减少 warmup 步数
    steps_per_epoch = len(train_loader)
    pcb = num_warmup / (steps_per_epoch * num_epochs)
    div_factor = 10 # 初始 lr = max_lr / 10 = 1e-4
    
    # 修改5: 使用 AdamW 替代 Lamb
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=max_lr,
        betas=(0.9, 0.999),
        weight_decay=0.01,
        eps=1e-8
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=max_lr,
        steps_per_epoch=steps_per_epoch,
        epochs=num_epochs,
        pct_start=0.1, # 10% warmup
        div_factor=div_factor,
        final_div_factor=100,
        anneal_strategy='linear'
    )

    # AMP Scaler
    scaler = torch.amp.GradScaler('cuda')

    # 检查是否需要从检查点恢复训练
    start_epoch = 1
    best_val_loss = float('inf')  # 初始化best_val_loss
    if args.resume:
        start_epoch, best_val_loss = load_checkpoint(model, optimizer, scheduler, args.resume)
        print(f"从epoch {start_epoch}开始恢复训练")

    # 创建保存目录
    save_dir = "./ckpts"
    os.makedirs(save_dir, exist_ok=True)

    # 记录训练和验证loss
    train_loss_history = []
    val_loss_history = []
    val_cer_history = []
    lr_history = []

    for epoch in range(start_epoch, num_epochs + 1):
        if use_ddp:
            train_sampler.set_epoch(epoch)
        
        model.train()
        train_loss = 0
        train_ctc_loss = 0
        train_att_loss = 0
        
        # 为每个epoch创建单独的进度条
        pbar = tqdm(train_loader, desc=f"Epoch {epoch} [Train]", unit="batch", bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]")
        for i, batch in enumerate(pbar, start=1):
            audio = batch["audio"].to(device, non_blocking=True)
            lengths = batch["lengths"].to(device, non_blocking=True)
            pad_id = 0  # pad id固定为0
            unk_id = 1  # unk id固定为1
            bos_id = 2  # bos id固定为2
            eos_id = 3  # eos id固定为3
            
            # 正确处理文本编码
            text = [] # For Attention (with BOS/EOS)
            ctc_text = [] # For CTC (pure labels)
            ctc_target_lengths = []

            for s in batch["text"]:
                tokens = chinese_sp.encode_as_ids(s)
                tokens = [t if t >= 0 else unk_id for t in tokens]
                
                # Attention: [BOS, t1, t2, ..., EOS]
                text.append([bos_id] + tokens + [eos_id])
                
                # CTC: [t1, t2, ...]
                ctc_text.append(tokens)
                ctc_target_lengths.append(len(tokens))
            
            # Prepare Attention Targets
            max_len = max(len(t) for t in text)
            text_tensor = torch.full((len(text), max_len), pad_id, dtype=torch.long)
            for j, t in enumerate(text):
                text_tensor[j, :len(t)] = torch.tensor(t)
            text_tensor = text_tensor.to(device, non_blocking=True)

            # Prepare CTC Targets (Concatenated or Padded)
            # CTCLoss accepts targets as (Batch, MaxLen) with padding or (SumLen) 1D tensor
            # Here we use (Batch, MaxLen) with padding
            max_ctc_len = max(len(t) for t in ctc_text)
            # Use a value like -1 or just 0 for padding in target tensor, 
            # but since 0 is blank in our setup, we must rely strictly on target_lengths
            ctc_targets = torch.full((len(ctc_text), max_ctc_len), pad_id, dtype=torch.long)
            for j, t in enumerate(ctc_text):
                ctc_targets[j, :len(t)] = torch.tensor(t)
            ctc_targets = ctc_targets.to(device, non_blocking=True)
            ctc_target_lengths = torch.tensor(ctc_target_lengths, dtype=torch.long, device=device)

            optimizer.zero_grad()
            
            # 使用官方推荐的新 AMP 格式
            with torch.amp.autocast('cuda'):
                # text_tensor[:, :-1] removes EOS, inputs are [BOS, t1, ...]
                logits, encoder_logits, enc_lens = model(audio, lengths, text_tensor[:, :-1])
                
                # Attention Loss
                # Target is text_tensor[:, 1:] which is [t1, ..., EOS, PAD]
                loss_att = criterion(logits.reshape(-1, logits.size(-1)), text_tensor[:, 1:].reshape(-1))
                
                # CTC Loss
                # encoder_logits: (B, T, V) -> (T, B, V) for CTCLoss
                log_probs = F.log_softmax(encoder_logits, dim=-1).transpose(0, 1)
                loss_ctc = ctc_criterion(log_probs, ctc_targets, enc_lens, ctc_target_lengths)
                
                # Hybrid Loss
                loss = (1 - ctc_weight) * loss_att + ctc_weight * loss_ctc
            
            # Backward with Scaler
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            
            # scaler.step() 会返回 optimizer.step() 的返回值（如果有）
            # 或者我们可以通过检查 scaler 是否跳过了这一步来判断
            old_scaler_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            
            # 只有当缩放因子没有减小时（意味着没有发生梯度溢出且执行了优化器更新），才步进调度器
            if scaler.get_scale() >= old_scaler_scale:
                scheduler.step()
            
            train_loss += loss.item()
            train_ctc_loss += loss_ctc.item()
            train_att_loss += loss_att.item()
            
            # Debug: 每100步打印一次预测结果，检查模型是否在学习
            if i % 100 == 0:
                with torch.no_grad():
                    # Check lengths
                    tqdm.write(f"[Step {i}] Enc Len: {enc_lens[0].item()}, Target Len: {ctc_target_lengths[0].item()}")
                    if enc_lens[0] < ctc_target_lengths[0]:
                        tqdm.write(f"[Step {i}] WARNING: Encoder length < Target length!")
                    
                    # Check UNK rate
                    unk_count = (ctc_targets[0] == unk_id).sum().item()
                    if unk_count > 0:
                         tqdm.write(f"[Step {i}] Sample 0 has {unk_count} UNK tokens.")

                    # 简单取第一个样本的 encoder output 做 CTC greedy decode
                    # log_probs: (T, B, V) -> Take batch 0 -> (T, V)
                    pred_prob = log_probs[:, 0, :]
                    pred_ids = pred_prob.argmax(dim=-1).unique_consecutive()
                    # 过滤 pad/blank (0)
                    pred_ids = [x.item() for x in pred_ids if x.item() != 0]
                    pred_text = chinese_sp.decode_ids(pred_ids)
                    ref_text = batch["text"][0]
                    tqdm.write(f"\n[Step {i}] Ref: {ref_text}")
                    tqdm.write(f"[Step {i}] Pred: {pred_text}")

            pbar.set_postfix({
                "lr": f"{optimizer.param_groups[0]['lr']:.2e}",
                "loss": f"{train_loss / i:.3f}",
                "ctc": f"{train_ctc_loss / i:.3f}",
                "att": f"{train_att_loss / i:.3f}"
            })
        train_loss /= len(train_loader)
        train_loss_history.append(train_loss)

        # 验证
        model.eval()
        val_loss = 0
        val_cer = 0
        val_batches = 0
        pbar_val = tqdm(val_loader, desc=f"Epoch {epoch} [Val]", unit="batch", bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]")
        with torch.no_grad():
            for i, batch in enumerate(pbar_val, start=1):
                audio = batch["audio"].to(device, non_blocking=True)
                lengths = batch["lengths"].to(device, non_blocking=True)
                
                text = []
                ctc_text = []
                ctc_target_lengths = []
                ground_truths = batch["text"] # 保存原始文本用于WER计算
                
                for s in batch["text"]:
                    tokens = chinese_sp.encode_as_ids(s)
                    tokens = [t if t >= 0 else unk_id for t in tokens]
                    text.append([bos_id] + tokens + [eos_id])
                    ctc_text.append(tokens)
                    ctc_target_lengths.append(len(tokens))
                
                max_len = max(len(t) for t in text)
                text_tensor = torch.full((len(text), max_len), pad_id, dtype=torch.long)
                for j, t in enumerate(text):
                    text_tensor[j, :len(t)] = torch.tensor(t)
                text_tensor = text_tensor.to(device, non_blocking=True)

                max_ctc_len = max(len(t) for t in ctc_text)
                ctc_targets = torch.full((len(ctc_text), max_ctc_len), pad_id, dtype=torch.long)
                for j, t in enumerate(ctc_text):
                    ctc_targets[j, :len(t)] = torch.tensor(t)
                ctc_targets = ctc_targets.to(device, non_blocking=True)
                ctc_target_lengths = torch.tensor(ctc_target_lengths, dtype=torch.long, device=device)

                # AMP for inference validation
                with torch.amp.autocast('cuda'):
                    logits, encoder_logits, enc_lens = model(audio, lengths, text_tensor[:, :-1])
                    
                    loss_att = criterion(logits.reshape(-1, logits.size(-1)), text_tensor[:, 1:].reshape(-1))
                    
                    log_probs = F.log_softmax(encoder_logits, dim=-1).transpose(0, 1)
                    loss_ctc = ctc_criterion(log_probs, ctc_targets, enc_lens, ctc_target_lengths)
                    
                    loss = (1 - ctc_weight) * loss_att + ctc_weight * loss_ctc
                val_loss += loss.item()

                # 计算CER (Sampling)
                # 为了加快速度，每个Batch只计算前 4 个样本的 CER
                # 如果需要全量计算，去掉切片即可
                sample_size = min(4, audio.size(0))
                decoded_ids = greedy_decode(model, audio[:sample_size], lengths[:sample_size], chinese_sp, max_len=60)
                
                batch_cer = 0
                for idx in range(sample_size):
                    ref = ground_truths[idx]
                    hyp_ids = decoded_ids[idx].cpu().tolist()
                    # 截断EOS
                    if eos_id in hyp_ids:
                        hyp_ids = hyp_ids[:hyp_ids.index(eos_id)]
                    # 过滤特殊token
                    hyp_ids = [x for x in hyp_ids if x not in [pad_id, bos_id, unk_id]]
                    hyp = chinese_sp.decode_ids(hyp_ids)
                    batch_cer += cer(ref, hyp)
                
                val_cer += (batch_cer / sample_size)
                val_batches += 1
                
                # 计算Accuracy
                val_acc = max(0.0, 1.0 - (val_cer / val_batches)) * 100

                pbar_val.set_postfix({
                    "loss": f"{val_loss / i:.3f}",
                    "cer": f"{val_cer / val_batches:.3f}",
                    "acc": f"{val_acc:.2f}%"
                })
            
            # 防止除以零 (如果验证集为空)
            if len(val_loader) > 0 and val_batches > 0:
                val_loss /= len(val_loader)
                val_cer /= val_batches
            else:
                val_loss = float('inf')
                val_cer = 1.0 # 100% error if no data

            val_loss_history.append(val_loss)
            val_cer_history.append(val_cer)
        
        # 记录学习率
        lr_history.append(optimizer.param_groups[0]['lr'])

        if local_rank in [-1, 0]:
            val_acc = max(0.0, 1.0 - val_cer) * 100
            print(f"Epoch {epoch}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, val_cer={val_cer:.4f}, val_acc={val_acc:.2f}%")

            # 保存最优模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(model, optimizer, scheduler, epoch, val_loss, os.path.join(save_dir, "best_model.pt"))
                print("Best model saved.")

            # 定期保存
            if epoch % 1 == 0:
                save_checkpoint(model, optimizer, scheduler, epoch, val_loss, os.path.join(save_dir, f"checkpoint_epoch{epoch}.pt"))

            # 实时保存loss历史
            loss_history_data = {
                "train_loss": train_loss_history,
                "val_loss": val_loss_history,
                "val_cer": val_cer_history,
                "lr": lr_history
            }
            with open(os.path.join(save_dir, "loss_history.json"), "w") as f:
                json.dump(loss_history_data, f)

        # 从检查点恢复训练
        # python train.py --resume ./ckpts/checkpoint_epoch12.pt
        # python train.py --resume ./ckpts/best_model.pt

    # 可视化loss历史
    if local_rank in [-1, 0]:
        plt.figure(figsize=(10, 6))
        plt.plot(train_loss_history, label="Train Loss")
        plt.plot(val_loss_history, label="Val Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training and Validation Loss")
        plt.legend()
        plt.savefig(os.path.join(save_dir, "loss_history.png"))
        plt.close()
    
    if use_ddp:
        cleanup_distributed()