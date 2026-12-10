"""Modern cross-dataset Chinese ASR training script (v3 / v2 / legacy) optimized for RTX 3080."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from augment import WaveformAugmentor
from dataloader import (
    AishellDataset,
    BucketDynamicBatchSampler,
    Emilia,
    UnifiedManifestDataset,
    collate_fn,
)
from feature_extract import (
    Conv2dSubsamplingFrontend,
    FreqSEConv2dFrontend,
    ResNetFeatureExtractor,
)
from models import Decoder, Encoder, Transformer, UNetBranchformerEncoder
from text_norm import compute_micro_cer
from tokenizer_utils import BaseTokenizer, load_tokenizer


def setup_distributed() -> Tuple[int, bool]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        gpu = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(gpu)
        dist.init_process_group(
            backend="nccl", init_method="env://", world_size=world_size, rank=rank
        )
        return gpu, True
    return 0, False


def cleanup_distributed() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def build_model(cfg: dict) -> Transformer:
    """Build v3 (FreqSE + U-Net Branchformer + BiDir), v2, or legacy ASR model."""
    frontend_type = cfg.get("frontend_type", "conv2d")
    encoder_type = cfg.get("encoder_type", "conformer")
    in_dim = int(cfg.get("in_dim", 80))
    enc_dim = int(cfg.get("enc_dim", 384))
    num_enc_layers = int(cfg.get("num_enc_layers", 12))
    num_dec_layers = int(cfg.get("num_dec_layers", 4))
    r2l_dec_layers = int(cfg.get("r2l_dec_layers", 0))
    num_heads = int(cfg.get("num_heads", max(1, enc_dim // 64)))
    dff = int(cfg.get("dff", enc_dim * 4))
    vocab_size = int(cfg["vocab_size"])
    dropout = float(cfg.get("dropout", 0.15))
    cnn_kernel = int(cfg.get("cnn_module_kernel", 15))
    tgt_len = int(cfg.get("tgt_len", 3000))

    if frontend_type == "freq_se_conv2d":
        frontend: nn.Module = FreqSEConv2dFrontend(
            in_dim=in_dim,
            out_dim=enc_dim,
            conv_channels=int(cfg.get("conv_channels", 256)),
            sample_rate=16000,
            use_specaug=bool(cfg.get("use_specaug", True)),
            cmvn_mode=str(cfg.get("cmvn_mode", "utterance")),
            dropout=dropout,
            high_freq_drop_prob=float(cfg.get("high_freq_drop_prob", 0.2)),
        )
        cmvn_path = cfg.get("cmvn_path")
        if cmvn_path:
            frontend.fbank.load_cmvn(cmvn_path)
    elif frontend_type == "conv2d":
        frontend = Conv2dSubsamplingFrontend(
            in_dim=in_dim,
            out_dim=enc_dim,
            conv_channels=int(cfg.get("conv_channels", 256)),
            sample_rate=16000,
            use_specaug=bool(cfg.get("use_specaug", True)),
            cmvn_mode=str(cfg.get("cmvn_mode", "utterance")),
            dropout=dropout,
        )
        cmvn_path = cfg.get("cmvn_path")
        if cmvn_path:
            frontend.fbank.load_cmvn(cmvn_path)
    else:
        frontend = ResNetFeatureExtractor(
            in_dim=in_dim,
            out_dim=enc_dim,
            use_specaug=bool(cfg.get("use_specaug", True)),
        )

    if encoder_type == "unet_branchformer":
        encoder: nn.Module = UNetBranchformerEncoder(
            enc_dim=enc_dim,
            num_heads=num_heads,
            dff=dff,
            vocab_size=vocab_size,
            stage_layers=tuple(cfg.get("stage_layers", (3, 3, 4, 2, 2))),
            cnn_module_kernel=cnn_kernel,
            dropout_emb=dropout,
            dropout_posffn=dropout,
            dropout_attn=dropout,
        )
    else:
        encoder = Encoder(
            dropout_emb=dropout,
            dropout_posffn=dropout,
            dropout_attn=dropout,
            num_layers=num_enc_layers,
            enc_dim=enc_dim,
            num_heads=num_heads,
            dff=dff,
            tgt_len=tgt_len,
            cnn_module_kernel=cnn_kernel,
            pos_enc_type=str(cfg.get("pos_enc_type", "rope")),
            use_final_norm=bool(cfg.get("use_final_norm", True)),
            conv_norm=str(cfg.get("conv_norm", "layer_norm")),
            inter_ctc_layers=tuple(cfg.get("inter_ctc_layers", (3, 6))),
        )

    decoder = Decoder(
        dropout_emb=dropout,
        dropout_posffn=dropout,
        dropout_attn=dropout,
        num_layers=num_dec_layers,
        dec_dim=enc_dim,
        num_heads=num_heads,
        dff=dff,
        tgt_len=tgt_len,
        tgt_vocab_size=vocab_size,
        scale_emb=bool(cfg.get("scale_emb", True)),
    )

    r2l_decoder = None
    if r2l_dec_layers > 0:
        r2l_decoder = Decoder(
            dropout_emb=dropout,
            dropout_posffn=dropout,
            dropout_attn=dropout,
            num_layers=r2l_dec_layers,
            dec_dim=enc_dim,
            num_heads=num_heads,
            dff=dff,
            tgt_len=tgt_len,
            tgt_vocab_size=vocab_size,
            scale_emb=bool(cfg.get("scale_emb", True)),
        )

    return Transformer(
        frontend, encoder, decoder, enc_dim, vocab_size, r2l_decoder=r2l_decoder
    )


def init_model(vocab_size, enc_dim, num_enc_layers, num_dec_layers, dropout):
    """Legacy model constructor kept for backward compatibility (benchmark_model.py)."""
    cfg = {
        "frontend_type": "resnet",
        "encoder_type": "conformer",
        "in_dim": 80,
        "enc_dim": enc_dim,
        "num_enc_layers": num_enc_layers,
        "num_dec_layers": num_dec_layers,
        "r2l_dec_layers": 0,
        "num_heads": max(1, enc_dim // 64),
        "dff": enc_dim * 4,
        "vocab_size": vocab_size,
        "dropout": dropout,
        "cnn_module_kernel": 15,
        "tgt_len": 3000,
        "pos_enc_type": "sinusoid",
        "use_final_norm": False,
        "conv_norm": "batch_norm",
        "inter_ctc_layers": (),
        "scale_emb": False,
        "use_specaug": True,
    }
    return build_model(cfg)


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epoch: int,
    val_loss: float,
    val_cer: float,
    model_config: dict,
    tokenizer_path: str,
    path: str,
) -> None:
    raw_model = model.module if hasattr(model, "module") else model
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": raw_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "loss": val_loss,
            "val_cer": val_cer,
            "model_config": model_config,
            "tokenizer_path": tokenizer_path,
        },
        path,
    )


def _strip_module_prefix(sd: dict) -> dict:
    return {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}


def load_checkpoint(
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    scheduler,
    checkpoint_path: str,
    weights_only_init: bool = False,
) -> Tuple[int, float, float]:
    if not os.path.exists(checkpoint_path):
        print(f"检查点文件不存在: {checkpoint_path}")
        return 1, float("inf"), float("inf")

    print(f"加载检查点: {checkpoint_path} (weights_only_init={weights_only_init})")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    sd = _strip_module_prefix(ckpt["model_state_dict"])
    raw_model = model.module if hasattr(model, "module") else model
    raw_model.load_state_dict(sd, strict=True)

    if weights_only_init:
        return 1, float("inf"), float("inf")

    if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])

    start_epoch = int(ckpt.get("epoch", 0)) + 1
    best_val_loss = float(ckpt.get("loss", float("inf")))
    best_val_cer = float(ckpt.get("val_cer", float("inf")))
    return start_epoch, best_val_loss, best_val_cer


def _encode_batch_texts(
    texts: List[str], tokenizer: BaseTokenizer, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pad_id = tokenizer.pad_id
    unk_id = tokenizer.unk_id
    bos_id = tokenizer.bos_id
    eos_id = tokenizer.eos_id

    l2r_seqs: List[List[int]] = []
    r2l_seqs: List[List[int]] = []
    ctc_seqs: List[List[int]] = []
    ctc_lens: List[int] = []

    for s in texts:
        toks = [t if t >= 0 else unk_id for t in tokenizer.encode(s)]
        if not toks:
            toks = [unk_id]
        l2r_seqs.append([bos_id] + toks + [eos_id])
        r2l_seqs.append([bos_id] + list(reversed(toks)) + [eos_id])
        ctc_seqs.append(toks)
        ctc_lens.append(len(toks))

    max_att = max(len(t) for t in l2r_seqs)
    l2r_tensor = torch.full((len(l2r_seqs), max_att), pad_id, dtype=torch.long)
    r2l_tensor = torch.full((len(r2l_seqs), max_att), pad_id, dtype=torch.long)
    for idx, (lseq, rseq) in enumerate(zip(l2r_seqs, r2l_seqs)):
        l2r_tensor[idx, : len(lseq)] = torch.tensor(lseq, dtype=torch.long)
        r2l_tensor[idx, : len(rseq)] = torch.tensor(rseq, dtype=torch.long)

    max_ctc = max(len(t) for t in ctc_seqs)
    ctc_tensor = torch.full((len(ctc_seqs), max_ctc), pad_id, dtype=torch.long)
    for idx, seq in enumerate(ctc_seqs):
        ctc_tensor[idx, : len(seq)] = torch.tensor(seq, dtype=torch.long)

    return (
        l2r_tensor.to(device, non_blocking=True),
        r2l_tensor.to(device, non_blocking=True),
        ctc_tensor.to(device, non_blocking=True),
        torch.tensor(ctc_lens, dtype=torch.long, device=device),
    )


def _create_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_opt_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.01,
) -> torch.optim.lr_scheduler.LambdaLR:
    total_opt_steps = max(1, int(total_opt_steps))
    eff_warmup = min(int(warmup_steps), max(1, int(total_opt_steps * 0.1)))

    def lr_lambda(step: int) -> float:
        if step < eff_warmup:
            return min_lr_ratio + (1.0 - min_lr_ratio) * float(step + 1) / float(eff_warmup)
        if total_opt_steps <= eff_warmup:
            return 1.0
        progress = min(
            1.0,
            float(step - eff_warmup) / float(max(1, total_opt_steps - eff_warmup)),
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _build_datasets_and_loaders(args, local_rank: int, use_ddp: bool):
    sample_rate = 16000
    max_frames = int(args.max_batch_sec * sample_rate)

    augmentor = None
    if args.augment:
        augmentor = WaveformAugmentor(
            noise_dir=args.noise_dir or None,
            rir_dir=args.rir_dir or None,
        )
        if local_rank in (-1, 0):
            print(
                f"Augmentor enabled: {len(augmentor.sim_rir_files)} sim RIRs, "
                f"{len(augmentor.real_rir_files)} real RIRs, "
                f"{len(augmentor.noise_files)} noise files"
            )

    if args.train_manifest:
        train_set = UnifiedManifestDataset(
            args.train_manifest,
            sample_rate=sample_rate,
            normalize_rms=True,
            waveform_transform=augmentor,
        )
        val_paths = args.val_manifest if args.val_manifest else args.train_manifest
        val_set = UnifiedManifestDataset(
            val_paths,
            sample_rate=sample_rate,
            normalize_rms=True,
            waveform_transform=None,
        )
    elif args.data == "aishell":
        data_dir = Path("./data/data_aishell")
        train_set = AishellDataset(data_dir / "train.json", sample_rate=sample_rate)
        val_set = AishellDataset(data_dir / "dev.json", sample_rate=sample_rate)
    else:
        data_dir = Path("./data/Emilia-YODAS/ZH")
        train_files, val_files, _ = Emilia.split_dataset(data_dir, seed=42)
        train_set = Emilia(data_dir=data_dir, sample_rate=sample_rate, files=train_files)
        val_set = Emilia(data_dir=data_dir, sample_rate=sample_rate, files=val_files)

    loader_kwargs = {
        "num_workers": args.num_workers,
        "collate_fn": collate_fn,
        "pin_memory": True,
    }
    if args.num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 4

    if use_ddp:
        train_sampler = DistributedSampler(train_set, shuffle=True)
        val_sampler = DistributedSampler(val_set, shuffle=False)
        train_loader = DataLoader(
            train_set,
            batch_size=args.ddp_batch_size,
            sampler=train_sampler,
            **loader_kwargs,
        )
        val_loader = DataLoader(
            val_set,
            batch_size=args.ddp_batch_size,
            sampler=val_sampler,
            **loader_kwargs,
        )
    else:
        train_sampler = BucketDynamicBatchSampler(
            train_set,
            max_frames=max_frames,
            bucket_size=512,
            shuffle=True,
            temperature_alpha=args.temperature_alpha,
        )
        val_sampler = BucketDynamicBatchSampler(
            val_set,
            max_frames=max_frames,
            bucket_size=512,
            shuffle=False,
            temperature_alpha=None,
        )
        train_loader = DataLoader(
            train_set,
            batch_sampler=train_sampler,
            **loader_kwargs,
        )
        val_loader = DataLoader(
            val_set,
            batch_sampler=val_sampler,
            **loader_kwargs,
        )

    if local_rank in (-1, 0):
        print(
            f"Train samples: {len(train_set)}, Train batches/epoch: {len(train_loader)} | "
            f"Val samples: {len(val_set)}, Val batches: {len(val_loader)}"
        )
    return train_loader, val_loader, train_sampler


def _compute_batch_loss(
    model: nn.Module,
    audio: torch.Tensor,
    lengths: torch.Tensor,
    l2r_tensor: torch.Tensor,
    r2l_tensor: Optional[torch.Tensor],
    ctc_targets: torch.Tensor,
    ctc_target_lengths: torch.Tensor,
    criterion: nn.CrossEntropyLoss,
    ctc_criterion: nn.CTCLoss,
    ctc_weight: float,
    inter_ctc_weight: float,
    r2l_weight: float,
    use_inter_ctc: bool,
    amp_dtype: Optional[torch.dtype],
):
    device_type = audio.device.type if audio.device.type in ("cuda", "cpu") else "cpu"
    use_amp = amp_dtype is not None and device_type == "cuda"

    with torch.amp.autocast(device_type, dtype=amp_dtype, enabled=use_amp):
        out = model(
            audio,
            lengths,
            l2r_tensor[:, :-1],
            return_inter_ctc=use_inter_ctc,
            r2l_labels=r2l_tensor[:, :-1] if r2l_tensor is not None else None,
            return_dict=True,
        )

    att_logits = out["att_logits"]
    r2l_logits = out["r2l_logits"]
    encoder_logits = out["ctc_logits"]
    enc_lens = out["enc_lens"]
    inter_ctc_logits = out["inter_ctc_logits"]

    loss_l2r = criterion(
        att_logits.float().reshape(-1, att_logits.size(-1)),
        l2r_tensor[:, 1:].reshape(-1),
    )

    if r2l_logits is not None and r2l_tensor is not None and r2l_weight > 0.0:
        loss_r2l = criterion(
            r2l_logits.float().reshape(-1, r2l_logits.size(-1)),
            r2l_tensor[:, 1:].reshape(-1),
        )
        loss_att = (1.0 - r2l_weight) * loss_l2r + r2l_weight * loss_r2l
    else:
        loss_r2l = None
        loss_att = loss_l2r

    log_probs = F.log_softmax(encoder_logits.float(), dim=-1).transpose(0, 1)
    loss_ctc = ctc_criterion(log_probs, ctc_targets, enc_lens, ctc_target_lengths)

    if inter_ctc_logits and inter_ctc_weight > 0.0:
        inter_losses = [
            ctc_criterion(
                F.log_softmax(h.float(), dim=-1).transpose(0, 1),
                ctc_targets,
                enc_lens,
                ctc_target_lengths,
            )
            for h in inter_ctc_logits
        ]
        loss_inter = sum(inter_losses) / len(inter_losses)
        loss_ctc_total = (1.0 - inter_ctc_weight) * loss_ctc + inter_ctc_weight * loss_inter
    else:
        loss_inter = None
        loss_ctc_total = loss_ctc

    loss = (1.0 - ctc_weight) * loss_att + ctc_weight * loss_ctc_total
    return loss, loss_l2r, loss_r2l, loss_ctc, loss_inter, encoder_logits, enc_lens


def main() -> None:
    parser = argparse.ArgumentParser(description="Modern Cross-Dataset Chinese ASR Trainer")
    parser.add_argument("--arch", type=str, default="v3", choices=["v3", "v2", "legacy"])
    parser.add_argument("--train-manifest", nargs="+", default=None)
    parser.add_argument("--val-manifest", nargs="+", default=None)
    parser.add_argument("--data", type=str, default="aishell", choices=["aishell", "emilia"])
    parser.add_argument("--tokenizer", type=str, default="./tokenizer/chinese.model")
    parser.add_argument("--cmvn", type=str, default="")
    parser.add_argument("--cmvn-mode", type=str, default="utterance", choices=["utterance", "global", "none"])
    parser.add_argument("--save-dir", type=str, default="./ckpts")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--init-from", type=str, default="")

    parser.add_argument("--enc-dim", type=int, default=384)
    parser.add_argument("--num-enc-layers", type=int, default=12)
    parser.add_argument("--stage-layers", nargs=5, type=int, default=[3, 3, 4, 2, 2])
    parser.add_argument("--num-dec-layers", type=int, default=4)
    parser.add_argument("--r2l-dec-layers", type=int, default=2)
    parser.add_argument("--cnn-kernel", type=int, default=15)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--no-specaug", action="store_true")

    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--noise-dir", nargs="+", default=None)
    parser.add_argument("--rir-dir", nargs="+", default=None)
    parser.add_argument("--temperature-alpha", type=float, default=0.7)

    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--max-batch-sec", type=float, default=90.0)
    parser.add_argument("--ddp-batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--warmup-steps", type=int, default=10000)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--ctc-weight", type=float, default=0.3)
    parser.add_argument("--inter-ctc-weight", type=float, default=0.2)
    parser.add_argument("--r2l-weight", type=float, default=0.3)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--val-max-batches", type=int, default=None)
    parser.add_argument("--keep-last-k", type=int, default=10)
    parser.add_argument("--local-rank", type=int, default=-1)
    args = parser.parse_args()

    local_rank, use_ddp = setup_distributed()
    is_main = local_rank in (-1, 0)

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # Variable-length ASR batches trigger slow cuDNN autotuning on every new length
        torch.backends.cudnn.benchmark = False

    device = torch.device(
        f"cuda:{local_rank}" if use_ddp else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            amp_dtype: Optional[torch.dtype] = torch.bfloat16
            scaler = None
        else:
            amp_dtype = torch.float16
            scaler = torch.amp.GradScaler("cuda")
    else:
        amp_dtype = None
        scaler = None

    tokenizer = load_tokenizer(args.tokenizer)
    vocab_size = tokenizer.vocab_size

    if args.arch == "v3":
        model_config = {
            "frontend_type": "freq_se_conv2d",
            "encoder_type": "unet_branchformer",
            "in_dim": 80,
            "conv_channels": 256,
            "enc_dim": args.enc_dim,
            "stage_layers": list(args.stage_layers),
            "num_enc_layers": sum(args.stage_layers),
            "num_dec_layers": args.num_dec_layers,
            "r2l_dec_layers": args.r2l_dec_layers,
            "num_heads": max(1, args.enc_dim // 64),
            "dff": args.enc_dim * 4,
            "vocab_size": vocab_size,
            "dropout": args.dropout,
            "cnn_module_kernel": args.cnn_kernel,
            "tgt_len": 3000,
            "pos_enc_type": "rope",
            "scale_emb": True,
            "use_specaug": not args.no_specaug,
            "high_freq_drop_prob": 0.2,
            "cmvn_mode": args.cmvn_mode,
            "cmvn_path": args.cmvn,
        }
        use_inter_ctc = True
    elif args.arch == "v2":
        inter_layers = tuple(l for l in (3, 6) if l < args.num_enc_layers)
        model_config = {
            "frontend_type": "conv2d",
            "encoder_type": "conformer",
            "in_dim": 80,
            "conv_channels": 256,
            "enc_dim": args.enc_dim,
            "num_enc_layers": args.num_enc_layers,
            "num_dec_layers": args.num_dec_layers,
            "r2l_dec_layers": 0,
            "num_heads": max(1, args.enc_dim // 64),
            "dff": args.enc_dim * 4,
            "vocab_size": vocab_size,
            "dropout": args.dropout,
            "cnn_module_kernel": args.cnn_kernel,
            "tgt_len": 3000,
            "pos_enc_type": "rope",
            "use_final_norm": True,
            "conv_norm": "layer_norm",
            "inter_ctc_layers": list(inter_layers),
            "scale_emb": True,
            "use_specaug": not args.no_specaug,
            "cmvn_mode": args.cmvn_mode,
            "cmvn_path": args.cmvn,
        }
        use_inter_ctc = len(model_config["inter_ctc_layers"]) > 0
    else:
        model_config = {
            "frontend_type": "resnet",
            "encoder_type": "conformer",
            "in_dim": 80,
            "enc_dim": args.enc_dim,
            "num_enc_layers": args.num_enc_layers,
            "num_dec_layers": args.num_dec_layers,
            "r2l_dec_layers": 0,
            "num_heads": max(1, args.enc_dim // 64),
            "dff": args.enc_dim * 4,
            "vocab_size": vocab_size,
            "dropout": args.dropout,
            "cnn_module_kernel": args.cnn_kernel,
            "tgt_len": 3000,
            "pos_enc_type": "sinusoid",
            "use_final_norm": False,
            "conv_norm": "batch_norm",
            "inter_ctc_layers": [],
            "scale_emb": False,
            "use_specaug": not args.no_specaug,
        }
        use_inter_ctc = False

    model = build_model(model_config).to(device)
    has_r2l = int(model_config.get("r2l_dec_layers", 0)) > 0

    if is_main:
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(
            f"Device: {device} | AMP: {amp_dtype} | Arch: {args.arch} | "
            f"Params: {n_params:.2f}M | Vocab: {vocab_size}"
        )

    if use_ddp:
        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
        )

    train_loader, val_loader, train_sampler = _build_datasets_and_loaders(
        args, local_rank, use_ddp
    )

    criterion = nn.CrossEntropyLoss(
        ignore_index=tokenizer.pad_id, label_smoothing=0.1
    )
    ctc_criterion = nn.CTCLoss(
        blank=tokenizer.blank_id, reduction="mean", zero_infinity=True
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.98),
        weight_decay=args.weight_decay,
        eps=1e-8,
    )
    grad_accum = max(1, int(args.grad_accum))
    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
    scheduler = _create_warmup_cosine_scheduler(
        optimizer,
        total_opt_steps=steps_per_epoch * args.epochs,
        warmup_steps=args.warmup_steps,
    )

    start_epoch = 1
    best_val_loss = float("inf")
    best_val_cer = float("inf")
    if args.resume:
        start_epoch, best_val_loss, best_val_cer = load_checkpoint(
            model, optimizer, scheduler, args.resume, weights_only_init=False
        )
    elif args.init_from:
        load_checkpoint(
            model, None, None, args.init_from, weights_only_init=True
        )

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    train_loss_history: List[float] = []
    val_loss_history: List[float] = []
    val_cer_history: List[float] = []
    lr_history: List[float] = []

    history_file = save_dir / "loss_history.json"
    if args.resume and history_file.exists():
        old_hist = json.loads(history_file.read_text(encoding="utf-8"))
        keep = max(0, start_epoch - 1)
        train_loss_history = old_hist.get("train_loss", [])[:keep]
        val_loss_history = old_hist.get("val_loss", [])[:keep]
        val_cer_history = old_hist.get("val_cer", [])[:keep]
        lr_history = old_hist.get("lr", [])[:keep]

    for epoch in range(start_epoch, args.epochs + 1):
        if use_ddp and hasattr(train_sampler, "set_epoch"):
            train_sampler.set_epoch(epoch)

        model.train()
        total_loss_t = torch.zeros((), device=device, dtype=torch.float32)
        total_ctc_t = torch.zeros((), device=device, dtype=torch.float32)
        total_att_t = torch.zeros((), device=device, dtype=torch.float32)
        total_r2l_t = torch.zeros((), device=device, dtype=torch.float32)
        total_inter_t = torch.zeros((), device=device, dtype=torch.float32)
        num_batches = 0

        optimizer.zero_grad(set_to_none=True)
        total_steps = len(train_loader)
        if args.max_train_batches is not None:
            total_steps = min(total_steps, max(1, int(args.max_train_batches)))
        pbar = tqdm(
            train_loader,
            total=total_steps,
            desc=f"Epoch {epoch}/{args.epochs} [Train]",
            disable=not is_main,
        )

        accum_count = 0
        for step_idx, batch in enumerate(pbar, start=1):
            audio = batch["audio"].to(device, non_blocking=True)
            lengths = batch["lengths"].to(device, non_blocking=True)
            l2r_tensor, r2l_tensor, ctc_targets, ctc_lens = _encode_batch_texts(
                batch["text"], tokenizer, device
            )

            loss, loss_l2r, loss_r2l, loss_ctc, loss_inter, _, _ = _compute_batch_loss(
                model=model,
                audio=audio,
                lengths=lengths,
                l2r_tensor=l2r_tensor,
                r2l_tensor=r2l_tensor if has_r2l else None,
                ctc_targets=ctc_targets,
                ctc_target_lengths=ctc_lens,
                criterion=criterion,
                ctc_criterion=ctc_criterion,
                ctc_weight=args.ctc_weight,
                inter_ctc_weight=args.inter_ctc_weight,
                r2l_weight=args.r2l_weight,
                use_inter_ctc=use_inter_ctc,
                amp_dtype=amp_dtype,
            )

            if not torch.isfinite(loss):
                if is_main:
                    print(
                        f"Warning: non-finite loss at epoch {epoch} step {step_idx}, skipping batch."
                    )
                optimizer.zero_grad(set_to_none=True)
                accum_count = 0
                continue

            scaled_loss = loss / float(grad_accum)
            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            accum_count += 1
            is_last_batch = step_idx >= total_steps
            if accum_count == grad_accum or is_last_batch:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    old_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= old_scale:
                        scheduler.step()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    optimizer.step()
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_count = 0

            total_loss_t += loss.detach().float()
            total_ctc_t += loss_ctc.detach().float()
            total_att_t += loss_l2r.detach().float()
            if loss_r2l is not None:
                total_r2l_t += loss_r2l.detach().float()
            if loss_inter is not None:
                total_inter_t += loss_inter.detach().float()
            num_batches += 1

            if is_main and (step_idx % 10 == 0 or is_last_batch):
                postfix = {
                    "lr": f"{optimizer.param_groups[0]['lr']:.2e}",
                    "loss": f"{float(total_loss_t.item()) / num_batches:.3f}",
                    "ctc": f"{float(total_ctc_t.item()) / num_batches:.3f}",
                    "att": f"{float(total_att_t.item()) / num_batches:.3f}",
                }
                if has_r2l:
                    postfix["r2l"] = f"{float(total_r2l_t.item()) / num_batches:.3f}"
                if use_inter_ctc:
                    postfix["ictc"] = f"{float(total_inter_t.item()) / num_batches:.3f}"
                pbar.set_postfix(postfix)

            if args.max_train_batches is not None and step_idx >= total_steps:
                break

        avg_train_loss = float(total_loss_t.item()) / max(1, num_batches)
        train_loss_history.append(avg_train_loss)

        model.eval()
        val_loss = 0.0
        val_batches = 0
        domain_refs: Dict[str, List[str]] = defaultdict(list)
        domain_hyps: Dict[str, List[str]] = defaultdict(list)
        all_refs: List[str] = []
        all_hyps: List[str] = []

        pbar_val = tqdm(
            val_loader,
            desc=f"Epoch {epoch}/{args.epochs} [Val]",
            disable=not is_main,
        )
        with torch.no_grad():
            for b_idx, batch in enumerate(pbar_val, start=1):
                if args.val_max_batches is not None and b_idx > args.val_max_batches:
                    break
                audio = batch["audio"].to(device, non_blocking=True)
                lengths = batch["lengths"].to(device, non_blocking=True)
                l2r_tensor, r2l_tensor, ctc_targets, ctc_lens = _encode_batch_texts(
                    batch["text"], tokenizer, device
                )

                loss, _, _, _, _, encoder_logits, enc_lens = _compute_batch_loss(
                    model=model,
                    audio=audio,
                    lengths=lengths,
                    l2r_tensor=l2r_tensor,
                    r2l_tensor=r2l_tensor if has_r2l else None,
                    ctc_targets=ctc_targets,
                    ctc_target_lengths=ctc_lens,
                    criterion=criterion,
                    ctc_criterion=ctc_criterion,
                    ctc_weight=args.ctc_weight,
                    inter_ctc_weight=0.0,
                    r2l_weight=args.r2l_weight,
                    use_inter_ctc=False,
                    amp_dtype=amp_dtype,
                )
                val_loss += float(loss.item())
                val_batches += 1

                ctc_preds = encoder_logits.argmax(dim=-1)
                datasets = batch.get("dataset", ["default"] * audio.size(0))
                for i in range(audio.size(0)):
                    L = int(enc_lens[i].item())
                    seq = torch.unique_consecutive(ctc_preds[i, :L]).tolist()
                    seq = [t for t in seq if t != tokenizer.blank_id]
                    hyp = tokenizer.decode(seq)
                    ref = batch["text"][i]
                    ds_name = str(datasets[i])
                    all_refs.append(ref)
                    all_hyps.append(hyp)
                    domain_refs[ds_name].append(ref)
                    domain_hyps[ds_name].append(hyp)

        avg_val_loss = val_loss / max(1, val_batches)
        overall_cer, _, _ = compute_micro_cer(all_refs, all_hyps)
        val_loss_history.append(avg_val_loss)
        val_cer_history.append(overall_cer)
        lr_history.append(float(optimizer.param_groups[0]["lr"]))

        if is_main:
            domain_str = " | ".join(
                f"{ds}: {compute_micro_cer(domain_refs[ds], domain_hyps[ds])[0] * 100:.2f}%"
                for ds in sorted(domain_refs.keys())
            )
            print(
                f"Epoch {epoch}: train_loss={avg_train_loss:.4f}, val_loss={avg_val_loss:.4f}, "
                f"val_micro_cer={overall_cer * 100:.2f}% [{domain_str}]"
            )

            if overall_cer < 0.95 or best_val_cer < 0.95:
                improved = (overall_cer < best_val_cer) or (
                    abs(overall_cer - best_val_cer) < 1e-6 and avg_val_loss < best_val_loss
                )
            else:
                improved = avg_val_loss < best_val_loss
            if improved:
                best_val_cer = overall_cer
                best_val_loss = avg_val_loss
                save_checkpoint(
                    model,
                    optimizer,
                    scheduler,
                    epoch,
                    avg_val_loss,
                    overall_cer,
                    model_config,
                    args.tokenizer,
                    str(save_dir / "best_model.pt"),
                )
                print(f"Best model saved (val_cer={overall_cer * 100:.2f}%).")

            save_checkpoint(
                model,
                optimizer,
                scheduler,
                epoch,
                avg_val_loss,
                overall_cer,
                model_config,
                args.tokenizer,
                str(save_dir / f"checkpoint_epoch{epoch}.pt"),
            )

            if args.keep_last_k > 0:
                old_epoch = epoch - args.keep_last_k
                if old_epoch >= 1:
                    old_ckpt = save_dir / f"checkpoint_epoch{old_epoch}.pt"
                    if old_ckpt.exists():
                        old_ckpt.unlink()

            history_file.write_text(
                json.dumps(
                    {
                        "train_loss": train_loss_history,
                        "val_loss": val_loss_history,
                        "val_cer": val_cer_history,
                        "lr": lr_history,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

    if is_main and train_loss_history:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
        ax1.plot(train_loss_history, label="Train Loss")
        ax1.plot(val_loss_history, label="Val Loss")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2.plot([c * 100 for c in val_cer_history], label="Val Micro-CER (%)", color="m")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("CER (%)")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(str(save_dir / "loss_history.png"))
        plt.close(fig)

    if use_ddp:
        cleanup_distributed()


if __name__ == "__main__":
    main()
