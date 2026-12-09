"""100% from-scratch Character Transformer Language Model for Chinese ASR rescoring."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from models import MultiHeadAttention, PoswiseFFN, RotaryPositionEmbedding
from text_norm import normalize_text
from tokenizer_utils import BaseTokenizer, load_tokenizer


class CausalLMBlock(nn.Module):
    """Pre-norm causal Transformer LM block with RoPE and SDPA."""

    def __init__(
        self, d_model: int, num_heads: int, dff: int, dropout: float = 0.1
    ) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        hdim = d_model // num_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(hdim, hdim, d_model, num_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = PoswiseFFN(d_model, dff, p=dropout)

    def forward(
        self,
        x: torch.Tensor,
        causal_mask: torch.Tensor,
        rope: RotaryPositionEmbedding,
    ) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.attn(h, h, h, causal_mask, rope=rope)
        x = x + self.ffn(self.norm2(x))
        return x


class CharTransformerLM(nn.Module):
    """Lightweight causal Character Transformer LM for 4-way ASR rescoring."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 384,
        num_layers: int = 6,
        num_heads: int = 6,
        dff: int = 1536,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.drop = nn.Dropout(dropout)
        self.rope = RotaryPositionEmbedding(d_model // num_heads)
        self.layers = nn.ModuleList(
            [
                CausalLMBlock(d_model, num_heads, dff, dropout)
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.apply(self._init_weights)
        self.lm_head.weight = self.tok_emb.weight  # weight tying

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, L = input_ids.shape
        device = input_ids.device
        x = self.drop(self.tok_emb(input_ids) * math.sqrt(self.d_model))
        causal_mask = torch.triu(
            torch.ones((L, L), device=device, dtype=torch.bool), diagonal=1
        ).unsqueeze(0).expand(B, L, L)
        for layer in self.layers:
            x = layer(x, causal_mask, self.rope)
        return self.lm_head(self.norm(x))

    @torch.no_grad()
    def score_hypotheses(
        self,
        hyps: Sequence[Sequence[int]],
        bos_id: int,
        eos_id: int,
        pad_id: int,
        device: torch.device,
    ) -> List[float]:
        """Compute total LM log-probabilities for K hypotheses in one batched pass."""
        if not hyps:
            return []
        was_training = self.training
        self.eval()
        seqs = [[bos_id] + list(h) + [eos_id] for h in hyps]
        max_l = max(len(s) for s in seqs)
        ys = torch.full((len(seqs), max_l), pad_id, dtype=torch.long, device=device)
        for idx, s in enumerate(seqs):
            ys[idx, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)

        logits = self.forward(ys[:, :-1])
        log_probs = F.log_softmax(logits.float(), dim=-1)
        tok_scores = log_probs.gather(2, ys[:, 1:].unsqueeze(-1)).squeeze(-1)
        scores = [
            float(tok_scores[idx, : len(h) + 1].sum().item())
            for idx, h in enumerate(hyps)
        ]
        if was_training:
            self.train()
        return scores


def load_lm_from_checkpoint(
    ckpt_path: str | Path, device: torch.device
) -> CharTransformerLM:
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = ckpt["lm_config"]
    model = CharTransformerLM(
        vocab_size=int(cfg["vocab_size"]),
        d_model=int(cfg.get("d_model", 384)),
        num_layers=int(cfg.get("num_layers", 6)),
        num_heads=int(cfg.get("num_heads", 6)),
        dff=int(cfg.get("dff", 1536)),
        dropout=0.0,
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model = model.to(device)
    model.eval()
    return model


class _TextCorpusDataset(Dataset):
    def __init__(
        self,
        texts: List[str],
        tokenizer: BaseTokenizer,
        max_len: int = 256,
    ) -> None:
        self.samples: List[List[int]] = []
        bos = tokenizer.bos_id
        eos = tokenizer.eos_id
        unk = tokenizer.unk_id
        for t in texts:
            ids = [i if i >= 0 else unk for i in tokenizer.encode(t)]
            if ids:
                seq = [bos] + ids[: max_len - 2] + [eos]
                self.samples.append(seq)
        self.pad_id = tokenizer.pad_id

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> List[int]:
        return self.samples[idx]


def _lm_collate(batch: List[List[int]], pad_id: int) -> torch.Tensor:
    max_l = max(len(x) for x in batch)
    out = torch.full((len(batch), max_l), pad_id, dtype=torch.long)
    for i, seq in enumerate(batch):
        out[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
    return out


def _load_texts(
    manifest_paths: Optional[Sequence[str]],
    text_paths: Optional[Sequence[str]],
) -> List[str]:
    texts: List[str] = []
    if manifest_paths:
        for mp in manifest_paths:
            with open(mp, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    t = normalize_text(rec.get("text", ""), keep_punc=False)
                    if t:
                        texts.append(t)
    if text_paths:
        for tp in text_paths:
            with open(tp, "r", encoding="utf-8") as f:
                for line in f:
                    t = normalize_text(line.strip(), keep_punc=False)
                    if t:
                        texts.append(t)
    return texts


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Character Transformer LM from scratch")
    parser.add_argument("--train-manifest", nargs="+", default=None)
    parser.add_argument("--train-text", nargs="+", default=None)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--tokenizer", type=str, required=True)
    parser.add_argument("--d-model", type=int, default=384)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--num-heads", type=int, default=6)
    parser.add_argument("--dff", type=int, default=1536)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--save-dir", type=str, default="./ckpts_lm")
    args = parser.parse_args()

    texts = _load_texts(args.train_manifest, args.train_text)
    if not texts:
        raise ValueError("Provide --train-manifest or --train-text with non-empty lines.")

    random.Random(42).shuffle(texts)
    n_val = max(1, int(len(texts) * args.val_ratio))
    val_texts = texts[:n_val]
    train_texts = texts[n_val:] if len(texts) > n_val else texts

    tokenizer = load_tokenizer(args.tokenizer)
    train_ds = _TextCorpusDataset(train_texts, tokenizer)
    val_ds = _TextCorpusDataset(val_texts, tokenizer)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: _lm_collate(b, tokenizer.pad_id),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda b: _lm_collate(b, tokenizer.pad_id),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = (
        torch.bfloat16
        if (device.type == "cuda" and torch.cuda.is_bf16_supported())
        else None
    )

    lm_config = {
        "vocab_size": tokenizer.vocab_size,
        "d_model": args.d_model,
        "num_layers": args.num_layers,
        "num_heads": args.num_heads,
        "dff": args.dff,
    }
    model = CharTransformerLM(dropout=args.dropout, **lm_config).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"CharTransformerLM: {n_params:.2f}M params | train={len(train_ds)} | val={len(val_ds)}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for batch in tqdm(train_loader, desc=f"LM Epoch {epoch}/{args.epochs}"):
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)
            ):
                logits = model(batch[:, :-1])
            loss = criterion(
                logits.float().reshape(-1, logits.size(-1)),
                batch[:, 1:].reshape(-1),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_loss += float(loss.item())
        tr_loss /= max(1, len(train_loader))

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                with torch.amp.autocast(
                    device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)
                ):
                    logits = model(batch[:, :-1])
                loss = criterion(
                    logits.float().reshape(-1, logits.size(-1)),
                    batch[:, 1:].reshape(-1),
                )
                va_loss += float(loss.item())
        va_loss /= max(1, len(val_loader))
        ppl = math.exp(min(20.0, va_loss))
        print(f"LM Epoch {epoch}: train_loss={tr_loss:.4f}, val_loss={va_loss:.4f}, val_ppl={ppl:.2f}")

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            torch.save(
                {
                    "epoch": epoch,
                    "val_loss": va_loss,
                    "lm_config": lm_config,
                    "tokenizer_path": args.tokenizer,
                    "model_state_dict": model.state_dict(),
                },
                str(save_dir / "best_lm.pt"),
            )
            print(f"Saved best_lm.pt (val_ppl={ppl:.2f})")


if __name__ == "__main__":
    main()
