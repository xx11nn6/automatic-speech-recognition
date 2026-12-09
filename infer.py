"""Standalone universal ASR inference CLI supporting v3/v2/legacy, 4-way rescoring, and TTA."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from audio_io import AudioSegment, load_audio, merge_overlap_text, segment_audio
from feature_extract import (
    Conv2dSubsamplingFrontend,
    FreqSEBlock2d,
    FreqSEConv2dFrontend,
    ResNetFeatureExtractor,
)
from lm import CharTransformerLM, load_lm_from_checkpoint
from models import (
    BiasNorm,
    Decoder,
    Encoder,
    Transformer,
    UNetBranchformerEncoder,
)
from tokenizer_utils import BaseTokenizer, load_tokenizer

NEG_INF = -1e30


def _logsumexp2(a: float, b: float) -> float:
    if a <= NEG_INF and b <= NEG_INF:
        return NEG_INF
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def _infer_model_config_from_state_dict(sd: Dict[str, torch.Tensor]) -> dict:
    """Infer architecture hyperparameters from legacy checkpoint weights."""
    vocab_size, enc_dim = sd["linear.weight"].shape
    tgt_len = sd["encoder.pos_emb.weight"].shape[0]
    dff = sd["encoder.layers.0.ffn1.lin1.weight"].shape[0]
    in_dim = sd["frontend.conv1.weight"].shape[1]
    cnn_kernel = sd["encoder.layers.0.conv_module.depthwise_conv.weight"].shape[-1]

    enc_indices = [
        int(k.split(".")[2])
        for k in sd.keys()
        if k.startswith("encoder.layers.") and k.split(".")[2].isdigit()
    ]
    dec_indices = [
        int(k.split(".")[2])
        for k in sd.keys()
        if k.startswith("decoder.layers.") and k.split(".")[2].isdigit()
    ]
    num_enc_layers = (max(enc_indices) + 1) if enc_indices else 10
    num_dec_layers = (max(dec_indices) + 1) if dec_indices else 4

    if enc_dim % 64 == 0:
        num_heads = enc_dim // 64
    elif enc_dim % 8 == 0:
        num_heads = 8
    else:
        num_heads = 4

    return {
        "frontend_type": "resnet",
        "encoder_type": "conformer",
        "vocab_size": int(vocab_size),
        "enc_dim": int(enc_dim),
        "tgt_len": int(tgt_len),
        "dff": int(dff),
        "in_dim": int(in_dim),
        "cnn_module_kernel": int(cnn_kernel),
        "num_enc_layers": int(num_enc_layers),
        "num_dec_layers": int(num_dec_layers),
        "r2l_dec_layers": 0,
        "num_heads": int(num_heads),
        "pos_enc_type": "sinusoid",
        "use_final_norm": False,
        "conv_norm": "batch_norm",
        "inter_ctc_layers": [],
        "scale_emb": False,
    }


def load_model_from_checkpoint(
    ckpt_path: str | Path, device: torch.device
) -> Tuple[Transformer, dict]:
    """Load v3, v2, or legacy Transformer ASR model with automatic config detection."""
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    cleaned_sd = {
        (k[7:] if k.startswith("module.") else k): v for k, v in sd.items()
    }

    if isinstance(ckpt, dict) and isinstance(ckpt.get("model_config"), dict):
        cfg = dict(ckpt["model_config"])
    else:
        cfg = _infer_model_config_from_state_dict(cleaned_sd)

    frontend_type = cfg.get("frontend_type", "resnet")
    encoder_type = cfg.get("encoder_type", "conformer")
    enc_dim = int(cfg["enc_dim"])
    num_heads = int(cfg["num_heads"])
    dff = int(cfg["dff"])
    vocab_size = int(cfg["vocab_size"])
    tgt_len = int(cfg.get("tgt_len", 3000))
    cnn_kernel = int(cfg.get("cnn_module_kernel", 15))

    if frontend_type == "freq_se_conv2d":
        frontend: nn.Module = FreqSEConv2dFrontend(
            in_dim=int(cfg.get("in_dim", 80)),
            out_dim=enc_dim,
            conv_channels=int(cfg.get("conv_channels", 256)),
            sample_rate=16000,
            use_specaug=False,
            cmvn_mode=str(cfg.get("cmvn_mode", "utterance")),
            dropout=0.0,
        )
    elif frontend_type == "conv2d":
        frontend = Conv2dSubsamplingFrontend(
            in_dim=int(cfg.get("in_dim", 80)),
            out_dim=enc_dim,
            conv_channels=int(cfg.get("conv_channels", 256)),
            sample_rate=16000,
            use_specaug=False,
            cmvn_mode=str(cfg.get("cmvn_mode", "utterance")),
            dropout=0.0,
        )
    else:
        frontend = ResNetFeatureExtractor(
            in_dim=int(cfg.get("in_dim", 80)),
            out_dim=enc_dim,
            use_specaug=False,
        )

    if encoder_type == "unet_branchformer":
        encoder: nn.Module = UNetBranchformerEncoder(
            enc_dim=enc_dim,
            num_heads=num_heads,
            dff=dff,
            vocab_size=vocab_size,
            stage_layers=tuple(cfg.get("stage_layers", (3, 3, 4, 2, 2))),
            cnn_module_kernel=cnn_kernel,
            dropout_emb=0.0,
            dropout_posffn=0.0,
            dropout_attn=0.0,
        )
    else:
        encoder = Encoder(
            dropout_emb=0.0,
            dropout_posffn=0.0,
            dropout_attn=0.0,
            num_layers=int(cfg["num_enc_layers"]),
            enc_dim=enc_dim,
            num_heads=num_heads,
            dff=dff,
            tgt_len=tgt_len,
            cnn_module_kernel=cnn_kernel,
            pos_enc_type=str(cfg.get("pos_enc_type", "sinusoid")),
            use_final_norm=bool(cfg.get("use_final_norm", False)),
            conv_norm=str(cfg.get("conv_norm", "batch_norm")),
            inter_ctc_layers=tuple(cfg.get("inter_ctc_layers", ())),
        )

    decoder = Decoder(
        dropout_emb=0.0,
        dropout_posffn=0.0,
        dropout_attn=0.0,
        num_layers=int(cfg["num_dec_layers"]),
        dec_dim=enc_dim,
        num_heads=num_heads,
        dff=dff,
        tgt_len=tgt_len,
        tgt_vocab_size=vocab_size,
        scale_emb=bool(cfg.get("scale_emb", False)),
    )

    r2l_dec_layers = int(cfg.get("r2l_dec_layers", 0))
    r2l_decoder = None
    if r2l_dec_layers > 0:
        r2l_decoder = Decoder(
            dropout_emb=0.0,
            dropout_posffn=0.0,
            dropout_attn=0.0,
            num_layers=r2l_dec_layers,
            dec_dim=enc_dim,
            num_heads=num_heads,
            dff=dff,
            tgt_len=tgt_len,
            tgt_vocab_size=vocab_size,
            scale_emb=bool(cfg.get("scale_emb", False)),
        )

    model = Transformer(
        frontend=frontend,
        encoder=encoder,
        decoder=decoder,
        dec_out_dim=enc_dim,
        vocab=vocab_size,
        r2l_decoder=r2l_decoder,
    )
    model.load_state_dict(cleaned_sd, strict=True)
    model = model.to(device)
    model.eval()
    return model, cfg


def ctc_prefix_beam_search(
    log_probs: torch.Tensor,
    blank_id: int = 0,
    beam_size: int = 10,
) -> List[Tuple[Tuple[int, ...], float]]:
    """Run CTC prefix beam search on a single utterance [T, V] log-probabilities."""
    T, V = log_probs.shape
    beam: Dict[Tuple[int, ...], Tuple[float, float]] = {(): (0.0, NEG_INF)}

    top_k = min(beam_size, V)
    top_vals, top_idxs = torch.topk(log_probs, k=top_k, dim=-1)
    top_vals_cpu = top_vals.cpu().tolist()
    top_idxs_cpu = top_idxs.cpu().tolist()
    blank_col = log_probs[:, blank_id].cpu().tolist()

    for t in range(T):
        next_beam: Dict[Tuple[int, ...], List[float]] = defaultdict(
            lambda: [NEG_INF, NEG_INF]
        )
        p_blank_t = blank_col[t]
        candidates = list(zip(top_idxs_cpu[t], top_vals_cpu[t]))

        for prefix, (pb, pnb) in beam.items():
            p_total = _logsumexp2(pb, pnb)

            nb = next_beam[prefix]
            nb[0] = _logsumexp2(nb[0], p_total + p_blank_t)

            last_tok = prefix[-1] if prefix else None
            for tok_id, p_tok in candidates:
                if tok_id == blank_id:
                    continue
                if tok_id == last_tok:
                    nb_same = next_beam[prefix]
                    nb_same[1] = _logsumexp2(nb_same[1], pnb + p_tok)
                    new_prefix = prefix + (tok_id,)
                    nb_ext = next_beam[new_prefix]
                    nb_ext[1] = _logsumexp2(nb_ext[1], pb + p_tok)
                else:
                    new_prefix = prefix + (tok_id,)
                    nb_ext = next_beam[new_prefix]
                    nb_ext[1] = _logsumexp2(nb_ext[1], p_total + p_tok)

        scored = [
            (pref, (_logsumexp2(vals[0], vals[1]), (vals[0], vals[1])))
            for pref, vals in next_beam.items()
        ]
        scored.sort(key=lambda x: x[1][0], reverse=True)
        beam = {pref: pair for pref, (_, pair) in scored[:beam_size]}

    results = [
        (pref, _logsumexp2(pb, pnb)) for pref, (pb, pnb) in beam.items()
    ]
    results.sort(key=lambda x: x[1], reverse=True)
    return results


def _collect_tta_params(model: Transformer) -> List[nn.Parameter]:
    """Collect LayerNorm, BiasNorm, and FreqSEBlock2d parameters in frontend/encoder."""
    target_modules = (nn.LayerNorm, BiasNorm, FreqSEBlock2d)
    params: List[nn.Parameter] = []
    seen = set()
    for root in (model.frontend, model.encoder):
        for mod in root.modules():
            if isinstance(mod, target_modules):
                for p in mod.parameters():
                    if id(p) not in seen:
                        seen.add(id(p))
                        params.append(p)
    return params


def adapt_model_tta(
    model: Transformer,
    segments: List[AudioSegment],
    device: torch.device,
    blank_id: int = 0,
    tta_steps: int = 3,
    tta_lr: float = 5e-4,
    tta_temp: float = 1.5,
    batch_size: int = 8,
):
    """Run SUTA unsupervised test-time adaptation and return snapshot to restore later."""
    tta_params = _collect_tta_params(model)
    if not tta_params or not segments or tta_steps <= 0:
        return None

    orig_req_grad = [(p, p.requires_grad) for p in model.parameters()]
    snapshot = [(p, p.detach().clone().cpu()) for p in tta_params]

    for p in model.parameters():
        p.requires_grad_(False)
    for p in tta_params:
        p.requires_grad_(True)

    model.eval()
    optimizer = torch.optim.Adam(tta_params, lr=tta_lr)

    # Cap batches per TTA step so very long audio adapts quickly
    sorted_segs = sorted(segments, key=lambda s: s.waveform.size(1))
    mini_batches: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for start in range(0, min(len(sorted_segs), batch_size * 4), batch_size):
        chunk = sorted_segs[start : start + batch_size]
        wavs = [s.waveform.squeeze(0) for s in chunk]
        lens = torch.tensor([w.size(0) for w in wavs], dtype=torch.long, device=device)
        padded = torch.nn.utils.rnn.pad_sequence(wavs, batch_first=True).unsqueeze(1).to(device)
        mini_batches.append((padded, lens))

    for _ in range(tta_steps):
        for batch_wav, lens in mini_batches:
            optimizer.zero_grad(set_to_none=True)
            enc_out, enc_lens = model.get_encoder_output(batch_wav, lens)
            ctc_logits = model.ctc_linear(enc_out)
            probs_raw = F.softmax(ctc_logits.float(), dim=-1)

            T_e = ctc_logits.size(1)
            valid_t = torch.arange(T_e, device=device).unsqueeze(0) < enc_lens.unsqueeze(1)
            non_blank = probs_raw[:, :, blank_id] <= 0.95
            mask = valid_t & non_blank
            valid_logits = ctc_logits[mask]
            if valid_logits.size(0) < 2:
                continue

            p = F.softmax(valid_logits.float() / max(0.1, tta_temp), dim=-1)
            loss_ent = -(p * torch.log(p.clamp(min=1e-8))).sum(dim=-1).mean()
            c_mat = (p.T @ p) / float(p.size(0))
            loss_mcc = (c_mat.sum() - c_mat.trace()).clamp(min=0.0)
            loss = loss_ent + 0.3 * loss_mcc
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(tta_params, 1.0)
                optimizer.step()

    for p, req in orig_req_grad:
        p.requires_grad_(req)
    return snapshot


def restore_tta(snapshot) -> None:
    """Restore pre-TTA parameter values."""
    if snapshot is None:
        return
    with torch.no_grad():
        for p, orig_cpu in snapshot:
            p.copy_(orig_cpu.to(p.device))


@torch.no_grad()
def decode_batch(
    model: Transformer,
    waveforms: torch.Tensor,
    lengths: torch.Tensor,
    tokenizer: BaseTokenizer,
    decode_mode: str = "ctc_rescore",
    beam_size: int = 10,
    ctc_weight: float = 0.3,
    r2l_weight: float = 0.3,
    lm_model: Optional[CharTransformerLM] = None,
    lm_weight: float = 0.2,
    max_dec_len: int = 120,
    repetition_penalty: float = 1.0,
) -> List[str]:
    """Decode a padded batch [B, 1, T] via ctc_greedy, 4-way ctc_rescore, or att_greedy."""
    device = waveforms.device
    B = waveforms.size(0)
    enc_out, enc_lens = model.get_encoder_output(waveforms, lengths)

    if decode_mode == "ctc_greedy":
        ctc_logits = model.ctc_linear(enc_out)
        preds = ctc_logits.argmax(dim=-1)
        texts: List[str] = []
        for i in range(B):
            L = int(enc_lens[i].item())
            seq = torch.unique_consecutive(preds[i, :L]).tolist()
            seq = [t for t in seq if t != tokenizer.blank_id]
            texts.append(tokenizer.decode(seq))
        return texts

    if decode_mode == "ctc_rescore":
        ctc_log_probs = F.log_softmax(model.ctc_linear(enc_out).float(), dim=-1)
        bos_id = tokenizer.bos_id
        eos_id = tokenizer.eos_id
        pad_id = tokenizer.pad_id
        has_r2l = model.r2l_decoder is not None and r2l_weight > 0.0
        texts = []

        for i in range(B):
            L_enc = int(enc_lens[i].item())
            hyps = ctc_prefix_beam_search(
                ctc_log_probs[i, :L_enc],
                blank_id=tokenizer.blank_id,
                beam_size=beam_size,
            )
            if not hyps:
                texts.append("")
                continue

            non_empty = [h for h in hyps if len(h[0]) > 0]
            if non_empty:
                hyps = non_empty

            K = len(hyps)
            seqs_l2r = [[bos_id] + list(pref) + [eos_id] for pref, _ in hyps]
            max_l = max(len(s) for s in seqs_l2r)
            ys = torch.full((K, max_l), pad_id, dtype=torch.long, device=device)
            for k_idx, s in enumerate(seqs_l2r):
                ys[k_idx, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)

            dec_in = ys[:, :-1]
            dec_tgt = ys[:, 1:]
            enc_k = enc_out[i : i + 1, :L_enc].expand(K, -1, -1)
            enc_lens_k = torch.full((K,), L_enc, dtype=torch.long, device=device)

            dec_mask = model.get_subsequent_mask(K, dec_in.size(1), device)
            dec_enc_mask = model.get_enc_dec_mask(
                K, L_enc, enc_lens_k, dec_in.size(1), device
            )
            logits = model.get_logits(enc_k, dec_in, dec_mask, dec_enc_mask)
            att_log_probs = F.log_softmax(logits.float(), dim=-1)
            l2r_tok_scores = att_log_probs.gather(
                2, dec_tgt.unsqueeze(-1)
            ).squeeze(-1)

            r2l_tok_scores = None
            if has_r2l:
                ys_r2l = torch.full((K, max_l), pad_id, dtype=torch.long, device=device)
                for k_idx, (pref, _) in enumerate(hyps):
                    rseq = [bos_id] + list(reversed(pref)) + [eos_id]
                    ys_r2l[k_idx, : len(rseq)] = torch.tensor(
                        rseq, dtype=torch.long, device=device
                    )
                r2l_logits = model.get_r2l_logits(enc_k, enc_lens_k, ys_r2l[:, :-1])
                if r2l_logits is not None:
                    r2l_lp = F.log_softmax(r2l_logits.float(), dim=-1)
                    r2l_tok_scores = r2l_lp.gather(
                        2, ys_r2l[:, 1:].unsqueeze(-1)
                    ).squeeze(-1)

            lm_scores = (
                lm_model.score_hypotheses(
                    [pref for pref, _ in hyps], bos_id, eos_id, pad_id, device
                )
                if (lm_model is not None and lm_weight > 0.0)
                else [0.0] * K
            )

            best_score = NEG_INF
            best_pref: Tuple[int, ...] = ()
            for k_idx, (pref, ctc_score) in enumerate(hyps):
                valid_len = len(pref) + 1
                l2r_score = float(l2r_tok_scores[k_idx, :valid_len].sum().item())
                if r2l_tok_scores is not None:
                    r2l_score = float(r2l_tok_scores[k_idx, :valid_len].sum().item())
                    att_score = (1.0 - r2l_weight) * l2r_score + r2l_weight * r2l_score
                else:
                    att_score = l2r_score

                total_score = (
                    (1.0 - ctc_weight) * att_score
                    + ctc_weight * ctc_score
                    + lm_weight * lm_scores[k_idx]
                )
                if total_score > best_score:
                    best_score = total_score
                    best_pref = pref
            texts.append(tokenizer.decode(best_pref))
        return texts

    if decode_mode == "att_greedy":
        bos_id = tokenizer.bos_id
        eos_id = tokenizer.eos_id
        ys = torch.full((B, 1), bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)

        for _ in range(max_dec_len):
            cur_len = ys.size(1)
            dec_mask = model.get_subsequent_mask(B, cur_len, device)
            dec_enc_mask = model.get_enc_dec_mask(
                B, enc_out.size(1), enc_lens, cur_len, device
            )
            logits = model.get_logits(enc_out, ys, dec_mask, dec_enc_mask)
            next_logits = logits[:, -1, :].float().clone()

            if repetition_penalty != 1.0:
                for b_idx in range(B):
                    for tok_id in set(ys[b_idx].tolist()):
                        if next_logits[b_idx, tok_id] < 0:
                            next_logits[b_idx, tok_id] *= repetition_penalty
                        else:
                            next_logits[b_idx, tok_id] /= repetition_penalty

            next_logits[finished, :] = float("-inf")
            next_logits[finished, eos_id] = 0.0
            next_tok = next_logits.argmax(dim=-1)
            ys = torch.cat([ys, next_tok.unsqueeze(1)], dim=1)
            finished = finished | (next_tok == eos_id)
            if finished.all():
                break

        return [tokenizer.decode(ys[i, 1:].tolist()) for i in range(B)]

    raise ValueError(f"Unsupported decode_mode: {decode_mode}")


def _format_ts_console(sec: float) -> str:
    m, s = divmod(max(0.0, sec), 60.0)
    return f"{int(m):02d}:{s:05.2f}"


def _format_ts_srt(sec: float) -> str:
    ms_total = int(round(max(0.0, sec) * 1000.0))
    hours, rem = divmod(ms_total, 3600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{ms:03d}"


def _transcribe_segments(
    model: Transformer,
    segments: List[AudioSegment],
    tokenizer: BaseTokenizer,
    device: torch.device,
    decode_mode: str,
    beam_size: int,
    ctc_weight: float,
    r2l_weight: float,
    lm_model: Optional[CharTransformerLM],
    lm_weight: float,
    max_dec_len: int,
    batch_size: int,
    tgt_len_frames: int,
    pos_enc_type: str = "sinusoid",
    encoder_type: str = "conformer",
) -> List[dict]:
    if not segments:
        return []

    if pos_enc_type == "rope" or encoder_type == "unet_branchformer":
        safe_segments = list(segments)
    else:
        max_wav_samples = max(1600, (tgt_len_frames - 4) * 4 * 160)
        safe_segments = []
        for seg in segments:
            if seg.waveform.size(1) <= max_wav_samples:
                safe_segments.append(seg)
            else:
                step = max(1600, max_wav_samples - 32000)
                cur = 0
                sub_idx = 0
                while cur < seg.waveform.size(1):
                    end = min(seg.waveform.size(1), cur + max_wav_samples)
                    safe_segments.append(
                        AudioSegment(
                            waveform=seg.waveform[:, cur:end],
                            start_sec=seg.start_sec + cur / 16000.0,
                            end_sec=seg.start_sec + end / 16000.0,
                            is_overlap=seg.is_overlap or (sub_idx > 0),
                        )
                    )
                    if end >= seg.waveform.size(1):
                        break
                    cur += step
                    sub_idx += 1

    indexed = sorted(
        enumerate(safe_segments), key=lambda x: x[1].waveform.size(1)
    )
    decoded_texts = [""] * len(safe_segments)

    for start in range(0, len(indexed), batch_size):
        chunk = indexed[start : start + batch_size]
        wavs = [seg.waveform.squeeze(0) for _, seg in chunk]
        lens = torch.tensor([w.size(0) for w in wavs], dtype=torch.long, device=device)
        padded = torch.nn.utils.rnn.pad_sequence(wavs, batch_first=True)
        batch_wav = padded.unsqueeze(1).to(device)

        texts = decode_batch(
            model=model,
            waveforms=batch_wav,
            lengths=lens,
            tokenizer=tokenizer,
            decode_mode=decode_mode,
            beam_size=beam_size,
            ctc_weight=ctc_weight,
            r2l_weight=r2l_weight,
            lm_model=lm_model,
            lm_weight=lm_weight,
            max_dec_len=max_dec_len,
        )
        for (orig_idx, _), txt in zip(chunk, texts):
            decoded_texts[orig_idx] = txt

    results: List[dict] = []
    for seg, txt in zip(safe_segments, decoded_texts):
        results.append(
            {
                "start": round(seg.start_sec, 3),
                "end": round(seg.end_sec, 3),
                "text": txt.strip(),
                "is_overlap": seg.is_overlap,
            }
        )
    return results


def transcribe_file(
    audio_path: str | Path,
    model: Transformer,
    cfg: dict,
    tokenizer: BaseTokenizer,
    device: torch.device,
    decode_mode: str = "ctc_rescore",
    vad_mode: str = "auto",
    max_chunk_sec: float = 20.0,
    overlap_sec: float = 2.0,
    beam_size: int = 10,
    ctc_weight: float = 0.3,
    r2l_weight: float = 0.3,
    lm_model: Optional[CharTransformerLM] = None,
    lm_weight: float = 0.2,
    max_dec_len: int = 120,
    split_channels: bool = False,
    batch_size: int = 8,
    use_tta: bool = False,
    tta_steps: int = 3,
    tta_lr: float = 5e-4,
    tta_temp: float = 1.5,
) -> dict:
    """End-to-end adaptive transcription for any audio file."""
    t0 = time.perf_counter()
    loaded = load_audio(
        audio_path,
        target_sr=16000,
        mono=not split_channels,
        normalize_rms=True,
        min_duration_sec=0.3,
    )

    channels_to_run = (
        [loaded.waveform[c : c + 1] for c in range(loaded.waveform.size(0))]
        if split_channels and loaded.waveform.size(0) > 1
        else [loaded.waveform[:1]]
    )

    all_segments: List[dict] = []
    for ch_idx, ch_wav in enumerate(channels_to_run):
        segs = segment_audio(
            ch_wav,
            sample_rate=loaded.sample_rate,
            vad_mode=vad_mode,
            max_chunk_sec=max_chunk_sec,
            overlap_sec=overlap_sec,
        )
        tta_snapshot = None
        try:
            if use_tta and segs:
                tta_snapshot = adapt_model_tta(
                    model=model,
                    segments=segs,
                    device=device,
                    blank_id=tokenizer.blank_id,
                    tta_steps=tta_steps,
                    tta_lr=tta_lr,
                    tta_temp=tta_temp,
                    batch_size=batch_size,
                )
            ch_results = _transcribe_segments(
                model=model,
                segments=segs,
                tokenizer=tokenizer,
                device=device,
                decode_mode=decode_mode,
                beam_size=beam_size,
                ctc_weight=ctc_weight,
                r2l_weight=r2l_weight,
                lm_model=lm_model,
                lm_weight=lm_weight,
                max_dec_len=max_dec_len,
                batch_size=batch_size,
                tgt_len_frames=int(cfg.get("tgt_len", 3000)),
                pos_enc_type=str(cfg.get("pos_enc_type", "sinusoid")),
                encoder_type=str(cfg.get("encoder_type", "conformer")),
            )
        finally:
            restore_tta(tta_snapshot)

        for r in ch_results:
            if len(channels_to_run) > 1:
                r["channel"] = ch_idx
            all_segments.append(r)

    if len(channels_to_run) > 1:
        all_segments.sort(key=lambda x: (x["start"], x.get("channel", 0)))

    merged_text = ""
    for item in all_segments:
        txt = item["text"]
        if not txt:
            continue
        if item["is_overlap"]:
            merged_text = merge_overlap_text(merged_text, txt)
        else:
            merged_text = (
                f"{merged_text} {txt}".strip()
                if (
                    merged_text
                    and merged_text[-1].isascii()
                    and txt[0].isascii()
                )
                else (merged_text + txt)
            )

    elapsed = time.perf_counter() - t0
    rtf = elapsed / max(loaded.duration, 1e-6)

    return {
        "audio": str(audio_path),
        "backend": loaded.backend,
        "orig_sample_rate": loaded.orig_sample_rate,
        "orig_channels": loaded.orig_channels,
        "duration": round(loaded.duration, 3),
        "elapsed_sec": round(elapsed, 3),
        "rtf": round(rtf, 4),
        "text": merged_text,
        "segments": all_segments,
    }


def _write_outputs(
    results: List[dict],
    out_txt: Optional[str],
    out_srt: Optional[str],
    out_json: Optional[str],
) -> None:
    if out_txt:
        Path(out_txt).parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"{r['audio']}\t{r['text']}" if len(results) > 1 else r["text"]
            for r in results
        ]
        Path(out_txt).write_text("\n".join(lines), encoding="utf-8")

    if out_srt and results:
        Path(out_srt).parent.mkdir(parents=True, exist_ok=True)
        srt_lines: List[str] = []
        idx = 1
        for seg in results[0]["segments"]:
            if not seg["text"]:
                continue
            srt_lines.append(str(idx))
            srt_lines.append(
                f"{_format_ts_srt(seg['start'])} --> {_format_ts_srt(seg['end'])}"
            )
            srt_lines.append(seg["text"])
            srt_lines.append("")
            idx += 1
        Path(out_srt).write_text("\n".join(srt_lines), encoding="utf-8")

    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        payload = results[0] if len(results) == 1 else results
        Path(out_json).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Universal adaptive Chinese ASR inference CLI."
    )
    parser.add_argument(
        "--audio",
        type=str,
        required=True,
        help="Path to an arbitrary audio/video file or a directory of audio files.",
    )
    parser.add_argument(
        "--checkpoint", type=str, default="./ckpts/best_model.pt"
    )
    parser.add_argument(
        "--tokenizer", type=str, default="./tokenizer/chinese.model"
    )
    parser.add_argument("--lm", type=str, default="", help="Optional CharTransformerLM checkpoint")
    parser.add_argument("--lm-weight", type=float, default=0.2)
    parser.add_argument(
        "--decode-mode",
        type=str,
        default="ctc_rescore",
        choices=["ctc_rescore", "ctc_greedy", "att_greedy"],
    )
    parser.add_argument(
        "--vad",
        type=str,
        default="auto",
        choices=["auto", "energy", "silero", "none"],
    )
    parser.add_argument("--max-chunk-sec", type=float, default=20.0)
    parser.add_argument("--overlap-sec", type=float, default=2.0)
    parser.add_argument("--beam-size", type=int, default=10)
    parser.add_argument("--ctc-weight", type=float, default=0.3)
    parser.add_argument("--r2l-weight", type=float, default=0.3)
    parser.add_argument("--max-dec-len", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--split-channels", action="store_true")
    parser.add_argument("--tta", action="store_true", help="Enable unsupervised SUTA test-time adaptation")
    parser.add_argument("--tta-steps", type=int, default=3)
    parser.add_argument("--tta-lr", type=float, default=5e-4)
    parser.add_argument("--tta-temp", type=float, default=1.5)
    parser.add_argument(
        "--device", type=str, default="auto", choices=["auto", "cuda", "cpu"]
    )
    parser.add_argument("--output-txt", type=str, default="")
    parser.add_argument("--output-srt", type=str, default="")
    parser.add_argument("--output-json", type=str, default="")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    tokenizer = load_tokenizer(args.tokenizer)
    model, cfg = load_model_from_checkpoint(args.checkpoint, device)
    lm_model = load_lm_from_checkpoint(args.lm, device) if args.lm else None

    target = Path(args.audio)
    if target.is_dir():
        exts = {".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".amr", ".mp4"}
        files = sorted(
            p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in exts
        )
    elif target.is_file():
        files = [target]
    else:
        raise FileNotFoundError(f"Audio path not found: {target}")

    results: List[dict] = []
    for fpath in files:
        res = transcribe_file(
            audio_path=fpath,
            model=model,
            cfg=cfg,
            tokenizer=tokenizer,
            device=device,
            decode_mode=args.decode_mode,
            vad_mode=args.vad,
            max_chunk_sec=args.max_chunk_sec,
            overlap_sec=args.overlap_sec,
            beam_size=args.beam_size,
            ctc_weight=args.ctc_weight,
            r2l_weight=args.r2l_weight,
            lm_model=lm_model,
            lm_weight=args.lm_weight,
            max_dec_len=args.max_dec_len,
            split_channels=args.split_channels,
            batch_size=args.batch_size,
            use_tta=args.tta,
            tta_steps=args.tta_steps,
            tta_lr=args.tta_lr,
            tta_temp=args.tta_temp,
        )
        results.append(res)
        print("=" * 60)
        print(
            f"File: {res['audio']} | {res['orig_sample_rate']}Hz {res['orig_channels']}ch "
            f"({res['backend']}) | dur={res['duration']:.2f}s | RTF={res['rtf']:.4f}"
        )
        for seg in res["segments"]:
            ch_tag = f" [ch{seg['channel']}]" if "channel" in seg else ""
            print(
                f"  [{_format_ts_console(seg['start'])} -> {_format_ts_console(seg['end'])}]{ch_tag} {seg['text']}"
            )
        print(f"Full Text: {res['text']}")

    _write_outputs(
        results,
        args.output_txt or None,
        args.output_srt or None,
        args.output_json or None,
    )


if __name__ == "__main__":
    main()
