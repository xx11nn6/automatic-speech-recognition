"""Shared ASR utilities (CER calculation and cached greedy decoding)."""

from __future__ import annotations

import torch

from text_norm import edit_distance_seq, normalize_text


def cer(ref: str, hyp: str) -> float:
    """Compute normalized Character Error Rate for a single utterance."""
    ref_chars = list(normalize_text(ref, keep_punc=False).replace(" ", ""))
    hyp_chars = list(normalize_text(hyp, keep_punc=False).replace(" ", ""))
    dist = edit_distance_seq(ref_chars, hyp_chars)
    return float(dist) / float(max(1, len(ref_chars)))


@torch.no_grad()
def greedy_decode(
    model,
    audio,
    lengths,
    tokenizer,
    max_len: int = 100,
    temperature: float = 0.0,
    repetition_penalty: float = 1.0,
):
    """Cached-encoder attention greedy decode (kept for benchmark_model.py compatibility)."""
    if hasattr(model, "module"):
        model = model.module

    device = audio.device
    model.eval()
    batch_size = audio.size(0)

    bos_id = tokenizer.bos_id() if hasattr(tokenizer, "bos_id") and callable(tokenizer.bos_id) else getattr(tokenizer, "bos_id", 2)
    eos_id = tokenizer.eos_id() if hasattr(tokenizer, "eos_id") and callable(tokenizer.eos_id) else getattr(tokenizer, "eos_id", 3)

    ys = torch.full((batch_size, 1), bos_id, dtype=torch.long, device=device)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

    encoder_out, encoder_lens = model.get_encoder_output(audio, lengths)

    for _ in range(max_len):
        max_label_len = ys.size(1)
        dec_mask = model.get_subsequent_mask(batch_size, max_label_len, device)
        dec_enc_mask = model.get_enc_dec_mask(
            batch_size, encoder_out.size(1), encoder_lens, max_label_len, device
        )

        logits = model.get_logits(encoder_out, ys, dec_mask, dec_enc_mask)
        current_logits = logits[:, -1, :].clone()

        if repetition_penalty != 1.0:
            for i in range(batch_size):
                for token_id in set(ys[i].tolist()):
                    if current_logits[i, token_id] < 0:
                        current_logits[i, token_id] *= repetition_penalty
                    else:
                        current_logits[i, token_id] /= repetition_penalty

        current_logits[finished, :] = float("-inf")
        current_logits[finished, eos_id] = 0.0

        next_token = current_logits.argmax(-1)
        ys = torch.cat([ys, next_token.unsqueeze(1)], dim=1)
        finished = finished | (next_token == eos_id)

        if finished.all():
            break

    return ys[:, 1:]
