"""ASR evaluation script supporting unified manifests and legacy datasets with micro-CER."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataloader import (
    AishellDataset,
    BucketDynamicBatchSampler,
    Emilia,
    UnifiedManifestDataset,
    collate_fn,
)
from infer import decode_batch, load_model_from_checkpoint
from text_norm import compute_micro_cer
from tokenizer_utils import load_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Chinese ASR checkpoint")
    parser.add_argument("--checkpoint", type=str, default="./ckpts/best_model.pt")
    parser.add_argument("--tokenizer", type=str, default="./tokenizer/chinese.model")
    parser.add_argument("--manifest", nargs="+", default=None, help="Unified JSONL test manifest(s)")
    parser.add_argument("--data", type=str, default="aishell", choices=["aishell", "emilia"])
    parser.add_argument(
        "--decode-mode",
        type=str,
        default="ctc_rescore",
        choices=["ctc_rescore", "ctc_greedy", "att_greedy"],
    )
    parser.add_argument("--beam-size", type=int, default=10)
    parser.add_argument("--ctc-weight", type=float, default=0.3)
    parser.add_argument("--max-batch-sec", type=float, default=60.0)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer(args.tokenizer)
    model, _ = load_model_from_checkpoint(args.checkpoint, device)

    sample_rate = 16000
    if args.manifest:
        test_set = UnifiedManifestDataset(
            args.manifest, sample_rate=sample_rate, normalize_rms=True
        )
    elif args.data == "aishell":
        test_json = Path("./data/data_aishell/test.json")
        if not test_json.exists():
            raise FileNotFoundError(
                f"{test_json} not found. Run pre_processing.py --data aishell first."
            )
        test_set = AishellDataset(test_json, sample_rate=sample_rate)
    else:
        data_dir = Path("./data/Emilia-YODAS/ZH")
        _, _, test_files = Emilia.split_dataset(data_dir, seed=42)
        test_set = Emilia(data_dir=data_dir, sample_rate=sample_rate, files=test_files)

    test_sampler = BucketDynamicBatchSampler(
        test_set,
        max_frames=int(args.max_batch_sec * sample_rate),
        bucket_size=256,
        shuffle=False,
        temperature_alpha=None,
    )
    test_loader = DataLoader(
        test_set,
        batch_sampler=test_sampler,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )

    all_refs: List[str] = []
    all_hyps: List[str] = []
    domain_refs: Dict[str, List[str]] = defaultdict(list)
    domain_hyps: Dict[str, List[str]] = defaultdict(list)

    for b_idx, batch in enumerate(tqdm(test_loader, desc="Evaluating"), start=1):
        if args.max_batches is not None and b_idx > args.max_batches:
            break
        audio = batch["audio"].to(device)
        lengths = batch["lengths"].to(device)
        hyps = decode_batch(
            model=model,
            waveforms=audio,
            lengths=lengths,
            tokenizer=tokenizer,
            decode_mode=args.decode_mode,
            beam_size=args.beam_size,
            ctc_weight=args.ctc_weight,
        )
        refs = batch["text"]
        datasets = batch.get("dataset", [args.data] * len(refs))

        for ref, hyp, ds in zip(refs, hyps, datasets):
            all_refs.append(ref)
            all_hyps.append(hyp)
            domain_refs[str(ds)].append(ref)
            domain_hyps[str(ds)].append(hyp)
            if not args.quiet:
                utt_cer, _, _ = compute_micro_cer([ref], [hyp])
                print(f"[{ds}] 原文: {ref}\n[{ds}] 预测: {hyp}\nCER: {utt_cer:.3f}\n")

    overall_cer, total_edits, total_chars = compute_micro_cer(all_refs, all_hyps)
    print("=" * 50)
    print(
        f"Overall Micro-CER: {overall_cer * 100:.2f}% "
        f"({total_edits}/{total_chars} chars) | Accuracy: {max(0.0, 1.0 - overall_cer) * 100:.2f}%"
    )
    for ds in sorted(domain_refs.keys()):
        d_cer, d_edits, d_chars = compute_micro_cer(domain_refs[ds], domain_hyps[ds])
        print(f"  - {ds}: Micro-CER = {d_cer * 100:.2f}% ({d_edits}/{d_chars})")


if __name__ == "__main__":
    main()
