"""Checkpoint averaging tool preserving integer buffers and model_config metadata."""

from __future__ import annotations

import argparse
import glob
import os
from typing import Dict

import torch


def average_checkpoints(output_path: str, checkpoint_dir: str, num_last: int = 5) -> None:
    ckpts = glob.glob(os.path.join(checkpoint_dir, "checkpoint_epoch*.pt"))
    ckpts = sorted(ckpts, key=lambda x: int(x.split("epoch")[-1].split(".")[0]))

    if not ckpts:
        raise FileNotFoundError(f"No checkpoint_epoch*.pt found in {checkpoint_dir}")

    if len(ckpts) < num_last:
        print(f"警告: 只有 {len(ckpts)} 个checkpoints，少于请求的 {num_last} 个。将全部平均。")
        use_ckpts = ckpts
    else:
        use_ckpts = ckpts[-num_last:]

    print(f"正在平均以下模型: {[os.path.basename(c) for c in use_ckpts]}")

    avg_state_dict: Dict[str, torch.Tensor] = {}
    float_keys = set()
    orig_dtypes: Dict[str, torch.dtype] = {}
    last_ckpt_meta: dict = {}
    cnt = 0

    for path in use_ckpts:
        print(f"Loading {path}...")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        state_dict = checkpoint["model_state_dict"]
        last_ckpt_meta = checkpoint

        if cnt == 0:
            for k, v in state_dict.items():
                orig_dtypes[k] = v.dtype
                if v.is_floating_point():
                    float_keys.add(k)
                    avg_state_dict[k] = v.clone().to(torch.float64)
                else:
                    avg_state_dict[k] = v.clone()
        else:
            for k, v in state_dict.items():
                if k in float_keys:
                    avg_state_dict[k] += v.to(torch.float64)
                else:
                    avg_state_dict[k] = v.clone()
        cnt += 1

    for k in float_keys:
        avg_state_dict[k] = (avg_state_dict[k] / float(cnt)).to(orig_dtypes[k])

    payload = {
        "model_state_dict": avg_state_dict,
        "epoch": "averaged",
    }
    if "model_config" in last_ckpt_meta:
        payload["model_config"] = last_ckpt_meta["model_config"]
    if "tokenizer_path" in last_ckpt_meta:
        payload["tokenizer_path"] = last_ckpt_meta["tokenizer_path"]

    torch.save(payload, output_path)
    print(f"平均模型已保存至: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Average last N checkpoints")
    parser.add_argument("--dir", type=str, default="./ckpts", help="Checkpoint directory")
    parser.add_argument("--last", type=int, default=10, help="Number of last checkpoints to average")
    parser.add_argument("--out", type=str, default="./ckpts/avg_model.pt", help="Output path")
    args = parser.parse_args()

    average_checkpoints(args.out, args.dir, args.last)
