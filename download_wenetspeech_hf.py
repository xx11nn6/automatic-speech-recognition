"""Resumable Hugging Face downloader & FLAC converter for WenetSpeech-M (~1,000h) + Eval sets."""

from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import shutil
import stat
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests
import soundfile as sf
import torch
import torchaudio

from text_norm import is_valid_sample, normalize_text

REPO_ID = "wenet-e2e/wenetspeech"
DEFAULT_HF_ENDPOINT = "https://huggingface.co"

SPLIT_TOTAL_SHARDS = {
    "DEV_fixed": 2,
    "TEST_NET": 3,
    "TEST_MEETING": 1,
    "L_fixed": 1463,
}

SPLIT_TO_MANIFEST_NAME = {
    "L_fixed": "wenetspeech_train.jsonl",
    "DEV_fixed": "wenetspeech_val.jsonl",
    "TEST_NET": "wenetspeech_test_net.jsonl",
    "TEST_MEETING": "wenetspeech_test_meeting.jsonl",
}


def _get_hf_token() -> str:
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    if env_tok:
        return env_tok
    tok_file = Path.home() / ".cache" / "huggingface" / "token"
    if tok_file.exists():
        tok = tok_file.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    raise RuntimeError(
        "Hugging Face token not found. Run `hf auth login` or set HF_TOKEN."
    )


def _rmtree_force(path: Path) -> None:
    if not path.exists():
        return

    def _on_err(func, p, exc_info):
        try:
            os.chmod(p, stat.S_IWRITE)
            func(p)
        except Exception:
            pass

    shutil.rmtree(path, onerror=_on_err)


def _select_shard_indices(split: str, num_train_shards: int) -> List[int]:
    total = SPLIT_TOTAL_SHARDS[split]
    if split != "L_fixed":
        return list(range(total))
    if num_train_shards <= 0:
        return []
    if num_train_shards == 1:
        return [0]
    if num_train_shards >= total:
        return list(range(total))
    return [
        int(round(i * (total - 1) / (num_train_shards - 1)))
        for i in range(num_train_shards)
    ]


def _download_file_resumable(
    url: str,
    dest_path: Path,
    token: str,
    retries: int = 5,
    chunk_size: int = 4 * 1024 * 1024,
) -> int:
    """Download URL to dest_path with HTTP Range resume and retry."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return dest_path.stat().st_size

    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    last_err: Optional[Exception] = None

    for attempt in range(retries + 1):
        try:
            existing = part_path.stat().st_size if part_path.exists() else 0
            headers = {"Authorization": f"Bearer {token}"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"

            with requests.get(
                url, headers=headers, stream=True, timeout=(20, 60)
            ) as resp:
                if resp.status_code == 416:
                    # Range unsatisfiable (already complete)
                    part_path.replace(dest_path)
                    return dest_path.stat().st_size
                resp.raise_for_status()

                if resp.status_code == 206:
                    mode = "ab"
                    content_range = resp.headers.get("Content-Range", "")
                    total_bytes = (
                        int(content_range.split("/")[-1])
                        if "/" in content_range and content_range.split("/")[-1].isdigit()
                        else existing + int(resp.headers.get("Content-Length", 0))
                    )
                else:
                    mode = "wb"
                    existing = 0
                    total_bytes = int(resp.headers.get("Content-Length", 0))

                written = existing
                with open(part_path, mode) as f:
                    for chunk in resp.iter_content(chunk_size=chunk_size):
                        if chunk:
                            f.write(chunk)
                            written += len(chunk)

                if total_bytes > 0 and written < total_bytes:
                    raise IOError(
                        f"Incomplete stream ({written}/{total_bytes} bytes)"
                    )

            part_path.replace(dest_path)
            return dest_path.stat().st_size
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                wait_s = min(60, 3 * (2 ** attempt))
                print(
                    f"  [Retry {attempt + 1}/{retries}] {dest_path.name}: {exc}. "
                    f"Retrying in {wait_s}s..."
                )
                time.sleep(wait_s)

    raise RuntimeError(f"Failed downloading {url}: {last_err}")


def _download_shard_files(
    endpoint: str,
    token: str,
    split: str,
    shard_idx: int,
    tmp_local: Path,
    retries: int,
) -> Tuple[Path, Path]:
    jsonl_rel = f"data/cuts_{split}.{shard_idx:08d}.jsonl.gz"
    tar_rel = f"data/cuts_{split}.{shard_idx:08d}.tar.gz"
    base = endpoint.rstrip("/") + f"/datasets/{REPO_ID}/resolve/main/"

    jsonl_path = tmp_local / jsonl_rel
    tar_path = tmp_local / tar_rel
    _download_file_resumable(base + jsonl_rel, jsonl_path, token, retries=retries)
    _download_file_resumable(base + tar_rel, tar_path, token, retries=retries)
    return jsonl_path, tar_path


def _load_cut_metadata(jsonl_gz_path: Path) -> Dict[str, dict]:
    meta: Dict[str, dict] = {}
    with gzip.open(jsonl_gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            meta[str(item["id"])] = item
    return meta


def _process_shard(
    split: str,
    shard_idx: int,
    jsonl_path: Path,
    tar_path: Path,
    out_dir: Path,
    shard_manifest_path: Path,
    keep_punc: bool,
) -> Tuple[int, float, int]:
    meta_dict = _load_cut_metadata(jsonl_path)
    flac_dir = out_dir / split / f"{shard_idx:08d}"
    flac_dir.mkdir(parents=True, exist_ok=True)
    shard_manifest_path.parent.mkdir(parents=True, exist_ok=True)

    is_train = split == "L_fixed"
    kept = 0
    dropped = 0
    total_dur = 0.0
    tmp_manifest = shard_manifest_path.with_suffix(".jsonl.tmp")

    with (
        tarfile.open(tar_path, "r:gz") as tar,
        open(tmp_manifest, "w", encoding="utf-8", newline="\n") as mf,
    ):
        for member in tar:
            if not member.isfile():
                continue
            name_lower = member.name.lower()
            if not name_lower.endswith((".wav", ".flac", ".opus", ".mp3")):
                continue

            utt_id = Path(member.name).stem
            cut = meta_dict.get(utt_id)
            if cut is None:
                dropped += 1
                continue

            sups = cut.get("supervisions") or []
            if not sups:
                dropped += 1
                continue
            raw_text = str(sups[0].get("text", "")).strip()
            dur = float(cut.get("duration", 0.0))
            rec_id = str(sups[0].get("recording_id", utt_id))
            speaker = f"ws_{rec_id}"

            norm_text = normalize_text(raw_text, keep_punc=keep_punc)
            if is_train:
                ok, _ = is_valid_sample(
                    norm_text, dur, min_dur=0.5, max_dur=25.0
                )
                if not ok:
                    dropped += 1
                    continue
            else:
                if not norm_text or dur <= 0.1:
                    dropped += 1
                    continue

            f_obj = tar.extractfile(member)
            if f_obj is None:
                dropped += 1
                continue
            raw_bytes = f_obj.read()
            if not raw_bytes:
                dropped += 1
                continue

            try:
                audio_np, sr = sf.read(
                    io.BytesIO(raw_bytes), dtype="float32", always_2d=True
                )
            except Exception:
                dropped += 1
                continue

            if audio_np.shape[0] == 0:
                dropped += 1
                continue
            mono = audio_np.mean(axis=1) if audio_np.shape[1] > 1 else audio_np[:, 0]

            if sr != 16000:
                t_wav = torch.from_numpy(np.ascontiguousarray(mono)).unsqueeze(0)
                mono = (
                    torchaudio.functional.resample(t_wav, sr, 16000)
                    .squeeze(0)
                    .numpy()
                )

            flac_path = flac_dir / f"{utt_id}.flac"
            sf.write(
                str(flac_path),
                mono,
                16000,
                subtype="PCM_16",
                format="FLAC",
            )

            rec = {
                "audio": flac_path.as_posix(),
                "text": norm_text,
                "duration": round(dur, 4),
                "dataset": "wenetspeech",
                "speaker": speaker,
                "orig_text": raw_text,
            }
            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1
            total_dur += dur

    tmp_manifest.replace(shard_manifest_path)
    return kept, total_dur, dropped


def merge_split_manifests(
    split: str, out_dir: Path, manifest_dir: Path
) -> Tuple[int, float]:
    shard_dir = out_dir / "_shard_manifests"
    done_dir = out_dir / "_done"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    out_path = manifest_dir / SPLIT_TO_MANIFEST_NAME[split]
    tmp_out = out_path.with_suffix(".jsonl.tmp")

    shard_files = sorted(shard_dir.glob(f"{split}_*.jsonl"))
    total_count = 0
    total_sec = 0.0

    with open(tmp_out, "w", encoding="utf-8", newline="\n") as wf:
        for sf_path in shard_files:
            shard_tag = sf_path.stem
            if not (done_dir / f"{shard_tag}.done").exists():
                continue
            with open(sf_path, "r", encoding="utf-8") as rf:
                for line in rf:
                    line_s = line.strip()
                    if not line_s:
                        continue
                    rec = json.loads(line_s)
                    total_sec += float(rec.get("duration", 0.0))
                    total_count += 1
                    wf.write(line_s + "\n")

    tmp_out.replace(out_path)
    return total_count, total_sec / 3600.0


def _run_one_shard(
    split: str,
    shard_idx: int,
    endpoint: str,
    token: str,
    out_dir: Path,
    done_dir: Path,
    shard_manifest_dir: Path,
    tmp_root: Path,
    keep_punc: bool,
    retries: int,
) -> Tuple[int, int, float, int, float, float]:
    done_flag = done_dir / f"{split}_{shard_idx:08d}.done"
    shard_mf = shard_manifest_dir / f"{split}_{shard_idx:08d}.jsonl"
    tmp_local = tmp_root / f"{split}_{shard_idx:08d}"
    t0 = time.perf_counter()
    try:
        tmp_local.mkdir(parents=True, exist_ok=True)
        jsonl_p, tar_p = _download_shard_files(
            endpoint=endpoint,
            token=token,
            split=split,
            shard_idx=shard_idx,
            tmp_local=tmp_local,
            retries=retries,
        )
        dl_mb = (jsonl_p.stat().st_size + tar_p.stat().st_size) / 1e6
        t_dl = time.perf_counter() - t0
        kept, dur_s, dropped = _process_shard(
            split=split,
            shard_idx=shard_idx,
            jsonl_path=jsonl_p,
            tar_path=tar_p,
            out_dir=out_dir,
            shard_manifest_path=shard_mf,
            keep_punc=keep_punc,
        )
        done_flag.write_text(
            f"kept={kept} hours={dur_s/3600:.3f}\n", encoding="utf-8"
        )
    finally:
        _rmtree_force(tmp_local)

    elapsed = time.perf_counter() - t0
    speed_mbps = dl_mb / max(t_dl, 1e-3)
    return shard_idx, kept, dur_s, dropped, dl_mb, speed_mbps, elapsed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download WenetSpeech-M (~1,000h) + Eval sets from HF as 16kHz FLAC."
    )
    parser.add_argument("--out-dir", type=str, default="./data/wenetspeech")
    parser.add_argument("--manifest-dir", type=str, default="./data/manifests")
    parser.add_argument(
        "--num-train-shards",
        type=int,
        default=150,
        help="Number of evenly spaced L_fixed shards to download (150 ≈ 1,000h M-scale).",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["DEV_fixed", "TEST_NET", "TEST_MEETING", "L_fixed"],
        choices=["DEV_fixed", "TEST_NET", "TEST_MEETING", "L_fixed"],
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--min-free-gb", type=float, default=20.0)
    parser.add_argument("--keep-punc", action="store_true")
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--hf-endpoint", type=str, default=DEFAULT_HF_ENDPOINT)
    args = parser.parse_args()

    token = _get_hf_token()
    out_dir = Path(args.out_dir)
    manifest_dir = Path(args.manifest_dir)
    done_dir = out_dir / "_done"
    shard_manifest_dir = out_dir / "_shard_manifests"
    tmp_root = out_dir / "_tmp"

    out_dir.mkdir(parents=True, exist_ok=True)
    done_dir.mkdir(parents=True, exist_ok=True)
    shard_manifest_dir.mkdir(parents=True, exist_ok=True)
    _rmtree_force(tmp_root)

    for split in args.splits:
        indices = _select_shard_indices(split, args.num_train_shards)
        if not indices:
            continue

        pending = []
        for idx in indices:
            done_flag = done_dir / f"{split}_{idx:08d}.done"
            shard_mf = shard_manifest_dir / f"{split}_{idx:08d}.jsonl"
            if not (done_flag.exists() and shard_mf.exists()):
                pending.append(idx)

        print(
            f"=== Split [{split}]: {len(indices)} total, "
            f"{len(indices) - len(pending)} already done, {len(pending)} pending ==="
        )

        if pending:
            workers = max(1, min(args.workers, len(pending)))
            completed_since_merge = 0
            idx_iter = iter(pending)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                in_flight = {}
                for _ in range(workers):
                    s_idx = next(idx_iter, None)
                    if s_idx is None:
                        break
                    free_gb = shutil.disk_usage(out_dir).free / 1e9
                    if free_gb < args.min_free_gb:
                        print(f"WARNING: Free space {free_gb:.1f}GB < {args.min_free_gb}GB, stopping.")
                        break
                    fut = pool.submit(
                        _run_one_shard,
                        split,
                        s_idx,
                        args.hf_endpoint,
                        token,
                        out_dir,
                        done_dir,
                        shard_manifest_dir,
                        tmp_root,
                        args.keep_punc,
                        args.retries,
                    )
                    in_flight[fut] = s_idx

                while in_flight:
                    done_futs = [f for f in as_completed(in_flight)]
                    for fut in done_futs:
                        s_idx = in_flight.pop(fut)
                        _, kept, dur_s, dropped, dl_mb, speed_mbps, elapsed = fut.result()
                        completed_since_merge += 1
                        free_now = shutil.disk_usage(out_dir).free / 1e9
                        print(
                            f"[{split}] Shard {s_idx:08d} done: kept={kept} (dropped={dropped}), "
                            f"+{dur_s/3600:.2f}h | {dl_mb:.0f}MB @ {speed_mbps:.1f}MB/s | "
                            f"total={elapsed:.1f}s | free={free_now:.1f}GB",
                            flush=True,
                        )
                        if split == "L_fixed" and completed_since_merge % 5 == 0:
                            n_cnt, hrs = merge_split_manifests(split, out_dir, manifest_dir)
                            print(
                                f"  -> Updated {SPLIT_TO_MANIFEST_NAME[split]}: "
                                f"{n_cnt} samples ({hrs:.2f}h)",
                                flush=True,
                            )

                        next_idx = next(idx_iter, None)
                        if next_idx is not None:
                            free_gb = shutil.disk_usage(out_dir).free / 1e9
                            if free_gb < args.min_free_gb:
                                print(
                                    f"WARNING: Free space {free_gb:.1f}GB < {args.min_free_gb}GB, "
                                    "draining in-flight tasks and stopping."
                                )
                            else:
                                nfut = pool.submit(
                                    _run_one_shard,
                                    split,
                                    next_idx,
                                    args.hf_endpoint,
                                    token,
                                    out_dir,
                                    done_dir,
                                    shard_manifest_dir,
                                    tmp_root,
                                    args.keep_punc,
                                    args.retries,
                                )
                                in_flight[nfut] = next_idx
                        break

        n_cnt, hrs = merge_split_manifests(split, out_dir, manifest_dir)
        print(
            f"=== Finished [{split}]: {n_cnt} samples, {hrs:.2f}h -> "
            f"{manifest_dir / SPLIT_TO_MANIFEST_NAME[split]} ==="
        )

    _rmtree_force(tmp_root)


if __name__ == "__main__":
    main()
