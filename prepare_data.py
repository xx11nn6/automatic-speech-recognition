"""Cross-dataset unified JSONL manifest builder with speaker-disjoint splitting."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import soundfile as sf
from tqdm import tqdm

from text_norm import is_valid_sample, normalize_text


def _get_audio_duration(path: Path) -> float:
    """Fast header-based audio duration lookup with fallback."""
    try:
        info = sf.info(str(path))
        return float(info.duration)
    except Exception:
        try:
            import torchaudio

            info = torchaudio.info(str(path))
            return float(info.num_frames) / float(max(1, info.sample_rate))
        except Exception:
            return 0.0


def split_by_speaker(
    records: List[dict],
    train_ratio: float = 0.90,
    val_ratio: float = 0.05,
    test_ratio: float = 0.05,
    seed: int = 42,
) -> Tuple[List[dict], List[dict], List[dict]]:
    """Split records into train/val/test with zero speaker overlap."""
    by_spk: Dict[str, List[dict]] = defaultdict(list)
    for r in records:
        by_spk[r["speaker"]].append(r)

    speakers = sorted(by_spk.keys())
    rng = random.Random(seed)
    rng.shuffle(speakers)

    n_spk = len(speakers)
    if n_spk <= 2:
        return records, [], []

    n_train = max(1, int(round(n_spk * train_ratio)))
    n_val = max(1, int(round(n_spk * val_ratio))) if val_ratio > 0 else 0
    if n_train + n_val >= n_spk:
        n_train = max(1, n_spk - 2)
        n_val = 1

    train_spk = set(speakers[:n_train])
    val_spk = set(speakers[n_train : n_train + n_val])

    train_recs, val_recs, test_recs = [], [], []
    for spk, items in by_spk.items():
        if spk in train_spk:
            train_recs.extend(items)
        elif spk in val_spk:
            val_recs.extend(items)
        else:
            test_recs.extend(items)
    return train_recs, val_recs, test_recs


def _write_jsonl(records: Iterable[dict], out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            count += 1
    return count


def _make_record(
    audio_path: Path,
    raw_text: str,
    duration: float,
    dataset: str,
    speaker: str,
    keep_punc: bool,
    min_dur: float,
    max_dur: float,
    drop_stats: Counter,
) -> Optional[dict]:
    norm_text = normalize_text(raw_text, keep_punc=keep_punc)
    ok, reason = is_valid_sample(
        norm_text, duration, min_dur=min_dur, max_dur=max_dur
    )
    if not ok:
        drop_stats[reason] += 1
        return None
    return {
        "audio": audio_path.as_posix(),
        "text": norm_text,
        "duration": round(float(duration), 4),
        "dataset": dataset,
        "speaker": speaker,
        "orig_text": raw_text.strip(),
    }


def prepare_aishell(
    data_dir: Path,
    keep_punc: bool,
    min_dur: float,
    max_dur: float,
    max_samples: Optional[int],
) -> Dict[str, List[dict]]:
    """Prepare AISHELL-1 train/val/test preserving official speaker splits."""
    splits_map = {"train": "train", "dev": "val", "test": "test"}
    transcript_file = data_dir / "transcript" / "aishell_transcript_v0.8.txt"
    transcripts: Dict[str, str] = {}
    if transcript_file.exists():
        with open(transcript_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split(maxsplit=1)
                if len(parts) == 2:
                    transcripts[parts[0]] = parts[1].replace(" ", "")

    out: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}
    drop_stats: Counter = Counter()

    for src_split, dst_split in splits_map.items():
        cached_json = data_dir / f"{src_split}.json"
        items: List[Tuple[Path, str, Optional[float]]] = []
        if cached_json.exists():
            with open(cached_json, "r", encoding="utf-8") as f:
                raw = json.load(f)
            for row in raw:
                items.append(
                    (
                        Path(row["audio_filepath"].replace("\\", "/")),
                        row["text"],
                        row.get("duration"),
                    )
                )
        else:
            wav_root = data_dir / "wav" / src_split
            for wav_p in sorted(wav_root.rglob("*.wav")):
                fid = wav_p.stem
                if fid in transcripts:
                    items.append((wav_p, transcripts[fid], None))

        if max_samples is not None:
            items = items[:max_samples]

        for wav_p, raw_txt, dur in tqdm(items, desc=f"[aishell/{src_split}]"):
            if dur is None:
                dur = _get_audio_duration(wav_p)
            spk = f"aishell_{wav_p.parent.name}"
            rec = _make_record(
                wav_p,
                raw_txt,
                float(dur),
                "aishell",
                spk,
                keep_punc,
                min_dur,
                max_dur,
                drop_stats,
            )
            if rec is not None:
                out[dst_split].append(rec)

    if drop_stats:
        print(f"[aishell] Dropped samples: {dict(drop_stats)}")
    return out


def prepare_stcmds(
    data_dir: Path,
    keep_punc: bool,
    min_dur: float,
    max_dur: float,
    max_samples: Optional[int],
    seed: int,
) -> Dict[str, List[dict]]:
    """Prepare ST-CMDS-20170001_1-OS with speaker-disjoint splits."""
    wav_files = sorted(data_dir.glob("*.wav"))
    if max_samples is not None:
        wav_files = wav_files[:max_samples]

    records: List[dict] = []
    drop_stats: Counter = Counter()
    spk_re = re.compile(r"(P\d+)")

    for wav_p in tqdm(wav_files, desc="[stcmds]"):
        txt_p = wav_p.with_suffix(".txt")
        if not txt_p.exists():
            drop_stats["missing_txt"] += 1
            continue
        raw_txt = txt_p.read_text(encoding="utf-8", errors="ignore").strip()

        m = spk_re.search(wav_p.stem)
        spk_code = m.group(1) if m else wav_p.stem
        meta_p = wav_p.with_suffix(".metadata")
        if meta_p.exists():
            for line in meta_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("SCD "):
                    val = line[4:].strip()
                    if val:
                        spk_code = val
                    break

        dur = _get_audio_duration(wav_p)
        rec = _make_record(
            wav_p,
            raw_txt,
            dur,
            "stcmds",
            f"stcmds_{spk_code}",
            keep_punc,
            min_dur,
            max_dur,
            drop_stats,
        )
        if rec is not None:
            records.append(rec)

    if drop_stats:
        print(f"[stcmds] Dropped samples: {dict(drop_stats)}")
    tr, va, te = split_by_speaker(records, 0.90, 0.05, 0.05, seed=seed)
    return {"train": tr, "val": va, "test": te}


def prepare_emilia(
    data_dir: Path,
    keep_punc: bool,
    min_dur: float,
    max_dur: float,
    min_dnsmos: float,
    max_samples: Optional[int],
    seed: int,
) -> Dict[str, List[dict]]:
    """Prepare Emilia-YODAS/ZH with DNSMOS filtering and speaker-disjoint splits."""
    pairs: List[Tuple[Path, Path]] = []
    for subdir in sorted(data_dir.glob("ZH-B*")):
        for mp3_p in sorted(subdir.glob("*.mp3")):
            json_p = mp3_p.with_suffix(".json")
            if json_p.exists():
                pairs.append((mp3_p, json_p))
            if max_samples is not None and len(pairs) >= max_samples:
                break
        if max_samples is not None and len(pairs) >= max_samples:
            break

    records: List[dict] = []
    drop_stats: Counter = Counter()

    for mp3_p, json_p in tqdm(pairs, desc="[emilia]"):
        try:
            meta = json.loads(json_p.read_text(encoding="utf-8"))
        except Exception:
            drop_stats["bad_json"] += 1
            continue

        dnsmos = meta.get("dnsmos")
        if dnsmos is not None and float(dnsmos) < min_dnsmos:
            drop_stats["low_dnsmos"] += 1
            continue

        raw_txt = str(meta.get("text", ""))
        dur = float(meta.get("duration", 0.0))
        spk_raw = str(meta.get("speaker", "")).strip()
        if not spk_raw:
            spk_raw = mp3_p.stem.rsplit("_W", 1)[0]

        rec = _make_record(
            mp3_p,
            raw_txt,
            dur,
            "emilia",
            f"emilia_{spk_raw}",
            keep_punc,
            min_dur,
            max_dur,
            drop_stats,
        )
        if rec is not None:
            records.append(rec)

    if drop_stats:
        print(f"[emilia] Dropped samples: {dict(drop_stats)}")
    tr, va, te = split_by_speaker(records, 0.90, 0.05, 0.05, seed=seed)
    return {"train": tr, "val": va, "test": te}


def prepare_ramc(
    data_dir: Path,
    keep_punc: bool,
    min_dur: float,
    max_dur: float,
    max_samples: Optional[int],
    seed: int,
) -> Dict[str, List[dict]]:
    """Prepare MagicData-RAMC conversational corpus (MDT2021S003 layout)."""
    drop_stats: Counter = Counter()
    out: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}

    mdt_dir = data_dir / "MDT2021S003"
    if not (mdt_dir / "TXT").exists() and (data_dir / "TXT").exists():
        mdt_dir = data_dir

    wav_dir = mdt_dir / "WAV"
    txt_dir = mdt_dir / "TXT"
    part_dir = data_dir / "DataPartition"

    split_items: List[Tuple[str, str]] = []
    use_official_partition = all(
        (part_dir / f"{s}.tsv").exists() for s in ("train", "dev", "test")
    )
    if use_official_partition:
        part_map = {"train": "train", "dev": "val", "test": "test"}
        for src_sp, dst_sp in part_map.items():
            tsv_p = part_dir / f"{src_sp}.tsv"
            for line in tsv_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if not line:
                    continue
                fname = line.split("\t")[0].strip()
                if not fname.lower().endswith(".wav"):
                    continue
                split_items.append((dst_sp, Path(fname).name))
    else:
        for txt_p in sorted(txt_dir.glob("*.txt")):
            split_items.append(("all", txt_p.with_suffix(".wav").name))

    ts_re = re.compile(r"^\[([0-9.]+),([0-9.]+)\]$")
    tag_re = re.compile(r"\[[^\]]+\]")
    all_records: List[dict] = []
    emitted = 0

    for dst_sp, wav_name in tqdm(split_items, desc="[ramc]"):
        wav_p = wav_dir / wav_name
        txt_p = txt_dir / Path(wav_name).with_suffix(".txt").name
        if not wav_p.exists() or not txt_p.exists():
            drop_stats["missing_file"] += 1
            continue

        lines = txt_p.read_text(encoding="utf-8", errors="ignore").splitlines()
        for line in lines:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 4:
                drop_stats["bad_line"] += 1
                continue

            m = ts_re.match(parts[0].strip())
            if not m:
                drop_stats["bad_timestamp"] += 1
                continue
            t0 = float(m.group(1))
            t1 = float(m.group(2))
            dur = t1 - t0

            spk_id = parts[1].strip()
            raw_txt = parts[3].strip()
            if spk_id == "G00000000" and not raw_txt:
                drop_stats["empty_spk0"] += 1
                continue
            if tag_re.search(raw_txt):
                drop_stats["ramc_tag"] += 1
                continue

            rec = _make_record(
                wav_p,
                raw_txt,
                dur,
                "ramc",
                f"ramc_{spk_id}",
                keep_punc,
                min_dur,
                max_dur,
                drop_stats,
            )
            if rec is not None:
                rec["offset"] = round(t0, 4)
                if use_official_partition:
                    out[dst_sp].append(rec)
                else:
                    all_records.append(rec)
                emitted += 1
                if max_samples is not None and emitted >= max_samples:
                    break
        if max_samples is not None and emitted >= max_samples:
            break

    if drop_stats:
        print(f"[ramc] Dropped segments: {dict(drop_stats)}")
    if not use_official_partition:
        tr, va, te = split_by_speaker(all_records, 0.90, 0.05, 0.05, seed=seed)
        return {"train": tr, "val": va, "test": te}
    return out


def prepare_wenetspeech(
    data_dir: Path,
    keep_punc: bool,
    min_dur: float,
    max_dur: float,
    max_samples: Optional[int],
    subset: str = "M",
) -> Dict[str, List[dict]]:
    """Prepare WenetSpeech from WenetSpeech.json (segments already split or audio-level)."""
    json_path = data_dir / "WenetSpeech.json"
    if not json_path.exists():
        raise FileNotFoundError(f"WenetSpeech.json not found under {data_dir}")

    data = json.loads(json_path.read_text(encoding="utf-8"))
    audios = data.get("audios", [])
    drop_stats: Counter = Counter()
    out: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}
    target_tag = subset.upper()

    count = 0
    for audio_entry in tqdm(audios, desc=f"[wenetspeech-{target_tag}]"):
        rel_path = audio_entry.get("path", "")
        audio_p = data_dir / rel_path
        aid = str(audio_entry.get("aid", audio_p.stem))
        for seg in audio_entry.get("segments", []):
            subsets = seg.get("subsets", [])
            split_dst = "train"
            if "DEV" in subsets:
                split_dst = "val"
            elif "TEST_NET" in subsets or "TEST_MEETING" in subsets:
                split_dst = "test"
            elif target_tag not in subsets:
                continue

            if float(seg.get("confidence", 1.0)) < 0.9:
                drop_stats["low_confidence"] += 1
                continue

            dur = float(seg.get("end_time", 0.0)) - float(seg.get("begin_time", 0.0))
            rec = _make_record(
                audio_p,
                str(seg.get("text", "")),
                dur,
                "wenetspeech",
                f"ws_{aid}",
                keep_punc,
                min_dur,
                max_dur,
                drop_stats,
            )
            if rec is not None:
                rec["offset"] = float(seg.get("begin_time", 0.0))
                out[split_dst].append(rec)
                count += 1
                if max_samples is not None and count >= max_samples:
                    return out
    return out


def prepare_kespeech(
    data_dir: Path,
    keep_punc: bool,
    min_dur: float,
    max_dur: float,
    max_samples: Optional[int],
    seed: int,
) -> Dict[str, List[dict]]:
    """Prepare KeSpeech from Kaldi-style wav.scp + text + optional utt2spk."""
    wav_scp = data_dir / "wav.scp"
    text_file = data_dir / "text"
    if not wav_scp.exists() or not text_file.exists():
        raise FileNotFoundError(f"KeSpeech wav.scp or text not found under {data_dir}")

    utt2wav: Dict[str, Path] = {}
    for line in wav_scp.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2:
            p = Path(parts[1])
            utt2wav[parts[0]] = p if p.is_absolute() else (data_dir / p)

    utt2spk: Dict[str, str] = {}
    spk_file = data_dir / "utt2spk"
    if spk_file.exists():
        for line in spk_file.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split(maxsplit=1)
            if len(parts) == 2:
                utt2spk[parts[0]] = parts[1]

    records: List[dict] = []
    drop_stats: Counter = Counter()
    lines = text_file.read_text(encoding="utf-8").splitlines()
    if max_samples is not None:
        lines = lines[:max_samples]

    for line in tqdm(lines, desc="[kespeech]"):
        parts = line.strip().split(maxsplit=1)
        if len(parts) != 2:
            continue
        utt_id, raw_txt = parts
        wav_p = utt2wav.get(utt_id)
        if wav_p is None or not wav_p.exists():
            continue
        dur = _get_audio_duration(wav_p)
        spk = utt2spk.get(utt_id, utt_id.split("_")[0])
        rec = _make_record(
            wav_p,
            raw_txt,
            dur,
            "kespeech",
            f"kespeech_{spk}",
            keep_punc,
            min_dur,
            max_dur,
            drop_stats,
        )
        if rec is not None:
            records.append(rec)

    tr, va, te = split_by_speaker(records, 0.90, 0.05, 0.05, seed=seed)
    return {"train": tr, "val": va, "test": te}


def prepare_custom(
    data_dir: Path,
    keep_punc: bool,
    min_dur: float,
    max_dur: float,
    max_samples: Optional[int],
    seed: int,
) -> Dict[str, List[dict]]:
    """Prepare custom directory of audio files (.wav/.mp3/.flac/.m4a/.ogg) + .txt."""
    exts = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".opus"}
    audio_files = sorted(
        p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts
    )
    if max_samples is not None:
        audio_files = audio_files[:max_samples]

    records: List[dict] = []
    drop_stats: Counter = Counter()
    for aud_p in tqdm(audio_files, desc="[custom]"):
        txt_p = aud_p.with_suffix(".txt")
        if not txt_p.exists():
            continue
        raw_txt = txt_p.read_text(encoding="utf-8", errors="ignore").strip()
        dur = _get_audio_duration(aud_p)
        spk = f"custom_{aud_p.parent.name}"
        rec = _make_record(
            aud_p,
            raw_txt,
            dur,
            "custom",
            spk,
            keep_punc,
            min_dur,
            max_dur,
            drop_stats,
        )
        if rec is not None:
            records.append(rec)

    tr, va, te = split_by_speaker(records, 0.90, 0.05, 0.05, seed=seed)
    return {"train": tr, "val": va, "test": te}


def print_split_stats(name: str, records: List[dict]) -> None:
    if not records:
        print(f"  - {name}: 0 samples")
        return
    hours = sum(r["duration"] for r in records) / 3600.0
    speakers = len({r["speaker"] for r in records})
    datasets = Counter(r["dataset"] for r in records)
    print(
        f"  - {name}: {len(records)} samples, {hours:.2f}h, "
        f"{speakers} speakers, datasets={dict(datasets)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build unified speaker-disjoint JSONL manifests across Chinese ASR datasets."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["aishell"],
        choices=["aishell", "stcmds", "emilia", "ramc", "wenetspeech", "kespeech", "custom"],
        help="Dataset adapters to run.",
    )
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument("--out-dir", type=str, default="./data/manifests")
    parser.add_argument("--custom-dir", type=str, default="")
    parser.add_argument("--wenetspeech-subset", type=str, default="M")
    parser.add_argument("--min-dnsmos", type=float, default=3.0)
    parser.add_argument("--min-dur", type=float, default=0.5)
    parser.add_argument("--max-dur", type=float, default=25.0)
    parser.add_argument("--keep-punc", action="store_true")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Also write merged train/val/test JSONL across all prepared datasets.",
    )
    args = parser.parse_args()

    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    merged: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}

    for ds in args.datasets:
        if ds == "aishell":
            splits = prepare_aishell(
                data_root / "data_aishell",
                args.keep_punc,
                args.min_dur,
                args.max_dur,
                args.max_samples,
            )
        elif ds == "stcmds":
            splits = prepare_stcmds(
                data_root / "ST-CMDS-20170001_1-OS",
                args.keep_punc,
                args.min_dur,
                args.max_dur,
                args.max_samples,
                args.seed,
            )
        elif ds == "emilia":
            splits = prepare_emilia(
                data_root / "Emilia-YODAS" / "ZH",
                args.keep_punc,
                args.min_dur,
                args.max_dur,
                args.min_dnsmos,
                args.max_samples,
                args.seed,
            )
        elif ds == "ramc":
            splits = prepare_ramc(
                data_root / "MagicData-RAMC",
                args.keep_punc,
                args.min_dur,
                args.max_dur,
                args.max_samples,
                args.seed,
            )
        elif ds == "wenetspeech":
            splits = prepare_wenetspeech(
                data_root / "WenetSpeech",
                args.keep_punc,
                args.min_dur,
                args.max_dur,
                args.max_samples,
                subset=args.wenetspeech_subset,
            )
        elif ds == "kespeech":
            splits = prepare_kespeech(
                data_root / "KeSpeech",
                args.keep_punc,
                args.min_dur,
                max_dur=args.max_dur,
                max_samples=args.max_samples,
                seed=args.seed,
            )
        elif ds == "custom":
            cdir = Path(args.custom_dir) if args.custom_dir else (data_root / "custom")
            splits = prepare_custom(
                cdir,
                args.keep_punc,
                args.min_dur,
                args.max_dur,
                args.max_samples,
                args.seed,
            )
        else:
            continue

        print(f"Summary for [{ds}]:")
        for split_name in ("train", "val", "test"):
            recs = splits[split_name]
            out_path = out_dir / f"{ds}_{split_name}.jsonl"
            _write_jsonl(recs, out_path)
            print_split_stats(f"{ds}_{split_name}", recs)
            merged[split_name].extend(recs)

    if args.merge:
        print("Summary for [merged]:")
        for split_name in ("train", "val", "test"):
            recs = merged[split_name]
            out_path = out_dir / f"merged_{split_name}.jsonl"
            _write_jsonl(recs, out_path)
            print_split_stats(f"merged_{split_name}", recs)


if __name__ == "__main__":
    main()
