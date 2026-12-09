from array import array
import json
import os
import random
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Union

import torch
import torchaudio
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import BatchSampler, DataLoader, Dataset

from audio_io import load_audio


class AishellDataset(Dataset):
    def __init__(self, json_file, sample_rate=16000):
        self.sample_rate = sample_rate
        self.data = []
        with open(json_file, "r", encoding="utf-8") as f:
            self.data = json.load(f)
        print(f"Loaded {len(self.data)} samples from {json_file}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        audio_path = item["audio_filepath"]
        text = item["text"]

        waveform, sr = torchaudio.load(audio_path)
        if waveform.dim() == 2 and waveform.size(0) > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)

        return {"audio": waveform, "text": text, "duration": item["duration"]}

    def get_length(self, idx):
        return int(self.data[idx]["duration"] * self.sample_rate)


class Emilia(Dataset):
    def __init__(self, data_dir, sample_rate=16000, files=None):
        self.data_dir = Path(data_dir)
        self.sample_rate = sample_rate
        if files is not None:
            self.files = files
        else:
            self.files = []
            for subdir in self.data_dir.glob("ZH-B*"):
                for mp3_path in subdir.glob("*.mp3"):
                    json_path = mp3_path.with_suffix(".json")
                    if json_path.exists():
                        self.files.append((mp3_path, json_path))

        print(f"正在预读取 {len(self.files)} 个文件的长度信息...")
        self.lengths = [0] * len(self.files)

        def _read_len(idx_file):
            idx, (_, json_path) = idx_file
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                    return idx, int(meta["duration"] * self.sample_rate)
            except Exception:
                return idx, 0

        with ThreadPoolExecutor(max_workers=8) as executor:
            for idx, length in executor.map(_read_len, enumerate(self.files)):
                self.lengths[idx] = length
        print("长度信息预读取完成！")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        mp3_path, json_path = self.files[idx]
        waveform, sr = torchaudio.load(mp3_path)
        if waveform.dim() == 2 and waveform.size(0) > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)

        with open(json_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
            text = metadata["text"]
            duration = metadata["duration"]

        return {"audio": waveform, "text": text, "duration": duration}

    def get_length(self, idx):
        return self.lengths[idx]

    @staticmethod
    def split_dataset(data_dir, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42):
        """Legacy file-level split kept for compatibility; prefer prepare_data.py speaker splits."""
        data_dir = Path(data_dir)
        files = []
        for subdir in data_dir.glob("ZH-B*"):
            for mp3_path in subdir.glob("*.mp3"):
                json_path = mp3_path.with_suffix(".json")
                if json_path.exists():
                    files.append((mp3_path, json_path))
        random.seed(seed)
        files = sorted(files)
        random.shuffle(files)
        n = len(files)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        train_files = files[:n_train]
        val_files = files[n_train : n_train + n_val]
        test_files = files[n_train + n_val :]
        return train_files, val_files, test_files


class UnifiedManifestDataset(Dataset):
    """Cross-dataset manifest dataset supporting arbitrary audio formats via audio_io."""

    def __init__(
        self,
        manifest_paths: Union[str, Path, Sequence[Union[str, Path]]],
        sample_rate: int = 16000,
        normalize_rms: bool = True,
        waveform_transform=None,
    ) -> None:
        if isinstance(manifest_paths, (str, Path)):
            paths = [Path(manifest_paths)]
        else:
            paths = [Path(p) for p in manifest_paths]

        self.sample_rate = sample_rate
        self.normalize_rms = normalize_rms
        self.waveform_transform = waveform_transform

        blob_buf = bytearray()
        self._str_offsets = array("Q", [0])
        self._durations = array("f")
        self._audio_offsets = array("f")
        self._lengths = array("I")
        self._ds_names: List[str] = []
        ds_to_id: Dict[str, int] = {}
        self._ds_ids = array("H")

        for mpath in paths:
            with open(mpath, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    entry_bytes = f"{rec['audio']}\t{rec['text']}".encode("utf-8")
                    blob_buf.extend(entry_bytes)
                    self._str_offsets.append(len(blob_buf))

                    dur = float(rec["duration"])
                    self._durations.append(dur)
                    raw_off = rec.get("offset")
                    self._audio_offsets.append(
                        float(raw_off) if raw_off is not None else -1.0
                    )
                    self._lengths.append(max(1, int(round(dur * self.sample_rate))))

                    ds_name = str(rec.get("dataset", "unknown"))
                    ds_id = ds_to_id.get(ds_name)
                    if ds_id is None:
                        ds_id = len(self._ds_names)
                        ds_to_id[ds_name] = ds_id
                        self._ds_names.append(ds_name)
                    self._ds_ids.append(ds_id)

        self._blob: bytes = bytes(blob_buf)

    def __len__(self) -> int:
        return len(self._durations)

    def __getitem__(self, idx: int) -> dict:
        raw = self._blob[self._str_offsets[idx] : self._str_offsets[idx + 1]].decode(
            "utf-8"
        )
        audio_path, text = raw.split("\t", 1)
        dur = float(self._durations[idx])
        off = float(self._audio_offsets[idx])
        ds = self._ds_names[self._ds_ids[idx]]

        res = load_audio(
            audio_path,
            target_sr=self.sample_rate,
            mono=True,
            normalize_rms=self.normalize_rms,
            min_duration_sec=0.3,
            offset_sec=(off if off >= 0.0 else None),
            duration_sec=(dur if off >= 0.0 else None),
        )
        waveform = res.waveform
        if self.waveform_transform is not None:
            waveform = self.waveform_transform(waveform, self.sample_rate)

        return {
            "audio": waveform,
            "text": text,
            "duration": dur,
            "dataset": ds,
        }

    def get_length(self, idx: int) -> int:
        return int(self._lengths[idx])

    def get_dataset_indices(self) -> Dict[str, List[int]]:
        ds_map: Dict[str, List[int]] = {name: [] for name in self._ds_names}
        ds_names = self._ds_names
        for idx, ds_id in enumerate(self._ds_ids):
            ds_map[ds_names[ds_id]].append(idx)
        return ds_map


def collate_fn(batch):
    """Collate variable-length mono waveforms into padded [B, 1, T] batches."""
    audios = []
    for item in batch:
        wav = item["audio"]
        if wav.dim() == 2:
            wav = wav.squeeze(0) if wav.size(0) == 1 else wav.mean(dim=0)
        audios.append(wav)

    texts = [item["text"] for item in batch]
    durations = [float(item["duration"]) for item in batch]
    datasets = [str(item.get("dataset", "unknown")) for item in batch]

    lengths = torch.tensor([audio.size(0) for audio in audios], dtype=torch.long)
    audios_padded = pad_sequence(audios, batch_first=True)

    return {
        "audio": audios_padded.unsqueeze(1),
        "lengths": lengths,
        "text": texts,
        "duration": torch.tensor(durations, dtype=torch.float32),
        "dataset": datasets,
    }


class DynamicBatchSampler(BatchSampler):
    def __init__(self, dataset, max_frames=160000, shuffle=True):
        self.dataset = dataset
        self.max_frames = max_frames
        self.shuffle = shuffle

    def __iter__(self):
        indices = []
        current_frames = 0
        if self.shuffle:
            order = torch.randperm(len(self.dataset)).tolist()
        else:
            order = list(range(len(self.dataset)))

        for idx in order:
            audio_length = self.dataset.get_length(idx)
            if len(indices) > 0 and current_frames + audio_length > self.max_frames:
                yield indices
                indices = []
                current_frames = 0
            indices.append(idx)
            current_frames += audio_length
        if len(indices) > 0:
            yield indices

    def __len__(self):
        avg_len = 10 * self.dataset.sample_rate
        total_frames = len(self.dataset) * avg_len
        return max(1, int(total_frames // self.max_frames))


class BucketDynamicBatchSampler(BatchSampler):
    """Length-bucketed dynamic batch sampler with cross-dataset temperature sampling."""

    def __init__(
        self,
        dataset,
        max_frames: int = 160000,
        bucket_size: int = 512,
        shuffle: bool = True,
        temperature_alpha: Optional[float] = 0.7,
        dataset_weights: Optional[Dict[str, float]] = None,
        seed: int = 42,
        epoch: int = 0,
    ) -> None:
        self.dataset = dataset
        self.max_frames = int(max_frames)
        self.bucket_size = max(16, int(bucket_size))
        self.shuffle = shuffle
        self.temperature_alpha = temperature_alpha
        self.dataset_weights = dataset_weights
        self.seed = seed
        self.epoch = epoch
        self._ds_map: Optional[Dict[str, List[int]]] = None
        self._batches: List[List[int]] = []
        self._build_batches()

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self._build_batches()

    def _sample_epoch_indices(self, rng: random.Random) -> List[int]:
        n_total = len(self.dataset)
        if n_total == 0:
            return []

        if self._ds_map is None:
            self._ds_map = (
                self.dataset.get_dataset_indices()
                if hasattr(self.dataset, "get_dataset_indices")
                else {"default": list(range(n_total))}
            )
        ds_map = self._ds_map

        # Single dataset or natural uniform sampling
        if len(ds_map) <= 1 or (
            self.temperature_alpha is None and not self.dataset_weights
        ):
            order = list(range(n_total))
            if self.shuffle:
                rng.shuffle(order)
            return order

        raw_weights: Dict[str, float] = {}
        for ds_name, idxs in ds_map.items():
            if self.dataset_weights and ds_name in self.dataset_weights:
                raw_weights[ds_name] = float(self.dataset_weights[ds_name])
            else:
                total_len = sum(self.dataset.get_length(i) for i in idxs)
                alpha = 1.0 if self.temperature_alpha is None else float(self.temperature_alpha)
                raw_weights[ds_name] = max(1.0, float(total_len)) ** alpha

        weight_sum = sum(raw_weights.values())
        probs = {k: v / weight_sum for k, v in raw_weights.items()}

        sampled: List[int] = []
        for ds_name, idxs in ds_map.items():
            target_n = max(1, int(round(n_total * probs[ds_name])))
            if target_n <= len(idxs):
                pool = list(idxs)
                if self.shuffle:
                    rng.shuffle(pool)
                sampled.extend(pool[:target_n])
            else:
                # Repeat full shuffled cycles plus remainder
                full_cycles, rem = divmod(target_n, len(idxs))
                for _ in range(full_cycles):
                    pool = list(idxs)
                    if self.shuffle:
                        rng.shuffle(pool)
                    sampled.extend(pool)
                if rem > 0:
                    pool = list(idxs)
                    if self.shuffle:
                        rng.shuffle(pool)
                    sampled.extend(pool[:rem])

        if self.shuffle:
            rng.shuffle(sampled)
        return sampled

    def _build_batches(self) -> None:
        rng = random.Random(self.seed + self.epoch * 9973)
        order = self._sample_epoch_indices(rng)
        if not order:
            self._batches = []
            return

        batches: List[List[int]] = []
        for start in range(0, len(order), self.bucket_size):
            bucket = order[start : start + self.bucket_size]
            if self.shuffle:
                # Sort with slight random length jitter for batch diversity
                bucket.sort(
                    key=lambda idx: self.dataset.get_length(idx)
                    * rng.uniform(0.92, 1.08)
                )
            else:
                bucket.sort(key=lambda idx: self.dataset.get_length(idx))

            cur_batch: List[int] = []
            cur_max_len = 0
            for idx in bucket:
                L = self.dataset.get_length(idx)
                new_max = max(cur_max_len, L)
                projected_frames = new_max * (len(cur_batch) + 1)
                if cur_batch and projected_frames > self.max_frames:
                    batches.append(cur_batch)
                    cur_batch = [idx]
                    cur_max_len = L
                else:
                    cur_batch.append(idx)
                    cur_max_len = new_max
            if cur_batch:
                batches.append(cur_batch)

        if self.shuffle:
            rng.shuffle(batches)
        self._batches = batches

    def __iter__(self):
        for batch in self._batches:
            yield batch
        if self.shuffle:
            self.epoch += 1
            self._build_batches()

    def __len__(self) -> int:
        return len(self._batches)
