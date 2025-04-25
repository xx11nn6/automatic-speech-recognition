import os
import time
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data import BatchSampler
from torch.nn.utils.rnn import pad_sequence
from functools import lru_cache
import json
import torchaudio


class Emilia(Dataset):
    def __init__(self, data_dir, sample_rate=16000):
        self.data_dir = data_dir
        # self.tokenizer = tokenizer
        self.sample_rate = sample_rate

        # 扫描子目录
        self.files = []
        for subdir in self.data_dir.glob("ZH-B*"):
            for mp3_path in subdir.glob("*.mp3"):
                json_path = mp3_path.with_suffix(".json")
                if json_path.exists():
                    self.files.append((mp3_path, json_path))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        mp3_path, json_path = self.files[idx]
        # print(mp3_path)
        # 加载音频
        waveform, sr = torchaudio.load(mp3_path)
        # 重采样
        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)

        # 加载文本标注
        with open(json_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
            text = metadata["text"]
            duration = metadata["duration"]

        return {"audio": waveform, "text": text, "duration": duration}


def collate_fn(batch):
    """自定义collate函数处理变长音频"""
    # 分离不同数据类型
    audios = [item["audio"].squeeze(0) for item in batch]  # 去除通道维度
    texts = [item["text"] for item in batch]
    durations = [item["duration"] for item in batch]

    # 获取实际音频长度
    lengths = torch.tensor([audio.size(0) for audio in audios])

    # 对音频进行padding
    audios_padded = pad_sequence(audios, batch_first=True)

    # 恢复通道维度
    return {
        "audio": audios_padded.unsqueeze(1),  # [batch, 1, max_length]
        "lengths": lengths,
        "text": texts,
        "duration": torch.tensor(durations),
    }


# 根据长度动态规划patch_size
class DynamicBatchSampler(BatchSampler):
    def __init__(self, dataset, max_frames=160000):
        self.dataset = dataset
        self.max_frames = max_frames  # 最大总采样点数/批

    def __iter__(self):
        indices = []
        current_frames = 0
        for idx in torch.randperm(len(self.dataset)):
            audio_length = self.dataset[idx]["audio"].size(1)
            if current_frames + audio_length > self.max_frames:
                yield indices
                indices = []
                current_frames = 0
            indices.append(idx)
            current_frames += audio_length
        if len(indices) > 0:
            yield indices


if __name__ == "__main__":
    start = time.time()
    data_dir = Path("./data/Emilia-YODAS/ZH")
    sample_rate = 16000
    patch_time = 64  # 一个patch多少秒

    dataset = Emilia(data_dir=data_dir, sample_rate=sample_rate)
    end = time.time()
    print(f"duration:{end-start}")
    print(len(dataset.files))
    sample = dataset[0]
    print(sample["text"])
    print(sample["duration"])
    print(sample["audio"].shape)

    # 创建DataLoader示例
    dataloader = DataLoader(
        dataset,
        batch_sampler=DynamicBatchSampler(dataset, max_frames=patch_time * sample_rate),
        num_workers=4,
        collate_fn=collate_fn,
    )

    # 测试批次加载
    for batch in dataloader:
        print("批次音频形状:", batch["audio"].shape)  # 应为 [32, 1, max_length]
        print("音频实际长度:", batch["lengths"][:5])
        print("前5个文本:", batch["text"][:5])
        break
