# 中文语音识别项目

## 项目说明

本项目是一个基于 PyTorch 的**从零训练**通用中文语音识别（ASR）工程，不依赖任何第三方预训练权重，支持多语料联合训练、真实噪声与混响增强、任意格式长短音频切分识别以及测试集评测。

核心架构（`v3`，同时向后兼容 `v2` 与 `legacy`）：

- **声学前端（`FreqSEConv2dFrontend`）**：GPU 实时 log-Mel FBank 提取、Utterance/Global CMVN、长度感知 SpecAugment（含高频电话信道丢弃模拟）以及频率挤压激励下采样卷积。
- **编码器（`UNetBranchformerEncoder`）**：基于 RoPE 旋转位置编码、SDPA FlashAttention 与 `BiasNorm` 的多尺度 U-Net E-Branchformer 结构（`25Hz -> 12.5Hz -> 6.25Hz -> 12.5Hz -> 25Hz`），结合 Self-Conditioned InterCTC 强化声学对齐。
- **双向解码与联合损失**：支持正反向（`L2R + R2L`）Transformer Decoder，联合优化 `L2R + R2L + CTC + Self-Conditioned InterCTC`。
- **配套语言模型与推理自适应**：支持从零训练字符级 `CharTransformerLM`，推理端支持 `CTC + L2R + R2L + LM` 四路联合重打分（`ctc_rescore`）以及无监督 SUTA 测试时自适应（`--tta`）。
- **多语料与在线声学增强**：统一 JSONL 清单接入 `WenetSpeech`、`AISHELL-1`、`ST-CMDS`、`MagicData-RAMC`、`Emilia-YODAS`、`KeSpeech` 及自定义数据；在线支持 `MUSAN`（按语音/音乐/噪声分档控制信噪比）、`RIRS_NOISES`（自动剔除点声源/各向同性噪声并对齐单通道主峰）、语速扰动与连续信道滤波。

## 主要文件

| 文件 | 说明 |
| --- | --- |
| `train.py` | 通用训练入口（支持 `v3` / `v2` / `legacy`、BF16/TF32、梯度累积、DDP 多卡、`--keep-last-k`） |
| `infer.py` | 通用音频/视频推理入口（支持任意采样率/声道/长音频 VAD 切分、四路重打分、`--tta`、输出 txt/srt/json） |
| `test.py` | 测试集推理与整体/分域 Micro-CER 评测（支持统一清单 `--manifest` 与旧版目录） |
| `lm.py` | 从零训练字符级 Transformer 语言模型（`CharTransformerLM`）并用于推理重打分 |
| `models.py` | `UNetBranchformerEncoder`、Conformer `Encoder`、双向 `Decoder`、RoPE 与 `Transformer` 主体 |
| `feature_extract.py` | GPU 向量化 FBank、CMVN、SpecAugment、`FreqSEConv2dFrontend`、`Conv2dSubsamplingFrontend`、`ResNetFeatureExtractor` |
| `audio_io.py` | 多后端解码、单声道折叠/分声道、重采样、响度归一化、`soundfile` 零拷贝片段读取与自适应 VAD 长音频切分 |
| `augment.py` | 在线波形域随机化增强（变速、信道 EQ、8k 带宽限制、RIRS 混响、MUSAN 加噪、增益扰动） |
| `dataloader.py` | 内存紧凑型 `UnifiedManifestDataset`、跨语料温度采样 `BucketDynamicBatchSampler` 及旧版兼容 Dataset |
| `prepare_data.py` | 统一 JSONL 清单生成脚本（按说话人/官方划分，支持 `aishell` / `stcmds` / `ramc` / `wenetspeech` / `emilia` / `kespeech` / `custom`） |
| `download_wenetspeech_hf.py` | 从 Hugging Face 流式分片下载 WenetSpeech 并解压为 16 kHz 单声道 FLAC |
| `text_norm.py` | 繁简转换、中英数文本归一化、样本质量过滤与 Micro-CER 计算 |
| `tokenizer_utils.py` | 统一分词接口（`CharTokenizer` / `SentencePieceTokenizer`）及合并字表构建 CLI |
| `avg_checkpoints.py` | 最近 N 个 checkpoint 参数平均（保留整型 buffer 与 `model_config` 元信息） |
| `utils.py` | CER 计算与贪心解码工具 |
| `plot_loss.py` | 训练 Loss、验证 Loss 与学习率对比曲线绘制 |
| `benchmark_model.py` | 参数量与推理延迟 / RTF 基准测试 |
| `pre_processing.py` | 旧版 AISHELL-1 `train/dev/test.json` 索引生成脚本 |
| `prepare_aishell.sh` | AISHELL-1 压缩包解压和目录整理脚本 |

## 环境准备

建议使用 Python 3.10 及以上版本与支持 BF16/TF32 的 PyTorch >= 2.0（CUDA 环境）。

安装核心依赖：

```bash
pip install torch torchaudio soundfile numpy scipy tqdm sentencepiece matplotlib requests librosa
```

可选依赖（按需安装，未安装时程序会自动回退到内置实现）：

- `ffmpeg`（或 `pip install imageio-ffmpeg`）：用于解码 `.m4a`、`.aac`、`.mp4` 等非原生格式音频/视频。
- `opencc-python-reimplemented`：用于更完整的繁体转简体文本归一化。

## 目录要求

完整训练目录结构如下（`data/` 与 `ckpts*/` 已在 `.gitignore` 中忽略，需在算力端按需准备或迁移）：

```text
automatic-speech-recognition/
├── data/
│   ├── wenetspeech/              # 16 kHz FLAC 分片音频
│   ├── data_aishell/             # AISHELL-1 (wav/ 与 transcript/)
│   ├── ST-CMDS-20170001_1-OS/    # ST-CMDS (*.wav, *.txt, *.metadata)
│   ├── MagicData-RAMC/           # DataPartition/ 与 MDT2021S003/{WAV,TXT}/
│   ├── musan/                    # music/, noise/, speech/
│   ├── RIRS_NOISES/              # simulated_rirs/, real_rirs_isotropic_noises/
│   └── manifests/                # 生成的 *_train/val/test.jsonl 清单
├── tokenizer/
│   ├── zh_char_vocab.txt         # 多语料合并字符级词表（5004 字，已随仓库保留）
│   └── chinese.model             # 旧版 SentencePiece 词表
├── ckpts_v3/                     # v3 声学模型存档点与 loss_history
└── ckpts_lm/                     # 字符级语言模型存档点
```

说明：

- `tokenizer/zh_char_vocab.txt` 为多语料统一字符表（`vocab_size = 5004`），已随代码保留在仓库中。
- `MagicData-RAMC` 清单记录了每段对话起止时间戳 `offset`，训练时由 `audio_io.py` 零拷贝按段读取，无需额外切分落盘。
- `RIRS_NOISES` 目录传给 `--rir-dir data/RIRS_NOISES` 时，程序会自动过滤 `pointsource_noises` 与 `noise_list` 中的噪声文件。

## 数据准备

1. **下载 WenetSpeech-M（约 1,000 小时，需先设置 Hugging Face 权限令牌 `HF_TOKEN`）**：

```bash
python download_wenetspeech_hf.py --out-dir ./data/wenetspeech --manifest-dir ./data/manifests --num-train-shards 150
```

2. **生成 AISHELL-1 / MagicData-RAMC / ST-CMDS 统一清单**：

```bash
python prepare_data.py --datasets aishell ramc stcmds --data-root ./data --out-dir ./data/manifests
```

生成后会在 `data/manifests/` 下得到对应语料的 `*_train.jsonl`、`*_val.jsonl`、`*_test.jsonl`。

3. **构建合并字符级词表**（仓库已自带 `tokenizer/zh_char_vocab.txt`，如需基于新语料重建可运行）：

```bash
python tokenizer_utils.py --manifests data/manifests/wenetspeech_train.jsonl data/manifests/aishell_train.jsonl data/manifests/stcmds_train.jsonl data/manifests/ramc_train.jsonl --out tokenizer/zh_char_vocab.txt --min-freq 3 --max-vocab-size 6500
```

*(旧版流程仍保留 `bash prepare_aishell.sh ./data/data_aishell.tar` 与 `python pre_processing.py --data aishell`。)*

## 训练

### 1. 通用声学模型（`v3`，从零训练）

单卡训练（自动开启 BF16、TF32 与在线 MUSAN/RIRS 增强）：

```bash
python train.py --arch v3 \
  --train-manifest data/manifests/wenetspeech_train.jsonl data/manifests/aishell_train.jsonl data/manifests/stcmds_train.jsonl data/manifests/ramc_train.jsonl \
  --val-manifest data/manifests/aishell_val.jsonl data/manifests/ramc_val.jsonl data/manifests/stcmds_val.jsonl data/manifests/wenetspeech_val.jsonl \
  --tokenizer tokenizer/zh_char_vocab.txt \
  --augment --noise-dir data/musan --rir-dir data/RIRS_NOISES \
  --epochs 25 --max-batch-sec 90 --grad-accum 4 --num-workers 4 \
  --keep-last-k 10 --save-dir ./ckpts_v3
```

*(若使用 24GB+ 显存云端显卡，可将 `--max-batch-sec` 提高至 `160~240`、适当调小 `--grad-accum` 以提升单卡吞吐。)*

从指定 checkpoint 断点恢复训练：

```bash
python train.py --arch v3 ... --resume ./ckpts_v3/checkpoint_epoch10.pt
```

仅加载权重初始化（不继承优化器与学习率状态）：

```bash
python train.py --arch v3 ... --init-from ./ckpts_v3/best_model.pt
```

DDP 多卡分布式训练示例（例如 4 张 GPU）：

```bash
torchrun --nproc_per_node=4 train.py --arch v3 \
  --train-manifest data/manifests/wenetspeech_train.jsonl data/manifests/aishell_train.jsonl data/manifests/stcmds_train.jsonl data/manifests/ramc_train.jsonl \
  --val-manifest data/manifests/aishell_val.jsonl data/manifests/ramc_val.jsonl data/manifests/stcmds_val.jsonl data/manifests/wenetspeech_val.jsonl \
  --tokenizer tokenizer/zh_char_vocab.txt \
  --augment --noise-dir data/musan --rir-dir data/RIRS_NOISES \
  --epochs 25 --ddp-batch-size 16 --grad-accum 2 --num-workers 4 \
  --keep-last-k 10 --save-dir ./ckpts_v3
```

训练过程中会在 `--save-dir` 下保存 `best_model.pt`、`checkpoint_epoch*.pt`、`loss_history.json` 和 `loss_history.png`。

### 2. （可选）从零训练字符级语言模型

```bash
python lm.py \
  --train-manifest data/manifests/wenetspeech_train.jsonl data/manifests/aishell_train.jsonl data/manifests/stcmds_train.jsonl data/manifests/ramc_train.jsonl \
  --tokenizer tokenizer/zh_char_vocab.txt \
  --epochs 15 --save-dir ./ckpts_lm
```

## 推理与测试

### 任意音频/长音频推理（`infer.py`）

支持单个文件或整个目录（自动重采样、VAD 切分、重叠拼接，可选四路重打分与无监督自适应 `--tta`）：

```bash
python infer.py --audio ./example.mp3 \
  --checkpoint ./ckpts_v3/best_model.pt \
  --tokenizer ./tokenizer/zh_char_vocab.txt \
  --lm ./ckpts_lm/best_lm.pt \
  --decode-mode ctc_rescore --tta \
  --output-txt ./out.txt --output-srt ./out.srt
```

### 测试集评测（`test.py`）

按统一清单评测整体及分数据集 Micro-CER：

```bash
python test.py \
  --checkpoint ./ckpts_v3/best_model.pt \
  --tokenizer ./tokenizer/zh_char_vocab.txt \
  --manifest data/manifests/aishell_test.jsonl data/manifests/ramc_test.jsonl data/manifests/stcmds_test.jsonl data/manifests/wenetspeech_test_net.jsonl data/manifests/wenetspeech_test_meeting.jsonl \
  --decode-mode ctc_rescore --quiet
```

也兼容旧版目录模式评测：

```bash
python test.py --checkpoint ./ckpts/best_model.pt --data aishell
```

## 其他工具

平均最近若干个 checkpoint：

```bash
python avg_checkpoints.py --dir ./ckpts_v3 --last 10 --out ./ckpts_v3/avg_model.pt
```

绘制训练曲线：

```bash
python plot_loss.py
```

测试模型参数量与推理速度：

```bash
python benchmark_model.py
```

## 备注

- 默认音频采样率为 `16 kHz`；`audio_io.py` 会在加载时自动完成单声道折叠、重采样、去直流偏置与安全 RMS 响度归一化。
- `v3` 默认配置（`enc_dim=384`，`vocab_size=5004`）约 **83.79M** 参数；在单张 RTX 3080（10 GB）上开启 BF16 与 `--max-batch-sec 90` 时显存占用峰值仅约 **3.3 GB**。
- `UnifiedManifestDataset` 采用紧凑字节/数组缓冲存储索引，加载 184 万条记录仅需约 `220 MB` 内存。
- 本项目基于 [MIT License](LICENSE) 开源。
