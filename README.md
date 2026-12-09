# 中文语音识别项目

## 项目说明

本项目是一个基于 PyTorch 的中文语音识别（ASR）训练和测试工程。代码主要用于从中文语音数据中训练端到端识别模型，并在测试集上输出识别结果和 CER 指标。

模型结构包括：

- ResNet 声学特征前端
- Conformer Encoder
- Transformer Decoder
- CTC Loss + Attention Loss 联合训练

当前代码支持 AISHELL-1 和 Emilia-YODAS 中文数据。

## 主要文件

| 文件 | 说明 |
| --- | --- |
| `train.py` | 模型训练入口，支持单卡和 DDP 多卡训练 |
| `test.py` | 加载 checkpoint 后在测试集上推理并计算 CER |
| `pre_processing.py` | AISHELL 数据预处理，生成 train/dev/test 的 json 索引 |
| `dataloader.py` | 数据集读取、动态 batch、collate 逻辑 |
| `models.py` | Encoder、Decoder、Transformer 主体结构 |
| `feature_extract.py` | fbank 提取、ResNet 前端、SpecAugment |
| `utils.py` | CER 计算和 greedy decode |
| `benchmark_model.py` | 参数量和推理速度测试 |
| `avg_checkpoints.py` | 多个 checkpoint 参数平均 |
| `plot_loss.py` | 训练 loss、验证 loss、CER 曲线绘制 |
| `prepare_aishell.sh` | AISHELL 压缩包解压和目录整理脚本 |

## 环境准备

建议使用 Python 3.8 及以上版本。

安装依赖：

```bash
pip install torch torchaudio numpy tqdm sentencepiece matplotlib torch-optimizer
```

如果使用 GPU，请按本机 CUDA 版本安装对应的 PyTorch 和 torchaudio。

## 目录要求

项目默认读取以下文件和目录：

```text
automatic-speech-recognition/
├── data/
│   ├── data_aishell/
│   │   ├── wav/
│   │   │   ├── train/
│   │   │   ├── dev/
│   │   │   └── test/
│   │   └── transcript/
│   │       └── aishell_transcript_v0.8.txt
│   └── Emilia-YODAS/
│       └── ZH/
│           └── ZH-B*/
├── tokenizer/
│   └── chinese.model
└── ckpts/
```

说明：

- `tokenizer/chinese.model` 是训练和测试都会加载的分词模型。
- `ckpts/` 用于保存训练生成的模型文件和 loss 记录。
- AISHELL 需要先生成 `train.json`、`dev.json`、`test.json`。
- Emilia-YODAS 数据由代码直接从 `data/Emilia-YODAS/ZH/` 下读取音频和同名 json 标注。

## 数据准备

AISHELL 数据可以先解压并整理目录：

```bash
bash prepare_aishell.sh ./data/data_aishell.tar
```

生成 AISHELL 索引文件：

```bash
python pre_processing.py --data aishell
```

生成后会在 `data/data_aishell/` 下得到：

```text
train.json
dev.json
test.json
```

## 训练

训练 AISHELL：

```bash
python train.py --data aishell
```

训练 Emilia-YODAS：

```bash
python train.py --data emilia
```

从 checkpoint 恢复训练：

```bash
python train.py --data aishell --resume ./ckpts/checkpoint_epoch10.pt
```

多卡训练示例：

```bash
torchrun --nproc_per_node=2 train.py --data aishell
```

训练过程中会在 `ckpts/` 下保存：

- `best_model.pt`
- `checkpoint_epoch*.pt`
- `loss_history.json`

## 测试

使用训练好的模型在测试集上推理：

```bash
python test.py --checkpoint ./ckpts/best_model.pt --data aishell
```

或测试 Emilia-YODAS：

```bash
python test.py --checkpoint ./ckpts/best_model.pt --data emilia
```

脚本会逐条输出参考文本、识别文本和 CER，最后输出平均 CER 和准确率。

## 其他工具

测试模型参数量和推理速度：

```bash
python benchmark_model.py
```

绘制训练曲线：

```bash
python plot_loss.py
```

平均最近若干个 checkpoint：

```bash
python avg_checkpoints.py --dir ./ckpts --last 10 --out ./ckpts/avg_model.pt
```

## 备注

- 默认采样率为 16 kHz。
- 训练脚本默认使用 `tokenizer/chinese.model`。
- 如果数据路径不同，需要在对应脚本中修改 `data_dir`。
