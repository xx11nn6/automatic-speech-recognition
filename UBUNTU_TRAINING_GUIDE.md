# 全新 Ubuntu 台式机（RTX 3080 10GB）从零配置与 ASR 全量训练指南

本教程面向**刚装完系统、尚未配置国内镜像源、未安装显卡驱动和 Python 环境**的全新 Ubuntu 22.04 / 24.04 台式机，带你一步步完成环境搭建、148 GB 数据快速迁移、冒烟验证以及后台不间断训练（预计 **2.0 ~ 3.0 小时 / epoch**，25 轮约 2~3 天训完）。

---

## 零、 上手前硬件检查（先确定目录放哪块盘）

登录 Ubuntu 桌面终端或 SSH 后，先查看显卡识别、内存大小、CPU 核数和各块硬盘挂载空间：

```bash
lsb_release -a              # 确认 Ubuntu 版本（22.04 jammy 或 24.04 noble）
lspci | grep -i nvidia      # 确认系统已识别 RTX 3080
free -h                     # 查看内存容量
nproc                       # 查看 CPU 逻辑核数
lsblk -o NAME,SIZE,FSTYPE,ROTA,MOUNTPOINT   # ROTA=0 为 SSD，ROTA=1 为机械硬盘
df -h                       # 查看各分区可用空间
```

> **重要选盘建议**：
> - 训练数据约 **147.65 GB**（205 万个文件）+ 预留 10 轮权重存档 **~11 GB** + 训练日志缓冲，目标分区至少需要 **200 GB 以上可用空间**。
> - **强烈建议把 `data/` 放在 SSD（`ROTA=0`）上**：若 `/home` 空间不够而另一块 SSD 挂在 `/mnt/data` 或 `/data_ssd`，可在后面用软链接 `ln -s /mnt/data/asr_data ./data` 解决，千万不要把 154 万个小文件放在机械硬盘上跑（第 1 轮会被随机 I/O 拖慢 2~3 倍）。

---

## 第一步：更换 Ubuntu 国内软件源（清华 TUNA）并安装基础工具

先确认 `lsb_release -a` 输出的版本代号，**二选一** 执行对应命令：

### 情况 A：Ubuntu 22.04（`Codename: jammy`）

```bash
sudo cp /etc/apt/sources.list /etc/apt/sources.list.bak
cat <<'EOF' | sudo tee /etc/apt/sources.list
deb https://mirrors.tuna.tsinghua.edu.cn/ubuntu/ jammy main restricted universe multiverse
deb https://mirrors.tuna.tsinghua.edu.cn/ubuntu/ jammy-updates main restricted universe multiverse
deb https://mirrors.tuna.tsinghua.edu.cn/ubuntu/ jammy-backports main restricted universe multiverse
deb http://security.ubuntu.com/ubuntu/ jammy-security main restricted universe multiverse
EOF
sudo apt update
```

### 情况 B：Ubuntu 24.04（`Codename: noble`）

Ubuntu 24.04 默认采用 DEB822 格式的 `/etc/apt/sources.list.d/ubuntu.sources`：

```bash
sudo cp /etc/apt/sources.list.d/ubuntu.sources /etc/apt/sources.list.d/ubuntu.sources.bak
sudo sed -i 's@http://.*archive.ubuntu.com/ubuntu/@https://mirrors.tuna.tsinghua.edu.cn/ubuntu/@g' /etc/apt/sources.list.d/ubuntu.sources
sudo sed -i 's@http://.*security.ubuntu.com/ubuntu/@https://mirrors.tuna.tsinghua.edu.cn/ubuntu/@g' /etc/apt/sources.list.d/ubuntu.sources
sudo apt update
```

### 安装必备系统工具（`tmux` / `ffmpeg` / `libsndfile1` 等）

```bash
sudo apt install -y \
  git tmux vim htop curl wget rsync pigz \
  ffmpeg libsndfile1 build-essential openssh-server
```

*(提示：装上 `openssh-server` 后，你就能在自己宿舍/工位用笔记本 SSH 远程连实验室台式机看训练进度。可选执行 `sudo systemctl enable --now ssh` 确保开机自启。)*

---

## 第二步：安装 NVIDIA RTX 3080 显卡驱动

> **无需手动安装官网 `.run` 版 CUDA Toolkit！**
> 只要装好 NVIDIA 显卡驱动，后面用 `pip` 安装的 PyTorch Wheel 会自带对应的 CUDA 12.4 运行时（`nvidia-cuda-runtime`、`cudnn`、`nccl`），不仅更干净而且不会和系统库冲突。

### 1. 自动识别并安装推荐驱动（推荐）

```bash
ubuntu-drivers devices
sudo ubuntu-drivers autoinstall
```

*(如果 `autoinstall` 安装的不是 535/550 闭源版或报错，可直接手动指定稳定版：)*

```bash
sudo apt install -y nvidia-driver-550
```

> **注意 Secure Boot 提示**：
> 如果主板开启了 Secure Boot，安装驱动末尾可能会弹出蓝色文字界面要求设置一个 **MOK 密码**（设个简单好记的如 `12345678`）。重启时会出现蓝色 `Perform MOK management` 界面，按提示选 **`Enroll MOK` -> `Continue` -> `Yes` -> 输入刚才密码 -> `Reboot`**。如果不小心跳过，进系统后 `nvidia-smi` 会报错，此时进 BIOS 关闭 Secure Boot 即可。

### 2. 重启并验证驱动

```bash
sudo reboot
```

重启开机后运行：

```bash
nvidia-smi
```

能看到 `NVIDIA GeForce RTX 3080`、显存 `10240MiB` 以及 `Driver Version >= 535` / `CUDA Version: 12.x` 即代表显卡驱动安装成功。

---

## 第三步：安装 Miniconda、配置清华源与 PyTorch（CUDA 12.4）

### 1. 安装 Miniconda（走清华镜像，下载极快）

```bash
mkdir -p ~/downloads && cd ~/downloads
wget https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p ~/miniconda3
~/miniconda3/bin/conda init bash
source ~/.bashrc
```

### 2. 配置 Conda 与 Pip 清华国内镜像

```bash
cat <<'EOF' > ~/.condarc
channels:
  - defaults
show_channel_urls: true
default_channels:
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/r
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/msys2
custom_channels:
  conda-forge: https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud
  pytorch: https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud
EOF

pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
```

### 3. 创建 `asr` 环境并安装 PyTorch + 项目依赖

```bash
conda create -n asr python=3.11 -y
conda activate asr

# 安装 PyTorch 2.6 + CUDA 12.4（与本机测试一致，原生支持 RTX 3080 BF16 / TF32 / SDPA FlashAttention）
pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
```

*(如果国内访问 `download.pytorch.org` 较慢，可临时换成阿里云 PyTorch Wheel 镜像加速：)*

```bash
# 仅在上面那条太慢时改用这条：
pip install torch==2.6.0 torchaudio==2.6.0 -f https://mirrors.aliyun.com/pytorch-wheels/cu124/
```

接着安装项目剩余依赖（走上面配好的清华 pip 源）：

```bash
pip install soundfile numpy scipy tqdm sentencepiece matplotlib requests librosa opencc-python-reimplemented
```

### 4. 一行命令验证 PyTorch + RTX 3080 BF16

```bash
python -c "import torch, torchaudio, soundfile; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0), '| BF16:', torch.cuda.is_bf16_supported())"
```

预期输出包含：`CUDA: True | GPU: NVIDIA GeForce RTX 3080 | BF16: True`。

---

## 第四步：拉取项目代码并高效迁移 148 GB 数据集

### 1. 克隆代码仓库

国内网络建议直接从 Gitee 拉取（速度快、无需代理）：

```bash
mkdir -p ~/projects && cd ~/projects
git clone https://gitee.com/xx11nn6/automatic-speech-recognition.git
cd automatic-speech-recognition
```

*(也可从 GitHub 拉取：`git clone https://github.com/xx11nn6/automatic-speech-recognition.git`)*

如果你把数据集放在另一块大容量的 SSD（例如 `/mnt/ssd/asr_data`）而不是当前目录，先建好软链接：

```bash
# 示例：仅当大硬盘挂载在其他目录时执行
mkdir -p /mnt/ssd/asr_data
ln -s /mnt/ssd/asr_data ./data
```

---

### 2. 高效迁移 148 GB 数据（千万不要直接拷贝 205 万个零散文件！）

`data/` 下包含 **2,052,240 个小文件**（FLAC/WAV 已是压缩或无损音频，压缩收益极低）。**直接用 U 盘或 SFTP 拷贝零散小文件会卡上十几个小时；用“无压缩 `tar` 打包 -> 整包拷贝 -> 顺序解包”通常只需 20~40 分钟。**

> 先确认移动硬盘或传输目标至少有 **155 GB** 可用空间；如已打包迁移过一次即可删包释放空间。

#### 方案 A：通过移动硬盘迁移（最稳、不挑网速，推荐）

**第 1 步（在你的 Windows 笔记本 PowerShell 里打包到移动硬盘，假设移动硬盘盘符为 `E:`）：**

```powershell
cd "H:\研究牲\实验室\魏千怀\MachineLearning\automatic-speech-recognition\data"
mkdir E:\asr_bundle

# 无压缩直接顺序流打包（速度取决于硬盘顺序读写，通常 50~150 MB/s）
tar -cf E:\asr_bundle\wenetspeech.tar wenetspeech
tar -cf E:\asr_bundle\data_aishell.tar data_aishell
tar -cf E:\asr_bundle\MagicData-RAMC.tar MagicData-RAMC
tar -cf E:\asr_bundle\ST-CMDS-20170001_1-OS.tar ST-CMDS-20170001_1-OS
tar -cf E:\asr_bundle\musan.tar musan
tar -cf E:\asr_bundle\RIRS_NOISES.tar RIRS_NOISES
tar -cf E:\asr_bundle\manifests.tar manifests
```

*(不需要打包 `Emilia-YODAS`，全量训练已排除这个噪声伪标集。如果移动硬盘是 NTFS 格式，插到 Ubuntu 上默认可直接读取；若是 exFAT 且无法挂载，执行 `sudo apt install -y exfatprogs` 即可。)*

**第 2 步（把移动硬盘插到 Ubuntu 台式机，依次解包到 `./data/`）：**

```bash
cd ~/projects/automatic-speech-recognition
mkdir -p data

# 查看移动硬盘自动挂载路径（通常在 /media/$USER/xxx）
ls /media/$USER/

# 假设挂载点为 /media/$USER/MyPassport，逐个解包到 data/ 下
BUNDLE="/media/$USER/MyPassport/asr_bundle"
for f in manifests data_aishell MagicData-RAMC ST-CMDS-20170001_1-OS musan RIRS_NOISES wenetspeech; do
  echo ">>> Extracting ${f}.tar ..."
  tar -xf "${BUNDLE}/${f}.tar" -C ./data
done
```

#### 方案 B：实验室千兆局域网直传（免移动硬盘，两边在同一内网时使用）

如果 Windows 笔记本和 Ubuntu 台式机在同一实验室局域网，直接在 Windows PowerShell 通过管道流式传到 Ubuntu 并原地解包（不占双倍磁盘）：

```powershell
cd "H:\研究牲\实验室\魏千怀\MachineLearning\automatic-speech-recognition\data"
# 把 <ubuntu_user>@<ubuntu_ip> 换成实验室台式机用户名和局域网 IP
foreach ($d in @("manifests","data_aishell","MagicData-RAMC","ST-CMDS-20170001_1-OS","musan","RIRS_NOISES","wenetspeech")) {
    Write-Host "Transferring $d ..."
    tar -cf - $d | ssh <ubuntu_user>@<ubuntu_ip> "tar -xf - -C ~/projects/automatic-speech-recognition/data"
}
```

---

### 3. 验证迁移后目录与相对路径清单

因为之前生成的 `data/manifests/*.jsonl` 全部采用相对路径（如 `"data/wenetspeech/..."`、`"data/MagicData-RAMC/MDT2021S003/WAV/..."`），**迁完 `manifests` 后无需重新花几分钟扫描音频头，可以直接训练！** 运行下面一行核对所有文件和音频可正常读取：

```bash
cd ~/projects/automatic-speech-recognition
conda activate asr
python -c "
import json, os, soundfile as sf
for mf in ['wenetspeech_train.jsonl','aishell_train.jsonl','stcmds_train.jsonl','ramc_train.jsonl']:
    p = f'data/manifests/{mf}'
    rec = json.loads(open(p, encoding='utf-8').readline())
    assert os.path.exists(rec['audio']), f'Missing: {rec[\"audio\"]}'
    info = sf.info(rec['audio'])
    print(f'OK {mf:25s} | sample={rec[\"audio\"]} ({info.samplerate}Hz)')
assert os.path.exists('data/musan/noise') and os.path.exists('data/RIRS_NOISES/simulated_rirs')
print('All datasets & manifests verified!')
"
```

*(备用：如果以后你自己新增或重整了某个语料目录，只需重跑 `python prepare_data.py --datasets aishell ramc stcmds --data-root ./data --out-dir ./data/manifests`。)*

---

## 第五步：正式挂机前先跑 1 分钟冒烟测试

确保所有依赖、CUDA BF16、`num_workers=8`、MUSAN/RIRS 增强和显存占用完全正常：

```bash
cd ~/projects/automatic-speech-recognition
conda activate asr

python train.py --arch v3 \
  --train-manifest data/manifests/wenetspeech_train.jsonl data/manifests/aishell_train.jsonl data/manifests/stcmds_train.jsonl data/manifests/ramc_train.jsonl \
  --val-manifest data/manifests/aishell_val.jsonl data/manifests/ramc_val.jsonl data/manifests/stcmds_val.jsonl data/manifests/wenetspeech_val.jsonl \
  --tokenizer tokenizer/zh_char_vocab.txt \
  --augment --noise-dir data/musan --rir-dir data/RIRS_NOISES \
  --epochs 1 --max-batch-sec 200 --grad-accum 2 --num-workers 8 \
  --max-train-batches 40 --val-max-batches 20 \
  --save-dir ./ckpts_smoke_test
```

重点观察输出确认这几项：
1. 第一行显示 `Device: cuda | AMP: torch.bfloat16 | Arch: v3 | Params: 83.79M | Vocab: 5004`；
2. 增强器显示 `Augmentor enabled: 60000 sim RIRs, 325 real RIRs, 2016 noise files`；
3. 40 个 batch 平稳跑完无 `CUDA out of memory` 或卡死，Loss 正常下降并提示 `Best model saved`。

确认通过后清理临时测试目录：

```bash
rm -rf ./ckpts_smoke_test
```

---

## 第六步：使用 `tmux` 启动全量后台训练与监控

### 1. 创建守护会话并启动训练

`tmux` 可以防止 SSH 断线或关闭终端窗口导致训练中断：

```bash
tmux new -s asr
```

在 `tmux` 窗口内激活环境并开跑 **25 epoch 全量训练**（同时将输出写入 `train.log` 方便随时翻看）：

```bash
cd ~/projects/automatic-speech-recognition
conda activate asr

python train.py --arch v3 \
  --train-manifest data/manifests/wenetspeech_train.jsonl data/manifests/aishell_train.jsonl data/manifests/stcmds_train.jsonl data/manifests/ramc_train.jsonl \
  --val-manifest data/manifests/aishell_val.jsonl data/manifests/ramc_val.jsonl data/manifests/stcmds_val.jsonl data/manifests/wenetspeech_val.jsonl \
  --tokenizer tokenizer/zh_char_vocab.txt \
  --augment --noise-dir data/musan --rir-dir data/RIRS_NOISES \
  --epochs 25 --max-batch-sec 200 --grad-accum 2 --num-workers 8 \
  --keep-last-k 10 --save-dir ./ckpts_v3 2>&1 | tee -a train.log
```

### 2. 脱离后台与日常监控命令

- **放到后台挂机**：在键盘按 `Ctrl + B`，松开后再按一下 `D`（看到 `[detached]` 即安全退回普通终端，训练在后台继续跑）。
- **重新回到训练界面**：`tmux attach -t asr`（查看有哪些会话：`tmux ls`）。
- **实时查看显卡占用与温度**：`watch -n 2 nvidia-smi`（关注 `GPU-Util` 是否稳定在 85%~100%、温度是否正常、显存是否在 6~8 GB）。
- **随时查看训练日志末尾**：`tail -n 30 -f ~/projects/automatic-speech-recognition/train.log`。

### 3. 断点续训与 10GB 显存调优小抄

- **万一中途停电/重跑，从第 N 轮断点无缝续训**（只需把 `checkpoint_epochN.pt` 换成实际已保存的最新文件）：
  ```bash
  python train.py --arch v3 \
    --train-manifest data/manifests/wenetspeech_train.jsonl data/manifests/aishell_train.jsonl data/manifests/stcmds_train.jsonl data/manifests/ramc_train.jsonl \
    --val-manifest data/manifests/aishell_val.jsonl data/manifests/ramc_val.jsonl data/manifests/stcmds_val.jsonl data/manifests/wenetspeech_val.jsonl \
    --tokenizer tokenizer/zh_char_vocab.txt \
    --augment --noise-dir data/musan --rir-dir data/RIRS_NOISES \
    --epochs 25 --max-batch-sec 200 --grad-accum 2 --num-workers 8 \
    --keep-last-k 10 --save-dir ./ckpts_v3 \
    --resume ./ckpts_v3/checkpoint_epoch12.pt
  ```
- **如果训练到某轮遇到偶发极端长音频报 OOM**：将 `--max-batch-sec 200 --grad-accum 2` 调整为 `--max-batch-sec 160 --grad-accum 3` 并接上 `--resume` 续训即可（保持有效全局 batch 大小相近）。
- **如果台式机内存 >= 48 GB 且第 1 轮后仍有空闲内存**：不用改代码，Linux Page Cache 会自动把热点音频常驻内存，第 2 轮起速度通常会比第 1 轮更快。

---

## 第七步：训练收尾、Colab 免费训 LM 与评测

### 1. 平均最后 10 个 epoch 权重（通常还能再降 0.3%~0.8% CER）

```bash
python avg_checkpoints.py --dir ./ckpts_v3 --last 10 --out ./ckpts_v3/avg_model.pt
```

### 2. 在 5 个标准测试集上统一评测（含分域 CER）

```bash
python test.py \
  --checkpoint ./ckpts_v3/avg_model.pt \
  --tokenizer ./tokenizer/zh_char_vocab.txt \
  --manifest data/manifests/aishell_test.jsonl data/manifests/ramc_test.jsonl data/manifests/stcmds_test.jsonl data/manifests/wenetspeech_test_net.jsonl data/manifests/wenetspeech_test_meeting.jsonl \
  --decode-mode ctc_rescore --beam-size 10 --quiet
```

### 3. （¥0 利用你的 Colab 会员）训练配套中文语言模型 `lm.py`

声学模型在实验室跑期间，可以把仅 **0.51 GB** 的 4 个训练清单传到 Google Drive，用你现有的 Colab 会员白嫖算力 1~2 小时训完 `best_lm.pt`：

```bash
# 在 Colab 中克隆仓库并放入 4 个 *_train.jsonl 后运行：
python lm.py \
  --train-manifest data/manifests/wenetspeech_train.jsonl data/manifests/aishell_train.jsonl data/manifests/stcmds_train.jsonl data/manifests/ramc_train.jsonl \
  --tokenizer tokenizer/zh_char_vocab.txt \
  --epochs 15 --batch-size 128 --save-dir ./ckpts_lm
```

训完下载 `ckpts_lm/best_lm.pt`（约 50 MB）放回实验室或笔记本即可。

### 4. 真实音频/长录音实战推理（如 `test.mp3`）

```bash
python infer.py --audio ./test.mp3 \
  --checkpoint ./ckpts_v3/avg_model.pt \
  --tokenizer ./tokenizer/zh_char_vocab.txt \
  --lm ./ckpts_lm/best_lm.pt \
  --decode-mode ctc_rescore --tta \
  --output-txt ./result.txt --output-srt ./result.srt
```

---

## 第八步：常见报错速查

| 现象 | 原因与解决方法 |
| :--- | :--- |
| 重启后 `nvidia-smi` 报错 `NVIDIA-SMI has failed` | 主板开启了 Secure Boot 拦截驱动，或驱动未签 MOK：重启按 `Del/F2` 进 BIOS 关闭 `Secure Boot` 再试。 |
| `nvidia-smi` 显示 `GPU-Util` 在 0% 和 99% 间剧烈跳动 | 数据加载跟不上计算：先确认 `data/` 是否放在机械硬盘；若已在 SSD 且 CPU 没满，可尝试将 `--num-workers 8` 调到 `12`。 |
| 报错 `CUDA out of memory` | 将 `--max-batch-sec 200` 降为 `160`（同步调大 `--grad-accum 3`），并用 `--resume` 接上最新 `checkpoint_epoch*.pt`。 |
| 下载阶段或推理长音频遇到 `.m4a`/`.mp4` 解码失败 | 确认第一步的 `sudo apt install -y ffmpeg` 已成功安装（`which ffmpeg` 有输出）。 |
| `BrokenPipeError` 或多进程共享内存不足（Docker/容器场景） | 若跑在容器中注意给足 `--shm-size=16g`；宿主机直接安装 Ubuntu 桌面/Server 版默认不受此限，保持 `--num-workers 8` 即可。 |
