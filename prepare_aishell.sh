#!/bin/bash

# 检查参数
if [ "$#" -ne 1 ]; then
    echo "Usage: $0 <path_to_data_aishell.tar>"
    echo "Example: $0 ./data/data_aishell.tar"
    exit 1
fi

TAR_FILE=$1
# 获取目标目录（压缩包所在的目录）
DEST_DIR=$(dirname "$(readlink -f "$TAR_FILE")")

echo "=== 1. 正在解压主文件: $TAR_FILE 到 $DEST_DIR ==="
tar -xf "$TAR_FILE" -C "$DEST_DIR"

# 定义wav目录路径
WAV_DIR="$DEST_DIR/data_aishell/wav"

if [ ! -d "$WAV_DIR" ]; then
    echo "Error: 未找到 $WAV_DIR，请检查压缩包内容。"
    exit 1
fi

cd "$WAV_DIR"
echo "=== 2. 进入目录 $WAV_DIR，准备解压子压缩包 ==="

# 批量解压所有 .tar.gz
count=$(ls *.tar.gz 2>/dev/null | wc -l)
if [ "$count" -eq 0 ]; then
    echo "未发现 .tar.gz 子压缩包，跳过解压。检查是否已经解压过。"
else
    echo "发现 $count 个子压缩包，开始解压..."
    for f in *.tar.gz; do
        echo "正在解压: $f"
        tar -xzf "$f"
    done
    echo "=== 子压缩包解压完成 ==="
fi

# === 3. 自动分类整理 ===
# 检查是否存在 S0002 文件夹在根目录下（说明解压后是散乱的说话人目录）
if [ -d "S0002" ] && [ ! -d "train/S0002" ]; then
    echo "=== 检测到散乱的说话人目录，开始按 AISHELL-1 标准分类到 train/dev/test ==="
    
    mkdir -p train dev test

    # AISHELL-1 官方划分标准:
    # Train: S0002 - S0723
    # Dev:   S0724 - S0763
    # Test:  S0764 - S0916

    echo "正在整理 Train 集 (S0002-S0723)..."
    for i in $(seq -f "S%04g" 2 723); do
        if [ -d "$i" ]; then mv "$i" train/; fi
    done

    echo "正在整理 Dev 集 (S0724-S0763)..."
    for i in $(seq -f "S%04g" 724 763); do
        if [ -d "$i" ]; then mv "$i" dev/; fi
    done

    echo "正在整理 Test 集 (S0764-S0916)..."
    for i in $(seq -f "S%04g" 764 916); do
        if [ -d "$i" ]; then mv "$i" test/; fi
    done
    
    echo "=== 分类整理完成 ==="
else
    echo "=== 目录结构已符合要求 (train/dev/test 已存在)，无需重复移动 ==="
fi

echo "=== 全部操作完成！ ==="
echo "当前 $WAV_DIR 目录结构:"
ls -F | grep "/$"
