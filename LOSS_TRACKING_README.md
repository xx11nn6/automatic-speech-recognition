# Loss记录和可视化使用说明

## 功能概述

现在代码已经添加了完整的loss记录和可视化功能，包括：

1. **自动记录训练loss、验证loss和学习率**
2. **保存loss历史到JSON文件**
3. **生成loss曲线图**
4. **多学习率对比训练**
5. **训练结果分析**

## 使用方法

### 1. 单次训练（自动记录loss）

```bash
# 正常训练，会自动记录loss历史
python train.py
```

训练完成后会在 `./ckpts/` 目录下生成：
- `loss_history.json` - loss历史数据
- `loss_history.png` - loss曲线图

### 2. 查看训练结果

```bash
# 绘制单个loss文件
python plot_loss.py
```

### 3. 多学习率对比训练

```bash
# 使用默认学习率列表 [1e-2, 3e-3, 5e-2] 训练20轮
python train_multiple_lr.py

# 自定义学习率和轮数
python train_multiple_lr.py --learning_rates 1e-3 5e-3 1e-2 --epochs 30

# 从检查点恢复训练
python train_multiple_lr.py --learning_rates 1e-2 3e-3 --epochs 20 --resume ./ckpts/best_model.pt
```

### 4. 手动绘制对比图

```python
# 在Python中手动绘制
from plot_loss import plot_loss_comparison

loss_files = [
    "./ckpts/loss_history_lr1e-2_epochs20.json",
    "./ckpts/loss_history_lr3e-3_epochs20.json",
    "./ckpts/loss_history_lr5e-2_epochs20.json"
]
labels = ["LR=1e-2", "LR=3e-3", "LR=5e-2"]

plot_loss_comparison(loss_files, labels, "./ckpts/loss_comparison.png")
```

## 文件说明

### 生成的文件

1. **loss历史文件** (`./ckpts/loss_history_*.json`)
   ```json
   {
     "train_loss": [2.5, 2.1, 1.8, ...],
     "val_loss": [2.6, 2.2, 1.9, ...],
     "lr": [0.05, 0.04, 0.03, ...]
   }
   ```

2. **loss曲线图** (`./ckpts/loss_history.png`)
   - 上图：训练loss和验证loss曲线
   - 下图：学习率变化曲线

3. **对比图** (`./ckpts/loss_comparison.png`)
   - 多个学习率的loss对比
   - 学习率调度对比

### 脚本文件

1. **`train.py`** - 主训练脚本（已添加loss记录功能）
2. **`plot_loss.py`** - loss可视化和分析脚本
3. **`train_multiple_lr.py`** - 多学习率训练脚本

## 训练结果分析

运行 `plot_loss.py` 会自动分析训练结果，包括：

- 总训练轮数
- 最终loss值
- 最佳验证loss
- 收敛趋势分析
- 过拟合/欠拟合检测

## 学习率调优建议

### 1. 快速测试
```bash
# 测试3个常用学习率
python train_multiple_lr.py --learning_rates 1e-3 1e-2 5e-2 --epochs 10
```

### 2. 精细调优
```bash
# 在最佳范围内精细调优
python train_multiple_lr.py --learning_rates 5e-3 8e-3 1e-2 2e-2 --epochs 30
```

### 3. 学习率选择标准

- **收敛速度**：loss下降越快越好
- **稳定性**：验证loss波动越小越好
- **最终性能**：验证loss越低越好
- **过拟合**：训练验证loss差距不应过大

## 示例输出

```
==================================================
训练结果分析
==================================================
总训练轮数: 20
最终训练loss: 1.2345
最终验证loss: 1.3456
最佳验证loss: 1.2345 (第15轮)
最近10轮训练loss趋势: 下降
最近10轮验证loss趋势: 下降
训练验证loss平均差距: 0.1234
✅ 训练验证loss差距正常
==================================================
```

## 注意事项

1. **内存使用**：长时间训练会占用较多内存，建议定期清理
2. **文件管理**：loss文件会累积，建议定期整理
3. **可视化依赖**：需要安装matplotlib：`pip install matplotlib`
4. **GPU使用**：确保CUDA环境正确配置

## 故障排除

### 1. 找不到loss文件
- 检查训练是否正常完成
- 确认 `./ckpts/` 目录存在

### 2. 绘图失败
- 安装matplotlib：`pip install matplotlib`
- 检查JSON文件格式是否正确

### 3. 训练中断
- 使用 `--resume` 参数恢复训练
- 检查GPU内存是否不足 