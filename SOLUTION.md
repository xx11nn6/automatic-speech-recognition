# 语音识别模型重复输出问题解决方案

## 问题描述

在运行 `test.py` 时，模型出现了以下问题：
1. **重复输出**：模型在预测完主要内容后，会重复输出一些词汇（如"是不是?"、"要知道"、"太"等）
2. **无法正确结束**：模型没有正确学习到EOS token的使用，导致生成过程无法自然结束
3. **训练数据问题**：训练时没有正确处理BOS/EOS token

## 问题根源分析

### 1. 训练时的token处理不当
**原问题**：在训练代码中，文本编码后没有添加BOS和EOS token
```python
# 原来的代码
text = [
    [t if t >= 0 else unk_id for t in chinese_sp.encode_as_ids(s)]
    for s in batch["text"]
]
```

**解决方案**：正确添加BOS和EOS token
```python
# 修复后的代码
text = []
for s in batch["text"]:
    tokens = chinese_sp.encode_as_ids(s)
    tokens = [t if t >= 0 else unk_id for t in tokens]
    # 添加BOS和EOS token
    tokens = [bos_id] + tokens + [eos_id]
    text.append(tokens)
```

### 2. 解码策略问题
**原问题**：贪心解码可能不够稳定，容易陷入重复模式

**解决方案**：
- 添加温度采样（temperature sampling）
- 实现重复检测机制
- 改进结束条件

### 3. 模型训练不充分
**原问题**：训练轮数不够，学习率设置不当

**解决方案**：
- 增加训练轮数：20 → 50
- 降低学习率：5e-2 → 3e-3
- 确保模型充分学习BOS/EOS token的使用

## 具体修复内容

### 1. 修复训练代码 (`train.py`)
- ✅ 正确添加BOS和EOS token
- ✅ 修复 `save_dir` 未定义的问题
- ✅ 增加训练轮数和调整学习率

### 2. 改进解码策略 (`test.py`)
- ✅ 添加温度采样
- ✅ 实现重复检测机制
- ✅ 改进结束条件
- ✅ 添加后处理函数

### 3. 创建改进的测试脚本 (`test_improved.py`)
- ✅ 更智能的解码函数
- ✅ 更好的后处理
- ✅ 重复检测和长度控制

## 使用方法

### 重新训练模型
```bash
# 使用修复后的训练代码重新训练
python train.py
```

### 测试改进效果
```bash
# 使用改进的测试脚本
python test_improved.py
```

## 关键改进点

### 1. 重复检测机制
```python
# 检查最近5个token是否重复
recent_tokens = last_tokens[:, -5:]
is_repeating = (recent_tokens == next_token.unsqueeze(1)).all(dim=1)
repeat_count[is_repeating] += 1

# 如果重复次数过多，强制结束
if (repeat_count >= 3).any():
    finished = finished | (repeat_count >= 3)
```

### 2. 温度采样
```python
# 应用温度采样
logits = logits / temperature
if temperature > 0:
    probs = torch.softmax(logits[:, -1, :], dim=-1)
    next_token = torch.multinomial(probs, 1).squeeze(-1)
```

### 3. 后处理
```python
def post_process_text(text):
    """清理重复的标点符号和空格"""
    # 移除重复的标点符号
    text = re.sub(r'([，。！？；：""''（）【】])\1+', r'\1', text)
    # 移除重复的空格
    text = re.sub(r'\s+', ' ', text)
    return text.strip()
```

## 预期效果

修复后，模型应该能够：
1. ✅ 正确学习BOS/EOS token的使用
2. ✅ 避免无限重复输出
3. ✅ 生成更自然、更准确的文本
4. ✅ 正确结束生成过程

## 注意事项

1. **重新训练**：由于修复了训练时的token处理，建议重新训练模型
2. **参数调优**：可以根据实际效果调整温度参数（temperature）
3. **监控训练**：训练过程中注意观察验证损失，确保模型收敛
4. **测试验证**：使用 `test_improved.py` 验证改进效果 