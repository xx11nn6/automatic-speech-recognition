import torch
import time
import sentencepiece as spm
from train import init_model
from utils import greedy_decode
import os
import numpy as np

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def benchmark():
    print("=" * 50)
    print("ASR Model Benchmark Tool")
    print("=" * 50)

    # 1. 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device.type.upper()}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # 2. 加载分词器与配置
    vocab_size = 5000  # 默认值
    if os.path.exists("./tokenizer/chinese.model"):
        try:
            sp = spm.SentencePieceProcessor(model_file="./tokenizer/chinese.model")
            vocab_size = sp.vocab_size()
            print(f"Loaded tokenizer from ./tokenizer/chinese.model (Vocab Size: {vocab_size})")
        except Exception as e:
            print(f"Warning: Failed to load tokenizer ({e}), using default vocab size: {vocab_size}")
    else:
        print(f"Warning: Tokenizer not found, using default vocab size: {vocab_size}")

    # 模型配置 (参考 test.py/train.py)
    enc_dim = 384
    num_enc_layers = 10
    num_dec_layers = 4
    dropout = 0.0  # 推理时无 dropout

    print(f"\nModel Configuration:")
    print(f"  - Encoder Dim: {enc_dim}")
    print(f"  - Encoder Layers: {num_enc_layers}")
    print(f"  - Decoder Layers: {num_dec_layers}")
    print(f"  - Vocab Size: {vocab_size}")

    # 3. 初始化模型
    try:
        model = init_model(vocab_size, enc_dim, num_enc_layers, num_dec_layers, dropout)
        model = model.to(device)
        model.eval()
    except Exception as e:
        print(f"Error initializing model: {e}")
        return

    # 4. 计算参数量
    total_params = count_parameters(model)
    print(f"\nModel Statistics:")
    print(f"  - Total Parameters: {total_params / 1_000_000:.2f} M")

    # 5. 性能评估
    print(f"\nStarting Performance Benchmark...")
    
    # 模拟输入: 1条 5秒钟的音频 (16kHz)
    audio_len_sec = 5.0
    sample_rate = 16000
    num_samples = int(audio_len_sec * sample_rate)
    
    # 输入形状: (Batch=1, Channels=1, Time)
    dummy_audio = torch.randn(1, 1, num_samples).to(device)
    dummy_lengths = torch.tensor([num_samples]).to(device)

    # 预热 (Warmup)
    print("  - Warming up...", end="", flush=True)
    with torch.no_grad():
        for _ in range(5):
            # 运行一次完整的 greedy decode 作为预热
            _ = greedy_decode(model, dummy_audio, dummy_lengths, sp if 'sp' in locals() else None, max_len=10)
    print(" Done.")

    # 测试 1: Encoder Forward Only (模拟声学特征提取速度)
    # 这部分包含: Feature Extraction (ResNet) + Transformer Encoder
    print("  - Benchmarking Encoder (Acoustic Model)...", end="", flush=True)
    num_runs_enc = 50
    start_time = time.time()
    with torch.no_grad():
        for _ in range(num_runs_enc):
            _, _ = model.get_encoder_output(dummy_audio, dummy_lengths)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    end_time = time.time()
    
    avg_enc_time = (end_time - start_time) / num_runs_enc
    enc_rtf = avg_enc_time / audio_len_sec
    print(" Done.")
    print(f"    -> Avg Encoder Time: {avg_enc_time*1000:.2f} ms")
    print(f"    -> Encoder RTF: {enc_rtf:.4f} (Lower is better)")
    print(f"    -> Speedup: {1.0/enc_rtf:.2f}x Real-time")

    # 测试 2: Full Inference (End-to-End Decoding)
    # 注意: greedy_decode 性能很大程度上取决于生成的长度。
    # 这里我们强制生成一定长度或者假设它生成类似长度的文本。
    # 为了公平，设定 max_len 为一个合理的值，例如 5秒语音对应约 15-20个汉字。
    # 但由于输入是随机噪声，模型可能会很快输出 EOS 或一直输出。
    # 我们将修改 greedy_decode 在 benchmark 中不依赖真实 token，而是固定跑 N 步。
    # 或者直接使用现有的 greedy_decode，看它跑多久。
    
    print("  - Benchmarking Full Inference (Greedy Decode)...", end="", flush=True)
    num_runs_dec = 20
    
    # 由于我们不知道模型对随机噪声会输出什么，可能瞬间结束。
    # 为了测试吞吐量，我们最好确保它解码一定步数。
    # 这里的 greedy_decode 有 max_len 参数。
    target_decode_len = 20 # 假设输出20个字符
    
    start_time = time.time()
    with torch.no_grad():
        for _ in range(num_runs_dec):
            # 使用我们现有的 greedy_decode
            # 注意：如果模型因为噪声输入很快预测出 EOS，测试结果可能偏快。
            # 但这能反映实际代码路径的开销。
            _ = greedy_decode(model, dummy_audio, dummy_lengths, sp if 'sp' in locals() else None, max_len=target_decode_len)
            
    if device.type == 'cuda':
        torch.cuda.synchronize()
    end_time = time.time()
    
    avg_inf_time = (end_time - start_time) / num_runs_dec
    inf_rtf = avg_inf_time / audio_len_sec
    print(" Done.")
    print(f"    -> Avg Inference Time (5s audio): {avg_inf_time*1000:.2f} ms")
    print(f"    -> Inference RTF: {inf_rtf:.4f}")
    print(f"    -> Speedup: {1.0/inf_rtf:.2f}x Real-time")
    
    print("-" * 50)
    print("Summary:")
    print(f"Model Parameters: {total_params / 1_000_000:.2f} M")
    print(f"Inference Speed: {1.0/inf_rtf:.1f}x Real-time on {torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'}")
    print("-" * 50)

if __name__ == "__main__":
    benchmark()
