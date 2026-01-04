import sentencepiece as spm
import json
from pathlib import Path
from glob import glob
from tqdm import tqdm
import argparse
import os
import torchaudio

def text_process():
    """处理Emilia-YODAS中文文本数据集"""
    # 配置路径参数
    input_dir = Path("./data/Emilia-YODAS/ZH")
    output_file = Path("./text.txt")

    # 扫描子目录，获取全部JSON文件路径
    json_paths = []
    for subdir in input_dir.glob("ZH-B*"):
        for json_path in subdir.glob("*.json"):
            json_paths.append((json_path))

    # 创建文本缓冲区（提升大文件处理效率）
    text_buffer = []

    # 带异常处理的文件读取
    for file_path in tqdm(json_paths):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)

                # 多层级text字段提取
                text = (
                    data.get("text", "")
                    or data.get("content", {}).get("text", "")
                    or data.get("metadata", {}).get("text", "")
                )

                # 文本标准化处理
                clean_text = text.strip().replace("\r", "").replace("\n", " ")
                if clean_text:
                    text_buffer.append(clean_text)

        except (json.JSONDecodeError, KeyError) as e:
            print(f"解析失败: {file_path} - {str(e)}")
        except Exception as e:
            print(f"未知错误: {file_path} - {str(e)}")

    # 批量写入文件（原子性操作）
    try:
        with open(output_file, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(text_buffer))
        print(f"成功生成: {output_file} ({len(text_buffer)}条记录)")
        return True
    except IOError as e:
        print(f"文件写入失败: {str(e)}")
        return False

def process_aishell(data_dir):
    """处理AISHELL数据集"""
    data_dir = Path(data_dir)
    transcript_path = data_dir / "transcript" / "aishell_transcript_v0.8.txt"
    wav_dir = data_dir / "wav"
    
    print(f"正在处理AISHELL数据，路径: {data_dir}")
    
    # 1. 读取所有文本标注
    transcripts = {}
    with open(transcript_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(maxsplit=1)
            if len(parts) == 2:
                key = parts[0]
                text = parts[1].replace(" ", "") # AISHELL文本带空格，通常中文ASR需要去除
                transcripts[key] = text
    
    print(f"已加载 {len(transcripts)} 条文本标注")

    # 2. 遍历wav目录生成manifest
    sets = ["train", "dev", "test"]
    
    for s in sets:
        subset_dir = wav_dir / s
        output_json = data_dir / f"{s}.json"
        
        manifest = []
        # AISHELL结构: wav/train/S0002/BAC009S0002W0122.wav
        wav_files = list(subset_dir.rglob("*.wav"))
        print(f"正在处理 {s} 集，共 {len(wav_files)} 个文件...")
        
        for wav_path in tqdm(wav_files):
            file_id = wav_path.stem # e.g. BAC009S0002W0122
            if file_id in transcripts:
                try:
                    # 获取音频时长
                    info = torchaudio.info(wav_path)
                    duration = info.num_frames / info.sample_rate
                    
                    manifest.append({
                        "audio_filepath": str(wav_path),
                        "text": transcripts[file_id],
                        "duration": duration
                    })
                except Exception as e:
                    print(f"Error processing {wav_path}: {e}")
            else:
                # print(f"Warning: No transcript for {file_id}")
                pass
        
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
        print(f"已生成 {output_json}，包含 {len(manifest)} 条数据")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="emilia", help="Dataset name: emilia or aishell")
    args = parser.parse_args()

    if args.data == "aishell":
        process_aishell("./data/data_aishell")
    else:
        # text_process() # Emilia text process
        pass

    # 通用分词器训练 (可选，如果需要重新训练Tokenizer)
    # 可以在这里添加根据数据集选择不同Tokenizer训练语料的逻辑
    pass


