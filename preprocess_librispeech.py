import argparse
import json
from pathlib import Path
import torchaudio
import torch
from tqdm import tqdm

# 此脚本用于遍历 LibriSpeech 数据集，将 FLAC/WAV 文件
# 与其转录文本配对，进行重采样检查，并生成 JSONL 清单文件。

def load_audio(path, target_sr=16000):
    """
    加载音频文件并重采样到目标采样率 (16kHz)。
    
    Args:
        path (str): 音频文件路径。
        target_sr (int): 目标采样率。
        
    Returns:
        torch.Tensor: 重采样后的音频波形 (1, T)。
    """
    try:
        audio, sr = torchaudio.load(path)
        if sr != target_sr:
            # 执行重采样
            resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
            audio = resampler(audio)
        
        # 转换为单声道
        if audio.shape[0] > 1:
            audio = audio.mean(0, keepdim=True)
            
        return audio
    except Exception as e:
        print(f"警告: 无法加载或处理音频文件 {path}. 错误: {e}")
        return None

def create_and_preprocess_manifest(data_dir, output_path, subset_ids=None):
    """
    遍历 LibriSpeech 目录，创建清单，并对音频进行重采样检查。
    
    Args:
        data_dir (str): LibriSpeech 数据集的根目录 (例如, 'autodl-fs/LibriSpeech/train-clean-100')。
        output_path (str): 生成的 JSONL 清单文件的路径。
        subset_ids (list, optional): 仅处理指定的 speaker ID 列表。None 表示处理所有。
    """
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        print(f"错误: 目录不存在: {data_dir}")
        return

    manifest = []
    
    # 查找 speaker 目录
    speaker_dirs = [d for d in data_dir.iterdir() if d.is_dir()]

    if subset_ids:
        # 筛选指定的子集
        speaker_dirs = [d for d in speaker_dirs if d.name in subset_ids]
    
    if not speaker_dirs:
        print(f"错误: 在 {data_dir} 中找不到任何 speaker 目录，或指定的子集 ({subset_ids}) 不存在。")
        return

    print(f"找到 {len(speaker_dirs)} 个 speaker 目录进行处理...")

    for speaker_dir in speaker_dirs:
        # 在每个 speaker 目录下查找所有的 chapter 目录
        chapter_dirs = [d for d in speaker_dir.iterdir() if d.is_dir()]
        
        for chapter_dir in chapter_dirs:
            # 查找转录文件
            transcription_files = list(chapter_dir.glob("*.trans.txt"))
            
            if not transcription_files:
                # 这种情况下，可能只有 FLAC/WAV 文件，但没有转录文件，跳过
                continue 
            
            trans_file = transcription_files[0] # 每个 chapter 应该只有一个 .trans.txt

            try:
                with open(trans_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                            
                        # LibriSpeech 的每行格式为: <UTT_ID> <TRANSCRIPTION>
                        # 例如: 103-1240-0000 IN THIS RESPECT THEY RESEMBLED...
                        utt_id, *words = line.split()
                        transcription = " ".join(words).lower() # 统一使用小写

                        # 构造 FLAC/WAV 文件的路径 (优先 FLAC)
                        audio_filename_flac = f"{utt_id}.flac"
                        audio_filename_wav = f"{utt_id}.wav"
                        
                        audio_path = chapter_dir / audio_filename_flac
                        if not audio_path.is_file():
                            audio_path = chapter_dir / audio_filename_wav
                            if not audio_path.is_file():
                                print(f"警告: 找不到音频文件 ({audio_filename_flac} 或 {audio_filename_wav})，跳过 {utt_id}")
                                continue

                        # 1.2 Resample all audio to 16 kHz using torchaudio.
                        # 这里我们只检查它是否可加载并重采样，不存储波形数据
                        waveform = load_audio(str(audio_path), target_sr=16000)
                        if waveform is None:
                            continue

                        # 1.2 Store paired data as (audio, transcription) tuples into a .jsonl file.
                        manifest.append({
                            "utt_id": utt_id,
                            "audio_path": str(audio_path), # 存储路径，方便后续特征提取时加载重采样
                            "text": transcription,
                            # Optional: "audio_duration": waveform.size(-1) / 16000.0,
                        })

            except Exception as e:
                print(f"处理文件 {trans_file} 时出错: {e}")

    # 将清单写入 JSONL 文件
    with open(output_path, 'w', encoding='utf-8') as f:
        for item in manifest:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    print(f"\n成功创建清单文件：{output_path}")
    print(f"共包含 {len(manifest)} 个 (audio, text) 配对。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="为 LibriSpeech 创建 JSONL 清单文件并进行预处理检查。")
    parser.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="LibriSpeech 数据集子集的根目录 (例如: /root/autodl-fs/LibriSpeech/train-clean-100)"
    )
    parser.add_argument(
        "--output_path",
        type=str,
        required=True,
        help="输出的 JSONL 清单文件的路径 (例如: train_subset_manifest.jsonl)"
    )
    parser.add_argument(
        "--subset_ids",
        type=str,
        nargs='+',
        default=None,
        help="要处理的 speaker ID 列表 (例如: 103 104 105)。默认为 None (处理所有)。"
    )
    args = parser.parse_args()
    create_and_preprocess_manifest(args.data_dir, args.output_path, args.subset_ids)

# 运行示例（在命令行中）：
# 1. 仅处理 speaker ID 103 的数据 (满足 subset 要求)
# python preprocess_librispeech.py --data_dir /root/autodl-fs/LibriSpeech/train-clean-100 --output_path train_subset_manifest.jsonl --subset_ids 103
# python preprocess_librispeech.py --data_dir /root/autodl-fs/LibriSpeech/test-clean --output_path test_manifest.jsonl --subset_ids 103 237 260 121 1221 1995 2830 4077
# 2. 处理所有数据
# python preprocess_librispeech.py --data_dir /root/autodl-fs/LibriSpeech/train-clean-100 --output_path train_all_manifest.jsonl