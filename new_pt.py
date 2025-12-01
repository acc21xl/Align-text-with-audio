import torch
import os

# --- 文件路径配置 (请确保这些路径是正确的) ---
UTT2_S3_PATH = "/root/autodl-tmp/processed_data/my_cosyvoice_features/utt2speech_token.pt"
# ⚠️ 关键更新：使用已规范化的 Text Embeddings 文件
UTT2_TEXT_EMB_PATH = "/root/autodl-tmp/processed_data/my_cosyvoice_features/utt2text_emb_normalized.pt"
UTT2_WHISPER_PATH = "/root/autodl-tmp/processed_data/my_cosyvoice_features/utt2whisper.pt"
OUTPUT_WHISPER_PATH = "/root/autodl-tmp/processed_data/my_cosyvoice_features/utt2whisper_subset.pt"


def normalize_key(k: str):
    """
    使用你的 ID 规范化逻辑，用于处理不同文件中的 ID 格式差异。
    """
    # 这里的 normalize_key 主要用于清理 S3/Whisper 文件中可能残留的后缀/空格
    return k.replace(".wav", "").replace(".flac", "").strip()


def create_whisper_subset():
    print("--- 正在进行 Whisper 特征子集化 ---")
    
    # 1. 加载较小的 S3 和 Text 文件，确定最终需要保留的 key 集合
    try:
        utt2s3 = torch.load(UTT2_S3_PATH, map_location="cpu")
        utt2text = torch.load(UTT2_TEXT_EMB_PATH, map_location="cpu")
    except Exception as e:
        print(f"❌ 错误：加载 S3 或 Text 文件失败: {e}")
        return

    # 应用规范化
    # Text 文件 ID 已经被 normalize_text_keys.py 修复，但这里为了安全对两个文件都运行一遍清理。
    utt2s3_normalized = {normalize_key(k): v for k, v in utt2s3.items()}
    utt2text_normalized = {normalize_key(k): v for k, v in utt2text.items()}
    
    # 计算交集：这确定了我们最终需要保留的 key
    required_keys = set(utt2s3_normalized.keys()) & set(utt2text_normalized.keys())
    
    if not required_keys:
        print("❌ 错误：S3 和 Text 文件中找不到共同的样本 ID。无法创建子集。")
        return
        
    print(f"✅ 确定需要保留 {len(required_keys)} 个样本的 Whisper 特征。")

    # 2. 尝试加载巨大的 Whisper 文件 (高内存风险操作)
    print(f"--- ⚠️ 警告：正在加载 39GB 的原始 Whisper 文件: {UTT2_WHISPER_PATH} ---")
    try:
        # 使用 'cpu' map_location 避免 GPU 内存爆炸
        utt2whisper_all = torch.load(UTT2_WHISPER_PATH, map_location="cpu")
    except Exception as e:
        print(f"❌ 严重错误：加载原始 Whisper 文件失败，通常是由于内存不足 ('Killed')。请升级你的机器配置。错误信息: {e}")
        return
    
    print("✅ 原始 Whisper 文件加载完成。开始筛选...")

    # 3. 筛选并规范化 key
    utt2whisper_subset = {'mid': {}, 'final': {}}
    
    total_found = 0
    
    for feature_type in ['mid', 'final']:
        whisper_dict = utt2whisper_all.get(feature_type, {})
        for old_key, feature in whisper_dict.items():
            # 必须对 Whisper 文件的原始 key 也进行规范化
            normalized_key = normalize_key(old_key)
            
            if normalized_key in required_keys:
                utt2whisper_subset[feature_type][normalized_key] = feature
                total_found += 1
    
    # 打印最终统计
    final_count = len(utt2whisper_subset['mid'])
    print(f"✅ 筛选完成。最终子集大小：{final_count} 个样本。")

    # 4. 保存子集文件
    torch.save(utt2whisper_subset, OUTPUT_WHISPER_PATH)
    print(f"🎉 成功保存 Whisper 子集文件到: {OUTPUT_WHISPER_PATH}")

    # 打印示例 ID 供对比
    print("\n📄 筛选后的 Whisper 示例 ID:")
    for i, key in enumerate(list(utt2whisper_subset['mid'].keys())[:5]):
        print(f"  {i+1}: {key}")
        
    # 清理内存
    del utt2whisper_all
    torch.cuda.empty_cache()


if __name__ == "__main__":
    create_whisper_subset()