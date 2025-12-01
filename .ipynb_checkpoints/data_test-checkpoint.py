import torch
import os
import sys

# --- 训练/验证集文件路径 ---
UTT2_S3_PATH = "/root/autodl-tmp/processed_data/my_cosyvoice_features/utt2speech_token.pt"
UTT2_TEXT_EMB_PATH = "/root/autodl-tmp/processed_data/my_cosyvoice_features/utt2text_emb.pt"
# UTT2_WHISPER_PATH = "/root/autodl-tmp/processed_data/my_cosyvoice_features/utt2whisper.pt" # 39G, 无法加载

# 文件大小阈值 (用于提醒用户)
SIZE_THRESHOLD_MB = 500 * 1024 * 1024 # 500 MB

def load_and_get_keys(path, is_whisper=False):
    """加载 .pt 文件并获取其所有样本 ID 的集合。对大文件发出警告并跳过。"""
    filename = path.split('/')[-1]
    
    if not os.path.exists(path):
        print(f"❌ 错误：文件未找到: {path}")
        return set()

    # 检查文件大小
    file_size = os.path.getsize(path)
    if file_size > SIZE_THRESHOLD_MB and filename.endswith("whisper.pt"):
        # 强制跳过大文件，因为它们会导致内存溢出
        print(f"⚠️ 警告：文件 {filename} 大小为 {file_size/1024**3:.2f} GB，已超过安全阈值。跳过加载以避免 KILLED 错误。")
        return set()

    try:
        # 尝试加载整个文件
        data = torch.load(path, map_location="cpu")
        print(f"✅ 成功加载 {filename}。")
        
        # Whisper 文件的结构是 {'mid': {ID: tensor}, 'final': {ID: tensor}}
        if is_whisper:
            mid_keys = set(data.get('mid', {}).keys())
            final_keys = set(data.get('final', {}).keys())
            keys = mid_keys & final_keys
            print(f"  - 提取 Whisper 键成功。 有效键={len(keys)}")
        
        # 其他文件的结构是 {ID: tensor}
        else:
            keys = set(data.keys())
            print(f"  - 提取键成功。 键数量={len(keys)}")
            
        # 立即删除大型数据变量，强制 PyTorch/Python 释放内存 (虽然对大文件已被跳过，但对小文件仍有用)
        del data
        
        return keys
            
    except Exception as e:
        print(f"❌ 错误：加载文件 {path} 失败：{e}")
        return set()

def main():
    print("--- CosyVoice 特征文件 ID 匹配诊断 (跳过大型 Whisper 文件) ---")
    
    # 1. 仅加载 S3 Tokens 和 Text Embeddings
    s3_keys = load_and_get_keys(UTT2_S3_PATH, is_whisper=False)
    text_keys = load_and_get_keys(UTT2_TEXT_EMB_PATH, is_whisper=False)
    
    # 检查是否成功加载
    if not (s3_keys and text_keys):
        print("\n诊断终止：未能加载所有小型特征文件。")
        return

    # 2. 计算交集和差异
    all_keys_intersection = s3_keys & text_keys
    s3_only = s3_keys - text_keys
    text_only = text_keys - s3_keys
    
    print("\n--- 诊断结果 (S3 Tokens vs Text Embeddings) ---")
    print(f"S3 Tokens 总 ID 数: {len(s3_keys)}")
    print(f"Text Emb 总 ID 数: {len(text_keys)}")
    print("--------------------")
    print(f"S3 和 Text 的共同 ID 数量 (交集): {len(all_keys_intersection)}")
    print(f"S3 Tokens 中独有的 ID 数量: {len(s3_only)}")
    print(f"Text Emb 中独有的 ID 数量: {len(text_only)}")

    if len(all_keys_intersection) == 0:
        print("\n🔴 发现：S3 Tokens 和 Text Embeddings 文件的 ID 集合**完全不匹配**。")
        print("这表明你的两个特征生成脚本之一使用了错误的 ID 列表或命名规范。")
        
        if len(s3_only) > 0:
             print("\n📄 示例 S3 独有 ID (用于格式对比):")
             for i, key in enumerate(list(s3_only)[:5]):
                 print(f"  {i+1}: {key}")
        if len(text_only) > 0:
             print("\n📄 示例 Text 独有 ID (用于格式对比):")
             for i, key in enumerate(list(text_only)[:5]):
                 print(f"  {i+1}: {key}")
                 
    elif len(s3_keys) != len(text_keys) and len(all_keys_intersection) > 0:
         print("\n🟡 发现：S3 Tokens 和 Text Embeddings 文件部分匹配，但数量不一致。")
         print("这可能是因为数据清洗过程中，其中一个特征丢失了样本。")
         
         if len(all_keys_intersection) > 0:
             print("\n📄 示例共同 ID (用于格式对比):")
             for i, key in enumerate(list(all_keys_intersection)[:5]):
                 print(f"  {i+1}: {key}")
         
    else:
        print("\n🟢 发现：S3 Tokens 和 Text Embeddings 文件 ID 数量和内容基本匹配。")
        print("现在可以确定，主要问题是它们的 ID 命名与 39GB 的 Whisper 特征不一致。")
        print("请检查这两个文件 ID 的格式，并手动与你的 Whisper 特征 ID 进行对比。")
        if len(all_keys_intersection) > 0:
             print("\n📄 示例 ID (用于手动与 Whisper 文件 ID 对比):")
             for i, key in enumerate(list(all_keys_intersection)[:5]):
                 print(f"  {i+1}: {key}")


if __name__ == "__main__":
    main()