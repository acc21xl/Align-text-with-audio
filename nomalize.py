import torch
from pathlib import Path
import os

# --- 文件路径配置 ---
# 你的原始 Text Embeddings 文件路径
INPUT_TEXT_EMB_PATH = "/root/autodl-tmp/processed_data/my_cosyvoice_features/utt2text_emb.pt"
# 规范化后的新文件将保存到这里
OUTPUT_TEXT_EMB_PATH = "/root/autodl-tmp/processed_data/my_cosyvoice_features/utt2text_emb_normalized.pt"

def normalize_text_embedding_keys():
    print(f"--- 正在加载 Text Embeddings 文件: {INPUT_TEXT_EMB_PATH} ---")
    
    if not os.path.exists(INPUT_TEXT_EMB_PATH):
        print(f"❌ 错误：输入文件未找到: {INPUT_TEXT_EMB_PATH}")
        return

    try:
        # 加载数据到 CPU
        utt2text = torch.load(INPUT_TEXT_EMB_PATH, map_location="cpu")
    except Exception as e:
        print(f"❌ 错误：加载文件失败: {e}")
        return

    print(f"✅ 成功加载 {len(utt2text)} 个样本。开始规范化 ID 格式...")
    
    # 初始化新的字典
    utt2text_normalized = {}
    
    # 计数器
    normalized_count = 0
    
    for old_path_key, embedding in utt2text.items():
        try:
            # 使用 pathlib 解析路径，将文件路径转换为 S3 tokens所需的 ID 格式
            path = Path(old_path_key)
            
            # 提取数据集名称 (e.g., train-clean-100)
            split_name = path.parent.parent.parent.name
            # 提取说话者 ID (e.g., 1594)
            speaker_id = path.parent.parent.name
            # 提取章节 ID (e.g., 135914)
            chapter_id = path.parent.name
            # 提取文件 ID (不含后缀, e.g., 1594-135914-0051)
            file_id = path.stem
            
            # 重建出 S3 的冗余格式：split-speaker-chapter-file_id
            new_key = f"{split_name}-{speaker_id}-{chapter_id}-{file_id}"
            
            utt2text_normalized[new_key] = embedding
            normalized_count += 1
            
        except Exception as e:
            print(f"⚠️ 警告：处理键 '{old_path_key}' 时发生错误: {e}。跳过该样本。")
            continue
            
    # 保存新文件
    torch.save(utt2text_normalized, OUTPUT_TEXT_EMB_PATH)
    
    print(f"\n✅ 成功规范化 {normalized_count} 个 ID。")
    print(f"新文件已保存到: {OUTPUT_TEXT_EMB_PATH}")
    
    # 打印一些新的示例 ID 供检查
    print("\n📄 新的 Text Emb 示例 ID 格式 (应该与 S3 匹配):")
    for i, key in enumerate(list(utt2text_normalized.keys())[:5]):
        print(f"  {i+1}: {key}")


if __name__ == "__main__":
    normalize_text_embedding_keys()