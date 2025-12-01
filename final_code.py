#!/usr/bin/env python3
import math
import random
from pathlib import Path
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use('Agg')
from cosyvoice.cli.cosyvoice import CosyVoice

import matplotlib.pyplot as plt
import os
import numpy as np

# --- huggingface_hub compatibility patch (for CosyVoice) ---
try:
    import huggingface_hub as _hfh
    if not hasattr(_hfh, "cached_download"):
        from huggingface_hub import hf_hub_download as _hf_hub_download

        def cached_download(*args, **kwargs):
            return _hf_hub_download(*args, **kwargs)

        _hfh.cached_download = cached_download
except Exception:
    pass


# ======================
#  Config
# ======================

UTT2_S3_PATH = "/root/autodl-tmp/processed_data/my_cosyvoice_features/utt2speech_token.pt"
UTT2_TEXT_EMB_PATH = "/root/autodl-tmp/processed_data/my_cosyvoice_features/utt2text_emb.pt"
UTT2_WHISPER_PATH = "/root/autodl-tmp/processed_data/my_cosyvoice_features/utt2whisper.pt"
COSYVOICE_MODEL_DIR = "/root/autodl-fs/model"

# Test split paths (using a different text/whisper path for demonstration)
UTT2_S3_PATH_TEST = UTT2_S3_PATH 
UTT2_TEXT_EMB_PATH_TEST = "/root/autodl-tmp/processed_data/my_cosyvoice_features/utt2text_emb_test.pt"
UTT2_WHISPER_PATH_TEST = "/root/autodl-tmp/processed_data/my_cosyvoice_features/utt2whisper_test.pt"

S3_PAD_ID = 0
S3_VOCAB_SIZE = 4096
BATCH_SIZE = 8
LR = 1e-4
WEIGHT_DECAY = 1e-3
NUM_EPOCHS = 10
GRAD_CLIP = 1.0
TRAIN_RATIO = 0.95
IGNORE_ID = -100

# --- NEW: Model saving path (用于保存最佳模型) ---
MODEL_SAVE_PATH = "best_s3_model.pt"


# ======================
#  CosyVoice LLM wrapper
# ======================

def load_cosyvoice_llm(device):
    # This function loads the LLM component from the CosyVoice model
    cosy = CosyVoice(COSYVOICE_MODEL_DIR)
    return cosy.model.llm.llm

# Helper to move batch tensors to the target device
def move_to_device(batch, device):
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


class SimpleTextSpeechAggregator(nn.Module):
    """
    Q = text_emb      : (B, T_text, D_text)
    K = speech_last   : (B, T_speech, D_last)
    V = speech_mid    : (B, T_speech, D_mid)

    Output:
        z    : (B, T_text, hidden_dim) - aggregated speech feature
        att  : (B, T_text, T_speech) - attention weights
    """
    def __init__(self, text_dim, speech_last_dim, speech_mid_dim, hidden_dim):
        super().__init__()
        # 1) Projection layers for Q, K, V
        self.q_proj = nn.Linear(text_dim, hidden_dim)
        self.k_proj = nn.Linear(speech_last_dim, hidden_dim)
        self.v_proj = nn.Linear(speech_mid_dim, hidden_dim)
        self.hidden_dim = hidden_dim
        

    def forward(self, text_emb, speech_last, speech_mid, speech_mask=None):
        # 1) Project inputs
        Q = self.q_proj(text_emb)      # (B, T_text, D_h)
        K = self.k_proj(speech_last)   # (B, T_speech, D_h)
        V = self.v_proj(speech_mid)    # (B, T_speech, D_h)

        # 2) Compute attention scores (Q * K^T)
        scores = torch.matmul(Q, K.transpose(-2, -1))

        # Scale
        scale_factor = math.sqrt(self.hidden_dim)
        scores = scores / scale_factor

        # 3) Mask out padded positions
        if speech_mask is not None:
            # speech_mask: (B, T_speech). Unsqueeze to align with scores: (B, 1, T_speech)
            mask = speech_mask.unsqueeze(1)
            # Use a very large negative value to zero out softmax for padded positions
            scores.masked_fill_(~mask, float('-inf'))

        # 4) Apply softmax over the last dimension (T_speech) to get attention weights
        att = F.softmax(scores, dim=-1)  # (B, T_text, T_speech)

        # 5) Compute attended representation (Att * V)
        z = torch.matmul(att, V)

        # 6) Return (z, att)
        return z, att
        

class CosyVoiceS3Model(nn.Module):
    """
    CosyVoice LLM + Aggregator for S3 token prediction

    Inputs:
        text_emb    : (B, T_text, D_text)
        speech_last : (B, T_speech, D_last)
        speech_mid  : (B, T_speech, D_mid)
        speech_mask : (B, T_speech) bool
        s3_targets  : (B, T_s3) long

    Outputs:
        loss        : scalar (sum of losses across batch)
        logits      : (B, L, S3_VOCAB_SIZE+1)
        attn        : (B, T_text, T_speech)
        lm_target   : (B, L) long (for debugging/testing)
    """
    def __init__(
        self,
        llm,
        text_dim,
        speech_last_dim,
        speech_mid_dim,
        hidden_dim,
        s3_vocab_size,
        s3_pad_id=0,
        freeze_llm=True,
    ):
        super().__init__()
        self.llm = llm
        self.aggregator = SimpleTextSpeechAggregator(
            text_dim=text_dim,
            speech_last_dim=speech_last_dim,
            speech_mid_dim=speech_mid_dim,
            hidden_dim=hidden_dim,
        )
        self.s3_pad_id = s3_pad_id
        self.s3_vocab_size = s3_vocab_size
        self.s3_vocab_size_with_eos = s3_vocab_size + 1  # EOS is the last index
        self.input_proj = nn.Linear(text_dim, self.llm.output_size())
        self.proj = nn.Linear(self.llm.output_size(), self.s3_vocab_size_with_eos)
        # prefix embeddings (0: sos_eos, 1: task_id)
        self.llm_embedding = nn.Embedding(2, self.llm.output_size()) 
        # speech token embedding (V + 1 to include EOS index, although actual tokens stop at V-1)
        self.speech_embedding = nn.Embedding(self.s3_vocab_size_with_eos, self.llm.output_size())

        # fusion components
        self.ln_text = nn.LayerNorm(text_dim)
        self.ln_z = nn.LayerNorm(hidden_dim)
        self.fuse_alpha = nn.Parameter(torch.tensor(0.0))  # Learnable weight for fusion (sig(0.0) = 0.5 start)

        if freeze_llm:
            for p in self.llm.parameters():
                p.requires_grad = False

    def forward(
        self,
        text_emb,
        speech_last,
        speech_mid,
        speech_mask=None,
        text_mask=None,
        s3_targets=None,
    ):
        # 1) Aggregation + Fusion
        z, attn = self.aggregator(
            text_emb=text_emb,
            speech_last=speech_last,
            speech_mid=speech_mid,
            speech_mask=speech_mask,
        )

        # Apply layernorms
        normed_text_emb = self.ln_text(text_emb)
        normed_z = self.ln_z(z)

        # Calculate fusing weight (sigmoid ensures weight is between 0 and 1)
        w = torch.sigmoid(self.fuse_alpha)

        # Weighted fusion
        fused = (1 - w) * normed_text_emb + w * normed_z

        # ========== LLM Input Construction ==========

        if text_mask is not None:
            # Length of the valid fused text tokens
            text_lens = text_mask.sum(dim=1).to(dtype=torch.int32, device=fused.device)
        else:
            text_lens = torch.full(
                (fused.size(0),),
                fused.size(1),
                dtype=torch.int32,
                device=fused.device,
            )

        # Project fused into llm input space
        fused_llm = self.input_proj(fused)  # (B, T_text, D_llm_in)
        B = fused_llm.size(0)
        device = fused_llm.device

        # prepare prefixes
        # [SOS] (index 0)
        sos_eos_emb = self.llm_embedding.weight[0].reshape(1, 1, -1).expand(B, 1, -1)
        # [TASK] (index 1)
        task_id_emb = self.llm_embedding.weight[1].reshape(1, 1, -1).expand(B, 1, -1)

        # Teacher-forced input S3 tokens
        # Clamp to ensure indices are valid for speech_embedding (0 to V-1)
        speech_ids = s3_targets.clamp(min=0, max=self.s3_vocab_size - 1)  # (B, T_s3)
        speech_embeds = self.speech_embedding(speech_ids)  # (B, T_s3, D_llm_in)

        # Length of the target S3 tokens (excluding padding)
        s3_lens = (s3_targets != self.s3_pad_id).sum(dim=1).to(dtype=torch.int32, device=device)  # (B,)

        # Final LLM input sequence: [SOS] + FUSED_TEXT + [TASK] + S3_TOKENS
        lm_input = torch.cat([sos_eos_emb, fused_llm, task_id_emb, speech_embeds], dim=1)  # (B, L, D)
        
        # Total input length
        lm_input_len = (1 + text_lens + 1 + s3_lens).to(dtype=torch.int32, device=device)  # (B,)

        # Run LLM
        hidden, _ = self.llm(lm_input, lm_input_len)  # (B, L, H)
        logits = self.proj(hidden)                    # (B, L, V+1)

        # 2) Build teacher-forced target (Target is the input sequence shifted right by one)
        B_size, L, _ = logits.size()
        
        # Initialize lm_target with IGNORE_ID
        lm_target = torch.full((B_size, L), IGNORE_ID, dtype=torch.long, device=device)
        
        # EOS token index (S3_VOCAB_SIZE is the V+1 index)
        EOS_ID = self.s3_vocab_size 
        
        for i in range(B_size):
            T_text = text_lens[i].item()
            T_s3 = s3_lens[i].item()
            
            # The LLM output position that corresponds to the [TASK] token input.
            # Index of [TASK] is 1 (SOS) + T_text (FUSED_TEXT).
            target_start_idx = 1 + T_text 
            
            if T_s3 > 0:
                # 1. Target for [TASK] token input is S3_TOKENS[0]
                lm_target[i, target_start_idx] = s3_targets[i, 0]
                
                # 2. Targets for S3_TOKENS[0] to S3_TOKENS[T_s3-2] inputs are S3_TOKENS[1] to S3_TOKENS[T_s3-1]
                if T_s3 > 1:
                    tokens_to_predict = s3_targets[i, 1:T_s3].clone()
                    # The corresponding inputs are S3_TOKENS[0] to S3_TOKENS[T_s3-2], which start at index target_start_idx + 1
                    lm_target[i, target_start_idx + 1 : target_start_idx + T_s3] = tokens_to_predict
                    
                # 3. Target for S3_TOKENS[T_s3-1] input is EOS_ID
                # This input is at index target_start_idx + T_s3 - 1. The target is at the next index:
                lm_target[i, target_start_idx + T_s3] = EOS_ID
        
        # Calculate Cross-Entropy Loss
        logits_flat = logits.view(-1, self.s3_vocab_size_with_eos)
        lm_target_flat = lm_target.view(-1)
        
        # The loss is summed across all valid target positions
        loss = F.cross_entropy(
            logits_flat,
            lm_target_flat,
            ignore_index=IGNORE_ID,
            reduction='sum' 
        )

        
        return loss, logits, attn, lm_target


# ======================
#  Dataset / DataLoader
# ======================

class S3Dataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def collate_fn(batch):
    B = len(batch)
    text_lens = [b["text_emb"].size(0) for b in batch]
    speech_lens = [b["speech_mid"].size(0) for b in batch]
    s3_lens = []
    for b in batch:
        tokens = b["s3_tokens"]
        if torch.is_tensor(tokens):
            s3_lens.append(int(tokens.numel()))
        else:
            s3_lens.append(len(tokens))

    max_T_text = max(text_lens)
    max_T_speech = max(speech_lens)
    max_T_s3 = max(s3_lens)

    text_dim = batch[0]["text_emb"].size(-1)
    d_last = batch[0]["speech_last"].size(-1)
    d_mid = batch[0]["speech_mid"].size(-1)

    text_emb = torch.zeros(B, max_T_text, text_dim)
    speech_last = torch.zeros(B, max_T_speech, d_last)
    speech_mid = torch.zeros(B, max_T_speech, d_mid)
    speech_mask = torch.zeros(B, max_T_speech, dtype=torch.bool)
    s3_targets = torch.full((B, max_T_s3), S3_PAD_ID, dtype=torch.long)
    text_mask = torch.zeros(B, max_T_text, dtype=torch.bool)

    for i, b in enumerate(batch):
        tt = text_lens[i]
        ts = speech_lens[i]
        ts3 = s3_lens[i]

        text_emb[i, :tt] = b["text_emb"]
        speech_last[i, :ts] = b["speech_last"]
        speech_mid[i, :ts] = b["speech_mid"]
        speech_mask[i, :ts] = True
        tokens = b["s3_tokens"]
        if not torch.is_tensor(tokens):
            tokens = torch.as_tensor(tokens, dtype=torch.long)
        else:
            tokens = tokens.to(dtype=torch.long)
        s3_targets[i, :ts3] = tokens[:ts3]
        text_mask[i, :tt] = True

    return {
        "text_emb": text_emb,
        "speech_last": speech_last,
        "speech_mid": speech_mid,
        "speech_mask": speech_mask,
        "s3_targets": s3_targets,
        "text_mask": text_mask,
    }


def load_split_samples(s3_path, text_path, whisper_path):
    """根据特征文件路径加载数据，并只保留所有特征都存在的样本的键的交集"""
    
    paths = [s3_path, text_path, whisper_path]
    
    # === 调试点 1: 路径存在性检查 (上一次的修改) ===
    # 检查文件是否存在
    if not all(Path(p).exists() for p in paths):
        print("--------------------------------------------------")
        print("⚠️ Warning: One or more required feature files are missing!")
        print(f"  S3 Path Exists: {Path(s3_path).exists()}")
        print(f"  Text Path Exists: {Path(text_path).exists()}")
        print(f"  Whisper Path Exists: {Path(whisper_path).exists()}")
        print("--------------------------------------------------")
        return []
    # ===================================================================
    
    # 2. 加载数据
    utt2s3 = torch.load(s3_path, map_location="cpu")
    utt2text = torch.load(text_path, map_location="cpu")
    utt2whisper = torch.load(whisper_path, map_location="cpu")

    # === 调试点 2: 打印加载的字典大小，检查文件是否为空字典 ===
    print(f"\n--- 数据加载统计 ({s3_path.split('/')[-1]}...) ---")
    print(f"  S3 Token 字典大小: {len(utt2s3)}")
    print(f"  Text Emb 字典大小: {len(utt2text)}")
    
    # Whisper 字典是嵌套的，需要特殊处理
    whisper_mid_keys = set(utt2whisper.get('mid', {}).keys())
    whisper_final_keys = set(utt2whisper.get('final', {}).keys())
    print(f"  Whisper Mid Key数量: {len(whisper_mid_keys)}")
    print(f"  Whisper Final Key数量: {len(whisper_final_keys)}")
    # ====================================================================

    # 3. 寻找样本 ID 的交集
    # 仅加载那些四个特征（S3, Text, Whisper-mid, Whisper-final）都存在的 key
    keys = sorted(
        set(utt2s3.keys()) 
        & set(utt2text.keys()) 
        & whisper_mid_keys
        & whisper_final_keys
    )
    
    # === 调试点 3: 打印交集大小，检查是否因为键不匹配导致样本数为 0 ===
    print(f"  所有特征共同拥有的样本 ID 数量 (交集): {len(keys)}")
    # ====================================================================
    
    samples = []

    for key in keys:
        s3_tokens = utt2s3[key]
        text_emb = utt2text[key]
        speech_mid = utt2whisper['mid'][key]
        speech_last = utt2whisper['final'][key]

        # 过滤掉 None 或空 Tensor
        if any(f is None or (torch.is_tensor(f) and f.numel() == 0) for f in [s3_tokens, text_emb, speech_mid, speech_last]):
            continue
        
        # 确保 S3 tokens 是 Tensor
        if not torch.is_tensor(s3_tokens):
             s3_tokens = torch.as_tensor(s3_tokens, dtype=torch.long)

        samples.append({
            "utt_id": key, "text_emb": text_emb, "speech_mid": speech_mid, 
            "speech_last": speech_last, "s3_tokens": s3_tokens,
        })
        
    # === 调试点 4: 打印最终通过过滤的有效样本数 ===
    print(f"  最终有效样本数 (通过空特征过滤): {len(samples)}")
    print("--------------------------------------------------")
    # ====================================================================
    
    return samples

def load_all_data(TRAIN_RATIO=0.95):
    
    # 1. 加载训练/验证集数据
    print("\n--- 正在加载 训练/验证 数据集 ---")
    all_train_valid_samples = load_split_samples(UTT2_S3_PATH, UTT2_TEXT_EMB_PATH, UTT2_WHISPER_PATH)
    
    # 划分训练集和验证集
    random.shuffle(all_train_valid_samples)
    n_train = int(len(all_train_valid_samples) * TRAIN_RATIO)
    train_samples = all_train_valid_samples[:n_train]
    valid_samples = all_train_valid_samples[n_train:]

    # 2. 加载测试集数据
    print("\n--- 正在加载 测试 数据集 ---")
    test_samples = load_split_samples(UTT2_S3_PATH_TEST, UTT2_TEXT_EMB_PATH_TEST, UTT2_WHISPER_PATH_TEST)
    
    return train_samples, valid_samples, test_samples


# ======================
#  Train / Eval / Predict
# ======================

def train_one_epoch(model, dataloader, optimizer, device):
    
    model.train()
    total_loss = 0.0
    total_tokens = 0

    for batch in dataloader:
        optimizer.zero_grad()
        
        batch = move_to_device(batch, device)
        s3_targets = batch["s3_targets"]
        
        # Call the model (loss_sum is the sum of cross-entropy loss over all valid tokens in the batch)
        loss_sum, _, _, lm_target = model(
            text_emb=batch["text_emb"],
            speech_last=batch["speech_last"],
            speech_mid=batch["speech_mid"],
            speech_mask=batch["speech_mask"],
            text_mask=batch["text_mask"],
            s3_targets=s3_targets,
        )

        # Backprop
        loss_sum.backward()
        
        # Clip gradients
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        
        # Update weights
        optimizer.step()

        # Count valid tokens for normalization (target positions = S3 length + 1 EOS token)
        num_predicted_tokens = (lm_target != IGNORE_ID).sum().item()
        
        if num_predicted_tokens > 0:
            total_loss += loss_sum.item()
            total_tokens += num_predicted_tokens

    # Return average loss per token (equivalent to cross-entropy loss)
    return total_loss / total_tokens if total_tokens > 0 else 0.0


@torch.no_grad()
def eval_one_epoch(model, dataloader, device):
    
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for batch in dataloader:
        batch = move_to_device(batch, device)
        s3_targets = batch["s3_targets"]
        
        # Call the model
        loss_sum, _, _, lm_target = model(
            text_emb=batch["text_emb"],
            speech_last=batch["speech_last"],
            speech_mid=batch["speech_mid"],
            speech_mask=batch["speech_mask"],
            text_mask=batch["text_mask"],
            s3_targets=s3_targets,
        )

        # Count valid tokens for normalization
        num_predicted_tokens = (lm_target != IGNORE_ID).sum().item()
        
        if num_predicted_tokens > 0:
            total_loss += loss_sum.item()
            total_tokens += num_predicted_tokens

    return total_loss / total_tokens if total_tokens > 0 else 0.0


def test_one_epoch(model, dataloader, device):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    total_correct = 0

    for batch in dataloader:
        batch = move_to_device(batch, device)
        s3_targets = batch["s3_targets"]
        
        # 调用模型，获取 loss_sum, logits 和 lm_target
        loss_sum, logits, _, lm_target = model(
            text_emb=batch["text_emb"], speech_last=batch["speech_last"], speech_mid=batch["speech_mid"],
            speech_mask=batch["speech_mask"], text_mask=batch["text_mask"], s3_targets=s3_targets,
        )

        # --- Top-1 准确率计算 ---
        predictions = torch.argmax(logits, dim=-1) # (B, L)
        valid_tokens_mask = (lm_target != IGNORE_ID)
        
        # Correct predictions where prediction equals target AND target is valid
        correct_predictions = (predictions == lm_target) & valid_tokens_mask
        
        # 统计
        num_predicted_tokens = valid_tokens_mask.sum().item()
        total_correct += correct_predictions.sum().item()
        
        # --- 损失统计 ---
        if num_predicted_tokens > 0:
            total_loss += loss_sum.item()
            total_tokens += num_predicted_tokens

    avg_loss = total_loss / total_tokens if total_tokens > 0 else 0.0
    accuracy = total_correct / total_tokens if total_tokens > 0 else 0.0

    return avg_loss, accuracy


def plot_and_save_loss(epochs, train_losses, valid_losses, filename='loss_curve.png'):
    
    # 检查数据长度是否匹配
    if not (len(epochs) == len(train_losses) == len(valid_losses)):
        print("错误：Epochs, Train Loss 和 Valid Loss 列表的长度必须一致！绘图失败。")
        return

    plt.style.use('seaborn-v0_8-darkgrid')
    plt.figure(figsize=(10, 6))

    # 绘制训练损失曲线
    plt.plot(epochs, train_losses, marker='o', linestyle='-', color='skyblue', label='Training Loss')

    # 绘制验证损失曲线
    plt.plot(epochs, valid_losses, marker='s', linestyle='--', color='salmon', label='Validation Loss')

    # 添加标题和标签
    plt.title('Training and Validation Loss Curve', fontsize=16)
    plt.xlabel('Epoch', fontsize=14)
    plt.ylabel('Loss per Token (Cross Entropy)', fontsize=14)

    # 调整 X 轴刻度
    try:
        # Use integers for epochs
        plt.xticks(np.arange(1, len(epochs) + 1, max(1, len(epochs) // 10))) 
    except Exception:
        plt.xticks(epochs)

    # 添加图例
    plt.legend(fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.tight_layout()

    # 保存图片
    plt.savefig(filename, dpi=300)

    print(f"\n loss curve image saved as ：{os.path.abspath(filename)}")


@torch.no_grad()
def predict_s3(model, text_emb, speech_last, speech_mid, device):
    """
    Implements autoregressive decoding (greedy search) to generate S3 tokens.

    text_emb    : (T_text, D_text)
    speech_last : (T_speech, D_last)
    speech_mid  : (T_speech, D_mid)

    Return:
        pred_s3 : (L,) long (until EOS or max_steps)
    """
    model.eval()
    
    # 1) Add batch dimension and move inputs to device
    text_emb = text_emb.unsqueeze(0).to(device)  # (1, T_text, D_text)
    speech_last = speech_last.unsqueeze(0).to(device)  # (1, T_speech, D_last)
    speech_mid = speech_mid.unsqueeze(0).to(device)  # (1, T_speech, D_mid)
    
    # 2) Create a full-True speech_mask
    T_speech = speech_mid.size(1)
    speech_mask = torch.ones(1, T_speech, dtype=torch.bool, device=device)
    
    # 3) Reuse the aggregator + fusion
    z, _ = model.aggregator(
        text_emb=text_emb,
        speech_last=speech_last,
        speech_mid=speech_mid,
        speech_mask=speech_mask,
    )
    
    # Apply LayerNorms
    normed_text_emb = model.ln_text(text_emb)
    normed_z = model.ln_z(z)
    
    # Calculate fusion weight
    w = torch.sigmoid(model.fuse_alpha)
    
    fused = (1 - w) * normed_text_emb + w * normed_z
    
    # Project fused into llm input space
    fused_llm = model.input_proj(fused)

    # 4) Build initial sequence: [SOS], FUSED_TEXT, [TASK]
    T_text = fused_llm.size(1)
    
    # prepare prefixes
    sos_emb = model.llm_embedding.weight[0].reshape(1, 1, -1)  # [SOS]
    task_emb = model.llm_embedding.weight[1].reshape(1, 1, -1)  # [TASK]

    # Initial LLM input
    lm_input = torch.cat([sos_emb, fused_llm, task_emb], dim=1)  # (1, 2 + T_text, D_llm_in)
    
    # Decoding loop setup
    generated_ids = []
    max_steps = max(100, 4 * T_text) # Heuristic max length
    EOS_ID = model.s3_vocab_size
    
    # 5) Autoregressive generation
    for step in range(max_steps):
        T_current = lm_input.size(1)
        # Sequence length for the LLM
        lm_input_len = torch.tensor([T_current], dtype=torch.int32, device=device)
        
        # Run LLM
        hidden, _ = model.llm(lm_input, lm_input_len)  # (1, T_current, H)
        
        # Project to logits
        logits = model.proj(hidden)  # (1, T_current, V+1)
        
        # Take last-step logits (the one corresponding to the last input token)
        last_logits = logits[0, -1, :]  # (V+1,)
        next_id = torch.argmax(last_logits).item()
        
        if next_id == EOS_ID:
            break
            
        # Clamp next_id to be within the S3 vocabulary (0 to V-1) before embedding
        # The EOS_ID should not be clamped here, only if we allowed it, but EOS breaks)
        next_id_clamped = min(next_id, model.s3_vocab_size - 1)
        
        # Embed the predicted token
        next_id_tensor = torch.tensor([[next_id_clamped]], dtype=torch.long, device=device)
        next_emb = model.speech_embedding(next_id_tensor)  # (1, 1, D_llm_in)
        
        # append to lm_input for the next step
        lm_input = torch.cat([lm_input, next_emb], dim=1)
        
        # append the predicted ID (including non-clamped if we allowed it, but EOS breaks)
        generated_ids.append(next_id)

    # 6) Collect all generated ids into a 1D LongTensor on CPU and return.
    return torch.as_tensor(generated_ids, dtype=torch.long).cpu()


# ======================
#  Main Execution
# ======================

def main():
    # Set device (CUDA if available, else CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. 路径存在性检查 (用于诊断文件是否缺失)
    print("\nChecking required data file paths:")
    paths_to_check = [
        ("Train/Valid S3 Tokens", UTT2_S3_PATH),
        ("Train/Valid Text Embeddings", UTT2_TEXT_EMB_PATH),
        ("Train/Valid Whisper Features", UTT2_WHISPER_PATH),
        ("Test Text Embeddings", UTT2_TEXT_EMB_PATH_TEST),
        ("Test Whisper Features", UTT2_WHISPER_PATH_TEST),
    ]
    all_exist = True
    for name, path in paths_to_check:
        p = Path(path)
        exists = p.exists()
        print(f"  {name} ({path}): {'✅ Exists' if exists else '❌ MISSING'}")
        if not exists:
            all_exist = False

    if not all_exist:
        print("\nFATAL ERROR: One or more data files are missing. Please verify the paths configured above!")
        return
    
    # 2. Load Data
    train_samples, valid_samples, test_samples = load_all_data(TRAIN_RATIO) 
    print(f"\nLoaded {len(train_samples)} training, {len(valid_samples)} validation, and {len(test_samples)} test samples.")

    # 3. 检查样本集是否为空 (如果前面交集/过滤出现问题，会在这里中断)
    if not train_samples or not valid_samples:
        print("Error: Training or validation sample set is empty. Cannot proceed with training.")
        print("请检查上面的 '所有特征共同拥有的样本 ID 数量' 是否为 0。如果为 0，请检查您的数据生成过程和样本 ID 的匹配情况。")
        return
    # ===================================================================================================================

    # 4. Build DataLoaders
    train_loader = DataLoader(S3Dataset(train_samples), batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    valid_loader = DataLoader(S3Dataset(valid_samples), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    # The test loader will only be used later, so it's fine if it's empty, but we check if we have test data
    if len(test_samples) > 0:
        test_loader = DataLoader(S3Dataset(test_samples), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    else:
        test_loader = None
        
    # Initialize loss history
    history_epochs = []
    history_train_loss = []
    history_valid_loss = []
    
    # 5. Model Initialization
    example = train_samples[0]
    text_dim = example["text_emb"].size(-1)
    d_last = example["speech_last"].size(-1)
    d_mid = example["speech_mid"].size(-1)
    
    print("Loading CosyVoice LLM...")
    llm = load_cosyvoice_llm(device)

    model = CosyVoiceS3Model(
        llm=llm, text_dim=text_dim, speech_last_dim=d_last, speech_mid_dim=d_mid,
        hidden_dim=text_dim, s3_vocab_size=S3_VOCAB_SIZE, s3_pad_id=S3_PAD_ID, freeze_llm=True,
    ).to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"Total trainable parameters: {sum(p.numel() for p in trainable_params)}")
    optimizer = torch.optim.AdamW(trainable_params, lr=LR, weight_decay=WEIGHT_DECAY)

    print(f"Starting training for {NUM_EPOCHS} epochs...")
    best_valid_loss = float('inf')

    # 6. Training Loop and Model Saving
    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        valid_loss = eval_one_epoch(model, valid_loader, device)
        print(f"Epoch {epoch:02d} | train_loss/token = {train_loss:.4f} | valid_loss/token = {valid_loss:.4f}")

        history_epochs.append(epoch)
        history_train_loss.append(train_loss)
        history_valid_loss.append(valid_loss)
        
        # Save the best model based on validation loss
        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            # Only save the state dict of the trainable components (excluding frozen LLM)
            save_dict = {k: v for k, v in model.state_dict().items() if 'llm.' not in k}
            torch.save(save_dict, MODEL_SAVE_PATH)
            print(f"Model saved to {MODEL_SAVE_PATH} (Epoch {epoch}, Best Loss: {best_valid_loss:.4f})")

    print("\nTraining completed. Generating loss curve plot...")
    plot_and_save_loss(history_epochs, history_train_loss, history_valid_loss)
    
    # 7. Load Best Model for Final Test
    if os.path.exists(MODEL_SAVE_PATH):
        print(f"\nLoading best model state from {MODEL_SAVE_PATH}...")
        state_dict = torch.load(MODEL_SAVE_PATH, map_location=device)
        
        # Filter state_dict to only include keys present in the model's state_dict
        filtered_state_dict = {k: v for k, v in state_dict.items() if k in model.state_dict()}
        
        model_state = model.state_dict()
        model_state.update(filtered_state_dict) # Update only the trainable parameters
        model.load_state_dict(model_state)
    else:
        print(f"Warning: Best model file '{MODEL_SAVE_PATH}' not found. Testing with the final epoch model.")

    # 8. Run Final Test
    if test_loader is not None and len(test_samples) > 0:
        print("\n==================================")
        print(f"Running Final Test on test split ({len(test_samples)} samples)...")
        
        final_test_loss, final_test_accuracy = test_one_epoch(model, test_loader, device) 
        
        print("==================================")
        print(f"Final Test Loss/token: {final_test_loss:.4f}")
        print(f"Top-1 S3-Token Accuracy: {final_test_accuracy:.4f}")
        print("==================================")
    else:
        print("\nSkipping final test: No test samples loaded.")


if __name__ == "__main__":
    main()