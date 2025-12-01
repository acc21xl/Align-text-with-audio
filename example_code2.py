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

UTT2_S3_PATH_TEST = UTT2_S3_PATH 
UTT2_TEXT_EMB_PATH_TEST = "/root/autodl-tmp/processed_data/my_cosyvoice_features/utt2text_emb_test.pt"
UTT2_WHISPER_PATH_TEST = "/root/autodl-tmp/processed_data/my_cosyvoice_features/utt2whisper_test.pt"

S3_PAD_ID = 0
S3_VOCAB_SIZE = 4096
BATCH_SIZE = 4
LR = 1e-4
WEIGHT_DECAY = 1e-3
NUM_EPOCHS = 10
GRAD_CLIP = 1.0
TRAIN_RATIO = 0.95
IGNORE_ID = -100


# ======================
#  CosyVoice LLM wrapper
# ======================

def load_cosyvoice_llm(device):
    cosy = CosyVoice(COSYVOICE_MODEL_DIR)
    return cosy.model.llm.llm

#1
def move_to_device(batch, device):
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

class SimpleTextSpeechAggregator(nn.Module):
    """
    Q = text_emb         : (B, T_text, D_text)
    K = speech_last      : (B, T_speech, D_last)
    V = speech_mid       : (B, T_speech, D_mid)

    Output:
        z   : (B, T_text, hidden_dim)
        att : (B, T_text, T_speech)
    """
    def __init__(self, text_dim, speech_last_dim, speech_mid_dim, hidden_dim):
        super().__init__()
        #################
        # TODO (init):
        # Implement three Linear layers:
        #   self.q_proj: text_dim        -> hidden_dim
        #   self.k_proj: speech_last_dim -> hidden_dim
        #   self.v_proj: speech_mid_dim  -> hidden_dim
        #
        # Hint: use nn.Linear(in_features, out_features).
        #################
        # your code here
        #################
        self.q_proj = nn.Linear(text_dim, hidden_dim)
        self.k_proj = nn.Linear(speech_last_dim, hidden_dim)
        self.v_proj = nn.Linear(speech_mid_dim, hidden_dim)
        self.hidden_dim = hidden_dim
        

    def forward(self, text_emb, speech_last, speech_mid, speech_mask=None):
        #################
        # TODO (forward):
        # Implement scaled dot-product attention from text to speech:
        #
        # 1) Project inputs:
        #       Q = ...
        #       K = ...
        #       V = ...
        #
        # 2) Compute attention scores
        #
        # 3) If speech_mask is given (True = valid, False = pad),
        #    mask out padded positions in `scores` with a large negative value
        #    before softmax.
        #
        # 4) Apply softmax over the last dimension to get attention weights:
        #       att = ...
        #
        # 5) Compute attended representation:
        #       z = ...
        #
        # 6) Return (z, att).
        #################
        # your code here
        #################
        Q = self.q_proj(text_emb)  # (B, T_text, D_h)
        K = self.k_proj(speech_last)  # (B, T_speech, D_h)
        V = self.v_proj(speech_mid)  # (B, T_speech, D_h)

        #compute attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1))

        #scale
        scale_factor = math.sqrt(self.hidden_dim)
        scores = scores / scale_factor

        #mask out padded positions
        if speech_mask is not None:
            mask = speech_mask.unsqueeze(1)
            # Fill masked positions
            scores.masked_fill_(~mask, float('-inf'))

        #softmax
        att = F.softmax(scores, dim=-1)  # (B, T_text, T_speech)

        #compute attended representation
        z = torch.matmul(att, V)

        return z, att
        
        


class CosyVoiceS3Model(nn.Module):
    """
    CosyVoice LLM + aggregator

    Inputs:
        text_emb    : (B, T_text, D_text)
        speech_last : (B, T_speech, D_last)
        speech_mid  : (B, T_speech, D_mid)
        speech_mask : (B, T_speech) bool
        s3_targets  : (B, T_s3) long

    Outputs:
        loss        : scalar 
        logits      : (B, T_text, S3_VOCAB_SIZE)
        attn        : (B, T_text, T_speech)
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
        self.s3_vocab_size_with_eos = s3_vocab_size + 1  # extra EOS like STAGE1_TRAIN
        self.input_proj = nn.Linear(text_dim, self.llm.output_size())
        self.proj = nn.Linear(self.llm.output_size(), self.s3_vocab_size_with_eos)
        # prefix embeddings to mimic [SOS/EOS] and [TASK] in STAGE1_TRAIN
        self.llm_embedding = nn.Embedding(2, self.llm.output_size())  # 0: sos_eos, 1: task_id
        # speech token embedding for teacher forcing (V + 1 to include EOS index)
        self.speech_embedding = nn.Embedding(self.s3_vocab_size_with_eos, self.llm.output_size())

        # fusion: add normalization and learnable weight (minimal change)
        self.ln_text = nn.LayerNorm(text_dim)
        self.ln_z = nn.LayerNorm(hidden_dim)
        self.fuse_alpha = nn.Parameter(torch.tensor(0.0))  # sigmoid(0)=0.5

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
        #################
        # TODO (step 1: aggregation + fusion):
        #
        # 1) Call the aggregator:
        #       z, attn = ...
        #
        # 2) Fuse text embeddings and aggregated speech:
        #       w = ...
        #       fused = ...
        #
        # Shapes:
        #   z, fused : ...
        #   attn     : ...
        #################
        # your code here (z, attn, fused)
        #################

        z, attn = self.aggregator(
            text_emb=text_emb,
            speech_last=speech_last,
            speech_mid=speech_mid,
            speech_mask=speech_mask,
        )

        #apply layernorms
        normed_text_emb = self.ln_text(text_emb)
        normed_z = self.ln_z(z)


        #calculate fusing weight
        w = torch.sigmoid(self.fuse_alpha)

        fused = (1 - w) * normed_text_emb + w * normed_z

        # ========== Below: text lengths and LLM input construction ==========

        if text_mask is not None:
            text_lens = text_mask.sum(dim=1).to(dtype=torch.int32, device=fused.device)
        else:
            text_lens = torch.full(
                (fused.size(0),),
                fused.size(1),
                dtype=torch.int32,
                device=fused.device,
            )

        # project fused into llm input space
        fused_llm = self.input_proj(fused)  # (B, T_text, D_llm_in)
        B = fused_llm.size(0)
        device = fused_llm.device

        # prepare prefixes
        sos_eos_emb = self.llm_embedding.weight[0].reshape(1, 1, -1).expand(B, 1, -1)
        task_id_emb = self.llm_embedding.weight[1].reshape(1, 1, -1).expand(B, 1, -1)

        speech_ids = s3_targets.clamp(min=0, max=self.s3_vocab_size - 1)  # (B, T_s3)
        speech_embeds = self.speech_embedding(speech_ids)  # (B, T_s3, D_llm_in)

        s3_lens = (s3_targets != self.s3_pad_id).sum(dim=1).to(dtype=torch.int32, device=device)  # (B,)

        lm_input = torch.cat([sos_eos_emb, fused_llm, task_id_emb, speech_embeds], dim=1)  # (B, L, D)
        lm_input_len = (1 + text_lens + 1 + s3_lens).to(dtype=torch.int32, device=device)  # (B,)

        hidden, _ = self.llm(lm_input, lm_input_len)  # (B, L, H)
        logits = self.proj(hidden)                    # (B, L, V+1)

        #################
        # TODO (targets + loss):
        #
        # Build teacher-forced target `lm_target` and compute cross-entropy loss:
        #   - L = lm_input.size(1)
        #   - Build `lm_target` of shape (B, L) initialized with IGNORE_ID
        #   - For each batch i:
        #       * prefix_len = 2 + text_lens[i]  # [SOS] + fused_len + [TASK]
        #       * If slen > 1, copy s3_targets[i, :slen-1] to
        #         lm_target[i, prefix_len : prefix_len + slen - 1]
        #       * Write EOS (value = s3_vocab_size) at lm_target[i, prefix_len + slen - 1]
        #   - Calculate the Cross-Entropy Loss:
        #
        # your code here (lm_target, loss)
        #################

        B_size, L, _ = logits.size()
        
        # Initialize lm_target
        lm_target = torch.full((B_size, L), IGNORE_ID, dtype=torch.long, device=device)
        
        # EOS token index
        EOS_ID = self.s3_vocab_size 
        
        for i in range(B_size):
            T_text = text_lens[i].item()
            T_s3 = s3_lens[i].item()
            
            # Start of target indices
            target_start_idx = 1 + T_text 
            
            if T_s3 > 0:
                # Target for the token
                lm_target[i, target_start_idx] = s3_targets[i, 0]
                
                # Targets for 0 to T_s3-2
                if T_s3 > 1:
                    tokens_to_predict = s3_targets[i, 1:T_s3].clone()
                    lm_target[i, target_start_idx + 1 : target_start_idx + T_s3] = tokens_to_predict
                    
                # Target for T_s3-1
                # Target index: target_start_idx + T_s3
                lm_target[i, target_start_idx + T_s3] = EOS_ID
        
        # Calculate Cross-Entropy Loss
        logits_flat = logits.view(-1, self.s3_vocab_size_with_eos)
        lm_target_flat = lm_target.view(-1)
        
        loss = F.cross_entropy(
            logits_flat,
            lm_target_flat,
            ignore_index=IGNORE_ID,
            reduction='sum' 
        )

        
        return loss, logits, attn, lm_target #2 lm_target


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


def load_samples():
    utt2s3 = torch.load(UTT2_S3_PATH, map_location="cpu")
    utt2text = torch.load(UTT2_TEXT_EMB_PATH, map_location="cpu")
    utt2whisper = torch.load(UTT2_WHISPER_PATH, map_location="cpu")

    keys = sorted(set(utt2s3.keys()) & set(utt2text.keys()) & set(utt2whisper['mid'].keys()) & set(utt2whisper['final'].keys()))
    samples = []

    for key in keys:
        s3_tokens = utt2s3[key]                         # 1D long tensor
        text_emb = utt2text[key]                        # (T_text, D_text)
        speech_mid = utt2whisper['mid'][key]            # (T_speech, D_mid)
        speech_last = utt2whisper['final'][key]          # (T_speech, D_last)

        if (s3_tokens is None) or (text_emb is None) or (speech_mid is None) or (speech_last is None):
            continue
        if (getattr(text_emb, "numel", lambda: 0)() == 0) or (getattr(speech_mid, "numel", lambda: 0)() == 0) or (getattr(speech_last, "numel", lambda: 0)() == 0):
            continue

        samples.append({
            "utt_id": key,
            "text_emb": text_emb,
            "speech_mid": speech_mid,
            "speech_last": speech_last,
            "s3_tokens": s3_tokens,
        })
    return samples

def normalize_key(k):
    """
    支持:
    - '1089-134686-0000'
    - '/root/.../1089-134686-0000.flac'
    - 'clean/260/123440/260-123440-0000.flac'
    """
    base = os.path.basename(k)              # 1089-134686-0000.flac
    core = os.path.splitext(base)[0]        # 1089-134686-0000
    return core

    
#3 load_split
def load_split_samples(s3_path, text_path, whisper_path):
    """根据特征文件路径加载数据，并只保留所有特征都存在的样本的键的交集"""
    # 假设 torch 已经被正确导入

    
    paths = [s3_path, text_path, whisper_path]
    
    utt2s3 = torch.load(s3_path, map_location="cpu")
    utt2text = torch.load(text_path, map_location="cpu")
    utt2whisper = torch.load(whisper_path, map_location="cpu")

    utt2s3 = {normalize_key(k): v for k, v in utt2s3.items()}
    utt2text = {normalize_key(k): v for k, v in utt2text.items()}
    utt2whisper['mid'] = {normalize_key(k): v for k, v in utt2whisper['mid'].items()}
    utt2whisper['final'] = {normalize_key(k): v for k, v in utt2whisper['final'].items()}

    common = set(utt2s3.keys()) & set(utt2text.keys()) & set(utt2whisper['mid'].keys())
    print("🔍 Intersection size:", len(common))
    print("Sample:", list(common)[:10])


    
    # 仅加载那些三个特征都存在的 key
    keys = sorted(set(utt2s3.keys()) & set(utt2text.keys()) & set(utt2whisper['mid'].keys()) & set(utt2whisper['final'].keys()))
    samples = []

    for key in keys:
        s3_tokens = utt2s3[key]
        text_emb = utt2text[key]
        speech_mid = utt2whisper['mid'][key]
        speech_last = utt2whisper['final'][key]

        # 过滤掉 None 或空 Tensor
        if any(f is None or f.numel() == 0 for f in [s3_tokens, text_emb, speech_mid, speech_last]):
            continue
        
        # 确保 S3 tokens 是 Tensor
        if not torch.is_tensor(s3_tokens):
             s3_tokens = torch.as_tensor(s3_tokens, dtype=torch.long)

        samples.append({
            "utt_id": key, "text_emb": text_emb, "speech_mid": speech_mid, 
            "speech_last": speech_last, "s3_tokens": s3_tokens,
        })

    print(">>> keys in utt2s3 example:", list(utt2s3.keys())[:10])
    print(">>> keys in utt2text example:", list(utt2text.keys())[:10])
    print(">>> keys in whisper_mid example:", list(utt2whisper['mid'].keys())[:10])
    print(">>> keys in whisper_final example:", list(utt2whisper['final'].keys())[:10])
    return samples

#4 load test
def load_all_data(TRAIN_RATIO=0.95):
    
    # 1. 加载训练/验证集数据
    all_train_valid_samples = load_split_samples(UTT2_S3_PATH, UTT2_TEXT_EMB_PATH, UTT2_WHISPER_PATH)
    
    # 划分训练集和验证集
    random.shuffle(all_train_valid_samples)
    n_train = int(len(all_train_valid_samples) * TRAIN_RATIO)
    train_samples = all_train_valid_samples[:n_train]
    valid_samples = all_train_valid_samples[n_train:]

    # 2. 加载测试集数据
    test_samples = load_split_samples(UTT2_S3_PATH_TEST, UTT2_TEXT_EMB_PATH_TEST, UTT2_WHISPER_PATH_TEST)
    
    return train_samples, valid_samples, test_samples


# ======================
#  Train / Eval / Predict
# ======================

def train_one_epoch(model, dataloader, optimizer, device):
    #################
    # TODO (train_one_epoch):
    #
    # Implement one training epoch:
    #   1) model.train()
    #   2) Loop over batches from dataloader.
    #   3) Move all tensors in batch to `device`.
    #   4) Call the model:
    #        loss, logits, _ = model(
    #            text_emb=...,
    #            speech_last=...,
    #            speech_mid=...,
    #            speech_mask=...,
    #            text_mask=...,
    #            s3_targets=...,
    #        )
    #   5) Backprop:
    #        optimizer.zero_grad()
    #        loss.backward()
    #        (optional) clip gradients with nn.utils.clip_grad_norm_
    #        optimizer.step()
    #   6) Count valid tokens where s3_targets != S3_PAD_ID
    #      (you can ignore the first position to match causal shift),
    #      and accumulate total loss * num_tokens.
    #   7) Return average loss per token.
    #################
    # your code here
    #################

    
    model.train()
    total_loss = 0.0
    total_tokens = 0

    for batch in dataloader:
        optimizer.zero_grad()
        
        batch = move_to_device(batch, device)
        s3_targets = batch["s3_targets"]
        
        # Call the model
        loss_sum, _, _ = model(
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

        # Count valid tokens for normalization
        T_s3_per_sample = (s3_targets != S3_PAD_ID).sum(dim=1) # (B,)
        num_predicted_tokens = (T_s3_per_sample + 1).sum().item() # Sum (T_s3 + 1)
        
        if num_predicted_tokens > 0:
            total_loss += loss_sum.item()
            total_tokens += num_predicted_tokens

    return total_loss / total_tokens if total_tokens > 0 else 0.0


@torch.no_grad()
def eval_one_epoch(model, dataloader, device):
    #################
    # TODO (eval_one_epoch):
    #
    # Implement evaluation loop:
    #   1) model.eval()
    #   2) Loop over batches (no backward, no optimizer step).
    #   3) Move tensors to `device` and call model (same as training).
    #   4) Count valid tokens (s3_targets != S3_PAD_ID, optionally skip first).
    #   5) Accumulate total loss * num_tokens.
    #   6) Return average validation loss per token.
    #################
    # your code here
    #################

    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for batch in dataloader:
        batch = move_to_device(batch, device)
        s3_targets = batch["s3_targets"]
        
        # Call the model
        loss_sum, _, _ = model(
            text_emb=batch["text_emb"],
            speech_last=batch["speech_last"],
            speech_mid=batch["speech_mid"],
            speech_mask=batch["speech_mask"],
            text_mask=batch["text_mask"],
            s3_targets=s3_targets,
        )

        T_s3_per_sample = (s3_targets != S3_PAD_ID).sum(dim=1) # (B,)
        num_predicted_tokens = (T_s3_per_sample + 1).sum().item() # Sum (T_s3 + 1)
        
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
        
        # 调用模型，获取 lm_target
        loss_sum, logits, _, lm_target = model(
            text_emb=batch["text_emb"], speech_last=batch["speech_last"], speech_mid=batch["speech_mid"],
            speech_mask=batch["speech_mask"], text_mask=batch["text_mask"], s3_targets=s3_targets,
        )

        # --- Top-1 准确率计算 ---
        predictions = torch.argmax(logits, dim=-1) # (B, L)
        valid_tokens_mask = (lm_target != IGNORE_ID)
        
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


#7 plot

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
    text_emb    : (T_text, D_text)
    speech_last : (T_speech, D_last)
    speech_mid  : (T_speech, D_mid)

    Return:
        pred_s3 : (L,) long (until EOS or max_steps)
    """
    #################
    # TODO (predict_s3):
    #
    # Implement autoregressive decoding:
    #
    # 1) Add batch dimension and move inputs to `device`:
    #       text_emb    -> ...
    #       speech_last -> ...
    #       speech_mid  -> ...
    #
    # 2) Create a full-True speech_mask since there is no padding at inference.
    #
    # 3) Reuse the aggregator + fusion:
    #       z, _ = ...
    #       w = ...
    #       fused = ...
    #       fused_llm = ...
    #
    # 4) Build initial sequence:
    #       seq = ...
    #    using model.llm_embedding.weight[0] and [1].
    #
    # 5) For each decoding step:
    #       - Run LLM on current seq: hidden, _ = ...
    #       - Project to logits: logits = ...
    #       - Take last-step logits and choose argmax as next_id.
    #       - If next_id == EOS (...), stop.
    #       - Otherwise:
    #           * clamp next_id into [0, ...-1]
    #           * embed with ...
    #           * append to seq, update seq_len
    #       - Stop when steps reach some max_steps (e.g. 4 * T_text).
    #
    # 6) Collect all generated ids into a 1D LongTensor on CPU and return.
    #################
    # your code here
    #################

    model.eval()
    
    # Add batch dimension and move inputs to device
    text_emb = text_emb.unsqueeze(0).to(device)  # (1, T_text, D_text)
    speech_last = speech_last.unsqueeze(0).to(device)  # (1, T_speech, D_last)
    speech_mid = speech_mid.unsqueeze(0).to(device)  # (1, T_speech, D_mid)
    
    # Create a full-True speech_mask
    T_speech = speech_mid.size(1)
    speech_mask = torch.ones(1, T_speech, dtype=torch.bool, device=device)
    
    # Reuse the aggregator + fusion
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

    # Build initial sequence
    T_text = fused_llm.size(1)
    
    # prepare prefixes
    sos_emb = model.llm_embedding.weight[0].reshape(1, 1, -1)  # [SOS]
    task_emb = model.llm_embedding.weight[1].reshape(1, 1, -1)  # [TASK]

    # Initial LLM input
    lm_input = torch.cat([sos_emb, fused_llm, task_emb], dim=1)  # (1, 2 + T_text, D_llm_in)
    
    # Decoding loop setup
    generated_ids = []
    max_steps = 4 * T_text  # Heuristic max length
    EOS_ID = model.s3_vocab_size
    
    # For each decoding step
    for step in range(max_steps):
        T_current = lm_input.size(1)
        lm_input_len = torch.tensor([T_current], dtype=torch.int32, device=device)
        
        # Run LLM
        hidden, _ = model.llm(lm_input, lm_input_len)  # (1, T_current, H)
        
        # Project to logits
        logits = model.proj(hidden)  # (1, T_current, V+1)
        
        # Take last-step logits
        last_logits = logits[0, -1, :]  # (V+1,)
        next_id = torch.argmax(last_logits).item()
        
        if next_id == EOS_ID:
            break
            
        next_id_clamped = min(next_id, model.s3_vocab_size - 1)
        
        # Embed the predicted token
        next_id_tensor = torch.tensor([[next_id_clamped]], dtype=torch.long, device=device)
        next_emb = model.speech_embedding(next_id_tensor)  # (1, 1, D_llm_in)
        
        # append to lm_input
        lm_input = torch.cat([lm_input, next_emb], dim=1)
        
        # append to generated list
        generated_ids.append(next_id)

    # 6) Collect all generated ids into a 1D LongTensor on CPU and return.
    return torch.as_tensor(generated_ids, dtype=torch.long).cpu()


    


# ======================
#  Main
# ======================

# def main():
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     samples = load_samples()
#     random.shuffle(samples)

#     n_train = int(len(samples) * TRAIN_RATIO)
#     train_samples = samples[:n_train]
#     valid_samples = samples[n_train:]

#     train_ds = S3Dataset(train_samples)
#     valid_ds = S3Dataset(valid_samples)

#     train_loader = DataLoader(
#         train_ds,
#         batch_size=BATCH_SIZE,
#         shuffle=True,
#         collate_fn=collate_fn,
#     )
#     valid_loader = DataLoader(
#         valid_ds,
#         batch_size=BATCH_SIZE,
#         shuffle=False,
#         collate_fn=collate_fn,
#     )

#     example = train_samples[0]
#     text_dim = example["text_emb"].size(-1)
#     d_last = example["speech_last"].size(-1)
#     d_mid = example["speech_mid"].size(-1)
    
#     llm = load_cosyvoice_llm(device)

#     model = CosyVoiceS3Model(
#         llm=llm,
#         text_dim=text_dim,
#         speech_last_dim=d_last,
#         speech_mid_dim=d_mid,
#         hidden_dim=text_dim,  
#         s3_vocab_size=S3_VOCAB_SIZE,
#         s3_pad_id=S3_PAD_ID,
#         freeze_llm=True,         
#     ).to(device)

#     trainable_params = [p for p in model.parameters() if p.requires_grad]
#     optimizer = torch.optim.AdamW(trainable_params, lr=LR, weight_decay=WEIGHT_DECAY)

#     for epoch in range(1, NUM_EPOCHS + 1):
#         train_loss = train_one_epoch(model, train_loader, optimizer, device)
#         valid_loss = eval_one_epoch(model, valid_loader, device)
#         print(f"Epoch {epoch:02d} | train_loss/token = {train_loss:.4f} | valid_loss/token = {valid_loss:.4f}")

#     # Example usage of predict_s3
#     if len(valid_samples) > 0:
#         ex = valid_samples[0]
#         pred_s3 = predict_s3(
#             model,
#             ex["text_emb"],
#             ex["speech_last"],
#             ex["speech_mid"],
#             device,
#         )


#6
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    

    train_samples, valid_samples, test_samples = load_all_data(TRAIN_RATIO) # 使用 load_all_data
    print(f"Loaded {len(train_samples)} training, {len(valid_samples)} validation, and {len(test_samples)} test samples.")

    # 2. 构建 DataLoaders
    train_loader = DataLoader(S3Dataset(train_samples), batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    valid_loader = DataLoader(S3Dataset(valid_samples), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(S3Dataset(test_samples), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn) # 新增测试集加载器

    # store the loss data for plotting image
    history_epochs = []
    history_train_loss = []
    history_valid_loss = []
    
    # 3. 模型初始化 (代码不变，但需要确保 LLM 加载正确)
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

    # model = model.half()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=LR, weight_decay=WEIGHT_DECAY)

    print(f"Starting training for {NUM_EPOCHS} epochs...")
    best_valid_loss = float('inf')

    # 4. 训练循环和模型保存
    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        valid_loss = eval_one_epoch(model, valid_loader, device)
        print(f"Epoch {epoch:02d} | train_loss/token = {train_loss:.4f} | valid_loss/token = {valid_loss:.4f}")

        history_epochs.append(epoch)
        history_train_loss.append(train_loss)
        history_valid_loss.append(valid_loss)
        
        # 保存最佳模型
        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            save_dict = {k: v for k, v in model.state_dict().items() if 'llm.' not in k}
            torch.save(save_dict, MODEL_SAVE_PATH)
            print(f"Model saved to {MODEL_SAVE_PATH} (Epoch {epoch}, Best Loss: {best_valid_loss:.4f})")

    print("\nTraining completed. Generating loss curve plot...")
    plot_and_save_loss(history_epochs, history_train_loss, history_valid_loss)
    
    # 5. 加载最佳模型参数
    if os.path.exists(MODEL_SAVE_PATH):
        print(f"\nLoading best model state from {MODEL_SAVE_PATH}...")
        state_dict = torch.load(MODEL_SAVE_PATH, map_location=device)
        model_state = model.state_dict()
        model_state.update(state_dict) # 更新可训练的参数
        model.load_state_dict(model_state)
    else:
        print("Warning: Model file not found. Testing with the final epoch model.")

    # 6. 运行最终测试
    print("\n==================================")
    print(f"Running Final Test on test-clean split...")
    
    final_test_loss, final_test_accuracy = test_one_epoch(model, test_loader, device) # 调用 test_one_epoch
    
    print("==================================")
    print(f"Final Test Loss/token: {final_test_loss:.4f}")
    print(f"Top-1 S3-Token Accuracy on test-clean: {final_test_accuracy:.4f}")
    print("==================================")


if __name__ == "__main__":
    main()
