#!/usr/bin/env bash
set -euo pipefail

###########################
# 1. 手动改成你自己的路径
###########################

# manifest 的路径（你之前用脚本生成的那个）
MANIFEST_JSONL="/root/deep_learning/train_subset_manifest.jsonl"

# 输出目录：要和 example_code2.py 里的 UTT2_S3_PATH 所在目录一致
# 例如：UTT2_S3_PATH = "/root/autodl-tmp/processed_data/my_cosyvoice_features/utt2speech_token.pt"
OUT_DIR="/root/autodl-tmp/processed_data/my_cosyvoice_features"

# CosyVoice 里的 onnx 声学 tokenizer 路径
ONNX_PATH="/root/autodl-fs/model/speech_tokenizer_v1.onnx"

# CosyVoice 仓库路径（确保里面有 tools/extract_speech_token.py）
COSYVOICE_DIR="CosyVoice"   # 如果不一样，改成你自己的

###########################
# 2. 准备输出目录
###########################
mkdir -p "${OUT_DIR}"

echo "Using MANIFEST_JSONL = ${MANIFEST_JSONL}"
echo "Writing wav.scp to   = ${OUT_DIR}/wav.scp"
echo "ONNX_PATH            = ${ONNX_PATH}"
echo "COSYVOICE_DIR        = ${COSYVOICE_DIR}"
echo

###########################
# 3. 从 manifest 生成 wav.scp
#    每一行：<utt_id> <audio_path>
###########################

if ! command -v jq >/dev/null 2>&1; then
  echo "jq not found, installing..."
  apt-get update && apt-get install -y jq
fi

cat "${MANIFEST_JSONL}" | jq -r '.utt_id + " " + .audio_path' > "${OUT_DIR}/wav.scp"

echo "✅ Generated wav.scp with $(wc -l < "${OUT_DIR}/wav.scp") lines"
head -n 5 "${OUT_DIR}/wav.scp" || true
echo

###########################
# 4. 调用老师给的 extract_speech_token.py
#    读取 OUT_DIR/wav.scp，生成
#    OUT_DIR/utt2speech_token.pt
###########################

python3 "${COSYVOICE_DIR}/tools/extract_speech_token.py" \
  --dir "${OUT_DIR}" \
  --onnx_path "${ONNX_PATH}" \
  --num_thread 4

echo
echo "✅ Done. utt2speech_token.pt should be at: ${OUT_DIR}/utt2speech_token.pt"
