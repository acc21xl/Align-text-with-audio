#!/usr/bin/env bash
LIBRISPEECH_DIR="/root/autodl-fs/LibriSpeech/train-clean-100"
OUT_DIR="/root/data/"
ONNX_PATH="/root/autodl-fs/model/speech_tokenizer_v1.onnx" # speech_tokenizer_v1.onnx under CosyVoice-300M model dir

mkdir -p "$OUT_DIR"
find "$LIBRISPEECH_DIR" -type f \( -iname "*.flac" -o -iname "*.wav" \) | sort | while read -r f; do
  rel="${f#"$LIBRISPEECH_DIR"/}"
  id="${rel%.*}"; id="${id//\//-}"
  echo "$id $f"
done > "$OUT_DIR/wav.scp"

python3 "CosyVoice/tools/extract_speech_token.py" \
  --dir "$OUT_DIR" \
  --onnx_path "$ONNX_PATH"