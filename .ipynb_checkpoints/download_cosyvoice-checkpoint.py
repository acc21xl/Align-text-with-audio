from modelscope import snapshot_download

# 指定下载路径
target_dir = '/root/autodl-fs/model'  # <--- 请修改这里

print(f"开始下载 CosyVoice-300M 到: {target_dir}")

# 下载模型
model_dir = snapshot_download(
    'iic/CosyVoice-300M', 
    local_dir=target_dir
)

print(f"下载完成！模型保存在: {model_dir}")