# ------------------------------------------------------------------------------
# 关键修复：强制 Matplotlib 使用 'Agg' 后端，确保在无头服务器上能保存图片。
# 必须在导入 matplotlib.pyplot 之前调用 use('Agg')。
# ------------------------------------------------------------------------------
import matplotlib
matplotlib.use('Agg') 

import matplotlib.pyplot as plt
import os
import numpy as np 

# ------------------------------------------------------------------------------
# 绘图函数：接收损失数据，自动绘制并保存曲线图
# ------------------------------------------------------------------------------
def plot_and_save_loss(epochs, train_losses, valid_losses, filename='loss_curve.png'):
    """
    根据给定的 epochs、训练损失和验证损失绘制并保存曲线图。

    Args:
        epochs (list or np.array): 周期数列表 (例如: [1, 2, 3, ...])。
        train_losses (list or np.array): 训练损失值列表。
        valid_losses (list or np.array): 验证损失值列表。
        filename (str): 图片保存的文件名。
    """
    
    # 检查数据长度是否匹配
    if not (len(epochs) == len(train_losses) == len(valid_losses)):
        print("错误：Epochs, Train Loss 和 Valid Loss 列表的长度必须一致！绘图失败。")
        return

    # --------------------------------------------------------------------------
    # 绘图设置
    # --------------------------------------------------------------------------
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
        # 确保 x 轴刻度是整数
        plt.xticks(np.arange(1, len(epochs) + 1, max(1, len(epochs) // 10))) 
    except Exception:
        plt.xticks(epochs)

    # 添加图例
    plt.legend(fontsize=12)

    # 添加网格线
    plt.grid(True, linestyle=':', alpha=0.7)

    # 确保布局紧凑
    plt.tight_layout()

    # 打印保存信息 (调试用)
    print(f"尝试保存图片到: {os.path.abspath(filename)}")
    
    # 保存图片
    plt.savefig(filename, dpi=300)

    print(f"\n✅ 损失曲线图已成功保存为：{os.path.abspath(filename)}")
    print("请将此图片用于您的报告。")

# ------------------------------------------------------------------------------
# ❗ 注意：如果您将此文件作为主脚本运行，它将使用示例数据生成图片。
# ------------------------------------------------------------------------------
if __name__ == '__main__':
    # 示例数据 (仅在直接运行此文件时生效)
    example_data = {
        'epochs': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 
        'train_loss': [5.12, 4.88, 4.65, 4.41, 4.20, 4.05, 3.90, 3.81, 3.75, 3.70],
        'valid_loss': [5.05, 4.85, 4.60, 4.45, 4.25, 4.10, 4.00, 3.95, 3.92, 3.90]
    }
    plot_and_save_loss(example_data['epochs'], example_data['train_loss'], example_data['valid_loss'])