import os
import random
import torch
import torch.cuda.amp as amp    # 混合精度推理模块
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")           # 使用非交互式后端
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image

from config import (
    TEST_DIR, BEST_MODEL_PATH, SUBMISSION_PATH,
    IMG_SIZE, LOG_DIR,
)
from data import create_test_dataloader
from model import build_model


def load_model(device):
    """加载训练好的模型

    从检查点文件加载模型权重，并设置为评估模式。

    Args:
        device: 计算设备（"cuda"或"cpu"）

    Returns:
        model: 加载好权重的PyTorch模型
    """
    model = build_model()
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device))
    model = model.to(device)
    model.eval()  # 设置为评估模式
    return model


@torch.no_grad()
def predict_all(model, loader, device):
    """对整个测试集进行预测

    遍历测试集所有图像，返回预测概率和对应的图像ID。

    Args:
        model: 训练好的PyTorch模型
        loader: 测试集DataLoader（返回image, id元组）
        device: 计算设备

    Returns:
        all_ids: 图像ID数组 (shape: [N])
        all_probs: 预测概率数组 (shape: [N])
    """
    all_probs, all_ids = [], []

    for images, ids in loader:
        images = images.to(device, non_blocking=True)

        # 混合精度推理：使用float16计算，速度更快
        with amp.autocast():
            outputs = model(images).squeeze(1)

        # 将logits转换为概率（Sigmoid激活）
        probs = torch.sigmoid(outputs).cpu().numpy()
        all_probs.extend(probs)
        all_ids.extend(ids.numpy())

    return np.array(all_ids), np.array(all_probs)


def plot_random_predictions(test_dir, ids, probs, n=10, save_path="demo_predictions.png"):
    """随机选取测试图像绘制预测结果

    随机选取n张测试图像，展示：
    - 原始图像
    - 预测类别（Cat/Dog）
    - 预测置信度（百分比）

    Args:
        test_dir: 测试图像目录
        ids: 图像ID数组
        probs: 预测概率数组
        n: 随机选取的图像数量
        save_path: 图表保存路径
    """
    # 随机选取n张图像的索引
    indices = random.sample(range(len(ids)), n)
    indices.sort()  # 按ID排序，便于展示

    fig, axes = plt.subplots(2, 5, figsize=(18, 8))
    axes = axes.flat

    for ax, idx in zip(axes, indices):
        img_id = ids[idx]
        prob = probs[idx]
        fname = f"{img_id}.jpg"
        path = os.path.join(test_dir, fname)

        # 读取并显示原始图像（不做预处理变换）
        img = Image.open(path).convert("RGB")
        ax.imshow(img)

        # 确定预测标签和置信度
        label = "Dog" if prob >= 0.5 else "Cat"
        conf = prob if prob >= 0.5 else 1 - prob  # 置信度：距离0.5的远近
        color = "green" if label == "Dog" else "red"
        ax.set_title(f"{label} ({conf:.1%})", color=color, fontsize=13, fontweight="bold")
        ax.axis("off")

    plt.suptitle("Test Set Predictions", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Predictions visualization saved to: {save_path}")


def main():
    """主预测流程

    预测步骤：
    1. 加载最佳模型
    2. 对测试集所有图像进行预测
    3. 生成提交文件（submission.csv）
    4. 随机选取图像绘制预测可视化
    """
    # 步骤1：加载模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device)
    loader = create_test_dataloader()

    # 步骤2：对测试集进行预测
    ids, probs = predict_all(model, loader, device)
    labels = (probs >= 0.5).astype(int)  # 以0.5为阈值将概率转换为0/1标签

    # 步骤3：生成Kaggle格式的提交文件
    df = pd.DataFrame({"id": ids, "label": labels})
    df.to_csv(SUBMISSION_PATH, index=False)

    # 打印预测统计信息
    print(f"Predictions saved to: {SUBMISSION_PATH}")
    print(f"Total: {len(labels)}  Cat(0): {(labels == 0).sum()}  Dog(1): {(labels == 1).sum()}")
    print(f"Confidence - Mean: {probs.mean():.4f}  Std: {probs.std():.4f}")

    # 步骤4：绘制随机预测可视化
    vis_path = os.path.join(LOG_DIR, "demo_predictions.png")
    plot_random_predictions(TEST_DIR, ids, probs, n=10, save_path=vis_path)


if __name__ == "__main__":
    main()
