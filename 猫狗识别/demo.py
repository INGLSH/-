import os
import random
import torch
import torch.cuda.amp as amp    # 混合精度推理模块
import numpy as np
import matplotlib
matplotlib.use("Agg")           # 使用非交互式后端
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image

from config import TEST_DIR, BEST_MODEL_PATH, IMG_SIZE
from model import build_model


def load_model(device):
    """加载训练好的模型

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


def preprocess_image(path):
    """预处理单张图像用于模型推理

    与训练/验证时的预处理保持一致：
    1. 缩放至224x224
    2. 转换为Tensor
    3. ImageNet标准化

    Args:
        path: 图像文件路径

    Returns:
        tensor: 预处理后的图像Tensor [1, 3, 224, 224]（已添加batch维度）
    """
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),   # 缩放至224x224
        transforms.ToTensor(),                     # PIL Image -> Tensor [0,1]
        transforms.Normalize(                      # ImageNet标准化
            [0.485, 0.456, 0.406],                 # RGB均值
            [0.229, 0.224, 0.225]                  # RGB标准差
        ),
    ])
    img = Image.open(path).convert("RGB")
    return transform(img).unsqueeze(0)  # 添加batch维度：[C,H,W] -> [1,C,H,W]


@torch.no_grad()
def predict_image(model, path, device):
    """对单张图像进行预测

    Args:
        model: 训练好的PyTorch模型
        path: 图像文件路径
        device: 计算设备

    Returns:
        prob: 预测为狗的概率（0~1之间）
    """
    tensor = preprocess_image(path).to(device)
    # 混合精度推理
    with amp.autocast():
        output = model(tensor).squeeze(1)
    # 将logits转换为概率
    prob = torch.sigmoid(output).item()
    return prob


def main():
    """Demo演示流程

    随机选取10张测试图像进行预测并可视化：
    1. 加载模型
    2. 随机选取测试图像
    3. 逐张预测并绘制结果
    4. 保存可视化图表
    """
    # 步骤1：加载模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device)

    # 步骤2：随机选取10张测试图像
    files = [f for f in os.listdir(TEST_DIR) if f.endswith(".jpg")]
    selected = random.sample(files, 10)
    selected.sort(key=lambda x: int(os.path.splitext(x)[0]))  # 按文件名编号排序

    # 步骤3：创建2x5的子图布局
    fig, axes = plt.subplots(2, 5, figsize=(18, 8))

    for ax, fname in zip(axes.flat, selected):
        path = os.path.join(TEST_DIR, fname)
        prob = predict_image(model, path, device)  # 预测概率

        # 显示原始图像（不做预处理变换，便于人眼观察）
        img = Image.open(path).convert("RGB")
        ax.imshow(img)

        # 确定预测标签和置信度
        label = "Dog" if prob >= 0.5 else "Cat"
        conf = prob if prob >= 0.5 else 1 - prob  # 置信度
        color = "green" if label == "Dog" else "red"
        ax.set_title(f"{label} ({conf:.1%})", color=color, fontsize=13, fontweight="bold")
        ax.axis("off")

    plt.suptitle("Demo Predictions", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig("demo_predictions.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved to demo_predictions.png")


if __name__ == "__main__":
    main()
