import os
import torch
import torch.cuda.amp as amp    # 混合精度推理模块
import numpy as np
import matplotlib
matplotlib.use("Agg")           # 使用非交互式后端
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
)

from config import BEST_MODEL_PATH, LOG_DIR
from data import create_dataloaders
from model import build_model


@torch.no_grad()
def collect_predictions(model, loader, device):
    """收集模型在验证集上的预测结果

    遍历整个验证集，收集：
    - 预测概率（经过Sigmoid激活）
    - 真实标签

    Args:
        model: 训练好的PyTorch模型
        loader: 验证集DataLoader
        device: 计算设备

    Returns:
        all_probs: 预测概率数组 (shape: [N])
        all_labels: 真实标签数组 (shape: [N])
    """
    model.eval()  # 设置为评估模式
    all_probs, all_labels = [], []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)

        # 混合精度推理
        with amp.autocast():
            outputs = model(images).squeeze(1)

        # 将logits转换为概率（Sigmoid激活）
        probs = torch.sigmoid(outputs).cpu().numpy()
        all_probs.extend(probs)
        all_labels.extend(labels.numpy())

    return np.array(all_probs), np.array(all_labels)


def plot_confusion_matrix(cm, save_path):
    """绘制混淆矩阵热力图

    混淆矩阵展示分类结果的详细分布：
    - 对角线：正确分类的样本数
    - 非对角线：误分类的样本数

    Args:
        cm: 2x2混淆矩阵 [[TN, FP], [FN, TP]]
        save_path: 图表保存路径
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_title("Confusion Matrix")
    plt.colorbar(im, ax=ax)
    ax.set_xlabel("Predicted")    # 预测标签
    ax.set_ylabel("True")         # 真实标签
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Cat", "Dog"])
    ax.set_yticklabels(["Cat", "Dog"])
    # 在每个格子中显示数值
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_roc_curve(y_true, y_prob, save_path):
    """绘制ROC曲线

    ROC曲线展示不同阈值下TPR和FPR的关系：
    - 横轴：FPR（假正率）= FP / (FP + TN)
    - 纵轴：TPR（真正率）= TP / (TP + FN)
    - AUC：ROC曲线下面积，越接近1越好

    Args:
        y_true: 真实标签
        y_prob: 预测概率
        save_path: 图表保存路径

    Returns:
        roc_auc: AUC值
    """
    fpr, tpr, _ = roc_curve(y_true, y_prob)  # 计算ROC曲线点
    roc_auc = auc(fpr, tpr)                   # 计算AUC面积

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--")  # 对角线参考线（随机分类器）
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    return roc_auc


def plot_prediction_distribution(y_prob, save_path):
    """绘制预测概率分布直方图

    展示模型对猫/狗两类样本的预测概率分布：
    - 理想情况：猫样本概率集中在0附近，狗样本概率集中在1附近
    - 两类分布完全分离说明分类效果好

    Args:
        y_prob: 预测概率数组
        save_path: 图表保存路径
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(y_prob[y_prob < 0.5], bins=50, alpha=0.7, label="Cat", color="blue")
    ax.hist(y_prob[y_prob >= 0.5], bins=50, alpha=0.7, label="Dog", color="orange")
    ax.set_xlabel("Predicted Probability")
    ax.set_ylabel("Count")
    ax.set_title("Prediction Distribution")
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def main():
    """主评估流程

    评估步骤：
    1. 加载最佳模型
    2. 在验证集上收集预测结果
    3. 计算各项评估指标
    4. 生成评估图表和报告
    """
    # 步骤1：加载模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model()
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device))
    model = model.to(device)

    # 步骤2：获取验证集数据
    _, val_loader = create_dataloaders()

    # 步骤3：收集预测结果
    y_prob, y_true = collect_predictions(model, val_loader, device)
    y_pred = (y_prob >= 0.5).astype(int)  # 以0.5为阈值进行分类

    # 步骤4：计算评估指标
    acc = accuracy_score(y_true, y_pred)     # 准确率：正确分类的比例
    prec = precision_score(y_true, y_pred)   # 精确率：预测为正的样本中真正为正的比例
    rec = recall_score(y_true, y_pred)       # 召回率：真正为正的样本中被正确预测的比例
    f1 = f1_score(y_true, y_pred)            # F1分数：精确率和召回率的调和平均
    cm = confusion_matrix(y_true, y_pred)    # 混淆矩阵

    # 生成评估图表
    roc_auc = plot_roc_curve(y_true, y_prob, os.path.join(LOG_DIR, "roc_curve.png"))
    plot_confusion_matrix(cm, os.path.join(LOG_DIR, "confusion_matrix.png"))
    plot_prediction_distribution(y_prob, os.path.join(LOG_DIR, "pred_distribution.png"))

    # 生成分类报告（包含每个类别的precision/recall/f1）
    report = classification_report(y_true, y_pred, target_names=["Cat", "Dog"])

    # 组装评估报告文本
    lines = [
        "Evaluation Results",
        "=" * 40,
        f"Accuracy:  {acc:.4f}",     # 准确率
        f"Precision: {prec:.4f}",    # 精确率
        f"Recall:    {rec:.4f}",     # 召回率
        f"F1 Score:  {f1:.4f}",      # F1分数
        f"AUC:       {roc_auc:.4f}", # AUC面积
        "",
        "Confusion Matrix:",
        str(cm),
        "",
        "Classification Report:",
        report,
    ]
    text = "\n".join(lines)

    # 保存评估报告到文件
    report_path = os.path.join(LOG_DIR, "evaluation_report.txt")
    with open(report_path, "w") as f:
        f.write(text)

    print(text)
    print(f"\nReport saved to: {report_path}")
    print(f"Plots saved to: {LOG_DIR}")


if __name__ == "__main__":
    main()
