import torch
import torch.nn as nn
from torchvision import models

from config import LEARNING_RATE, WEIGHT_DECAY


def build_model(num_classes=1):
    """构建ResNet50迁移学习模型

    策略：使用ImageNet预训练的ResNet50作为特征提取器（冻结参数），
    在其基础上添加自定义分类头进行猫狗二分类。

    Args:
        num_classes: 输出类别数（1表示二分类，使用Sigmoid激活）

    Returns:
        model: PyTorch模型实例
    """
    # 加载预训练的ResNet50模型（自动下载ImageNet权重）
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

    # 冻结所有骨干网络参数，不参与梯度更新
    # 这样只训练分类头，大幅减少训练参数量和计算开销
    for param in model.parameters():
        param.requires_grad = False

    # 获取ResNet50最后一层全连接层的输入维度（2048维）
    in_features = model.fc.in_features

    # 替换为自定义分类头
    model.fc = nn.Sequential(
        nn.Linear(in_features, 512),    # 映射到512维特征空间，以更好地捕捉猫狗的细节特征
        nn.ReLU(inplace=True),          # 使用ReLU激活函数，增加非线性表达能力
        nn.Dropout(0.3),                # 随机丢弃30%神经元，防止过拟合
        nn.Linear(512, 128),            # 进一步映射到128维，提取更紧凑的特征表示
        nn.ReLU(inplace=True),          # 使用ReLU激活函数，增加非线性表达能力
        nn.Dropout(0.2),                # 随机丢弃20%神经元，进一步防止过拟合
        nn.Linear(128, num_classes),    # 输出层：输出一个数值表示猫或狗的概率
    )

    # 解冻分类头参数，使其参与训练
    for param in model.fc.parameters():
        param.requires_grad = True

    return model


def get_optimizer(model):
    """获取优化器

    使用AdamW优化器（Adam with Weight Decay）：
    - 只优化requires_grad=True的参数（即分类头）
    - 学习率3e-4：适合迁移学习的初始学习率
    - 权重衰减1e-4：L2正则化，防止过拟合

    Args:
        model: PyTorch模型

    Returns:
        optimizer: AdamW优化器实例
    """
    return torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),  # 只优化可训练参数
        lr=LEARNING_RATE,       # 学习率：3e-4
        weight_decay=WEIGHT_DECAY,  # 权重衰减：1e-4
    )


def get_scheduler(optimizer, num_epochs):
    """获取学习率调度器

    使用CosineAnnealingLR（余弦退火）：
    - 学习率从初始值按余弦曲线逐渐降低到eta_min
    - 前期大学习率快速收敛，后期小学习率精细调优
    - 比StepLR更平滑，避免学习率突变导致的训练不稳定

    Args:
        optimizer: 优化器实例
        num_epochs: 总训练轮数

    Returns:
        scheduler: CosineAnnealingLR调度器实例
    """
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=num_epochs,   # 余弦周期等于总epoch数
        eta_min=1e-6        # 最小学习率：避免学习率降为0
    )


def get_criterion():
    """获取损失函数

    使用BCEWithLogitsLoss（Binary Cross Entropy with Logits）：
    - 内置Sigmoid激活，数值更稳定
    - 适用于二分类任务
    - 输入为模型的原始输出（logits），无需手动应用Sigmoid

    Returns:
        criterion: BCEWithLogitsLoss损失函数实例
    """
    return nn.BCEWithLogitsLoss()
