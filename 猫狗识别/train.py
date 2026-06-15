import os
import time
import torch
import torch.cuda.amp as amp    # 混合精度训练模块
import matplotlib
matplotlib.use("Agg")           # 使用非交互式后端，服务器无需GUI
import matplotlib.pyplot as plt

from config import (
    CHECKPOINT_DIR, LOG_DIR, BEST_MODEL_PATH,
    EPOCHS, LEARNING_RATE,
)
from data import create_dataloaders
from model import build_model, get_optimizer, get_scheduler, get_criterion


def setup_device():
    """配置GPU设备

    功能：
    - 检测可用GPU并打印信息
    - 启用cudnn.benchmark加速卷积运算（输入尺寸固定时有效）
    - 关闭deterministic模式以提升性能

    Returns:
        device: torch.device对象（"cuda"或"cpu"）
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"GPU: {torch.cuda.get_device_name(0)}")                         # 打印GPU型号
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB")  # 打印显存大小
        torch.backends.cudnn.benchmark = True       # 自动选择最优卷积算法，加速训练
        torch.backends.cudnn.deterministic = False   # 关闭确定性模式，提升性能
    else:
        device = torch.device("cpu")
        print("WARNING: No GPU detected!")  # 无GPU时警告，训练会非常慢
    return device


def train_one_epoch(model, loader, criterion, optimizer, scaler, device):
    """训练一个epoch

    使用AMP（Automatic Mixed Precision）混合精度训练：
    - 前向传播使用float16计算，速度更快
    - 损失缩放防止float16下溢
    - 权重更新使用float32保持精度

    Args:
        model: PyTorch模型
        loader: 训练集DataLoader
        criterion: 损失函数
        optimizer: 优化器
        scaler: GradScaler梯度缩放器
        device: 计算设备

    Returns:
        avg_loss: 平均训练损失
        accuracy: 训练准确率
    """
    model.train()  # 设置为训练模式（启用Dropout等）
    total_loss, correct, total = 0, 0, 0

    for images, labels in loader:
        # 将数据异步传输到GPU（non_blocking=True不阻塞CPU）
        images = images.to(device, non_blocking=True)
        labels = labels.float().to(device, non_blocking=True)

        # 清空梯度（set_to_none=True比zero_grad更快，直接设为None）
        optimizer.zero_grad(set_to_none=True)

        # 混合精度前向传播
        with amp.autocast():
            outputs = model(images).squeeze(1)  # 前向传播，去除多余维度
            loss = criterion(outputs, labels)    # 计算损失

        # 混合精度反向传播和优化
        scaler.scale(loss).backward()    # 缩放损失后反向传播
        scaler.step(optimizer)           # 更新权重
        scaler.update()                  # 更新缩放因子

        # 统计指标
        total_loss += loss.item() * images.size(0)
        preds = (torch.sigmoid(outputs) >= 0.5).long()  # 将logits转换为0/1预测
        correct += (preds == labels.long()).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):
    """验证模型性能

    与训练过程类似，但：
    - 不计算梯度（@torch.no_grad()装饰器）
    - 不进行反向传播和权重更新
    - 模型设置为eval模式（禁用Dropout）

    Args:
        model: PyTorch模型
        loader: 验证集DataLoader
        criterion: 损失函数
        device: 计算设备

    Returns:
        avg_loss: 平均验证损失
        accuracy: 验证准确率
    """
    model.eval()  # 设置为评估模式（禁用Dropout等）
    total_loss, correct, total = 0, 0, 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.float().to(device, non_blocking=True)

        with amp.autocast():
            outputs = model(images).squeeze(1)
            loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        preds = (torch.sigmoid(outputs) >= 0.5).long()
        correct += (preds == labels.long()).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


def plot_training(history, save_dir):
    """绘制训练曲线图

    生成包含Loss和Accuracy两个子图的训练曲线：
    - 左图：训练/验证Loss随epoch的变化
    - 右图：训练/验证Accuracy随epoch的变化

    Args:
        history: 训练历史字典，包含各项指标的列表
        save_dir: 图表保存目录
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss曲线
    ax1.plot(history["train_loss"], label="Train")
    ax1.plot(history["val_loss"], label="Val")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss Curve")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy曲线
    ax2.plot(history["train_acc"], label="Train")
    ax2.plot(history["val_acc"], label="Val")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy Curve")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_curves.png"), dpi=150)
    plt.close()


def main():
    """主训练流程

    完整训练流程：
    1. 配置GPU设备
    2. 创建数据加载器
    3. 构建模型、损失函数、优化器、调度器
    4. 训练循环：每个epoch训练+验证+保存检查点
    5. 保存最佳模型和训练曲线
    """
    # 步骤1：配置GPU
    device = setup_device()

    # 步骤2：创建数据加载器
    train_loader, val_loader = create_dataloaders()
    print(f"Train: {len(train_loader.dataset)} images, Val: {len(val_loader.dataset)} images")

    # 步骤3：构建训练组件
    model = build_model().to(device)           # 构建模型并移至GPU
    criterion = get_criterion()                 # 二分类交叉熵损失
    optimizer = get_optimizer(model)            # AdamW优化器
    scheduler = get_scheduler(optimizer, EPOCHS)  # 余弦退火学习率调度
    scaler = amp.GradScaler()                   # AMP梯度缩放器

    # 训练历史记录
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "lr": []}
    best_val_acc = 0  # 记录最佳验证准确率

    # 步骤4：训练循环
    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()

        # 训练一个epoch
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        # 在验证集上评估
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        # 更新学习率
        scheduler.step()

        elapsed = time.time() - t0
        lr = optimizer.param_groups[0]["lr"]  # 获取当前学习率

        # 记录训练历史
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["lr"].append(lr)

        # 打印epoch结果
        print(f"Epoch {epoch:02d}/{EPOCHS} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | "
              f"LR: {lr:.2e} | {elapsed:.1f}s")

        # 保存最佳模型（按验证准确率）
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print(f"  -> Best model saved (val_acc: {val_acc:.4f})")

        # 保存每个epoch的检查点（包含完整训练状态，可用于断点续训）
        ckpt_path = os.path.join(CHECKPOINT_DIR, f"epoch_{epoch:02d}.pth")
        torch.save({
            "epoch": epoch,                           # 当前epoch
            "model_state_dict": model.state_dict(),    # 模型权重
            "optimizer_state_dict": optimizer.state_dict(),  # 优化器状态
            "val_acc": val_acc,                        # 验证准确率
        }, ckpt_path)

    # 步骤5：绘制训练曲线
    plot_training(history, LOG_DIR)

    print(f"\nTraining complete. Best val accuracy: {best_val_acc:.4f}")
    print(f"Model saved to: {BEST_MODEL_PATH}")
    print(f"Training curves: {os.path.join(LOG_DIR, 'training_curves.png')}")


if __name__ == "__main__":
    main()
