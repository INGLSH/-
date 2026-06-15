import os
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms

# 从配置文件导入超参数
from config import (
    TRAIN_DIR, TEST_DIR, IMG_SIZE, BATCH_SIZE,
    VALIDATION_SPLIT, RANDOM_SEED, NUM_WORKERS,
)


class CatDogDataset(Dataset):
    """猫狗图像数据集类

    支持训练模式和测试模式：
    - 训练模式：从文件名解析标签（cat->0, dog->1）
    - 测试模式：返回图像ID用于生成提交文件
    """

    def __init__(self, root_dir, transform=None, is_test=False):
        """
        Args:
            root_dir: 图像目录路径
            transform: 图像预处理/增强变换
            is_test: 是否为测试模式（无标签）
        """
        self.root_dir = root_dir
        self.transform = transform
        self.is_test = is_test

        if is_test:
            # 测试集：按图像编号排序，确保预测结果顺序正确
            self.files = sorted(
                [f for f in os.listdir(root_dir) if f.endswith(".jpg")],
                key=lambda x: int(os.path.splitext(x)[0]),
            )
        else:
            # 训练集：直接读取所有jpg文件
            self.files = [f for f in os.listdir(root_dir) if f.endswith(".jpg")]

    def __len__(self):
        """返回数据集大小"""
        return len(self.files)

    def __getitem__(self, idx):
        """获取单个样本

        Returns:
            训练模式: (image_tensor, label)
            测试模式: (image_tensor, image_id)
        """
        fname = self.files[idx]
        path = os.path.join(self.root_dir, fname)
        img = Image.open(path).convert("RGB")  # 统一转换为RGB格式

        if self.transform:
            img = self.transform(img)

        if self.is_test:
            # 测试模式：从文件名提取图像编号（如 "123.jpg" -> 123）
            img_id = int(os.path.splitext(fname)[0])
            return img, img_id

        # 训练模式：从文件名解析标签
        # cat.N.jpg -> 0（猫）, dog.N.jpg -> 1（狗）
        label = 0 if fname.startswith("cat") else 1
        return img, label


# ==================== 训练集数据增强 ====================
# 通过随机变换增加数据多样性，提升模型泛化能力
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),                     # 缩放至224x224，统一输入尺寸
    transforms.RandomHorizontalFlip(p=0.5),                     # 50%概率随机水平翻转，增加左右视角多样性
    transforms.RandomRotation(15),                               # 随机旋转±15度，模拟不同拍摄角度
    transforms.ColorJitter(brightness=0.2, contrast=0.2,        # 随机调整亮度、对比度、饱和度
                           saturation=0.2),                     # 模拟不同光照条件
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),   # 随机平移10%，模拟不同拍摄位置
    transforms.ToTensor(),                                       # PIL Image -> PyTorch Tensor [0,1]
    transforms.Normalize(                                        # ImageNet标准化：均值和标准差
        [0.485, 0.456, 0.406],                                   # RGB通道均值
        [0.229, 0.224, 0.225]                                    # RGB通道标准差
    ),
])

# ==================== 验证集/测试集预处理 ====================
# 验证集和测试集不做数据增强，仅做必要的缩放和标准化
val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),   # 缩放至224x224
    transforms.ToTensor(),                     # PIL Image -> PyTorch Tensor [0,1]
    transforms.Normalize(                      # ImageNet标准化
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    ),
])


class TransformSubset(Dataset):
    """带独立变换的数据集子集

    用于对train/val划分后的数据应用不同的预处理变换：
    - 训练集：应用数据增强
    - 验证集：仅做标准化
    """

    def __init__(self, dataset, indices, transform):
        """
        Args:
            dataset: 原始CatDogDataset实例
            indices: 子集索引列表
            transform: 要应用的变换
        """
        self.dataset = dataset
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        # 通过索引映射获取原始数据集中的文件名
        fname = self.dataset.files[self.indices[idx]]
        path = os.path.join(self.dataset.root_dir, fname)
        img = Image.open(path).convert("RGB")
        img = self.transform(img)  # 应用对应的变换
        label = 0 if fname.startswith("cat") else 1
        return img, label


def create_dataloaders():
    """创建训练集和验证集的DataLoader

    流程：
    1. 加载全部训练图像
    2. 按比例随机划分train/val（保持随机种子一致）
    3. 分别应用训练增强和验证预处理
    4. 创建DataLoader，启用GPU加速优化

    Returns:
        train_loader: 训练集DataLoader
        val_loader: 验证集DataLoader
    """
    full_dataset = CatDogDataset(TRAIN_DIR)

    # 计算验证集大小：20%的数据用于验证
    n_val = int(len(full_dataset) * VALIDATION_SPLIT)
    n_train = len(full_dataset) - n_val

    # 使用固定随机种子划分，保证每次运行结果一致
    generator = torch.Generator().manual_seed(RANDOM_SEED)
    indices = torch.randperm(len(full_dataset), generator=generator).tolist()
    train_indices = indices[:n_train]    # 前80%作为训练集
    val_indices = indices[n_train:]      # 后20%作为验证集

    # 为训练集和验证集分别创建带不同变换的数据集
    train_dataset = TransformSubset(full_dataset, train_indices, train_transform)
    val_dataset = TransformSubset(full_dataset, val_indices, val_transform)

    # 训练集DataLoader配置
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,       # 每批次64张图像
        shuffle=True,                # 每个epoch打乱数据顺序
        num_workers=NUM_WORKERS,     # 4个线程并行加载数据
        pin_memory=True,             # 锁页内存，加速CPU->GPU传输
        persistent_workers=True,     # 保持worker进程存活，减少重复创建开销
        prefetch_factor=2,           # 每个worker预加载2个批次
    )

    # 验证集DataLoader配置（不需要打乱）
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,               # 验证集不需要打乱
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=True,
    )

    return train_loader, val_loader


def create_test_dataloader():
    """创建测试集DataLoader

    Returns:
        test_loader: 测试集DataLoader，返回(image, id)元组
    """
    test_dataset = CatDogDataset(TEST_DIR, transform=val_transform, is_test=True)
    return DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,               # 测试集不能打乱，需保持顺序
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=True,
    )
