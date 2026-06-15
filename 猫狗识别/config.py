import os

# 获取当前文件所在目录的绝对路径，作为项目根目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ==================== 数据路径 ====================
TRAIN_DIR = os.path.join(BASE_DIR, "train", "train")     # 训练集目录：包含cat.N.jpg和dog.N.jpg
TEST_DIR = os.path.join(BASE_DIR, "test", "test1")        # 测试集目录：包含N.jpg无标签图像

# ==================== 输出路径 ====================
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")    # 模型检查点保存目录
LOG_DIR = os.path.join(BASE_DIR, "logs")                  # 训练日志和图表保存目录
OUTPUT_DIR = os.path.join(BASE_DIR, "output")             # 预测结果输出目录

# ==================== 文件路径 ====================
BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "best_model.pth")  # 最佳模型保存路径（按验证准确率）
SUBMISSION_PATH = os.path.join(OUTPUT_DIR, "submission.csv")      # 测试集预测提交文件路径

# ==================== 超参数配置 ====================
IMG_SIZE = 224            # 输入图像尺寸：ResNet标准输入为224x224
BATCH_SIZE = 64           # 批次大小：RTX 4070 12GB显存下的最优选择
EPOCHS = 30               # 最大训练轮数
LEARNING_RATE = 3e-4      # 初始学习率：AdamW优化器的推荐起始值
WEIGHT_DECAY = 1e-4       # 权重衰减：L2正则化系数，防止过拟合
VALIDATION_SPLIT = 0.2    # 验证集比例：从训练集中划分20%作为验证集
RANDOM_SEED = 42          # 随机种子：保证实验可复现
NUM_WORKERS = 4           # 数据加载线程数：加速数据预处理

# 自动创建输出目录（如果不存在）
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
